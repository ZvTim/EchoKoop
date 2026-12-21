"""Train or evaluate the CFD-adapted EchoKoop."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_provider.cfd_flow_data_loader import (
    CFDWindowDataset, ChannelStats, compute_channel_stats,
    split_trajectories, task_paths,
)
from exp.exp_cfd_forecasting import evaluate_rollout, train_stages
from models.EchoKoop_cfd import EchoKoopCFD


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['cylinder','dam'], default='cylinder')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--latent-dim', type=int, default=512)
    parser.add_argument('--spatial-dropout', type=float, default=0.1)
    parser.add_argument('--validation-fraction', type=float, default=0.1)
    parser.add_argument('--stage-epochs', default='30,120,30')
    parser.add_argument('--stage-lrs', default='0.001,0.0005,0.0001')
    parser.add_argument('--stage-patience', default='10,20,10')
    parser.add_argument('--weight-decay', type=float, default=0.0001)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--loss-weights', default='1,0.1,0.1,0.05', help='field,latent,reconstruction,vorticity')
    parser.add_argument('--seq-len', type=int, default=12)
    parser.add_argument('--pred-len', type=int, default=20)
    parser.add_argument('--lift-dim', type=int, default=256)
    parser.add_argument('--modal-dim', type=int, default=96)
    parser.add_argument('--decoder-dim', type=int, default=96)
    parser.add_argument('--resolutions', default='1,2,4')
    parser.add_argument('--half-lives', default='4,8,16,32,64,128')
    parser.add_argument('--selector-init', default='1,1,1,1,1,1')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--checkpoint", help="Checkpoint for --mode eval")
    parser.add_argument("--data-root", required=True, help="External physical_simulation directory")
    parser.add_argument("--output-root", default="outputs", help="Output directory")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--smoke", action="store_true", help="Two trajectories/windows and one epoch per stage")
    return parser.parse_args()


def resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(raw: str) -> torch.device:
    if raw == "auto":
        raw = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(raw)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def make_loader(dataset, config: dict, shuffle: bool) -> DataLoader:
    workers = int(config["data"].get("num_workers", 0))
    return DataLoader(
        dataset, batch_size=int(config["data"]["batch_size"]), shuffle=shuffle,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def main() -> None:
    args = parse_args()
    epochs = [int(v) for v in args.stage_epochs.split(',')]
    rates = [float(v) for v in args.stage_lrs.split(',')]
    patience = [int(v) for v in args.stage_patience.split(',')]
    weights = [float(v) for v in args.loss_weights.split(',')]
    if len(epochs) != 3 or len(rates) != 3 or len(patience) != 3 or len(weights) != 4:
        raise ValueError('Expected three stage settings and four loss weights')
    config = dict(task=args.task, seed=args.seed, run_name=f'echokoop_cfd_seed{args.seed}',
                  data_root=args.data_root, output_root=args.output_root,
                  data=dict(batch_size=args.batch_size, num_workers=0, stride=1,
                            validation_fraction=args.validation_fraction),
                  model=dict(seq_len=args.seq_len, pred_len=args.pred_len, latent_dim=args.latent_dim,
                      spatial_dropout=args.spatial_dropout, dropout=args.dropout,
                      echokoop_lift_dim=args.lift_dim, echokoop_modal_dim=args.modal_dim,
                      echokoop_decoder_dim=args.decoder_dim, echokoop_resolutions=args.resolutions,
                      echokoop_half_lives=args.half_lives, echokoop_selector_init=args.selector_init,
                      echokoop_operator_mode='analytic'),
                  loss_weights=dict(zip(['field','latent','reconstruction','vorticity'], weights)),
                  stages={name:dict(epochs=e, learning_rate=lr, patience=p,
                                   weight_decay=args.weight_decay, grad_clip=args.grad_clip)
                          for name,e,lr,p in zip(['autoencoder','dynamics','finetune'],epochs,rates,patience)},
                  evaluation=dict(horizons=[5,20,50]))
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = select_device(args.device)
    if bool(config.get("use_amp", False)):
        raise ValueError("EchoKoop temporal operators use float32; use_amp must be false")

    data_root = resolve_project_path(args.data_root or config["data_root"])
    output_root = resolve_project_path(args.output_root or config.get("output_root", "outputs"))
    run_name = config.get("run_name", "echokoop_cfd")
    if args.smoke:
        run_name += "_smoke"
    output_dir = output_root / config["task"] / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path, test_path = task_paths(data_root, config["task"])
    train_count = np.load(train_path, mmap_mode="r").shape[0]
    train_indices, val_indices = split_trajectories(
        train_count, float(config["data"].get("validation_fraction", 0.1)), seed
    )
    if args.smoke:
        train_indices, val_indices = train_indices[:2], val_indices[:1]
        for settings in config.get("stages", {}).values():
            settings["epochs"], settings["patience"] = 1, 1

    stats_path = output_dir / "channel_stats.json"
    state = None
    if args.mode == "eval":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for --mode eval")
        state = torch.load(resolve_project_path(args.checkpoint), map_location=device, weights_only=True)
        if "stats" not in state or state.get("config", {}).get("model") != config["model"]:
            raise ValueError("Evaluation requires a release checkpoint with matching model config and saved stats")
        stats = ChannelStats.from_dict(state["stats"])
    else:
        stats = compute_channel_stats(train_path, train_indices)
    stats_path.write_text(json.dumps(stats.to_dict(), indent=2), encoding="utf-8")

    seq_len, pred_len = int(config["model"]["seq_len"]), int(config["model"]["pred_len"])
    common = {
        "stats": stats, "seq_len": seq_len,
        "stride": int(config["data"].get("stride", 1)),
        "max_windows_per_trajectory": 2 if args.smoke else config["data"].get("max_windows_per_trajectory"),
    }
    train_dataset = CFDWindowDataset(train_path, train_indices, target_len=pred_len, **common)
    val_dataset = CFDWindowDataset(train_path, val_indices, target_len=pred_len, **common)
    horizons = [int(value) for value in config["evaluation"]["horizons"]]
    test_count = np.load(test_path, mmap_mode="r").shape[0]
    test_dataset = CFDWindowDataset(
        test_path, np.arange(test_count), target_len=max(horizons), **common
    )
    model = EchoKoopCFD(
        temporal_config=config["model"], channels=2,
        latent_dim=int(config["model"].get("latent_dim", 512)),
        spatial_dropout=float(config["model"].get("spatial_dropout", 0.1)),
    ).to(device)
    print(f"device={device} parameters={sum(p.numel() for p in model.parameters()):,}")
    print(f"train/val/test windows={len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")
    (output_dir / "resolved_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.mode == "train":
        train_stages(
            model, make_loader(train_dataset, config, True),
            make_loader(val_dataset, config, False), config, device, output_dir,
        )
        checkpoint = output_dir / "final_model.pt"
        torch.save({"model": model.state_dict(), "config": config, "stats": stats.to_dict()}, checkpoint)
    else:
        model.load_state_dict(state["model"])

    metrics = evaluate_rollout(
        model, make_loader(test_dataset, config, False), device, horizons, stats,
        output_dir / "evaluation",
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
