"""Training and unified evaluation for EchoKoop CFD adaptation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.EchoKoop_cfd import EchoKoopCFD
from utils.cfd_metrics import CFDMetricAccumulator, vorticity_loss


def _device_batch(batch: dict, device: torch.device):
    return batch["history"].to(device, non_blocking=True), batch["target"].to(device, non_blocking=True)


def _losses(model, history, target, stage: str, weights: dict[str, float]):
    if stage == "autoencoder":
        frames = torch.cat((history, target), dim=1)
        reconstruction = model.reconstruct(frames)
        loss = F.mse_loss(reconstruction, frames)
        zero = loss.detach().new_zeros(())
        return {"total": loss, "field": zero, "latent": zero, "reconstruction": loss, "vorticity": zero}

    output = model(history, target=target, return_reconstruction=stage == "finetune")
    prediction = output["prediction"]
    field = F.mse_loss(prediction, target)
    latent = F.mse_loss(output["latent_prediction"], output["latent_target"].detach())
    vort = vorticity_loss(prediction, target)
    reconstruction = (
        F.mse_loss(output["history_reconstruction"], history)
        if stage == "finetune" else field.detach().new_zeros(())
    )
    total = (
        weights.get("field", 1.0) * field
        + weights.get("latent", 0.1) * latent
        + weights.get("reconstruction", 0.1) * reconstruction
        + weights.get("vorticity", 0.05) * vort
    )
    return {"total": total, "field": field, "latent": latent, "reconstruction": reconstruction, "vorticity": vort}


@torch.no_grad()
def validate(model, loader, device, stage: str, weights: dict[str, float]):
    model.eval()
    totals, batches = {}, 0
    for batch in loader:
        history, target = _device_batch(batch, device)
        losses = _losses(model, history, target, stage, weights)
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value)
        batches += 1
    return {name: value / max(1, batches) for name, value in totals.items()}


def train_stages(
    model: EchoKoopCFD,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    output_dir: Path,
) -> list[dict]:
    """Run autoencoder, latent dynamics and joint finetuning stages."""
    history_log = []
    weights, stages = config.get("loss_weights", {}), config.get("stages", {})
    output_dir.mkdir(parents=True, exist_ok=True)
    for stage in ("autoencoder", "dynamics", "finetune"):
        settings = stages.get(stage, {})
        epochs = int(settings.get("epochs", 0))
        if epochs <= 0:
            continue
        model.set_trainable_stage(stage)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = AdamW(
            parameters,
            lr=float(settings.get("learning_rate", 1e-3)),
            weight_decay=float(settings.get("weight_decay", 1e-4)),
        )
        patience = int(settings.get("patience", max(1, epochs)))
        best, stale = float("inf"), 0
        checkpoint = output_dir / f"best_{stage}.pt"
        for epoch in range(1, epochs + 1):
            model.train()
            if stage == "dynamics":
                # Frozen spatial dropout must not inject a changing latent basis.
                model.encoder.eval()
                model.decoder.eval()
            running, batches = 0.0, 0
            progress = tqdm(train_loader, desc=f"{stage} {epoch}/{epochs}", leave=False)
            for batch in progress:
                history, target = _device_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                losses = _losses(model, history, target, stage, weights)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(parameters, float(settings.get("grad_clip", 1.0)))
                optimizer.step()
                running += float(losses["total"].detach())
                batches += 1
                progress.set_postfix(loss=f"{running / batches:.5g}")
            validation = validate(model, val_loader, device, stage, weights)
            record = {
                "stage": stage, "epoch": epoch, "train_total": running / max(1, batches),
                **{f"val_{key}": value for key, value in validation.items()},
            }
            history_log.append(record)
            print(json.dumps(record, ensure_ascii=False))
            if validation["total"] < best:
                best, stale = validation["total"], 0
                torch.save({"model": model.state_dict(), "stage": stage, "epoch": epoch}, checkpoint)
            else:
                stale += 1
                if stale >= patience:
                    print(f"Early stopping {stage} after {epoch} epochs")
                    break
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
    (output_dir / "training_history.json").write_text(
        json.dumps(history_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return history_log


@torch.no_grad()
def evaluate_rollout(model, loader, device, horizons: Iterable[int], stats, output_dir: Path):
    model.eval()
    horizons = sorted(set(int(value) for value in horizons))
    maximum_horizon = max(horizons)
    ranges = torch.as_tensor(stats.maximum - stats.minimum, dtype=torch.float32)
    accumulator = CFDMetricAccumulator(horizons, ranges)
    sample_saved = False
    for batch in tqdm(loader, desc="evaluation", leave=False):
        history, target = _device_batch(batch, device)
        prediction = model.rollout(history, maximum_horizon)
        physical_prediction = loader.dataset.denormalize_tensor(prediction)
        physical_target = loader.dataset.denormalize_tensor(target[:, :maximum_horizon])
        accumulator.update(physical_prediction, physical_target)
        if not sample_saved:
            output_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output_dir / "sample_rollout.npz",
                prediction=physical_prediction[0].cpu().numpy(),
                target=physical_target[0].cpu().numpy(),
                history=loader.dataset.denormalize_tensor(history)[0].cpu().numpy(),
            )
            sample_saved = True
    metrics = accumulator.compute()
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics
