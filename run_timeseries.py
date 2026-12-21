"""Train the clean EchoKoop model on an external CSV, NPY or PEMS NPZ file."""
from __future__ import annotations

import argparse
import random
import platform
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from models.EchoKoop import Model


def load_values(path, feature=0):
    """Load numeric CSV columns, [T,C] NPY or PEMS [T,N,F] NPZ data."""
    path = Path(path)
    if path.suffix.lower() == '.csv':
        frame = pd.read_csv(path)
        values = frame.drop(columns=['date'], errors='ignore').select_dtypes(include='number').to_numpy()
    elif path.suffix.lower() == '.npz':
        with np.load(path) as archive:
            values = archive['data']
            if values.ndim == 3:
                values = values[:, :, feature]
    elif path.suffix.lower() == '.npy':
        values = np.load(path)
    else:
        raise ValueError('Supported formats: CSV, NPY, NPZ')
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError('Expected finite numeric values with shape [time, channels]')
    return values.astype(np.float32)


class Windows(Dataset):
    """Keep every target in its own split; permit preceding history as context."""
    def __init__(self, values, start, stop, seq_len, pred_len):
        self.values, self.seq_len, self.pred_len = values, seq_len, pred_len
        self.first = max(start, seq_len)
        self.count = stop - pred_len - self.first + 1
        if self.count <= 0:
            raise ValueError('Split is too short for the requested context and horizon')

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        t = self.first + index
        return (torch.from_numpy(self.values[t-self.seq_len:t].copy()),
                torch.from_numpy(self.values[t:t+self.pred_len].copy()))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    squared, absolute, count = 0.0, 0.0, 0
    for x, y in loader:
        error = model(x.to(device)) - y.to(device)
        squared += error.square().sum().item()
        absolute += error.abs().sum().item()
        count += error.numel()
    return {'mse': squared/count, 'mae': absolute/count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--seq-len', type=int, default=96)
    parser.add_argument('--pred-len', type=int, default=96)
    parser.add_argument('--lift-dim', type=int, default=256)
    parser.add_argument('--modal-dim', type=int, default=96)
    parser.add_argument('--decoder-dim', type=int, default=96)
    parser.add_argument('--resolutions', default='1,2,4')
    parser.add_argument('--half-lives', default='24,96,360,1440,5760,23040')
    parser.add_argument('--selector-init', default='0.025,0.075,0.30,0.25,0.20,0.15')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--split', choices=['ratio', 'etth', 'ettm'], default='ratio')
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--feature', type=int, default=0, help='Feature index for a PEMS NPZ array')
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', default='outputs/timeseries')
    parser.add_argument('--checkpoint', help='Evaluate an existing release-format checkpoint')
    parser.add_argument('--optimizer', choices=['adam', 'adamw'], default='adamw')
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--loss', choices=['mse', 'smooth_l1'], default='mse')
    parser.add_argument('--huber-delta', type=float, default=0.15)
    parser.add_argument('--lradj', choices=['constant', 'type3'], default='constant')
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--scale-epsilon', type=float, default=0.0)
    parser.add_argument('--deterministic', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) <= 0:
        parser.error('epochs, patience and batch-size must be positive')
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    device = torch.device(args.device)
    values = load_values(args.data, args.feature)
    config = dict(seq_len=args.seq_len, pred_len=args.pred_len, enc_in=values.shape[1],
                  dropout=args.dropout, echokoop_lift_dim=args.lift_dim,
                  echokoop_modal_dim=args.modal_dim, echokoop_decoder_dim=args.decoder_dim,
                  echokoop_resolutions=args.resolutions, echokoop_half_lives=args.half_lives,
                  echokoop_selector_init=args.selector_init, echokoop_operator_mode='analytic')
    if args.split == 'ratio':
        if not (0 < args.train_ratio < 1 and 0 < args.val_ratio < 1-args.train_ratio):
            parser.error('Require positive train/validation ratios with sum < 1')
        train_end = int(len(values)*args.train_ratio)
        val_end, test_end = train_end + int(len(values)*args.val_ratio), len(values)
    else:
        month = 30*24*(4 if args.split == 'ettm' else 1)
        train_end, val_end, test_end = 12*month, 16*month, 20*month
        if len(values) < test_end:
            raise ValueError('ETT split requires at least 20 protocol months')
    mean = values[:train_end].mean(0)
    std = (values[:train_end].std(0)+args.scale_epsilon).clip(1e-6)
    state = None
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        if state['config']['enc_in'] != values.shape[1]:
            raise ValueError('Checkpoint channel count does not match the input')
        config = state['config']
        mean = np.asarray(state['mean'], dtype=np.float32)
        std = np.asarray(state['std'], dtype=np.float32)
    normalized = ((values-mean)/std).astype(np.float32)
    ranges = [(0, train_end), (train_end, val_end), (val_end, test_end)]
    datasets = [Windows(normalized, a, b, config['seq_len'], config['pred_len']) for a,b in ranges]
    loaders = [DataLoader(ds, batch_size=args.batch_size, shuffle=i == 0) for i,ds in enumerate(datasets)]
    model = Model(SimpleNamespace(**config)).to(device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    if state:
        model.load_state_dict(state['model'])
    else:
        optimizer_class = {'adam':torch.optim.Adam, 'adamw':torch.optim.AdamW}[args.optimizer]
        optimizer = optimizer_class(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        criterion = (torch.nn.SmoothL1Loss(beta=args.huber_delta) if args.loss == 'smooth_l1'
                     else torch.nn.MSELoss())
        best, stale = float('inf'), 0
        for epoch in range(args.epochs):
            model.train()
            total, count = 0.0, 0
            for x,y in loaders[0]:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x.to(device)), y.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                total += loss.item()*y.numel()
                count += y.numel()
            validation = evaluate(model, loaders[1], device)
            record = {'epoch':epoch+1, 'train_loss':total/count, 'val_mse':validation['mse'],
                      'learning_rate':optimizer.param_groups[0]['lr']}
            history.append(record)
            print(json.dumps(record))
            if validation['mse'] < best:
                best, stale = validation['mse'], 0
                torch.save({'model':model.state_dict(), 'config':config,
                            'mean':mean.tolist(), 'std':std.tolist()}, output/'best.pt')
            else:
                stale += 1
                if stale >= args.patience:
                    break
            if args.lradj == 'type3':
                completed = epoch+1
                next_lr = args.learning_rate if completed < 3 else args.learning_rate*0.9**(completed-3)
                for group in optimizer.param_groups:
                    group['lr'] = next_lr
        state = torch.load(output/'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
    metrics = evaluate(model, loaders[2], device)
    model.eval()
    with torch.no_grad():
        x,y = next(iter(loaders[2]))
        pred = model(x.to(device)).cpu().numpy()
    np.savez_compressed(output/'sample_forecast.npz', history=x.numpy(), target=y.numpy(), prediction=pred)
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (output/'run.json').write_text(json.dumps({'arguments':vars(args), 'config':config,
        'split_endpoints':[train_end,val_end,test_end], 'metric_space':'train-standardized',
        'history':history, 'environment':{'python':platform.python_version(), 'torch':torch.__version__,
            'numpy':np.__version__, 'cuda':torch.version.cuda}}, indent=2), encoding='utf-8')
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
