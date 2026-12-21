"""Small in-memory examples shared by the interactive notebooks."""
from types import SimpleNamespace

import numpy as np
import torch
from models.EchoKoop import Model
from models.EchoKoop_cfd import EchoKoopCFD


def config(seq_len=96, pred_len=24, channels=2):
    """Use reduced widths for a CPU demonstration, not paper benchmarking."""
    return dict(seq_len=seq_len, pred_len=pred_len, enc_in=channels, dropout=0.0,
                echokoop_lift_dim=16, echokoop_modal_dim=8, echokoop_decoder_dim=16,
                echokoop_resolutions='1,2,4', echokoop_operator_mode='analytic')


def periodic_series(length=900):
    t = np.arange(length, dtype=np.float32)
    return np.stack([np.sin(t/12)+0.25*np.sin(t/3), np.cos(t/19)+0.3*np.sin(t/7)], axis=1).astype(np.float32)


def train_series(epochs=2, seed=0):
    """Fit a small periodic example; test targets are never used for training."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    values = periodic_series()
    model = Model(SimpleNamespace(**config()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    starts = np.arange(96, 576, 24)
    x = torch.from_numpy(np.stack([values[t-96:t] for t in starts]))
    y = torch.from_numpy(np.stack([values[t:t+24] for t in starts]))
    operators = {k:v.clone() for k,v in model.named_buffers() if k.endswith('.operators')}
    losses = []
    model.train()
    for _ in range(epochs):
        for a,b in zip(x.split(4), y.split(4)):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(a)-b).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
    assert all(torch.equal(v, dict(model.named_buffers())[k]) for k,v in operators.items())
    model.eval()
    return model, values, losses


def synthetic_fields(length=40):
    """Generate moving smooth fields in memory; these are not a CFD simulation."""
    axis = torch.linspace(-1, 1, 64)
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    frames = []
    for t in range(length):
        cx, cy = 0.4*np.cos(t/8), 0.4*np.sin(t/8)
        bump = torch.exp(-8*((xx-cx)**2+(yy-cy)**2))
        frames.append(torch.stack((-(yy-cy)*bump, (xx-cx)*bump)))
    return torch.stack(frames).unsqueeze(0)


def field_model():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    cfg = config(12, 4, 16)
    cfg['echokoop_half_lives'] = '1,2,4,8,16,32'
    return EchoKoopCFD(cfg, latent_dim=16, spatial_dropout=0.0)


def fit_fields(model, fields, steps=2):
    """Illustrate joint optimization on early frames; reserve later frames for viewing."""
    model.set_trainable_stage('finetune')
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = model(fields[:, :12], return_reconstruction=True)
        loss = ((result['prediction']-fields[:,12:16]).square().mean()
                + 0.1*(result['history_reconstruction']-fields[:,:12]).square().mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    return losses
