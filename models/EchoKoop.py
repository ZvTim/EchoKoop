"""EchoKoop: native-grid forecasting with analytic or reservoir operators.

The operator path is selected at initialization and remains fixed during training.
Both paths share the encoder, resolution hierarchy, decoder and correction head.
Analytic states have shape [B,Qa,modal_dim]; linear sparse reservoir states have
shape [B,Qr,reservoir_dim], without tanh or leaky updates. A resolution-r branch
rolls out pred_len/r native steps and interpolates to the full prediction grid.
Reservoir entries are uniform in [-0.5,0.5] on a sparse topology and scaled
to a prescribed spectral radius."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


"""Configuration parsing and shared utilities."""


def _tuple(raw, cast, name, size=None):
    """Parse a comma-separated string or iterable into a typed tuple."""
    items = raw.split(",") if isinstance(raw, str) else raw
    try:
        values = tuple(
            cast(item.strip() if isinstance(item, str) else item)
            for item in items
        )
    except (TypeError, ValueError):
        raise ValueError(f"{name} contains invalid values") from None
    if size is not None and len(values) != size:
        raise ValueError(f"{name} requires exactly {size} values")
    return values


def _positive_floats(raw, name, size=None):
    """Parse and validate finite positive floating-point values."""
    values = _tuple(raw, float, name, size)
    if not values or any(
        not math.isfinite(value) or value <= 0.0 for value in values
    ):
        raise ValueError(f"{name} values must be positive and finite")
    return values


def _orthogonal(size, seed):
    """Build reproducible orthogonal mixing with a local random generator."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    q, r = torch.linalg.qr(torch.randn(size, size, generator=generator))
    signs = torch.sign(torch.diagonal(r))
    return (q * torch.where(signs == 0, 1.0, signs).unsqueeze(0)).float()


def _downsample_history(context, resolution):
    """Aggregate disjoint history cells onto the native grid of length L/r."""
    if context.ndim != 3:
        raise ValueError("History features must be a three-dimensional [B,L,D] tensor")
    batch, length, width = context.shape
    if length % resolution:
        raise ValueError("Resolution must divide the history length")
    cells = context.reshape(
        batch,
        length // resolution,
        resolution,
        width,
    )
    # sum/sqrt(r) approximately preserves feature energy when reducing resolution.
    return cells.sum(dim=2) / math.sqrt(float(resolution))


def _interpolate_native_trajectory(trajectory, horizon):
    """Linearly interpolate a native trajectory including z0 to the H+1 grid."""
    if trajectory.ndim != 3:
        raise ValueError("Trajectory must be a three-dimensional [B,T,D] tensor")
    if trajectory.shape[1] == horizon + 1:
        return trajectory
    return F.interpolate(
        trajectory.transpose(1, 2),
        size=horizon + 1,
        mode="linear",
        align_corners=True,
    ).transpose(1, 2)


"""Explicit operator construction and shared rollout."""


def _estimate_spectral_radius(operator, iterations=96):
    """Estimate the largest eigenvalue magnitude with normalized power iteration."""
    dimension = operator.shape[0]
    vector = torch.linspace(
        1.0,
        2.0,
        dimension,
        dtype=operator.dtype,
        device=operator.device,
    )
    vector = vector / vector.norm().clamp_min(1e-12)
    recent_log_scales = []
    for step in range(int(iterations)):
        updated = operator @ vector
        scale = updated.norm()
        if not torch.isfinite(scale) or scale <= 1e-12:
            return operator.new_tensor(0.0)
        vector = updated / scale
        if step >= max(0, int(iterations) - 16):
            recent_log_scales.append(torch.log(scale))
    return torch.exp(torch.stack(recent_log_scales).mean())


def _make_sparse_reservoir_operator(
    dimension,
    connection_density,
    spectral_radius,
    seed,
):
    """Build a sparse uniform random matrix and scale it to the target spectral radius.

connection_density is the nonzero fraction. The initialization follows the
FilippoMB Reservoir Computing implementation: random sparse topology, uniform
nonzero entries in [-0.5,0.5], and spectral-radius scaling. Local PyTorch random
generators and power iteration avoid changing global trainable-layer initialization."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    operator = None
    radius = None
    for _ in range(32):
        mask = torch.rand(
            dimension,
            dimension,
            generator=generator,
        ) < connection_density
        values = torch.rand(
            dimension,
            dimension,
            generator=generator,
        ) - 0.5
        candidate = values * mask
        candidate_radius = _estimate_spectral_radius(candidate)
        if torch.isfinite(candidate_radius) and candidate_radius > 1e-6:
            operator = candidate
            radius = candidate_radius
            break
    if operator is None:
        # Tiny, very sparse draws may be zero; use a reproducible diagonal fallback.
        signs = torch.where(
            torch.rand(dimension, generator=generator) < 0.5,
            -torch.ones(dimension),
            torch.ones(dimension),
        )
        operator = torch.diag(signs)
        radius = operator.new_tensor(1.0)
    return (float(spectral_radius) * operator / radius).float()


def _rollout_explicit_operators(initial_state, operators, steps):
    """Roll out explicit operators for native steps using z_next = K z."""
    if initial_state.ndim != 3 or operators.ndim != 3:
        raise ValueError("Explicit rollout requires three-dimensional states and operators")
    if operators.shape[1] != operators.shape[2] or tuple(
        initial_state.shape[1:]
    ) != (operators.shape[0], operators.shape[2]):
        raise ValueError("Initial state and explicit operator shapes do not match")
    if int(steps) < 0:
        raise ValueError("The number of rollout steps must be a nonnegative integer")

    state = initial_state
    trajectory = [state]
    for _ in range(int(steps)):
        state = torch.einsum("bqi,qoi->bqo", state, operators)
        trajectory.append(state)
    return torch.stack(trajectory, dim=1)


"""Analytic operator construction."""


class _AnalyticDynamics(nn.Module):
    """Construct history atoms and native-step damped rotations for one branch."""

    def __init__(
        self,
        seq_len,
        modal_dim,
        resolution,
        frequency_scale,
        half_lives,
        seed,
    ):
        """Precompute history envelopes, phases, orthogonal mixing and explicit operators."""
        super().__init__()
        history_length = seq_len // resolution
        pair_count = modal_dim // 2
        half_lives = torch.tensor(half_lives, dtype=torch.float32)
        decay_rates = math.log(2.0) / half_lives
        unique_frequency_count = max(1, seq_len // (2 * resolution))
        frequency_indices = torch.arange(pair_count) % unique_frequency_count
        angular_frequencies = (
            frequency_scale
            * 2.0
            * math.pi
            * frequency_indices.float()
            / float(seq_len)
        )

        cell_centers = (
            torch.arange(history_length).float() * resolution
            + 0.5 * (resolution - 1)
        )
        cell_ages = float(seq_len - 1) - cell_centers
        envelopes = torch.exp(
            -decay_rates[:, None, None] * cell_ages[None, :, None]
        ).expand(len(half_lives), history_length, pair_count)
        envelopes = envelopes / envelopes.norm(
            dim=1,
            keepdim=True,
        ).clamp_min(1e-12) / math.sqrt(float(seq_len))

        # K_r represents a native step of size r, requiring only H/r rollout steps.
        native_radii = torch.exp(-decay_rates * resolution)
        native_angles = angular_frequencies * resolution
        operators = torch.zeros(
            len(half_lives),
            modal_dim,
            modal_dim,
            dtype=torch.float32,
        )
        for pair_index, native_angle in enumerate(native_angles.tolist()):
            cosine = native_radii * math.cos(float(native_angle))
            sine = native_radii * math.sin(float(native_angle))
            index = 2 * pair_index
            operators[:, index, index] = cosine
            operators[:, index, index + 1] = -sine
            operators[:, index + 1, index] = sine
            operators[:, index + 1, index + 1] = cosine

        self.register_buffer("half_lives", half_lives)
        self.register_buffer("decay_rates", decay_rates)
        self.register_buffer("frequency_scale", torch.tensor(frequency_scale))
        self.register_buffer("frequency_indices", frequency_indices)
        self.register_buffer("angular_frequencies", angular_frequencies)
        self.register_buffer("native_radii", native_radii)
        self.register_buffer("operators", operators)
        self.register_buffer("cell_ages", cell_ages)
        self.register_buffer("history_envelopes", envelopes)
        self.register_buffer(
            "history_phases",
            cell_ages[:, None] * angular_frequencies[None, :],
        )
        self.register_buffer("mixing", _orthogonal(modal_dim, seed))


class _AnalyticOperatorGenerator(nn.Module):
    """Generate native-resolution trajectories from analytic states [B,Qa,Dm]."""

    def __init__(
        self,
        seq_len,
        latent_dim,
        modal_dim,
        resolution,
        frequency_scale,
        half_lives,
        selector_mode,
        selector_init,
        fixed_atom,
        seed,
    ):
        """Build analytic history compression, atom selection and explicit dynamics."""
        super().__init__()
        self.seq_len = int(seq_len)
        self.modal_dim = int(modal_dim)
        self.resolution = int(resolution)
        self.history_length = self.seq_len // self.resolution
        self.pair_count = self.modal_dim // 2
        self.atom_count = len(half_lives)
        self.input_projection = nn.Linear(latent_dim, modal_dim)
        self.dynamics = _AnalyticDynamics(
            seq_len,
            modal_dim,
            resolution,
            frequency_scale,
            half_lives,
            seed,
        )

        initial_weights = torch.tensor(selector_init, dtype=torch.float32)
        initial_weights = initial_weights[None, :].expand(
            self.pair_count,
            -1,
        ).clone()
        if selector_mode == "learned_per_pair":
            self.selector_logits = nn.Parameter(torch.log(initial_weights))
            self.register_buffer("fixed_weights", torch.empty(0))
        else:
            fixed_weights = torch.zeros_like(initial_weights)
            fixed_weights[:, fixed_atom] = 1.0
            self.register_buffer("fixed_weights", fixed_weights)
            self.register_parameter("selector_logits", None)

    def selector_weights(self):
        """Return fixed atom weights or softmax weights for each modal pair."""
        if self.selector_logits is None:
            return self.fixed_weights
        return torch.softmax(self.selector_logits, dim=-1)

    def _initial_state(self, context):
        """Construct analytic initial states [B,Qa,Dm] from native-resolution history."""
        # Project before aggregation to preserve the bias contribution at every original time point.
        cells = _downsample_history(
            self.input_projection(context),
            self.resolution,
        )
        batch = cells.shape[0]
        values = cells.reshape(
            batch,
            self.history_length,
            self.pair_count,
            2,
        )
        real, imaginary = values[..., 0], values[..., 1]
        cosine = torch.cos(self.dynamics.history_phases)[None, None, :, :]
        sine = torch.sin(self.dynamics.history_phases)[None, None, :, :]
        envelope = self.dynamics.history_envelopes[None, :, :, :]
        real_state = (
            envelope * (cosine * real[:, None] - sine * imaginary[:, None])
        ).sum(dim=2)
        imaginary_state = (
            envelope * (sine * real[:, None] + cosine * imaginary[:, None])
        ).sum(dim=2)
        return torch.stack((real_state, imaginary_state), dim=-1).reshape(
            batch,
            self.atom_count,
            self.modal_dim,
        )

    def forward(self, context, horizon, return_aux=False):
        """Roll out H/r steps and interpolate the selected trajectory to the H+1 grid."""
        native_steps = int(horizon) // self.resolution
        initial_state = self._initial_state(context)
        native_bank = _rollout_explicit_operators(
            initial_state,
            self.dynamics.operators,
            native_steps,
        )
        native_pairs = native_bank.reshape(
            context.shape[0],
            native_steps + 1,
            self.atom_count,
            self.pair_count,
            2,
        )
        native_selected = torch.einsum(
            "btqpc,pq->btpc",
            native_pairs,
            self.selector_weights(),
        ).reshape(context.shape[0], native_steps + 1, self.modal_dim)
        native_selected = F.linear(native_selected, self.dynamics.mixing)
        full_trajectory = _interpolate_native_trajectory(
            native_selected,
            int(horizon),
        )
        if not return_aux:
            return full_trajectory, None
        return full_trajectory, {
            "initial_state": initial_state,
            "native_trajectory": native_bank,
            "native_selected": native_selected,
            "native_steps": native_steps,
        }

    def dynamics_diagnostics(self):
        """Export analytic operator diagnostics and native step counts."""
        radii = self.dynamics.native_radii.detach().cpu()
        return {
            "operator_type": "analytic_damped_rotation",
            "resolution": self.resolution,
            "operator_count": self.atom_count,
            "operator_dimension": self.modal_dim,
            "native_step_spectral_radii": radii.tolist(),
            "strictly_contractive": bool((radii < 1.0).all()),
        }


"""Reservoir operator construction."""


class _ReservoirOperatorGenerator(nn.Module):
    """Generate linear sparse reservoir trajectories from states [B,Qr,Dr]."""

    def __init__(
        self,
        seq_len,
        latent_dim,
        modal_dim,
        resolution,
        reservoir_dim,
        reservoir_count,
        spectral_radius,
        connection_density,
        seed,
    ):
        """Build shared input projection, history weights, independent operators and state adapter."""
        super().__init__()
        self.seq_len = int(seq_len)
        self.resolution = int(resolution)
        self.history_length = self.seq_len // self.resolution
        self.reservoir_dim = int(reservoir_dim)
        self.reservoir_count = int(reservoir_count)
        self.spectral_radius = float(spectral_radius)
        self.connection_density = float(connection_density)

        self.input_projection = nn.Linear(
            latent_dim,
            self.reservoir_dim,
            bias=False,
        )
        generator = torch.Generator(device="cpu").manual_seed(int(seed) + 97)
        temporal_weights = torch.randn(
            self.reservoir_count,
            self.history_length,
            self.reservoir_dim,
            generator=generator,
        )
        temporal_weights /= math.sqrt(float(self.history_length))
        self.temporal_weights = nn.Parameter(temporal_weights)

        operators = torch.stack([
            _make_sparse_reservoir_operator(
                self.reservoir_dim,
                self.connection_density,
                self.spectral_radius,
                int(seed) + 1009 * member,
            )
            for member in range(self.reservoir_count)
        ])
        self.register_buffer("operators", operators)
        self.member_logits = nn.Parameter(torch.zeros(
            self.reservoir_dim,
            self.reservoir_count,
        ))
        self.state_adapter = nn.Linear(self.reservoir_dim, modal_dim)

    def member_weights(self):
        """Return member-selection weights [Dr,Qr], normalized per reservoir coordinate."""
        return torch.softmax(self.member_logits, dim=-1)

    def _initial_state(self, context):
        """Construct reservoir initial states [B,Qr,Dr] using ordered history weights."""
        cells = _downsample_history(context, self.resolution)
        projected = self.input_projection(cells)
        weights = self.temporal_weights / self.temporal_weights.norm(
            dim=1,
            keepdim=True,
        ).clamp_min(1e-8)
        return torch.einsum("blr,qlr->bqr", projected, weights)

    def forward(self, context, horizon, return_aux=False):
        """Roll out independent reservoirs and restore the modal dimension and full time grid."""
        native_steps = int(horizon) // self.resolution
        initial_state = self._initial_state(context)
        native_bank = _rollout_explicit_operators(
            initial_state,
            self.operators,
            native_steps,
        )
        native_selected = torch.einsum(
            "btqr,rq->btr",
            native_bank,
            self.member_weights(),
        ) * math.sqrt(float(self.reservoir_count))
        native_modal = self.state_adapter(native_selected)
        full_trajectory = _interpolate_native_trajectory(
            native_modal,
            int(horizon),
        )
        if not return_aux:
            return full_trajectory, None
        return full_trajectory, {
            "initial_state": initial_state,
            "native_trajectory": native_bank,
            "native_selected": native_selected,
            "native_steps": native_steps,
        }

    def dynamics_diagnostics(self):
        """Export sparse operator radii, connection densities and the linear update rule."""
        radii = [
            float(_estimate_spectral_radius(operator.detach().cpu()))
            for operator in self.operators
        ]
        densities = [
            float(torch.count_nonzero(operator) / operator.numel())
            for operator in self.operators
        ]
        return {
            "operator_type": "sparse_uniform_linear_reservoir",
            "resolution": self.resolution,
            "operator_count": self.reservoir_count,
            "operator_dimension": self.reservoir_dim,
            "target_spectral_radius": self.spectral_radius,
            "estimated_spectral_radii": radii,
            "connection_densities": densities,
            "strictly_contractive": bool(max(radii) < 1.0),
            "update_rule": "z_next = K z",
        }


"""V4 temporal feature encoder."""


class _CausalBlock(nn.Module):
    """Residual causal temporal convolution block for history lifting."""

    def __init__(self, width, dilation, dropout):
        """Build a normalized dilated causal convolution block."""
        super().__init__()
        self.padding = 2 * dilation
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width,
            width,
            kernel_size=3,
            dilation=dilation,
            padding=self.padding,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """Apply causal convolution while preserving sequence length."""
        residual = x
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x = self.conv(x)[..., :-self.padding]
        return residual + self.dropout(F.gelu(x))


class _TemporalBlock(nn.Module):
    """Length-preserving residual temporal convolution block for decoding."""

    def __init__(self, width, dilation, dropout):
        """Build a normalized dilated decoder convolution block."""
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width,
            width,
            kernel_size=5,
            dilation=dilation,
            padding=2 * dilation,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """Transform a [B,T,D] sequence and add the residual input."""
        residual = x
        x = self.norm(x).transpose(1, 2)
        x = self.conv(x).transpose(1, 2)
        return residual + self.dropout(F.gelu(x))


class _RawTCN5(nn.Module):
    """Five-layer causal lifting encoder that preserves raw observations."""

    def __init__(self, seq_len, channels, lift_dim, dropout):
        """Build the input projection and five causal convolutions with distinct dilations."""
        super().__init__()
        self.seq_len = seq_len
        self.channels = channels
        self.projection = nn.Conv1d(channels, lift_dim, kernel_size=1)
        self.blocks = nn.Sequential(*[
            _CausalBlock(lift_dim, dilation, dropout)
            for dilation in (1, 2, 4, 8, 16)
        ])
        self.norm = nn.LayerNorm(lift_dim)

    def forward(self, x):
        """Concatenate raw observations with learned causal temporal features."""
        expected = (self.seq_len, self.channels)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"RawTCN5 expected [B,{expected[0]},{expected[1]}]")
        features = self.blocks(self.projection(x.transpose(1, 2)))
        return torch.cat((x, self.norm(features.transpose(1, 2))), dim=-1)


"""Branch prediction decoder."""


class _BranchDecoderStage(nn.Module):
    """Map modal trajectories to branch decoder features without the output head."""

    def __init__(self, modal_dim, decoder_dim, dropout, norm_mode):
        """Build normalization, dimension projection and two temporal residual blocks."""
        super().__init__()
        self.norm_mode = norm_mode
        self.norm = nn.LayerNorm(modal_dim)
        if norm_mode == "h0rms":
            self.norm.requires_grad_(False)
        self.projection = nn.Linear(modal_dim, decoder_dim)
        self.blocks = nn.Sequential(
            _TemporalBlock(decoder_dim, 1, dropout),
            _TemporalBlock(decoder_dim, 2, dropout),
        )

    def forward(self, x):
        """Decode state trajectories into temporal features for the output head."""
        if self.norm_mode == "layernorm":
            x = self.norm(x)
        else:
            scale = x[:, :1].square().mean(dim=-1, keepdim=True)
            x = x / scale.add(self.norm.eps).sqrt()
        return self.blocks(self.projection(x))


"""Cross-branch residual correction."""


class _CorrectionHead(nn.Module):
    """Fuse active branches and predict a correction with a zero-initialized output layer."""

    DIM = 96
    HEADS = 6
    FFN_DIM = 512

    def __init__(self, modal_dim, channels, dropout, branch_count):
        """Build cross-branch attention, attention pooling and temporal correction convolutions."""
        super().__init__()
        self.projection = nn.Linear(modal_dim, self.DIM)
        with torch.no_grad():
            self.projection.weight.zero_()
            diagonal = min(modal_dim, self.DIM)
            self.projection.weight[:diagonal, :diagonal].copy_(
                torch.eye(diagonal)
            )
            self.projection.bias.zero_()
        self.scale_position = nn.Parameter(
            torch.zeros(1, branch_count, self.DIM)
        )
        self.scale_attention = nn.MultiheadAttention(
            self.DIM,
            self.HEADS,
            dropout=dropout,
            batch_first=True,
        )
        self.scale_norm1 = nn.LayerNorm(self.DIM)
        self.scale_norm2 = nn.LayerNorm(self.DIM)
        self.scale_ffn = nn.Sequential(
            nn.Linear(self.DIM, self.FFN_DIM),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.FFN_DIM, self.DIM),
        )
        self.pool_query = nn.Parameter(torch.randn(1, 1, self.DIM) * 0.02)
        self.pool_attention = nn.MultiheadAttention(
            self.DIM,
            self.HEADS,
            dropout=dropout,
            batch_first=True,
        )
        self.pool_norm = nn.LayerNorm(self.DIM)
        self.temporal = nn.Sequential(*[
            _TemporalBlock(self.DIM, dilation, dropout)
            for dilation in (1, 2, 4, 8)
        ])
        self.output = nn.Sequential(
            nn.Linear(self.DIM, self.FFN_DIM),
            nn.GELU(),
            nn.Linear(self.FFN_DIM, channels),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, branch_states, branch_indices):
        """Fuse active branches while preserving their identities in the full branch table."""
        batch, horizon, active_count, _ = branch_states.shape
        hidden = self.projection(branch_states).reshape(
            batch * horizon,
            active_count,
            self.DIM,
        )
        hidden = hidden + self.scale_position[:, branch_indices, :]
        attended, _ = self.scale_attention(
            hidden,
            hidden,
            hidden,
            need_weights=False,
        )
        hidden = self.scale_norm1(hidden + attended)
        hidden = self.scale_norm2(hidden + self.scale_ffn(hidden))
        query = self.pool_query.expand(batch * horizon, -1, -1)
        pooled, _ = self.pool_attention(
            query,
            hidden,
            hidden,
            need_weights=False,
        )
        pooled = self.pool_norm(pooled.squeeze(1)).reshape(
            batch,
            horizon,
            self.DIM,
        )
        return self.output(self.temporal(pooled))


"""EchoKoop main model."""


class Model(nn.Module):
    """EchoKoop with operator type, branches and native grids fixed at initialization."""

    MODEL_NAME = "EchoKoop"
    DEFAULT_BRANCH_NAMES = ("fine", "mid", "coarse")
    DEFAULT_HALF_LIVES = (24.0, 96.0, 360.0, 1440.0, 5760.0, 23040.0)
    DEFAULT_SELECTOR_INIT = (0.025, 0.075, 0.30, 0.25, 0.20, 0.15)

    def __init__(self, configs):
        """Parse configuration and instantiate the chosen operators and active branches once."""
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.channels = int(configs.enc_in)
        if self.seq_len not in (12, 96) or self.pred_len <= 0:
            raise ValueError(
                f"{self.MODEL_NAME} requires seq_len in (12, 96) and pred_len > 0"
            )

        self.resolutions = _tuple(
            getattr(configs, "echokoop_resolutions", "1,2,4"),
            int,
            "echokoop_resolutions",
        )
        if not self.resolutions or self.resolutions[0] != 1 or any(
            right <= left
            for left, right in zip(self.resolutions, self.resolutions[1:])
        ) or any(
            value < 1
            or self.seq_len % value
            or self.pred_len % value
            for value in self.resolutions
        ):
            raise ValueError(
                "echokoop_resolutions must increase from 1 and divide seq_len/pred_len"
            )
        branch_count = len(self.resolutions)
        self.branch_names = self._parse_branch_names(configs, branch_count)
        self._active_branches = self._parse_active_branches(configs)

        self.lift_dim = int(getattr(configs, "echokoop_lift_dim", 256))
        self.modal_dim = int(getattr(configs, "echokoop_modal_dim", 96))
        self.decoder_dim = int(getattr(configs, "echokoop_decoder_dim", 96))
        if min(self.lift_dim, self.modal_dim, self.decoder_dim) <= 0:
            raise ValueError("echokoop dimensions must be positive")
        dropout = float(getattr(configs, "dropout", 0.1))
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        norm_mode = str(
            getattr(configs, "echokoop_decoder_norm", "layernorm")
        ).lower().replace("_", "")
        if norm_mode not in ("layernorm", "h0rms"):
            raise ValueError("echokoop_decoder_norm must be layernorm or h0rms")
        head_gain = float(getattr(
            configs,
            "echokoop_decoder_head_gain",
            5e-3,
        ))
        if not math.isfinite(head_gain) or head_gain <= 0.0:
            raise ValueError("echokoop_decoder_head_gain must be positive")

        self.operator_mode = str(getattr(
            configs,
            "echokoop_operator_mode",
            "analytic",
        )).strip().lower()
        if self.operator_mode not in ("analytic", "reservoir"):
            raise ValueError("echokoop_operator_mode must be analytic or reservoir")

        self.encoder = _RawTCN5(
            self.seq_len,
            self.channels,
            self.lift_dim,
            dropout,
        )
        latent_dim = self.channels + self.lift_dim
        if self.operator_mode == "analytic":
            branches = self._build_analytic_branches(configs, latent_dim)
        else:
            branches = self._build_reservoir_branches(configs, latent_dim)
        self.branches = nn.ModuleDict(branches)

        # Create all decoder stages before output heads to preserve parameter initialization order.
        self.decoder_stages = nn.ModuleDict({
            name: _BranchDecoderStage(
                self.modal_dim,
                self.decoder_dim,
                dropout,
                norm_mode,
            )
            for name in self.branch_names
        })
        self.output_heads = nn.ModuleDict({
            name: nn.Linear(self.decoder_dim, self.channels, bias=False)
            for name in self.branch_names
        })
        for output_head in self.output_heads.values():
            nn.init.xavier_uniform_(output_head.weight, gain=head_gain)
        self.correction = _CorrectionHead(
            self.modal_dim,
            self.channels,
            dropout,
            branch_count,
        )

    def _parse_branch_names(self, configs, branch_count):
        """Parse complete branch names, requiring nonempty unique names."""
        raw_names = str(getattr(configs, "echokoop_branch_names", "")).strip()
        if raw_names:
            names = _tuple(
                raw_names,
                str,
                "echokoop_branch_names",
                branch_count,
            )
        elif branch_count == len(self.DEFAULT_BRANCH_NAMES):
            names = self.DEFAULT_BRANCH_NAMES
        else:
            names = tuple(f"resolution_{value}" for value in self.resolutions)
        if any(not name or "." in name for name in names):
            raise ValueError("branch names must be non-empty and cannot contain '.'")
        if len(set(names)) != branch_count:
            raise ValueError("echokoop_branch_names must be unique")
        return names

    def _parse_active_branches(self, configs):
        """Select active branches at initialization without a training-time mutation interface."""
        raw = str(getattr(configs, "echokoop_active_branches", "all")).strip()
        requested = (
            self.branch_names
            if raw.lower() in ("", "all")
            else tuple(item.strip() for item in raw.split(","))
        )
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("active branches must be a non-empty unique subset")
        unknown = tuple(name for name in requested if name not in self.branch_names)
        if unknown:
            raise ValueError(f"unknown active branches: {unknown}")
        selected = set(requested)
        return tuple(name for name in self.branch_names if name in selected)

    def _build_analytic_branches(self, configs, latent_dim):
        """Read analytic-only settings and construct damped-rotation branches."""
        if self.modal_dim % 2:
            raise ValueError("analytic mode requires an even echokoop_modal_dim")
        branch_count = len(self.branch_names)
        frequency_scales = _positive_floats(
            getattr(configs, "echokoop_frequency_scales", "1,1,1"),
            "echokoop_frequency_scales",
            branch_count,
        )
        if any(value > 1.0 for value in frequency_scales):
            raise ValueError("echokoop_frequency_scales must lie in (0, 1]")
        half_lives = _positive_floats(
            getattr(
                configs,
                "echokoop_half_lives",
                ",".join(map(str, self.DEFAULT_HALF_LIVES)),
            ),
            "echokoop_half_lives",
        )
        if len(half_lives) < 2 or any(
            right <= left for left, right in zip(half_lives, half_lives[1:])
        ):
            raise ValueError("echokoop_half_lives must be strictly increasing")
        selector_mode = str(getattr(
            configs,
            "echokoop_selector_mode",
            "learned_per_pair",
        )).strip().lower()
        if selector_mode not in ("fixed_branch", "learned_per_pair"):
            raise ValueError("invalid echokoop_selector_mode")
        default_init = (
            self.DEFAULT_SELECTOR_INIT
            if len(half_lives) == len(self.DEFAULT_SELECTOR_INIT)
            else (1.0,) * len(half_lives)
        )
        selector_init = _positive_floats(
            getattr(
                configs,
                "echokoop_selector_init",
                ",".join(map(str, default_init)),
            ),
            "echokoop_selector_init",
            len(half_lives),
        )
        total = sum(selector_init)
        selector_init = tuple(value / total for value in selector_init)
        fixed_indices = _tuple(
            getattr(configs, "echokoop_fixed_branch_indices", "2,3,4"),
            int,
            "echokoop_fixed_branch_indices",
            branch_count,
        )
        if any(index < 0 or index >= len(half_lives) for index in fixed_indices):
            raise ValueError("echokoop_fixed_branch_indices are outside the dictionary")
        return {
            name: _AnalyticOperatorGenerator(
                self.seq_len,
                latent_dim,
                self.modal_dim,
                self.resolutions[index],
                frequency_scales[index],
                half_lives,
                selector_mode,
                selector_init,
                fixed_indices[index],
                4201 + index,
            )
            for index, name in enumerate(self.branch_names)
        }

    def _build_reservoir_branches(self, configs, latent_dim):
        """Read reservoir-only settings and construct linear multi-operator branches."""
        reservoir_dim = int(getattr(configs, "echokoop_reservoir_dim", 1024))
        reservoir_count = int(getattr(
            configs,
            "echokoop_reservoir_count",
            2,
        ))
        connection_density = float(getattr(
            configs,
            "echokoop_reservoir_sparsity",
            0.1,
        ))
        spectral_radius = float(getattr(
            configs,
            "echokoop_reservoir_spectral_radius",
            0.99,
        ))
        if reservoir_dim <= 0 or reservoir_count <= 0:
            raise ValueError("reservoir_dim and reservoir_count must be positive")
        if not math.isfinite(connection_density) or not (
            0.0 < connection_density <= 1.0
        ):
            raise ValueError("reservoir_sparsity is the nonzero density in (0, 1]")
        if not math.isfinite(spectral_radius) or not (
            0.0 < spectral_radius <= 1.0
        ):
            raise ValueError("reservoir_spectral_radius must lie in (0, 1]")
        self.reservoir_dim = reservoir_dim
        self.reservoir_count = reservoir_count
        return {
            name: _ReservoirOperatorGenerator(
                self.seq_len,
                latent_dim,
                self.modal_dim,
                self.resolutions[index],
                reservoir_dim,
                reservoir_count,
                spectral_radius,
                connection_density,
                14201 + 10000 * index,
            )
            for index, name in enumerate(self.branch_names)
        }

    @property
    def active_branches(self):
        """Return the ordered active branches fixed at model initialization."""
        return self._active_branches

    def forecast(self, x_enc, return_aux=False, target=None):
        """Predict the next pred_len time points with the fixed active branches."""
        del target
        expected = (self.seq_len, self.channels)
        if x_enc.ndim != 3 or tuple(x_enc.shape[1:]) != expected:
            raise ValueError(
                f"{self.MODEL_NAME} expected [B,{expected[0]},{expected[1]}]"
            )
        anchor = x_enc[:, -1:, :]
        context = self.encoder(x_enc - anchor)
        branch_states = {}
        branch_outputs = {}
        dynamics = {}
        for name in self.active_branches:
            state, branch_dynamics = self.branches[name](
                context,
                self.pred_len,
                return_aux,
            )
            branch_states[name] = state
            features = self.decoder_stages[name](state)
            branch_outputs[name] = self.output_heads[name](features)
            if return_aux:
                dynamics[name] = branch_dynamics

        residual_with_h0 = torch.stack(
            tuple(branch_outputs.values()),
            dim=0,
        ).sum(dim=0)
        base_prediction = anchor + residual_with_h0[:, 1:, :]
        correction_input = torch.stack([
            branch_states[name][:, 1:, :] for name in self.active_branches
        ], dim=2)
        branch_indices = tuple(
            self.branch_names.index(name) for name in self.active_branches
        )
        prediction = base_prediction + self.correction(
            correction_input,
            branch_indices,
        )
        if not return_aux:
            return prediction
        return {
            "prediction": prediction,
            "operator_mode": self.operator_mode,
            "active_branches": self.active_branches,
            "dynamics": dynamics,
        }

    def forward(
        self,
        x_enc,
        x_mark_enc=None,
        x_dec=None,
        x_mark_dec=None,
        mask=None,
        return_aux=False,
        target=None,
    ):
        """Provide the Time-Series-Library-compatible calling interface."""
        del x_mark_enc, x_dec, x_mark_dec, mask
        return self.forecast(x_enc, return_aux=return_aux, target=target)

    def export_dynamics_diagnostics(self):
        """Export diagnostics for the current fixed operators."""
        return {
            "model_name": self.MODEL_NAME,
            "operator_mode": self.operator_mode,
            "branches": {
                name: {
                    "active": name in self.active_branches,
                    "native_rollout_steps": self.pred_len // resolution,
                    **self.branches[name].dynamics_diagnostics(),
                }
                for name, resolution in zip(self.branch_names, self.resolutions)
            },
        }
