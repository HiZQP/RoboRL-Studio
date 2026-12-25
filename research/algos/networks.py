"""Neural network primitives for RL-Lab v3: Normalizer, MLP, GRU, History CNN, Export Wrappers."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal


def _get_activation(name: str) -> nn.Module:
    key = (name or "elu").lower()
    if key == "elu":
        return nn.ELU()
    if key == "relu":
        return nn.ReLU()
    if key in ("silu", "swish"):
        return nn.SiLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "gelu":
        return nn.GELU()
    if key == "leaky_relu":
        return nn.LeakyReLU(0.1)
    raise ValueError(f"Unsupported activation: {name}")


def _orthogonal_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class EmpiricalNormalizer(nn.Module):
    """GPU running mean/variance normalizer with selective column-name transfer support."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-2,
        clip: float = 10.0,
        until: int | None = None,
        *,
        norm_eps: float | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps if norm_eps is None else norm_eps)
        self.clip = float(clip)
        self.until = until
        self.register_buffer("_mean", torch.zeros(1, self.dim, dtype=torch.float32))
        self.register_buffer("_var", torch.ones(1, self.dim, dtype=torch.float32))
        self.register_buffer("_std", torch.ones(1, self.dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))

    @property
    def mean(self) -> torch.Tensor:
        return self._mean

    @property
    def var(self) -> torch.Tensor:
        return self._var

    @property
    def std(self) -> torch.Tensor:
        return self._std

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        flat = x.detach().reshape(-1, self.dim).to(dtype=torch.float32)
        batch_count = flat.shape[0]
        if self.until is not None and float(self.count.item()) >= float(self.until):
            return
        batch_mean = flat.mean(dim=0, keepdim=True)
        batch_var = flat.var(dim=0, unbiased=False, keepdim=True)

        old_count = float(self.count.item())
        new_count = old_count + float(batch_count)
        if old_count == 0.0:
            self._mean.copy_(batch_mean)
            self._var.copy_(batch_var)
        else:
            delta = batch_mean - self._mean
            w_new = float(batch_count) / new_count
            self._mean.add_(delta * w_new)
            m_a = self._var * old_count
            m_b = batch_var * float(batch_count)
            m2 = m_a + m_b + (delta * delta) * (old_count * float(batch_count) / new_count)
            self._var.copy_(m2 / new_count)
        self._var.clamp_(min=1e-6)
        self._std.copy_(torch.sqrt(self._var + self.eps))
        self.count.fill_(new_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self._mean) / (self._std + self.eps)
        if self.clip > 0.0:
            out = torch.clamp(out, -self.clip, self.clip)
        return out

    def forward(self, x: torch.Tensor, update: bool = False) -> torch.Tensor:
        if update and self.training:
            self.update(x)
        return self.normalize(x)

    @torch.no_grad()
    def copy_columns_from(
        self,
        src_state: dict[str, torch.Tensor],
        src_indices: Sequence[int],
        dst_indices: Sequence[int],
        prefix: str = "",
    ) -> int:
        """Selectively copy running stats columns by index mapping (used in name-based transfer)."""
        mean_key = f"{prefix}_mean"
        var_key = f"{prefix}_var"
        std_key = f"{prefix}_std"
        cnt_key = f"{prefix}count"
        if mean_key not in src_state or var_key not in src_state:
            return 0
        src_mean = src_state[mean_key].to(device=self._mean.device, dtype=self._mean.dtype).reshape(1, -1)
        src_var = src_state[var_key].to(device=self._var.device, dtype=self._var.dtype).reshape(1, -1)
        src_std = (
            src_state[std_key].to(device=self._std.device, dtype=self._std.dtype).reshape(1, -1)
            if std_key in src_state
            else torch.sqrt(src_var.clamp(min=1e-6) + self.eps)
        )
        copied = 0
        for s_i, d_i in zip(src_indices, dst_indices):
            if 0 <= s_i < src_mean.shape[1] and 0 <= d_i < self.dim:
                self._mean[0, d_i] = src_mean[0, s_i]
                self._var[0, d_i] = src_var[0, s_i]
                self._std[0, d_i] = src_std[0, s_i]
                copied += 1
        if cnt_key in src_state and copied > 0:
            self.count.copy_(src_state[cnt_key].to(device=self.count.device, dtype=self.count.dtype))
        return copied


class HistoryCNNEncoder(nn.Module):
    """Optional 1D-CNN encoder over temporal observation windows [B, T, C] -> [B, out_dim]."""

    def __init__(
        self,
        in_channels: int,
        history_len: int,
        hidden_channels: Sequence[int] = (32, 32),
        kernel_size: int = 3,
        out_dim: int = 32,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.history_len = int(history_len)
        self.out_dim = int(out_dim)
        layers: list[nn.Module] = []
        c_in = self.in_channels
        for c_out in hidden_channels:
            k = min(int(kernel_size), max(1, self.history_len))
            pad = k // 2
            layers.append(nn.Conv1d(c_in, int(c_out), kernel_size=k, padding=pad))
            layers.append(_get_activation(activation))
            c_in = int(c_out)
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.Linear(c_in * self.history_len, self.out_dim),
            _get_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.reshape(x.shape[0], self.history_len, self.in_channels)
        h = x.transpose(1, 2)  # [B, C, T]
        h = self.conv(h)
        h = h.reshape(h.shape[0], -1)
        return self.proj(h)


class MLPExportWrapper(nn.Module):
    """Pure tensor-in / tensor-out inference wrapper for ONNX & TorchScript export."""

    def __init__(self, policy: "ActorCriticMLP") -> None:
        super().__init__()
        self.actor_norm = policy.actor_norm
        self.actor = policy.actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.actor_norm.normalize(obs) if self.actor_norm is not None else obs
        return self.actor(x)


class GRUExportWrapper(nn.Module):
    """Pure single-step (obs, h_in) -> (action, h_out) wrapper for ONNX & TorchScript export."""

    def __init__(self, policy: "ActorCriticGRU") -> None:
        super().__init__()
        self.actor_norm = policy.actor_norm
        self.actor_in = policy.actor_in
        self.actor_in_act = policy.actor_in_act
        self.actor_rnn = policy.actor_rnn
        self.actor_head = policy.actor_head

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.actor_norm.normalize(obs) if self.actor_norm is not None else obs
        feat = self.actor_in_act(self.actor_in(x)).unsqueeze(0)  # [1, B, H]
        rnn_out, h_out = self.actor_rnn(feat, h_in)
        action = self.actor_head(rnn_out.squeeze(0))
        return action, h_out


class ActorCriticMLP(nn.Module):
    """Asymmetric Actor-Critic MLP with EmpiricalNormalizer and diagonal Gaussian actions."""

    is_recurrent: bool = False

    def __init__(
        self,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int] = (256, 128, 64),
        activation: str = "elu",
        init_noise_std: float = 0.25,
        min_noise_std: float = 0.05,
        max_noise_std: float = 1.5,
        empirical_norm: bool = True,
        critic_hidden_dims: Sequence[int] | None = None,
        norm_eps: float = 1e-2,
    ) -> None:
        super().__init__()
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(critic_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.critic_hidden_dims = (
            tuple(int(h) for h in critic_hidden_dims) if critic_hidden_dims is not None else self.hidden_dims
        )
        self.activation_name = str(activation)
        self.init_noise_std = float(init_noise_std)
        self.min_noise_std = float(min_noise_std)
        self.max_noise_std = float(max_noise_std)
        self.empirical_norm = bool(empirical_norm)
        self.norm_eps = float(norm_eps)

        self.actor_norm = EmpiricalNormalizer(self.actor_dim, eps=self.norm_eps) if self.empirical_norm else None
        self.critic_norm = EmpiricalNormalizer(self.critic_dim, eps=self.norm_eps) if self.empirical_norm else None

        self.actor = self._build_mlp(self.actor_dim, self.action_dim, self.hidden_dims, activation, out_gain=0.01)
        self.critic = self._build_mlp(self.critic_dim, 1, self.critic_hidden_dims, activation, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), math.log(max(self.init_noise_std, 1e-4))))

    @staticmethod
    def _build_mlp(
        in_dim: int,
        out_dim: int,
        hidden_dims: Sequence[int],
        activation: str,
        out_gain: float,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            lin = nn.Linear(prev, h)
            _orthogonal_init(lin, gain=math.sqrt(2.0))
            layers.append(lin)
            layers.append(_get_activation(activation))
            prev = h
        out_lin = nn.Linear(prev, out_dim)
        _orthogonal_init(out_lin, gain=out_gain)
        layers.append(out_lin)
        return nn.Sequential(*layers)

    def config_dict(self) -> dict[str, Any]:
        return {
            "arch": "mlp",
            "actor_dim": self.actor_dim,
            "critic_dim": self.critic_dim,
            "action_dim": self.action_dim,
            "hidden_dims": list(self.hidden_dims),
            "critic_hidden_dims": list(self.critic_hidden_dims),
            "activation": self.activation_name,
            "init_noise_std": self.init_noise_std,
            "min_noise_std": self.min_noise_std,
            "max_noise_std": self.max_noise_std,
            "empirical_norm": self.empirical_norm,
            "norm_eps": self.norm_eps,
        }

    @property
    def std(self) -> torch.Tensor:
        log_min = math.log(max(self.min_noise_std, 1e-5))
        log_max = math.log(max(self.max_noise_std, self.min_noise_std + 1e-5))
        return torch.exp(torch.clamp(self.log_std, log_min, log_max))

    def _norm_actor(self, obs: torch.Tensor, update: bool = False) -> torch.Tensor:
        return self.actor_norm(obs, update=update) if self.actor_norm is not None else obs

    def _norm_critic(self, obs: torch.Tensor, update: bool = False) -> torch.Tensor:
        return self.critic_norm(obs, update=update) if self.critic_norm is not None else obs

    def init_hidden(self, batch_size: int, device: torch.device) -> None:
        return None

    def reset_hidden(self, hidden: Any, dones: torch.Tensor) -> None:
        return None

    def act(
        self,
        actor_obs: torch.Tensor,
        deterministic: bool = False,
        hidden: Any = None,
        update_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        x = self._norm_actor(actor_obs, update=update_norm)
        mean = self.actor(x)
        std = self.std.expand_as(mean)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean, std, None

    def act_inference(self, actor_obs: torch.Tensor, hidden: Any = None) -> torch.Tensor:
        x = self._norm_actor(actor_obs, update=False)
        return self.actor(x)

    def evaluate_critic(
        self,
        critic_obs: torch.Tensor,
        hidden: Any = None,
        update_norm: bool = False,
    ) -> tuple[torch.Tensor, None]:
        x = self._norm_critic(critic_obs, update=update_norm)
        return self.critic(x).squeeze(-1), None

    def evaluate_actions(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_a = self._norm_actor(actor_obs, update=False)
        x_c = self._norm_critic(critic_obs, update=False)
        mean = self.actor(x_a)
        std = self.std.expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic(x_c).squeeze(-1)
        return log_prob, entropy, values, mean, std

    def export_module(self) -> MLPExportWrapper:
        wrapper = MLPExportWrapper(self)
        wrapper.eval()
        return wrapper


class ActorCriticGRU(nn.Module):
    """Asymmetric Recurrent (GRU) Actor-Critic with clean done-masking and ONNX/TS export."""

    is_recurrent: bool = True

    def __init__(
        self,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        rnn_hidden: int = 128,
        rnn_layers: int = 1,
        mlp_dims: Sequence[int] = (128, 64),
        activation: str = "elu",
        init_noise_std: float = 0.25,
        min_noise_std: float = 0.05,
        max_noise_std: float = 1.5,
        empirical_norm: bool = True,
        critic_hidden_dims: Sequence[int] | None = None,
        norm_eps: float = 1e-2,
    ) -> None:
        super().__init__()
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(critic_dim)
        self.action_dim = int(action_dim)
        self.rnn_hidden = int(rnn_hidden)
        self.rnn_layers = int(rnn_layers)
        self.mlp_dims = tuple(int(h) for h in mlp_dims)
        self.critic_hidden_dims = (
            tuple(int(h) for h in critic_hidden_dims) if critic_hidden_dims is not None else self.mlp_dims
        )
        self.activation_name = str(activation)
        self.init_noise_std = float(init_noise_std)
        self.min_noise_std = float(min_noise_std)
        self.max_noise_std = float(max_noise_std)
        self.empirical_norm = bool(empirical_norm)
        self.norm_eps = float(norm_eps)

        self.actor_norm = EmpiricalNormalizer(self.actor_dim, eps=self.norm_eps) if self.empirical_norm else None
        self.critic_norm = EmpiricalNormalizer(self.critic_dim, eps=self.norm_eps) if self.empirical_norm else None

        self.actor_in = nn.Linear(self.actor_dim, self.rnn_hidden)
        _orthogonal_init(self.actor_in, gain=math.sqrt(2.0))
        self.actor_in_act = _get_activation(activation)
        self.actor_rnn = nn.GRU(self.rnn_hidden, self.rnn_hidden, num_layers=self.rnn_layers)
        self.actor_head = ActorCriticMLP._build_mlp(
            self.rnn_hidden, self.action_dim, self.mlp_dims, activation, out_gain=0.01
        )

        self.critic_in = nn.Linear(self.critic_dim, self.rnn_hidden)
        _orthogonal_init(self.critic_in, gain=math.sqrt(2.0))
        self.critic_in_act = _get_activation(activation)
        self.critic_rnn = nn.GRU(self.rnn_hidden, self.rnn_hidden, num_layers=self.rnn_layers)
        self.critic_head = ActorCriticMLP._build_mlp(
            self.rnn_hidden, 1, self.critic_hidden_dims, activation, out_gain=1.0
        )

        self.log_std = nn.Parameter(torch.full((self.action_dim,), math.log(max(self.init_noise_std, 1e-4))))

    def config_dict(self) -> dict[str, Any]:
        return {
            "arch": "gru",
            "actor_dim": self.actor_dim,
            "critic_dim": self.critic_dim,
            "action_dim": self.action_dim,
            "rnn_hidden": self.rnn_hidden,
            "rnn_layers": self.rnn_layers,
            "mlp_dims": list(self.mlp_dims),
            "critic_hidden_dims": list(self.critic_hidden_dims),
            "activation": self.activation_name,
            "init_noise_std": self.init_noise_std,
            "min_noise_std": self.min_noise_std,
            "max_noise_std": self.max_noise_std,
            "empirical_norm": self.empirical_norm,
            "norm_eps": self.norm_eps,
        }

    @property
    def std(self) -> torch.Tensor:
        log_min = math.log(max(self.min_noise_std, 1e-5))
        log_max = math.log(max(self.max_noise_std, self.min_noise_std + 1e-5))
        return torch.exp(torch.clamp(self.log_std, log_min, log_max))

    def _norm_actor(self, obs: torch.Tensor, update: bool = False) -> torch.Tensor:
        return self.actor_norm(obs, update=update) if self.actor_norm is not None else obs

    def _norm_critic(self, obs: torch.Tensor, update: bool = False) -> torch.Tensor:
        return self.critic_norm(obs, update=update) if self.critic_norm is not None else obs

    def init_hidden(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        h_a = torch.zeros(self.rnn_layers, batch_size, self.rnn_hidden, device=device)
        h_c = torch.zeros(self.rnn_layers, batch_size, self.rnn_hidden, device=device)
        return h_a, h_c

    def init_actor_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.rnn_layers, batch_size, self.rnn_hidden, device=device)

    @staticmethod
    def reset_hidden(
        hidden: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None,
        dones: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None:
        if hidden is None:
            return None
        mask = (1.0 - dones.to(dtype=torch.float32)).reshape(1, -1, 1)
        if isinstance(hidden, tuple):
            return hidden[0] * mask, hidden[1] * mask
        return hidden * mask

    def act(
        self,
        actor_obs: torch.Tensor,
        deterministic: bool = False,
        hidden: torch.Tensor | None = None,
        update_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = self.init_actor_hidden(actor_obs.shape[0], actor_obs.device)
        x = self._norm_actor(actor_obs, update=update_norm)
        feat = self.actor_in_act(self.actor_in(x)).unsqueeze(0)
        out, next_h = self.actor_rnn(feat, hidden)
        mean = self.actor_head(out.squeeze(0))
        std = self.std.expand_as(mean)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean, std, next_h

    def act_inference(
        self,
        actor_obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = self.init_actor_hidden(actor_obs.shape[0], actor_obs.device)
        x = self._norm_actor(actor_obs, update=False)
        feat = self.actor_in_act(self.actor_in(x)).unsqueeze(0)
        out, next_h = self.actor_rnn(feat, hidden)
        return self.actor_head(out.squeeze(0)), next_h

    def evaluate_critic(
        self,
        critic_obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        update_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = torch.zeros(
                self.rnn_layers, critic_obs.shape[0], self.rnn_hidden, device=critic_obs.device
            )
        x = self._norm_critic(critic_obs, update=update_norm)
        feat = self.critic_in_act(self.critic_in(x)).unsqueeze(0)
        out, next_h = self.critic_rnn(feat, hidden)
        val = self.critic_head(out.squeeze(0)).squeeze(-1)
        return val, next_h

    def _run_rnn_sequence(
        self,
        feat_seq: torch.Tensor,
        rnn: nn.GRU,
        init_h: torch.Tensor,
        dones_seq: torch.Tensor,
    ) -> torch.Tensor:
        T = feat_seq.shape[0]
        if not bool(dones_seq[:-1].any().item()):
            out, _ = rnn(feat_seq, init_h)
            return out
        outputs: list[torch.Tensor] = []
        h = init_h
        for t in range(T):
            out_t, h = rnn(feat_seq[t : t + 1], h)
            outputs.append(out_t)
            if t + 1 < T:
                keep = (1.0 - dones_seq[t].to(dtype=h.dtype)).reshape(1, -1, 1)
                h = h * keep
        return torch.cat(outputs, dim=0)

    def evaluate_sequences(
        self,
        actor_obs_seq: torch.Tensor,
        critic_obs_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        init_h_actor: torch.Tensor,
        init_h_critic: torch.Tensor,
        dones_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_a = self._norm_actor(actor_obs_seq, update=False)
        x_c = self._norm_critic(critic_obs_seq, update=False)
        feat_a = self.actor_in_act(self.actor_in(x_a))
        feat_c = self.critic_in_act(self.critic_in(x_c))

        rnn_a = self._run_rnn_sequence(feat_a, self.actor_rnn, init_h_actor, dones_seq)
        rnn_c = self._run_rnn_sequence(feat_c, self.critic_rnn, init_h_critic, dones_seq)

        mean = self.actor_head(rnn_a)
        std = self.std.expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions_seq).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic_head(rnn_c).squeeze(-1)
        return log_prob, entropy, values, mean, std

    def forward_mean_sequence(
        self,
        actor_obs_seq: torch.Tensor,
        critic_obs_seq: torch.Tensor,
        init_h_actor: torch.Tensor,
        init_h_critic: torch.Tensor,
        dones_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_a = self._norm_actor(actor_obs_seq, update=False)
        x_c = self._norm_critic(critic_obs_seq, update=False)
        feat_a = self.actor_in_act(self.actor_in(x_a))
        feat_c = self.critic_in_act(self.critic_in(x_c))
        rnn_a = self._run_rnn_sequence(feat_a, self.actor_rnn, init_h_actor, dones_seq)
        rnn_c = self._run_rnn_sequence(feat_c, self.critic_rnn, init_h_critic, dones_seq)
        return self.actor_head(rnn_a), self.critic_head(rnn_c).squeeze(-1)

    def export_module(self) -> GRUExportWrapper:
        wrapper = GRUExportWrapper(self)
        wrapper.eval()
        return wrapper


def build_policy_from_config(cfg: dict[str, Any]) -> ActorCriticMLP | ActorCriticGRU:
    """Reconstruct an ActorCriticMLP or ActorCriticGRU from its saved config_dict."""
    arch = str(cfg.get("arch", "mlp")).lower()
    raw_critic_dims = cfg.get("critic_hidden_dims")
    critic_hidden_dims = tuple(int(h) for h in raw_critic_dims) if raw_critic_dims is not None else None
    norm_eps = float(cfg.get("norm_eps", 1e-2))
    if arch == "gru":
        return ActorCriticGRU(
            actor_dim=int(cfg["actor_dim"]),
            critic_dim=int(cfg["critic_dim"]),
            action_dim=int(cfg["action_dim"]),
            rnn_hidden=int(cfg.get("rnn_hidden", 128)),
            rnn_layers=int(cfg.get("rnn_layers", 1)),
            mlp_dims=tuple(cfg.get("mlp_dims", (128, 64))),
            activation=str(cfg.get("activation", "elu")),
            init_noise_std=float(cfg.get("init_noise_std", 0.25)),
            min_noise_std=float(cfg.get("min_noise_std", 0.05)),
            max_noise_std=float(cfg.get("max_noise_std", 1.5)),
            empirical_norm=bool(cfg.get("empirical_norm", True)),
            critic_hidden_dims=critic_hidden_dims,
            norm_eps=norm_eps,
        )
    return ActorCriticMLP(
        actor_dim=int(cfg["actor_dim"]),
        critic_dim=int(cfg["critic_dim"]),
        action_dim=int(cfg["action_dim"]),
        hidden_dims=tuple(cfg.get("hidden_dims", (256, 128, 64))),
        activation=str(cfg.get("activation", "elu")),
        init_noise_std=float(cfg.get("init_noise_std", 0.25)),
        min_noise_std=float(cfg.get("min_noise_std", 0.05)),
        max_noise_std=float(cfg.get("max_noise_std", 1.5)),
        empirical_norm=bool(cfg.get("empirical_norm", True)),
        critic_hidden_dims=critic_hidden_dims,
        norm_eps=norm_eps,
    )
