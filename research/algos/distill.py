"""Teacher-Student DAgger / MSE-KL policy distillation for RL-Lab v3."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from .base import BaseAlgo
from .networks import ActorCriticGRU, ActorCriticMLP, build_policy_from_config


@dataclass
class DistillConfig:
    lr: float = 1e-3
    max_grad_norm: float = 1.0
    num_epochs: int = 4
    num_mini_batches: int = 4
    loss_type: str = "mse"  # "mse" | "kl" | "mse+kl"
    kl_weight: float = 0.1
    dagger_beta_start: float = 1.0
    dagger_beta_end: float = 0.0
    dagger_decay_iters: int = 20
    teacher_obs_key: str = "policy"  # "policy" or "critic"
    student_obs_key: str = "policy"


@dataclass
class DistillBatch:
    student_obs: torch.Tensor       # [T, N, D_s]
    teacher_means: torch.Tensor     # [T, N, A]
    teacher_stds: torch.Tensor      # [T, N, A]
    dones: torch.Tensor             # [T, N]
    init_h_student: torch.Tensor | None = None
    stats: dict[str, float] = field(default_factory=dict)


class Distiller(BaseAlgo):
    """Distills a frozen teacher policy into a deployable student policy via DAgger."""

    def __init__(
        self,
        teacher: ActorCriticMLP | ActorCriticGRU,
        student: ActorCriticMLP | ActorCriticGRU,
        cfg: DistillConfig | dict[str, Any] | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if cfg is None:
            self.cfg = DistillConfig()
        elif isinstance(cfg, dict):
            valid = {k: v for k, v in cfg.items() if k in DistillConfig.__dataclass_fields__}
            self.cfg = DistillConfig(**valid)
        else:
            self.cfg = cfg

        self.device = torch.device(device) if device is not None else next(student.parameters()).device
        self.teacher = teacher.to(self.device)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        self.student = student.to(self.device)
        self.policy = self.student  # uniform alias with PPO
        self.lr = float(self.cfg.lr)
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=self.lr)

        self._last_obs: Any = None
        self._h_teacher: torch.Tensor | None = None
        self._h_student: torch.Tensor | None = None
        self._ep_ret_buf: torch.Tensor | None = None
        self._recent_ep_returns: list[float] = []
        self.iteration: int = 0
        self.total_env_steps: int = 0

    @classmethod
    def from_teacher_checkpoint(
        cls,
        teacher_ckpt: str | Path,
        student: ActorCriticMLP | ActorCriticGRU,
        cfg: DistillConfig | dict[str, Any] | None = None,
        device: str | torch.device | None = None,
    ) -> "Distiller":
        dev = torch.device(device) if device is not None else next(student.parameters()).device
        payload = torch.load(str(teacher_ckpt), map_location=dev, weights_only=False)
        algo_state = payload.get("algo", payload)
        policy_cfg = algo_state.get("policy_cfg") or payload.get("policy_cfg")
        if policy_cfg is None:
            raise ValueError(f"Checkpoint {teacher_ckpt} missing policy_cfg for teacher reconstruction")
        teacher = build_policy_from_config(policy_cfg).to(dev)
        sd = (
            algo_state.get("policy_state_dict")
            or payload.get("policy_state_dict")
            or payload.get("model_state_dict")
        )
        teacher.load_state_dict(sd)
        return cls(teacher=teacher, student=student, cfg=cfg, device=dev)

    def current_beta(self) -> float:
        if self.cfg.dagger_decay_iters <= 0:
            return float(self.cfg.dagger_beta_end)
        frac = min(1.0, max(0.0, self.iteration / float(self.cfg.dagger_decay_iters)))
        return float(self.cfg.dagger_beta_start + frac * (self.cfg.dagger_beta_end - self.cfg.dagger_beta_start))

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.lr

    @torch.no_grad()
    def act(
        self,
        obs: Any,
        deterministic: bool = True,
        hidden: torch.Tensor | None = None,
    ) -> Any:
        s_obs = obs[self.cfg.student_obs_key] if isinstance(obs, dict) else obs
        action, _, _, _, next_h = self.student.act(
            s_obs.to(self.device),
            deterministic=deterministic,
            hidden=hidden,
            update_norm=False,
        )
        return (action, next_h) if self.student.is_recurrent else action

    def get_inference_policy(self, device: str | torch.device | None = None) -> Callable[..., Any]:
        target_dev = torch.device(device) if device is not None else self.device
        self.student.eval()

        @torch.no_grad()
        def _infer(obs: Any, hidden: torch.Tensor | None = None) -> Any:
            s_obs = obs[self.cfg.student_obs_key] if isinstance(obs, dict) else obs
            return self.student.act_inference(s_obs.to(target_dev), hidden=hidden)

        return _infer

    def _get_pair_obs(self, obs_obj: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(obs_obj, dict):
            t_obs = obs_obj.get(self.cfg.teacher_obs_key, obs_obj["policy"]).to(self.device)
            s_obs = obs_obj.get(self.cfg.student_obs_key, obs_obj["policy"]).to(self.device)
            return t_obs, s_obs
        t = obs_obj.to(self.device)
        return t, t

    @torch.no_grad()
    def collect_rollout(self, env: Any, steps: int) -> DistillBatch:
        t0 = time.perf_counter()
        self.teacher.eval()
        self.student.train()

        if self._last_obs is None:
            reset_out = env.reset()
            self._last_obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out

        t_obs, s_obs = self._get_pair_obs(self._last_obs)
        num_envs = s_obs.shape[0]
        action_dim = self.student.action_dim

        if self._ep_ret_buf is None or self._ep_ret_buf.shape[0] != num_envs:
            self._ep_ret_buf = torch.zeros(num_envs, device=self.device)

        if self.teacher.is_recurrent and (self._h_teacher is None or self._h_teacher.shape[1] != num_envs):
            self._h_teacher = self.teacher.init_actor_hidden(num_envs, self.device)
        if self.student.is_recurrent:
            if self._h_student is None or self._h_student.shape[1] != num_envs:
                self._h_student = self.student.init_actor_hidden(num_envs, self.device)
            init_h_s = self._h_student.detach().clone()
        else:
            init_h_s = None

        buf_s_obs = torch.empty((steps, num_envs, s_obs.shape[-1]), device=self.device)
        buf_t_mean = torch.empty((steps, num_envs, action_dim), device=self.device)
        buf_t_std = torch.empty((steps, num_envs, action_dim), device=self.device)
        buf_dones = torch.empty((steps, num_envs), device=self.device)
        buf_rewards = torch.empty((steps, num_envs), device=self.device)

        beta = self.current_beta()
        for t in range(steps):
            buf_s_obs[t] = s_obs
            if self.student.actor_norm is not None:
                self.student.actor_norm.update(s_obs)

            if self.teacher.is_recurrent:
                t_mean, next_h_t = self.teacher.act_inference(t_obs, hidden=self._h_teacher)
            else:
                t_mean = self.teacher.act_inference(t_obs)
                next_h_t = None
            t_std = self.teacher.std.expand_as(t_mean)

            if self.student.is_recurrent:
                s_mean, next_h_s = self.student.act_inference(s_obs, hidden=self._h_student)
            else:
                s_mean = self.student.act_inference(s_obs)
                next_h_s = None

            use_teacher = torch.rand(num_envs, 1, device=self.device) < beta
            exec_action = torch.where(use_teacher, t_mean, s_mean)

            step_out = env.step(exec_action)
            if len(step_out) == 5:
                next_obs_raw, reward, terminated, truncated, _ = step_out
                done = (terminated | truncated).to(device=self.device, dtype=torch.bool)
            else:
                next_obs_raw, reward, done_raw, _ = step_out
                done = done_raw.to(device=self.device, dtype=torch.bool)

            reward = reward.to(device=self.device, dtype=torch.float32)
            buf_t_mean[t] = t_mean
            buf_t_std[t] = t_std
            buf_dones[t] = done.to(dtype=torch.float32)
            buf_rewards[t] = reward

            self._ep_ret_buf += reward
            if bool(done.any().item()):
                done_idx = done.nonzero(as_tuple=False).squeeze(-1)
                self._recent_ep_returns.extend(self._ep_ret_buf[done_idx].tolist())
                self._recent_ep_returns = self._recent_ep_returns[-256:]
                self._ep_ret_buf[done_idx] = 0.0

            if self.teacher.is_recurrent:
                self._h_teacher = self.teacher.reset_hidden(next_h_t, done)
            if self.student.is_recurrent:
                self._h_student = self.student.reset_hidden(next_h_s, done)

            t_obs, s_obs = self._get_pair_obs(next_obs_raw)
            self._last_obs = next_obs_raw

        elapsed = max(time.perf_counter() - t0, 1e-6)
        n_samples = steps * num_envs
        self.total_env_steps += n_samples
        stats = {
            "rollout/mean_reward": float(buf_rewards.mean().item()),
            "rollout/ep_return": (
                sum(self._recent_ep_returns) / len(self._recent_ep_returns)
                if self._recent_ep_returns
                else float(self._ep_ret_buf.mean().item())
            ),
            "rollout/fps": float(n_samples / elapsed),
            "distill/beta": beta,
        }
        return DistillBatch(
            student_obs=buf_s_obs,
            teacher_means=buf_t_mean,
            teacher_stds=buf_t_std,
            dones=buf_dones,
            init_h_student=init_h_s,
            stats=stats,
        )

    def _distill_loss(
        self,
        s_mean: torch.Tensor,
        s_std: torch.Tensor,
        t_mean: torch.Tensor,
        t_std: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mse = (s_mean - t_mean).pow(2).mean()
        kl = (
            torch.log(s_std / (t_std + 1e-8) + 1e-8)
            + (t_std.pow(2) + (t_mean - s_mean).pow(2)) / (2.0 * s_std.pow(2) + 1e-8)
            - 0.5
        ).sum(dim=-1).mean()
        lt = self.cfg.loss_type.lower()
        if lt == "kl":
            loss = kl
        elif lt in ("mse+kl", "both"):
            loss = mse + self.cfg.kl_weight * kl
        else:
            loss = mse
        return loss, mse, kl

    def update(self, batch: DistillBatch) -> dict[str, float]:
        self.student.train()
        total_loss = 0.0
        total_mse = 0.0
        total_kl = 0.0
        n_updates = 0

        if self.student.is_recurrent:
            _, N, _ = batch.student_obs.shape
            n_mb = max(1, min(self.cfg.num_mini_batches, N))
            mb_envs = max(1, N // n_mb)
            for _ in range(self.cfg.num_epochs):
                perm = torch.randperm(N, device=self.device)
                for start in range(0, N, mb_envs):
                    idx = perm[start : start + mb_envs]
                    if idx.numel() == 0:
                        continue
                    s_obs = batch.student_obs[:, idx]
                    t_m = batch.teacher_means[:, idx]
                    t_s = batch.teacher_stds[:, idx]
                    dones = batch.dones[:, idx]
                    h_s = batch.init_h_student[:, idx].contiguous()
                    x = self.student._norm_actor(s_obs, update=False)
                    feat = self.student.actor_in_act(self.student.actor_in(x))
                    rnn_out = self.student._run_rnn_sequence(feat, self.student.actor_rnn, h_s, dones)
                    s_m = self.student.actor_head(rnn_out)
                    s_s = self.student.std.expand_as(s_m)
                    loss, mse, kl = self._distill_loss(s_m, s_s, t_m, t_s)
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    total_loss += float(loss.item())
                    total_mse += float(mse.item())
                    total_kl += float(kl.item())
                    n_updates += 1
        else:
            flat_s = batch.student_obs.reshape(-1, batch.student_obs.shape[-1])
            flat_tm = batch.teacher_means.reshape(-1, batch.teacher_means.shape[-1])
            flat_ts = batch.teacher_stds.reshape(-1, batch.teacher_stds.shape[-1])
            B = flat_s.shape[0]
            n_mb = max(1, min(self.cfg.num_mini_batches, B))
            mb_size = max(1, B // n_mb)
            for _ in range(self.cfg.num_epochs):
                perm = torch.randperm(B, device=self.device)
                for start in range(0, B, mb_size):
                    idx = perm[start : start + mb_size]
                    if idx.numel() == 0:
                        continue
                    s_m = self.student.act_inference(flat_s[idx])
                    s_s = self.student.std.expand_as(s_m)
                    loss, mse, kl = self._distill_loss(s_m, s_s, flat_tm[idx], flat_ts[idx])
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    total_loss += float(loss.item())
                    total_mse += float(mse.item())
                    total_kl += float(kl.item())
                    n_updates += 1

        self.iteration += 1
        denom = max(n_updates, 1)
        mean_mse = total_mse / denom
        stats = dict(batch.stats)
        stats.update(
            {
                "loss/distill": total_loss / denom,
                "loss/mse": mean_mse,
                "loss/kl": total_kl / denom,
                "distill/action_rmse": float(mean_mse ** 0.5),
                "train/lr": self.lr,
            }
        )
        return stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy_state_dict": self.student.state_dict(),
            "policy_cfg": self.student.config_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "algo_cfg": asdict(self.cfg),
            "lr": self.lr,
            "iteration": self.iteration,
            "total_env_steps": self.total_env_steps,
        }

    def load_state_dict(self, state: dict[str, Any], load_optimizer: bool = True) -> None:
        if "policy_state_dict" in state:
            self.student.load_state_dict(state["policy_state_dict"])
        if load_optimizer and "optimizer_state_dict" in state:
            try:
                self.optimizer.load_state_dict(state["optimizer_state_dict"])
            except Exception:
                pass
        self.iteration = int(state.get("iteration", self.iteration))
        self.total_env_steps = int(state.get("total_env_steps", self.total_env_steps))
