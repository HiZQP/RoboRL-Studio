"""Clean, hackable, self-contained PPO supporting MLP/GRU, GAE, adaptive KL, and symmetry."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

from .base import BaseAlgo
from .networks import ActorCriticGRU, ActorCriticMLP


SymmetryFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]


@dataclass
class PPOConfig:
    lr: float = 3e-4
    min_lr: float = 1e-5
    max_lr: float = 1e-2
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    value_clip_param: float = 0.2
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.005
    desired_kl: float = 0.01
    kl_schedule: str = "adaptive"  # "adaptive" | "fixed"
    max_grad_norm: float = 1.0
    num_epochs: int = 5
    num_mini_batches: int = 4
    use_clipped_value_loss: bool = True
    normalize_advantage: bool = True
    symmetry_coef: float = 0.0
    symmetry_augment: bool = False


@dataclass
class RolloutBatch:
    actor_obs: torch.Tensor       # [T, N, D_a]
    critic_obs: torch.Tensor      # [T, N, D_c]
    actions: torch.Tensor         # [T, N, A]
    log_probs: torch.Tensor       # [T, N]
    values: torch.Tensor          # [T, N]
    rewards: torch.Tensor         # [T, N]
    dones: torch.Tensor           # [T, N]
    time_outs: torch.Tensor       # [T, N]
    action_means: torch.Tensor    # [T, N, A]
    action_stds: torch.Tensor     # [T, N, A]
    returns: torch.Tensor         # [T, N]
    advantages: torch.Tensor      # [T, N]
    init_h_actor: torch.Tensor | None = None
    init_h_critic: torch.Tensor | None = None
    stats: dict[str, float] = field(default_factory=dict)


def _extract_obs(obs_obj: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(obs_obj, dict):
        actor_obs = obs_obj["policy"]
        critic_obs = obs_obj.get("critic", actor_obs)
        return actor_obs, critic_obs
    return obs_obj, obs_obj


class PPO(BaseAlgo):
    """Explicit-primitive PPO: collect_rollout(env, steps) + update(rollout)."""

    def __init__(
        self,
        policy: ActorCriticMLP | ActorCriticGRU,
        cfg: PPOConfig | dict[str, Any] | None = None,
        device: str | torch.device | None = None,
        symmetry_fn: SymmetryFn | None = None,
    ) -> None:
        if cfg is None:
            self.cfg = PPOConfig()
        elif isinstance(cfg, dict):
            valid = {k: v for k, v in cfg.items() if k in PPOConfig.__dataclass_fields__}
            self.cfg = PPOConfig(**valid)
        else:
            self.cfg = cfg

        self.device = torch.device(device) if device is not None else next(policy.parameters()).device
        self.policy = policy.to(self.device)
        self.symmetry_fn = symmetry_fn
        self.lr = float(self.cfg.lr)
        self.entropy_coef = float(self.cfg.entropy_coef)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr)

        self._last_obs: Any = None
        self._h_actor: torch.Tensor | None = None
        self._h_critic: torch.Tensor | None = None
        self._ep_ret_buf: torch.Tensor | None = None
        self._ep_len_buf: torch.Tensor | None = None
        self._recent_ep_returns: list[float] = []
        self._recent_ep_lens: list[float] = []
        self.total_env_steps: int = 0
        self.iteration: int = 0

    def reset_rollout_state(self) -> None:
        self._last_obs = None
        self._h_actor = None
        self._h_critic = None
        self._ep_ret_buf = None
        self._ep_len_buf = None

    def set_lr(self, lr: float) -> None:
        self.lr = float(max(self.cfg.min_lr, min(self.cfg.max_lr, lr)))
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.lr

    def scale_lr(self, factor: float) -> None:
        self.set_lr(self.lr * float(factor))

    def set_entropy_coef(self, coef: float) -> None:
        self.entropy_coef = float(max(0.0, coef))

    @torch.no_grad()
    def act(
        self,
        obs: Any,
        deterministic: bool = False,
        hidden: torch.Tensor | None = None,
    ) -> Any:
        actor_obs, _ = _extract_obs(obs)
        action, _, _, _, next_h = self.policy.act(
            actor_obs.to(self.device),
            deterministic=deterministic,
            hidden=hidden,
            update_norm=False,
        )
        return (action, next_h) if self.policy.is_recurrent else action

    def get_inference_policy(self, device: str | torch.device | None = None) -> Callable[..., Any]:
        target_dev = torch.device(device) if device is not None else self.device
        self.policy.eval()

        @torch.no_grad()
        def _infer(obs: Any, hidden: torch.Tensor | None = None) -> Any:
            actor_obs, _ = _extract_obs(obs)
            return self.policy.act_inference(actor_obs.to(target_dev), hidden=hidden)

        return _infer

    def reset_rollout_state(self) -> None:
        """Clear cached rollout obs, recurrent hidden states, and in-progress episode accumulators."""
        self._last_obs = None
        self._h_actor = None
        self._h_critic = None
        if self._ep_ret_buf is not None:
            self._ep_ret_buf.zero_()
        if self._ep_len_buf is not None:
            self._ep_len_buf.zero_()

    @torch.no_grad()
    def collect_rollout(self, env: Any, steps: int) -> RolloutBatch:
        t0 = time.perf_counter()
        self.policy.train()

        if self._last_obs is None:
            reset_out = env.reset()
            self._last_obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out

        actor_obs, critic_obs = _extract_obs(self._last_obs)
        actor_obs = actor_obs.to(self.device)
        critic_obs = critic_obs.to(self.device)
        num_envs = actor_obs.shape[0]
        action_dim = self.policy.action_dim

        if self._ep_ret_buf is None or self._ep_ret_buf.shape[0] != num_envs:
            self._ep_ret_buf = torch.zeros(num_envs, device=self.device)
            self._ep_len_buf = torch.zeros(num_envs, device=self.device)

        if self.policy.is_recurrent:
            if self._h_actor is None or self._h_actor.shape[1] != num_envs:
                self._h_actor, self._h_critic = self.policy.init_hidden(num_envs, self.device)
            init_h_actor = self._h_actor.detach().clone()
            init_h_critic = self._h_critic.detach().clone()
        else:
            init_h_actor = None
            init_h_critic = None

        buf_actor = torch.empty((steps, num_envs, actor_obs.shape[-1]), device=self.device)
        buf_critic = torch.empty((steps, num_envs, critic_obs.shape[-1]), device=self.device)
        buf_actions = torch.empty((steps, num_envs, action_dim), device=self.device)
        buf_log_probs = torch.empty((steps, num_envs), device=self.device)
        buf_values = torch.empty((steps, num_envs), device=self.device)
        buf_rewards = torch.empty((steps, num_envs), device=self.device)
        buf_dones = torch.empty((steps, num_envs), device=self.device)
        buf_timeouts = torch.empty((steps, num_envs), device=self.device)
        buf_means = torch.empty((steps, num_envs, action_dim), device=self.device)
        buf_stds = torch.empty((steps, num_envs, action_dim), device=self.device)

        rew_term_sums: dict[str, float] = {}
        rew_term_counts: dict[str, int] = {}
        term_count = 0.0
        timeout_count = 0.0

        for t in range(steps):
            buf_actor[t] = actor_obs
            buf_critic[t] = critic_obs

            action, log_prob, mean, std, next_h_a = self.policy.act(
                actor_obs, deterministic=False, hidden=self._h_actor, update_norm=True
            )
            value, next_h_c = self.policy.evaluate_critic(
                critic_obs, hidden=self._h_critic, update_norm=True
            )

            step_out = env.step(action)
            if len(step_out) == 5:
                next_obs_raw, reward, terminated, truncated, extras = step_out
                terminated = terminated.to(device=self.device, dtype=torch.bool)
                truncated = truncated.to(device=self.device, dtype=torch.bool)
                done = terminated | truncated
                time_out = truncated & (~terminated)
            else:
                next_obs_raw, reward, done_raw, extras = step_out
                done = done_raw.to(device=self.device, dtype=torch.bool)
                time_out = extras.get("time_outs", torch.zeros_like(done)).to(
                    device=self.device, dtype=torch.bool
                )
                terminated = done & (~time_out)

            reward = reward.to(device=self.device, dtype=torch.float32)

            # Proper time-out bootstrapping (truncated episodes still carry future value!)
            boot_reward = reward.clone()
            if bool(time_out.any().item()):
                if isinstance(extras, dict) and "terminal_critic_obs" in extras:
                    term_c_obs = extras["terminal_critic_obs"].to(self.device)
                    boot_val, _ = self.policy.evaluate_critic(
                        term_c_obs, hidden=next_h_c, update_norm=False
                    )
                else:
                    boot_val = value
                boot_reward = boot_reward + self.cfg.gamma * boot_val * time_out.to(dtype=torch.float32)

            buf_actions[t] = action
            buf_log_probs[t] = log_prob
            buf_values[t] = value
            buf_rewards[t] = boot_reward
            buf_dones[t] = done.to(dtype=torch.float32)
            buf_timeouts[t] = time_out.to(dtype=torch.float32)
            buf_means[t] = mean
            buf_stds[t] = std

            self._ep_ret_buf += reward
            self._ep_len_buf += 1.0
            if bool(done.any().item()):
                done_idx = done.nonzero(as_tuple=False).squeeze(-1)
                self._recent_ep_returns.extend(self._ep_ret_buf[done_idx].tolist())
                self._recent_ep_lens.extend(self._ep_len_buf[done_idx].tolist())
                self._recent_ep_returns = self._recent_ep_returns[-256:]
                self._recent_ep_lens = self._recent_ep_lens[-256:]
                self._ep_ret_buf[done_idx] = 0.0
                self._ep_len_buf[done_idx] = 0.0

            term_count += float(terminated.sum().item())
            timeout_count += float(time_out.sum().item())

            if isinstance(extras, dict):
                log_dict = extras.get("log", extras.get("rew_terms", {}))
                if isinstance(log_dict, dict):
                    for k, v in log_dict.items():
                        val_f = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                        rew_term_sums[k] = rew_term_sums.get(k, 0.0) + val_f
                        rew_term_counts[k] = rew_term_counts.get(k, 0) + 1

            if self.policy.is_recurrent:
                self._h_actor, self._h_critic = self.policy.reset_hidden((next_h_a, next_h_c), done)
            actor_obs, critic_obs = _extract_obs(next_obs_raw)
            actor_obs = actor_obs.to(self.device)
            critic_obs = critic_obs.to(self.device)
            self._last_obs = next_obs_raw

        last_values, _ = self.policy.evaluate_critic(
            critic_obs, hidden=self._h_critic, update_norm=False
        )

        advantages = torch.zeros_like(buf_rewards)
        gae = torch.zeros(num_envs, device=self.device)
        for t in reversed(range(steps)):
            next_val = last_values if t == steps - 1 else buf_values[t + 1]
            next_non_term = 1.0 - buf_dones[t]
            delta = buf_rewards[t] + self.cfg.gamma * next_val * next_non_term - buf_values[t]
            gae = delta + self.cfg.gamma * self.cfg.lam * next_non_term * gae
            advantages[t] = gae
        returns = advantages + buf_values

        elapsed = max(time.perf_counter() - t0, 1e-6)
        n_samples = steps * num_envs
        self.total_env_steps += n_samples

        mean_rew = float(buf_rewards.mean().item())
        ep_ret = (
            sum(self._recent_ep_returns) / len(self._recent_ep_returns)
            if self._recent_ep_returns
            else float(self._ep_ret_buf.mean().item())
        )
        ep_len = (
            sum(self._recent_ep_lens) / len(self._recent_ep_lens)
            if self._recent_ep_lens
            else float(self._ep_len_buf.mean().item())
        )
        stats: dict[str, float] = {
            "mean_reward": mean_rew,
            "ep_return_mean": ep_ret,
            "ep_len_mean": ep_len,
            "rollout/mean_reward": mean_rew,
            "rollout/ep_return": ep_ret,
            "rollout/ep_len": ep_len,
            "rollout/fps": float(n_samples / elapsed),
            "rollout/term_rate": float(term_count / max(n_samples, 1)),
            "rollout/timeout_rate": float(timeout_count / max(n_samples, 1)),
            "rollout/total_steps": float(self.total_env_steps),
        }
        for k, s_val in rew_term_sums.items():
            stats[k if "/" in k else f"rew_terms/{k}"] = s_val / max(rew_term_counts[k], 1)

        return RolloutBatch(
            actor_obs=buf_actor,
            critic_obs=buf_critic,
            actions=buf_actions,
            log_probs=buf_log_probs,
            values=buf_values,
            rewards=buf_rewards,
            dones=buf_dones,
            time_outs=buf_timeouts,
            action_means=buf_means,
            action_stds=buf_stds,
            returns=returns,
            advantages=advantages,
            init_h_actor=init_h_actor,
            init_h_critic=init_h_critic,
            stats=stats,
        )

    def _compute_ppo_loss(
        self,
        new_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        entropy: torch.Tensor,
        new_values: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
        new_means: torch.Tensor,
        new_stds: torch.Tensor,
        old_means: torch.Tensor,
        old_stds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        with torch.no_grad():
            kl = (
                torch.log(new_stds / (old_stds + 1e-8) + 1e-8)
                + (old_stds.pow(2) + (old_means - new_means).pow(2)) / (2.0 * new_stds.pow(2) + 1e-8)
                - 0.5
            ).sum(dim=-1).mean()
            kl_val = float(kl.item())

        ratio = torch.exp(torch.clamp(new_log_probs - old_log_probs, -20.0, 20.0))
        surr1 = -advantages * ratio
        surr2 = -advantages * torch.clamp(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param)
        surrogate_loss = torch.maximum(surr1, surr2).mean()
        clip_frac = float(((ratio - 1.0).abs() > self.cfg.clip_param).float().mean().item())

        if self.cfg.use_clipped_value_loss:
            v_clipped = old_values + torch.clamp(
                new_values - old_values, -self.cfg.value_clip_param, self.cfg.value_clip_param
            )
            v_loss_unclipped = (new_values - returns).pow(2)
            v_loss_clipped = (v_clipped - returns).pow(2)
            value_loss = torch.maximum(v_loss_unclipped, v_loss_clipped).mean()
        else:
            value_loss = (new_values - returns).pow(2).mean()

        entropy_loss = entropy.mean()
        total_loss = surrogate_loss + self.cfg.value_loss_coef * value_loss - self.entropy_coef * entropy_loss
        return total_loss, surrogate_loss, value_loss, entropy_loss, kl_val, clip_frac

    def update(self, rollout: RolloutBatch) -> dict[str, float]:
        t0 = time.perf_counter()
        self.policy.train()

        advantages = rollout.advantages
        if self.cfg.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_surr = 0.0
        total_val = 0.0
        total_ent = 0.0
        total_sym = 0.0
        total_kl = 0.0
        total_clip = 0.0
        total_gnorm = 0.0
        n_updates = 0

        if self.policy.is_recurrent:
            _, N = rollout.rewards.shape
            n_mb = max(1, min(self.cfg.num_mini_batches, N))
            mb_envs = max(1, N // n_mb)
            for _ in range(self.cfg.num_epochs):
                perm = torch.randperm(N, device=self.device)
                for start in range(0, N, mb_envs):
                    idx = perm[start : start + mb_envs]
                    if idx.numel() == 0:
                        continue
                    a_obs = rollout.actor_obs[:, idx]
                    c_obs = rollout.critic_obs[:, idx]
                    acts = rollout.actions[:, idx]
                    old_lp = rollout.log_probs[:, idx]
                    old_v = rollout.values[:, idx]
                    rets = rollout.returns[:, idx]
                    adv = advantages[:, idx]
                    old_m = rollout.action_means[:, idx]
                    old_s = rollout.action_stds[:, idx]
                    dones = rollout.dones[:, idx]
                    h_a = rollout.init_h_actor[:, idx].contiguous()
                    h_c = rollout.init_h_critic[:, idx].contiguous()

                    new_lp, ent, new_v, new_m, new_s = self.policy.evaluate_sequences(
                        a_obs, c_obs, acts, h_a, h_c, dones
                    )
                    loss, surr_l, val_l, ent_l, kl_val, clip_f = self._compute_ppo_loss(
                        new_lp, old_lp, ent, new_v, old_v, rets, adv, new_m, new_s, old_m, old_s
                    )

                    sym_l = torch.tensor(0.0, device=self.device)
                    if self.symmetry_fn is not None and self.cfg.symmetry_coef > 0.0:
                        m_a, m_c, m_target_mean = self.symmetry_fn(a_obs, c_obs, new_m.detach())
                        mir_mean, mir_val = self.policy.forward_mean_sequence(m_a, m_c, h_a, h_c, dones)
                        sym_l = (mir_mean - m_target_mean).pow(2).mean() + 0.5 * (mir_val - new_v.detach()).pow(2).mean()
                        loss = loss + self.cfg.symmetry_coef * sym_l

                    if self.cfg.kl_schedule == "adaptive" and self.cfg.desired_kl > 0.0:
                        if kl_val > self.cfg.desired_kl * 2.0:
                            self.set_lr(self.lr / 1.5)
                        elif 0.0 < kl_val < self.cfg.desired_kl / 2.0:
                            self.set_lr(self.lr * 1.5)

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gnorm = float(nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm).item())
                    self.optimizer.step()

                    total_surr += float(surr_l.item())
                    total_val += float(val_l.item())
                    total_ent += float(ent_l.item())
                    total_sym += float(sym_l.item())
                    total_kl += kl_val
                    total_clip += clip_f
                    total_gnorm += gnorm
                    n_updates += 1
        else:
            flat_a = rollout.actor_obs.reshape(-1, rollout.actor_obs.shape[-1])
            flat_c = rollout.critic_obs.reshape(-1, rollout.critic_obs.shape[-1])
            flat_act = rollout.actions.reshape(-1, rollout.actions.shape[-1])
            flat_lp = rollout.log_probs.reshape(-1)
            flat_v = rollout.values.reshape(-1)
            flat_ret = rollout.returns.reshape(-1)
            flat_adv = advantages.reshape(-1)
            flat_m = rollout.action_means.reshape(-1, rollout.action_means.shape[-1])
            flat_s = rollout.action_stds.reshape(-1, rollout.action_stds.shape[-1])

            if self.symmetry_fn is not None and self.cfg.symmetry_augment:
                m_a, m_c, m_act = self.symmetry_fn(flat_a, flat_c, flat_act)
                _, _, m_mean = self.symmetry_fn(flat_a, flat_c, flat_m)
                flat_a = torch.cat([flat_a, m_a], dim=0)
                flat_c = torch.cat([flat_c, m_c], dim=0)
                flat_act = torch.cat([flat_act, m_act], dim=0)
                flat_lp = torch.cat([flat_lp, flat_lp], dim=0)
                flat_v = torch.cat([flat_v, flat_v], dim=0)
                flat_ret = torch.cat([flat_ret, flat_ret], dim=0)
                flat_adv = torch.cat([flat_adv, flat_adv], dim=0)
                flat_m = torch.cat([flat_m, m_mean], dim=0)
                flat_s = torch.cat([flat_s, flat_s], dim=0)

            B = flat_a.shape[0]
            n_mb = max(1, min(self.cfg.num_mini_batches, B))
            mb_size = max(1, B // n_mb)
            for _ in range(self.cfg.num_epochs):
                perm = torch.randperm(B, device=self.device)
                for start in range(0, B, mb_size):
                    idx = perm[start : start + mb_size]
                    if idx.numel() == 0:
                        continue
                    a_b = flat_a[idx]
                    c_b = flat_c[idx]
                    new_lp, ent, new_v, new_m, new_s = self.policy.evaluate_actions(
                        a_b, c_b, flat_act[idx]
                    )
                    loss, surr_l, val_l, ent_l, kl_val, clip_f = self._compute_ppo_loss(
                        new_lp, flat_lp[idx], ent, new_v, flat_v[idx], flat_ret[idx],
                        flat_adv[idx], new_m, new_s, flat_m[idx], flat_s[idx],
                    )

                    sym_l = torch.tensor(0.0, device=self.device)
                    if self.symmetry_fn is not None and self.cfg.symmetry_coef > 0.0:
                        m_a, m_c, m_target_mean = self.symmetry_fn(a_b, c_b, new_m.detach())
                        mir_mean = self.policy.act_inference(m_a)
                        mir_val, _ = self.policy.evaluate_critic(m_c)
                        sym_l = (mir_mean - m_target_mean).pow(2).mean() + 0.5 * (mir_val - new_v.detach()).pow(2).mean()
                        loss = loss + self.cfg.symmetry_coef * sym_l

                    if self.cfg.kl_schedule == "adaptive" and self.cfg.desired_kl > 0.0:
                        if kl_val > self.cfg.desired_kl * 2.0:
                            self.set_lr(self.lr / 1.5)
                        elif 0.0 < kl_val < self.cfg.desired_kl / 2.0:
                            self.set_lr(self.lr * 1.5)

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gnorm = float(nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm).item())
                    self.optimizer.step()

                    total_surr += float(surr_l.item())
                    total_val += float(val_l.item())
                    total_ent += float(ent_l.item())
                    total_sym += float(sym_l.item())
                    total_kl += kl_val
                    total_clip += clip_f
                    total_gnorm += gnorm
                    n_updates += 1

        self.iteration += 1
        denom = max(n_updates, 1)
        out_stats = dict(rollout.stats)
        out_stats.update(
            {
                "loss/surrogate": total_surr / denom,
                "loss/value": total_val / denom,
                "loss/entropy": total_ent / denom,
                "loss/symmetry": total_sym / denom,
                "loss/total": (
                    total_surr
                    + self.cfg.value_loss_coef * total_val
                    - self.entropy_coef * total_ent
                    + self.cfg.symmetry_coef * total_sym
                ) / denom,
                "train/kl": total_kl / denom,
                "train/clip_frac": total_clip / denom,
                "train/lr": self.lr,
                "train/entropy_coef": self.entropy_coef,
                "train/noise_std": float(self.policy.std.mean().item()),
                "train/grad_norm": total_gnorm / denom,
                "train/update_ms": float((time.perf_counter() - t0) * 1000.0),
            }
        )
        return out_stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy_state_dict": self.policy.state_dict(),
            "policy_cfg": self.policy.config_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "algo_cfg": asdict(self.cfg),
            "lr": self.lr,
            "entropy_coef": self.entropy_coef,
            "iteration": self.iteration,
            "total_env_steps": self.total_env_steps,
        }

    def load_state_dict(self, state: dict[str, Any], load_optimizer: bool = True) -> None:
        if "policy_state_dict" in state:
            self.policy.load_state_dict(state["policy_state_dict"])
        elif "model_state_dict" in state:
            self.policy.load_state_dict(state["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in state:
            try:
                self.optimizer.load_state_dict(state["optimizer_state_dict"])
            except Exception:
                pass
        if "lr" in state:
            self.set_lr(float(state["lr"]))
        if "entropy_coef" in state:
            self.set_entropy_coef(float(state["entropy_coef"]))
        self.iteration = int(state.get("iteration", self.iteration))
        self.total_env_steps = int(state.get("total_env_steps", self.total_env_steps))
