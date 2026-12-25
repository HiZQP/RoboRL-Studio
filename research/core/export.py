"""Standalone policy export (ONNX opset 17 + TorchScript + Python/C++17 SDK Bundle) & verification.

Supports:
- ActorCriticMLP (`obs -> action`) and ActorCriticGRU (`(obs, h_in) -> (action, h_out)`)
- Reconstructs inference wrapper via `algos.networks.build_policy_from_config` OR self-contained
  state_dict fallback (so export works independently of Isaac Sim!)
- Exports `policy.onnx` (opset 17) and/or `policy.ts`
- Embeds `interface_schema.json` and generates 10 deterministic `test_vectors.json`
- Validates ONNX graph via `onnx.checker.check_model`
- Verifies numerical parity (< 1e-5) against BOTH TorchScript AND ONNX (using `onnxruntime` if
  installed, otherwise ONNX 1.16's built-in `onnx.reference.ReferenceEvaluator`!)
- For `fmt="bundle"` (`sdk_version=2`): generates ready-to-use zero-coupling inference SDKs:
  - `python/policy_runner.py` & `python/verify.py`
  - `cpp/include/{policy_meta.hpp, policy_runner.hpp, test_vectors.hpp}`, `cpp/src/verify.cpp`,
    `cpp/CMakeLists.txt`
  - Top-level `README.md`
  - Packages everything cleanly into `bundle.zip` and writes `export_report.json`
"""

from __future__ import annotations

import importlib
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn


EXPORT_SDK_VERSION = 2

_CPP_KEYWORDS: frozenset[str] = frozenset(
    {
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
        "bool", "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
        "class", "compl", "concept", "const", "consteval", "constexpr", "constinit",
        "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
        "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
        "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
        "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept",
        "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private", "protected",
        "public", "register", "reinterpret_cast", "requires", "return", "short",
        "signed", "sizeof", "static", "static_assert", "static_cast", "struct",
        "switch", "template", "this", "thread_local", "throw", "true", "try",
        "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual",
        "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
    }
)


# ---------------------------------------------------------------------------
# Reusable ONNX Runner (works cleanly with or without onnxruntime!)
# ---------------------------------------------------------------------------

class OnnxInferenceRunner:
    """Runs an exported ONNX policy using `onnxruntime` if available, else `onnx.reference.ReferenceEvaluator`."""

    def __init__(self, onnx_path: str | Path) -> None:
        self.onnx_path = Path(onnx_path)
        self.backend: str = ""
        self._ort_sess: Any = None
        self._ref_eval: Any = None
        self.input_names: list[str] = []
        self.output_names: list[str] = []

        model = onnx.load(str(self.onnx_path))
        self.input_names = [inp.name for inp in model.graph.input]
        self.output_names = [out.name for out in model.graph.output]

        try:
            import onnxruntime as ort  # type: ignore

            self._ort_sess = ort.InferenceSession(
                str(self.onnx_path), providers=["CPUExecutionProvider"]
            )
            self.backend = "onnxruntime"
        except Exception:
            from onnx.reference import ReferenceEvaluator

            self._ref_eval = ReferenceEvaluator(model)
            self.backend = "onnx.reference.ReferenceEvaluator"

    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        cast_feeds = {k: np.asarray(v, dtype=np.float32) for k, v in feeds.items()}
        if self._ort_sess is not None:
            return [np.asarray(o, dtype=np.float32) for o in self._ort_sess.run(None, cast_feeds)]
        assert self._ref_eval is not None
        return [np.asarray(o, dtype=np.float32) for o in self._ref_eval.run(None, cast_feeds)]


# ---------------------------------------------------------------------------
# Self-Contained Inference Wrapper Reconstruction
# ---------------------------------------------------------------------------

def _get_act_layer(name: str) -> nn.Module:
    key = str(name).lower()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    if key == "leaky_relu":
        return nn.LeakyReLU(0.1)
    return nn.ELU()


class _StandaloneNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, clip: float = 10.0) -> None:
        super().__init__()
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("_mean", torch.zeros(1, dim, dtype=torch.float32))
        self.register_buffer("_std", torch.ones(1, dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self._mean) / (self._std + self.eps)
        if self.clip > 0.0:
            out = torch.clamp(out, -self.clip, self.clip)
        return out


class _StandaloneMLPInference(nn.Module):
    def __init__(
        self,
        actor_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        activation: str = "elu",
        use_norm: bool = True,
        norm_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.actor_norm = _StandaloneNorm(actor_dim, eps=norm_eps) if use_norm else None
        layers: list[nn.Module] = []
        prev = actor_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(_get_act_layer(activation))
            prev = h
        layers.append(nn.Linear(prev, action_dim))
        self.actor = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.actor_norm(obs) if self.actor_norm is not None else obs
        return self.actor(x)


class _StandaloneGRUInference(nn.Module):
    def __init__(
        self,
        actor_dim: int,
        action_dim: int,
        rnn_hidden: int,
        rnn_layers: int,
        mlp_dims: list[int],
        activation: str = "elu",
        use_norm: bool = True,
        norm_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.actor_norm = _StandaloneNorm(actor_dim, eps=norm_eps) if use_norm else None
        self.actor_in = nn.Linear(actor_dim, rnn_hidden)
        self.actor_in_act = _get_act_layer(activation)
        self.actor_rnn = nn.GRU(rnn_hidden, rnn_hidden, num_layers=rnn_layers, batch_first=False)
        layers: list[nn.Module] = []
        prev = rnn_hidden
        for h in mlp_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(_get_act_layer(activation))
            prev = h
        layers.append(nn.Linear(prev, action_dim))
        self.actor_head = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.actor_norm(obs) if self.actor_norm is not None else obs
        feat = self.actor_in_act(self.actor_in(x)).unsqueeze(0)
        rnn_out, h_out = self.actor_rnn(feat, h_in)
        action = self.actor_head(rnn_out.squeeze(0))
        return action, h_out


def _infer_meta_from_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    use_norm = any(k.startswith("actor_norm.") for k in sd)
    if "actor_rnn.weight_ih_l0" in sd:
        actor_dim = int(sd["actor_in.weight"].shape[1])
        rnn_hidden = int(sd["actor_in.weight"].shape[0])
        rnn_layers = sum(1 for k in sd if k.startswith("actor_rnn.weight_ih_l"))
        head_linears = sorted(
            (int(k.split(".")[1]), sd[k])
            for k in sd
            if k.startswith("actor_head.") and k.endswith(".weight") and sd[k].ndim == 2
        )
        mlp_dims = [int(w.shape[0]) for _, w in head_linears[:-1]]
        action_dim = int(head_linears[-1][1].shape[0]) if head_linears else 1
        critic_linears = sorted(
            (int(k.split(".")[1]), sd[k])
            for k in sd
            if k.startswith("critic_head.") and k.endswith(".weight") and sd[k].ndim == 2
        )
        critic_hidden_dims = [int(w.shape[0]) for _, w in critic_linears[:-1]] if critic_linears else list(mlp_dims)
        critic_dim = int(sd["critic_in.weight"].shape[1]) if "critic_in.weight" in sd else actor_dim
        return {
            "arch": "gru",
            "actor_dim": actor_dim,
            "critic_dim": critic_dim,
            "action_dim": action_dim,
            "rnn_hidden": rnn_hidden,
            "rnn_layers": max(1, rnn_layers),
            "mlp_dims": mlp_dims,
            "critic_hidden_dims": critic_hidden_dims,
            "activation": "elu",
            "empirical_norm": use_norm,
        }

    actor_linears = sorted(
        (int(k.split(".")[1]), sd[k])
        for k in sd
        if k.startswith("actor.") and k.endswith(".weight") and sd[k].ndim == 2
    )
    if not actor_linears:
        raise ValueError(f"Cannot infer MLP/GRU architecture from state_dict keys: {list(sd.keys())[:10]}")
    actor_dim = int(actor_linears[0][1].shape[1])
    hidden_dims = [int(w.shape[0]) for _, w in actor_linears[:-1]]
    action_dim = int(actor_linears[-1][1].shape[0])
    critic_linears = sorted(
        (int(k.split(".")[1]), sd[k])
        for k in sd
        if k.startswith("critic.") and k.endswith(".weight") and sd[k].ndim == 2
    )
    critic_dim = int(critic_linears[0][1].shape[1]) if critic_linears else actor_dim
    critic_hidden_dims = [int(w.shape[0]) for _, w in critic_linears[:-1]] if critic_linears else list(hidden_dims)
    return {
        "arch": "mlp",
        "actor_dim": actor_dim,
        "critic_dim": critic_dim,
        "action_dim": action_dim,
        "hidden_dims": hidden_dims,
        "critic_hidden_dims": critic_hidden_dims,
        "activation": "elu",
        "empirical_norm": use_norm,
    }


def build_inference_wrapper(ckpt: dict[str, Any]) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct CPU eval-mode inference wrapper and metadata dict from a checkpoint."""
    sd = (
        ckpt.get("policy_state_dict")
        or ckpt.get("model_state_dict")
        or (ckpt.get("algo_state_dict", {}) or {}).get("policy_state_dict")
        or ckpt
    )
    if not isinstance(sd, dict):
        raise ValueError("Checkpoint does not contain a valid policy/model state_dict")

    meta = dict(
        ckpt.get("policy_cfg")
        or ckpt.get("model_meta")
        or (ckpt.get("algo_state_dict", {}) or {}).get("policy_cfg")
        or {}
    )
    inferred = _infer_meta_from_state_dict(sd)
    for k, v in inferred.items():
        if k not in meta or meta[k] is None:
            meta[k] = v

    # Preserve critic_hidden_dims & norm_eps cleanly (checking algo config fallback for legacy ckpts)
    cfg_algo = ((ckpt.get("config") or {}).get("algo") or {}) if isinstance(ckpt.get("config"), dict) else {}
    if meta.get("critic_hidden_dims") is None and cfg_algo.get("critic_hidden_dims") is not None:
        meta["critic_hidden_dims"] = [int(h) for h in cfg_algo["critic_hidden_dims"]]
    if meta.get("norm_eps") is None:
        if cfg_algo.get("norm_eps") is not None:
            meta["norm_eps"] = float(cfg_algo["norm_eps"])
        else:
            meta["norm_eps"] = 1e-4
    else:
        meta["norm_eps"] = float(meta["norm_eps"])

    # Prefer algos.networks.build_policy_from_config when available for 100% identical graph
    try:
        from algos.networks import build_policy_from_config

        if "critic_dim" not in meta:
            meta["critic_dim"] = meta["actor_dim"]
        policy = build_policy_from_config(meta)
        policy.load_state_dict(sd, strict=False)
        policy.eval().cpu()
        wrapper = policy.export_module()
        wrapper.eval().cpu()
        return wrapper, meta
    except Exception:
        pass

    # Self-contained fallback (does not depend on algos/)
    arch = str(meta.get("arch", "mlp")).lower()
    use_norm = bool(meta.get("empirical_norm", any(k.startswith("actor_norm.") for k in sd)))
    norm_eps = float(meta.get("norm_eps", 1e-4))
    if arch == "gru":
        wrapper = _StandaloneGRUInference(
            actor_dim=int(meta["actor_dim"]),
            action_dim=int(meta["action_dim"]),
            rnn_hidden=int(meta["rnn_hidden"]),
            rnn_layers=int(meta.get("rnn_layers", 1)),
            mlp_dims=[int(h) for h in meta.get("mlp_dims", [])],
            activation=str(meta.get("activation", "elu")),
            use_norm=use_norm,
            norm_eps=norm_eps,
        )
    else:
        wrapper = _StandaloneMLPInference(
            actor_dim=int(meta["actor_dim"]),
            action_dim=int(meta["action_dim"]),
            hidden_dims=[int(h) for h in meta.get("hidden_dims", [])],
            activation=str(meta.get("activation", "elu")),
            use_norm=use_norm,
            norm_eps=norm_eps,
        )

    w_sd = wrapper.state_dict()
    filtered = {k: v.detach().cpu() for k, v in sd.items() if k in w_sd and v.shape == w_sd[k].shape}
    wrapper.load_state_dict(filtered, strict=False)
    wrapper.eval().cpu()
    return wrapper, meta


# ---------------------------------------------------------------------------
# SDK Codegen Helpers (Python + C++17 + README)
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")


def _infer_control_hz(ckpt: dict[str, Any], schema: dict[str, Any], robot_name: str) -> float:
    for src in (schema, ckpt.get("config") or {}, ckpt.get("extra") or {}):
        if not isinstance(src, dict):
            continue
        if src.get("control_hz"):
            try:
                hz = float(src["control_hz"])
                if hz > 0.0:
                    return hz
            except Exception:
                pass
        if src.get("step_dt"):
            try:
                dt = float(src["step_dt"])
                if dt > 0.0:
                    return round(1.0 / dt, 3)
            except Exception:
                pass
        if src.get("sim_dt") and src.get("decimation"):
            try:
                dt = float(src["sim_dt"]) * int(src["decimation"])
                if dt > 0.0:
                    return round(1.0 / dt, 3)
            except Exception:
                pass
    # Best-effort lookup from robots.<robot_name>.spec if importable
    if robot_name and re.fullmatch(r"[A-Za-z0-9_]+", robot_name):
        try:
            mod = importlib.import_module(f"robots.{robot_name}.spec")
            for fn_name in ("build_robot_spec", f"build_{robot_name}_spec", "get_robot_spec"):
                fn = getattr(mod, fn_name, None)
                if callable(fn):
                    spec = fn()
                    step_dt = float(getattr(spec, "step_dt", 0.0))
                    if step_dt > 0.0:
                        return round(1.0 / step_dt, 3)
        except Exception:
            pass
    return 50.0


def _sanitize_cpp_ident(raw: str, idx: int, used: set[str]) -> str:
    s = str(raw).replace("@t-", "_tm").replace("@t", "_t")
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s or s[0].isdigit():
        s = f"col_{s}" if s else f"col_{idx}"
    if s in _CPP_KEYWORDS:
        s = f"{s}_col"
    cand = s
    if cand in used:
        cand = f"{s}_{idx}"
    while cand in used:
        cand = f"{cand}_x"
    used.add(cand)
    return cand


def _cpp_float(val: float) -> str:
    s = f"{float(val):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}f"


def _cpp_str(val: str) -> str:
    return json.dumps(str(val), ensure_ascii=True)


def _format_cpp_float_array(values: list[float], indent: str = "        ", per_line: int = 8) -> str:
    chunks: list[str] = []
    for i in range(0, len(values), per_line):
        row = ", ".join(_cpp_float(v) for v in values[i : i + per_line])
        chunks.append(f"{indent}{row}")
    return ",\n".join(chunks)


def _render_python_runner() -> str:
    return '''"""Zero-dependency ONNX policy inference runner (MLP & GRU).

Uses `onnxruntime` by default and automatically falls back to
`onnx.reference.ReferenceEvaluator` when `onnxruntime` is not installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class PolicyRunner:
    """Standalone ONNX policy inference runner for any robot morphology (MLP or GRU)."""

    def __init__(self, onnx_path: str | Path, schema_path: str | Path | None = None) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        if schema_path is None:
            candidate = self.onnx_path.parent / "interface_schema.json"
            schema_path = candidate if candidate.is_file() else None
        self.schema_path = Path(schema_path) if schema_path is not None else None
        self.schema: dict[str, Any] = (
            json.loads(self.schema_path.read_text(encoding="utf-8"))
            if self.schema_path is not None and self.schema_path.is_file()
            else {}
        )

        self._ort_sess: Any = None
        self._ref_eval: Any = None
        self._backend: str = ""
        self._init_session()

        self._h: np.ndarray | None = None
        self.reset(batch_size=1)

    def _init_session(self) -> None:
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self._ort_sess = ort.InferenceSession(
                str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._backend = "onnxruntime"
            inputs = {inp.name: list(inp.shape) for inp in self._ort_sess.get_inputs()}
            outputs = {out.name: list(out.shape) for out in self._ort_sess.get_outputs()}
        except ImportError:
            import onnx
            from onnx.reference import ReferenceEvaluator

            model = onnx.load(str(self.onnx_path))
            self._ref_eval = ReferenceEvaluator(model)
            self._backend = "onnx.reference.ReferenceEvaluator"
            inputs = {
                inp.name: [d.dim_value if d.dim_value > 0 else -1 for d in inp.type.tensor_type.shape.dim]
                for inp in model.graph.input
            }
            outputs = {
                out.name: [d.dim_value if d.dim_value > 0 else -1 for d in out.type.tensor_type.shape.dim]
                for out in model.graph.output
            }

        self._is_recurrent = "h_in" in inputs
        pol_schema = (self.schema.get("obs_groups") or {}).get("policy") or {}
        act_schema = self.schema.get("action") or {}

        obs_shape = inputs.get("obs", [-1, 0])
        act_shape = outputs.get("action", [-1, 0])
        self._obs_dim = int(obs_shape[-1]) if isinstance(obs_shape[-1], int) and obs_shape[-1] > 0 else int(pol_schema.get("dim", 0))
        self._action_dim = int(act_shape[-1]) if isinstance(act_shape[-1], int) and act_shape[-1] > 0 else int(act_schema.get("dim", 0))

        if self._is_recurrent:
            h_shape = inputs["h_in"]
            self._rnn_layers = int(h_shape[0])
            self._rnn_hidden = int(h_shape[2])
        else:
            self._rnn_layers = 0
            self._rnn_hidden = 0

        self._obs_names = list(pol_schema.get("columns") or [f"obs_{i}" for i in range(self._obs_dim)])
        self._action_names = list(act_schema.get("columns") or [f"act_{i}" for i in range(self._action_dim)])

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def is_recurrent(self) -> bool:
        return self._is_recurrent

    @property
    def rnn_layers(self) -> int:
        return self._rnn_layers

    @property
    def rnn_hidden(self) -> int:
        return self._rnn_hidden

    @property
    def obs_names(self) -> list[str]:
        return list(self._obs_names)

    @property
    def action_names(self) -> list[str]:
        return list(self._action_names)

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def hidden_state(self) -> np.ndarray | None:
        return None if self._h is None else self._h.copy()

    def describe(self) -> dict[str, Any]:
        return {
            "robot": self.schema.get("robot", "unknown"),
            "obs_dim": self._obs_dim,
            "action_dim": self._action_dim,
            "is_recurrent": self._is_recurrent,
            "rnn_layers": self._rnn_layers,
            "rnn_hidden": self._rnn_hidden,
            "obs_names": self.obs_names,
            "action_names": self.action_names,
            "backend": self._backend,
            "onnx_path": str(self.onnx_path),
        }

    def reset(self, batch_size: int = 1, h_init: np.ndarray | None = None) -> None:
        if not self._is_recurrent:
            self._h = None
            return
        if h_init is not None:
            self._h = np.asarray(h_init, dtype=np.float32).copy()
        else:
            self._h = np.zeros((self._rnn_layers, int(batch_size), self._rnn_hidden), dtype=np.float32)

    def _run_raw(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        if self._ort_sess is not None:
            return [np.asarray(o, dtype=np.float32) for o in self._ort_sess.run(None, feeds)]
        return [np.asarray(o, dtype=np.float32) for o in self._ref_eval.run(None, feeds)]

    def step_with_state(
        self, obs: np.ndarray, h_in: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        arr = np.asarray(obs, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self._obs_dim:
            raise ValueError(f"Expected obs shape ({self._obs_dim},) or (B, {self._obs_dim}), got {arr.shape}")

        if self._is_recurrent:
            if h_in is not None:
                h_cur = np.asarray(h_in, dtype=np.float32)
            else:
                if self._h is None or self._h.shape[1] != arr.shape[0]:
                    self.reset(batch_size=arr.shape[0])
                assert self._h is not None
                h_cur = self._h
            outs = self._run_raw({"obs": arr, "h_in": h_cur})
            action, h_out = outs[0], outs[1]
            self._h = h_out
            return (action[0] if squeeze else action), h_out

        action = self._run_raw({"obs": arr})[0]
        return (action[0] if squeeze else action), None

    def step(self, obs: np.ndarray, h_in: np.ndarray | None = None) -> np.ndarray:
        action, _ = self.step_with_state(obs, h_in=h_in)
        return action
'''


def _render_python_verify() -> str:
    return '''#!/usr/bin/env python3
"""Standalone numerical verification for an exported RL-Lab v3 ONNX inference bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from policy_runner import PolicyRunner


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Verify exported ONNX policy against reference test vectors.")
    parser.add_argument("--onnx", type=Path, default=root / "policy.onnx")
    parser.add_argument("--schema", type=Path, default=root / "interface_schema.json")
    parser.add_argument("--vectors", type=Path, default=root / "test_vectors.json")
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    runner = PolicyRunner(args.onnx, args.schema)
    tv = json.loads(args.vectors.read_text(encoding="utf-8"))
    vectors = tv["vectors"]

    max_act_err = 0.0
    max_h_err = 0.0
    for vec in vectors:
        obs = np.asarray(vec["obs"], dtype=np.float32)
        exp_act = np.asarray(vec["action"], dtype=np.float32)
        if runner.is_recurrent:
            h_in = np.asarray(vec["h_in"], dtype=np.float32)
            exp_h = np.asarray(vec["h_out"], dtype=np.float32)
            act, h_out = runner.step_with_state(obs, h_in=h_in)
            assert h_out is not None
            max_act_err = max(max_act_err, float(np.max(np.abs(act - exp_act))))
            max_h_err = max(max_h_err, float(np.max(np.abs(h_out - exp_h))))
        else:
            act = runner.step(obs)
            max_act_err = max(max_act_err, float(np.max(np.abs(act - exp_act))))

    # Smoke test stateful reset() + 1D step() interface
    runner.reset()
    _ = runner.step(np.asarray(vectors[0]["obs"], dtype=np.float32))

    max_err = max(max_act_err, max_h_err)
    ok = max_err < float(args.tol)
    info = runner.describe()
    status = "PASS" if ok else "FAIL"
    print(
        f"[{status}] robot={info['robot']} arch={'gru' if runner.is_recurrent else 'mlp'} "
        f"obs_dim={runner.obs_dim} action_dim={runner.action_dim} backend={runner.backend} "
        f"vectors={len(vectors)} max_action_err={max_act_err:.3e} "
        f"max_hidden_err={max_h_err:.3e} max_abs_err={max_err:.3e} tol={args.tol:.1e}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def _render_cpp_policy_meta(
    *,
    robot_name: str,
    arch: str,
    obs_cols: list[str],
    action_cols: list[str],
    is_recurrent: bool,
    rnn_layers: int,
    rnn_hidden: int,
    control_hz: float,
) -> str:
    obs_dim = len(obs_cols)
    act_dim = len(action_cols)
    obs_names_lines = ",\n".join(f"    {_cpp_str(c)}" for c in obs_cols)
    act_names_lines = ",\n".join(f"    {_cpp_str(c)}" for c in action_cols)

    used_obs: set[str] = set()
    obs_idx_lines = "\n".join(
        f"inline constexpr int {_sanitize_cpp_ident(c, i, used_obs)} = {i};"
        for i, c in enumerate(obs_cols)
    )
    used_act: set[str] = set()
    act_idx_lines = "\n".join(
        f"inline constexpr int {_sanitize_cpp_ident(c, i, used_act)} = {i};"
        for i, c in enumerate(action_cols)
    )

    return f'''// Auto-generated by RL-Lab v3 export_policy() — DO NOT EDIT BY HAND.
#pragma once

#include <array>
#include <cstddef>

namespace rl_policy {{

inline constexpr const char* kRobot = {_cpp_str(robot_name)};
inline constexpr const char* kPolicyType = {_cpp_str(arch)};
inline constexpr int kObsDim = {obs_dim};
inline constexpr int kActionDim = {act_dim};
inline constexpr bool kIsRecurrent = {"true" if is_recurrent else "false"};
inline constexpr int kRnnLayers = {rnn_layers if is_recurrent else 0};
inline constexpr int kRnnHidden = {rnn_hidden if is_recurrent else 0};
inline constexpr float kControlHz = {_cpp_float(control_hz)};

inline constexpr std::array<const char*, static_cast<std::size_t>(kObsDim)> kObsNames = {{
{obs_names_lines}
}};

inline constexpr std::array<const char*, static_cast<std::size_t>(kActionDim)> kActionNames = {{
{act_names_lines}
}};

namespace ObsIdx {{
{obs_idx_lines}
}}  // namespace ObsIdx

namespace ActIdx {{
{act_idx_lines}
}}  // namespace ActIdx

}}  // namespace rl_policy
'''


def _render_cpp_policy_runner() -> str:
    return '''// Header-only C++17 ONNX Runtime inference wrapper (MLP & GRU).
// Inference network only — zero control-law coupling.
#pragma once

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "policy_meta.hpp"

namespace rl_policy {

class PolicyRunner {
public:
    static constexpr std::size_t kObsSize = static_cast<std::size_t>(kObsDim);
    static constexpr std::size_t kActionSize = static_cast<std::size_t>(kActionDim);
    static constexpr std::size_t kHiddenSize =
        kIsRecurrent ? static_cast<std::size_t>(kRnnLayers * kRnnHidden) : static_cast<std::size_t>(0);
    static constexpr std::size_t kHiddenBufSize = kHiddenSize > 0 ? kHiddenSize : static_cast<std::size_t>(1);

    explicit PolicyRunner(const std::string& onnx_path, int intra_op_threads = 1)
        : env_(ORT_LOGGING_LEVEL_WARNING, "rl_policy"),
          session_options_(make_options(intra_op_threads)),
          session_(make_session(env_, onnx_path, session_options_)),
          memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        reset();
    }

    void reset() noexcept {
        obs_buf_.fill(0.0f);
        hidden_.fill(0.0f);
    }

    void set_hidden(const float* h_in) noexcept {
        if constexpr (kIsRecurrent) {
            if (h_in != nullptr) {
                std::memcpy(hidden_.data(), h_in, kHiddenSize * sizeof(float));
            }
        } else {
            (void)h_in;
        }
    }

    const float* hidden_data() const noexcept {
        return hidden_.data();
    }

    static constexpr std::size_t hidden_size() noexcept {
        return kHiddenSize;
    }

    void step(const float* obs, float* action_out) {
        if (obs == nullptr || action_out == nullptr) {
            throw std::invalid_argument("PolicyRunner::step received null pointer");
        }
        std::memcpy(obs_buf_.data(), obs, kObsSize * sizeof(float));

        const std::array<int64_t, 2> obs_shape = {1, static_cast<int64_t>(kObsDim)};
        Ort::Value obs_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, obs_buf_.data(), obs_buf_.size(), obs_shape.data(), obs_shape.size());

        if constexpr (kIsRecurrent) {
            const std::array<int64_t, 3> h_shape = {
                static_cast<int64_t>(kRnnLayers), 1, static_cast<int64_t>(kRnnHidden)};
            Ort::Value h_tensor = Ort::Value::CreateTensor<float>(
                memory_info_, hidden_.data(), kHiddenSize, h_shape.data(), h_shape.size());

            std::array<Ort::Value, 2> input_tensors = {std::move(obs_tensor), std::move(h_tensor)};
            static constexpr std::array<const char*, 2> kInputNames = {"obs", "h_in"};
            static constexpr std::array<const char*, 2> kOutputNames = {"action", "h_out"};

            auto outputs = session_.Run(
                Ort::RunOptions{nullptr},
                kInputNames.data(),
                input_tensors.data(),
                input_tensors.size(),
                kOutputNames.data(),
                kOutputNames.size());

            const float* act_ptr = outputs[0].GetTensorData<float>();
            const float* h_out_ptr = outputs[1].GetTensorData<float>();
            std::memcpy(action_out, act_ptr, kActionSize * sizeof(float));
            std::memcpy(hidden_.data(), h_out_ptr, kHiddenSize * sizeof(float));
        } else {
            static constexpr std::array<const char*, 1> kInputNames = {"obs"};
            static constexpr std::array<const char*, 1> kOutputNames = {"action"};

            auto outputs = session_.Run(
                Ort::RunOptions{nullptr},
                kInputNames.data(),
                &obs_tensor,
                1,
                kOutputNames.data(),
                kOutputNames.size());

            const float* act_ptr = outputs[0].GetTensorData<float>();
            std::memcpy(action_out, act_ptr, kActionSize * sizeof(float));
        }
    }

    std::array<float, kActionSize> step(const std::array<float, kObsSize>& obs) {
        std::array<float, kActionSize> action{};
        step(obs.data(), action.data());
        return action;
    }

private:
    static Ort::SessionOptions make_options(int intra_op_threads) {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(std::max(1, intra_op_threads));
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        return opts;
    }

    static Ort::Session make_session(
        Ort::Env& env, const std::string& onnx_path, const Ort::SessionOptions& opts) {
#ifdef _WIN32
        const std::wstring wpath(onnx_path.begin(), onnx_path.end());
        return Ort::Session(env, wpath.c_str(), opts);
#else
        return Ort::Session(env, onnx_path.c_str(), opts);
#endif
    }

    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::Session session_;
    Ort::MemoryInfo memory_info_;
    std::array<float, kObsSize> obs_buf_{};
    std::array<float, kHiddenBufSize> hidden_{};
};

}  // namespace rl_policy
'''


def _flatten_nested_floats(nested: Any) -> list[float]:
    arr = np.asarray(nested, dtype=np.float32).reshape(-1)
    return [float(x) for x in arr.tolist()]


def _render_cpp_test_vectors(ref_vectors: list[dict[str, Any]], is_recurrent: bool) -> str:
    n_vec = len(ref_vectors)
    entries: list[str] = []
    for vec in ref_vectors:
        obs_vals = _flatten_nested_floats(vec["obs"])
        act_vals = _flatten_nested_floats(vec["action"])
        if is_recurrent:
            h_in_vals = _flatten_nested_floats(vec["h_in"])
            h_out_vals = _flatten_nested_floats(vec["h_out"])
        else:
            h_in_vals = [0.0]
            h_out_vals = [0.0]

        entry = (
            "    {\n"
            "        {{\n"
            f"{_format_cpp_float_array(obs_vals, indent='            ')}\n"
            "        }},\n"
            "        {{\n"
            f"{_format_cpp_float_array(act_vals, indent='            ')}\n"
            "        }},\n"
            "        {{\n"
            f"{_format_cpp_float_array(h_in_vals, indent='            ')}\n"
            "        }},\n"
            "        {{\n"
            f"{_format_cpp_float_array(h_out_vals, indent='            ')}\n"
            "        }}\n"
            "    }"
        )
        entries.append(entry)

    body = ",\n".join(entries)
    return f'''// Auto-generated numerical parity test vectors (zero JSON dependency).
#pragma once

#include <array>
#include <cstddef>

#include "policy_meta.hpp"

namespace rl_policy {{

inline constexpr int kNumTestVectors = {n_vec};
inline constexpr std::size_t kTestHiddenSize =
    kIsRecurrent ? static_cast<std::size_t>(kRnnLayers * kRnnHidden) : static_cast<std::size_t>(1);

struct TestVector {{
    std::array<float, static_cast<std::size_t>(kObsDim)> obs;
    std::array<float, static_cast<std::size_t>(kActionDim)> expected_action;
    std::array<float, kTestHiddenSize> h_in;
    std::array<float, kTestHiddenSize> expected_h_out;
}};

inline constexpr std::array<TestVector, static_cast<std::size_t>(kNumTestVectors)> kTestVectors = {{{{
{body}
}}}};

}}  // namespace rl_policy
'''


def _render_cpp_verify() -> str:
    return '''// Standalone C++17 numerical verification against embedded PyTorch reference vectors.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include "policy_meta.hpp"
#include "policy_runner.hpp"
#include "test_vectors.hpp"

namespace {

std::string resolve_model_path(int argc, char** argv) {
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\\0') {
        return std::string(argv[1]);
    }
    static constexpr const char* kCandidates[] = {
        "policy.onnx",
        "../policy.onnx",
        "../../policy.onnx",
    };
    for (const char* path : kCandidates) {
        std::ifstream f(path, std::ios::binary);
        if (f.good()) {
            return std::string(path);
        }
    }
    return "policy.onnx";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string model_path = resolve_model_path(argc, argv);
        const float tol = (argc > 2) ? std::stof(argv[2]) : 1e-5f;

        rl_policy::PolicyRunner runner(model_path);

        float max_act_err = 0.0f;
        float max_h_err = 0.0f;

        for (std::size_t i = 0; i < rl_policy::kTestVectors.size(); ++i) {
            const auto& tv = rl_policy::kTestVectors[i];
            if constexpr (rl_policy::kIsRecurrent) {
                runner.set_hidden(tv.h_in.data());
            }
            const auto action = runner.step(tv.obs);

            for (std::size_t j = 0; j < action.size(); ++j) {
                max_act_err = std::max(max_act_err, std::fabs(action[j] - tv.expected_action[j]));
            }
            if constexpr (rl_policy::kIsRecurrent) {
                const float* h_out = runner.hidden_data();
                for (std::size_t j = 0; j < rl_policy::PolicyRunner::hidden_size(); ++j) {
                    max_h_err = std::max(max_h_err, std::fabs(h_out[j] - tv.expected_h_out[j]));
                }
            }
        }

        // Smoke-check stateful reset() + step()
        runner.reset();
        (void)runner.step(rl_policy::kTestVectors[0].obs);

        const float max_err = std::max(max_act_err, max_h_err);
        const bool ok = max_err < tol;
        std::cout << "[" << (ok ? "PASS" : "FAIL") << "] "
                  << "robot=" << rl_policy::kRobot
                  << " arch=" << rl_policy::kPolicyType
                  << " obs_dim=" << rl_policy::kObsDim
                  << " action_dim=" << rl_policy::kActionDim
                  << " vectors=" << rl_policy::kNumTestVectors
                  << std::scientific << std::setprecision(3)
                  << " max_action_err=" << max_act_err
                  << " max_hidden_err=" << max_h_err
                  << " max_abs_err=" << max_err
                  << " tol=" << tol << "\\n";
        return ok ? 0 : 1;
    } catch (const std::exception& exc) {
        std::cerr << "[FAIL] " << exc.what() << "\\n";
        return 1;
    }
}
'''


def _render_cpp_cmakelists() -> str:
    return '''cmake_minimum_required(VERSION 3.16)
project(rl_policy_sdk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to ONNX Runtime C++ SDK root (contains include/ and lib/)")
if(NOT ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
    set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
endif()

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS "${ONNXRUNTIME_ROOT}"
    PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session
)

find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    HINTS "${ONNXRUNTIME_ROOT}"
    PATH_SUFFIXES lib lib64
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR
        "ONNX Runtime C++ SDK not found. Pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.x.x")
endif()

add_library(rl_policy_sdk INTERFACE)
target_include_directories(rl_policy_sdk INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${ONNXRUNTIME_INCLUDE_DIR}"
)
target_link_libraries(rl_policy_sdk INTERFACE "${ONNXRUNTIME_LIBRARY}")
target_compile_features(rl_policy_sdk INTERFACE cxx_std_17)

add_executable(policy_verify src/verify.cpp)
target_link_libraries(policy_verify PRIVATE rl_policy_sdk)
if(MSVC)
    target_compile_options(policy_verify PRIVATE /W4)
else()
    target_compile_options(policy_verify PRIVATE -Wall -Wextra)
endif()
'''


def _render_bundle_readme(
    *,
    robot_name: str,
    arch: str,
    actor_dim: int,
    action_dim: int,
    is_recurrent: bool,
    rnn_layers: int,
    rnn_hidden: int,
    control_hz: float,
    onnx_err: float | None,
) -> str:
    err_str = f"{onnx_err:.2e}" if onnx_err is not None else "n/a"
    rnn_str = f" (GRU {rnn_layers}x{rnn_hidden})" if is_recurrent else ""
    return f'''# RL-Lab v3 Policy Inference Bundle (`{robot_name}`)

- **Policy**: `{arch}`{rnn_str} | **Obs**: `{actor_dim}` | **Action**: `{action_dim}` | **Control**: `{control_hz:g} Hz` | **Verified Max Error**: `{err_str}`
- **Files**: `policy.onnx` (opset 17), `policy.ts`, `interface_schema.json`, `test_vectors.json`, `python/`, `cpp/`

## Python Quickstart (3 lines)
```python
import numpy as np
from python.policy_runner import PolicyRunner

runner = PolicyRunner("policy.onnx")   # auto-loads interface_schema.json; uses onnxruntime or onnx fallback
runner.reset()                         # resets GRU hidden state (no-op for MLP)
action = runner.step(np.zeros(runner.obs_dim, dtype=np.float32))
```
Verify numerical parity against PyTorch reference vectors:
```bash
python python/verify.py
```

## C++17 Quickstart (3 lines)
```cpp
#include "policy_runner.hpp"
rl_policy::PolicyRunner runner("policy.onnx");
auto action = runner.step(obs);  // std::array<float, rl_policy::kObsDim> -> std::array<float, rl_policy::kActionDim>
```
Build & run C++ verification (`ONNXRUNTIME_ROOT` = extracted ONNX Runtime C++ SDK):
```bash
cmake -S cpp -B cpp/build -DONNXRUNTIME_ROOT=/path/to/onnxruntime && cmake --build cpp/build -j
./cpp/build/policy_verify policy.onnx
```
'''


# ---------------------------------------------------------------------------
# Main Export API
# ---------------------------------------------------------------------------

def export_policy(
    ckpt_path: str | Path,
    out_dir: str | Path,
    *,
    fmt: str = "bundle",
    verify: bool = True,
    num_test_vectors: int = 10,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export a trained checkpoint to ONNX / TorchScript / complete Python+C++17 SDK bundle.

    Args:
        ckpt_path: Path to `.pt` checkpoint saved by `LabSession.save_checkpoint`.
        out_dir: Directory where exported artifacts will be written.
        fmt: One of `"onnx"`, `"torchscript"` (`"ts"`), or `"bundle"` (default: exports ONNX + TS + SDKs + zip).
        verify: Run `onnx.checker.check_model` and PyTorch-vs-TorchScript/ONNX numerical parity (<1e-5).
        num_test_vectors: Number of random test vectors embedded in `test_vectors.json` & `test_vectors.hpp`.
        opset_version: ONNX opset version (default: 17).
    """
    ckpt_file = Path(ckpt_path).resolve()
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    fmt_norm = str(fmt).lower()
    if fmt_norm == "ts":
        fmt_norm = "torchscript"
    if fmt_norm not in ("onnx", "torchscript", "bundle"):
        raise ValueError(f"Unsupported export fmt '{fmt}'. Expected 'onnx', 'torchscript', or 'bundle'.")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
    wrapper, meta = build_inference_wrapper(ckpt)
    wrapper.eval().cpu()

    arch = str(meta.get("arch", "mlp")).lower()
    is_recurrent = arch == "gru"
    actor_dim = int(meta["actor_dim"])
    action_dim = int(meta["action_dim"])
    rnn_hidden = int(meta.get("rnn_hidden", 0))
    rnn_layers = int(meta.get("rnn_layers", 1))

    # Build deterministic dummy inputs + test vectors
    gen = torch.Generator(device="cpu")
    gen.manual_seed(202603)
    test_obs = torch.randn((int(num_test_vectors), actor_dim), generator=gen, dtype=torch.float32)

    if is_recurrent:
        test_h_in = torch.randn(
            (int(num_test_vectors), rnn_layers, 1, rnn_hidden), generator=gen, dtype=torch.float32
        )
        dummy_obs = torch.zeros((1, actor_dim), dtype=torch.float32)
        dummy_h = torch.zeros((rnn_layers, 1, rnn_hidden), dtype=torch.float32)
        dummy_inputs: tuple[torch.Tensor, ...] = (dummy_obs, dummy_h)
        input_names = ["obs", "h_in"]
        output_names = ["action", "h_out"]
        dynamic_axes = {
            "obs": {0: "batch"},
            "h_in": {1: "batch"},
            "action": {0: "batch"},
            "h_out": {1: "batch"},
        }
    else:
        test_h_in = None
        dummy_obs = torch.zeros((1, actor_dim), dtype=torch.float32)
        dummy_inputs = (dummy_obs,)
        input_names = ["obs"]
        output_names = ["action"]
        dynamic_axes = {"obs": {0: "batch"}, "action": {0: "batch"}}

    # Generate reference PyTorch outputs on test vectors
    ref_vectors: list[dict[str, Any]] = []
    with torch.no_grad():
        for i in range(int(num_test_vectors)):
            obs_i = test_obs[i : i + 1]
            if is_recurrent:
                assert test_h_in is not None
                h_i = test_h_in[i]
                act_i, h_out_i = wrapper(obs_i, h_i)
                ref_vectors.append(
                    {
                        "obs": obs_i.squeeze(0).tolist(),
                        "h_in": h_i.tolist(),
                        "action": act_i.squeeze(0).tolist(),
                        "h_out": h_out_i.tolist(),
                    }
                )
            else:
                act_i = wrapper(obs_i)
                ref_vectors.append(
                    {
                        "obs": obs_i.squeeze(0).tolist(),
                        "action": act_i.squeeze(0).tolist(),
                    }
                )

    # Save interface_schema.json & test_vectors.json
    schema = ckpt.get("interface_schema") or {
        "schema_version": "v3.1",
        "robot": ckpt.get("robot", "unknown"),
        "obs_groups": {"policy": {"dim": actor_dim, "columns": [f"obs_{i}" for i in range(actor_dim)]}},
        "action": {"dim": action_dim, "columns": [f"act_{i}" for i in range(action_dim)]},
    }
    robot_name = str(schema.get("robot") or ckpt.get("robot") or "unknown")
    control_hz = _infer_control_hz(ckpt, schema, robot_name)

    obs_cols = list(((schema.get("obs_groups") or {}).get("policy") or {}).get("columns") or [])
    if len(obs_cols) != actor_dim:
        obs_cols = [f"obs_{i}" for i in range(actor_dim)]
    action_cols = list((schema.get("action") or {}).get("columns") or [])
    if len(action_cols) != action_dim:
        action_cols = [f"act_{i}" for i in range(action_dim)]

    schema_path = out_path / "interface_schema.json"
    _atomic_write_json(schema_path, schema)

    tv_path = out_path / "test_vectors.json"
    _atomic_write_json(
        tv_path,
        {
            "arch": arch,
            "is_recurrent": is_recurrent,
            "actor_dim": actor_dim,
            "action_dim": action_dim,
            "rnn_layers": rnn_layers if is_recurrent else 0,
            "rnn_hidden": rnn_hidden if is_recurrent else 0,
            "num_vectors": len(ref_vectors),
            "vectors": ref_vectors,
        },
    )

    top_files: list[str] = ["interface_schema.json", "test_vectors.json"]
    bundle_rel_files: list[str] = ["interface_schema.json", "test_vectors.json"]
    verification: dict[str, Any] = {
        "verified": False,
        "onnx_checker_ok": None,
        "onnx_backend": None,
        "onnx_max_abs_err": None,
        "torchscript_max_abs_err": None,
        "tolerance": 1e-5,
    }

    onnx_path: Path | None = None
    ts_path: Path | None = None

    # Export ONNX
    if fmt_norm in ("onnx", "bundle"):
        onnx_path = out_path / "policy.onnx"
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy_inputs,
                str(onnx_path),
                export_params=True,
                opset_version=int(opset_version),
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
            )
        top_files.append("policy.onnx")
        bundle_rel_files.append("policy.onnx")

        if verify:
            model_proto = onnx.load(str(onnx_path))
            onnx.checker.check_model(model_proto)
            verification["onnx_checker_ok"] = True

            runner = OnnxInferenceRunner(onnx_path)
            verification["onnx_backend"] = runner.backend
            max_err = 0.0
            for vec in ref_vectors:
                if is_recurrent:
                    feeds = {
                        "obs": np.asarray(vec["obs"], dtype=np.float32)[None, :],
                        "h_in": np.asarray(vec["h_in"], dtype=np.float32),
                    }
                    outs = runner.run(feeds)
                    err_a = float(np.max(np.abs(outs[0][0] - np.asarray(vec["action"], dtype=np.float32))))
                    err_h = float(np.max(np.abs(outs[1] - np.asarray(vec["h_out"], dtype=np.float32))))
                    max_err = max(max_err, err_a, err_h)
                else:
                    feeds = {"obs": np.asarray(vec["obs"], dtype=np.float32)[None, :]}
                    outs = runner.run(feeds)
                    err_a = float(np.max(np.abs(outs[0][0] - np.asarray(vec["action"], dtype=np.float32))))
                    max_err = max(max_err, err_a)
            verification["onnx_max_abs_err"] = float(max_err)

    # Export TorchScript
    if fmt_norm in ("torchscript", "bundle"):
        ts_path = out_path / "policy.ts"
        with torch.no_grad():
            try:
                traced = torch.jit.trace(wrapper, dummy_inputs)
            except Exception:
                traced = torch.jit.script(wrapper)
            traced.save(str(ts_path))
        top_files.append("policy.ts")
        bundle_rel_files.append("policy.ts")

        if verify:
            loaded_ts = torch.jit.load(str(ts_path), map_location="cpu")
            loaded_ts.eval()
            max_ts_err = 0.0
            with torch.no_grad():
                for vec in ref_vectors:
                    obs_t = torch.tensor(vec["obs"], dtype=torch.float32).unsqueeze(0)
                    if is_recurrent:
                        h_t = torch.tensor(vec["h_in"], dtype=torch.float32)
                        a_ts, h_ts = loaded_ts(obs_t, h_t)
                        err_a = float((a_ts.squeeze(0) - torch.tensor(vec["action"])).abs().max().item())
                        err_h = float((h_ts - torch.tensor(vec["h_out"])).abs().max().item())
                        max_ts_err = max(max_ts_err, err_a, err_h)
                    else:
                        a_ts = loaded_ts(obs_t)
                        err_a = float((a_ts.squeeze(0) - torch.tensor(vec["action"])).abs().max().item())
                        max_ts_err = max(max_ts_err, err_a)
            verification["torchscript_max_abs_err"] = float(max_ts_err)

    if verify:
        checks: list[bool] = []
        if onnx_path is not None:
            checks.append(bool(verification["onnx_checker_ok"]))
            checks.append(
                verification["onnx_max_abs_err"] is not None
                and verification["onnx_max_abs_err"] < verification["tolerance"]
            )
        if ts_path is not None:
            checks.append(
                verification["torchscript_max_abs_err"] is not None
                and verification["torchscript_max_abs_err"] < verification["tolerance"]
            )
        verification["verified"] = bool(checks) and all(checks)
        if not verification["verified"]:
            raise RuntimeError(f"Export verification failed: {verification}")

    # Generate Python + C++17 inference SDKs & README for bundle exports
    sdk_files: list[str] = []
    if fmt_norm == "bundle":
        py_runner_rel = "python/policy_runner.py"
        py_verify_rel = "python/verify.py"
        cpp_meta_rel = "cpp/include/policy_meta.hpp"
        cpp_runner_rel = "cpp/include/policy_runner.hpp"
        cpp_tv_rel = "cpp/include/test_vectors.hpp"
        cpp_verify_rel = "cpp/src/verify.cpp"
        cpp_cmake_rel = "cpp/CMakeLists.txt"
        readme_rel = "README.md"

        _atomic_write_text(out_path / py_runner_rel, _render_python_runner())
        _atomic_write_text(out_path / py_verify_rel, _render_python_verify())
        _atomic_write_text(
            out_path / cpp_meta_rel,
            _render_cpp_policy_meta(
                robot_name=robot_name,
                arch=arch,
                obs_cols=obs_cols,
                action_cols=action_cols,
                is_recurrent=is_recurrent,
                rnn_layers=rnn_layers,
                rnn_hidden=rnn_hidden,
                control_hz=control_hz,
            ),
        )
        _atomic_write_text(out_path / cpp_runner_rel, _render_cpp_policy_runner())
        _atomic_write_text(out_path / cpp_tv_rel, _render_cpp_test_vectors(ref_vectors, is_recurrent))
        _atomic_write_text(out_path / cpp_verify_rel, _render_cpp_verify())
        _atomic_write_text(out_path / cpp_cmake_rel, _render_cpp_cmakelists())
        _atomic_write_text(
            out_path / readme_rel,
            _render_bundle_readme(
                robot_name=robot_name,
                arch=arch,
                actor_dim=actor_dim,
                action_dim=action_dim,
                is_recurrent=is_recurrent,
                rnn_layers=rnn_layers,
                rnn_hidden=rnn_hidden,
                control_hz=control_hz,
                onnx_err=verification.get("onnx_max_abs_err"),
            ),
        )

        top_files.append(readme_rel)
        sdk_files = [
            "policy.onnx",
            "policy.ts",
            "interface_schema.json",
            "test_vectors.json",
            readme_rel,
            py_runner_rel,
            py_verify_rel,
            cpp_meta_rel,
            cpp_runner_rel,
            cpp_tv_rel,
            cpp_verify_rel,
            cpp_cmake_rel,
        ]
        bundle_rel_files = list(sdk_files)

    report: dict[str, Any] = {
        "ok": True,
        "sdk_version": EXPORT_SDK_VERSION,
        "format": fmt_norm,
        "ckpt_path": str(ckpt_file),
        "out_dir": str(out_path),
        "robot": robot_name,
        "exp_id": ckpt.get("exp_id", "unknown"),
        "arch": arch,
        "is_recurrent": is_recurrent,
        "actor_dim": actor_dim,
        "action_dim": action_dim,
        "rnn_layers": rnn_layers if is_recurrent else 0,
        "rnn_hidden": rnn_hidden if is_recurrent else 0,
        "critic_hidden_dims": list(meta["critic_hidden_dims"]) if meta.get("critic_hidden_dims") is not None else None,
        "norm_eps": float(meta.get("norm_eps", 1e-4)),
        "control_hz": control_hz,
        "opset_version": int(opset_version),
        "input_names": input_names,
        "output_names": output_names,
        "verification": verification,
        "files": list(top_files) + ["export_report.json"],
        "sdk_files": sdk_files,
        "bundle_path": None,
    }

    report_path = out_path / "export_report.json"
    _atomic_write_json(report_path, report)

    if fmt_norm == "bundle":
        bundle_path = out_path / "bundle.zip"
        tmp_zip = bundle_path.with_suffix(f".zip.tmp.{os.getpid()}")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in bundle_rel_files + ["export_report.json"]:
                fp = out_path / rel
                if fp.is_file():
                    zf.write(fp, arcname=rel)
        os.replace(tmp_zip, bundle_path)
        report["bundle_path"] = str(bundle_path)
        report["files"].append(bundle_path.name)
        _atomic_write_json(report_path, report)

    return report
