"""Single-source-of-truth Python @dataclass configuration & experiment registry for RL-Lab v3."""

from __future__ import annotations

import copy
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from enum import Enum
import importlib
import importlib.util
import itertools
import json
from pathlib import Path
import re
import sys
import types
from typing import (
    Any,
    Callable,
    Literal,
    Optional,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from .provenance import dump_yaml


# ---------------------------------------------------------------------------
# Field metadata helper & base dataclasses
# ---------------------------------------------------------------------------

def cfg_field(
    default: Any = MISSING,
    *,
    default_factory: Any = MISSING,
    group: str = "",
    description: str = "",
    choices: list[Any] | tuple[Any, ...] | None = None,
    min_val: float | int | None = None,
    max_val: float | int | None = None,
    step: float | int | None = None,
    readonly: bool = False,
) -> Any:
    """Create a dataclass field carrying UI/schema metadata."""
    meta: dict[str, Any] = {}
    if group:
        meta["group"] = group
    if description:
        meta["description"] = description
    if choices is not None:
        meta["choices"] = list(choices)
    if min_val is not None:
        meta["min"] = min_val
    if max_val is not None:
        meta["max"] = max_val
    if step is not None:
        meta["step"] = step
    if readonly:
        meta["readonly"] = True
    kwargs: dict[str, Any] = {"metadata": meta}
    if default is not MISSING:
        kwargs["default"] = default
    if default_factory is not MISSING:
        kwargs["default_factory"] = default_factory
    return field(**kwargs)


@dataclass
class AlgoCfg:
    """Default RL algorithm hyperparameters (extensible by subclassing)."""

    name: str = cfg_field(
        "ppo",
        group="algo",
        description="RL algorithm name",
        choices=["ppo", "ppo_gru", "distill"],
    )
    lr: float = cfg_field(3e-4, group="algo", description="Learning rate", min_val=1e-6, max_val=1e-1)
    gamma: float = cfg_field(0.99, group="algo", description="Discount factor", min_val=0.8, max_val=0.9999)
    lam: float = cfg_field(0.95, group="algo", description="GAE lambda", min_val=0.5, max_val=1.0)
    clip_param: float = cfg_field(0.2, group="algo", description="PPO clip epsilon", min_val=0.05, max_val=0.5)
    entropy_coef: float = cfg_field(0.005, group="algo", description="Entropy bonus coefficient", min_val=0.0, max_val=0.2)
    value_loss_coef: float = cfg_field(1.0, group="algo", description="Value loss coefficient", min_val=0.0, max_val=10.0)
    num_learning_epochs: int = cfg_field(5, group="algo", description="PPO epochs per update", min_val=1, max_val=20)
    num_mini_batches: int = cfg_field(4, group="algo", description="Mini-batches per epoch", min_val=1, max_val=64)
    max_grad_norm: float = cfg_field(1.0, group="algo", description="Gradient norm clipping", min_val=0.1, max_val=10.0)
    desired_kl: float = cfg_field(0.01, group="algo", description="Target KL for adaptive LR", min_val=1e-4, max_val=0.2)
    schedule: str = cfg_field("adaptive", group="algo", description="LR schedule", choices=["adaptive", "fixed"])
    hidden_dims: list[int] = cfg_field(
        default_factory=lambda: [256, 128, 64],
        group="algo",
        description="MLP hidden layer widths",
    )
    critic_hidden_dims: tuple[int, ...] | None = cfg_field(
        None,
        group="algo",
        description="Optional asymmetric critic hidden layer widths (defaults to hidden_dims)",
    )
    activation: str = cfg_field("elu", group="algo", description="Network activation", choices=["elu", "relu", "tanh", "silu", "lrelu"])
    init_noise_std: float = cfg_field(0.25, group="algo", description="Initial action std", min_val=0.01, max_val=2.0)
    empirical_norm: bool = cfg_field(True, group="algo", description="Enable EmpiricalNormalizer")
    norm_eps: float = cfg_field(1e-2, group="algo", description="EmpiricalNormalizer epsilon", min_val=1e-8, max_val=1.0)
    recurrent: bool = cfg_field(False, group="algo", description="Use GRU recurrent policy")
    rnn_hidden: int = cfg_field(128, group="algo", description="GRU hidden dimension", min_val=16, max_val=1024)
    rnn_layers: int = cfg_field(1, group="algo", description="GRU layer count", min_val=1, max_val=4)
    symmetry_coef: float = cfg_field(0.0, group="algo", description="Mirror symmetry loss weight", min_val=0.0, max_val=10.0)
    extra: dict[str, Any] = cfg_field(default_factory=dict, group="algo", description="Algorithm-specific overrides")


@dataclass
class BaseExperimentCfg:
    """Base dataclass configuration for all RL-Lab v3 experiments."""

    id: str = cfg_field("", group="meta", description="Unique experiment identifier", readonly=True)
    title: str = cfg_field("", group="meta", description="Human-readable experiment title", readonly=True)
    description: str = cfg_field("", group="meta", description="Experiment description", readonly=True)
    robot: str = cfg_field("", group="meta", description="Target robot morphology ID", readonly=True)
    num_envs: int = cfg_field(256, group="training", description="Parallel simulation environments", min_val=1, max_val=8192)
    seed: int = cfg_field(42, group="training", description="Random seed", min_val=0, max_val=2**31 - 1)
    total_iters: int = cfg_field(100, group="training", description="Total training iterations", min_val=1, max_val=100000)
    steps_per_env: int = cfg_field(24, group="training", description="Rollout steps per env per iteration", min_val=4, max_val=512)
    save_interval: int = cfg_field(25, group="training", description="Checkpoint save interval (iters)", min_val=1, max_val=5000)
    eval_interval: int = cfg_field(50, group="training", description="Periodic evaluation interval (iters)", min_val=0, max_val=5000)
    gui: bool = cfg_field(False, group="runtime", description="Render GUI on VNC DISPLAY=:99")
    compile_control: bool = cfg_field(False, group="runtime", description="Enable torch.compile for ControlPipeline")
    algo: AlgoCfg = field(default_factory=AlgoCfg)
    rewards: dict[str, float] = cfg_field(default_factory=dict, group="rewards", description="Reward term weights")
    eval_suites: list[str] = cfg_field(
        default_factory=lambda: ["balance"],
        group="eval",
        description="Physical evaluation suites to run",
    )
    tags: list[str] = cfg_field(default_factory=list, group="meta", description="Experiment tags")
    extra: dict[str, Any] = cfg_field(default_factory=dict, group="extra", description="Custom experiment fields")


# ---------------------------------------------------------------------------
# Serialization & dynamic JSON Schema generation
# ---------------------------------------------------------------------------

def to_dict(cfg: Any) -> Any:
    """Recursively convert dataclass config into plain JSON-serializable Python objects."""
    if is_dataclass(cfg) and not isinstance(cfg, type):
        return {f.name: to_dict(getattr(cfg, f.name)) for f in fields(cfg)}
    if isinstance(cfg, Enum):
        return cfg.value
    if isinstance(cfg, dict):
        return {str(k): to_dict(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [to_dict(v) for v in cfg]
    if isinstance(cfg, Path):
        return str(cfg)
    return cfg


def to_yaml(cfg: Any) -> str:
    """Serialize dataclass or dict config to clean YAML."""
    return dump_yaml(to_dict(cfg))


def _is_optional(tp: Any) -> bool:
    origin = get_origin(tp)
    if origin is Union or origin is types.UnionType:
        return type(None) in get_args(tp)
    return False


def _unwrap_optional(tp: Any) -> Any:
    origin = get_origin(tp)
    if origin is Union or origin is types.UnionType:
        args = [a for a in get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _infer_type_name(val: Any, annotation: Any = None) -> tuple[str, list[Any] | None]:
    ann = _unwrap_optional(annotation) if annotation is not None else None
    choices: list[Any] | None = None

    if ann is not None:
        origin = get_origin(ann)
        if origin is Literal:
            lit_args = list(get_args(ann))
            choices = lit_args
            if lit_args:
                tname, _ = _infer_type_name(lit_args[0], type(lit_args[0]))
                return tname, choices
        if isinstance(ann, type) and issubclass(ann, Enum):
            choices = [e.value for e in ann]
            return "str", choices
        if ann is bool:
            return "bool", choices
        if ann is int:
            return "int", choices
        if ann is float:
            return "float", choices
        if ann is str:
            return "str", choices
        if origin in (list, tuple):
            elem_args = get_args(ann)
            if elem_args:
                elem_t, _ = _infer_type_name(None, elem_args[0])
                if elem_t in ("int", "float", "str", "bool"):
                    return f"list[{elem_t}]", choices
            return "list", choices
        if origin is dict:
            return "dict", choices

    if isinstance(val, bool):
        return "bool", choices
    if isinstance(val, int):
        return "int", choices
    if isinstance(val, float):
        return "float", choices
    if isinstance(val, str):
        return "str", choices
    if isinstance(val, (list, tuple)):
        if val:
            first = val[0]
            if isinstance(first, bool):
                return "list[bool]", choices
            if isinstance(first, int):
                return "list[int]", choices
            if isinstance(first, float):
                return "list[float]", choices
            if isinstance(first, str):
                return "list[str]", choices
        return "list", choices
    if isinstance(val, dict):
        return "dict", choices
    return "any", choices


def _collect_schema(
    obj: Any,
    prefix: str,
    default_group: str,
    out: list[dict[str, Any]],
) -> None:
    if is_dataclass(obj) and not isinstance(obj, type):
        try:
            hints = get_type_hints(type(obj))
        except Exception:
            hints = {}
        for f in fields(obj):
            val = getattr(obj, f.name)
            path = f"{prefix}.{f.name}" if prefix else f.name
            meta = dict(f.metadata or {})
            group = meta.get("group") or (default_group if prefix else f.name if is_dataclass(val) or isinstance(val, dict) else "general")
            desc = meta.get("description", "")

            if is_dataclass(val) and not isinstance(val, type):
                _collect_schema(val, path, group, out)
                continue
            if isinstance(val, dict):
                if val:
                    _collect_schema(val, path, group, out)
                continue

            tname, ann_choices = _infer_type_name(val, hints.get(f.name))
            choices = meta.get("choices", ann_choices)
            entry: dict[str, Any] = {
                "path": path,
                "type": tname,
                "default": to_dict(val),
                "group": group,
                "description": desc or f.name.replace("_", " "),
                "choices": choices,
            }
            for extra_key in ("min", "max", "step", "readonly"):
                if extra_key in meta:
                    entry[extra_key] = meta[extra_key]
            out.append(entry)
    elif isinstance(obj, dict):
        for k, val in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if is_dataclass(val) and not isinstance(val, type):
                _collect_schema(val, path, default_group, out)
            elif isinstance(val, dict):
                if val:
                    _collect_schema(val, path, default_group, out)
            else:
                tname, _ = _infer_type_name(val)
                out.append({
                    "path": path,
                    "type": tname,
                    "default": to_dict(val),
                    "group": default_group or "general",
                    "description": str(k).replace("_", " "),
                    "choices": None,
                })


def to_json_schema(cfg: Any) -> list[dict[str, Any]]:
    """Generate dynamic UI field metadata list `{path, type, default, group, description, choices}`."""
    out: list[dict[str, Any]] = []
    _collect_schema(cfg, "", "general", out)
    return out


# ---------------------------------------------------------------------------
# Dot-notation overrides & automatic type parsing
# ---------------------------------------------------------------------------

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?((\d+\.\d*|\.\d+)([eE][+-]?\d+)?|\d+[eE][+-]?\d+)$")


def _auto_parse_scalar(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


def parse_override_value(raw: Any, target_type: Any = None, current_value: Any = None) -> Any:
    """Parse/coerce a CLI or Web override value to match the target field's type."""
    optional = _is_optional(target_type) if target_type is not None else False
    ann = _unwrap_optional(target_type) if target_type is not None else None
    origin = get_origin(ann) if ann is not None else None

    if optional:
        if raw is None:
            return None
        if isinstance(raw, str) and raw.strip().lower() in ("", "none", "null"):
            return None

    if ann is None and current_value is not None:
        if isinstance(current_value, bool):
            ann = bool
        elif isinstance(current_value, int):
            ann = int
        elif isinstance(current_value, float):
            ann = float
        elif isinstance(current_value, str):
            ann = str
        elif isinstance(current_value, list):
            origin = list
            ann = list
        elif isinstance(current_value, tuple):
            origin = tuple
            ann = tuple
        elif isinstance(current_value, dict):
            origin = dict
            ann = dict

    # Handle non-string inputs (e.g. from JSON API)
    if not isinstance(raw, str):
        if ann is bool and isinstance(raw, (int, float)):
            return bool(raw)
        if ann is float and isinstance(raw, int) and not isinstance(raw, bool):
            return float(raw)
        if ann is int and isinstance(raw, float) and raw.is_integer():
            return int(raw)
        if origin is tuple and isinstance(raw, (list, tuple)):
            args = get_args(ann) if ann is not None else ()
            elem_type = args[0] if args and args[0] is not Ellipsis else None
            return tuple(parse_override_value(x, elem_type) for x in raw)
        if origin is list and isinstance(raw, (list, tuple)):
            args = get_args(ann) if ann is not None else ()
            elem_type = args[0] if args else None
            return [parse_override_value(x, elem_type) for x in raw]
        return raw

    s = raw.strip()
    if ann is bool:
        low = s.lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Cannot parse boolean override from {raw!r}")

    if ann is int:
        try:
            return int(s)
        except ValueError:
            fval = float(s)
            if fval.is_integer():
                return int(fval)
            raise ValueError(f"Cannot parse int override from {raw!r}")

    if ann is float:
        return float(s)

    if ann is str:
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        return s

    if origin in (list, tuple) or ann in (list, tuple):
        elem_type = None
        args = get_args(ann) if ann is not None else ()
        if args:
            elem_type = args[0]
        elif isinstance(current_value, (list, tuple)) and current_value:
            elem_type = type(current_value[0])

        if s.startswith("["):
            parsed = json.loads(s)
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON list, got {raw!r}")
            items = [parse_override_value(x, elem_type) for x in parsed]
        elif s == "":
            items = []
        else:
            items = [parse_override_value(part.strip(), elem_type) for part in s.split(",") if part.strip() != ""]
        return tuple(items) if (origin is tuple or ann is tuple) else items

    if origin is dict or ann is dict:
        parsed = json.loads(s)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object, got {raw!r}")
        return parsed

    if origin is Literal:
        val = _auto_parse_scalar(s)
        allowed = get_args(ann)
        if val not in allowed:
            raise ValueError(f"Value {val!r} not in allowed choices {allowed}")
        return val

    return _auto_parse_scalar(s)


def _flatten_override_dict(overrides: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for k, v in overrides.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and "." not in str(k) and v:
            items.extend(_flatten_override_dict(v, path))
        else:
            items.append((path, v))
    return items


def _normalize_overrides(overrides: dict[str, Any] | list[str] | tuple[str, ...] | None) -> list[tuple[str, Any]]:
    if not overrides:
        return []
    if isinstance(overrides, dict):
        return _flatten_override_dict(overrides)
    if isinstance(overrides, (list, tuple)):
        out: list[tuple[str, Any]] = []
        for item in overrides:
            if not isinstance(item, str) or "=" not in item:
                raise ValueError(f"Override must be 'key=value', got {item!r}")
            k, v = item.split("=", 1)
            k = k.strip()
            if not k:
                raise ValueError(f"Empty override key in {item!r}")
            out.append((k, v.strip()))
        return out
    raise TypeError(f"Unsupported overrides type: {type(overrides).__name__}")


def _set_nested_path(root: Any, path: str, raw_value: Any) -> None:
    parts = [p for p in path.split(".") if p]
    if not parts:
        raise ValueError(f"Invalid empty override path: {path!r}")

    cur = root
    for seg in parts[:-1]:
        if isinstance(cur, dict):
            if seg not in cur or cur[seg] is None:
                cur[seg] = {}
            cur = cur[seg]
        elif is_dataclass(cur) and not isinstance(cur, type):
            if not hasattr(cur, seg):
                raise KeyError(f"Unknown config field {seg!r} in path {path!r} on {type(cur).__name__}")
            cur = getattr(cur, seg)
        else:
            raise KeyError(f"Cannot traverse segment {seg!r} on {type(cur).__name__} for path {path!r}")

    leaf = parts[-1]
    if isinstance(cur, dict):
        existing = cur.get(leaf)
        # Try to infer value type from existing dict value or sibling dict values
        inferred_type = type(existing) if existing is not None else None
        if inferred_type is None and cur:
            sample = next(iter(cur.values()))
            if isinstance(sample, (bool, int, float, str)):
                inferred_type = type(sample)
        cur[leaf] = parse_override_value(raw_value, target_type=inferred_type, current_value=existing)
        return

    if is_dataclass(cur) and not isinstance(cur, type):
        fmap = {f.name: f for f in fields(cur)}
        if leaf not in fmap:
            raise KeyError(f"Unknown config field {leaf!r} in path {path!r} on {type(cur).__name__}")
        try:
            hints = get_type_hints(type(cur))
        except Exception:
            hints = {}
        existing = getattr(cur, leaf)
        target_type = hints.get(leaf)
        # If overriding a nested dataclass with a dict, recurse into its fields
        if is_dataclass(existing) and isinstance(raw_value, dict):
            for k, v in raw_value.items():
                _set_nested_path(existing, str(k), v)
            return
        parsed = parse_override_value(raw_value, target_type=target_type, current_value=existing)
        setattr(cur, leaf, parsed)
        return

    raise KeyError(f"Cannot set leaf {leaf!r} on {type(cur).__name__} for path {path!r}")


def apply_overrides(
    cfg: Any,
    overrides: dict[str, Any] | list[str] | tuple[str, ...] | None,
    *,
    in_place: bool = False,
) -> Any:
    """Apply dot-notation overrides (dict or list of 'k=v') to a dataclass or dict config.

    Returns a deep-copied updated config by default (or mutates in place if `in_place=True`).
    """
    target = cfg if in_place else copy.deepcopy(cfg)
    for path, raw_val in _normalize_overrides(overrides):
        _set_nested_path(target, path, raw_val)
    return target


# ---------------------------------------------------------------------------
# Sweep expansion (Cartesian product)
# ---------------------------------------------------------------------------

def parse_axis_spec(spec: str) -> tuple[str, list[Any]]:
    """Parse CLI sweep axis string like `'algo.lr=1e-4,3e-4,1e-3'` or `'rewards.ori=[-5,-9]'`."""
    if "=" not in spec:
        raise ValueError(f"Axis spec must be 'path=v1,v2,...', got {spec!r}")
    key, raw = spec.split("=", 1)
    key = key.strip()
    raw = raw.strip()
    if not key:
        raise ValueError(f"Empty axis key in {spec!r}")
    if raw.startswith("[") and raw.endswith("]"):
        vals = json.loads(raw)
        if not isinstance(vals, list):
            raise ValueError(f"Expected JSON list for axis {key!r}")
        return key, vals
    vals = [_auto_parse_scalar(part) for part in raw.split(",") if part.strip() != ""]
    if not vals:
        raise ValueError(f"No values provided for axis {key!r}")
    return key, vals


def expand_sweep(
    base_overrides: dict[str, Any] | None,
    axes: dict[str, list[Any]] | None,
) -> list[dict[str, Any]]:
    """Expand base overrides + sweep axes into a Cartesian product list of override dicts."""
    base = dict(base_overrides or {})
    if not axes:
        return [base]
    keys = list(axes.keys())
    value_lists: list[list[Any]] = []
    for k in keys:
        vals = axes[k]
        if not isinstance(vals, (list, tuple)) or len(vals) == 0:
            raise ValueError(f"Sweep axis {k!r} must be a non-empty list of values")
        value_lists.append(list(vals))
    cases: list[dict[str, Any]] = []
    for combo in itertools.product(*value_lists):
        case = copy.deepcopy(base)
        for k, v in zip(keys, combo):
            case[k] = copy.deepcopy(v)
        cases.append(case)
    return cases


# ---------------------------------------------------------------------------
# Experiment registry & discovery
# ---------------------------------------------------------------------------

@dataclass
class ExperimentEntry:
    """Registered experiment descriptor returned by `discover_experiments`."""

    id: str
    title: str
    description: str
    robot: str
    cfg_factory: Callable[[], Any]
    module_name: str = ""
    file_path: str = ""
    train_fn: Optional[Callable[..., Any]] = None
    build_env: Optional[Callable[..., Any]] = None
    build_algo: Optional[Callable[..., Any]] = None
    eval_fn: Optional[Callable[..., Any]] = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def make_cfg(self, overrides: dict[str, Any] | list[str] | None = None) -> Any:
        cfg = self.cfg_factory()
        if overrides:
            return apply_overrides(cfg, overrides)
        return cfg

    def to_summary(self) -> dict[str, Any]:
        cfg = self.make_cfg()
        out = {
            "id": self.id,
            "title": self.title or getattr(cfg, "title", "") or self.id,
            "description": self.description or getattr(cfg, "description", ""),
            "robot": self.robot or getattr(cfg, "robot", ""),
            "tags": list(self.tags or getattr(cfg, "tags", [])),
            "module": self.module_name,
            "file": self.file_path,
            "has_custom_train": self.train_fn is not None,
            "defaults": to_dict(cfg),
            "schema": to_json_schema(cfg),
        }
        if self.metadata.get("is_package"):
            out["is_package"] = True
            out["package_dir"] = str(self.metadata.get("package_dir", ""))
            out["course_files"] = dict(self.metadata.get("course_files") or {})
        else:
            out["is_package"] = False
        return out


EXPERIMENT_REGISTRY: dict[str, ExperimentEntry] = {}


def clear_registry() -> None:
    EXPERIMENT_REGISTRY.clear()


def register_experiment(
    target: Any = None,
    *,
    id: str | None = None,
    title: str | None = None,
    description: str | None = None,
    robot: str | None = None,
    cfg: Any = None,
    cfg_cls: type | None = None,
    train_fn: Callable[..., Any] | None = None,
    build_env: Callable[..., Any] | None = None,
    build_algo: Callable[..., Any] | None = None,
    eval_fn: Callable[..., Any] | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Register an experiment config class, config instance, or custom `train(s)` function.

    Supported forms:
      1. `@register_experiment` on a `@dataclass` subclass of `BaseExperimentCfg`
      2. `@register_experiment(id="...", robot="...", build_env=...)` on a `@dataclass` or function
      3. `@register_experiment(cfg=MyCfg())` on `def train(s): ...`
      4. Direct call: `register_experiment(cfg=MyCfg(), build_env=..., train_fn=...)`
    """
    def _register(obj: Any) -> Any:
        resolved_train = train_fn
        resolved_factory: Callable[[], Any] | None = None

        if cfg is not None:
            resolved_factory = (lambda c=cfg: copy.deepcopy(c)) if not callable(cfg) else cfg
        elif cfg_cls is not None:
            resolved_factory = cfg_cls

        if obj is not None:
            if isinstance(obj, type) and is_dataclass(obj):
                if resolved_factory is None:
                    resolved_factory = obj
            elif is_dataclass(obj):
                if resolved_factory is None:
                    resolved_factory = lambda c=obj: copy.deepcopy(c)
            elif callable(obj):
                if resolved_factory is None:
                    # Assume factory returning config if name doesn't start with train
                    if obj.__name__ in ("train", "run") or obj.__name__.startswith("train_"):
                        resolved_train = resolved_train or obj
                    else:
                        resolved_factory = obj
                else:
                    if resolved_train is None:
                        resolved_train = obj

        if resolved_factory is None:
            resolved_factory = BaseExperimentCfg

        sample = resolved_factory()
        exp_id = id or getattr(sample, "id", "") or (getattr(obj, "__name__", "") if obj is not None else "")
        if not exp_id:
            raise ValueError("Experiment registration requires a non-empty `id`")

        # Keep sample's id/robot/title synchronized if provided via decorator kwargs
        def _wrapped_factory(
            _base=resolved_factory,
            _id=exp_id,
            _title=title,
            _desc=description,
            _robot=robot,
        ) -> Any:
            inst = _base()
            if is_dataclass(inst):
                if hasattr(inst, "id") and not getattr(inst, "id", ""):
                    setattr(inst, "id", _id)
                if _title and hasattr(inst, "title") and not getattr(inst, "title", ""):
                    setattr(inst, "title", _title)
                if _desc and hasattr(inst, "description") and not getattr(inst, "description", ""):
                    setattr(inst, "description", _desc)
                if _robot and hasattr(inst, "robot") and not getattr(inst, "robot", ""):
                    setattr(inst, "robot", _robot)
            return inst

        mod_name = getattr(obj, "__module__", "") if obj is not None else ""
        file_path = ""
        if mod_name and mod_name in sys.modules:
            file_path = str(getattr(sys.modules[mod_name], "__file__", "") or "")

        entry = ExperimentEntry(
            id=exp_id,
            title=title or getattr(sample, "title", "") or exp_id,
            description=description or getattr(sample, "description", ""),
            robot=robot or getattr(sample, "robot", ""),
            cfg_factory=_wrapped_factory,
            module_name=mod_name,
            file_path=file_path,
            train_fn=resolved_train,
            build_env=build_env,
            build_algo=build_algo,
            eval_fn=eval_fn,
            tags=list(tags if tags is not None else getattr(sample, "tags", [])),
            metadata=dict(metadata or {}),
        )
        EXPERIMENT_REGISTRY[exp_id] = entry
        return obj if obj is not None else entry

    if target is not None:
        return _register(target)
    if cfg is not None or cfg_cls is not None:
        # Register eagerly so direct call `register_experiment(cfg=MyCfg(), ...)`
        # works without needing a decorator target, while also returning a
        # decorator callable so `@register_experiment(cfg=MyCfg()) def train(s):`
        # binds `train` cleanly to the same entry.
        entry = _register(None)

        def _attach(obj: Any) -> Any:
            if obj is not None:
                return _register(obj)
            return entry

        _attach.entry = entry  # type: ignore[attr-defined]
        return _attach
    return _register


def _bind_module_hooks(
    mod: Any,
    mod_file: Path,
    before_ids: set[str],
    *,
    package_dir: Path | None = None,
    research_root: Path | None = None,
) -> None:
    """Attach module-level `train`, `build_env`, `build_algo`, `eval_run` to newly registered entries."""
    new_ids = set(EXPERIMENT_REGISTRY.keys()) - before_ids
    env_submod = sys.modules.get(f"{mod.__name__}.env") if package_dir is not None else None
    train_submod = sys.modules.get(f"{mod.__name__}.train") if package_dir is not None else None
    for eid in new_ids:
        entry = EXPERIMENT_REGISTRY[eid]
        if package_dir is not None:
            entry.module_name = mod.__name__
            cfg_file = package_dir / "config.py"
            entry.file_path = str(cfg_file if cfg_file.is_file() else mod_file)
            entry.metadata["is_package"] = True
            entry.metadata["package_dir"] = str(package_dir)
            base_root = research_root or package_dir.parent.parent
            cfiles: dict[str, str] = {}
            for key in ("config", "scene", "rewards", "terminations", "env", "train", "terrain"):
                if key == "terrain" and "scene" in cfiles:
                    continue
                cand = package_dir / f"{key}.py"
                if cand.is_file():
                    try:
                        cfiles[key] = cand.relative_to(base_root).as_posix()
                    except Exception:
                        cfiles[key] = str(cand)
            entry.metadata["course_files"] = cfiles
        else:
            if not entry.module_name:
                entry.module_name = mod.__name__
            if not entry.file_path:
                entry.file_path = str(mod_file)

        for src_mod in (mod, train_submod, env_submod):
            if src_mod is None:
                continue
            if entry.train_fn is None and callable(getattr(src_mod, "train", None)):
                entry.train_fn = getattr(src_mod, "train")
            if entry.build_env is None and callable(getattr(src_mod, "build_env", None)):
                entry.build_env = getattr(src_mod, "build_env")
            if entry.build_algo is None and callable(getattr(src_mod, "build_algo", None)):
                entry.build_algo = getattr(src_mod, "build_algo")
            if entry.eval_fn is None and callable(getattr(src_mod, "eval_run", None)):
                entry.eval_fn = getattr(src_mod, "eval_run")


def discover_experiments(
    exp_dir: str | Path | None = None,
    *,
    reload: bool = False,
    strict: bool = False,
) -> dict[str, ExperimentEntry]:
    """Import all experiment modules and course packages under `exp_dir` and return `{id: ExperimentEntry}`."""
    if exp_dir is None:
        exp_path = Path(__file__).resolve().parents[1] / "experiments"
    else:
        exp_path = Path(exp_dir).resolve()

    if not exp_path.is_dir():
        return dict(EXPERIMENT_REGISTRY)

    research_root_path = exp_path.parent
    research_root = str(research_root_path)
    if research_root not in sys.path:
        sys.path.insert(0, research_root)

    if reload:
        EXPERIMENT_REGISTRY.clear()
        importlib.invalidate_caches()

    pkg_name = exp_path.name
    is_pkg = (exp_path / "__init__.py").is_file()

    # 1) Legacy single-file experiments (`experiments/<id>.py`)
    for py_file in sorted(exp_path.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        before = set(EXPERIMENT_REGISTRY.keys())
        mod_name = f"{pkg_name}.{py_file.stem}" if is_pkg else f"_exp_{py_file.stem}"
        try:
            if mod_name in sys.modules:
                mod = importlib.reload(sys.modules[mod_name]) if reload else sys.modules[mod_name]
            elif is_pkg:
                mod = importlib.import_module(mod_name)
            else:
                spec = importlib.util.spec_from_file_location(mod_name, py_file)
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
            _bind_module_hooks(mod, py_file, before, research_root=research_root_path)
        except Exception as exc:
            if strict:
                raise
            print(f"[config.discover_experiments] Warning: failed to load {py_file.name}: {exc}", file=sys.stderr)

    # 2) Standard Course Packages (`experiments/<course_id>/__init__.py`)
    for sub in sorted(exp_path.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.name.startswith(("_", ".")):
            continue
        init_file = sub / "__init__.py"
        if not init_file.is_file():
            continue
        before = set(EXPERIMENT_REGISTRY.keys())
        mod_name = f"{pkg_name}.{sub.name}" if is_pkg else f"_exp_pkg_{sub.name}"
        try:
            if reload:
                prefix = f"{mod_name}."
                for key in [k for k in list(sys.modules.keys()) if k == mod_name or k.startswith(prefix)]:
                    sys.modules.pop(key, None)
            if mod_name in sys.modules:
                mod = sys.modules[mod_name]
            elif is_pkg:
                mod = importlib.import_module(mod_name)
            else:
                spec = importlib.util.spec_from_file_location(
                    mod_name,
                    init_file,
                    submodule_search_locations=[str(sub)],
                )
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
            _bind_module_hooks(mod, init_file, before, package_dir=sub, research_root=research_root_path)
        except Exception as exc:
            if strict:
                raise
            print(f"[config.discover_experiments] Warning: failed to load course package {sub.name}/: {exc}", file=sys.stderr)

    return dict(EXPERIMENT_REGISTRY)


def get_experiment(exp_id: str, exp_dir: str | Path | None = None) -> ExperimentEntry:
    if exp_id not in EXPERIMENT_REGISTRY:
        discover_experiments(exp_dir)
    if exp_id not in EXPERIMENT_REGISTRY:
        avail = ", ".join(sorted(EXPERIMENT_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown experiment {exp_id!r}. Available: {avail}")
    return EXPERIMENT_REGISTRY[exp_id]


def list_experiments(exp_dir: str | Path | None = None, *, reload: bool = False) -> list[dict[str, Any]]:
    entries = discover_experiments(exp_dir, reload=reload)
    return [entries[k].to_summary() for k in sorted(entries)]
