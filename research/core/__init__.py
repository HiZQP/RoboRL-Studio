"""RL-Lab v3 core package (lightweight config & provenance exports)."""

from .config import (
    AlgoCfg,
    BaseExperimentCfg,
    EXPERIMENT_REGISTRY,
    ExperimentEntry,
    apply_overrides,
    cfg_field,
    clear_registry,
    discover_experiments,
    expand_sweep,
    get_experiment,
    list_experiments,
    parse_axis_spec,
    parse_override_value,
    register_experiment,
    to_dict,
    to_json_schema,
    to_yaml,
)
from .provenance import (
    capture_provenance,
    compute_run_diff,
    get_git_info,
)

__all__ = [
    "AlgoCfg",
    "BaseExperimentCfg",
    "EXPERIMENT_REGISTRY",
    "ExperimentEntry",
    "apply_overrides",
    "cfg_field",
    "clear_registry",
    "discover_experiments",
    "expand_sweep",
    "get_experiment",
    "list_experiments",
    "parse_axis_spec",
    "parse_override_value",
    "register_experiment",
    "to_dict",
    "to_json_schema",
    "to_yaml",
    "capture_provenance",
    "compute_run_diff",
    "get_git_info",
]
