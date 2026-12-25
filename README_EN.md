<p align="center">
  <img src="docs/assets/logo.svg" width="96" height="96" alt="RoboRL-Studio Logo">
</p>

<h1 align="center">RoboRL-Studio (RL-Lab v3)</h1>

<p align="center">
  <strong>A Morphology-Agnostic Robotics RL Research, Rapid Prototyping, Sim2Sim &amp; Deployment Platform</strong><br>
  Fast structural/observation/control iteration · 30s Smoke Diagnostics · Name-Based Weight Transfer · Full Provenance Diff · MuJoCo Sim2Sim · Python / C++17 SDK v2
</p>

<p align="center">
  <a href="README.md">中文文档 (README)</a> ·
  <a href="docs/architecture.md">Architecture Deep Dive</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#1-docker--1-robot-deployment">1 Docker = 1 Robot</a>
</p>

---

## Highlights

- **Clean 3-Layer Researcher Layout**:
  1. **5 Fixed Robot Entry Files** (`research/robots/<robot>/`: `spec.py`, `sensors.py`, `observations.py`, `control.py`, `dr.py`);
  2. **Self-Contained 5-File Course Packages** (`research/experiments/<course>/`: `config.py`, `scene.py`, `rewards.py`, `terminations.py`, `env.py`, plus optional `train.py` for custom loops);
  3. **User Global Workspace** (`research/workspace/`: user algorithms, configs, and resources never overwritten by platform tooling).
- **Single-Source-of-Truth Python `@dataclass` Configs**: Web UI form schema, CLI `--set` overrides, Cartesian product sweeps, and `config_resolved.yaml` snapshots are all automatically derived from Python code.
- **Semantic Column Names & Name-Based Weight Transfer**: `ObsPipeline` emits `interface_schema.json` with named columns and history layouts. Adding, removing, or reordering observation terms or history lengths preserves compatible first-layer weights and empirical normalizer statistics automatically.
- **30-Second Smoke Diagnostics**: Catches NaN/Inf, step-0 termination spikes, per-action saturation, and dominant reward terms (`abs_share_pct`) before committing to multi-hour runs.
- **First-Class Domain Randomization, Curriculum & Scene Hooks**: Tensor-compiled `ControlGainDR`, push/force/mass/friction DR, EMA-gated `CurriculumManager` with checkpoint resume, and zero-overhead `SceneHooks` (wind, external forces, rigid objects, hinges, springs, tethers).
- **Clean Evaluation & Schema-Driven MuJoCo Sim2Sim**: `TaskEnv.eval_mode()` isolates training noise/delay/DR/curriculum; `BaseTerrain.spawn_height_at()` uses multi-point support footprint clearance; `eval/sim2sim.py` binds joints by name via `interface_schema.json["control_spec"]`.
- **Zero-Coupling Python & C++17 Inference SDK v2**: Exports `policy.onnx` (opset 17), `policy.ts`, `interface_schema.json`, 10 deterministic `test_vectors.json`, `python/policy_runner.py`, and CMake C++17 `cpp/include/{policy_meta,policy_runner}.hpp` with `< 1e-5` parity checks.
- **Hard Control-Plane / Simulation Isolation**: `studio/` and `scripts/gateway.py` rely strictly on the Python standard library (zero `torch`/`isaaclab` imports). Simulation crashes or CUDA OOMs never bring down the Web Cockpit, job queue, or TensorBoard.

---

## Quick Start

### 1. Run Unit Tests & Mock Smoke Check (No GPU / Isaac Sim Required)

```bash
git clone https://github.com/HiZQP/RoboRL-Studio.git
cd RoboRL-Studio

pip install -e ".[research,dev]"
pytest research/tests -v

# Run a 30s smoke check on the built-in 6-DOF wheel-biped reference robot using the PyTorch mock backend
PYTHONPATH=research python research/cli.py smoke wheel_biped_pd --backend mock
```

### 2. Start the Web Cockpit with an Existing Isaac Lab Container

```bash
export RL_CONTAINER="your-isaac-container"
export RL_PANEL_PORT=18092

./scripts/start_v3.sh start
./scripts/start_v3.sh status
```

Open `http://<server-ip>:18092/` for the 6-tab Web Cockpit (embedded VS Code, Launch & Sweep, Live Monitor, Multi-File Diff Compare, Models / MuJoCo Sim2Sim / SDK Export).

---

## 1 Docker = 1 Robot Deployment

Spawn a completely isolated workspace, Docker container, Git repository, host gateway, and optional `systemd --user` service for a new robot:

```bash
./scripts/spawn_robot_docker.sh my_robot 18094 --image <your-isaac-image> --dry-run

./scripts/spawn_robot_docker.sh my_robot 18094 \
    --image <your-isaac-image> \
    --gpu 0 \
    --mem 24g \
    --install-systemd
```

The new instance initializes `ACTIVE_ROBOT = None`, automatically opening the **4-Step Robot Onboarding Wizard** (upload `.urdf` / `.zip` / `.usd` -> auto-detect joints & support footprint -> scaffold 5 robot entry files + starter course -> run a smoke check).

### Hardware & GPU Compatibility

- **Auto-Detected Hardware Telemetry**: GPU model name, VRAM capacity, temperature, power limit, and container cgroup RAM quota are queried dynamically via `nvidia-smi` and `/sys/fs/cgroup` — no code edits needed across Volta / Ampere / Ada / Hopper GPUs.
- **3D Viewport Compatibility**: The interactive noVNC 3D viewer (`studio/gui.kit` + `studio/viewer_runner.py`) uses OpenUSD Storm rasterization so it works reliably on both non-RTX compute GPUs (e.g., Tesla V100) and modern RTX GPUs.
- **Configurable Queue Gating**: Worker concurrency defaults (`RL_MAX_CONCURRENCY=1`, `RL_MIN_VRAM_MIB=5500`, `RL_MIN_RAM_MIB=4500`, `RL_STAGGER_SEC=20`) can be customized via environment variables or `data/worker_config.json`, and Docker limits via `--gpu`, `--mem`, and `--cpus` in `scripts/spawn_robot_docker.sh`.

---

## Remote Zero-Dependency CLI

```bash
export RL_V3_URL="http://<server-ip>:18092"

python cli/rl_v3.py status
python cli/rl_v3.py list
python cli/rl_v3.py courses create my_ablation --mode derive --source wheel_biped_pd
python cli/rl_v3.py smoke my_ablation
python cli/rl_v3.py run my_ablation --set num_envs=1024 --set algo.lr=3e-4 --tag run1
python cli/rl_v3.py sweep my_ablation --axis algo.lr=1e-4,3e-4
python cli/rl_v3.py eval <run_id>
python cli/rl_v3.py sim2sim <run_id> --duration 5.0
python cli/rl_v3.py diff <runA> <runB>
python cli/rl_v3.py export <run_id> --format bundle --out outputs/
```

---

## License

Released under the [MIT License](LICENSE). See [docs/architecture.md](docs/architecture.md) for detailed module contracts and architecture notes.
