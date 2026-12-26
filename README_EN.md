<p align="center">
  <img src="docs/assets/logo.svg" width="96" height="96" alt="URDT Logo">
</p>

<h1 align="center">URDT — Universal Robot Development &amp; Training Platform</h1>

<p align="center">
  <strong>通用机器人开发训练平台 · Morphology-Agnostic Robotics Development, RL Training, Sim2Sim &amp; Deployment Platform</strong><br>
  Fast structural/observation/control iteration · Visual Config · 30s Smoke Diagnostics · Name-Based Weight Transfer · Full Provenance Diff · MuJoCo Sim2Sim · Python / C++17 SDK v2
</p>

<p align="center">
  <a href="README.md">中文文档 (README)</a> ·
  <a href="#deployment">Deployment</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="docs/architecture.md">Architecture Deep Dive</a>
</p>

---

## Deployment

### Option 1: Docker Compose (Recommended · Full NVIDIA GPU + Isaac Lab)

Uses the built-in single-port gateway (`RL_EMBEDDED_GATEWAY=1`) to serve the Web Cockpit, embedded VS Code, TensorBoard, and noVNC 3D viewer on one port — no separate host daemon required.

> **Prerequisites**: Docker Compose v2, NVIDIA Container Toolkit, and a Docker image containing Isaac Sim / Isaac Lab and PyTorch (plus optional MuJoCo).

```bash
git clone https://github.com/HiZQP/URDT.git
cd URDT

# 1. Configure your Isaac Lab image and resource limits
cp .env.example .env
#    Edit RL_DOCKER_IMAGE (and optionally RL_PANEL_PORT, RL_MEM_LIMIT, RL_CPUS, RL_GPU_COUNT)

# 2. Launch the full platform
docker compose up -d
docker compose ps
```

Open `http://<server-ip>:18092/` (health endpoint: `/api/health`). Manage with `docker compose logs -f studio`, `docker compose restart`, and `docker compose down`.

---

### Option 2: Docker Compose CPU / Mock Preview (Zero GPU Required)

Try the full 6-Tab Web Cockpit, 4-Step Robot Onboarding Wizard, Course Manager, Mock smoke check / PPO training, Multi-File Diff, and ONNX + Python/C++17 SDK export on any laptop (Windows / macOS / Linux) without an NVIDIA GPU or Isaac Sim image:

```bash
git clone https://github.com/HiZQP/URDT.git
cd URDT

docker compose -f docker-compose.cpu.yml up -d --build
# Open http://localhost:18092/
```

---

### Option 3: `1 Docker = 1 Robot` Multi-Robot Spawner

Spawn a completely isolated workspace, Docker container, Git repository, host port, and optional `systemd --user` service for each robot project:

```bash
./scripts/spawn_robot_docker.sh my_robot 18094 --image <your-isaac-image> --dry-run

./scripts/spawn_robot_docker.sh my_robot 18094 \
    --image <your-isaac-image> \
    --gpu 0 \
    --mem 24g \
    --install-systemd
```

The new instance initializes `ACTIVE_ROBOT = None`, automatically launching the **4-Step Robot Onboarding Wizard** on first visit.

---

### Option 4: Attach to an Existing Isaac Lab Container / Local Tests (No Docker)

**Attach to an already-running Isaac Lab container:**

```bash
export RL_CONTAINER="your-isaac-container"
export RL_PANEL_PORT=18092
./scripts/start_v3.sh start
./scripts/start_v3.sh status
```

**Run the 39-test suite & mock smoke check locally:**

```bash
pip install -e ".[research,dev]"
pytest research/tests -v

PYTHONPATH=research python research/cli.py smoke wheel_biped_pd --sim-backend mock
```

---

### Hardware & GPU Compatibility

- **Auto-Detected Hardware Telemetry**: GPU model name, VRAM capacity, temperature, power limit, and container cgroup RAM quota are queried dynamically via `nvidia-smi` and `/sys/fs/cgroup` — no code edits needed across Volta / Ampere / Ada / Hopper GPUs.
- **3D Viewport Compatibility**: The interactive noVNC 3D viewer (`studio/gui.kit` + `studio/viewer_runner.py`) uses OpenUSD Storm rasterization so it works reliably on both non-RTX compute GPUs (e.g., Tesla V100) and modern RTX GPUs.
- **Configurable Queue Gating**: Worker concurrency defaults (`RL_MAX_CONCURRENCY=1`, `RL_MIN_VRAM_MIB=5500`, `RL_MIN_RAM_MIB=4500`, `RL_STAGGER_SEC=20`) can be customized via `.env` / environment variables or `data/worker_config.json`.

---

## Screenshots

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/01-overview.png" alt="Overview Cockpit" width="100%">
      <p align="center"><b>1. Overview Cockpit</b> — Robot summary, auto-detected GPU telemetry, concurrency slots &amp; live learning curves</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/02-code-vscode.png" alt="Embedded VS Code" width="100%">
      <p align="center"><b>2. Embedded VS Code</b> — Focused 3-layer workspace, 1-click entry jump bar &amp; read-only core guard</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/03-code-visual-spec.png" alt="Visual Config - Robot Spec &amp; Joints" width="100%">
      <p align="center"><b>3. Visual Config · Spec &amp; Joints</b> — Single-source editing of <code>spec.py</code> with <code>rad/deg</code> toggle &amp; live range checks</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/04-code-visual-obs.png" alt="Visual Config - Observations" width="100%">
      <p align="center"><b>4. Visual Config · Observations</b> — Live <code>[start:stop]</code> slice preview, asymmetric AC toggle &amp; verbatim <code>λ</code> preservation</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/05-launch.png" alt="Launch &amp; Sweeps" width="100%">
      <p align="center"><b>5. Course Manager &amp; Launch</b> — Course derivation, hot-start transfer preview &amp; auto-derived <code>@dataclass</code> sweep grid</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/06-compare.png" alt="Experiment Comparison" width="100%">
      <p align="center"><b>6. Experiment Comparison</b> — Interactive multi-run curves, frame-synced eval videos &amp; full-file code/config Diff</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/07-models-sim2sim.png" alt="Models &amp; MuJoCo Sim2Sim" width="100%">
      <p align="center"><b>7. Models &amp; MuJoCo Sim2Sim</b> — Pinned best model hero, rename/star/delete &amp; cross-engine MuJoCo Sim2Sim check</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/08-models-export-schema.png" alt="SDK Export &amp; Interface Schema" width="100%">
      <p align="center"><b>8. SDK Export &amp; Interface Schema</b> — Verified ONNX + Python/C++17 SDK v2 bundle &amp; split input/output contract</p>
    </td>
  </tr>
</table>

---

## Highlights

- **Clean 3-Layer Researcher Layout + 5-Panel Visual Configuration**:
  1. **5 Fixed Robot Entry Files** (`research/robots/<robot>/`: `spec.py`, `sensors.py`, `observations.py`, `control.py`, `dr.py`), editable in both **embedded VS Code** and the **Visual Configuration UI** (writes clean Python directly with AST `lambda` preservation, compile/import verification, and automatic rollback);
  2. **Self-Contained 5-File Course Packages** (`research/experiments/<course>/`: `config.py`, `scene.py`, `rewards.py`, `terminations.py`, `env.py`, plus optional `train.py` for custom loops);
  3. **User Global Workspace** (`research/workspace/`: user algorithms, configs, and resources never overwritten by platform tooling).
- **Single-Source-of-Truth Python `@dataclass` Configs**: Web UI form schema, CLI `--set` overrides, Cartesian product sweeps, and `config_resolved.yaml` snapshots are all automatically derived from Python code.
- **Semantic Column Names & Name-Based Weight Transfer**: `ObsPipeline` emits `interface_schema.json` with named columns and history layouts. Adding, removing, or reordering observation terms or history lengths preserves compatible first-layer weights and empirical normalizer statistics automatically.
- **30-Second Smoke Diagnostics**: Catches NaN/Inf, step-0 termination spikes, per-action saturation, and dominant reward terms (`abs_share_pct`) before committing to multi-hour runs.
- **First-Class Domain Randomization, Curriculum & Scene Hooks**: Tensor-compiled `ControlGainDR`, push/force/mass+inertia/friction DR, EMA-gated `CurriculumManager` with checkpoint resume, and zero-overhead `SceneHooks` (wind, external forces, rigid objects, hinges, springs, tethers).
- **Clean Evaluation & Schema-Driven MuJoCo Sim2Sim**: `TaskEnv.eval_mode()` isolates training noise/delay/DR/forces/curriculum; `BaseTerrain.spawn_height_at()` uses multi-point support footprint clearance; `eval/sim2sim.py` binds joints by name via `interface_schema.json["control_spec"]`.
- **Zero-Coupling Python & C++17 Inference SDK v2**: Exports `policy.onnx` (opset 17), `policy.ts`, `interface_schema.json`, 10 deterministic `test_vectors.json`, `python/policy_runner.py`, and CMake C++17 `cpp/include/{policy_meta,policy_runner}.hpp` with `< 1e-5` parity checks.
- **Hard Control-Plane / Simulation Isolation**: `studio/` and `scripts/gateway.py` rely strictly on the Python standard library (zero `torch`/`isaaclab` imports). Simulation crashes or CUDA OOMs never bring down the Web Cockpit, job queue, or TensorBoard.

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
