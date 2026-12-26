<p align="center">
  <img src="docs/assets/logo.svg" width="96" height="96" alt="机器人 RL 研训台 Logo">
</p>

<h1 align="center">机器人 RL 研训台 (RoboRL-Studio)</h1>

<p align="center">
  <strong>面向机器人强化学习研究与快速试错的一体化实验平台（架构版本 RL-Lab v3）</strong><br>
  改构型 · 改观测 · 改控制 · 30 秒冒烟体检 · 热启动权重迁移 · 全链路溯源对比 · MuJoCo Sim2Sim · Python / C++17 零依赖部署 SDK
</p>

<p align="center">
  <a href="README_EN.md">English README</a> ·
  <a href="#部署方式">部署方式</a> ·
  <a href="#界面与核心功能展示">界面展示</a> ·
  <a href="#核心特性">核心特性</a> ·
  <a href="docs/architecture.md">架构与工程设计文档</a> ·
  <a href="#python--c17-推理-sdk-导出">部署 SDK 导出</a>
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white">
  <img alt="Docker Compose" src="https://img.shields.io/badge/Deploy-Docker%20Compose-2496ed?logo=docker&logoColor=white">
  <img alt="Sim Engine" src="https://img.shields.io/badge/Sim-Isaac%20Lab%20%7C%20MuJoCo-1d65d6">
  <img alt="Export SDK" src="https://img.shields.io/badge/Export-ONNX%20%7C%20TorchScript%20%7C%20C%2B%2B17-0f7c72">
  <img alt="Control Plane" src="https://img.shields.io/badge/Studio%20API-Stdlib%20Only-6366f1">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg">
</p>

---

## 部署方式

### 方式一：Docker Compose 一键部署（推荐 · GPU Isaac Lab 完整版）

内置反向代理网关（`RL_EMBEDDED_GATEWAY=1`），**单容器、单端口**直接聚合 Web 驾驶舱、嵌入式 VS Code、TensorBoard 与 noVNC 3D 视图，无需在宿主机额外常驻守护脚本。

> **前提条件**：宿主机已安装 Docker Compose v2 与 NVIDIA Container Toolkit，并具备包含 Isaac Sim / Isaac Lab、PyTorch（及可选 MuJoCo）的镜像。

```bash
git clone https://github.com/HiZQP/RoboRL-Studio.git
cd RoboRL-Studio

# 1. 复制配置模板，并把 RL_DOCKER_IMAGE 改为你的 Isaac Lab 镜像名
cp .env.example .env
#    可选调整：RL_PANEL_PORT=18092 / RL_MEM_LIMIT=24g / RL_CPUS=16 / RL_GPU_COUNT=all

# 2. 一键启动整套研训台
docker compose up -d

# 3. 查看启动日志与健康状态
docker compose ps
docker compose logs -f studio
```

启动后直接打开浏览器访问：

- **Web 驾驶舱**：`http://<server-ip>:18092/`
- **健康检查**：`http://<server-ip>:18092/api/health`
- **常用管理命令**：`docker compose stop` / `docker compose restart` / `docker compose down`

> **嵌入式 VS Code 说明**：若你的镜像内未预装 `code-server`，可在 `docker-compose.yml` 取消注释 `RL_CODE_SERVER_HOST_DIR` 挂载宿主机 `code-server`；未挂载时 Web 驾驶舱（含**可视化配置**面板）仍完整可用。

---

### 方式二：Docker Compose 零 GPU 快速体验（CPU / Mock 后端）

如果你当前电脑没有 NVIDIA GPU 或 Isaac Sim 镜像，只想先上手体验完整 6 页签 Web 驾驶舱、4 步机器人导入向导、课程包管理、Mock 冒烟体检 / PPO 训练、多文件 Diff 与 ONNX + Python/C++17 SDK 导出：

```bash
git clone https://github.com/HiZQP/RoboRL-Studio.git
cd RoboRL-Studio

docker compose -f docker-compose.cpu.yml up -d --build
# 打开 http://localhost:18092/
```

停止并清理：`docker compose -f docker-compose.cpu.yml down`。

---

### 方式三：「1 Docker = 1 Robot」多机器人一键孵化

如果需要在同一台 GPU 服务器上同时维护多个互不干扰的机器人课题（每个机器人独占目录、Docker 容器、独立 Git 仓库、对外端口和可选 `systemd --user` 宿主机网关自启）：

```bash
# 先 dry-run 校验端口与目录规划
./scripts/spawn_robot_docker.sh my_quadruped 18094 --image <your-isaac-image> --dry-run

# 正式创建并启动（自动生成独立 compose.yaml、start/stop/status.sh 与 systemd unit）
./scripts/spawn_robot_docker.sh my_quadruped 18094 \
    --image <your-isaac-image> \
    --gpu 0 \
    --mem 24g \
    --install-systemd
```

新派生实例会自动将 `research/active_robot.py` 初始化为 `ACTIVE_ROBOT = None`：首次访问 `http://<server-ip>:18094/` 即弹出 **4 步机器人导入向导**（上传 `.urdf` / `.zip` / `.usd` → 自动推断关节组、自由度与支撑足印 → 生成 5 个固定入口文件与首门基线课程 → 立即跑 30 秒冒烟体检）。

---

### 方式四：接入已有 Isaac Lab 容器 / 本地零 Docker 跑测

**接入宿主机上已经在跑的 Isaac Lab 容器：**

```bash
export RL_CONTAINER="your-isaac-container"
export RL_PANEL_PORT=18092
./scripts/start_v3.sh start
./scripts/start_v3.sh status
```

**本地 Python 环境直接跑单元测试与 Mock 冒烟（无需 Docker / GPU）：**

```bash
pip install -e ".[research,dev]"
pytest research/tests -v

# 用 Mock 后端体验 30 秒冒烟体检（内置 6-DOF 轮足参考机器人）
PYTHONPATH=research python research/cli.py smoke wheel_biped_pd --sim-backend mock
```

---

### 硬件与 GPU 适配说明

- **自动识别显卡与容器配额**：面板中的 GPU 型号、显存总量、温度、功耗上限以及容器 cgroup 内存配额均通过 `nvidia-smi` 与系统接口实时自动探测，无需改代码即可适配任意 NVIDIA 显卡（Volta / Turing / Ampere / Ada / Hopper）。
- **3D 视图渲染兼容**：内置 noVNC 3D 视口（`studio/gui.kit` + `studio/viewer_runner.py`）默认采用 OpenUSD Storm 光栅化路径，不强依赖硬件 RT Core，在无光追核心的老一代计算卡（如 Tesla V100）和现代 RTX 显卡上均可稳定运行。
- **并发与资源门控可配置**：任务队列默认门控阈值为 `RL_MAX_CONCURRENCY=1`、`RL_MIN_VRAM_MIB=5500`、`RL_MIN_RAM_MIB=4500`、`RL_STAGGER_SEC=20`，支持在 Web 面板总览一键切换 1/2 并发，也可通过 `.env` / 环境变量或 `data/worker_config.json` 按你的显存与内存自由调整。

---

## 界面与核心功能展示

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/01-overview.png" alt="总览驾驶舱" width="100%">
      <p align="center"><b>1. 总览驾驶舱</b>：单机器人资产概况、自动识别 GPU 遥测、1/2 并发槽切换与交互式训练曲线</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/02-code-vscode.png" alt="嵌入式 VS Code" width="100%">
      <p align="center"><b>2. 代码开发 · 嵌入式 VS Code</b>：三层聚焦工作区、顶栏固定入口一键跳转与内核只读防误改</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/03-code-visual-spec.png" alt="可视化配置 · 构型与关节" width="100%">
      <p align="center"><b>3. 可视化配置 · 构型与关节</b>：直接读写 <code>spec.py</code>，支持 <code>rad/deg</code> 切换、限位越界即时校验与被动元件编辑</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/04-code-visual-obs.png" alt="可视化配置 · 观测管道" width="100%">
      <p align="center"><b>4. 可视化配置 · 观测管道</b>：实时计算 <code>[start:stop]</code> 切片维度，支持对称/非对称 AC 与自定义 <code>λ</code> 表达式原样保留</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/05-launch.png" alt="启动训练与扫参" width="100%">
      <p align="center"><b>5. 课程管理与启动训练</b>：一键新建/派生课程、热启动列迁移预览、<code>@dataclass</code> 单源参数表单与多轴扫参</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/06-compare.png" alt="实验对比与同步视频" width="100%">
      <p align="center"><b>6. 实验对比与同步回放</b>：多运行交互式训练曲线叠加、逐帧同步评估视频对比与全文件源码 Diff</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/07-models-sim2sim.png" alt="最佳模型与 MuJoCo Sim2Sim" width="100%">
      <p align="center"><b>7. 模型库与 MuJoCo Sim2Sim</b>：置顶最佳模型卡、模型标星/重命名/删除与跨引擎 MuJoCo 闭环验证</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screenshots/08-models-export-schema.png" alt="SDK 导出与接口契约" width="100%">
      <p align="center"><b>8. 推理 SDK 导出与接口契约</b>：ONNX + Python/C++17 Bundle 一键校验导出与左右分栏输入/输出维度契约</p>
    </td>
  </tr>
</table>

---

## 为什么做这个平台？

做机器人 RL 研究时，最消耗注意力的往往不是算法本身，而是高频试错带来的工程摩擦：

- 增删一个观测量或改一下历史帧数，旧 checkpoint 维度对不上直接报废；
- 改完奖励函数或物理参数，跑了几个小时才发现某项惩罚量级设爆、第 0 步就摔倒或关节顶满限位；
- 实验跑多了分不清“上次 85 分的模型到底改了哪几行代码和哪几个参数”；
- 模型训完后，还要手工对齐关节顺序、零位偏移、观测缩放、历史帧拼接，才能搬到 MuJoCo 或实车 C++ 代码里。

**机器人 RL 研训台 (RoboRL-Studio)** 围绕 **“修改想法 → 30 秒体检 → 训练 / Sweep → 对比复盘 → Sim2Sim 复核 → SDK 导出”** 这一完整研究闭环设计，并遵循 **「1 Docker = 1 Robot」** 的单机器人隔离理念，让研究者只关注自己的机器人、课程与算法代码，无需替平台维护复杂的配置与胶水。

---

## 核心特性

| 能力域 | 设计亮点 |
| --- | --- |
| **三层清晰代码区 + 5 面板可视化配置** | **机器人 5 个固定入口**（`spec / sensors / observations / control / dr`）+ **独立 5 文件课程包**（`config / scene / rewards / terminations / env`）+ **自由工作区 `workspace/`**；支持在 **嵌入式 VS Code** 与 **可视化配置面板** 间无缝切换，可视化改动直接生成干净 Python 源码并自动编译/干跑校验与回滚，默认前后端双重只读保护平台内核 |
| **单一真源配置** | 实验参数定义在 Python `@dataclass`（`@register_experiment`），自动派生 Web 表单 Schema、CLI `--set` 覆盖、笛卡尔积 Sweep 矩阵与 `config_resolved.yaml` 快照；奖励权重与 `rewards.py` 单一真源联动且按文件 `mtime` 实时同步到面板 |
| **语义列名 + 按名权重迁移** | `ObsPipeline` 自动生成带语义列名的 `interface_schema.json`，改观测项、换顺序或增减历史帧时，支持按列名精准迁移第一层权重与 Normalizer 统计量（新增列近零初始化、删除列自动裁剪），并可在启动前预览迁移映射 |
| **30 秒冒烟体检** | 启动长训前一键跑 `smoke`：自动检测 `NaN/Inf`、第 0 步终止率、分列动作饱和率及每项奖励的 `abs_share_pct` 绝对占比，把量级炸裂和限位碰撞前置拦截 |
| **一等公民 DR、课程学习与场景钩子** | `DRPipeline`（直通 `torch.compile` 控制核的增益/延迟随机化、速度冲击、持续外力、质量+惯量同步载荷、摩擦随机化）、`CurriculumManager`（EMA 指标门控自动晋级 + 断点续训持久化）、`SceneHooks`（风场、外力、动态刚体、铰链/弹簧/绳索挂载） |
| **干净评估与跨引擎 MuJoCo Sim2Sim** | `TaskEnv.eval_mode()` 自动隔离训练期噪声/延迟/DR/外力并暂停课程统计；`BaseTerrain.spawn_height_at()` 按支撑包络多点最大高程安全出生；`eval/sim2sim.py` 由 `interface_schema.json["control_spec"]` 自动驱动、按关节名绑定并严格复现偏移/映射/被动元件/反电动势限速 |
| **全链路 Git 溯源与多文件 Diff** | 每次运行自动记录 Git commit、未提交 patch、未跟踪文件快照与解析后配置；实验对比页支持物理指标曲线叠加 + 任意差异文件逐行 Diff |
| **零依赖 Python / C++17 推理 SDK v2** | 一键导出 `policy.onnx`（opset 17）+ `policy.ts` + `interface_schema.json` + 10 组确定性 `test_vectors.json` + 零耦合 `python/policy_runner.py` 与 `cpp/include/policy_runner.hpp`（CMake C++17），自动完成 `< 1e-5` 数值一致性校验 |
| **控制面与仿真面硬隔离** | `studio/` 与 `scripts/gateway.py` 严格只使用 Python 标准库（绝不 `import torch/isaaclab`），训练/评估/导出全部子进程隔离，支持 `sim_backend="mock"` 无需 GPU/Isaac Sim 即可跑完完整单元测试 |

---

## 系统架构

```mermaid
flowchart LR
    User["浏览器 / 本地 CLI<br/>(6-Tab Web 驾驶舱 · rl_v3.py)"] -->|HTTP / WebSocket / Range 206| GW["scripts/gateway.py<br/>单端口反代网关 (内置/宿主机双模式)"]
    GW -->|/ & /api/*| Studio["studio/service.py + api.py<br/>控制面 · 任务队列 · 遥测 (Stdlib)"]
    GW -->|/code/*| VSCode["code-server<br/>内置 VS Code + Git"]
    GW -->|/tensorboard/*| TB["TensorBoard"]
    GW -->|/vnc/*| VNC["noVNC 3D 视口"]

    Studio -->|原子 JSON 通信 + 子进程| Worker["studio/queue_worker.py"]
    Worker -->|python -m cli| Research["research/ 仿真与研究引擎"]
    Research --> Core["core/<br/>RobotSpec · SensorPipeline · ObsPipeline<br/>ControlPipeline · DRPipeline · Curriculum<br/>TaskEnv (Isaac Lab / Mock) · SceneHooks"]
    Research --> Algos["algos/<br/>PPO · Distiller · MLP/GRU · Normalizer"]
    Research --> Eval["eval/<br/>Reward-Agnostic Suite · MP4 · MuJoCo Sim2Sim"]
    Research --> Export["core/export.py<br/>ONNX · TorchScript · Python/C++17 SDK v2"]
```

更深入的模块契约、权重迁移算法、`control_spec` 与 Sim2Sim 对齐细节请参阅 [docs/architecture.md](docs/architecture.md)。

---

## 目录结构（三层用户开发视图）

```text
RoboRL-Studio/
├── docker-compose.yml          # GPU Isaac Lab 一键部署配置（单端口内置网关）
├── docker-compose.cpu.yml      # 零 GPU CPU / Mock 快速体验部署配置
├── Dockerfile.cpu              # CPU / Mock 轻量镜像构建文件
├── .env.example                # Docker Compose 环境变量模板
├── deploy/xorg/xorg.conf       # 无头 NVIDIA Xorg 配置（用于 noVNC 3D 视口）
├── studio/                     # Web 驾驶舱控制面（纯 Python 标准库，零 PyTorch/Isaac 依赖）
│   ├── api.py                  # REST API、代码跳转 IPC、文件 mtime 缓存、Git/Diff 与内核只读保护
│   ├── service.py              # 容器内守护进程（Studio / QueueWorker / TensorBoard / code-server / 内置网关）
│   ├── queue_worker.py         # 任务调度（train / smoke / sweep / eval / sim2sim / export / vnc）
│   ├── store.py / telemetry.py # 运行记录索引与 GPU/CPU 遥测
│   └── web/                    # 6 页签单页前端（含自研可缩放 Canvas 曲线引擎与顶栏主题拾色器）
├── research/                   # 研究代码仓库（每个机器人 Docker 独立维护一个 Git 仓库）
│   ├── active_robot.py         # 单机器人绑定入口（新派生实例默认 None，打开自动进 4 步导入向导）
│   ├── robots/<robot_id>/      # 【层 1 · 机器人固定 5 入口】
│   │   ├── spec.py             #   构型、关节组、限位、接触组、支撑足印与默认高度
│   │   ├── sensors.py          #   IMU / 接触力 / 地形高度扫描等传感器装配
│   │   ├── observations.py     #   Actor / Critic 观测项、缩放、噪声与历史帧
│   │   ├── control.py          #   动作映射（直驱/PolarIK/残差等）与底层控制器（PD/PI/Torque）
│   │   └── dr.py               #   默认域随机化配置
│   ├── experiments/<course>/   # 【层 2 · 独立课程包（5 文件 + 可选 train.py）】
│   │   ├── config.py           #   @register_experiment @dataclass 超参与奖励权重默认值
│   │   ├── scene.py            #   地形、指令采样器与 SceneHooks（风场/外力/动态物体/弹簧铰链）
│   │   ├── rewards.py          #   DEFAULT_REWARD_WEIGHTS 与奖励项函数（单一真源）
│   │   ├── terminations.py     #   终止与截断条件
│   │   ├── env.py              #   环境装配、reset 随机化、可选 CurriculumManager 与算法构建
│   │   └── train.py            #   （可选）custom_loop 课程的自定义训练循环
│   ├── workspace/              # 【层 3 · 用户自由工作区】自研模块、configs/、resources/，平台永不覆盖
│   ├── algos/                  # 精简透明的 RL 算法（BaseAlgo / PPO / Distiller / MLP / GRU / Normalizer）
│   ├── core/                   # 形态无关核心引擎（只读内核，可在 VS Code 顶栏按需解锁）
│   ├── tasks/                  # 可复用纯函数任务积木库（commands / rewards / terminations / terrains）
│   ├── eval/                   # 统一物理评测、3D 视频渲染与 MuJoCo Sim2Sim 验证
│   ├── onboarding.py           # 4 步机器人导入器（URDF / ZIP / USD 自动解析关节与支撑足印）
│   ├── robot_visual_config.py  # 机器人 5 个固定入口的双向可视化读写引擎（AST 保留自定义 λ + 校验回滚）
│   ├── course_manager.py       # 课程包生命周期管理（空白建课 / 深度派生消融 / 语法冒烟校验）
│   ├── cli.py                  # 研究引擎命令行入口
│   └── tests/                  # 39 项端到端与回归单测套件（纯 Mock 后端，无需 GPU）
├── scripts/
│   ├── container_entrypoint.sh # Docker Compose 容器入口脚本（Git/VS Code/Xorg/Studio）
│   ├── gateway.py              # 参数化 HTTP/WebSocket 反代网关（支持容器内置或宿主机反代）
│   ├── start_v3.sh             # 已有容器启动 / 停止 / 状态管理脚本
│   └── spawn_robot_docker.sh   # 「1 Docker = 1 Robot」多机器人一键孵化脚本（含 systemd）
├── cli/
│   ├── rl_v3.py                # 本地零依赖远程控制 CLI（Linux / macOS / Windows 通用）
│   └── rl_v3.ps1               # Windows PowerShell 封装脚本
└── docs/
    ├── architecture.md         # 详细工程架构与接口说明
    └── assets/logo.svg         # 品牌矢量图标
```

---

## Web 驾驶舱 6 大工作区

1. **总览 (`#overview`)**：单机器人资产概览、自动识别 GPU 型号的硬件遥测、1/2 并发槽切换、最近运行与一键打开 4 步导入/重配向导。
2. **代码开发 (`#code`)**：支持 **VS Code** 与 **可视化配置** 双模式无缝切换——VS Code 模式默认全宽聚焦工作区，顶栏单行提供 `[构型][传感器][观测][控制器][DR]`、`[课程 ▾]`、`[算法/工作区 ▾]` 与 `[🔒 内核 ▾]` 一键跳转；可视化配置模式覆盖全部 5 个固定入口（构型与关节 / 传感器 / 观测 / 控制器 / 域随机化），修改直接回写 `.py` 并自动校验。
3. **启动训练 (`#launch`)**：由 `@dataclass` 自动生成的参数表单（修改 `rewards.py`/`config.py` 后自动热同步）、一键 **30 秒冒烟体检**、支持 **按列名热启动迁移预览**、以及多轴笛卡尔积 **Sweep 批量实验**。
4. **训练监控 (`#jobs`)**：实时队列控制（暂停/继续/停止/删除）、可缩放平移 Canvas 训练曲线、分项奖励占比分析与实时日志流。
5. **实验对比 (`#compare`)**：多 Run 曲线与物理指标横向对比、超参差异表，以及覆盖仓库全部改动文件的逐行 **Git/源码 Diff 视图**。
6. **模型与导出 (`#models`)**：置顶最佳模型卡、模型库（标星/改名/标签/删除）、VNC 3D 实时试跑、跨引擎 **MuJoCo Sim2Sim 一键复核与视频回放**、完整无滚动条的**左右分栏接口契约**，以及 **Python / C++17 SDK v2 Bundle 一键导出与下载**。

---

## 远程零依赖 CLI (`cli/rl_v3.py`)

`cli/rl_v3.py` 仅依赖 Python 标准库，可在本地 Windows / macOS / Linux 直接操控远程研训台：

```bash
export RL_V3_URL="http://<server-ip>:18092"   # Windows PowerShell: $env:RL_V3_URL="http://<server-ip>:18092"

python cli/rl_v3.py status
python cli/rl_v3.py courses list
python cli/rl_v3.py courses create exp_dr --mode derive --source wheel_biped_pd
python cli/rl_v3.py smoke exp_dr
python cli/rl_v3.py run exp_dr --set num_envs=1024 --set algo.lr=3e-4 --tag baseline
python cli/rl_v3.py sweep exp_dr --axis algo.lr=1e-4,3e-4 --axis algo.entropy_coef=0.005,0.01
python cli/rl_v3.py eval <run_id>
python cli/rl_v3.py sim2sim <run_id> --duration 5.0
python cli/rl_v3.py diff <runA> <runB>
python cli/rl_v3.py export <run_id> --format bundle --out outputs/
```

---

## Python / C++17 推理 SDK 导出

在 Web 驾驶舱或 CLI 执行 `--format bundle` 导出后，会生成一个自包含、经过数值一致性校验（`< 1e-5`）的 `bundle.zip`：

```text
bundle/
├── policy.onnx                      # ONNX opset 17（支持 MLP 与带隐状态的 GRU）
├── policy.ts                        # TorchScript 模型
├── interface_schema.json            # 观测列名/切片/历史帧/缩放 + 动作维度 + control_spec
├── test_vectors.json                # 10 组确定性输入/输出回归测试向量
├── export_report.json               # 导出与数值校验报告
├── README.md                        # 自动生成的接入说明
├── python/
│   ├── policy_runner.py             # 零训练框架依赖的 Python 推理器（内置历史环形缓冲）
│   └── verify.py                    # 一键回归验证脚本
└── cpp/
    ├── CMakeLists.txt               # C++17 + ONNX Runtime 构建工程
    ├── include/policy_meta.hpp      # 编译期生成的观测/动作索引常量与维度元数据
    ├── include/policy_runner.hpp    # 头文件推理封装（MLP / GRU 隐状态自动维护）
    ├── include/test_vectors.hpp     # 内嵌测试向量
    └── src/verify.cpp               # C++ 端数值回归验证程序
```

---

## 开源许可

本项目基于 [MIT License](LICENSE) 开源。欢迎提交 Issue 与 Pull Request 一起完善通用机器人 RL 研究底座。
