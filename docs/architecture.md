# URDT（通用机器人开发训练平台）架构与工程设计文档

本文档面向希望深入理解、扩展或二次开发 **URDT（通用机器人开发训练平台 / Universal Robot Development & Training Platform）** 的研究者与工程师，说明各核心子系统的职责边界与数据契约。

---

## 1. 控制面与仿真面硬隔离

平台将 **控制面**（Web 驾驶舱、REST API、作业队列、网关、遥测）与 **仿真/训练面**（PyTorch、Isaac Lab、MuJoCo、ONNX）彻底解耦：

- **`scripts/gateway.py`**（宿主机）：纯 Python 标准库编写的 HTTP/1.1 + WebSocket 反向代理，支持 HTTP 206 视频流分片与最大 105 MiB 的机器人资产上传，按路径分发到容器内 4 个内部端口：
  - `/`、`/api/*` → Studio API (`8192`)
  - `/code/*` → `code-server` (`8085`)
  - `/tensorboard/*` → TensorBoard (`6009`)
  - `/vnc/*` → noVNC (`8082`)
- **`studio/`**（容器内）：禁止 `import torch` / `import isaaclab`。所有训练、冒烟、评估、Sim2Sim、导出与 VNC 试跑都由 `studio/queue_worker.py` 拉起独立子进程执行，通过原子写入的 JSON 文件（`status.json`、`metrics.jsonl`、`eval.json`、`export_report.json` 等）通信。仿真崩溃或 CUDA OOM 不会拖垮 Web 面板、日志流与任务队列。
- **Mock 后端**：`core/task_env.py` 同时支持 `sim_backend="isaac"` 与纯 PyTorch 运动学 `sim_backend="mock"`，使 CI、单元测试和观测/控制管线逻辑验证完全不依赖 GPU 与 Isaac Sim。

---

## 2. 三层代码组织与单一机器人约束

平台坚持 **1 Docker = 1 Robot**（`research/active_robot.py` 绑定单一 `ACTIVE_ROBOT`），并将研究者日常接触的代码收敛为三层：

1. **机器人 5 个固定入口** (`research/robots/<robot_id>/`)：
   - `spec.py`：`build_robot_spec() -> RobotSpec`，声明关节组（`JointGroup`）、限位/零位偏移、接触组（`ContactGroup`）、支撑包络足印（`support_footprint_xy`）、标称高度与评估默认阈值。
   - `sensors.py`：`build_sensors(spec, cfg) -> SensorPipeline`，组合 IMU、接触力、地形高度扫描或自定义传感器。
   - `observations.py`：`build_obs_pipeline(spec, cfg) -> ObsPipeline`，分别装配 `policy` 与 `critic` 观测项（支持非对称 Actor-Critic）。
   - `control.py`：`build_control_pipeline(spec, cfg) -> ControlPipeline`，组合动作映射（直驱、PolarIK、残差、缩放限幅等）与底层执行器（`PositionPD`、`VelocityPI`、`DirectTorque` 及被动弹性/阻尼元件）。
   - `dr.py`：`build_dr_pipeline(spec, cfg) -> DRPipeline`，定义默认动力学与控制增益随机化策略。
2. **独立 5 文件课程包** (`research/experiments/<course_id>/`)：
   - `config.py`：`@register_experiment` 装饰的 `@dataclass` 配置类，直接引用 `rewards.py` 中的 `DEFAULT_REWARD_WEIGHTS` 作为单一真源；
   - `scene.py`：`build_terrain`、`build_command_sampler`、`build_scene_hooks`；
   - `rewards.py`：`DEFAULT_REWARD_WEIGHTS` + `build_rewards`；
   - `terminations.py`：`build_terminations`；
   - `env.py`：组装 `TaskEnv`、reset 随机化、可选 `CurriculumManager` 以及 `build_algo`；
   - `train.py`（可选）：面向自定义训练循环（如 Teacher-Student 蒸馏、Off-Policy 或自定义回滚策略）的独立入口。
   - 兼容历史单文件实验脚本（如内置参考实验 `experiments/wheel_biped_*.py`），`course_manager.py` 的派生/新建统一生成结构清晰的独立课程包。
3. **用户自由工作区** (`research/workspace/`)：
   - 存放跨课程复用的自定义模块、`configs/` 与 `resources/`，任意机器人入口或课程包内直接 `from workspace.xxx import ...`，平台升级或派生新容器时自动保护不覆盖。

---

## 3. 语义列名与按名权重迁移 (`core/obs_pipeline.py`)

`ObsPipeline` 在编译阶段为每个 `ObsTerm`（含历史帧数 `history`、缩放 `scale`、裁剪 `clip`、单位 `unit`）生成确定性的语义列名列表，并写入 `interface_schema.json`。

当研究者修改观测（例如新增高度扫描、删掉线速度、改变项顺序或把历史帧从 5 帧改成 10 帧）并从历史 checkpoint 热启动时：

- 通过 `ObsPipeline.compute_transfer_plan(old_schema, new_schema)` 逐列比对新旧语义列名；
- 匹配列直接拷贝对应输入通道的 Actor/Critic 首层权重及 `EmpiricalNormalizer` 均值/方差；
- 新增列自动按近零权重初始化（不破坏原有策略行为）；
- 删除列自动安全裁剪；
- Web 驾驶舱 `#launch` 页签会在启动前调用预检接口可视化展示“保留 / 新增 / 裁剪”列清单。

---

## 4. `ControlPipeline`、`DRPipeline`、`CurriculumManager` 与 `SceneHooks`

- **`core/control_pipeline.py`**：
  - 每个 `sim_dt` 子步在 `_substep_kernel()` 内执行（支持 `torch.compile` / `torch.jit.script` 纯张量加速），统一实现动作延迟、零位偏移加减、PD/PI/力矩控制、反电动势线性限速衰减以及被动弹簧/阻尼元件叠加；
  - `describe_control()` 将完整控制链路元数据导出至 `interface_schema.json["control_spec"]`，供下游 Sim2Sim 自动复现。
- **`core/dr_pipeline.py`**：
  - `ControlGainDR` 直接向控制子步注入张量级 Kp/Kd/力矩缩放与动作延迟概率，不破坏编译核；
  - 内置 `PushVelocityDR`、`SustainedForceDR`、`MassPayloadDR`（含质量与惯量同步缩放选项）、`FrictionDR`，均响应全局难度系数 `difficulty ∈ [0, 1]`。
- **`core/curriculum.py`**：
  - `CurriculumManager` 维护按 EMA 平滑的存活率与自定义跟踪指标，达到阈值后自动晋级阶段并动态更新 `command.*`、`reward.*`、`dr.*` 参数；
  - `state_dict()` / `load_state_dict()` 随 `LabSession` checkpoint 一起持久化，支持中断后精准断点续训。
- **`core/task_env.py` — `SceneHooks` 与 `eval_mode()`**：
  - `SceneHooks` 提供零开销可选生命周期钩子：`setup_before_clone`、`setup_after_clone`、`on_reset`、`on_step`、`on_substep` 及 `disable_in_eval`，配合 `env.scene_objects` 和 `env.add_scene_external_force(force_w)` 可在课程 `scene.py` 中接入风场、动态障碍物、铰链、弹簧或绳索；
  - `with env.eval_mode():` 上下文自动关闭传感器噪声、动作延迟、域随机化与外部扰动并暂停课程统计，退出时无损恢复训练态。

---

## 5. 统一物理评测与 MuJoCo Sim2Sim (`research/eval/`)

- **`eval/suite.py`**：按 `RobotSpec` 元数据自动适配不同形态（固定基座倒立摆/机械臂、轮足、四足等）与任意维度指令，使用速度冲击 `apply_root_velocity_impulse` 实现质量无关的抗扰测试，输出与奖励函数解耦的统一物理评分（存活率、跟踪误差、姿态稳定度、能耗等）。
- **`eval/video.py`**：按关节名绑定并严格加回 `RobotSpec` 关节零位偏移，正确处理任意索引的 freejoint，将轨迹渲染为 headless 3D `eval.mp4`。
- **`eval/sim2sim.py`**：完全由 `interface_schema.json["control_spec"]` 与导出模型驱动，按 `mj_name2id` 名称绑定 MuJoCo 关节（不受 MJCF XML 树顺序影响），对齐零位偏移、5 类动作映射、被动元件及线性反电动势限速，输出 `sim2sim.mp4` 与 ONNX 数值误差报告。
- **评估溯源隔离**：重跑评估或 Sim2Sim 时，`queue_worker.py` 在独立临时目录运行，仅将 `eval.json`、`videos/*` 与 `eval_score` 回写至原运行目录，绝不覆盖原训练的 `config_resolved.yaml` 与 `git_commit`。

---

## 6. 零耦合推理导出 (`core/export.py` · SDK v2)

导出流程完全不依赖 Isaac Sim（可在无 Kit 环境下直接从 `.pt` 权重重建推理网络）：

1. 支持 `ActorCriticMLP`（`obs -> action`）与 `ActorCriticGRU`（`(obs, h_in) -> (action, h_out)`），并将输入标准化内置入导出图；
2. 导出 `policy.onnx`（opset 17）与 `policy.ts`（TorchScript），并通过 `onnx.checker` 校验图合法性；
3. 生成 10 组确定性测试向量 `test_vectors.json`，使用 `onnxruntime`（缺失时自动回退至 `onnx.reference.ReferenceEvaluator`）与 PyTorch 原模型逐项比对最大绝对误差（要求 `< 1e-5`）；
4. 自动代码生成零耦合的 `python/policy_runner.py` 与 C++17 `cpp/include/{policy_meta,policy_runner,test_vectors}.hpp`、`cpp/src/verify.cpp`、`cpp/CMakeLists.txt`，打包为可一键下载部署的 `bundle.zip`。
