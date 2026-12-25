# 我的工作区 (workspace)

这里是用户专属的自由存放区，平台升级或重置底座时不会自动覆盖或删除本目录内容。

- **自研 Python 代码**：直接放在 `workspace/` 或自建子目录，在机器人固定入口（`spec.py` / `sensors.py` / `observations.py` / `control.py` / `dr.py`）或课程包内直接 `from workspace.xxx import ...` 即可调用。
- **`configs/`**：存放自己的参数表、硬件标定 JSON / YAML、实车配置等。
- **`resources/`**：存放参考轨迹、数据表、额外网格或实验素材（大体积二进制资产会自动被 `.gitignore` 忽略）。
