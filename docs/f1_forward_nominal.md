# F1 单动作隐式 PD 对照任务

任务：`f1_forward_nominal`。仅加载 `data/motions/seed_f1_npz/walk_forward_035.npz`，
1272 帧、50 Hz。目录中的其他动作和 `chairs.json` 不参与。

目标对照模型：AMP_mjlab 的
`f1_tracking_forward_yaml_pd/2026-11-12_01-04-49_forward_yaml_nominal1000/model_999.pt`。
该模型使用 PPO；本任务从头训练 BlinkMimic 世界模型、策略和价值网络，不加载 PPO 权重。
参数以该次运行保存的 `params/env.yaml` 为依据，而非 AMP_mjlab 当前源码默认值。
运行时不依赖 AMP_mjlab 目录。

## 运行

```bash
PYTHON=.venv/bin/python bash scripts/train_f1_forward_nominal.sh logs/f1_forward_nominal
```

默认 1024 个环境、种子 42、6000 次更新，世界模型/策略 batch 均为 1024，buffer 500 步。
日志写入 `logs/f1_forward_nominal/YYYYmmdd_HHMMSS`，默认同步 SwanLab。
可在末尾覆盖训练超参数，例如 `--iterations 100`。任务的物理/奖励设置固定。

训练完成后：

```bash
.venv/bin/python tools/sim2sim.py \
  --ckpt logs/f1_forward_nominal/<时间戳>/last.pt \
  --motion data/motions/seed_f1_npz/walk_forward_035.npz

PYTHONPATH=src .venv/bin/python -m blinkmimic.evaluate \
  --robot f1_forward_nominal --run_dir logs/f1_forward_nominal/<时间戳> \
  --ckpt logs/f1_forward_nominal/<时间戳>/last.pt --repeats 16
```

原地循环播放向前行走会使参考从末尾跳回开头。比较训练效果时应使用首次完整片段评估。

## 物理与动作

- 独立 XML：`data/robots/f1_description/mjcf/f1_forward_nominal.xml`，不修改现有连杆任务 XML。
- 25 个关节侧隐式位置执行器，无腰部/脚踝显式连杆控制器，无指令延迟。
- PD、力矩上限、armature 存放于 `f1/f1_constants.py` 的
  `FORWARD_NOMINAL_ACTUATOR_PARAMS`；不读取 actuator_profiles JSON。
- 目标角度 `default_q + 0.5 * action`，裁剪到 XML 关节限位；肩 roll 默认角左 −1.26 / 右 +1.26 rad。
- 库仑摩擦固定 0.3 Nm；质量、惯量、质心、接触材质和 PD 参数固定。
- 物理步 5 ms、策略步 20 ms，implicitfast / Newton，10 次迭代，线搜索 20 次，
  tolerance 1e-8、CCD 50 次、MULTICCD 关闭。
- 精确参考状态重置，无位置、姿态、速度、关节扰动、零位偏差、推扰和观测噪声。
- 原 NPZ 的关节、根部、刚体速度保留到 float32，参考姿态以本地机器人 FK 校验。
- 训练 episode 最长 20 秒；参考片段结束作为 timeout，不作为失败。

## 奖励与终止

指数项为 `exp(-E/std²)`；所有奖励乘 0.02 秒。

| 项目 | 权重 | 标准差或参数 |
|---|---:|---|
| waist_yaw 世界位置 | 0.5 | 0.3 m |
| waist_yaw 世界姿态 | 0.5 | 0.4 rad |
| 14 个刚体相对位置 | 1 | 0.08 m |
| 14 个刚体相对姿态 | 1 | 0.3 rad |
| 刚体世界线速度 | 1 | 1 m/s |
| 刚体世界角速度 | 1 | 3.14 rad/s |
| 左右膝角 | 1 | 0.15 rad，平方误差先取双膝平均 |
| 骨盆高度 | 1 | 0.025 m |
| 相邻动作平方差之和 | −0.1 | 原始策略动作 |
| 关节超限幅度之和 | −10 | soft limit factor = 1.0 |
| 自碰撞 | −10 | 四个物理步中，每步检测到自接触力 >10 N 计一次 |

14 个跟踪刚体按目标任务配置，包含固定的左右 wrist_roll_link。
位置/姿态相对目标以腰部 anchor 的水平位置和 yaw 对齐。
奖励、终止均比较本次积分后的状态与积分前的参考帧；相对目标的锚点取积分前状态。
世界模型想象轨迹采用同样时序。
自碰撞通过与目标任务相同的 mjlab 接触传感器采样，写入 replay，训练额外的成本预测头；
想象策略更新使用此可微预测。惩罚范围每策略步 0 至 −0.8。
正奖励总和上限 7，每步归一化基准为 0.14。

失败：waist anchor 高度误差 >0.25 m，anchor 重力投影 z 差 >0.8，
或左右 ankle_roll / wrist_roll 的相对高度误差 >0.25 m。
本任务关闭椅子、坐姿、原地踏步、落地速度、电机力矩及额外接触匹配奖励。

## 保留的差异

按用户选择，Actor 仍为本仓库的 87 维观测 ×10 帧历史，加未来 10 帧参考编码；
不新增相对参考位置和基座线速度观测。
保留世界模型想象梯度、价值学习、Muon 优化器、参考动作 skip、镜像数据增强、
return bin / eprobe 采样机制及探索动作噪声；这些属于算法采样，不是物理域随机化。
因此训练更新数不能与 PPO 的更新数直接等同。

目标 PPO 运行使用的 mjlab 会在最后一次物理积分后保留滞后 5 ms 的刚体派生量；
本仓库通过当前根部与关节状态的解析 FK 计算刚体跟踪项。
此差异以及 MuJoCo/mjlab 版本差异仍存在，配置对齐不等于逐位复现，也不保证达到相同成功率。
应以首次完整片段完成率、关节误差和高度误差评价实际效果。

## 本次实跑结果（2026-11-12）

- 训练：`logs/f1_forward_nominal/20261112_114952/last.pt`，6000 轮，约 519 秒。
- SwanLab：https://swanlab.cn/@iDddddd/blinkmimic/runs/67bb76ee12a84b0682659
- 40 次训练中探测均为 0/5 失败；非有限值更新次数为 0。
- 最终独立评估：3 个种子（901/902/903）× start/uniform 两种起始模式 ×16 个环境，
  首 episode 完成 96/96；全部通过完成率 ≥95%、各环境关节 RMSE ≤0.15 rad、
  骨盆高度 RMSE ≤0.03 m 的阈值。
- 原生 MuJoCo/ONNX 完成 25.44 秒整段播放，状态有限，最低骨盆高度 0.8628 m。
- 55 项 CPU 检查（其中 7 项因运行环境跳过）及独立 GPU 重置/碰撞/图捕获检查通过。

下表为从头播放时，每环境 RMSE 的均值。PPO 一列来自已有归档评估，未重新训练或重测。

| 指标 | 本任务世界模型策略 | 目标 PPO 归档 |
|---|---:|---:|
| 关节 RMSE | 0.04058 rad | 0.08448 rad |
| 骨盆高度 RMSE | 0.001888 m | 0.007334 m |
| 跟踪刚体世界位置 RMSE | 0.07337 m | 0.21465 m |

随机起始帧的关节/骨盆高度 RMSE 均值分别为 0.03500 rad / 0.001208 m。
本任务保留历史和未来参考输入；还存在上文说明的派生量时序差异。
随机起始帧采用相同均匀分布，原 PPO 归档未记录其具体帧号，因此不是逐帧配对对比。
结果表示当前标称仿真的单动作追踪效果，不代表显式连杆控制或实机验证结果。

详细报告：`results/f1_forward_nominal_validation/` 下的 `configuration_audit.json`、
`verification.json`、`final_assessment.json`、`final_native.json` 和 `summary.json`。
