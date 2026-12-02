# F1 随机化训练：全量非坐姿动作

当前训练脚本选择 `f1_nosit_rand_linkage`，训练
`data/motions/f1_npz_nosit/*.npz` 下全部动作（目前 64 段），不加载椅子或坐姿相关奖励。使用
`data/robots/f1_description/mjcf/f1_simple_collision_25dof.xml`，显式 PD，
腰 pitch/roll 与左右踝 pitch 经电机/连杆解算；两个腰电机均为 Kp=20、Kd=1，
力矩上限各 15 Nm。其余执行器参数沿用 `f1_25dof_linkage`，统一由
`src/blinkmimic/f1/f1_constants.py` 管理。

保留前行任务的奖励、终止条件、默认肩 roll 角左 −1.26 / 右 +1.26 rad、
目标关节限幅和 20 s episode 上限。Actor 输入仍为 87 ×10 历史观测及原参考目标，
使用本仓库世界模型训练。腰 XML 限位为 pitch −8°～20°、roll ±10°；重置时还进行机构可达范围投影。
求解器设置沿用原前行对照任务，包括 Newton 10 次迭代、MULTICCD 关闭。
参考速度按片段处理：NPZ 已保存的关节/刚体速度保持原值，缺失字段由该片段的位置、
姿态差分和 FK 计算，不跨动作拼接点差分。所有参考均为 50 Hz，源 NPZ 不修改。

```bash
PYTHON=.venv/bin/python bash scripts/train_f1_forward_rand.sh logs/f1_nosit_forward_rand
```

默认 2048 环境、seed 42、6000 轮，WM/pi batch 1024，buffer 500。每次新建时间戳目录，
默认上传 SwanLab。需要从头训练；旧隐式 PD 检查点不能用于新控制器的 `--resume`。
参考文件哈希记录覆盖本次加载的全部动作，恢复训练时检查整套参考是否一致。
CUDA 学习图的三次预热复用同一条 stream，避免多动作训练时为每条临时 stream
重复保留峰值激活缓存；训练环境、batch 和原有探测粒度均保持不变。

历史 `f1_forward_rand` 内部任务仍保留原隐式 PD / `f1_forward_nominal.xml` 配置，
以支持旧检查点导出和播放；同一训练脚本从本次修改起选择新内部任务。
`f1_forward_rand_linkage` 仍保留原单动作显式 PD 配置，供已完成的单动作模型导出和播放。

| 随机量 | 范围 | 采样时机 |
| --- | --- | --- |
| 刚体质量和惯量倍率 | 0.8～1.2，各刚体独立 | startup 后固定 |
| 接触摩擦 | 0.3～1.2 | startup 后固定 |
| waist_yaw_link 质心 | x ±0.025 m，y/z ±0.05 m | startup 后固定 |
| 25 关节零位偏差 | ±0.05 rad | startup 后固定 |
| 关节库仑摩擦 | 0～0.2 Nm | 每次重置 |
| 关节黏性摩擦 | 0～0.02 Nm s/rad | 每次重置 |
| 根部速度推扰 | 线速度 ±(0.5,0.5,0.2) m/s，角速度 ±(0.52,0.52,0.78) rad/s | 每 1～3 s |
| 指令延迟 | 整数 0～4 个 5 ms 物理步 | 每次重置 |

延迟分下半身、上半身、腰部、左踝、右踝 5 组，各组独立采样。FIFO 处理连杆控制器收到的位置指令，
每个物理步推进一次，反馈不延迟。每个物理步重新根据实际关节反馈求电机状态、计算 PD、
限幅电机力矩并映射回关节侧。重置时 FIFO 填入零动作对应的默认位置加零位偏差。
世界模型额外读取上一动作及延迟上下文，以覆盖跨策略周期的指令影响；Actor 不读取这些物理参数。

参考重置噪声：根部位置 ±(0.05,0.05,0.01) m、姿态 ±(0.1,0.1,0.2) rad，线/角速度范围同推扰，
关节位置 ±0.1 rad 后裁剪限位，关节速度保持参考值。
观测均匀噪声：关节位置 ±0.01 rad、关节速度 ±0.5 rad/s、基座角速度 ±0.2 rad/s、
重力投影各分量 ±0.05、参考相对姿态 6D 各分量 ±0.05。上一动作不加噪。

训练完成后：

```bash
.venv/bin/python tools/sim2sim.py \
  --ckpt logs/f1_nosit_forward_rand/<时间戳>/last.pt \
  --motion data/motions/f1_npz_nosit/walk_forward_035.npz
```

`--motion` 可改为 `data/motions/f1_npz_nosit/` 中任一动作的路径。

原生 play 使用标称参数、零指令延迟、不加观测噪声。随机化仅用于训练；部署包记录训练随机化范围。

本次配置验证：64 段共 475043 帧均成功加载，2048 环境完成 100 轮短训练，
并完成 1614 个探测环境的完整扫描；未发生 OOM，物理异常率为 0。
验证运行位于 `logs/f1_nosit_forward_rand_smoke/20261112_151305`，仅用于集成检查，不代表最终训练效果。

## 历史隐式 PD 版本训练结果（非本次连杆版本）

- 模型：`logs/f1_forward_rand/20261112_125105/last.pt`，6000 轮，约 538 s。
- SwanLab：https://swanlab.cn/@iDddddd/blinkmimic/runs/6107577037f24ccda756c
- 标称条件和完整随机化条件分别评估 96 个首回合（首帧/随机帧各 48 个），均 96/96 完成。
- 完整随机化评估包含训练物理随机化、重置扰动、观测噪声、推扰和 0～4 物理步延迟。
- 原生 MuJoCo/ONNX 完整播放 1272 步 / 25.44 s，状态有限，最低 pelvis 高度约 0.863 m。
- ONNX 对 Torch 最大动作误差 1.43e-6。无非有限训练更新，无 CUDA/约束溢出。
- 详细配置审计、评估数据及可复现评估脚本：`results/f1_forward_rand_validation/`。

上述完成率是本次有限样本结果，表示未触发提前终止，不等于世界位置精确跟踪。
从首帧开始时，平均关节 RMSE：标称 0.0555 rad，完整随机化 0.0705 rad；
世界坐标跟踪刚体位置 RMSE：标称 0.132 m，完整随机化 0.563 m。随机推扰下仍有位置漂移，
本次按要求保留 Actor 输入，因此没有新增绝对位置误差或基座线速度观测。
