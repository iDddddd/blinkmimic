# 首次落地前脚底速度惩罚

该项对加载的所有参考动作生效。目标是减小落地前脚底速度，作为减小落地冲击和声音的代理目标；
仿真没有声学模型，是否降低真机声音仍需实测。

## 定义

物理步长为 `dt=0.005 s`。每侧脚的接触状态 `C[k]` 由该脚与静态地面平面之间的
总法向接触力是否超过 `foot_landing_force_threshold` 决定，默认阈值为 `1 N`。
只统计左右 `ankle_roll_link` 的碰撞几何与地面的真实接触，排除椅子、自碰撞和其他刚体接触。

只有 `C[k] == false && C[k+1] == true` 时触发该侧脚的落地事件。连续支撑、离地都不惩罚；
离地后再次接触可以再次触发。同一侧多个接触点共同组成一个脚接触状态，前掌与后跟之间滚动
不会因为接触几何编号改变而重新计数。若总法向力降到阈值以下再升上来，会按这一定义形成新事件。

对新接触的每个接触点，转换到脚的局部坐标，计算该点在上一物理时刻 `k` 的速度：

```text
v_point[k] = v_foot_origin[k] + omega_foot[k] × (R_foot[k] @ local_contact_point[k+1])
E_i[k] = mean_over_contact_points(||v_point[k]||²)
event_i[k] = (not C_i[k]) and C_i[k+1]
r_control = -0.005 * weight * sum_over_4_substeps_and_2_feet(
    event_i[k] * (1 - exp(-E_i[k] / speed_std²)))
```

使用三维速度，因此同时约束竖直砸地和水平擦地，包含脚部转动引起的脚底点速度。
每只脚的接触点先取平方速度均值，避免碰撞点多的脚得到成倍惩罚。
`speed_std` 默认 `0.5 m/s`；推荐初始权重 `0.5`。
单脚一次落地最多惩罚 `0.0025`；若接触点速度均为 `0.5 m/s`，此次惩罚约为 `0.00158`。
这不是每次落地后持续扣分的支撑滑动惩罚，也不是使用碰撞减速后的速度。

## 时间对齐与训练

MuJoCo `step()` 在积分前执行 forward，返回时接触、`cvel`、`xpos`、`xmat` 仍是积分前的量。
采集器读取四个 step 的这些量得到 `k=0,1,2,3`，并在策略周期末补一次 `forward()` 得到 `k=4`。
这一次补算不推进物理时间，四个物理区间均有对应奖励，不会把最后一个区间的奖励移到下一个动作。
每个策略周期以真实首个接触状态初始化，重置到已经支撑的姿态不会虚构“空中→落地”。

回放保存四个子步的平均有界代价，世界模型增加可微的代价预测头，使用实际仿真标签监督。
策略在想象轨迹中使用该预测代价；仅在模拟器扣分不会对当前训练算法形成完整优化目标。
左右镜像增强后的标量标签保持不变。无效物理转移的奖励、标签与指标清零，并排除出世界模型训练。
Policy 仍为原来的 87 维观测，部署无需额外接触观测。

启用该项会多执行一次 forward/策略步，以及接触点扫描，训练速度可能下降。关闭时不创建
接触采集器、预测头或回放字段。旧检查点仍可播放；新增奖励或改变已启用奖励的参数需要新训练，
不能将它们作为原目标的 `--resume` 静默续训。

## 训练命令

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_nosit_in_place_soft_landing \
  --robot f1_25dof_linkage \
  --motion_dir data/motions/f1_npz_nosit \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --ankle_chair_weight 0 --seat_slide_weight 0 --motor_torque_weight 0 \
  --in_place_motions march_in_place_natural_arms_loop \
  --in_place_radius 0.05 --in_place_position_weight 1.0 \
  --in_place_foot_spacing_weight 0.5 \
  --in_place_foot_spacing_target 0.1525 \
  --in_place_foot_spacing_std 0.03 \
  --foot_landing_weight 0.5 \
  --foot_landing_speed_std 0.5 \
  --foot_landing_force_threshold 1.0
```

训练目录自动附加时间戳，沿用默认 SwanLab 上传。`--foot_landing_weight 0` 关闭此项；
未传参数时默认关闭，因此既有训练命令仍使用原目标。

## 日志

CSV 和 SwanLab 均记录下列指标：

| 指标 | 含义 |
|---|---|
| `foot_landing_cost` | 每个策略步的平均落地代价，已除以四个物理步，左右脚求和 |
| `foot_landing_reward` | 该项的实际平均奖励（非正，包含权重和时间步） |
| `foot_landing_events` | 当前日志窗口、所有环境的落地事件总数 |
| `foot_landing_speed_rms` | 仅落地事件的落地前脚底点速度 RMS，单位 m/s；无事件时为 NaN |
| `foot_landing_mse` | 世界模型对该代价的有效转移预测 MSE |

比较训练效果时，应同时观察落地前速度、跟踪成功率和抬脚动作是否仍然完成，不能仅根据惩罚变小判断声音改善。
