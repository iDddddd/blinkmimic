# F1 非坐姿混合训练与原地踏步约束

如需对所有动作额外启用首次落地前脚底速度惩罚，见 [物理步落地奖励与训练命令](foot_landing_reward.md)。

训练仅读取 `data/motions/f1_npz_nosit` 下的参考。此目录当前有64个NPZ，包含
`march_in_place_natural_arms_loop.npz`，不含 `chairs.json`。

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_nosit_in_place \
  --robot f1_25dof_linkage \
  --motion_dir data/motions/f1_npz_nosit \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --ankle_chair_weight 0 --seat_slide_weight 0 --motor_torque_weight 0 \
  --in_place_motions march_in_place_natural_arms_loop \
  --in_place_radius 0.05 \
  --in_place_position_weight 1.0 \
  --in_place_foot_spacing_weight 0.5 \
  --in_place_foot_spacing_target 0.1525 --in_place_foot_spacing_std 0.03
```

启动脚本自动创建上海时区的时间戳目录，SwanLab默认在线记录。上述命令是新训练；
更改原地保持目标后不能使用旧目标的 `--resume`。
模型、PD、物理步长5ms、策略周期20ms及当前腰部XML限位均沿用当前任务。
其他域随机化（包括当前默认推扰）沿用既有配置；如需关闭推扰，另加 `--disable_pushes`。

## 约束定义

不增加观测：策略仍使用原有87维观测，网络输入和部署接口不变。
原参考、动作采样分布、重置位置、步频及摆臂均不修改。只有
`--in_place_motions` 精确列出的片段增加以下位置惩罚和脚间距奖励；其他片段新增项严格为零。

以该参考片段所有帧根部水平位置的均值为固定中心 `c`，不是随机器人移动的中心。
该片段参考自身的最大中心半径约2.9cm；默认容许半径5cm，不惩罚正常换重心摆动。

令 `d = ||p_xy - c||`，`e = max(d - 0.05, 0)`，则额外位置惩罚为：

```text
r_position = -0.02 * position_weight * (1 - exp(-e² / position_std²))
```

默认 `position_std=0.10m`，可用 `--in_place_position_std` 调整。
位置越界惩罚有界，默认最坏约−0.02/策略步。此前新增的水平速度误差惩罚和对应参数已移除；
原任务中的全身速度跟踪奖励继续使用原配置。

双脚位置使用左右 `ankle_roll_link` 原点，取根部yaw朝向下的左脚减右脚横向分量 `s`。
它只衡量左右站宽，不把前后错位、抬脚高度、根部roll/pitch倾斜算作站宽；保留正负号，
避免左右脚交叉后仍因绝对距离相近而获得高奖励。目标为 `0.1525m`（15.25cm）。

```text
r_foot_spacing = 0.02 * foot_spacing_weight * exp(-(s - foot_spacing_target)² / foot_spacing_std²)
r_extra = r_position + r_foot_spacing
```

默认权重0.5、误差尺度0.03m；相差0cm时奖励0.01/策略步，相差3cm时约0.00368/策略步。
奖励在整个指定踏步片段生效，没有额外接触/摆动期门控。原来的动作跟踪奖励仍用于维持踏步动作。
仿真采集与世界模型中的可微策略优化使用同一实现，复用原有FK，无额外代价预测头。

训练统计写入CSV和SwanLab：

| 指标 | 含义 |
|---|---|
| `in_place_samples` | 该日志区间内指定片段的有效环境步数 |
| `in_place_distance_m` | 根部到固定中心的平均水平距离 |
| `in_place_outside_fraction` | 指定片段中超出容许半径的比例 |
| `in_place_penalty` | 指定片段平均每步位置惩罚（非正值） |
| `in_place_foot_spacing_m` | 平均左脚减右脚横向间距 |
| `in_place_foot_spacing_error_m` | 与15.25cm目标的平均绝对误差 |
| `in_place_foot_spacing_reward` | 平均每步脚间距奖励 |

这些平均值只使用指定片段的有效样本，其他63段不会稀释统计。没有样本时数量为0，
均值写NaN，SwanLab略过非有限指标。5cm是奖励容许半径，不是物理位置夹紧或硬终止阈值。

## 能力边界

未增加根部水平位置/速度观测，因此策略不能直接区分“同样姿态但整体平移了10cm”的状态。
这项修改鼓励学到减少系统性漂移的步态，但不保证受扰后回到同一绝对位置。
是否有效应通过训练后的多次长循环回放，比较每轮位移、最大中心偏离和漂移速度判断。
短训练冒烟验证仅检查奖励、梯度、图捕获及日志兼容性，不代表6000轮训练后的保持效果。

不传 `--in_place_motions` 时功能完全关闭；拼错或未加载的动作名会报错，避免静默不生效。
启用了旧速度惩罚的训练快照不能用新目标直接续训/计算奖励，入口会明确拒绝；
已有策略仍可正常导出和play，观测与部署格式不受这次奖励调整影响。
