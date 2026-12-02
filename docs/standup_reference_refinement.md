# F1 固定椅高的坐姿起身参考优化

这套离线实验保留 `data/motions/sit_f1` 原始文件，先校准椅子 XY，再用同一椅子、同一策略和 PD 比较原/新参考。当前结果见 `results/f1_standup_recalibrated_20261105/report.md`。未启动策略训练。

旧结果 `results/f1_reference_dynamics_20261105` 和 `data/motions/sit_f1_dynamics_opt` 已按用户要求删除，不再用于比较。

## 实验口径

- 物理步长 5 ms，参考和策略周期 20 ms；使用保存的 F1 连杆执行器参数，没有新的动作目标偏置、卸载或限幅修改。
- 从各原参考支撑区间结束前 3 秒的坐姿开始，固定首帧在原策略下稳定 2 秒。策略只前瞻 10 帧（0.2 秒）；参考最早在 0.4 秒后收脚，因此基线和候选初始参考、目标及物理状态一致。
- 起身统计包含支撑结束前 2.8 秒到片段结束，涵盖收脚、前移、起身及站稳。RMS 和未滤波绝对峰值分别报告电机侧与关节侧。额外检查源时间均匀重采样指标，避免仅靠延长轻载阶段稀释收益。
- 四段椅子的高度、尺寸及 yaw 固定，只有 XY 校准。校准检查整段原参考的椅面碰撞、腿部阻挡和骨盆间隙，再验证坐姿承重；不以力矩低来选择椅子位置。
- `002`、`005` 原策略完整坐下回放不能可靠坐实；因此本报告严格限定为坐姿初始化后的起身性能。完整坐下—站起仍须重新训练和验证。

## 工具

```bash
# 椅子校准：全参考几何检查 + 从原坐姿开始的物理承重检查
OMP_NUM_THREADS=1 .venv/bin/python tools/calibrate_sit_chairs.py \
  --clip sit_006_FBX --seated_start

# 修改参考本身，再用原策略评估；输出到独立目录
OMP_NUM_THREADS=1 .venv/bin/python tools/optimize_standup_reference.py \
  --clip sit_006_FBX --seated_start --evaluations 38

# 对候选复测：200 Hz 接触、导出/训练重置几何、相同初始状态
OMP_NUM_THREADS=1 .venv/bin/python tools/verify_standup_candidates.py --clip sit_006_FBX

# 打包四段基线和逐段明确标记的优化/原样保留版本
OMP_NUM_THREADS=1 .venv/bin/python tools/report_standup_refinement.py

# 视频使用 final/report 所指向的实测物理轨迹，不是运动学摆拍
OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python tools/render_standup_comparison.py \
  --clip sit_006_FBX
```

补充的 `search_standup_shapes.py`、`search_standup_grounding.py`、`search_standup_targeted.py`、`refine_standup_finalists.py` 是可复现的有界局部实验，未通过的结果不会自动进入训练目录。

## 输出

- `data/motions/sit_f1_chair_calibrated`：原动作逐字节副本 + 校准椅子。
- `data/motions/sit_f1_standup_opt`：通过复测的参考；没有通过的片段保留原动作，不能称为已优化。逐段状态在 `refinement_manifest.json`。
- `results/f1_standup_recalibrated_20261105`：所有实验数据、哈希、参数、50/200 Hz 状态、力矩、报告、对比图和视频。

不要将 `sim2sim --bundle <旧部署>` 与新动作路径简单组合后就视为新椅子测试：旧部署仍使用其保存的椅子配置。报告视频显式使用校准椅子；重新训练时 `motion_dir` 会加载该目录的新 `chairs.json`。

## 验收与限制

候选要完成起身、站稳、保持有限状态；检查初始承重、脚位移、关节/连杆范围、物理接触和导出几何。复测也报告原基线自身的数值接触/限位问题，不把可行性罚分当作力矩下降。

当前门槛要求重点 RMS 和峰值平均比值至少下降 2%，任一重点通道增幅小于 10%；这允许小幅通道间取舍，必须查看每个关节的明细。重点为双踝 pitch、双膝、腰 pitch/roll 对应关节及电机；全身 25 个电机数据同时保留。平均峰值下降不等于膝盖峰值下降，部分膝峰值依旧达到 60 N·m，未达成的目标在报告中明确列出。

单策略、标称环境下的局部搜索不保证随机化环境中的成功率，也不证明硬件可直接执行或全局最优。整个流程不修改原训练配置、奖励、PD 或原动作。
