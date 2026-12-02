# F1：在真实电机轴上做位置控制

`--robot f1_25dof_motor_pd` 使用 `data/robots/f1_description/mjcf/f1_simple_collision_linkage_25dof.xml`。策略仍输出原顺序、原缩放的 25 个关节位置目标，观察与动作文件也仍使用输出关节坐标。腰部 pitch/roll 和两边脚踝 pitch/roll 共六个目标先解算到六个驱动轴；其余 19 个直接对应电机。25 个电机均使用 MuJoCo 的 position actuator 和 `implicitfast` 积分器。策略频率为 50 Hz，物理频率为 200 Hz。

这个任务没有额外收紧腰部限位。解算器将超出机构可达范围的腰或踝目标投影到可达位置；重置时同时解算电机和被动杆的姿态、速度。无效命令保留上一次有效电机目标并终止该回合。`train_log.csv` 中的 `linkage_projection_rate` 表示有效但需要投影的命令占全部解算命令的比例；`linkage_fault_rate` 表示无效解算命令占比。旧 `f1_25dof_linkage` 使用另一种动力学，不能用它的检查点续训或充当新任务的回放模型。

此任务的 25 组参数由 `src/blinkmimic/f1_motor_pd/f1_motor_pd_constants.py` 中的 `F1_JOINT_PARAMETERS` 定义。默认关节角只有左、右肩 roll 非零，分别为 −1.26、+1.26 rad；动作缩放均为 0.5 rad。`F1_LINKAGE_MOTOR_PARAMETERS` 单独指定四台闭链电机的 `(kp, kd, 力矩上限 Nm, 额定转速 rad/s)`：左右腰电机均为 `(40, 1.5, 15, 9.42)`，左右踝 pitch 电机均为 `(50, 2, 60, 13.09)`。踝 roll 仍使用关节表。腰 pitch/roll 的 28、20 Nm 用于输出轴力矩奖励归一化。腰踝的被动输出轴不重复设置转子惯量或干摩擦。这个任务不再用每回合的绝对干摩擦随机值覆盖参数表。额定转速记录在驱动关节 `user[0]`，不是硬限速。`sim2sim --ckpt` 和 `--bundle` 按检查点保存的电机 PD、力矩上限、默认关节角和动作缩放回放，无需切换训练参数。已支持旧版 v1 快照（默认关节角全零，干摩擦沿用训练时的 MJCF）和当前 v2 快照。机构模型、解算器或电机顺序不匹配时仍会报错。续训仍要求执行器配置完全匹配。

在仓库根目录启动起身课程：

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_lie_motor_pd \
  --robot f1_25dof_motor_pd --motion_dir data/motions/lie_f1 \
  --getup_torque_curriculum --motor_torque_scope full_body --motor_torque_weight 0.1 \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 --eprobe_async 0
```

普通动作跟踪可以去掉 `--getup_torque_curriculum`，将 `--motion_dir` 改为所需的动作目录。保留 `--motor_torque_scope full_body --motor_torque_weight 0.1` 会给普通跟踪使用固定的全身力矩权重；同时去掉这两项则不惩罚力矩。

全身力矩使用全部 25 个 actuator 的实际力矩，按各自力矩上限归一化。`--waist_pitch_torque_weight` 和 `--waist_roll_torque_weight` 使用腰部传动雅可比把左右电机力矩换算到对应输出轴；`--ankle_pitch_torque_weight` 使用两侧踝 pitch 电机。课程的峰值功率是每个控制步内四个物理子步中，所有电机正机械功率之和的最大值。

课程每 200 轮考核一次，每条动作各测 100 次。每条都要至少 95 次存活到结尾、至少 90 次最终站稳。站稳要求存活，而且动作最后一秒的每个控制步骨盆高度都在该动作参考末秒高度中位数的 ±8 cm 内。晋级后全身力矩权重加 0.1，跟踪权重从 100% 每级减 10 个百分点，最低 20%。

训练后，把 `RUN` 替换为新任务实际的时间戳目录：

```bash
RUN=logs/f1_lie_motor_pd/YYYYmmdd_HHMMSS
PYTHONPATH=src .venv/bin/python tools/sim2sim.py \
  --ckpt "$RUN/last.pt" --motion data/motions/lie_f1/lie_004_FBX.npz
```

无窗口回放可加 `--headless --cycles 1`。独立考核、录制及渲染：

```bash
PYTHONPATH=src .venv/bin/python -m blinkmimic.getup_exam "$RUN/last.pt" \
  --motion_dir data/motions/lie_f1 --output "$RUN/exam.json"
PYTHONPATH=src .venv/bin/python -m blinkmimic.evaluate --run_dir "$RUN" \
  --ckpt "$RUN/last.pt" --motion_dir data/motions/lie_f1 --record "$RUN/rollout.npz"
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python tools/render.py "$RUN/rollout.npz" "$RUN/lie_004.mp4" \
  --robot f1_25dof_motor_pd --clips lie_004_FBX
```
