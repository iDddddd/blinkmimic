# lie_f1 起身参考优化实验

后续“重新规划手、膝、脚支撑转换”的结果见
[`lie_contact_replanning_20261105/final/REPORT.md`](../results/lie_contact_replanning_20261105/final/REPORT.md)。
完整 004/005 起身均未通过前向验证；双脚已承重后的局部段能够站稳，但仍有滑移、力矩抖动，不能视作已完成的省力起身参考。原数据未被替换。

新增 `lie_contacts.py` 的显式支撑/力分配与全身 QP、`replan_lie_contacts.py` 的关键姿态及卸载求解、`track_lie_contacts.py` 的无根部驱动前向诊断和 `report_lie_contacts.py` 的实际力矩/接触报告。可选依赖使用 `uv sync --extra motion-planning` 安装。新的接触/动力学、动作 I/O 和连杆核心检查共 42 项通过。

入口报告：[`results/lie_reference_optimization_20261105/final/REPORT.md`](../results/lie_reference_optimization_20261105/final/REPORT.md)。报告包含候选 NPZ、三路参考预览、关节/电机力矩曲线、接触及浮动基座残差，以及独立前向跟踪结果。

本次尝试两条用户指定路线：

- **保守路线**：保留原主要动作，起身时长增加 25%，限制姿态偏移。
- **自由路线**：起身时长增加 50%，放宽躯干、四肢姿态范围，分别尝试原收手时序和延后收手 0.45 秒的初始方案。属于局部接触搜索，未穷举所有翻身/支撑顺序。

只截取从躺姿准备到站立的区间：004 原时间 16.5–22 秒，005 原时间 13–21 秒。原 `data/motions/lie_f1` 文件没有被覆盖。

## 工具

- `src/blinkmimic/lie_dynamics.py`：四元数轨迹差分、接触逆动力学、浮动基座残差、关节/电机映射和限幅前向跟踪诊断。
- `tools/optimize_lie_reference.py`：支撑初值、保守/自由边界、稀疏非线性轨迹搜索、独立候选导出。
- `tools/report_lie_reference.py`：重新读取导出的 NPZ 做密采样验证，生成中文报告、曲线与参考预览。
- `tests/test_lie_dynamics.py`：防止四元数符号/旋转分支跳变、差分抖动漏检、基座外力被遗漏、时长掩盖积分力矩，以及错误电机映射或超速制动处理。

```bash
.venv/bin/python tools/optimize_lie_reference.py --clip lie_004_FBX --route conservative --iterations 45
.venv/bin/python tools/optimize_lie_reference.py --clip lie_004_FBX --route free --delay 0.45 --iterations 45
# 不延后收手的另一初值；独立保存，避免覆盖先前实验。
.venv/bin/python tools/optimize_lie_reference.py --clip lie_004_FBX --route free --delay 0 --iterations 35 --root results/lie_reference_optimization_20261105/wide_no_delay
# 对 lie_005_FBX 重复以上实验。
.venv/bin/python tools/report_lie_reference.py
.venv/bin/python -m unittest discover -s tests -p test_lie_dynamics.py
```

## 如何理解结果

`reference.npz` 是格式兼容的候选参考；`metadata_json` 中包含明确验收状态。**`candidate_not_dynamically_validated` 表示尚未证明可执行或省力，不能当作已验证的新训练参考。** 因此未通过的候选只保留在 `results`，不加入正式动作数据集。

逆动力学保留六维未驱动基座力/力矩；基座残差很大时，关节力矩再低也不能证明机器人能沿该轨迹运动。原参考已有穿透，因此本实验不会把原始逆动力学数值当作实机力矩，或把穿透修正造成的力矩下降宣传为真实省力比例。

前向诊断使用力矩前馈加关节 PD，并通过连杆映射执行电机侧力矩/速度限制，没有浮动基座执行器。它不是已训练的 BlinkMimic 策略，也不是生产电机 PD。跟踪失败说明该诊断控制器没有完成动作；它不能单独证明其他控制器也无法起身。

曲线分别展示关节侧与电机侧力矩。腰部两个电机耦合驱动 pitch/roll，电机列不是独立的 pitch/roll 关节力矩。RMS、峰值和力矩平方时间积分分开报告；积分量不是电能。
