# F1 坐下参考动作与椅子碰撞模型

通过 `scripts/train.sh` 启动时，第一个参数是任务目录；每次启动会自动创建北京时间子目录
`YYYYmmdd_HHMMSS`，例如 `logs/f1_mixed_solid_chair/20261105_233000/last.pt`。
同秒重名会追加 `_1`、`_2` 等后缀。`args.json`、训练日志和 checkpoint 全部保存在该子目录，
启动时打印实际路径。`--resume` 从指定 checkpoint 读取，输出也写到新的时间目录。
下文旧模型路径仍用于已有文件；新模型回放需在 `--ckpt` 中加入实际时间子目录。
这个自动分目录行为属于 `scripts/train.sh`；直接运行 `python -m blinkmimic.train` 的
`--log_dir` 仍表示确切输出目录，应自行使用独立目录。

`f1_25dof_linkage` 从 `--motion_dir` 中自动加载 `chairs.json`。文件按 NPZ 文件名（不含扩展名）映射，只有需要椅子的动作填写配置；未列出的动作按无椅子场景运行。没有此文件的任务保持原有无椅子场景。标定配置的仓库副本是 `configs/sit_f1_chairs.json`；数据目录不纳入 Git，迁移数据时应一并复制配置：

```bash
cp configs/sit_f1_chairs.json data/motions/sit_f1/chairs.json
PYTHON=.venv/bin/python OMP_NUM_THREADS=4 bash scripts/train.sh \
  logs/f1_sit --robot f1_25dof_linkage --motion_dir data/motions/sit_f1 \
  --num_envs 4096 --seed 42
```

物理步长 5 ms，策略周期 20 ms。新训练默认使用实体椅子，并开启下述脚踝撞椅惩罚。

## 坐面配置

新训练默认 `--chair_geometry solid`：椅子是固定的 mocap 实体碰撞盒，水平尺寸为 **0.28 × 0.28 m**，从地面 `z=0` 延伸到座面上表面。中心高度为椅高的一半，完整厚度等于椅高；椅高随机化时同步改变碰撞体及可见几何尺寸。没有椅背。旧版薄座面模式 `--chair_geometry seat` 的厚度仍为 **0.04 m**。它提供不随机器人移动的支撑面，不模拟椅子质量、倾倒和滑动。每个并行环境各有一个。XY 是参考动作坐标系中坐面中心，Z 是坐面上表面高度，yaw 以度计。

| 动作 | 中心 X (m) | 中心 Y (m) | 上表面 Z (m) | yaw (°) |
|---|---:|---:|---:|---:|
| sit_002_FBX | 0.227365 | -0.239458 | 0.4585 | -4.9 |
| sit_005_FBX | -0.699961 | -0.734208 | 0.4675 | -1.6 |
| sit_006_FBX | -0.566719 | -0.500502 | 0.5955 | -4.3 |
| sit_007_FBX | -0.586780 | -0.491373 | 0.6095 | -3.8 |

所有片段共用水平尺寸和几何模式；实体盒高度随各片段椅高变化。`support_interval_s` 仅用于预览统计，不影响训练。坐面摩擦系数为 1，margin 为 0，以兼容当前 MuJoCo-Warp 的多点碰撞检测。

每次重置按起始帧所属片段选择坐面姿态，加上环境原点后写入仿真；episode 内保持固定。默认不随机化坐面；可用下述命令启用高度随机化。根部位于坐面 XY 半尺寸向外扩展 0.45 m、且根部高度低于坐面上方 0.55 m 时，关闭根部位置/姿态和关节位置的重置噪声，保留速度噪声、执行器随机化和关节可达域投影。这个保守区域避免已标定姿态被初始噪声推入坐面；它不是通用在线碰撞投影器。新增或修改动作后必须重新标定验证。

世界模型和 Critic 获得 8 维坐面信息：上表面位置、朝向 cos/sin、尺寸。回放缓冲区保存世界坐标；每次模型调用都根据当前或预测根部转换为局部相对坐标，镜像增强同步镜像坐面。Policy 仍为原有 87 维观测，适用于这组固定动作与固定坐面；没有新增可应对任意椅子布局的感知输入。

`args.json` 和检查点保存坐面配置。恢复训练时要求一致；评估、ONNX 元数据、原生 MuJoCo 回放及评估轨迹渲染均使用保存的配置，修改旁边的 `chairs.json` 不会改变已导出模型的场景。切换到保存映射之外的参考动作时不启用椅子，也不能指定回放椅高或距离。

## 实体椅子与脚踝撞椅惩罚（当前默认）

新训练在有椅子时默认 `--chair_geometry solid --ankle_chair_weight 0.5`，无椅子任务默认权重为零。仅坐姿片段启用椅子；其余片段的椅子停放于地下且不产生此惩罚。参考 NPZ 和原标定 `chairs.json` 不改写，几何模式随训练配置保存。实体模式的 8 维椅子上下文中，厚度分量是实际完整高度；Policy 仍为 87 维。

碰撞检测范围为左右 `ankle_pitch_link` 和 `ankle_roll_link` 的碰撞几何与椅子之间的实际求解器接触力，力的模长超过 **1 N** 计为碰撞。地面接触、膝部或骨盆接触不计入本项。每个策略周期内检查全部四个物理步，每侧最多计一次；即使后续物理步脱离接触，该周期仍保留碰撞计数。

```text
r_ankle_chair = -0.02 * ankle_chair_weight * 碰撞侧数
```

默认权重 `0.5`：单侧为 **−0.01/策略步**，双侧为 **−0.02/策略步**。设 `--ankle_chair_weight 0` 可关闭。真实计数存入回放缓存，世界模型增加可微的转移代价预测头用于策略训练；日志 `ankle_chair_count` 是真实计数均值，`ankle_chair_mse` 是预测误差。预测头不是精确接触求解器，需要结合真实碰撞统计判断训练效果。

保留现有坐姿椅高、距离随机化的训练命令：

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_mixed_solid_chair \
  --robot f1_25dof_linkage --motion_dir data/motions/seed_f1_npz \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --chair_geometry solid --ankle_chair_weight 0.5 \
  --chair_height_range 0.45 0.62 --chair_distance_range 0.10 0.30
```

请使用新日志目录；旧薄座面检查点不能直接 `--resume` 到改变了几何和奖励的配置。需要旧训练配方时显式设置 `--chair_geometry seat --ankle_chair_weight 0 --seat_slide_weight 0`，恢复训练还须匹配保存的其他参数。

## 关闭随机推扰的新训练任务

在实体椅子、椅高/距离随机化和脚踝撞椅惩罚的配方基础上，使用
`--disable_pushes` 关闭每隔 1～3 秒施加的根部线速度/角速度扰动。质量、关节摩擦、零位偏差、执行器延迟、观测噪声和其他随机化保持不变；Policy 观测维度及奖励权重不变。该选项会写入 `args.json`、检查点的 `domain_randomization.push_interval_s=null`，恢复训练时必须保持一致。

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_mixed_solid_chair_no_push \\
  --robot f1_25dof_linkage --motion_dir data/motions/seed_f1_npz \\
  --num_envs 2048 --seed 42 --iterations 6000 \\
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \\
  --chair_geometry solid --ankle_chair_weight 0.5 \\
  --chair_height_range 0.45 0.62 --chair_distance_range 0.10 0.30 \\
  --disable_pushes
```

这是独立训练任务，不能从启用推扰的检查点直接 `--resume`。评估和原生回放本来就不会施加训练期随机推扰，因此不需要额外回放参数。

旧模型回放默认保留保存的薄座面，避免悄悄改变训练场景。可临时指定实体椅子进行对照（不会改写检查点，也不会让旧策略自动学会避碰）：

```bash
.venv/bin/python tools/sim2sim.py \
  --ckpt logs/f1_mixed_chair_rand/last.pt \
  --motion data/motions/seed_f1_npz/sit_002_FBX.npz \
  --chair_geometry solid --chair_height 0.55 --chair_distance 0.20
```

2026-11-05 实体模型验证：原生/GPU 几何尺寸及底部贴地、CUDA Graph 部分重置、真实接触力筛选与跨物理步去重、预测头梯度及无椅子屏蔽均已测试；当前四段坐姿原参考在标称椅子位置的完整扫描未发现椅子穿透。全目录在 32 环境、小网络下完成 8 轮训练及评估，包含采集/模型/策略 CUDA Graph，日志在 `logs/f1_solid_chair_smoke_20261105`。旧模型回放保持薄座面，显式实体覆盖及四段坐姿指定高度/距离回放均通过。这些是功能验证，不代表正式训练收敛，也未验证 2048 环境显存峰值。下文早期验证数字对应当时的薄座面实现。

## 混合训练：坐姿有椅子，其他动作无椅子

`data/motions/seed_f1_npz` 当前含 27 段参考；目录现有 `chairs.json` 只配置
`sit_002_FBX`、`sit_005_FBX`、`sit_006_FBX`、`sit_007_FBX`。
该混合目录的四段椅面现统一为 **0.40 × 0.40 m**（`seat_depth`、`seat_width`），新训练自动读取。
已有 checkpoint 和已启动的训练仍使用各自保存的尺寸。
固定阶段直接使用该目录现有标定参数，不复制上面旧标定表覆盖它。

固定椅子的正式训练命令：

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_mixed_fixed \
  --robot f1_25dof_linkage --motion_dir data/motions/seed_f1_npz \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500
```

仅对上述 4 段坐姿动作开启椅高与距离随机化：

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_mixed_chair_rand \
  --robot f1_25dof_linkage --motion_dir data/motions/seed_f1_npz \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --chair_height_range 0.45 0.62 --chair_distance_range 0.10 0.30
```

这是两个独立训练配置；切换随机化范围需要新训练，不能对固定椅子的检查点直接使用
`--resume`。上面的 batch 和 buffer 是降低显存占用的设置，不是混合动作训练的硬性要求。

环境保留相同模型结构：无椅子片段把坐面停放在地下 5 m，世界模型和 Critic 的
8 维椅子上下文全部为零；有椅子片段在 reset 时恢复对应坐面。普通片段仍保留原有
重置帧与姿态噪声；随机椅子碰撞检查及安全首帧回退仅作用于有椅子的片段。
坐姿片段的整个 episode 使用固定的采样椅子，不在坐下/起身中途突然移动。
Policy 仍为 87 维，未增加椅子观测。

加载器兼容目录中的两种现有 NPZ：显式 `root_pos/root_quat` 格式，以及具名
`body_pos_w/body_quat_w` 格式。后者按 `body_names` 中的 `pelvis` 读取根部状态，
按 MuJoCo 的 wxyz 四元数约定处理，并按关节名称重排；速度沿用训练库的有限差分计算。
不改写参考文件，也不优化或重定向动作。

2026-11-05 验证：34 项相关测试通过；固定与随机化两种配置分别在 32 环境、
小网络下训练 8 轮，采集/世界模型/策略 CUDA Graph 均执行，两个检查点各 176 个
张量全部有限。全目录评估确认 4 段有椅子、23 段坐面停放于地下；7 段原生回放
覆盖坐姿、站立、行走及躺姿，ONNX/PyTorch 最大动作差约 `5.96e-8`。
17 段 body-state 格式动作的首/中/末帧具名刚体正运动学位置与源文件完全一致。
参考 NPZ 与 `chairs.json` 的文件校验和未改变。
训练日志为 `logs/f1_mixed_fixed_smoke_20261105` 和
`logs/f1_mixed_chair_rand_smoke_20261105`，后者包含 `validation.json`。
这些验证覆盖执行链路，尚未验证 2048 环境的显存峰值或正式训练收敛；8 轮小模型
在评估中未完成动作，不能用作已训练策略。

## 椅高随机化（参考动作和 Policy 观测保持不变）

```bash
PYTHON=.venv/bin/python OMP_NUM_THREADS=4 bash scripts/train.sh \
  logs/f1_sit_height_rand \
  --robot f1_25dof_linkage --motion_dir data/motions/sit_f1 \
  --num_envs 2048 --seed 42 --chair_height_range 0.45 0.62
```

有椅子的片段在每次 reset 时独立从 **U(0.45, 0.62) m** 采样坐面上表面高度，episode 内固定。所有配置了椅子的片段使用相同范围，XY、yaw、水平尺寸仍按原 `chairs.json`，实体厚度同步随椅高变化。此随机化不额外修改参考轨迹、奖励或 Policy 的 87 维观测，也不向 Policy 添加椅高。世界模型和 Critic 的现有坐面上下文记录实际采样高度，维度保持不变。`pi_batch`、`wm_batch` 可保持配方默认值。

为避免坐姿初始化时被高椅子穿透，启动时用碰撞几何的包围球、关节限位和连杆投影后的参考姿态，预计算每帧可能与坐面相交的高度区间。reset 若命中该区间，保留采样高度，回退到**同一片段已检查安全的首帧**，并同步重置帧/bin 统计；不反复抽高度，因此不会截断指定的均匀高度分布。这是保守判定，可能把实际可行的帧也回退。若某片段首帧无法覆盖配置范围，将明确报错。

高度随机化开启时，仅对有椅子的片段关闭 reset 的根部位置/姿态和关节位置噪声以维持该安全检查的前提；速度、关节摩擦、推扰、质量、零位偏差、指令延迟和观测噪声保持原配置。此检查仅保证重置时的碰撞间隙：较高坐面仍可能与后续固定参考动作冲突，较低坐面可能使参考坐姿悬空。这是用户选择的“固定参考 + 高度扰动”训练，不是按椅高重定向动作，不能保证所有高度都能精确跟踪。

范围作为每段配置的 `seat_height_range` 保存到 `args.json` 和检查点；原来的 `seat_height` 保留为标称高度。默认评估及原生 `play` 使用标称高度，鲁棒性评估 `--dr_from self` 会随机椅高。评估录制保存每个环境实际坐面姿态，渲染使用该姿态。更换椅高范围需启动新的日志目录；旧固定椅高检查点不能直接通过 `--resume` 恢复为此配置。

## 椅子距离随机化（可与椅高一起使用）

```bash
PYTHON=.venv/bin/python OMP_NUM_THREADS=4 bash scripts/train.sh \
  logs/f1_sit_height_distance_rand \
  --robot f1_25dof_linkage --motion_dir data/motions/sit_f1 \
  --num_envs 2048 --seed 42 \
  --chair_height_range 0.45 0.62 \
  --chair_distance_range 0.10 0.30
```

每次 reset 独立均匀采样 **10～30 cm** 的目标间距，与椅高独立采样。距离定义为：该片段**站立首帧经关节限位和连杆投影后，整个椅子碰撞表面到左右腿碰撞表面的最小三维距离**，不是坐面中心到腿的距离。按照采样椅高，沿椅子自身朝向前后移动以匹配间距；横向位置、yaw、尺寸保持原配置。episode 内椅子固定，坐下后不会追随腿移动。

启动时用原生 MuJoCo 几何距离标定高度/距离查找表，reset 使用 GPU 插值；启动时检查网格中点及边界中点，检查到的误差须小于 1 mm。可只传 `--chair_distance_range`，此时保留各片段标称椅高。

重置碰撞检查使用实际采样的 XY 和高度；不安全的起始帧回退到同片段首帧，保留已采样的高度和距离。首帧需通过整个随机化范围的保守碰撞检查，否则启动报错。与高度随机化一样，关闭重置位置/姿态噪声，保留速度及其他域随机化。参考动作、奖励和 Policy 的 87 维观测保持不变，世界模型与 Critic 的现有上下文记录实际椅子位置。椅子移动后可能与原参考坐姿不吻合，重置检查不保证后续轨迹可精确跟踪。

范围保存为 `seat_distance_range`，标称 `seat_center_xy` 保留。默认评估和原生 play 使用标称位置；评估 `--dr_from self` 同时启用保存的高度和距离随机化，录制保存实际坐面姿态供渲染。请使用新的日志目录，旧配置的检查点不能直接 `--resume` 到此配置。`pi_batch`、`wm_batch` 无需随此项随机化修改。

距离随机化集成验证：完整套件 78 项，77 项通过、1 项跳过；包含 6 项距离专项测试，覆盖原生几何距离、实际 reset 碰撞、部分环境重置、CUDA Graph、仅随机距离、固定距离及标称评估。四段动作联合范围的标定检查最大误差为 0.755 mm。`logs/sit_chair_distance_smoke_20261104` 完成 8 环境、8 迭代训练，采集/模型/策略 CUDA Graph 均执行，检查点 155 个张量全部有限；这仅验证训练代码路径，不代表策略已学会坐下。

## 椅子厚度连续随机化

在 `--chair_geometry solid` 基础上添加 `--chair_thickness_min 0.02`，仅对配置了椅子的
坐姿片段，在每次 reset 时采样 **厚度 ~ U(0.02 m, 当前采样椅高)**。
先采样上表面高度，再按该高度采样厚度；厚度不是 `solid/seat` 二选一，也不与椅高独立。
椅子底部高度为 `椅高 − 厚度`，中心高度为 `椅高 − 厚度/2`，episode 内全部固定。
厚度等于椅高是落地实体，厚度 0.02 m 是 2 cm 薄座面；连续采样不会给端点额外概率。

现有混合训练（0.4 × 0.4 m 椅面、关闭推扰）的命令：

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_mixed_chair_thickness_rand \
  --robot f1_25dof_linkage --motion_dir data/motions/seed_f1_npz \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --chair_geometry solid --chair_thickness_min 0.02 \
  --chair_height_range 0.45 0.62 --chair_distance_range 0.10 0.30 \
  --ankle_chair_weight 0.5 --disable_pushes
```

距离仍按站立首帧实际椅子几何到最近腿部的碰撞表面间距定义。启动时使用原生 MuJoCo
建立高度/厚度比例/距离的三维查找表，对厚度轴细化，并独立检查网格节点、边和中点的
插值误差不超过 1 mm。启动标定比固定厚度更慢。首次重置姿态按参数单元的包围盒检查；
不安全的随机起始帧回退到同片段安全首帧，保留已采样的椅子参数。没有距离随机化时使用
落地实体包围全部厚度进行保守重置检查，可能将更多帧回退到首帧。

Policy 仍为 87 维；世界模型和 Critic 的现有 8 维椅子上下文记录实际厚度。
配置保存为每段椅子的 `seat_thickness_min`，原参考动作不变。默认评估/回放使用标称实体
几何，`evaluate --dr_from self` 才随机厚度；录制保存实际半尺寸，渲染按录制尺寸重建。
切换到此配置应新建训练，不能直接 `--resume` 固定厚度模型。

回放可以单独指定厚度（单位 m），并同时指定椅高和距离，例如：

```bash
.venv/bin/python tools/sim2sim.py \
  --ckpt logs/f1_mixed_chair_thickness_rand/实际时间目录/last.pt \
  --motion data/motions/seed_f1_npz/sit_002_FBX.npz \
  --chair_height 0.55 --chair_thickness 0.02 --chair_distance 0.20
```

`--chair_thickness` 必须为正且不超过当前椅高，只改变本次回放，不修改保存配置；省略则
使用保存的标称几何。`--chair_geometry` 仍只接受 `solid` 或 `seat`，不接受数值 `0.02`。

验证记录：37 项相关测试通过；全目录 32 环境、小网络训练 8 轮，采集/世界模型/策略
CUDA Graph 均执行，checkpoint 的 200 个张量均有限。随机评估及录制验证 4 段坐姿的
实际厚度和尺寸、23 段无椅子场景，薄座面与标称实体回放、录制渲染均通过。
结果保存在 `logs/f1_chair_thickness_smoke/20261105_233920/validation.json`。
这些验证覆盖功能链路，不代表正式训练收敛，也未验证 2048 环境的显存峰值。

## 踝部与腰部电机力矩惩罚

在低显存训练命令中添加 `--motor_torque_weight 0.1`：

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_sit_motor_torque \
  --robot f1_25dof_linkage --motion_dir data/motions/sit_f1 \
  --num_envs 2048 --seed 42 \
  --chair_height_range 0.45 0.62 --chair_distance_range 0.10 0.30 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --motor_torque_weight 0.1
```

这一项针对**左右 ankle pitch 的两个电机，以及控制 waist pitch/roll 的两个腰部电机**；腰部 pitch/roll 是耦合关节，并非分别对应一个电机。使用电机侧限幅、超速保护后的实际输出 `motor_applied`，不使用变换后的关节力矩，也不惩罚其他电机。各电机按照保存的执行器配置中的自身力矩上限归一化。

设策略周期内四个物理步的电机输出为 `tau[s,m]`、电机上限为 `limit[m]`：

```text
motor_effort = mean_s(mean_m((tau[s,m] / limit[m]) ** 2))
r_motor = -0.02 * motor_torque_weight * motor_effort
```

四个电机、四个物理步均等权；正负力矩同样受罚，先平方再平均，不会因正负抵消而减小代价。归一化代价在 0～1 之间。权重 `0.1` 时，每策略步新增惩罚范围为 `[-0.002, 0]`；可适度增大权重加强约束，设为 `0` 关闭。CLI 默认 `0`，旧训练命令保持原目标。这是力矩平方惩罚，不是功率/能耗惩罚。

该仓库在世界模型中优化策略，因此只修改仿真奖励不会让策略有效利用此项。真实采集把整个策略周期的测量代价存入回放缓存；启用时，世界模型增加一个 128×128 的小预测头，以真实代价监督训练。想象轨迹使用“转移前状态、当前动作、上一动作和域参数”预测该周期代价，并让梯度传回策略。想象中的代价是学习得到的近似，包含执行器延迟等效应的统计预测，不是重放真实控制器；应结合预测误差与真实力矩指标评估效果。

日志新增 `motor_effort`（真实归一化代价均值）和 `motor_effort_mse`（最近一次模型更新在有效样本上的预测均方误差）。奖励权重随检查点保存，评估使用保存的权重。Policy 观测仍为 87 维，ONNX 回放不需要预测头；执行器控制逻辑和参考动作不变。

请用新日志目录启动；旧检查点缺少力矩代价预测头，不能直接用 `--resume` 切换至此目标。同一目标恢复时需要保留相同的 `--motor_torque_weight`。

## 回放时指定椅子高度

```bash
.venv/bin/python tools/sim2sim.py \
  --ckpt logs/f1_sit_height_rand/last.pt \
  --motion data/motions/sit_f1/sit_002_FBX.npz \
  --chair_height 0.55
```

`--chair_height` 单位为 m，表示**坐面上表面离地高度**。将 `0.55` 换成需要的高度即可；训练范围为 0.45～0.62 m。该参数只覆盖当前回放，XY、yaw、水平尺寸仍来自该动作的保存配置；实体模式同步调整厚度以保持底部贴地，薄座面模式保持原厚度，参考动作与策略观测保持原样。手动重置也保留指定椅高，不改写检查点或导出配置；省略参数则使用标称高度。

已导出后可省去重复导出，并同时切换动作与高度：

```bash
.venv/bin/python tools/sim2sim.py \
  --bundle logs/f1_sit_height_rand/exported/last \
  --motion data/motions/sit_f1/sit_006_FBX.npz \
  --chair_height 0.60
```

此参数不能与 `--export_only` 同用。输入须为有限值；实体模式要求高度为正，薄座面模式要求高度大于座面厚度；没有椅子的场景会明确报错。

## 回放时指定椅子距离

```bash
.venv/bin/python tools/sim2sim.py \
  --ckpt logs/f1_sit_height_distance_rand_lowmem/last.pt \
  --motion data/motions/sit_f1/sit_002_FBX.npz \
  --chair_height 0.55 --chair_distance 0.20
```

`--chair_distance` 单位为 m；`0.20` 表示站立首帧经过关节限位/连杆投影后，坐面到最近腿部碰撞表面的三维间距为 **20 cm**。它与训练随机化使用相同距离定义。先设置椅高，再沿椅子自身朝向精确求解前后位置；yaw、横向位置和尺寸保持不变。椅子在步进、参考循环及手动重置后都保持该位置，不会随腿移动。

可单独设置距离，此时使用该片段标称高度；也可与 `--bundle` 和 `--motion` 一起使用。省略距离参数仍使用原标定 XY，不会自动采样训练范围。仅在内存中覆盖回放场景，不改写检查点、导出文件、参考轨迹或策略观测。距离必须为有限正数；指定高度/横向位置下无法达到目标距离时明确报错。此参数不能与 `--export_only` 同用。

## 预览与标定验证

```bash
OMP_NUM_THREADS=4 MUJOCO_GL=egl .venv/bin/python tools/preview_sit_chairs.py \
  --motion_dir data/motions/sit_f1 --out results/sit_chairs_preview
```

添加 `--scan_only` 可仅检查碰撞。工具检查所有 **4119 帧（50 Hz）**，再以 25 fps 输出四段视频及 `overview.mp4`。左侧为外观网格，右侧为实际碰撞几何；底部显示椅子穿透量、接触几何名称和骨盆到坐面的最短距离。`*_contacts.json` 包含逐帧结果，`collision_report.json` 包含汇总和完整坐面配置。参考帧和经过关节限位/连杆可达域投影的重置帧分别检查；任何椅子穿透超过 2 mm 会中止录制。

本次完整参考和投影后参考均未检测到椅子穿透；没有接触被强行施加。四段坐姿统计区间中，骨盆距坐面不超过 3 mm 的帧占比分别为 **93.9%、79.6%、98.9%、87.8%**。区间最大间隙分别约 **11.9、23.9、4.9、17.6 mm**，包含姿态摆动和过渡；固定坐面无法逐帧贴合有高度变化的参考动作。

这些是 `mj_forward` 的运动学预览，不施加策略动作或积分动力学。零穿透不表示机器人已经学会稳定坐下，也不表示参考中不存在自碰撞或地面穿透；本报告的检查对象是机器人与坐面。实际训练时由重力和接触求解器建立支撑。

## 本次集成验证

- 椅子专项测试 9 项通过：片段映射、相对坐标及梯度、镜像、部分环境重置、CUDA Graph 重置、240 个随机重置姿态的椅子碰撞检查、F1 轨迹渲染模型编译等。
- 完整测试套件运行 61 项，跳过 1 项，无失败；之后新增的渲染回归测试也通过。
- `logs/sit_chairs_smoke_20261104`：8 环境、8 迭代，开启镜像、编译、世界模型/策略更新及采集/重置 CUDA Graph，模型参数均为有限值。该小模型仅验证代码路径，四段动作评估都失败，未进行正式训练。
- 导出 ONNX 并与 PyTorch 输出比对通过；原生回放 10 步无执行器故障。四个参考动作分别验证了切换后的坐面位置、步进时固定不动、手动 reset 后恢复配置；评估轨迹带坐面渲染通过。

## 臀部座面滑动惩罚

F1 有椅子的新训练默认启用 `--seat_slide_weight 0.5`，用 `--seat_slide_weight 0` 关闭。检测 `pelvis_collision_00/01` 两个臀部球形碰撞体与椅子**上表面**的实际支撑接触：法向力大于 1 N、座面朝向法线与接触法线夹角小于约 18.2°，接触点在椅子中心上方。椅子侧面、底面、无接触和无椅子片段均不计入。“坐下后”以臀部承重接触判定，没有额外的坐稳计时器；起身离座后自动停止。

每个 5 ms 物理子步，计算接触点相对椅子的水平切向速度（包含骨盆转动在接触点产生的速度），按各接触点法向力加权，得到 `u = Σ(F_n * |v_t|²) / ΣF_n`。仅有竖直速度不扣分。采用有界滑动代价，避免罕见速度尖峰主导世界模型训练：

```
c_substep = 1 - exp(-u / 0.1²)   # 无有效接触时为 0
seat_slide_cost = 四个物理子步 c_substep 的平均值
r_seat_slide = -0.02 * seat_slide_weight * seat_slide_cost
```

默认权重下，整段策略周期持续以 0.1 m/s 滑动约扣 0.00632；每个策略步上限为 0.01。多个臀部碰撞点不会重复累加惩罚。椅高、距离、厚度随机化均采用当前实际椅子几何。

真实代价写入回放缓存，新增可微的世界模型代价预测头参与策略优化。Policy 观测保持不变。日志新增 `seat_slide_cost`（所有环境的真实平均代价）和 `seat_slide_mse`（预测误差）。评估从检查点恢复权重；旧检查点缺省为 0。新增目标需要新训练，不能将原先不含该目标的 `last.pt` 直接 `--resume` 到权重 0.5；恢复旧目标须显式设 0。

沿用厚度随机化混合训练，使用新任务目录：

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_mixed_chair_seat_slide \
  --robot f1_25dof_linkage --motion_dir data/motions/seed_f1_npz \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --chair_geometry solid --chair_thickness_min 0.02 \
  --chair_height_range 0.45 0.62 --chair_distance_range 0.10 0.30 \
  --ankle_chair_weight 0.5 --seat_slide_weight 0.5
```


## 连杆任务的数值失稳隔离

`f1_25dof_linkage` 在每个 5 ms 物理步后检查仿真状态。检查限值见
`src/blinkmimic/physics_guard.py`：位置、速度、加速度及 warmstart 必须有限；
广义速度绝对值不得超过 100（平移 m/s、转动 rad/s），广义位置绝对值不得超过
1000，加速度绝对值不得超过 1e6。这些是异常仿真状态的判据，不是执行器输出限幅。

若发生异常，该环境恢复到上一个有效物理步的姿态，清除速度、加速度和求解器
warmstart，剩余子步停止施加执行器力矩，并在本策略步末按失败终止、重置。
其他环境继续运行。被修复的状态不是真实动力学样本，所以该次转移通过 `valid`
标记排除出世界模型损失、接触代价预测损失及世界模型归一化统计；跨终止的后续
预测也被截断。正常子步的状态和力矩映射保持原样，未恢复 `max_transmission_gain=10`
限制，也未给虚拟关节力矩增加限幅。

新日志的 `physics_failure_rate` 是该日志区间采集转移中被隔离的比例。
`args.json` 和检查点保存 `physics_guard` 限值。此机制阻断异常状态造成的训练污染与
后续碰撞求解溢出，**不会消除连杆自身的奇异位形**；部署仍需要处理不可解反馈。
故障后世界模型已经失稳的检查点不适合作为恢复训练起点，建议新目录重新训练。
