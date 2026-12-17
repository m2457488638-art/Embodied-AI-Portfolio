<a id="top"></a>

# Embodied AI & Robot Learning

**孟亚坤 · 具身智能算法实习 · 机器人操作 / 运动控制 / 模仿学习**

**Robot Manipulation · Whole-Body Control · Imitation Learning · 3D Diffusion Policy · Reinforcement Learning**

围绕机器人操作与运动控制开展算法研究及工程实践，关注视觉与三维点云条件下的动作策略学习、扩散策略加速、强化学习运动控制，以及真实机器人上的数据采集、训练与部署。

本作品集集中展示六个项目：G1 双臂视觉操作与 Isaac Lab 仿真、Unitree G1 双臂模仿学习、Unitree G1 全身运动控制与乒乓球对打、SSDP3 单步三维扩散策略、轮式机器人搭建与 SO-101 主从臂遥操作，以及 Go2 搭载机械臂的强化学习运动控制。

**项目导航：** [01 / G1 双臂视觉操作与 Isaac Lab 仿真](#isaac-sim) · [02 / G1 真机模仿学习](#g1) · [03 / G1 全身控制与乒乓球](#g1-whole-body) · [04 / SSDP3](#ssdp3) · [05 / 轮式机器人 + SO-101](#wheeled-so101) · [06 / Go2 + 机械臂 PPO](#go2-ppo) · [技术技能](#skills) · [联系](#contact)

**展示内容：** G1 仿真视觉抓放与桌面场景搭建、G1 真机遥操作与 ACT 自主执行、G1 全身控制与乒乓球对打演示、SSDP3 算法结构与实验结果、轮式机器人与 SO-101 主从遥操作平台，以及 Go2 强化学习仿真行走。

## Projects at a Glance

| 项目 | 研究与工程问题 | 展示重点 |
| --- | --- | --- |
| **G1 双臂视觉操作与 Isaac Lab 仿真** | 如何让 G1 根据自然语言指令抓取方块并放入指定区域 | 多视角 RGB-D 定位、分阶段视觉检查、物理验收 |
| **Unitree G1 双臂模仿学习** | 如何将遥操作示范转化为可在机器人上执行的操作策略 | 三视角数据、ACT / DP / DP3、DDS 部署 |
| **Unitree G1 全身运动控制** | 如何实现全身运动控制与人机乒乓球对打 | 运动控制算法研究、全身控制、乒乓球演示 |
| **SSDP3 单步三维扩散策略** | 如何减少三维扩散策略的去噪调用次数与预测耗时 | 点云表征、Conditional Mamba U-Net、一致性蒸馏 |
| **轮式机器人 + SO-101 主从臂遥操作** | 如何搭建轮式操作平台并采集机械臂示范数据 | 平台搭建、主从臂遥操作、数据采集、策略训练 |
| **Go2 + 机械臂强化学习运动控制** | 如何在机械臂保持固定姿态时训练四足行走策略 | PPO、稳定行走、给定路径跟踪、仿真验证 |

## Research Interests

- Robot Learning & Manipulation
- Humanoid Whole-Body Control
- Leader–Follower Teleoperation
- Imitation Learning：ACT / Diffusion Policy / DP3
- 3D Point Cloud Representation Learning
- Diffusion Policy Acceleration
- Reinforcement Learning & Quadruped Locomotion
- Sim-to-Real & Robot Deployment

---

<a id="isaac-sim"></a>

## 01 / 基于多模态大模型的 G1 双臂视觉操作与 Isaac Lab 仿真

**多模态大模型负责理解指令、观察场景，并在每个动作结束后决定下一步。** 以“把红色方块放进黄色方框”为例，模型通过 Codex Skill 调用仿真工具，结合最新画面判断能否继续执行。

1. **看图定位**。模型查看头部和双腕相机图像，在能看见红块的视角中选取像素点，并从头部图像识别黄色目标框。
2. **分步决策**。模型先检查夹爪是否对准，再决定是否抓取。抬升后复核方块是否仍在指间，搬运后检查落点是否空闲。画面无法确认或物理检查失败时停止推进。

Python 程序结合 RGB-D 数据计算三维位置，通过逆运动学控制 G1 手臂和 Dex1 夹爪，并根据仿真状态检查抬升高度、放置误差和方块是否完整入框。

### G1 / Dex1 视觉抓放

[**GitHub 开源仓库**](https://github.com/m2457488638-art/G1-Agent-Skills) · [**观看演示视频（1 分 10 秒）**](https://github.com/m2457488638-art/G1-Agent-Skills/blob/main/assets/g1-demo.mp4)

[![G1 在 Isaac Lab 中抓取红色方块并移向黄色方框，点击观看演示](https://raw.githubusercontent.com/m2457488638-art/G1-Agent-Skills/main/assets/preview.jpg)](https://github.com/m2457488638-art/G1-Agent-Skills/blob/main/assets/g1-demo.mp4)

一次右手抓放仿真中，红块抬升 8.52 cm，放置误差为 3.11 mm。撤手后，程序根据方块的位置和朝向确认其完整落在黄色方框内。

![G1 松开夹爪后，红色方块停在黄色方框内](assets/g1-redblock-finish.jpg)

*演示视频第 68 秒，G1 已撤开夹爪，红色方块留在黄框内。*

### Isaac Sim 桌面场景搭建与验证

**时间：** 2026.06–2026.08  
**技术栈：** NVIDIA Isaac Sim · Python · Robot Simulation

使用 Isaac Sim 搭建机器人桌面操作环境，开展场景配置、物体运动及任务判定逻辑验证。

- 配置固定底座 Unitree G1 / Dex1 模型。
- 搭建包含工作台、刚体物品和目标料格的桌面分拣场景。
- 实现物体位姿随机重置及稳定入箱判定。
- 搭建手柄触发的小车动作块，通过差速控制器驱动左右轮，并验证运动响应。

**验证范围：** 场景搭建、物体随机重置、稳定入箱判定，以及手柄触发的小车运动响应。

[返回顶部](#top)

---

<a id="g1"></a>

## 02 / Unitree G1 双臂模仿学习与真机部署

**时间：** 2026.09–2026.10  
**技术栈：** Unitree G1 / Dex1 · XR Teleoperate · LeRobot · PyTorch · ACT · Diffusion Policy · DP3 · DDS

围绕 Unitree G1 双臂机器人，搭建从遥操作示范采集、数据预处理、策略训练到真机部署的实验流程，探索视觉条件下的抓取、搬运、放置及物体传递。

### Demo Preview

| 遥操作与数据采集 | ACT 策略自主执行 |
| --- | --- |
| [<img src="assets/g1-teleoperation.jpg" height="220" alt="G1 遥操作与示范采集视频封面">](assets/g1-teleoperation.mp4) | [<img src="assets/g1-policy-demo.jpg" height="220" alt="G1 ACT 策略自主执行视频封面">](assets/g1-policy-demo.mp4) |
| [观看遥操作视频 · 11.73 秒](assets/g1-teleoperation.mp4) | [观看 ACT 自主执行视频 · 8.38 秒](assets/g1-policy-demo.mp4) |
| 展示操作者控制机器人、采集示范的片段 | 展示 ACT 模仿学习策略自主执行片段 |

点击封面或文字链接打开对应 MP4 文件。封面取自各视频第 2 秒，视频保持原始内容与时长。

遥操作视频展示示范采集过程，ACT 视频展示策略自主执行片段。真机测试结果见下方评估表。

### Data → Training → Deployment

```text
XR 双臂遥操作
    ├── 三视角 RGB + 状态 / 动作 → LeRobot 数据集 → ACT / Diffusion Policy
    └── RGB-D + 状态 / 动作 → 深度反投影 → 点云采样 → Zarr → DP3
                                                                    ↓
                                      观测输入 → 动作块预测 → DDS → G1 / Dex1
```

#### 遥操作与数据准备

- 使用 XR Teleoperate 采集双臂操作示范。
- 整理 **60 条三视角 RGB 示范**，对齐图像、机器人状态及动作信息，构建 LeRobot 数据集。
- 另采集 **60 条 RGB-D 示范**，通过深度反投影生成相机坐标系点云，采样至 **512 点**并整理为 Zarr，适配 DP3 观测输入。

#### 模仿学习训练

- 使用 LeRobot 训练 ACT 与 Diffusion Policy。
- 将 RGB-D 数据整理为 Zarr 格式，适配 DP3 的点云、状态及动作输入。
- 保持训练与部署阶段的观测处理和动作维度一致。

#### 真机部署与执行分析

- 通过 DDS 向 G1 双臂及夹爪下发 **16 维位置控制指令**。
- 开展 ACT、Diffusion Policy 与 DP3 的真机策略验证。
- 从执行日志发现 DP3 观测间隔偏离训练节奏、轨迹逐目标重置的问题，调整动作块调度，并用离线对照检查修复结果。

### Real-Robot Evaluation

在 Unitree G1 / Dex1 上对每种策略各进行 **50 次真机测试**。

| 策略 | 测试任务 | 真机测试次数 | 成功率 |
| --- | --- | --- | --- |
| ACT | 瓶体抓取、搬运与入盒 | 50 次 | **42%** |
| Diffusion Policy | 瓶体抓取、搬运与入盒 | 50 次 | **54%** |
| DP3 | 双臂瓶体传递 | 50 次 | **28%** |

ACT、DP 与 DP3 的结果对应表中任务，其中 DP3 使用不同任务，不将三者的成功率作为同一任务下的直接排名。[实验结果与评估说明](docs/experiments.md)

[返回顶部](#top)

---

<a id="g1-whole-body"></a>

## 03 / Unitree G1 全身运动控制与人机乒乓球对打

**平台：** Unitree G1

### 项目职责与成果

- 负责 Unitree G1 运动控制算法研究，实现机器人全身运动控制。
- 完成机器人与真人的乒乓球对打演示。

### Demo Preview

[![Unitree G1 与真人乒乓球对打演示视频封面](assets/g1-table-tennis-demo.jpg)](assets/g1-table-tennis-demo.mp4)

[观看 G1 乒乓球对打视频 · 11.60 秒](assets/g1-table-tennis-demo.mp4)

*封面取自视频约第 9.28 秒，视频保持原始内容与时长。*

**演示设置：** 视频展示机器人使用支撑装置时与真人进行乒乓球对打的片段。

[返回顶部](#top)

---

<a id="ssdp3"></a>

## 04 / SSDP3：单步三维扩散策略

**Single-Step 3D Diffusion Policy**

**时间：** 2025.12–2026.06  
**技术栈：** PyTorch · PointNet · Mamba · Diffusion Policy · Consistency Distillation · RoboTwin  
**角色：** 第一作者 / 算法实现、训练与实验评估

针对三维扩散策略需要多次迭代去噪、模型预测延迟较高的问题，研究基于点云观测的单步动作生成方法，减少推理阶段的去噪网络调用次数。

### Architecture

![SSDP3 算法架构：机器人中心坐标变换、多阶段 PointNet、Conditional Mamba UNet、单步推理及一致性蒸馏训练](assets/ssdp3-architecture.png)

*SSDP3 算法架构与一致性蒸馏训练示意。点击图片可查看原图。*

#### Robot-Centric Point Cloud Representation

将点云转换至机器人基座坐标系，采用三阶段 PointNet 提取三维几何特征，为动作策略提供空间观测表征。

#### Conditional Mamba U-Net

构建条件动作生成网络，融合视觉观测与机器人状态信息，建模动作序列特征。

#### Teacher–Student Consistency Distillation

采用教师—学生一致性蒸馏，将动作生成时的去噪网络调用次数从 **10 次减少至 1 次**。

### Experimental Results

在 **RoboTwin 2.0 六项双臂仿真任务**上，与 10 步 DP3 对比：

| 指标 | 10 步 DP3 | SSDP3 |
| --- | --- | --- |
| 六任务平均成功率 | 52.9% | **70.3%** |
| 模型侧单次动作预测耗时 | 121.31 ms | **8.45 ms** |
| 去噪网络调用次数 | 10 次 | **1 次** |

**计时口径：** 8.45 ms 不包含视觉采集、通信及机器人实际执行时间；该数值不能直接换算为机器人的实际控制频率。

### Real-Robot Validation

在 **Franka Research 3** 上完成双瓶抓取与双鞋放置任务验证。该平台验证与 RoboTwin 2.0 六任务仿真统计分别描述，不合并为同一成功率指标。

### Research Status

相关论文为第一作者成果，目前在《计算机工程与应用》二审中。完整实现与补充实验材料根据论文进展和公开许可情况更新。

[返回顶部](#top)

---

<a id="wheeled-so101"></a>

## 05 / 轮式机器人搭建与 SO-101 主从臂遥操作

**平台：** 轮式机器人 · SO-101 主从机械臂

### 项目介绍

- 完成轮式机器人平台搭建，并集成 SO-101 机械臂。
- 使用两台 SO-101 分别作为主臂与从臂，构建主从臂遥操作流程，采集机器人操作示范数据。
- 基于采集的示范数据开展策略训练。

### 平台与机械臂操作演示

[![轮式机器人平台与 SO-101 机械臂操作演示视频封面](assets/wheeled-so101-demo.jpg)](assets/wheeled-so101-demo.mp4)

[观看轮式机器人操作视频 · 60.05 秒](assets/wheeled-so101-demo.mp4)

*封面取自视频约第 48.04 秒，视频保持上传素材的原始内容与时长。*

### 实物展示

![轮式机器人与 SO-101 主从臂遥操作实验平台实物图](assets/wheeled-so101-teleoperation.webp)

**工作流程：** 主臂操作 → 从臂执行 → 操作示范采集 → 策略训练。

[返回顶部](#top)

---

<a id="go2-ppo"></a>

## 06 / Go2 搭载机械臂的强化学习运动控制

**时间：** 2026.07–2026.08  
**技术栈：** PPO · Isaac Sim · Unitree Go2 · Reinforcement Learning

### 项目介绍

- 基于 Isaac Sim 构建 Go2 搭载机械臂的仿真环境，使用 PPO 训练机械臂保持固定姿态时的四足行走策略。
- 在仿真中实现搭载机械臂条件下的稳定行走与给定路径跟踪，完成策略训练及行走效果验证。

### Simulation Demo

[![Go2 搭载机械臂的 PPO 仿真运动控制视频封面](assets/go2-arm-ppo-demo.jpg)](assets/go2-arm-ppo-demo.mp4)

[观看 Go2 + 机械臂仿真行走视频 · 60.84 秒](assets/go2-arm-ppo-demo.mp4)

*封面取自视频第 20 秒的仿真画面，视频保持原始内容与时长。*

### 训练环境截图

![Go2 搭载机械臂的 PPO 训练环境界面与仿真场景截图](assets/go2-arm-ppo-sim.png)

**任务设定：** 机械臂保持固定姿态，由 PPO 策略完成四足运动控制。验证范围为 Isaac Sim 仿真中的行走与路径跟踪。

[返回顶部](#top)

---

<a id="skills"></a>

## Technical Skills

| 方向 | 技术 |
| --- | --- |
| Programming | Python · PyTorch · Linux |
| Robot Learning | ACT · Diffusion Policy · DP3 |
| Reinforcement Learning | PPO · Quadruped Locomotion |
| 3D Vision | RGB-D · Point Cloud · PointNet |
| Robot Platforms | Unitree G1 / Dex1 · Unitree Go2 · Franka Research 3 · SO-101 |
| Simulation | NVIDIA Isaac Sim |
| Deployment & Data | XR Teleoperate · LeRobot · DDS · Zarr |

<a id="contact"></a>

## Contact

**Research Focus：** Embodied AI / Robot Learning / Manipulation  
**Email：** [18236783982@163.com](mailto:18236783982@163.com)

本页面持续整理个人研究与工程实践成果。

## Code Availability

[查看 SSDP3 目录骨架](ssdp3/)

本仓库用于展示项目方法、实验结果及演示素材。`ssdp3/` 为工程目录骨架，文件为空占位，不包含可运行实现、模型权重或有效数据；完整研究代码尚未公开。

---

**补充资料：** [实验结果与评估说明](docs/experiments.md) · [图片与视频素材](assets/README.md)
