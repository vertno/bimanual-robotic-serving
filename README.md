# 双臂机器人配餐

*Bimanual Robotic Serving*

这套 [MuJoCo](https://github.com/google-deepmind/mujoco) 仿真让两只六自由度机械臂合作完成一份订单。右臂从两只料杯中选出顾客指定的那一杯，在空中交给左臂。左臂把干料倒进餐杯，放回空料杯，再把餐杯送上秤。空餐杯重 90 克，每份干料有 10 颗，每颗 3 克。装对一份，秤上应该显示 120 克。

交接时，左手已经握住把手，杯子的重量却可能还压在右手上。倾倒时，刚刚对准的餐杯也可能被碰走。这个项目研究机器人如何根据手指压力、腕部载荷和相机图像，在这两处决定下一步动作。

[![倾倒时餐杯被推走，左臂开始回倾。右上角为控制器最近一次收到的图像，下方显示两臂读数。](results/preview.png)](results/demo.mp4)

[完整演示 · 47 秒](results/demo.mp4)　·　[运行与复现](reference/usage.md)　·　[算法和仿真场景](reference/method.md)　·　[实验结果与失败案例](results/README.md)

演示中约第 11 秒，右手开始卸力。第 16 秒，绿色餐杯被推向一旁，左臂先把料杯转回来，再对准新的杯口。视频右上角保留控制器最近一次收到的图像，帧号旁边显示距那次采样过去了多久。左侧的外部视角只用于观察。

## 两次反馈分别改变了什么

在相同的 10 个随机场景里，每份订单都经历了接收夹爪延迟闭合和餐杯被推移。以下三种方法每次只改动一项控制策略。

| 控制方法 | 整单合格 | 松手前左手平均承重占比 | 平均仿真用时 |
| --- | ---: | ---: | ---: |
| 完整控制 | **10/10** | **83.5%** | 43.29 秒 |
| 倾倒前只瞄准一次 | 6/10 | 83.5% | 43.11 秒 |
| 交接时固定等 2.73 秒 | 10/10 | 14.6% | 43.40 秒 |

**视觉复查追回了四份本来会倒空的订单。** 这四次推杯都发生在左臂第一次瞄准之后。其余六次推杯更早，左臂第一次观察时就看到了移动后的餐杯。

**同样等了约 2.73 秒，两只手分担的重量却不同。** 这是完整控制在这批订单里从请求接手到发出松手指令的平均时间。等时对照也完成了全部订单，但在右手松开前，左手平均只托住了约七分之一的重量。另一次把接收夹爪卡住 3 秒的实验中，按时间松手会丢杯，按载荷判断的右手保留夹持并停机。[交接曲线、对照条件与验收标准](results/README.md)

## 复核表中数字

仓库附带 [50 条逐单记录](results/trials.csv)和 [9 条定向试验记录](results/cases.csv)。在仓库根目录运行下面的命令就能从表格计算结果。这个步骤只用 Python 标准库，无需安装仿真器或下载模型。

```bash
python src/summarize.py
```

<details>
<summary>查看五组对照的实际输出</summary>

```text
Mode        Method        Passed   Held    Mean time     Share   Pick error   Max end
both        feedback      10/10    10/10    43.29 s     83.5%    0.137 mm   2.173 mm
both        no_recheck    6/10     10/10    43.11 s     83.5%    0.137 mm   2.172 mm
both        matched       10/10    10/10    43.40 s     14.6%    0.137 mm   2.169 mm
both        fixed         0/10     0/10     36.27 s         -    0.137 mm   4.782 mm
both        long          1/10     1/10     41.34 s      2.0%    0.137 mm   2.173 mm
```

`Held` 统计松手前双手都已夹住同一只悬空料杯的次数。`Share` 只在满足这一条件且有可用载荷读数时计算，因此 `long` 的 2.0% 来自一次交接。最后两列分别是取料时的平均杯心定位误差，以及所有运动段最后一次采样中最大的末端位置误差。

</details>

## 跑一次完整仿真

以下命令适用于已经激活的 Python 3.13 虚拟环境。首次运行先下载 [ABC Sim](https://github.com/amazon-far/abc/tree/d0832d12651d1b260a652861a14648dc5f3660c7/abc_sim) 的双臂模型和 YAM 网格。资源按[固定版本与校验值](reference/sources.json)存入本地 `models/`，此后的控制与仿真都可离线运行。

```bash
python -m pip install -r requirements.txt
python src/fetch_models.py
python src/run.py --seed 506100 --mode late --out runs/demo
python src/diagnose.py runs/demo
```

打开 `runs/demo/index.html`，可以对照录像、双腕承重、运动轨迹以及相机原图逐步检查这一单。程序每次从初始场景开始计算动作，不读取仓库里的演示录像或历史轨迹。换一个新输出目录即可保留多次结果。[如何更换订单、运行十次对照和检查故障](reference/usage.md)

## 代码入口

| 想查看的行为 | 实现位置 |
| --- | --- |
| 订单怎样变成取料、交接、倾倒、回收和称重五个动作 | [controller.py](src/controller.py) |
| 相机怎样找到杯心和把手 | [vision.py](src/vision.py) |
| 夹爪怎样移动到目标位置并控制开合 | [motion.py](src/motion.py)、[kinematics.py](src/kinematics.py)、[gripper.py](src/gripper.py) |
| 两只手怎样分担载荷，接收手失压时如何处理 | [handover.py](src/handover.py) |
| 机器人、器皿、传感器和随机干扰如何建立 | [rig.py](src/rig.py)、[scene.py](src/scene.py)、[simulation.py](src/simulation.py) |
| 谁来判断配餐是否合格 | [evaluation.py](src/evaluation.py)、[回归测试](tests/test_portion.py) |

本仓库整理自 AIR5058 具身智能课程项目 Portion Lab。实验使用固定俯视相机、带色标的容器和规则干料颗粒。腕部测力和指垫压力传感器是仿真配置。结果只覆盖所列工位和测试条件，尚未在实体机械臂上验证。[上游资源与许可](reference/method.md#上游资源与许可)
