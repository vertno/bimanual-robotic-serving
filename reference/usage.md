# 运行与复现

[项目首页](../README.md) · [控制方法](method.md) · [实验结果](../results/README.md)

如果只想核对结果，在仓库根目录执行 `python src/summarize.py` 即可。下面用同一份订单说明如何重跑仿真、查看控制器收到的传感器数据，再改变实验条件。命令都从仓库根目录执行。

## 安装环境

已验证的环境为 64 位 Windows、CPython 3.13.18 和 MuJoCo 4.1.0。建议使用 Python 3.13，并将 [requirements.txt](../requirements.txt) 中的依赖装到独立环境里。以 Windows PowerShell 为例，假设当前的 `python` 已经是 Python 3.13：

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

如果当前终端不允许执行激活脚本，可以直接使用 `.\.venv\Scripts\python.exe` 代替后续命令中的 `python`。已有可用环境时直接安装依赖即可。其他系统需要为 MuJoCo 配置可用的 OpenGL 渲染环境。本项目在 Windows 上完成验证。

### 获取机器人模型

```bash
python src/fetch_models.py
python src/fetch_models.py --check
```

第一次执行时，程序从固定的 ABC Sim 版本下载空场景 XML 和 YAM 资源包。它先校验压缩包，再逐一核对 XML、19 个网格和 I2RT 的许可文件。下载的文件保存在 `models/`，不进入 Git。首次下载成功时会显示 `Verified 21 files in models/ (21 new).`，第二条命令只检查本地内容。

如果已有相同版本的模型，可将 `yam_bimanual_empty.xml` 和 `assets/i2rt_yam/` 放在 `models/` 下，保留上游目录结构。可以在有网络的机器上准备好整个 `models/`，复制到另一台机器再执行 `--check`。遇到哈希不符，程序会指出文件名并停止，不会覆盖已有文件。上游地址、版本和 SHA-256 都在 [sources.json](sources.json) 中。

## 复现演示里的订单

```bash
python src/run.py --seed 506100 --mode late --out runs/demo
python src/diagnose.py runs/demo
```

第一条命令会从头模拟一次，结束时应看到订单 A、`A/B=[10, 0]`、约 `120.00 g` 和 `Accepted 1/1`。这里的两个数分别表示落在餐杯内的 A、B 两种颗粒的数量。第二条命令从这一单的真实记录绘图。用浏览器打开 `runs/demo/index.html`，点击事件时间可以回到录像中的对应位置。

这次运行最值得看的是第 16 秒。餐杯移动后，控制器先回倾，再从新的图像里计算需要横移的距离。打开 `506100.json`，在 `decisions` 中查找 `pull_back` 和 `realign`，就能将画面和发出的控制指令对应起来。`views` 记录了每次取图的时刻和用途，`rgb-*.png` 是对应原图。

`--out` 必须指向还不存在的目录。重复运行时可以更换名字，也可以省略这个选项，让程序在 `runs/` 下按时间新建目录。单次运行默认录制视频。传入 `--watch` 可同时打开观察窗，需要可用的桌面和 Tk。传入 `--no-video` 可以跳过第三人称录像，但控制器仍需渲染俯视相机。

| 文件 | 适合查看的问题 |
| --- | --- |
| `summary.csv` | 每单选了哪杯，是否通过，什么时候松手，最终称到多少克？ |
| `506100.json` 等按种子命名的文件 | 扰动何时发生，控制器如何应对，哪些验收项失败？ |
| `state.csv` | 两臂的位置、开度、指压和秤读数如何变化？交接期间两腕各托住了多少？ |
| `servo.csv` | 每段运动的目标、当前参考点和夹爪实际位置相差多远？ |
| `gripper.csv` | 两个控制周期之间，夹爪开度和接触力有没有突然变化？ |
| `manifest.json` | 这次运行使用了什么参数、软件版本和代码文件？ |

批量运行会为每一单保留 JSON 和汇总结果。逐帧图像、三份高频记录和诊断页只针对首单。批量默认不录像，指定 `--video` 也只录首单。表中的时间为仿真秒数，`wall_s` 单独表示本机执行所花的时间。

## 重做三组主要对照

下面三条命令依次从编号 506100 跑到 506109。把 `--trials 10` 理解成从这个种子开始连续生成十次场景，同一编号在各组中使用相同的初始布置与扰动设定。

```bash
python src/run.py --mode both --seed 506100 --trials 10 --out runs/base
python src/run.py --mode both --seed 506100 --trials 10 --method matched --out runs/match
python src/run.py --mode both --seed 506100 --trials 10 --method no_recheck --out runs/plain
```

完整控制与等时交接对照各有 10 单通过。去掉视觉复查的对照有 6 单通过，另外 4 单倒空。**任一订单未通过时，运行程序仍会保存结果，并在整批完成后返回退出码 1。** 如果终端在这里显示失败，先看 `summary.csv` 中的 `reason`。有意设置的失败条件也遵守这条规则。

```bash
python src/summarize.py --runs runs/base runs/match runs/plain --save runs/comparison.csv
```

汇总程序读取每个目录里的运行参数和逐单 JSON。它按场景模式、控制方法和种子配对，对比订单、灯光、初始位姿和干扰参数。若重复输入同一批、缺少某个种子，或者同一种子采用不同设置，程序会指出冲突。`--save` 可以省略，指定时输出文件必须是新文件。

若想复现另外两种较短的定时策略，分别用 `--method fixed` 和 `--method long` 重跑同一批场景。要换一批随机条件，让所有对照共用新的起始种子即可。单独指定 `--order B` 可以检验同一张桌面上换一份订单后，机器人能否改取另一杯。

## 单独改变一种条件

以下试验每次只运行一单。除了夹爪卡住的两项用 506109，其余都用 506100。可在示例命令上替换参数。省略 `--out` 后每次运行都有独立目录。

```bash
python src/run.py --seed 506100 --mode late --method single_check --no-video
python src/run.py --seed 506109 --mode jam --method feedback --no-video
python src/run.py --seed 506109 --mode jam --method matched --no-video
```

| 参数 | 观察重点 |
| --- | --- |
| `--mode clean` | 取消延迟和推杯，保留随机布置 |
| `--mode late --method single_check` | 只在初倾时复查一次，随后餐杯被推走 |
| `--mode spill` | 餐杯在最后一次可纠偏的观测之后才被推走 |
| `--mode jam` | 接收夹爪有 3 秒无法合拢，比较两种方法是否仍发松手指令 |
| `--mode loss` | 右手开始卸力时左手意外失压，查看右手是否重新夹紧 |
| `--mode outage` | 初倾复查时收到一帧黑图，观察控制器怎样重新定位 |
| `--mode short` | 从所选料杯中取走一颗干料，检查秤是否识别缺料 |

[逐项对照结果](../results/cases.csv)可以用 `python src/summarize.py --csv results/cases.csv` 单独查看。运行时间和浮点数末位可能随设备及底层求解器而改变。判断复现是否成功时，先对比订单、交接条件、颗粒数和异常分支。

## 运行测试

```bash
python -m unittest discover -s tests -v
```

测试包括原始模型的文件校验、传感器可见范围、夹爪限速、不同订单和真实物理仿真中的故障响应。只检查已发布的结果表时，运行 `python tests/test_results.py` 即可，无需仿真环境。
