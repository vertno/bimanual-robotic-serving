"""Offline plots and sensor frames for the first episode of a run. No simulator imports."""

import argparse
import csv
import json
from html import escape
from pathlib import Path

import numpy as np


def line(x1, y1, x2, y2, stroke="#c9d8da", w=1):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{w}"/>'


def label(x, y, msg, color="#3e5965", size=15, anchor="middle", bold=400):
    return f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{msg}</text>'


def path(seq, color, w=2):
    s = " ".join(f"{x:.1f},{y:.1f}" for x, y in seq)
    return f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>'


def begin(w, h):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Segoe UI, Microsoft YaHei, sans-serif"><rect width="100%" height="100%" fill="#fff"/>'


ink = "#122e40"
red = "#b14c22"
green = "#007367"
names = ["取料", "交接", "对准倒料", "回收", "上秤"]


def plot_error(folder, meta, e):
    ts = {s: t for t, s in meta["events"]}
    bounds = [0] + [ts[s] for s in ("carry", "aim", "return_empty", "weigh")] + [meta["seconds"]]

    def X(t):
        return 74 + 960 * t / bounds[-1]

    L = [begin(1080, 418)]
    for j in range(5):
        x = X(bounds[j])
        end = X(bounds[j + 1])
        if j % 2 == 0:
            L.append(f'<rect x="{x:.1f}" y="6" width="{end - x:.1f}" height="364" fill="#eef6f5"/>')
        L += [
            line(x, 7, x, 370),
            label((x + end) / 2, 29, f"{j + 1}  {names[j]}", ink, 16, "middle", 650),
        ]
    for col, scale, zero, leg in [
        (6, 600, 186, "距当前移动终点（mm）"),
        (4, 30, 370, "与轨迹参考点的偏差（mm）"),
    ]:
        L.append(label(10, zero - 128, leg, ink, 15, "start", 600))

        def Y(a, zero=zero, scale=scale):
            return zero - 112 * a / scale

        for v in np.linspace(0, scale, 4):
            L += [line(74, Y(v), 1034, Y(v)), label(61, Y(v) + 5, f"{v:.0f}", anchor="end")]
        for key in np.unique(e[:, 2]):
            section = e[e[:, 2] == key]
            L.append(
                path(
                    [(X(v[0]), Y(v[col] * 1000)) for v in section],
                    green if section[0, 3] == 1 else red,
                    2.15,
                )
            )
    for t in range(0, int(bounds[-1] - 0.8) + 1, 5):
        L.append(label(X(t), 395, f"{t}"))
    L.append(label(1040, 395, "秒", ink, 15, "end"))
    L.append("</svg>")
    (folder / "errors.svg").write_text("".join(L), encoding="utf-8")


def plot_path(folder, pts, handoff):
    def proj(x, y, z):
        return (406 + 0.56 * x - 0.405 * y, 365 + 0.27 * x + 0.30 * y - 0.64 * z)

    g = [begin(760, 600)]
    for x in range(-400, 301, 100):
        g.append(line(*proj(x, -300, 0), *proj(x, 300, 0)))
        if x % 200 == 0:
            u, v = proj(x, 300, 0)
            g.append(label(u - 8, v + 20, str(x), size=14))
    for y in range(-300, 301, 100):
        g.append(line(*proj(-400, y, 0), *proj(300, y, 0)))
        if y % 200 == 0:
            u, v = proj(300, y, 0)
            g.append(label(u + 16, v + 13, str(y), size=14))
    g.append(line(*proj(-400, -300, 0), *proj(-400, -300, 200)))
    for z in [0, 100, 200, 300, 400]:
        u, v = proj(-400, 300, z)
        g.extend(
            [
                line(u, v, u, v + 64 if z else v),
                line(u - 3, v, u + 4, v),
                label(u - 10, v + 5, str(z), size=13, anchor="end"),
            ]
        )
    g.extend([label(40, 66, "Z / mm"), label(260, 515, "X / mm"), label(648, 465, "Y / mm")])
    for k, col in enumerate([red, green]):
        cc = [proj(*r[k]) for r in pts]
        g.append(path(cc, col, 2.9))
        g.append(f'<circle cx="{cc[-1][0]:.1f}" cy="{cc[-1][1]:.1f}" r="5" fill="{col}"/>')
    (a, b), (c, d) = [proj(*r) for r in handoff]
    g.append(
        f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="#374554" stroke-dasharray="4 4" stroke-width="2.4"/>'
    )
    for u, v, col in ((a, b, red), (c, d, green)):
        g.append(
            f'<circle cx="{u:.1f}" cy="{v:.1f}" r="5.4" fill="{col}" stroke="white" stroke-width="1.5"/>'
        )
    g.append(label(325, 180, "松手时的两爪位置", ink, 16, "middle", 600))
    g.append(line(335, 186, (a + c) / 2 - 4, (b + d) / 2 - 4, "#63818a"))
    g.extend(
        [
            line(453, 33, 487, 33, red, 4),
            label(497, 38, "供料臂", red, 16, "start", 600),
            line(609, 33, 643, 33, green, 4),
            label(653, 38, "接收臂", green, 16, "start", 600),
            "</svg>",
        ]
    )
    (folder / "trajectory.svg").write_text("".join(g), encoding="utf-8")


def read_csv(filename):
    with filename.open(encoding="utf-8-sig", newline="") as rows:
        return list(csv.DictReader(rows))


def load_plot(folder, case):
    if not case.get("load_trace"):
        return ""
    trace = np.array(case["load_trace"])
    times = {s: t for t, s in case["events"]}
    start = times["transfer"]
    end = trace[-1, 0]
    if end <= start:
        return ""
    state = [row for row in read_csv(folder / "state.csv") if row.get("receiver_wrist_load_N")]
    assert len(state) == len(trace)
    pads = np.array(
        [
            [
                min(float(row[key + "_N1"]), float(row[key + "_N2"]))
                for key in ("supply", "receiver")
            ]
            for row in state
        ]
    )
    g = [begin(1060, 458)]

    def x(t):
        return 80 + 930 * (t - start) / (end - start)

    for name, msg in (
        ("share", "微抬"),
        ("unload", "减力"),
        ("release", "松手"),
        ("regrip", "回夹"),
        ("regripped", "已夹紧"),
    ):
        if name in times:
            px = x(times[name])
            g.extend([line(px, 38, px, 409, "#839ca2", 1.4), label(px, 26, msg, ink, 16, bold=600)])
    for data, base, scale, ticks, caption in [
        (trace[:, 1:3], 207, 111, [0, 0.5, 1], "腕部向上托力（N）"),
        (pads, 406, 10, [0, 5, 10], "两指中较小的挤压力（N）"),
    ]:
        g.append(label(22, base - 140, caption, ink, 16, "start", 600))
        for level in ticks:
            py = base - scale * level
            g.extend([label(64, py + 5, f"{level:g}", anchor="end"), line(80, py, 1010, py)])
        for j, color in enumerate((red, green)):
            g.append(
                path(
                    [
                        (x(t), base - scale * y)
                        for t, y in zip(trace[:, 0], data[:, j], strict=True)
                    ],
                    color,
                    2.7,
                )
            )
    for t in np.arange(0, end - start, 0.5):
        g.append(label(x(start + t), 432, f"{t:.1f}"))
    g.append(label(1020, 453, "从接杯指令起算（秒）", anchor="end"))
    g.append("</svg>")
    (folder / "loads.svg").write_text("".join(g), encoding="utf-8")
    share = case.get("receiver_share")
    check = (
        f"独立核对指尖和杯子的实际接触力，松手前接收侧承担了两手向上合力的 <b>{share:.1%}</b>。"
        if share is not None
        else "本次没有满足四指共同夹持的释放记录。"
    )
    return (
        '<h2>杯子由谁托住</h2><p><b style="color:#b14c22">橙色为右手（供料）</b>，'
        '<b style="color:#007367">绿色为左手（接收）</b>。上图为腕部测力减去工具自重后的估计，下图为手指对把手的挤压力。'
        "当左手开始向上托时，右手可以仍然捏得很紧。</p>"
        '<img src="loads.svg" width="1060" alt="两只手的承重与夹持力随时间变化">'
        f'<p>{check} <a href="gripper.csv">每 1.5 毫秒的夹爪数据</a></p>'
    )


def graph(folder, case):
    times = {s: t for t, s in case["events"]}
    if "release" not in times or "weigh" not in times:
        return ""
    data = read_csv(folder / "state.csv")
    xyz = [s + "_" + axis for s in ("supply", "receiver") for axis in "xyz"]
    pts = np.array([[float(row[k]) for k in xyz] for row in data]).reshape(-1, 2, 3) * 1000
    idx = int(np.argmin([abs(float(row["time_s"]) - times["release"]) for row in data]))
    plot_path(folder, pts, pts[idx])
    servo = np.loadtxt(folder / "servo.csv", delimiter=",", skiprows=1, ndmin=2)
    plot_error(folder, case, servo)
    return """<h2>双臂轨迹和每段动作的误差</h2>
<p>橙色代表供料臂，绿色代表接收臂。虚线连接供料手松开前两只夹爪的实际位置。</p>
<img src="trajectory.svg" width="670" alt="夹爪在三维空间里的轨迹">
<p>上图中的每个点来自仿真记录。下面第一条曲线表示离本段目标还差多远，换目标时会跳变。第二条曲线表示跟随当前参考点时相差多远。两项都是距离，单位为毫米。没有移动指令时留空。</p>
<img src="errors.svg" width="1060" alt="跟踪误差和终点距离">"""


PURPOSE = {
    "pick": "识别订单料杯",
    "aim": "定位餐杯",
    "rim_recheck": "初倾后看杯沿",
    "pour_guard": "倾倒中复查",
    "uncovered": "移开料杯后观察",
    "uncovered_confirmation": "确认餐杯静止",
    "bowl_grip": "定位餐杯把手",
}
LABELS = {
    "approach": "接近料杯把手",
    "pickup": "闭合供料夹爪",
    "lift": "提起料杯",
    "carry": "移向双臂交会处",
    "offer": "接收手接近空把手",
    "transfer": "开始尝试接杯",
    "hold_retry": "接收手未夹稳，供料手继续保持",
    "share": "接收手微抬，检测承重变化",
    "unload": "供料手减小夹持力",
    "release": "供料手张开",
    "withdraw": "供料臂撤离",
    "receiver_open_fault": "干扰 · 接收手意外张开",
    "regrip": "供料手重新夹紧",
    "regripped": "恢复夹持并停止",
    "lower": "根据腕部受力缓慢下降",
    "supported": "确认支撑，张开夹爪",
    "handoff_done": "完成交接",
    "aim": "定位餐杯",
    "tilt": "倾斜至 41°",
    "clear_view": "移开料杯，恢复视野",
    "new_view": "已重新定位餐杯",
    "realign": "移动夹爪，重新对准",
    "discharge": "继续倾倒",
    "pull_back": "发现餐杯移动或遮挡，回倾复查",
    "upright": "扶正料杯",
    "pour_done": "完成倾倒",
    "return_empty": "回收空料杯",
    "weigh": "抓餐杯，送上秤台",
    "mass_check": "松手后读取 8 次重量",
    "ready": "重量合格",
    "check": "重量异常，禁止交付",
    "receiver_blocked": "干扰 · 接收夹爪暂时无法合拢",
    "bowl_push": "干扰 · 餐杯受推",
    "lost_frame": "干扰 · 一帧相机图像丢失",
    "select_A": "选择 A 料杯",
    "select_B": "选择 B 料杯",
}
STYLE = """body{font:16px/1.6 'Microsoft YaHei',sans-serif;color:#193146;background:#fbfbfb;max-width:1060px;margin:30px auto;padding:0 18px 50px}table{border-collapse:collapse;width:100%;background:#fff}th,td{padding:7px 10px;border-bottom:1px solid #cbd6dc;text-align:left;font-variant-numeric:tabular-nums}th{background:#e0ecee}a,button{color:#01695e}button{cursor:pointer;background:white;padding:6px 12px;border:1px solid #aabdc3}img,video{max-width:100%;height:auto}h1{font-size:28px}h2{font-size:21px;margin-top:1.5em}.frames{display:grid;grid-template-columns:repeat(auto-fit,minmax(235px,1fr));gap:14px}figure{margin:0}figcaption{font-size:14px}small{color:#536675}video{display:block;margin-bottom:12px}"""


def head(title):
    return f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{STYLE}</style><body><h1>{title}</h1>'


def photos(case):
    images = []
    for v, err in zip(case["views"], case["vision_errors"], strict=True):
        label = PURPOSE[v["purpose"]]
        xy = v.get("cup_xy", v.get("bowl_xy"))
        desc = (
            "图像不足以定位"
            if xy is None
            else f"中心 ({1000 * xy[0]:.1f}, {1000 * xy[1]:.1f}) mm<br>与仿真位置相差 {err['position_mm']:.2f} mm"
        )
        link = escape(v["file"])
        images.append(
            f'<figure><a href="{link}"><img loading="lazy" src="{link}" alt="{label}"></a><figcaption><b>{v["t"]:.3f} s　{label}</b><br>{desc}</figcaption></figure>'
        )
    return (
        '<h2>控制器实际看到的图像</h2><p>点击可打开原图。相机只在决策需要时采样。下方的误差由评估器在操作结束后计算，控制器看不到仿真坐标。</p><div class="frames">'
        + "".join(images)
        + "</div>"
    )


def detail(event):
    s = event["event"]
    if s == "unload":
        return f"接收手上提目标增加 {event['lift_mm']:.2f} mm，测得载荷 {event['receiver_load_N']:.2f} N"
    if s == "release" and "receiver_load_N" in event:
        return f"两腕载荷分别为供料侧 {event['supply_load_N']:.2f} N、接收侧 {event['receiver_load_N']:.2f} N"
    if s in ("share", "lower"):
        return f"当前整杯重量约 {event['reference_N']:.2f} N"
    if s == "supported":
        return f"腕部剩余载荷 {event['residual_N']:.2f} N"
    if s == "regrip":
        return escape(event["reason"])
    if "receiver_N" in event:
        a, b = event["receiver_N"]
        return f"接收手两指压力为 {a:.2f} N 和 {b:.2f} N"
    if "correction_mm" in event:
        x, y = event["correction_mm"]
        return f"平面修正量 ({x:.1f}, {y:.1f}) mm"
    if "grams" in event:
        return f"中位数 {event['grams']:.2f} g"
    if s == "transfer":
        return "另一侧把手的位置由供料臂的当前位姿计算"
    return ""


def diagnose(folder):
    listing = read_csv(folder / "summary.csv")
    seed = int(listing[0]["seed"])
    case = json.loads((folder / f"{seed}.json").read_bytes())
    video = (folder / "episode.mp4").is_file()
    out = [head(f"双臂配餐实测　{seed}　订单 {case['order']}")]
    result = "通过" if case["success"] else "未通过"
    reading = "未称重" if case["grams"] is None else f"{case['grams']:.2f} 克"
    out.append(
        f'<p>场景 {case["mode"]}，控制策略 {case["method"]}，灯光系数 {case["light"]}。本批共 {len(listing)} 次，下方是第一单。<a href="summary.csv">全部结果</a>　<a href="{seed}.json">决策与验收记录</a>　<a href="state.csv">原始传感器</a>　<a href="servo.csv">控制记录</a></p>'
    )
    out.append(
        f"<p><b>验收{result}</b>　餐杯内 A 料 {case['actual'][0]} 颗，B 料 {case['actual'][1]} 颗，{reading}。仿真运行了 {case['seconds']:.2f} 秒。</p>"
    )
    if not case["success"]:
        out.append("<p>停止或未通过的原因　" + escape(case["reason"]) + "</p>")
    if video:
        speed = json.loads((folder / "manifest.json").read_bytes()).get("video_speed", 1.5)
        out.append(
            f'<video id="player" controls preload="metadata" src="episode.mp4"></video><a href="episode.mp4">打开完整录像</a>　画面为 {speed:g} 倍速，表中为仿真时间。点击时间可跳转。'
        )
        out.append(
            """<script>function jump(t){let player=document.getElementById('player');player.pause();player.currentTime=Math.max(0,t/SPEED-0.18);player.scrollIntoView({block:"center"})}</script>""".replace(
                "SPEED", str(speed)
            )
        )
    out.append(
        "<h2>机器人在什么条件下改变了动作</h2><table><tr><th>时间（秒）</th><th>事件</th><th>反馈</th></tr>"
    )
    timeline = list(case["decisions"]) + [
        {"t": e["time"], "event": e["event"]} for e in case["disturbances"]
    ]
    for v in sorted(timeline, key=lambda q: q["t"]):
        t = v["t"]
        name = LABELS.get(v["event"], escape(v["event"]))
        link = f'<button onclick="jump({t})">{t:.3f}</button>' if video else f"{t:.3f}"
        out.append(f"<tr><td>{link}</td><td>{name}</td><td>{detail(v)}</td></tr>")
    out.append("</table>")
    out.extend([load_plot(folder, case), graph(folder, case), photos(case), "</body></html>"])
    (folder / "index.html").write_text("".join(out), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    diagnose(p.parse_args().folder)
