# 발표 자료용 표·그래프 4개 (results/ 의 CSV와 extra_runs.json 사용). 실행: 저장소 최상위 폴더에서  python analysis/make_figs.py
import json, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f.replace(" ", ""): fm.fontManager.addfont(f)
have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ["Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "Noto Sans CJK JP"] if f in have][:1]
plt.rcParams["axes.unicode_minus"] = False
S = pd.read_csv("results/tobe_summary.csv"); C = pd.read_csv("results/tobe_compare.csv"); X = json.load(open("results/extra_runs.json"))
BASE = "AS-IS: 2대 단일 큐"
GREEN, YELLOW, GRAY, INK, MUTED, LINE = "#00883A", "#F2B600", "#8B978F", "#1F2A24", "#5F6E66", "#D9E2DC"
TONE = {"bad": ("#B3261E", "#FCE8E6"), "good": ("#1B7F3B", "#E3F3E8"), "flat": ("#5F6B64", "#EEF1EF")}

def table(path, scen, rows, W=6.5):
    """rows: (지표 열, 표시 이름, 단위, 차이 단위, 값이 늘면 나쁜가, 강조)"""
    RH, HH = 0.84, 0.62; H = HH + RH * len(rows) + 0.04
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    x = [0, 2.35, 3.55, 4.75, W]
    ax.add_patch(Rectangle((0, H - HH), W, HH, color=GREEN))
    heads = [(0.18, "지표", "left"), ((x[1] + x[2]) / 2, "AS-IS\n2대 단일", "center"),
             ((x[2] + x[3]) / 2, scen.split(": ")[0] + "\n" + scen.split(": ")[1].replace(" 큐", ""), "center"), ((x[3] + x[4]) / 2, "AS-IS 대비", "center")]
    for cx, t, ha in heads:
        ax.text(cx, H - HH / 2, t, fontsize=10.5, fontweight="bold", color="white", va="center", ha=ha, linespacing=1.15)
    y = H - HH
    for col, label, unit, dunit, worse_up, strong in rows:
        y -= RH
        if strong: ax.add_patch(Rectangle((0, y), W, RH, color="#FFF4CC"))
        ax.plot([0, W], [y, y], color=LINE, lw=1)
        ax.text(0.18, y + RH / 2, label, fontsize=11.5, fontweight="bold" if strong else "normal", color=INK, va="center", linespacing=1.2)
        for k, name in enumerate([BASE, scen]):
            r = S[(S["시나리오"] == name) & (S["지표"] == col)].iloc[0]; cx = (x[1 + k] + x[2 + k]) / 2
            ax.text(cx, y + RH * 0.60, f"{r['평균']:.1f}{unit}", fontsize=14.5, fontweight="bold" if k else "normal", color=INK, va="center", ha="center")
            ax.text(cx, y + RH * 0.24, f"± {r['반폭']:.1f}", fontsize=8.5, color=MUTED, va="center", ha="center")
        r = C[(C["시나리오"] == scen) & (C["지표"] == col)].iloc[0]; d, pct = r["차이"], r["변화율(%)"]
        kind = "flat" if abs(pct) < 0.5 else ("bad" if (d > 0) == worse_up else "good"); fg, bg = TONE[kind]
        txt = "차이 없음" if kind == "flat" else f"{'▲' if d > 0 else '▼'} {abs(d):.1f}{dunit}"
        ax.add_patch(FancyBboxPatch((x[3] + 0.14, y + 0.13), x[4] - x[3] - 0.28, RH - 0.26, boxstyle="round,pad=0,rounding_size=0.12", color=bg, lw=0))
        ax.text((x[3] + x[4]) / 2, y + RH * 0.60, txt, fontsize=13, fontweight="bold", color=fg, va="center", ha="center")
        ax.text((x[3] + x[4]) / 2, y + RH * 0.27, f"{pct:+.0f}%  [{r['하한']:+.1f}, {r['상한']:+.1f}]" if kind != "flat" else f"{d:+.2f}{dunit}", fontsize=8.5, color=fg, va="center", ha="center")
    fig.savefig(path, dpi=220, facecolor="white"); plt.close(fig)

table("results/tobe1_metrics.png", "TO-BE1: 2대 분리 큐",
      [("대기 발생률(%)", "대기 발생률", "%", "%p", True, False), ("평균 대기(초)", "평균 대기", "초", "초", True, False),
       ("기다린 고객의 평균 대기(초)", "기다린 고객의\n평균 대기", "초", "초", True, True), ("최대 대기(초)", "최대 대기", "초", "초", True, True)])
table("results/tobe2_metrics.png", "TO-BE2: 3대 단일 큐",
      [("평균 대기(초)", "평균 대기", "초", "초", True, False), ("대기 발생률(%)", "대기 발생률", "%", "%p", True, False),
       ("이용률(%)", "이용률", "%", "%p", False, False)])

# 오래 기다린 고객 수 (점심 한 번 기준)
fig, ax = plt.subplots(figsize=(5.3, 3.9)); keys = ["1분 넘게(명)", "2분 넘게(명)", "3분 넘게(명)"]; xs = np.arange(3); w = 0.36
a = [X["count"][k]["asis"] for k in keys]; b = [X["count"][k]["tobe1"] for k in keys]
ba = ax.bar(xs - w / 2 - 0.02, [v[0] for v in a], w, yerr=[v[1] for v in a], color=GREEN, capsize=3, ecolor=INK, error_kw={"lw": 1}, label="AS-IS (2대 단일)")
bb = ax.bar(xs + w / 2 + 0.02, [v[0] for v in b], w, yerr=[v[1] for v in b], color=YELLOW, capsize=3, ecolor=INK, error_kw={"lw": 1}, label="TO-BE1 (2대 분리)")
for i in range(3):
    ax.text(xs[i] - w / 2 - 0.02, a[i][0] + a[i][1] + 0.08, f"{a[i][0]:.2f}", ha="center", fontsize=11, color=INK)
    ax.text(xs[i] + w / 2 + 0.02, b[i][0] + b[i][1] + 0.08, f"{b[i][0]:.2f}", ha="center", fontsize=11, color=INK, fontweight="bold")
    ax.text(xs[i], -0.95, f"{(b[i][0] / a[i][0] - 1) * 100:+.0f}%", ha="center", fontsize=13, fontweight="bold", color="#B3261E")
ax.set_xticks(xs); ax.set_xticklabels(["1분 넘게", "2분 넘게", "3분 넘게"], fontsize=12, color=INK); ax.set_ylabel("고객 수 (명 / 점심 90분)", fontsize=10.5, color=MUTED)
ax.set_ylim(0, 4.9); ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color(LINE); ax.tick_params(colors=MUTED, length=0)
ax.yaxis.grid(True, color="#EEF1EF", lw=1); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=10.5, loc="upper right")
fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.2); fig.savefig("results/long_wait_counts.png", dpi=220, facecolor="white"); plt.close(fig)

# 수요 배수별 평균 대기
D = pd.DataFrame(X["demand"]); fig, ax = plt.subplots(figsize=(5.6, 3.9))
ax.fill_between(D["배수"], D["3대 평균 대기"], D["2대 평균 대기"], color="#EAF4EC")
ax.errorbar(D["배수"], D["2대 평균 대기"], yerr=D["2대 반폭"], color=GREEN, marker="o", lw=2.2, ms=6, capsize=3)
ax.errorbar(D["배수"], D["3대 평균 대기"], yerr=D["3대 반폭"], color=GRAY, marker="s", lw=2.2, ms=5.5, capsize=3)
for _, r in D.iterrows():
    ax.text(r["배수"] - 0.015, r["2대 평균 대기"] + 5, f"{r['2대 평균 대기']:.0f}초", ha="right", fontsize=10.5, color=GREEN, fontweight="bold")
    ax.text(r["배수"], r["3대 평균 대기"] - 9.5, f"{r['3대 평균 대기']:.0f}초", ha="center", fontsize=10, color=MUTED)
ax.text(2.02, D["2대 평균 대기"].iloc[-1], " 2대", va="center", fontsize=11.5, color=GREEN, fontweight="bold")
ax.text(2.02, D["3대 평균 대기"].iloc[-1], " 3대", va="center", fontsize=11.5, color=MUTED, fontweight="bold")
ax.set_xticks(D["배수"]); ax.set_xticklabels([f"{m:.1f}배\n{n:.0f}명" for m, n in zip(D["배수"], D["고객 수"])], fontsize=10.5, color=INK)
ax.set_xlim(0.93, 2.14); ax.set_ylim(-14, 132); ax.set_ylabel("평균 대기 (초)", fontsize=10.5, color=MUTED)
ax.set_xlabel("수요 배수 / 점심 90분 평균 고객 수", fontsize=10.5, color=MUTED)
ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color(LINE); ax.tick_params(colors=MUTED, length=0)
ax.yaxis.grid(True, color="#EEF1EF", lw=1); ax.set_axisbelow(True); ax.set_yticks([0, 30, 60, 90, 120])
fig.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.21); fig.savefig("results/demand_growth.png", dpi=220, facecolor="white"); plt.close(fig)
