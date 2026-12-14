# TO-BE 비교 표를 그림으로 만든다 (tobe_summary.csv, tobe_compare.csv 사용)
import pandas as pd, matplotlib   # 실행: 저장소 최상위 폴더에서  python analysis/make_tables.py
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle

for f in fm.findSystemFonts():
    if "NotoSansCJK" in f.replace(" ", ""):
        fm.fontManager.addfont(f)
have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ["Noto Sans CJK KR", "Malgun Gothic", "AppleGothic", "Noto Sans CJK JP"] if f in have][:1]

S = pd.read_csv("results/tobe_summary.csv"); C = pd.read_csv("results/tobe_compare.csv")
BASE = "AS-IS: 2대 단일 큐"
GREEN, INK, MUTED, LINE = "#00883A", "#1F2A24", "#6B7770", "#D9E2DC"
TONE = {"bad": ("#B3261E", "#FCE8E6"), "good": ("#1B7F3B", "#E3F3E8"), "flat": ("#5F6B64", "#EEF1EF")}

def cell(name, col):
    r = S[(S["시나리오"] == name) & (S["지표"] == col)].iloc[0]
    return r["평균"], r["반폭"]

def draw(path, scen, title, subtitle, rows, note):
    """rows: (지표 열 이름, 표시 이름, 단위, 차이 단위, 판정 tone 함수, 강조 여부)"""
    n = len(rows); H = 1.55 + 0.95 * n + 1.00
    fig = plt.figure(figsize=(12, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, H); ax.axis("off")
    ax.text(0.45, H - 0.50, title, fontsize=21, fontweight="bold", color=INK, va="center")
    ax.text(0.45, H - 0.98, subtitle, fontsize=12, color=MUTED, va="center")
    top = H - 1.40; x = [0.45, 4.55, 6.75, 8.95, 11.55]          # 열 경계
    ax.add_patch(Rectangle((x[0], top - 0.55), x[4] - x[0], 0.55, color=GREEN))
    for cx, t in [((x[0] + 0.25), "지표"), ((x[1] + x[2]) / 2, "AS-IS\n2대 · 단일 큐"), ((x[2] + x[3]) / 2, scen.split(": ")[0] + "\n" + scen.split(": ")[1].replace("대 ", "대 · ")), ((x[3] + x[4]) / 2, "AS-IS 대비 변화")]:
        ax.text(cx, top - 0.275, t, fontsize=11.5, fontweight="bold", color="white", va="center", ha="left" if t == "지표" else "center", linespacing=1.15)
    y = top - 0.55
    for col, label, unit, dunit, tone, strong in rows:
        y -= 0.95
        if strong:
            ax.add_patch(Rectangle((x[0], y), x[4] - x[0], 0.95, color="#FFF6D6"))
            ax.add_patch(Rectangle((x[0], y), 0.09, 0.95, color="#FFC600"))
        ax.plot([x[0], x[4]], [y, y], color=LINE, lw=1)
        ax.text(x[0] + 0.25, y + 0.475, label, fontsize=14, fontweight="bold" if strong else "normal", color=INK, va="center")
        for k, name in enumerate([BASE, scen]):
            m, h = cell(name, col); cx = (x[1 + k] + x[2 + k]) / 2
            ax.text(cx, y + 0.56, f"{m:.1f}{unit}", fontsize=17, fontweight="bold" if k == 1 else "normal", color=INK, va="center", ha="center")
            ax.text(cx, y + 0.22, f"± {h:.1f}", fontsize=10, color=MUTED, va="center", ha="center")
        r = C[(C["시나리오"] == scen) & (C["지표"] == col)].iloc[0]
        kind, text, sub = tone(r)
        fg, bg = TONE[kind]
        ax.add_patch(FancyBboxPatch((x[3] + 0.22, y + 0.17), x[4] - x[3] - 0.44, 0.61, boxstyle="round,pad=0,rounding_size=0.14", color=bg, lw=0))
        ax.text((x[3] + x[4]) / 2, y + 0.56, text, fontsize=14.5, fontweight="bold", color=fg, va="center", ha="center")
        ax.text((x[3] + x[4]) / 2, y + 0.30, sub, fontsize=9.5, color=fg, va="center", ha="center")
    ax.text(x[0], y - 0.42, note, fontsize=10, color=MUTED, va="center")
    fig.savefig(path, dpi=200, facecolor="white"); plt.close(fig)

def change(worse_when_up, dunit, flat_text=None):
    def f(r):
        d, lo, hi, pct = r["차이"], r["하한"], r["상한"], r["변화율(%)"]
        ci = f"99% 신뢰구간 [{lo:+.1f}, {hi:+.1f}]"
        if flat_text and abs(pct) < 0.5:
            return "flat", flat_text, f"차이 {d:+.2f}{dunit}"
        arrow = "▲" if d > 0 else "▼"
        kind = "bad" if (d > 0) == worse_when_up else "good"
        return kind, f"{arrow} {abs(d):.1f}{dunit}  ({pct:+.0f}%)", ci
    return f

draw("results/tobe1_table.png", "TO-BE1: 2대 분리 큐", "TO-BE1 · 줄을 키오스크마다 따로 서면",
     "1,000회 반복 평균 ± 99% 신뢰구간 반폭 · 같은 시드끼리 짝지어 비교",
     [("평균 대기(초)", "평균 대기", "초", "초", change(True, "초"), False),
      ("대기 발생률(%)", "대기 발생률", "%", "%p", change(True, "%p"), False),
      ("이용률(%)", "이용률", "%", "%p", change(False, "%p", "차이 없음"), False),
      ("기다린 고객의 평균 대기(초)", "기다린 고객의 평균 대기", "초", "초", change(True, "초"), True),
      ("최대 대기(초)", "최대 대기", "초", "초", change(True, "초"), True)],
     "기다린 고객의 평균 대기: 기다린 고객이 없는 실행(1,000회 중 49회)은 제외 · 최대 대기: 실행 1회의 최댓값을 평균")
draw("results/tobe2_table.png", "TO-BE2: 3대 단일 큐", "TO-BE2 · 키오스크를 1대 늘리면",
     "1,000회 반복 평균 ± 99% 신뢰구간 반폭 · 같은 시드끼리 짝지어 비교",
     [("평균 대기(초)", "평균 대기", "초", "초", change(True, "초"), False),
      ("대기 발생률(%)", "대기 발생률", "%", "%p", change(True, "%p"), False),
      ("이용률(%)", "이용률", "%", "%p", change(False, "%p"), False)],
     "이용률 하락 = 키오스크가 비어 있는 시간 증가 (3대일 때 전체 시간의 약 75%가 유휴)")
