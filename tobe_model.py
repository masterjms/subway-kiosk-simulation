# ==============================================================================
#  Subway 천안단국대점 키오스크 대기열 TO-BE 모델
#  - asis_model.py의 입력 통계와 난수 생성기를 그대로 가져와 쓴다.
#    (같은 폴더에 asis_model.py, subway_data_179R.xlsx 가 있어야 한다)
#  - 비교 대상
#        AS-IS : 2대, 단일 큐  (한 줄로 서서 먼저 비는 키오스크로 감)
#        TO-BE1: 2대, 분리 큐  (키오스크마다 따로 줄을 섬)
#        TO-BE2: 3대, 단일 큐  (1대 증설)
#  - 비교 지표: 평균 대기시간, 대기 발생률, 이용률
#
#  구성
#    1. 설정값
#       (함수·클래스 이름은 AS-IS와 겹치지 않게 tobe_ 를 붙였다)
#    2. 시뮬레이션 모델 (고객 Process, 고객 생성기 Process)
#    3. 반복 실행
#    4. 결과 정리: 시나리오별 99% 신뢰구간, AS-IS와의 대응 비교
#    5. 그래프
# ==============================================================================

import os
import numpy as np
import pandas as pd
import simpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# AS-IS 모델에서 입력 통계와 난수 생성기를 가져온다.
#   - 파일로 실행할 때 : 같은 폴더의 asis_model.py 를 import
#   - 노트북(Colab)에서 AS-IS 코드를 앞 셀에서 이미 실행했을 때 : 그 셀에서 정의된 이름을 그대로 사용
try:
    from asis_model import (
        SIM_TIME, NUM_REPLICATION, CONF_LEVEL, BASE_SEED, RESULT_DIR,
        RandomStreams, gen_long_gap, gen_short_gap, gen_rush_start, gen_run_length,
        gen_is_group, gen_service_time,
        time_average, confidence_interval, replicate,
    )
except ModuleNotFoundError:
    if "gen_long_gap" not in globals():
        raise ModuleNotFoundError(
            "asis_model 을 찾을 수 없습니다. asis_model.py 를 같은 폴더(Colab은 /content)에 올리거나, "
            "AS-IS 코드 셀을 먼저 실행하세요.")


# ------------------------------------------------------------------------------
# 1. 설정값
#    (이름, 키오스크 대수, 줄 서는 방식)
# ------------------------------------------------------------------------------
BASE_NAME = "AS-IS: 2대 단일 큐"
SCENARIOS = [
    (BASE_NAME,              2, "single"),
    ("TO-BE1: 2대 분리 큐",  2, "separate"),
    ("TO-BE2: 3대 단일 큐",  3, "single"),
]
METRICS = ["평균 대기(초)", "대기 발생률(%)", "이용률(%)",
           "기다린 고객의 평균 대기(초)", "최대 대기(초)"]


# ------------------------------------------------------------------------------
# 2. 시뮬레이션 모델
# ------------------------------------------------------------------------------
class TobeMonitor:
    """고객별 시각 기록과, 사건이 일어난 시점의 사용 중 키오스크 수 기록"""
    def __init__(self):
        self.log = []       # (고객번호, 도착, 서비스 시작, 종료)
        self.trace = []     # (시각, 사용 중 키오스크 수 합계)

    def record_state(self, env, kiosks):
        self.trace.append((env.now, sum(k.count for k in kiosks)))


def choose_kiosk(kiosks):
    """줄을 고른다: (사용 중 + 대기 중) 인원이 가장 적은 키오스크. 같으면 앞 번호.
       단일 큐에서는 자원이 1개뿐이므로 항상 그 자원이 선택된다."""
    return min(kiosks, key=lambda k: k.count + len(k.queue))


def tobe_customer(env, cust_id, kiosks, streams, monitor):
    """고객 Process: 도착 -> 줄 선택 -> 키오스크 요청 -> (대기) -> 주문·결제 -> 반납
       유형과 서비스시간은 도착 시점에 정한다. 이렇게 하면 시나리오가 달라져도
       같은 번호의 고객은 같은 서비스시간을 갖는다 (공통 난수)."""
    arrival_time = env.now
    is_group = gen_is_group(streams.cust_type)
    service_time = gen_service_time(streams.service, is_group)

    kiosk = choose_kiosk(kiosks)              # 분리 큐: 한 번 선 줄은 바꾸지 않는다
    request = kiosk.request()
    yield request                             # 키오스크를 배정받을 때까지 대기
    start_time = env.now
    monitor.record_state(env, kiosks)

    yield env.timeout(service_time)           # 주문·결제

    kiosk.release(request)
    monitor.record_state(env, kiosks)
    monitor.log.append((cust_id, arrival_time, start_time, env.now))


def tobe_customer_generator(env, kiosks, streams, monitor):
    """고객 생성기 Process (AS-IS와 같다)
       평상 구간: 긴 간격으로 1명 도착
       혼잡 구간: 확률 P_RUSH로 시작, 짧은 간격으로 몇 명이 이어서 도착"""
    cust_id = 0
    while True:
        yield env.timeout(gen_long_gap(streams.long_gap))
        if env.now >= SIM_TIME:
            return
        cust_id += 1
        env.process(tobe_customer(env, cust_id, kiosks, streams, monitor))

        if gen_rush_start(streams.rush):
            for _ in range(gen_run_length(streams.run_len)):
                yield env.timeout(gen_short_gap(streams.short_gap))
                if env.now >= SIM_TIME:
                    return
                cust_id += 1
                env.process(tobe_customer(env, cust_id, kiosks, streams, monitor))


def run_tobe(seed, num_kiosk, queue_type):
    """1회 실행. SIM_TIME까지 도착한 고객이 모두 서비스를 마칠 때까지 진행한다."""
    env = simpy.Environment()
    if queue_type == "single":
        kiosks = [simpy.Resource(env, capacity=num_kiosk)]                     # 줄 1개, 서버 여러 대
    else:
        kiosks = [simpy.Resource(env, capacity=1) for _ in range(num_kiosk)]   # 키오스크마다 줄 1개
    streams = RandomStreams(seed)
    monitor = TobeMonitor()
    env.process(tobe_customer_generator(env, kiosks, streams, monitor))
    env.run()

    wait = np.array([start - arrive for _, arrive, start, _ in sorted(monitor.log)])
    return {
        "평균 대기(초)":  wait.mean(),
        "대기 발생률(%)": (wait > 0).mean() * 100,
        "이용률(%)":      time_average(monitor.trace, 1, SIM_TIME) / num_kiosk * 100,
        # 평균만으로는 보이지 않는 차이를 보기 위한 지표 (강의자료 7장: 평균 외의 성능 척도)
        # 기다린 고객이 한 명도 없는 실행에서는 값이 없으므로 NaN으로 두고 집계에서 제외한다
        "기다린 고객의 평균 대기(초)": wait[wait > 0].mean() if (wait > 0).any() else np.nan,
        "최대 대기(초)":  wait.max(),
    }


# ------------------------------------------------------------------------------
# 3. 반복 실행
#    모든 시나리오가 같은 시드(BASE_SEED + r)를 쓴다 -> r번째 실행끼리 짝지어 비교할 수 있다.
# ------------------------------------------------------------------------------
def replicate_scenario(num_kiosk, queue_type, num_rep=NUM_REPLICATION):
    rows = [run_tobe(BASE_SEED + r, num_kiosk, queue_type) for r in range(num_rep)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# 4. 결과 정리
# ------------------------------------------------------------------------------
def summarize(results):
    """시나리오별 평균과 99% 신뢰구간 반폭"""
    rows = []
    for name, rep in results.items():
        for col in METRICS:
            x = rep[col].dropna()                      # 값이 없는 실행 제외
            rows.append({"시나리오": name, "지표": col, "실행 수": len(x),
                         "평균": x.mean(), "반폭": confidence_interval(x)})
    return pd.DataFrame(rows)


def compare(results):
    """AS-IS와의 대응 비교 (paired-t)
       같은 시드의 실행끼리 차이를 구하고, 차이의 평균에 대한 신뢰구간을 계산한다.
       구간이 0을 포함하지 않으면 차이가 유의하다."""
    rows = []
    for name, rep in results.items():
        if name == BASE_NAME:
            continue
        for col in METRICS:
            pair = pd.DataFrame({"base": results[BASE_NAME][col], "tobe": rep[col]}).dropna()
            base = pair["base"].to_numpy()             # 두 시나리오 모두 값이 있는 실행만 짝지음
            diff = pair["tobe"].to_numpy() - base
            mean, half = diff.mean(), confidence_interval(diff)
            rows.append({"시나리오": name, "지표": col,
                         "AS-IS": results[BASE_NAME][col].mean(), "TO-BE": rep[col].mean(),
                         "차이": mean, "하한": mean - half, "상한": mean + half,
                         "변화율(%)": mean / base.mean() * 100,
                         "판정": "차이 없음" if mean - half <= 0 <= mean + half else "차이 있음"})
    return pd.DataFrame(rows)


def show(summary_table, compare_table):
    print(f"\n[시나리오별 결과]  {NUM_REPLICATION}회 반복, 평균 ± {CONF_LEVEL * 100:.0f}% 신뢰구간 반폭")
    for name, g in summary_table.groupby("시나리오", sort=False):
        print(f"  {name}")
        for _, r in g.iterrows():
            print(f"      {r['지표']:<12}{r['평균']:>8.2f} ± {r['반폭']:.2f}")

    print(f"\n[AS-IS와의 차이]  (TO-BE - AS-IS), {CONF_LEVEL * 100:.0f}% 신뢰구간")
    for name, g in compare_table.groupby("시나리오", sort=False):
        print(f"  {name}")
        for _, r in g.iterrows():
            print(f"      {r['지표']:<12}{r['AS-IS']:>7.2f} -> {r['TO-BE']:>6.2f}   차이 {r['차이']:>7.2f}"
                  f"  [{r['하한']:>7.2f}, {r['상한']:>7.2f}]  ({r['변화율(%)']:>+6.1f}%)  {r['판정']}")


# ------------------------------------------------------------------------------
# 5. 그래프
# ------------------------------------------------------------------------------
def plot_compare(summary_table):
    labels = ["2 kiosks\nsingle queue\n(AS-IS)", "2 kiosks\nseparate queues", "3 kiosks\nsingle queue"]
    titles = ["Mean wait (s)", "Customers who waited (%)", "Utilization (%)"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, col, title in zip(ax, METRICS, titles):
        t = summary_table[summary_table["지표"] == col]
        bars = a.bar(labels, t["평균"], yerr=t["반폭"], capsize=4,
                     color=["#009140", "#FFC600", "#9AA5B1"])
        a.bar_label(bars, fmt="%.1f", padding=3)
        a.set_title(title)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "tobe_compare.png"), dpi=130)
    plt.close()


# ------------------------------------------------------------------------------
# 실행
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)
    # 점검: 2대 단일 큐로 실행하면 AS-IS 모델과 같은 결과가 나와야 한다
    same = np.allclose(replicate(50)["평균 대기(초)"],
                       replicate_scenario(2, "single", 50)["평균 대기(초)"])
    print(f"\n[점검] 2대 단일 큐에서 AS-IS 모델과 결과 일치 (50회): {same}")

    results = {name: replicate_scenario(num_kiosk, queue_type)
               for name, num_kiosk, queue_type in SCENARIOS}
    summary_table = summarize(results)
    compare_table = compare(results)
    show(summary_table, compare_table)

    summary_table.to_csv(os.path.join(RESULT_DIR, "tobe_summary.csv"), index=False, encoding="utf-8-sig")
    compare_table.to_csv(os.path.join(RESULT_DIR, "tobe_compare.csv"), index=False, encoding="utf-8-sig")
    plot_compare(summary_table)
