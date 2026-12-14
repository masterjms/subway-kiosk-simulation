# ==============================================================================
#  Subway 천안단국대점 키오스크 대기열 AS-IS 모델
#  - Multi-server single queue (키오스크 2대, 단일 대기열, FIFO)
#  - 종료형 시뮬레이션: 12:00 ~ 13:30 (5,400초), 시작 상태는 대기 없음
#  - 시간 단위: 초
#
#  구성
#    1. 설정값
#    2. 데이터 불러오기
#    3. 입력 통계 (난수 생성기에 쓸 모수 추정)
#    4. 난수 생성기
#    5. 난수 생성기 점검 (생성값이 관측 통계를 재현하는지)
#    6. 시뮬레이션 모델 (고객 Process, 고객 생성기 Process)
#    7. 1회 실행: 로그 출력과 그래프
#    8. 반복 실행: 99% 신뢰구간
#    9. 검증: 실측값과 비교
# ==============================================================================

import math
import os
import numpy as np
import pandas as pd
import scipy.stats as st
import simpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------------------------------------------------------------------
# 1. 설정값
# ------------------------------------------------------------------------------
DATA_FILE      = "data/subway_data_179R.xlsx"   # 현장 관측 기록
RESULT_DIR     = "results"                      # 결과 파일 저장 폴더
NUM_KIOSK      = 2                         # 키오스크 대수 (AS-IS)
SIM_TIME       = 90 * 60                   # 관측 시간 12:00~13:30 (초)
NUM_REPLICATION = 1000                     # 반복 실행 횟수
CONF_LEVEL     = 0.99                      # 출력 신뢰수준
BASE_SEED      = 20261123                  # 난수 시드 (재현용)

SHORT_LIMIT    = 70.0   # 도착간격이 이 값 미만이면 "짧은 간격(혼잡 구간)"으로 분류 (초)
LONG_SHIFT     = 69.0   # 긴 간격의 위치모수 γ. 긴 간격의 최소 관측값(70초) 바로 아래로 둠


# ------------------------------------------------------------------------------
# 2. 데이터 불러오기
# ------------------------------------------------------------------------------
data = pd.read_excel(DATA_FILE)
data["day"]  = data["날짜"].dt.strftime("%m-%d")
data["ia"]   = data["도착간격(초)"]            # 일자별 첫 고객은 NaN
data["svc"]  = data["서비스시간(초)"]
data["wait"] = data["대기시간(초)"]

ia_all   = data["ia"].dropna().to_numpy()
ia_short = ia_all[ia_all <  SHORT_LIMIT]      # 혼잡 구간의 도착간격
ia_long  = ia_all[ia_all >= SHORT_LIMIT]      # 평상 구간의 도착간격
svc_solo  = data.loc[data["방문유형"] == "1인",  "svc"].to_numpy()
svc_group = data.loc[data["방문유형"] == "일행", "svc"].to_numpy()


# ------------------------------------------------------------------------------
# 3. 입력 통계 (난수 생성기에 쓸 모수 추정)
#    - 연속형: 최대우도법(MLE)으로 모수 추정, KS 검정으로 적합 확인
#    - 이산형: 관측 비율(경험분포)
# ------------------------------------------------------------------------------
def summary(x):
    """표본 요약: 개수, 평균, 표준편차, 변동계수"""
    x = np.asarray(x, dtype=float)
    return len(x), x.mean(), x.std(ddof=1), x.std(ddof=1) / x.mean()

# 3-1. 서비스시간: 방문유형별 감마분포 (위치모수 0 고정)
SOLO_SHAPE,  _, SOLO_SCALE  = st.gamma.fit(svc_solo,  floc=0)
GROUP_SHAPE, _, GROUP_SCALE = st.gamma.fit(svc_group, floc=0)
P_GROUP = len(svc_group) / len(data)          # 일행 비율
ks_solo  = st.kstest(svc_solo,  "gamma", args=(SOLO_SHAPE,  0, SOLO_SCALE)).pvalue
ks_group = st.kstest(svc_group, "gamma", args=(GROUP_SHAPE, 0, GROUP_SCALE)).pvalue

# 3-2. 짧은 도착간격(혼잡 구간): 감마분포, 생성 시 SHORT_LIMIT 미만으로 절단
SHORT_SHAPE, _, SHORT_SCALE = st.gamma.fit(ia_short, floc=0)
ks_short = st.kstest(ia_short, "gamma", args=(SHORT_SHAPE, 0, SHORT_SCALE)).pvalue

# 3-3. 긴 도착간격(평상 구간): 이동 지수분포  X = γ + Exp(β)
#      (X - γ)의 변동계수가 1에 가까우면 지수분포가 타당. β의 MLE는 표본평균.
long_excess = ia_long - LONG_SHIFT
LONG_MEAN   = long_excess.mean()
ks_long = st.kstest(long_excess, "expon", args=(0, LONG_MEAN)).pvalue

# 3-4. 혼잡 구간의 구조 (일자별로 도착 순서를 따라가며 센다)
#      - 기회: 긴 간격으로 도착한 고객(또는 그 날의 첫 고객) 1명마다 혼잡 구간이 시작될 수 있음
#      - 묶음: 그 뒤에 짧은 간격으로 연달아 도착한 고객 수
num_chance = 0
run_lengths = []
for _, day_rows in data.groupby("day"):
    is_short = (day_rows["ia"] < SHORT_LIMIT).to_numpy()   # NaN(첫 고객)은 False
    i = 0
    while i < len(is_short):
        if is_short[i]:                 # 묶음 안의 고객은 아래에서 이미 셈
            i += 1
            continue
        num_chance += 1
        j = i + 1
        while j < len(is_short) and is_short[j]:
            j += 1
        if j - (i + 1) > 0:
            run_lengths.append(j - (i + 1))
        i = j

P_RUSH    = len(run_lengths) / num_chance     # 혼잡 구간 시작 확률
RUN_VALUE = np.array(sorted(set(run_lengths)))                           # 연속 도착 수
RUN_PROB  = np.array([run_lengths.count(v) for v in RUN_VALUE]) / len(run_lengths)
RUN_CDF   = np.cumsum(RUN_PROB)

print("=" * 78)
print("[입력 통계]")
print(f"{'변수':<18}{'n':>5}{'평균':>9}{'표준편차':>9}{'CV':>7}   분포(모수)                KS p")
n, m, s, cv = summary(svc_solo)
print(f"{'서비스시간 1인':<16}{n:>5}{m:>10.1f}{s:>11.1f}{cv:>8.2f}   감마({SOLO_SHAPE:.2f}, {SOLO_SCALE:.2f})        {ks_solo:.3f}")
n, m, s, cv = summary(svc_group)
print(f"{'서비스시간 일행':<16}{n:>5}{m:>10.1f}{s:>11.1f}{cv:>8.2f}   감마({GROUP_SHAPE:.2f}, {GROUP_SCALE:.2f})        {ks_group:.3f}")
n, m, s, cv = summary(ia_short)
print(f"{'짧은 도착간격':<17}{n:>5}{m:>10.1f}{s:>11.1f}{cv:>8.2f}   감마({SHORT_SHAPE:.2f}, {SHORT_SCALE:.2f})        {ks_short:.3f}")
n, m, s, cv = summary(ia_long)
n2, m2, s2, cv2 = summary(long_excess)
print(f"{'긴 도착간격':<18}{n:>5}{m:>10.1f}{s:>11.1f}{cv:>8.2f}   {LONG_SHIFT:.0f} + 지수({LONG_MEAN:.1f})        {ks_long:.3f}")
print(f"   (긴 간격 - {LONG_SHIFT:.0f}) 의 CV = {cv2:.2f}  -> 1에 가까우므로 지수분포 가정")
print(f"일행 비율                 = {P_GROUP:.3f}  ({len(svc_group)}/{len(data)})")
print(f"혼잡 구간 시작 확률       = {P_RUSH:.3f}  ({len(run_lengths)}회 / 기회 {num_chance}회)")
print("혼잡 구간의 연속 도착 수  = " + ", ".join(f"{v}명:{p:.3f}" for v, p in zip(RUN_VALUE, RUN_PROB)))


# ------------------------------------------------------------------------------
# 4. 난수 생성기
#    - 용도별로 난수열(stream)을 분리한다. 같은 시드에서는 대수가 달라져도
#      같은 고객 흐름이 생성되므로 TO-BE 시나리오를 같은 조건에서 비교할 수 있다.
#    - 역함수가 식으로 구해지는 분포(지수, 이산)는 역변환법을 직접 구현한다.
#    - 감마분포는 역함수를 식으로 쓸 수 없어 numpy의 감마 난수 생성기를 사용한다.
# ------------------------------------------------------------------------------
class RandomStreams:
    def __init__(self, seed):
        children = np.random.SeedSequence(seed).spawn(6)
        self.long_gap, self.short_gap, self.rush, self.run_len, self.cust_type, self.service = \
            [np.random.default_rng(c) for c in children]


def gen_long_gap(rng):
    """긴 도착간격: 이동 지수분포. 역변환법  X = γ - β ln(1 - U)"""
    u = rng.random()
    return LONG_SHIFT - LONG_MEAN * math.log(1.0 - u)


def gen_short_gap(rng):
    """짧은 도착간격: 감마분포를 (0, SHORT_LIMIT) 구간으로 절단 (범위를 벗어나면 다시 뽑음)"""
    while True:
        x = rng.gamma(SHORT_SHAPE, SHORT_SCALE)
        if x < SHORT_LIMIT:
            return x


def gen_rush_start(rng):
    """혼잡 구간이 시작되는가: U < P_RUSH 이면 시작"""
    return rng.random() < P_RUSH


def gen_run_length(rng):
    """혼잡 구간의 연속 도착 수: 이산 역변환법 (U 이상이 되는 첫 누적확률의 값)"""
    u = rng.random()
    for value, cum_prob in zip(RUN_VALUE, RUN_CDF):
        if u <= cum_prob:
            return int(value)
    return int(RUN_VALUE[-1])


def gen_is_group(rng):
    """일행 여부: U < P_GROUP 이면 일행"""
    return rng.random() < P_GROUP


def gen_service_time(rng, is_group):
    """서비스시간: 방문유형별 감마분포"""
    if is_group:
        return rng.gamma(GROUP_SHAPE, GROUP_SCALE)
    return rng.gamma(SOLO_SHAPE, SOLO_SCALE)


# ------------------------------------------------------------------------------
# 5. 난수 생성기 점검
#    생성한 값의 통계가 관측 통계와 같은지 확인한다 (모델 실행 전 단계의 확인).
# ------------------------------------------------------------------------------
def check_generators(num_sample=100_000):
    rs = RandomStreams(BASE_SEED + 999)
    gen = {
        "서비스시간 1인":  [gen_service_time(rs.service, False) for _ in range(num_sample)],
        "서비스시간 일행": [gen_service_time(rs.service, True)  for _ in range(num_sample)],
        "짧은 도착간격":   [gen_short_gap(rs.short_gap)         for _ in range(num_sample)],
        "긴 도착간격":     [gen_long_gap(rs.long_gap)           for _ in range(num_sample)],
    }
    obs = {"서비스시간 1인": svc_solo, "서비스시간 일행": svc_group,
           "짧은 도착간격": ia_short, "긴 도착간격": ia_long}
    print("\n[난수 생성기 점검]  생성 표본 수 =", num_sample)
    print(f"{'변수':<16}{'관측 평균':>10}{'생성 평균':>10}{'관측 표준편차':>12}{'생성 표준편차':>12}")
    for name in gen:
        _, om, osd, _ = summary(obs[name])
        _, gm, gsd, _ = summary(gen[name])
        print(f"{name:<14}{om:>12.1f}{gm:>13.1f}{osd:>15.1f}{gsd:>16.1f}")
    rush  = np.mean([gen_rush_start(rs.rush) for _ in range(num_sample)])
    group = np.mean([gen_is_group(rs.cust_type) for _ in range(num_sample)])
    runs  = np.array([gen_run_length(rs.run_len) for _ in range(num_sample)])
    print(f"혼잡 구간 시작 확률: 관측 {P_RUSH:.3f} / 생성 {rush:.3f}")
    print(f"일행 비율          : 관측 {P_GROUP:.3f} / 생성 {group:.3f}")
    print(f"연속 도착 수 평균  : 관측 {np.mean(run_lengths):.2f} / 생성 {runs.mean():.2f}")


# ------------------------------------------------------------------------------
# 6. 시뮬레이션 모델
# ------------------------------------------------------------------------------
class Monitor:
    """고객별 시각 기록과, 사건이 일어난 시점의 대기열 길이·사용 중 키오스크 수 기록"""
    def __init__(self):
        self.log = []       # (고객번호, 유형, 도착, 서비스 시작, 종료)
        self.trace = []     # (시각, 대기열 길이, 사용 중 키오스크 수)

    def record_state(self, env, kiosk):
        self.trace.append((env.now, len(kiosk.queue), kiosk.count))


def customer(env, cust_id, kiosk, streams, monitor):
    """고객 Process: 도착 -> 키오스크 요청 -> (대기) -> 주문·결제 -> 반납"""
    arrival_time = env.now
    is_group = gen_is_group(streams.cust_type)

    request = kiosk.request()                 # 키오스크 요청. 2대 모두 사용 중이면 대기열에 들어감
    monitor.record_state(env, kiosk)
    yield request                             # 키오스크를 배정받을 때까지 대기
    start_time = env.now
    monitor.record_state(env, kiosk)

    service_time = gen_service_time(streams.service, is_group)
    yield env.timeout(service_time)           # 주문·결제 (첫 터치 ~ 영수증)

    kiosk.release(request)                    # 키오스크 반납 -> 대기열 맨 앞 고객이 사용
    monitor.record_state(env, kiosk)
    monitor.log.append((cust_id, "일행" if is_group else "1인",
                        arrival_time, start_time, env.now))


def customer_generator(env, kiosk, streams, monitor):
    """고객 생성기 Process
       평상 구간: 긴 간격으로 1명 도착
       혼잡 구간: 확률 P_RUSH로 시작, 짧은 간격으로 몇 명이 이어서 도착
       SIM_TIME 이후에는 새 고객을 만들지 않는다."""
    cust_id = 0
    while True:
        yield env.timeout(gen_long_gap(streams.long_gap))
        if env.now >= SIM_TIME:
            return
        cust_id += 1
        env.process(customer(env, cust_id, kiosk, streams, monitor))

        if gen_rush_start(streams.rush):
            for _ in range(gen_run_length(streams.run_len)):
                yield env.timeout(gen_short_gap(streams.short_gap))
                if env.now >= SIM_TIME:
                    return
                cust_id += 1
                env.process(customer(env, cust_id, kiosk, streams, monitor))


def time_average(trace, column, end_time):
    """계단 함수의 시간 평균: (1/T) ∫ f(t) dt,  구간 [0, end_time]"""
    area, prev_t, prev_v = 0.0, 0.0, 0
    for row in trace:
        t = min(row[0], end_time)
        area += prev_v * (t - prev_t)
        prev_t, prev_v = t, row[column]
        if row[0] >= end_time:
            break
    area += prev_v * (end_time - prev_t)
    return area / end_time


def run_once(seed, num_kiosk=NUM_KIOSK):
    """1회 실행. SIM_TIME까지 도착한 고객이 모두 서비스를 마칠 때까지 진행한다."""
    env = simpy.Environment()
    kiosk = simpy.Resource(env, capacity=num_kiosk)
    streams = RandomStreams(seed)
    monitor = Monitor()
    env.process(customer_generator(env, kiosk, streams, monitor))
    env.run()

    log = sorted(monitor.log)
    wait = np.array([start - arrive for _, _, arrive, start, _ in log])
    result = {
        "고객 수":            len(log),
        "평균 대기(초)":      wait.mean(),
        "대기 발생률(%)":     (wait > 0).mean() * 100,
        "최대 대기(초)":      wait.max(),
        "평균 대기열 길이":   time_average(monitor.trace, 1, SIM_TIME),
        "이용률(%)":          time_average(monitor.trace, 2, SIM_TIME) / num_kiosk * 100,
    }
    return result, log, monitor.trace


# ------------------------------------------------------------------------------
# 7. 1회 실행: 로그 출력과 그래프
# ------------------------------------------------------------------------------
def clock(sec):
    """시뮬레이션 시각(초)을 12:00 기준 시:분:초로 표시"""
    sec = int(round(sec))
    return f"{12 + sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def show_single_run(seed):
    result, log, trace = run_once(seed)
    print("\n[1회 실행 로그]  (앞 15명)")
    print(f"{'번호':>4}{'유형':>5}{'도착':>11}{'서비스 시작':>12}{'종료':>10}{'대기(초)':>9}{'서비스(초)':>10}")
    for cust_id, kind, arrive, start, leave in log[:15]:
        print(f"{cust_id:>5}{kind:>6}{clock(arrive):>12}{clock(start):>12}{clock(leave):>12}"
              f"{start - arrive:>9.0f}{leave - start:>11.0f}")
    print("1회 실행 결과: " + ", ".join(f"{k} {v:.1f}" for k, v in result.items()))

    t = [row[0] / 60 for row in trace]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].step(t, [row[1] for row in trace], where="post", color="#2B6FDB")
    ax[0].set_ylabel("Queue length")
    ax[0].set_title("AS-IS (2 kiosks, single queue): one replication")
    ax[1].step(t, [row[2] for row in trace], where="post", color="#E8743B")
    ax[1].set_ylabel("Kiosks in use")
    ax[1].set_xlabel("Time from 12:00 (min)")
    ax[1].set_yticks(range(NUM_KIOSK + 1))
    ax[1].axvline(SIM_TIME / 60, color="gray", linestyle="--", linewidth=1)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "asis_single_run.png"), dpi=130)
    plt.close()


# ------------------------------------------------------------------------------
# 8. 반복 실행: 99% 신뢰구간
# ------------------------------------------------------------------------------
def replicate(num_rep=NUM_REPLICATION, num_kiosk=NUM_KIOSK):
    rows = [run_once(BASE_SEED + r, num_kiosk)[0] for r in range(num_rep)]
    return pd.DataFrame(rows)


def confidence_interval(x, level=CONF_LEVEL):
    """평균의 신뢰구간 반폭: t(n-1, 1-α/2) · s / √n"""
    x = np.asarray(x, dtype=float)
    return st.t.ppf(1 - (1 - level) / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))


def show_replication(rep):
    print(f"\n[반복 실행 결과]  {len(rep)}회, {CONF_LEVEL * 100:.0f}% 신뢰구간")
    print(f"{'지표':<16}{'평균':>9}{'반폭':>9}{'하한':>9}{'상한':>9}")
    for col in rep.columns:
        mean, half = rep[col].mean(), confidence_interval(rep[col])
        print(f"{col:<14}{mean:>10.2f}{half:>10.2f}{mean - half:>10.2f}{mean + half:>10.2f}")


# ------------------------------------------------------------------------------
# 9. 검증: 실측값과 비교
#    실측은 6일(= 6회 실행에 해당), 시뮬레이션은 NUM_REPLICATION회.
#    두 평균의 차이에 대한 신뢰구간(Welch)이 0을 포함하면 차이가 유의하지 않다.
# ------------------------------------------------------------------------------
def observed_by_day():
    rows = []
    for _, g in data.groupby("day"):
        rows.append({
            "고객 수":        len(g),
            "평균 대기(초)":  g["wait"].mean(),
            "대기 발생률(%)": (g["wait"] > 0).mean() * 100,
            "최대 대기(초)":  g["wait"].max(),
            "이용률(%)":      g["svc"].sum() / (NUM_KIOSK * SIM_TIME) * 100,
        })
    return pd.DataFrame(rows)


def validate(rep):
    obs = observed_by_day()
    print(f"\n[검증]  실측 {len(obs)}일 vs 시뮬레이션 {len(rep)}회,  차이의 {CONF_LEVEL * 100:.0f}% 신뢰구간")
    print(f"{'지표':<16}{'실측 평균':>9}{'모델 평균':>10}{'차이':>8}{'  신뢰구간':>20}   판정")
    for col in obs.columns:
        o, s = obs[col].to_numpy(dtype=float), rep[col].to_numpy(dtype=float)
        diff = s.mean() - o.mean()
        vo, vs = o.var(ddof=1) / len(o), s.var(ddof=1) / len(s)
        dof = (vo + vs) ** 2 / (vo ** 2 / (len(o) - 1) + vs ** 2 / (len(s) - 1))
        half = st.t.ppf(1 - (1 - CONF_LEVEL) / 2, dof) * math.sqrt(vo + vs)
        verdict = "차이 없음" if diff - half <= 0 <= diff + half else "차이 있음"
        print(f"{col:<14}{o.mean():>10.2f}{s.mean():>11.2f}{diff:>9.2f}"
              f"   [{diff - half:>8.2f}, {diff + half:>7.2f}]   {verdict}")
    print(f"(참고) 실측 전체 179건: 평균 대기 {data['wait'].mean():.1f}초, "
          f"대기 발생률 {(data['wait'] > 0).mean() * 100:.1f}%, 최대 대기 {data['wait'].max():.0f}초")


# ------------------------------------------------------------------------------
# 실행
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)
    check_generators()
    show_single_run(BASE_SEED)
    replications = replicate()
    show_replication(replications)
    validate(replications)
    replications.to_csv(os.path.join(RESULT_DIR, "asis_replications.csv"), index=False, encoding="utf-8-sig")
