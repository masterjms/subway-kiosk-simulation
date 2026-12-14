# 추가 실험: (1) 오래 기다린 고객 수  (2) 수요 증가 시 2대와 3대의 평균 대기
# asis_model.py / tobe_model.py 의 입력 통계와 난수 생성기를 그대로 사용한다.
# 실행: 저장소 최상위 폴더에서  python analysis/extra_runs.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 최상위 폴더
import io, contextlib, json
with contextlib.redirect_stdout(io.StringIO()):
    import tobe_model as T
import numpy as np, pandas as pd, simpy
from asis_model import (RandomStreams, SIM_TIME, BASE_SEED, NUM_REPLICATION, confidence_interval, time_average,
                        gen_long_gap, gen_short_gap, gen_rush_start, gen_run_length)

def generator(env, kiosks, streams, monitor, demand):
    """tobe_customer_generator 와 같고, 모든 도착간격을 수요 배수로 나눈다"""
    cid = 0
    while True:
        yield env.timeout(gen_long_gap(streams.long_gap) / demand)
        if env.now >= SIM_TIME: return
        cid += 1; env.process(T.tobe_customer(env, cid, kiosks, streams, monitor))
        if gen_rush_start(streams.rush):
            for _ in range(gen_run_length(streams.run_len)):
                yield env.timeout(gen_short_gap(streams.short_gap) / demand)
                if env.now >= SIM_TIME: return
                cid += 1; env.process(T.tobe_customer(env, cid, kiosks, streams, monitor))

def run(seed, n, q, demand=1.0):
    env = simpy.Environment()
    ks = [simpy.Resource(env, capacity=n)] if q == "single" else [simpy.Resource(env, capacity=1) for _ in range(n)]
    m = T.TobeMonitor(); env.process(generator(env, ks, RandomStreams(seed), m, demand)); env.run()
    w = np.array([s - a for _, a, s, _ in m.log])
    return {"고객 수": len(w), "평균 대기": w.mean(), "대기 발생률": (w > 0).mean() * 100,
            "이용률": time_average(m.trace, 1, SIM_TIME) / n * 100,
            "1분 넘게(명)": (w > 60).sum(), "2분 넘게(명)": (w > 120).sum(), "3분 넘게(명)": (w > 180).sum(),
            "1분 초과(%)": (w > 60).mean() * 100}

def rep(n, q, demand=1.0):
    return pd.DataFrame([run(BASE_SEED + r, n, q, demand) for r in range(NUM_REPLICATION)])

out = {}
base, sep = rep(2, "single"), rep(2, "separate")
out["count"] = {c: {"asis": [base[c].mean(), confidence_interval(base[c])], "tobe1": [sep[c].mean(), confidence_interval(sep[c])],
                    "diff": [(sep[c] - base[c]).mean(), confidence_interval(sep[c] - base[c])]} for c in ["1분 넘게(명)", "2분 넘게(명)", "3분 넘게(명)"]}
out["check"] = [base["평균 대기"].mean(), sep["평균 대기"].mean()]
out["demand"] = []
for d in [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
    a, b = rep(2, "single", d), rep(3, "single", d); g = a["평균 대기"] - b["평균 대기"]
    row = {"배수": d, "고객 수": a["고객 수"].mean(), "2대 평균 대기": a["평균 대기"].mean(), "2대 반폭": confidence_interval(a["평균 대기"]),
           "3대 평균 대기": b["평균 대기"].mean(), "3대 반폭": confidence_interval(b["평균 대기"]), "단축": g.mean(), "단축 반폭": confidence_interval(g),
           "2대 이용률": a["이용률"].mean(), "3대 이용률": b["이용률"].mean(), "2대 1분 초과": a["1분 초과(%)"].mean(), "2대 대기 발생률": a["대기 발생률"].mean()}
    out["demand"].append(row); print({k: round(v, 1) for k, v in row.items()})
json.dump(out, open("results/extra_runs.json", "w"), ensure_ascii=False, indent=1)
print(out["check"], {k: [round(x, 2) for x in v["diff"]] for k, v in out["count"].items()})
