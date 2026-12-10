#!/usr/bin/env python3
"""E6-3 -- can the July collection traces reproduce the 4.2 run verdict? (read-only demo)

Usage: python3 -I trace_verdict_check.py <traces dir> <platform_combo> [...]
       e.g.  gpu_combination_162 npu_combination_388

Input : traces/{gpu,npu}_combination_N.jsonl extracted from
        /home/msyu/trace_backup/full_collection_540_traces.tar.zst (never modified),
        repo B schedules/collection/collect_cpu_{gpu,npu}.yaml (read-only).
Output: JSON on stdout (one record per window). Nothing is written.

What the July trace has (timing_utils.log_inference @ repo B 69dffc4): one record per
completed request, written by the worker after postprocess+draw, with t_wall (epoch),
preprocess/inference/postprocess ms and wait_to_preprocess_ms. No drop, queue-full,
arrival or per-second row is recorded.

Window end (observation end): run stops at R + 200 s, R = run_id (truncated to the
second) + 0.5 s (same convention as 03_predictor_check/trace_scan.py, +-0.5 s).

Reconstruction attempted (repo A jsa_impl 23c2e31 formulas):
  e2e    = inference_time_ms + wait_to_preprocess_ms   (view_handlers.record_latency)
  ell_i  = mean e2e of completions in [tick - 0.2, tick] (_ELL_DELTA = 0.2), no reset
  L_SLO  = slo_ms, absent in July schedules -> code fallback 1000/infps
  v      = mean over views with ell_i of max(0, ell_i/L_SLO - 1)
  V      = mean of v over ticks in [tick - 3, tick] (_V_T_WINDOW = 3.0), 1 s ticks
  Ticks are synthetic: the July run wrote no 1 s rows, so the tick phase is assumed.
  arrival = t_wall - (pre + inf + post + wait)/1000, only for requests that completed.
"""
import json, sys, datetime
from pathlib import Path

import yaml

MOB = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")
SCHED = MOB / "xgboost_model/schedules/collection"
GEN = {"llama1b", "qwen2_vl"}          # generative views: not foreground
DELTA, TWIN, RUN_LEN, LAST = 0.2, 3.0, 200.0, 10.0


def load(trdir, key):
    pl, combo = key.split("_", 1)
    doc = yaml.safe_load(open(SCHED / f"collect_cpu_{pl}.yaml"))
    views = {b["display"]: b for b in doc[combo].values()}
    lines = [json.loads(l) for l in open(Path(trdir) / f"{key}.jsonl")]
    rid0 = sorted({d.get("run_id") for d in lines})[0]
    ev = [d for d in lines if d.get("run_id") == rid0 and d["kind"] == "inference"]
    R = datetime.datetime.strptime(rid0, "%Y%m%d_%H%M%S").timestamp() + 0.5
    return pl, combo, views, ev, R, rid0


def v_series(per, views, ticks):
    out, hist = [], []
    for tk in ticks:
        s, n, ell = 0.0, 0, {}
        for v, evs in per.items():
            xs = [e2e for (tw, e2e, _a) in evs if tk - DELTA <= tw <= tk]
            if not xs:
                continue
            li = sum(xs) / len(xs)
            lslo = 1000.0 / float(views[v]["infps"])
            ell[v] = round(li, 2)
            s += max(0.0, li / lslo - 1.0)
            n += 1
        hist.append((tk, s / n if n else 0.0))
        win = [x for (t, x) in hist if t >= tk - TWIN - 1e-9]
        out.append({"tick": tk, "ell_ms": ell, "v": s / n if n else 0.0, "V": sum(win) / len(win)})
    return out


def one(trdir, key):
    pl, combo, views, ev, R, rid0 = load(trdir, key)
    t_end = R + RUN_LEN
    t_beg = t_end - LAST
    fg = sorted(v for v, b in views.items() if b["model"] not in GEN)
    per = {v: [] for v in fg}
    for d in ev:
        if d["view"] not in per:
            continue
        svc = (d.get("preprocess_time_ms", 0.0) + d.get("inference_time_ms", 0.0)
               + d.get("postprocess_time_ms", 0.0)) / 1000.0
        wait = (d.get("wait_to_preprocess_ms") or 0.0)
        per[d["view"]].append((d["t_wall"], d["inference_time_ms"] + wait,
                               d["t_wall"] - svc - wait / 1000.0))
    # Record sufficiency: what exists is per-request events, not 1 s rows.
    last = sorted(d["t_wall"] for d in ev if t_beg <= d["t_wall"] <= t_end)
    pts = [t_beg] + last + [t_end]
    gaps = [b - a for a, b in zip(pts, pts[1:])]
    per_view_gap = {}
    for v in fg:
        ts = sorted(tw for (tw, _e, _a) in per[v] if t_beg <= tw <= t_end)
        p = [t_beg] + ts + [t_end]
        per_view_gap[v] = {"n_events": len(ts), "max_gap_s": round(max(b - a for a, b in zip(p, p[1:])), 3)}
    # Synthetic 1 s ticks ending at t_end (phase 0) plus phase sensitivity.
    ticks = [t_end - 13 + k for k in range(14)]
    ser = v_series(per, views, ticks)
    rows = [r for r in ser if r["tick"] > t_beg]
    phase = {}
    for ph in (0.0, 0.25, 0.5, 0.75):
        s2 = [r for r in v_series(per, views, [t - ph for t in ticks]) if r["tick"] > t_beg - ph]
        phase[str(ph)] = {"V_min": round(min(r["V"] for r in s2), 4), "V_max": round(max(r["V"] for r in s2), 4)}
    # Stalled-view check per tick: completions and (completed-only) arrivals in (tick-3, tick].
    stall = []
    for r in rows:
        tk = r["tick"]
        d = {}
        for v in fg:
            c = sum(1 for (tw, _e, _a) in per[v] if tk - 3.0 < tw <= tk)
            a = sum(1 for (_tw, _e, at) in per[v] if tk - 3.0 < at <= tk)
            d[v] = {"arr_completed_only": a, "done": c,
                    "state": ("done>0" if c > 0 else ("arr>0,done=0" if a > 0 else "arr=0,done=0 (미기록 도착 가능)"))}
        stall.append({"tick_minus_end": round(tk - t_end, 2), "views": d})
    return {
        "window": key, "run_id": rid0, "R": R, "t_end_minus_R": RUN_LEN,
        "foreground_views": {v: [views[v]["model"], views[v]["execution"], views[v]["infps"]] for v in fg},
        "generative_views": {v: [b["model"], b["execution"], b["infps"]] for v, b in views.items() if v not in fg},
        "metrics_rows_last10s": 0,
        "trace_events_last10s": len(last),
        "trace_max_gap_last10s_s": round(max(gaps), 3),
        "per_view_last10s": per_view_gap,
        "V_rows": [{"tick_minus_end": round(r["tick"] - t_end, 2), "v": round(r["v"], 4),
                    "V": round(r["V"], 4), "ell_ms": r["ell_ms"]} for r in rows],
        "V_phase_sensitivity": phase,
        "stall": stall,
        "drop_fields_in_trace": sorted({k for d in ev for k in d if "drop" in k or "full" in k}),
    }


if __name__ == "__main__":
    print(json.dumps([one(sys.argv[1], k) for k in sys.argv[2:]], indent=1, ensure_ascii=False))
