#!/usr/bin/env python3
"""JSA A2 -- per-window scan of the 540x2 collection traces (read-only).

Input : traces/{gpu,npu}_combination_N.jsonl extracted from
        /home/msyu/trace_backup/full_collection_540_traces.tar.zst (path given as argv[1]).
        Repo B jsonl / schedule YAML / meta (read-only).
Output: trace_scan.json next to this script (one compact record per window).

Window bounds: start_execution() stamps run_id = datetime.now() to the second, the
measurement window opens WARMUP_SECONDS=20 later and the run stops at 200 s
(schedule_executor_main: run_duration = duration 180 + warmup 20). run_id is truncated
to the second, so t0 = R + 0.5 + 20, t1 = R + 0.5 + 200 (+-0.5 s).
"""
import json, sys, os, datetime
from pathlib import Path
from multiprocessing import Pool

import yaml

HERE = Path(__file__).resolve().parent
MOB = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")
FC = MOB / "xgboost_model/full_collection_540"
SCHED = MOB / "xgboost_model/schedules/collection"
TR = Path(sys.argv[1])
W_NOM = 180.0
WARM = 20.0
DF = 3.0  # model_registry.DEADLINE_FACTOR at the collection commit


def load_sched(pl):
    doc = yaml.safe_load(open(SCHED / f"collect_cpu_{pl}.yaml"))
    meta = json.load(open(SCHED / f"collect_cpu_{pl}.yaml.meta.json"))
    return doc, meta


def scan(args):
    pl, combo, views_cfg = args
    fn = TR / f"{pl}_{combo}.jsonl"
    if not fn.exists():
        return {"platform": pl, "combo": combo, "missing": True}
    run_ids, loads = set(), {}
    per = {}
    tmin, tmax = 1e20, 0.0
    lines = [json.loads(line) for line in open(fn)]
    run_ids = {d.get("run_id") for d in lines}
    # A trace can hold a second, sub-second run that the executor starts after the
    # measured one stopped (collect_run kills it 2 s after the result file appears).
    # The measured run is the FIRST run_id; events of later run_ids are excluded.
    rid0 = sorted(run_ids)[0]
    n_other = sum(1 for d in lines if d.get("run_id") != rid0)
    for d in lines:
        if d.get("run_id") != rid0:
            continue
        t = d["t_wall"]; tmin = min(tmin, t); tmax = max(tmax, t)
        if d["kind"] == "model_load":
            loads[d["view"]] = (d["model"], d["device"], t)
            continue
        if d["kind"] != "inference":
            continue
        v = d["view"]
        pre, inf, post = d.get("preprocess_time_ms", 0.0), d.get("inference_time_ms", 0.0), d.get("postprocess_time_ms", 0.0)
        wait = d.get("wait_to_preprocess_ms", 0.0) or 0.0
        svc = (pre + inf + post) / 1000.0
        per.setdefault(v, {"model": d["model"], "device": d["device"], "ev": []})["ev"].append(
            (t, t - svc - wait / 1000.0, wait + pre + inf + post, svc, inf, d.get("tokens_per_s"), pre, post))
    R = datetime.datetime.strptime(rid0, "%Y%m%d_%H%M%S").timestamp() + 0.5
    t0, t1 = R + WARM, R + WARM + W_NOM
    out = {"platform": pl, "combo": combo, "run_ids": sorted(run_ids), "R": R,
           "n_events_other_run_ids": n_other, "t_first_minus_R": tmin - R, "t_last_minus_R": tmax - R, "views": {}}
    for v, cfg in views_cfg.items():
        model, dev, infps = cfg["model"], cfg["execution"], float(cfg["infps"])
        p = per.get(v)
        ev = p["ev"] if p else []
        comp = [e for e in ev if t0 <= e[0] <= t1]
        arr = [e for e in ev if t0 <= e[1] <= t1]
        dl = 1000.0 / infps * DF if infps > 0 else float("inf")
        on_time = sum(1 for e in comp if e[2] <= dl)
        offered = max(int(round(infps * W_NOM)), len(comp))
        busy = sum(e[3] for e in comp) / W_NOM
        tok = [e[5] for e in comp if e[5] is not None]
        lat_inf = sorted(e[4] for e in ev)
        waits = sorted(e[2] - e[3] * 1000.0 for e in comp)
        out["views"][v] = {
            "model": model, "exec": dev, "trace_model": p["model"] if p else None,
            "trace_device": p["device"] if p else None, "infps": infps,
            "n_trace_total": len(ev), "n_comp_win": len(comp), "n_arr_win": len(arr),
            "arr_ratio": (len(arr) / (infps * W_NOM)) if infps > 0 else None,
            "busy": busy, "on_time": on_time, "offered": offered,
            "miss_rate": (max(0, offered - on_time) / offered) if offered else 0.0,
            "tok_mean": (sum(tok) / len(tok)) if tok else 0.0, "n_tok": len(tok),
            "inf_ms_median": lat_inf[len(lat_inf) // 2] if lat_inf else None,
            "wait_ms_median": waits[len(waits) // 2] if waits else None,
            "load_model": loads.get(v, (None,))[0],
            "first_comp_minus_R": (min(e[0] for e in ev) - R) if ev else None,
            "pre_ms_median": sorted(e[6] for e in ev)[len(ev) // 2] if ev else None,
            "post_ms_median": sorted(e[7] for e in ev)[len(ev) // 2] if ev else None,
        }
        # Sensitivity to the +-0.5 s run_id truncation: window start = Rtrunc + s + 20.
        sh = {}
        for s in (0.0, 0.25, 0.75, 1.0):
            a0 = R - 0.5 + s + WARM
            a1 = a0 + W_NOM
            c2 = [e for e in ev if a0 <= e[0] <= a1]
            tk = [e[5] for e in c2 if e[5] is not None]
            sh[str(s)] = {"n_comp": len(c2), "on_time": sum(1 for e in c2 if e[2] <= dl),
                          "tok_mean": (sum(tk) / len(tk)) if tk else 0.0}
        out["views"][v]["shift"] = sh
    return out


def main():
    jobs = []
    for pl in ("gpu", "npu"):
        doc, meta = load_sched(pl)
        for l in open(FC / f"cpu_{pl}" / f"collect_{pl}_results.jsonl"):
            combo = json.loads(l)["combo"]
            vc = {blob["display"]: blob for blob in doc[combo].values()}
            jobs.append((pl, combo, vc))
    with Pool(4) as pool:
        res = pool.map(scan, jobs, chunksize=4)
    (HERE / "trace_scan.json").write_text(json.dumps(res))
    print(len(res), "windows;", sum(1 for r in res if r.get("missing")), "missing")


if __name__ == "__main__":
    main()
