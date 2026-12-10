#!/usr/bin/env python3
"""v4.1 E1: did the methods of one scenario get the same load? (pilot 2 data, read only)

Written before any ratio was computed. Not changed after the results were seen.

Runs: the 14 switch-on runs of pilot 2 (R02, R04, R06-R13, R14 attempt 2, R15-R17).
R14 attempt 1 (실행 실패) is computed and listed separately; it enters no criterion.

Per-segment arrival ratios come from jsa_rerun/06_results/export_load.py (its docstring holds
the segment, row, rate, post_load and q definitions).

Criteria (v4.1 E1 table):
  L1 (between methods). Groups: Q3 = R02, R04, R06, R10, R14; Q4 = R07, R09, R11;
     Q1.3 GPU = R12, R13; C3 NPU = R16, R17. R08 and R15 are alone: no L1.
     Per group and view: max - min of the post_load ratio over the runs <= 0.05 -> "같음",
     else "다름". A run without a post_load ratio for that view -> "확인 못 함".
  L2 (vs the set rate). Per run and view, on the post_load ratio: >= 0.95 -> "설정대로",
     else "미달". Segment ratios are listed in load_pilot2.csv but are not judged.
     L2 never changes the overall verdict.
  L3 (between placements). Per run and view, among the segments with the same set rate
     (segment labels stable/burst/cand_j/hold/after_revert; post_load and "(skip)" segments
     excluded; segments with a ratio only): (max - min) of the ratio <= 0.05 + q_max + q_min,
     where q_max and q_min are the q of the two segments that attain the max and the min
     ("각 구간의 q를 더해 허용"). -> "배치와 무관", else "배치에 따라 다름". Fewer than two
     such segments -> "비교 없음" (does not affect the overall verdict).
     R12 (Static) has one rate; its same-rate segments are compared the same way.
  Overall: any L1 "다름" or L3 "배치에 따라 다름" -> "부하 다름"; else any L1 "확인 못 함"
     -> "확인 못 함"; else "부하 같음".
  Nothing is fixed if the result is "부하 다름" (report only).

July vs December (reference, no verdict):
  Q3 BoundGuard, 7/29 r0-r4 vs December R02, R04, R06. Same formula for both:
    served + drop per view = aggregate.json inference_count + dropped_frames_due_to_full_queue
    (both reset only at the warm-up reset, which is where metrics rows start);
    expected = sum over consecutive metrics rows of infps(combination label of the later row)
    x (time difference), infps from schedule_snapshot.yaml. Ratio = (served + drop) / expected.
  December also lists arrived_cum(last row) - arrived_cum(first row) and the same ratio.
  Per-segment July values: the 1 s rows hold no per-view completions (viewN_fps is 1000 /
  mean inference time, view_handlers.update_stats), so they are "확인 못 함".

Background LLM: closed loop, no arrival ratio. Generation count and interval only where a
record exists (bg_first_token total_ms of the first generate() call).

usage: check_load.py   (writes load_pilot2.csv, load_check.json next to this file)
"""
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
import export_load as EL  # noqa: E402
from export_phase_times import parse_T  # noqa: E402

P2 = os.path.join(PROJECT, "jsa_rerun", "04_pilot2")
GROUPS = {"Q3": ["R02", "R04", "R06", "R10", "R14"], "Q4": ["R07", "R09", "R11"],
          "Q1.3 GPU": ["R12", "R13"], "C3 NPU": ["R16", "R17"]}
ALONE = ["R08", "R15"]
TOL_L1, TOL_L2, TOL_L3 = 0.05, 0.95, 0.05


def pilot2_runs():
    on, failed = {}, {}
    for ln in open(os.path.join(P2, "pilot2_state.jsonl")):
        r = json.loads(ln)
        if "-on" not in r["run_id"]:
            continue
        key = r["run_id"].split("-")[1]
        d = os.path.join(PROJECT, r["run_dir"])
        if r["verdict"] == "유효":
            on[key] = d
        else:
            failed[f"{key}_attempt{r['attempt']}"] = d
    return on, failed


def july_dec(run_dir, has_acct):
    import yaml
    snap = yaml.safe_load(open(os.path.join(run_dir, "schedule_snapshot.yaml")))
    agg = json.load(open(os.path.join(run_dir, "aggregate.json")))["data"][-1]["models"]
    rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
    from datetime import datetime

    def t(r):
        if has_acct and r.get("epoch_s"):
            return float(r["epoch_s"])
        return datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S").timestamp()

    def infps(combo, view):
        for m in (snap.get(combo) or {}).values():
            if isinstance(m, dict) and m.get("display") == view:
                return float(m.get("infps") or 0)
        return 0.0

    out = {}
    for v, m in agg.items():
        if not v.startswith("view"):
            continue
        exp = sum(infps(rows[i]["combination"], v) * (t(rows[i]) - t(rows[i - 1]))
                  for i in range(1, len(rows)))
        sd = int(m["inference_count"]) + int(m["dropped_frames_due_to_full_queue"])
        rec = {"model": m["model"], "served": int(m["inference_count"]),
               "drop": int(m["dropped_frames_due_to_full_queue"]), "served_plus_drop": sd,
               "expected": round(exp, 1), "ratio_sd": round(sd / exp, 4) if exp > 0 else None,
               "span_s": round(t(rows[-1]) - t(rows[0]), 3), "n_rows": len(rows)}
        if has_acct:
            col = f"{v}_arrived_cum"
            inc = int(float(rows[-1][col])) - int(float(rows[0][col]))
            rec.update({"arrived_inc": inc, "ratio_arrived": round(inc / exp, 4) if exp > 0 else None,
                        "done_inc": int(float(rows[-1][f"{v}_done_cum"])) - int(float(rows[0][f"{v}_done_cum"]))})
        out[v] = rec
    return out


def llm_info(run_dir):
    ev = parse_T(os.path.join(run_dir, "executor.log"))
    ft = [{k: e.get(k) for k in ("model", "device", "n_out", "total_ms")}
          for e in ev if e["ev"] == "bg_first_token"]
    return {"bg_first_token": ft,
            "generation_count": "확인 못 함 (generate() 호출마다의 기록이 없다)"} if ft else None


def main():
    on, failed = pilot2_runs()
    seg_rows = []
    by_run = {}
    for key in sorted(on):
        rows, err = EL.analyze(on[key], key)
        by_run[key] = rows
        seg_rows += rows
    fail_rows = {}
    for key, d in failed.items():
        rows, err = EL.analyze(d, key)
        fail_rows[key] = rows
        seg_rows += rows
    with open(os.path.join(HERE, "load_pilot2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EL.FIELDS)
        w.writeheader()
        w.writerows(seg_rows)

    def post(key):
        return {r["view"]: r for r in by_run.get(key, []) if r["segment"] == "post_load"}

    res = {"L1": {}, "L2": {}, "L3": {}, "runs": {k: os.path.relpath(v, PROJECT) for k, v in on.items()},
           "failed_attempts": {k: os.path.relpath(v, PROJECT) for k, v in failed.items()}}
    # L1
    for g, keys in GROUPS.items():
        views = sorted({v for k in keys for v in post(k)})
        res["L1"][g] = {}
        for v in views:
            vals = {k: post(k).get(v, {}).get("ratio") for k in keys}
            if any(x is None for x in vals.values()):
                res["L1"][g][v] = {"values": vals, "spread": None, "verdict": "확인 못 함"}
                continue
            sp = max(vals.values()) - min(vals.values())
            res["L1"][g][v] = {"values": vals, "spread": round(sp, 4),
                               "verdict": "같음" if sp <= TOL_L1 + 1e-12 else "다름"}
    # L2
    for k in sorted(on):
        res["L2"][k] = {v: {"ratio": r["ratio"], "set_rate": r["set_rate"],
                            "verdict": (None if r["ratio"] is None else
                                        "설정대로" if r["ratio"] >= TOL_L2 else "미달")}
                        for v, r in post(k).items()}
    # L3
    for k in sorted(on):
        res["L3"][k] = {}
        segs = [r for r in by_run[k] if r["segment"] != "post_load" and "(skip)" not in r["segment"]
                and r["ratio"] is not None]
        for v in sorted({r["view"] for r in segs}):
            byrate = {}
            for r in segs:
                if r["view"] == v:
                    byrate.setdefault(r["set_rate"], []).append(r)
            res["L3"][k][v] = {}
            for rate, rs in sorted(byrate.items()):
                if len(rs) < 2:
                    res["L3"][k][v][str(rate)] = {"segments": [r["segment"] for r in rs],
                                                  "verdict": "비교 없음"}
                    continue
                hi = max(rs, key=lambda r: r["ratio"])
                lo = min(rs, key=lambda r: r["ratio"])
                sp = hi["ratio"] - lo["ratio"]
                tol = TOL_L3 + (hi["q"] or 0) + (lo["q"] or 0)
                res["L3"][k][v][str(rate)] = {
                    "segments": {r["segment"]: {"ratio": r["ratio"], "q": r["q"], "len": r["length_s"]}
                                 for r in rs},
                    "max_seg": hi["segment"], "min_seg": lo["segment"], "spread": round(sp, 4),
                    "tol": round(tol, 4), "verdict": "배치와 무관" if sp <= tol + 1e-12 else "배치에 따라 다름"}
    l1 = [x["verdict"] for g in res["L1"].values() for x in g.values()]
    l3 = [x["verdict"] for r in res["L3"].values() for v in r.values() for x in v.values()]
    if "다름" in l1 or "배치에 따라 다름" in l3:
        overall = "부하 다름"
    elif "확인 못 함" in l1:
        overall = "확인 못 함"
    else:
        overall = "부하 같음"
    res["overall"] = overall
    # July vs December
    import glob
    jul = sorted(glob.glob(os.path.join(PROJECT, "runs", "20260729T*_q3_BoundGuard_r*")))
    res["july_dec"] = {"july": {os.path.basename(d): july_dec(d, False) for d in jul},
                       "december": {k: july_dec(on[k], True) for k in ("R02", "R04", "R06")}}
    res["llm"] = {k: llm_info(d) for k, d in sorted(on.items()) if llm_info(d)}
    json.dump(res, open(os.path.join(HERE, "load_check.json"), "w"), indent=1, ensure_ascii=False)
    print("overall:", overall)


if __name__ == "__main__":
    main()
