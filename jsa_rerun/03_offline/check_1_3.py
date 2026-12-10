"""1-3 Q1.5 drop and miss, two ways: last metrics.csv row (= scripts/analyze_q15.py) and
reset-inclusive (sum of drop_count values seen just before each fall, plus the last row)."""
import collections, csv, glob, json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

def drops(rows):
    vals = [int(r["drop_count"]) for r in rows]
    tot, prev, resets = 0, 0, []
    for i, v in enumerate(vals):
        if v < prev:
            tot += prev
            resets.append({"row": i, "ts": rows[i]["timestamp"], "before": prev, "after": v,
                           "combo": rows[i]["combination"]})
        prev = v
    return vals[-1], tot + prev, resets

PROV = {("gpu", "Stop-restart", "0.5"): (0, 250.2, 0.1957, 0.2293),
        ("npu", "Stop-restart", "0.5"): (0, 141.0, 0.1996, 0.2242)}
runs = []
for r in common.q15_runs():
    d = r["dir"]
    served = late = late_recomp = 0
    dl = collections.Counter()
    with open(os.path.join(d, "perframe.csv")) as f:
        for row in csv.DictReader(f):
            served += 1
            late += int(row["late"])
            dl[row["deadline_ms"]] += 1
            late_recomp += float(row["e2e_ms"]) > 15.0
    rows = common.metrics(d)
    last, incl, resets = drops(rows)
    agg = {}
    for af in sorted(glob.glob(os.path.join(d, "aggregate*.json"))):
        a = json.load(open(af))
        for e in a.get("data", []) if isinstance(a, dict) else a:
            agg[e.get("combination")] = sum(int(v.get("dropped_frames_due_to_full_queue", 0) or 0)
                                           for v in (e.get("models") or {}).values())
    a1, a2 = served + last, served + incl
    runs.append(dict(r, dir=None, served=served, late=late, late_recomp=late_recomp,
                     deadlines=dict(dl), drop_last=last, drop_incl=incl, resets=resets,
                     arrived_last=a1, arrived_incl=a2,
                     miss_last=(late + last) / a1, miss_incl=(late + incl) / a2,
                     aggregate_phase_drops=agg))
cells = collections.OrderedDict()
for x in runs:
    cells.setdefault((x["plat"], x["method"], x["beta"]), []).append(x)
out_cells = []
for k, xs in cells.items():
    c = {"plat": k[0], "method": k[1], "beta": k[2], "n": len(xs)}
    for f in ("served", "late", "drop_last", "drop_incl", "miss_last", "miss_incl"):
        c[f] = st.mean(x[f] for x in xs)
    c["same_two_ways"] = all(x["drop_last"] == x["drop_incl"] for x in xs)
    c["n_runs_with_reset"] = sum(1 for x in xs if x["resets"])
    if k in PROV:
        c["provisional"] = dict(zip(("drop_last", "drop_incl", "miss_last", "miss_incl"), PROV[k]))
    out_cells.append(c)
json.dump({"runs": runs, "cells": out_cells}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
          "check_1_3.json"), "w"), indent=1)
print("runs", len(runs), "all deadline 15.00:", all(set(x["deadlines"]) == {"15.00"} for x in runs),
      "late==recomp:", all(x["late"] == x["late_recomp"] for x in runs))
for c in out_cells:
    print(f'{c["plat"]} {c["method"]:12s} b{c["beta"]} n={c["n"]} served={c["served"]:.1f} late={c["late"]:.1f} '
          f'dropL={c["drop_last"]:.1f} dropI={c["drop_incl"]:.1f} missL={c["miss_last"]:.4f} missI={c["miss_incl"]:.4f} '
          f'same={c["same_two_ways"]} reset_runs={c["n_runs_with_reset"]} prov={c.get("provisional")}')
