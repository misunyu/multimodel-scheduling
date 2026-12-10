"""1-4 method check: does the perframe recomputation reproduce metrics.csv v_score on rows
that are >= 4 s after the last visible reset (where the clear cannot matter)? Reported per
tick phase. Diagnostic only; 1-4 reports the t_r range over all phases regardless."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common
from check_1_4 import v_noreset, falls
res = []
for r in common.q15_runs():
    if r["method"] != "Stop-restart" or r["beta"] != "0.5":
        continue
    rows = common.metrics(r["dir"])
    f = falls(rows)
    start = (f[-1]["row"] + 4) if f else 0
    csvv = [float(x["v_score"]) for x in rows]
    per = {}
    for ph in [i / 10 for i in range(10)]:
        V = v_noreset(r["dir"], rows, ph)
        d = [abs(V[i] - csvv[i]) for i in range(start, len(rows))]
        per[ph] = (round(max(d), 4), round(sum(d) / len(d), 4))
    res.append({"run": r["name"], "rows_compared": len(rows) - start, "max_mean_absdiff_by_phase": per})
    print(r["name"], len(rows) - start, {k: v for k, v in per.items()})
json.dump(res, open(os.path.join(HERE, "check_1_4b.json"), "w"), indent=1)
