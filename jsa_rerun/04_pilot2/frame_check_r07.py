#!/usr/bin/env python3
"""v3.4 F1 frame check on R07: frames left in replaced queues (read in place at run end,
[ACCT_FINAL] enq_ts) vs (1) the swap's apply_start..apply_done and (2) perframe completions.
Perframe has no enqueue time; a completion's enqueue time is estimated as
ts - e2e_ms/1000 (completion log time minus infer+wait), which is >= the true enqueue time
by the pre/post-processing and handler delay."""
import csv, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "06_results"))
import export_phase_times as ept
d = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "*jsa1p2r07q4_BoundGuard_r0"))[0]
ev = ept.parse_T(os.path.join(d, "executor.log"))
af = json.loads(next(l for l in open(os.path.join(d, "executor.log")) if l.startswith("[ACCT_FINAL] ")).split(" ", 3)[3])
pf = list(csv.DictReader(open(os.path.join(d, "perframe.csv"))))
out = []
for v, x in af["views"].items():
    for q in x["retired"]:
        if not q["n"]:
            continue
        sw = [e for e in ev if e.get("scope") == "view" and e.get("view") == v and e["ev"] in ("apply_start", "apply_done")]
        st_ = max((e for e in sw if e["ev"] == "apply_start" and e["mono"] <= q["mono"]), key=lambda e: e["mono"])
        dn = min((e for e in sw if e["ev"] == "apply_done" and e["mono"] >= q["mono"]), key=lambda e: e["mono"])
        ts = sorted(set(q["enq_ts"]))
        comp = [r for r in pf if r["view"] == v]
        rows = []
        for t in ts:
            n_left = q["enq_ts"].count(t)
            est = [float(r["ts"]) - float(r["e2e_ms"]) / 1000.0 for r in comp]
            near = [e for e in est if t - 0.002 <= e <= t + 0.050]
            rows.append({"enq_ts": t, "n_left": n_left, "rel_apply_start_s": round(t - st_["epoch"], 4),
                         "rel_apply_done_s": round(t - dn["epoch"], 4),
                         "completions_with_est_enqueue_in_[t-2ms,t+50ms]": len(near)})
        out.append({"view": v, "role": q["role"], "combo": q["combo"], "n": q["n"],
                    "apply_start_epoch": st_["epoch"], "apply_done_epoch": dn["epoch"], "retired_epoch": q["epoch"],
                    "by_enqueue_time": rows})
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "frame_check_r07.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
