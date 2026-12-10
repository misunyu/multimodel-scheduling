#!/usr/bin/env python3
"""1-14: re-instantiate the bound numbers from the committed runs (read-only).

Uses scripts/compute_bound.py (bound_for_run) unchanged, then adds per-run detail that
compute_bound does not print: every candidate-to-candidate gap, which gap is the max
(delta), and the timeline of events recoverable from metrics.csv (1 s resolution) and
executor.log (no timestamps; order only). Writes bound_check.json next to this file.
"""
import datetime, glob, json, os, re, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FSRR = HERE.parents[1]
sys.path.insert(0, str(FSRR / "scripts"))
from compute_bound import bound_for_run, T_V  # noqa: E402
from recompute_from_run import load_metrics, compute  # noqa: E402

TS = "%Y-%m-%d %H:%M:%S"
SETS = {"q3": "q3_BoundGuard", "q6": "q6_BoundGuard", "q5": "q5_BoundGuard",
        "q4": "q4_BoundGuard", "q13gpu": "q13gpuV2_BoundGuard", "q13npu": "q13npuV2_BoundGuard",
        "q4b": "q4b_BoundGuard"}


def ts(s):
    return datetime.datetime.strptime(s, TS)


def detail(d):
    rows = load_metrics(d)
    res = compute(rows, 1.0)
    ch = res.get("combination_changes") or []
    cands = [(ts(t), c) for t, c in ch if c.startswith("cand_")]
    gaps = [{"from": cands[i][1], "to": cands[i + 1][1],
             "gap_s": (cands[i + 1][0] - cands[i][0]).total_seconds(),
             "gap_minus_Tv_s": max(0.0, (cands[i + 1][0] - cands[i][0]).total_seconds() - T_V)}
            for i in range(len(cands) - 1)]
    # metrics.csv row gaps > 1 s (stalls of the 1 s metrics timer)
    t = [r[0] for r in rows]
    stalls = [{"after": t[i - 1].strftime(TS), "gap_s": (t[i] - t[i - 1]).total_seconds(),
               "label": rows[i][2]} for i in range(1, len(t)) if (t[i] - t[i - 1]).total_seconds() > 1]
    burst = next((t_ for t_, c in ch if c == "combination_burst"), None)
    log = open(os.path.join(d, "executor.log"), errors="replace").read().splitlines()
    order = [ln for ln in log if re.search(
        r"Starting schedule|QoS-trigger active|QoS-validate|QoS-triggered advance|validated|"
        r"commit-and-stay|revert|hot-swap complete|bg-llm\]? ", ln)]
    first_served = None
    skipped = [m.group(1) for ln in log for m in [re.search(r"advance: combo=(\S+) placement identical", ln)] if m]
    for t_, c in ch:
        if c.startswith("cand_") and c not in skipped:
            first_served = t_; break
    return {"t0_first_violation": res.get("t0"), "burst_label_row": burst,
            "first_cand_label_row": cands[0][0].strftime(TS) if cands else None,
            "first_nonskipped_cand_label_row": first_served,
            "cand_label_rows": [(x[0].strftime(TS), x[1]) for x in cands],
            "t_r_strict": res.get("t_r"), "commit_combo_csv": res.get("commit_combo"),
            "search_s": res.get("search_s"), "drain_s": res.get("drain_s"),
            "persist_s": res.get("persist_s"), "gaps": gaps, "metrics_stalls": stalls,
            "skipped_identical": skipped, "log_event_order": order}


def agg(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    return {"n": len(vals), "mean": round(st.mean(vals), 2),
            "pstdev": round(st.pstdev(vals), 2),
            "stdev": round(st.stdev(vals), 2) if len(vals) > 1 else None,
            "min": min(vals), "max": max(vals)}


def main():
    out = {}
    for key, tag in SETS.items():
        dirs = sorted(glob.glob(str(FSRR / "runs" / f"*_{tag}_r*")))
        form = "q4" if key == "q4" else "q35"
        per = []
        for d in dirs:
            b = bound_for_run(d, form)
            b.update(detail(d))
            per.append(b)
        out[key] = {"form": form, "runs": per,
                    "agg": {f: agg([r.get(f) for r in per]) for f in
                            ("bound_s", "bound_T_s", "lead_s", "lead_pre_activation_s", "delta_s",
                             "k", "search_s", "drain_s")}}
    json.dump(out, open(HERE / "bound_check.json", "w"), indent=2, default=str)
    for key, v in out.items():
        print(f"== {key} ({v['form']})")
        for r in v["runs"]:
            print(f"  {r['run']:40s} k={r.get('k')} L={r.get('lead_s')} pre={r.get('lead_pre_activation_s')} "
                  f"delta={r.get('delta_s')} bound={r.get('bound_s')} bound_T={r.get('bound_T_s')} "
                  f"search={r.get('search_s')} gaps={[g['gap_s'] for g in r.get('gaps', [])]} "
                  f"stalls={[(s['after'][11:], s['gap_s']) for s in r.get('metrics_stalls', [])]}")
        for f, a in v["agg"].items():
            print(f"   {f}: {a}")


if __name__ == "__main__":
    main()
