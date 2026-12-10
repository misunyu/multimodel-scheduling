#!/usr/bin/env python3
"""v4.1 E2: is xfer_lost counted in the miss rate once only? (pilot 2 data, read only)

Written before the values were computed.

1. R07 recomputed from its [ACCT_FINAL] line: per view and summed, the terms late, qfull,
   policy, xfer_lost, arrived and miss = (late + qfull + policy + xfer_lost) / arrived.
   Compared with the PILOT2_REPORT.md value 0.7330 (4 decimals): equal -> "일치".
2. For the 14 switch-on runs: sum of the per-transition xfer_lost (export_phase_times.analyze,
   view-scope transitions) against the acct_final xfer_lost, per run and per view.
   Equal -> "일치", else "불일치" (difference listed). Same rule goes into the stage-4
   judge (계측 실패 when they differ).
The code reading (which counter a lost frame can still reach) is written in
xfer_once_check.md, not computed here.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
import export_phase_times as ept  # noqa: E402
from check_load import pilot2_runs  # noqa: E402


def per_view_transition_sum(res):
    out = {}
    for t in res.get("transitions") or []:
        if t.get("scope") == "view" and t.get("xfer_lost") is not None:
            out[t["who"]] = out.get(t["who"], 0) + t["xfer_lost"]
    return out


def main():
    on, _ = pilot2_runs()
    res = {"R07": None, "runs": {}}
    for key in sorted(on):
        a = ept.analyze(on[key])
        af = a.get("acct_final")
        if not af:
            res["runs"][key] = {"verdict": "확인 못 함", "why": "acct_final 없음"}
            continue
        vs = af["views"]
        tsum = per_view_transition_sum(a)
        per_view = {}
        for v, c in vs.items():
            if not c["arrived"]:
                continue
            per_view[v] = {"acct_final": c["xfer_lost"], "xfer_lost_run": c["xfer_lost_run"],
                           "retired_residual": c["retired_residual"], "transitions": tsum.get(v, 0)}
        tot_af = sum(x["acct_final"] for x in per_view.values())
        tot_tr = sum(x["transitions"] for x in per_view.values())
        res["runs"][key] = {"acct_final": tot_af, "transitions": tot_tr, "diff": tot_tr - tot_af,
                            "per_view": per_view,
                            "verdict": "일치" if all(x["acct_final"] == x["transitions"] for x in per_view.values())
                            else "불일치"}
        if key == "R07":
            terms = {v: {k: c[k] for k in ("arrived", "done", "late", "qfull", "policy", "xfer_lost")}
                     for v, c in vs.items() if c["arrived"]}
            tot = {k: sum(t[k] for t in terms.values()) for k in ("arrived", "done", "late", "qfull",
                                                                  "policy", "xfer_lost")}
            miss = (tot["late"] + tot["qfull"] + tot["policy"] + tot["xfer_lost"]) / tot["arrived"]
            res["R07"] = {"per_view": terms, "total": tot, "miss": round(miss, 6),
                          "report_value": 0.7330, "verdict": "일치" if round(miss, 4) == 0.7330 else "불일치",
                          "run_dir": os.path.relpath(on[key], PROJECT)}
    json.dump(res, open(os.path.join(HERE, "xfer_once_check.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res["R07"], ensure_ascii=False))
    for k, r in res["runs"].items():
        print(k, r.get("acct_final"), r.get("transitions"), r["verdict"])


if __name__ == "__main__":
    main()
