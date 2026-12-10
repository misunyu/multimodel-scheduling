#!/usr/bin/env python3
"""N7 per-run values (instruction v5 11절, criteria v7 10절). Reads files only; no runs.
Written while the N7 runs were going and before any N7 value was computed.

Per attempt: 06_results/aggregate_v43.attempt_row (the v4.3 stage-5 code, unchanged) with
W = 05_campaign/common_window.json W_s of the condition (same W as the campaign). bundle 7
(no exhaustive SLO recompute). Kept per run: verdict, run_status, path, committed (and its
placement code from extra_runs/plan.json new_cands), k_evaluated, E1_s, E2_s, E3_s, recovery,
t_recover - t_rate_change (persist_from_rate_s), common window: verdict_common, dur_common,
miss_common, viol_time_common (foreground), llm_tps_common (background), miss_rate.
Campaign reference (no merge): 06_results/per_run.csv cells B1-<sc>-<method>-condB-n5-shedoff,
method in Static / Adaptive / BoundGuard, 유효 attempts: per cell n, verdict_common counts,
mean of miss_common, viol_time_common, llm_tps_common over the runs that have them. A missing
cell is written "campaign에 없음". The two periods differ (2026-12-08 vs 2026-12-10).
Outputs: extra_runs/per_run_n7.csv, extra_runs/n7_values.json, extra_runs/n7_values.md.
"""
import csv, json, os, statistics as st, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
JSA = os.path.dirname(HERE)
sys.dont_write_bytecode = True  # keep 06_results free of new __pycache__ files
sys.path.insert(0, os.path.join(JSA, "06_results"))
import aggregate_v43 as AG  # noqa: E402

P = lambda *a: os.path.join(HERE, "extra_runs", *a)
KEEP = ["run_id", "attempt", "scenario", "verdict", "run_status", "path", "committed", "committed_code",
        "k_evaluated", "k_traversed", "n_skip", "E1_s", "E2_s", "E3_s", "recovery", "persist_from_rate_s",
        "verdict_common", "dur_common", "W_s", "miss_common", "viol_time_common", "llm_tps_common", "miss_rate",
        "llm_final_device", "run_dir", "note"]
NUMS = ["miss_common", "viol_time_common", "llm_tps_common"]


def mean(xs):
    xs = [float(x) for x in xs if x not in (None, "", "해당 없음")]
    return (round(st.mean(xs), 4), len(xs)) if xs else (None, 0)


def main():
    plan = json.load(open(P("plan.json")))
    pr = {r["run_id"]: r for r in plan["runs"]}
    cw = json.load(open(os.path.join(JSA, "05_campaign", "common_window.json")))["scenarios"]
    state = [json.loads(l) for l in open(P("extra_state.jsonl"))]
    rows = []
    for s in state:
        r = pr[s["run_id"]]
        s2 = dict(s, bundle=7)
        W = cw[r["scenario"]]["W_s"]
        row, _ = AG.attempt_row(s2, r, W)
        row["W_s"] = W
        c = row.get("committed")
        if c and str(c).startswith("cand_"):
            row["committed_code"] = plan["conditions"][r["scenario"]]["new_cands"][int(str(c).split("_")[1]) - 1]
        rows.append({k: row.get(k) for k in KEEP})
    with open(P("per_run_n7.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEEP)
        w.writeheader()
        w.writerows(rows)
    camp = list(csv.DictReader(open(os.path.join(JSA, "06_results", "per_run.csv"))))
    out = {"W_rule": "05_campaign/common_window.json W_s", "conditions": {}}
    for sc, c in plan["conditions"].items():
        valid = [r for r in rows if r["scenario"] == sc and r["verdict"] == "유효"]
        d = {"burst": c["burst"], "new_effective": c["new_effective"], "gkf_effective": c["gkf_effective"],
             "n7": {"n_valid": len(valid), "n_attempts": sum(1 for r in rows if r["scenario"] == sc),
                    "path": dict(Counter(str(r["path"]) for r in valid)),
                    "committed_code": dict(Counter(str(r["committed_code"]) for r in valid)),
                    "recovery": dict(Counter(str(r["recovery"]) for r in valid)),
                    "verdict_common": dict(Counter(str(r["verdict_common"]) for r in valid)),
                    **{k: mean(r[k] for r in valid) for k in NUMS}},
             "campaign": {}}
        for m in ("Static", "Adaptive", "BoundGuard"):
            cell = f"B1-{sc}-{m}-condB-n5-shedoff"
            cr = [r for r in camp if r["cell"] == cell and r["verdict"] == "유효"]
            if not cr:
                d["campaign"][m] = "campaign에 없음"
                continue
            d["campaign"][m] = {"n_valid": len(cr), "verdict_common": dict(Counter(r["verdict_common"] for r in cr)),
                                "path": dict(Counter(r["path"] for r in cr)),
                                **{k: mean(r[k] for r in cr) for k in NUMS}}
        out["conditions"][sc] = d
    json.dump(out, open(P("n7_values.json"), "w"), indent=1, ensure_ascii=False)

    md = ["# N7 추가 run의 값 (평가 기준 v7 10절)", "",
          "- 같은 W (05_campaign/common_window.json). 전경은 miss_common과 viol_time_common, 배경은 llm_tps_common이다.",
          "- Campaign 값은 참고다. 시기가 다르다 (campaign 2026-12-08, N7 2026-12-10). 한 통계로 합치지 않는다.", "",
          "## Run별 값", "",
          "| run | 시도 | 판정 | 경로 | 확정 후보 | k | E1 | E2 | E3 | 복구 | 복구 시각 (t_rate_change 기준 s) | 공통 구간 판정 | dur_common | miss (전경) | 위반 시간 s (전경) | LLM 완료 token/s (배경) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| " + " | ".join(str(r[k]) if r[k] is not None else "" for k in (
            "run_id", "attempt", "verdict", "path", "committed_code", "k_evaluated", "E1_s", "E2_s", "E3_s",
            "recovery", "persist_from_rate_s", "verdict_common", "dur_common", "miss_common", "viol_time_common",
            "llm_tps_common")) + " |")
    md += ["", "## 조건별 (N7 유효 run, 참고: campaign)", "",
           "| 조건 | 묶음 | n | 경로 | 공통 구간 판정 | miss (전경) 평균 | 위반 시간 s (전경) 평균 | LLM token/s (배경) 평균 |",
           "|---|---|---|---|---|---|---|---|"]
    fmt = lambda t: "" if t[0] is None else f"{t[0]} (n={t[1]})"
    for sc, d in out["conditions"].items():
        n = d["n7"]
        md.append(f"| {sc} | N7 BoundGuard (rc_arr) | {n['n_valid']} | {n['path']} | {n['verdict_common']} | "
                  f"{fmt(n['miss_common'])} | {fmt(n['viol_time_common'])} | {fmt(n['llm_tps_common'])} |")
        for m, v in d["campaign"].items():
            if isinstance(v, str):
                md.append(f"| {sc} | campaign {m} (참고) | | | {v} | | | |")
            else:
                md.append(f"| {sc} | campaign {m} (참고) | {v['n_valid']} | {v['path']} | {v['verdict_common']} | "
                          f"{fmt(v['miss_common'])} | {fmt(v['viol_time_common'])} | {fmt(v['llm_tps_common'])} |")
    open(P("n7_values.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps({sc: d["n7"] for sc, d in out["conditions"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
