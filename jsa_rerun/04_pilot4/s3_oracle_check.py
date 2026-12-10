#!/usr/bin/env python3
"""v4.3 S3-3: check oracle_summary.py.

(a) run verdict: for a run directory, print the last-10 s rows of metrics.csv and compute the
    4.2 verdict by a separate, plain loop (not calling oracle_summary); compare with
    oracle_summary.run_verdict. Runs: pilot 2 R13, pilot 4 P5 (argument).
(b) placement summary + oracle rule on hand-made inputs. Expected values are written below
    before running; run_verdict / throughput_cand1 / export_load are replaced by fixed values.
usage: s3_oracle_check.py RUN_DIR [RUN_DIR ...]
"""
import csv, json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
import oracle_summary as OS  # noqa: E402


def hand(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
    t = [float(r["epoch_s"]) for r in rows]
    tl = t[-1]
    idx = [i for i in range(len(rows)) if t[i] > tl - 10.0]
    views = [v for v in ("view1", "view2", "view3", "view4")
             if f"{v}_arrived_cum" in rows[0] and float(rows[-1][f"{v}_arrived_cum"]) > 0]
    table = []
    for i in idx:
        r = rows[i]
        j = max(k for k in range(len(rows)) if t[k] <= t[i] - 2.5)
        d3 = {v: (int(float(r[f"{v}_arrived_cum"])) - int(float(rows[j][f"{v}_arrived_cum"])),
                  int(float(r[f"{v}_done_cum"])) - int(float(rows[j][f"{v}_done_cum"]))) for v in views}
        table.append({"epoch": r["epoch_s"], "v_noreset": r["v_score_noreset"], "d3_arr_done": d3})
    gaps = [t[b] - t[a] for a, b in zip(idx, idx[1:])]
    if len(idx) < 8 or max(gaps) > 2.0:
        v = "판정 불가"
    elif any(float(x["v_noreset"]) > 1.0 for x in table) or any(
            a > 0 and d == 0 for x in table for a, d in x["d3_arr_done"].values()):
        v = "미충족"
    else:
        v = "만족"
    return {"n_rows": len(idx), "max_gap": round(max(gaps), 3), "verdict": v, "rows": table}


def synthetic():
    # condition -> placement -> (run verdicts, throughput, condition-B rank)
    S = {"X": {"a": (["만족"] * 5, 100.0, 3), "b": (["만족"] * 5, 99.5, 1), "c": (["만족"] * 3 + ["미충족"] * 2, 120, 2),
               "d": (["미충족"] * 5, 130, 4), "e": (["만족"] * 4 + ["판정 불가"], 140, 5)},
         "Y": {"f": (["만족", "미충족", "미충족", "미충족", "미충족"], 50, 1), "g": (["미충족"] * 5, 60, 2)},
         "Z": {"g": (["미충족"] * 5, 60, 1), "h": (["미충족"] * 5, 70, 2)},
         "W": {"i": (["판정 불가"] + ["미충족"] * 4, 60, 1), "j": (["미충족"] * 5, 70, 2)},
         "V": {"k": (["만족"] * 5, 100.0, 2), "l": (["만족"] * 5, 98.9, 1), "m": (["만족"] * 5, 50, 7)}}
    expect = {"X": {"oracle": "b", "만족": ["a", "b"], "경계": ["c"], "실패": ["d"], "판정 불가": ["e"],
                    "3_within_1pct": ["a", "b"], "rank1_verdict": "1순위 만족", "best_rank_satisfied": 1},
              "Y": {"oracle": None, "oracle_none_kind": "경계인 배치가 있음", "rank1_verdict": "해당 없음 (만족 배치 없음)"},
              "Z": {"oracle": None, "oracle_none_kind": "모든 배치가 실패"},
              "W": {"oracle": None, "oracle_none_kind": "정답 미정"},
              "V": {"oracle": "k", "3_within_1pct": ["k"], "rank1_verdict": "1순위 만족", "best_rank_satisfied": 1,
                    "best_rank_out_of_budget": False}}
    tmp = tempfile.mkdtemp()
    runs, state, fixed = [], [], {}
    for c, P in S.items():
        for p, (vs, tp, rk) in P.items():
            sch = os.path.join(tmp, f"{c}_{p}.yaml")
            open(sch, "w").write(f"# EXHAUSTIVE: cand_1 = placement {p} (condition-B gkf rank {rk})\n")
            for r, v in enumerate(vs):
                rid = f"B2-{c}-exh-{p}-r{r}"
                d = os.path.join(tmp, rid)
                runs.append({"run_id": rid, "bundle": 2, "scenario": c, "placement_tag": p, "schedule": sch, "rep": r})
                state.append({"run_id": rid, "verdict": "유효", "run_dir": d})
                fixed[d] = (v, tp)
    pp, sp = os.path.join(tmp, "plan.json"), os.path.join(tmp, "state.jsonl")
    json.dump({"runs": runs}, open(pp, "w"))
    open(sp, "w").write("\n".join(json.dumps(s) for s in state) + "\n")
    OS.run_verdict = lambda d: {"verdict": fixed[d][0], "lossless": True}
    OS.throughput_cand1 = lambda d: fixed[d][1]
    OS.EL.analyze = lambda d, n: ([], None)
    res = OS.summarize(pp, sp)
    out = {}
    for c, E in expect.items():
        R = res[c]
        got = {"oracle": R["oracle"], "oracle_none_kind": R.get("oracle_none_kind"),
               "rank1_verdict": R["rank1_verdict"], "best_rank_satisfied": R["best_rank_satisfied"],
               "best_rank_out_of_budget": R["best_rank_out_of_budget"],
               "3_within_1pct": R["rule_steps"].get("3_within_1pct"), **R["by_summary"]}
        diff = {k: (v, got.get(k)) for k, v in E.items() if got.get(k) != v}
        out[c] = {"equal": not diff, "diff": diff, "got": got}
    return out


if __name__ == "__main__":
    res = {"run_verdict": {}}
    for d in sys.argv[1:]:
        h, o = hand(d), OS.run_verdict(d)
        res["run_verdict"][os.path.basename(d.rstrip("/"))] = {"hand": h, "oracle_summary": o,
                                                               "equal": h["verdict"] == o["verdict"]}
    res["synthetic"] = synthetic()   # replaces OS functions; real runs are judged above
    json.dump(res, open(os.path.join(HERE, "s3_oracle_check.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"synthetic": {c: (x["equal"], x["diff"]) for c, x in res["synthetic"].items()},
                      "run_verdict": {k: (v["equal"], v["hand"]["verdict"], v["hand"]["n_rows"], v["hand"]["max_gap"],
                                          v["oracle_summary"]) for k, v in res["run_verdict"].items()}},
                     ensure_ascii=False, indent=1))
