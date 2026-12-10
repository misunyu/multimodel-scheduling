#!/usr/bin/env python3
"""v4.1 E5: pilot 3 pass items. Written before any pilot 3 run was started; not changed
after the results were seen.

Runs (04_pilot3/pilot3_plan.json, valid attempt = last attempt in pilot3_state.jsonl):
  T1 Q3 BoundGuard, diagnostic schedule (cand_5 all-CPU), FSRR_REVERT_BG_SYNC=1
  T2 same schedule, F8 off
  T3 Q4 BoundGuard, F8 on
  T4 Q6 A, F8 on
  T5 Q3 BoundGuard, campaign schedule, F8 on

Pass items (v4.1 E5):
  1 T1: path == revert; revert_llm_move_needed == 예; inside [revert_start, revert_done]
    there are bg_sync_start and bg_sync_ready with side=parent and a bg_sync_ready side=child
    outcome=loaded; a bg_first_token after revert_start whose device is the revert target's
    LLM device; placement_check at=revert and at=end both result=match (vision and LLM).
  2 T2: path == revert; revert_llm_move_needed == 예; revert_placement == 불일치 and the
    mismatch is on the LLM (the bg part of placement_check at=revert has target != actual).
    If T2 gives 일치 the code reading is wrong: stop and report.
  3 T3: path == revert; no bg_sync_* event inside [revert_start, revert_done];
    revert_placement == 일치.
  4 T5: decision order equal to 7/29 q3 BoundGuard (all five 7/29 runs, from their logs):
    cand_1 skip, cand_2 reject, cand_3 reject, cand_4 reject, cand_5 commit.
    T5 order = per cand_j: skip | reject (validate_end not followed by commit) | commit |
    revert (revert_start after it).
  5 T1-T5: judge verdict 유효 (06_results/judge.py: planned end reached, required events,
    acct_final present, run-end gap in [0, 3] = pilot 1 analyze_pilot.py value, transition
    xfer_lost sum == acct_final, no load FAILED, n_exec_start as planned).
  6 T1, T3: |segment sum - (endpoint - first violation)| <= 0.01 s (sum_minus_endpoint_s).
  7 Switch-off CPU smoke test equals 12b77b4: the pilot 1/2 method (executor.log without
    [Headless] lines, numbers [0-9]+(.[0-9]+)? -> N, diff against the 12b77b4 log; and the
    metrics.csv header). Done before the E4 commit; the result is read from
    smoke_compare.txt and reported as it is.
Re-run rules (v4.1 E5): T1/T2 without a revert -> "재현 안 됨", one rerun; an unintended
restart (실행 실패) -> one rerun; an instrumentation/F8 bug -> one fix + rerun, written down.

Must report: T1 revert segment (bg.sync length, vision hot-swap length, E3); T1 and T2 end
placement (vision, LLM) and last v_score; T4 path (+ revert_placement and move_needed if
revert); T1-T5 arrival ratios (export_load.py, E1 definitions).
"""
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
import export_phase_times as ept  # noqa: E402
import export_load as EL  # noqa: E402
import judge  # noqa: E402

JULY_ORDER = [("cand_1", "skip"), ("cand_2", "reject"), ("cand_3", "reject"), ("cand_4", "reject"),
              ("cand_5", "commit")]


def runs():
    plan = {r["run_id"]: r for r in json.load(open(os.path.join(HERE, "pilot3_plan.json")))["runs"]}
    st = [json.loads(l) for l in open(os.path.join(HERE, "pilot3_state.jsonl"))]
    last = {}
    for s in st:
        last[s["run_id"]] = s
    out = {}
    for rid, s in last.items():
        key = rid.split("-")[1]
        out[key] = (os.path.join(PROJECT, s["run_dir"]), plan[rid], s)
    return out, st


def order(a, ev):
    out = []
    revert_t = next((e["mono"] for e in ev if e["ev"] == "revert_start"), None)
    for c in a.get("candidates") or []:
        if c["skip"]:
            out.append((c["combo"], "skip"))
        elif a.get("committed") == c["combo"] and a.get("path") == "commit":
            out.append((c["combo"], "commit"))
        else:
            out.append((c["combo"], "reject"))
    if revert_t is not None:
        out.append(("revert", a.get("reverted_to")))
    return out


def window(ev, a, b):
    return [e for e in ev if a is not None and b is not None and a <= e["mono"] <= b]


def main():
    R, st = runs()
    out = {"attempts": st, "items": {}, "must_report": {}}
    an, evs = {}, {}
    for k, (d, pl, s) in sorted(R.items()):
        an[k] = ept.analyze(d)
        evs[k] = ept.parse_T(os.path.join(d, "executor.log"))
    def rwin(k):
        ev = evs[k]
        rs = next((e["mono"] for e in ev if e["ev"] == "revert_start"), None)
        rd = next((e["mono"] for e in ev if e["ev"] == "revert_done"), None)
        return rs, rd, window(ev, rs, rd)
    # 1
    if "T1" in an:
        a = an["T1"]; rs, rd, w = rwin("T1")
        par_s = any(e["ev"] == "bg_sync_start" and e.get("side") == "parent" for e in w)
        par_r = any(e["ev"] == "bg_sync_ready" and e.get("side") == "parent" for e in w)
        ch = [e for e in w if e["ev"] == "bg_sync_ready" and e.get("side") == "child"]
        import yaml
        cfg = yaml.safe_load(open(os.path.join(R["T1"][0], "schedule_snapshot.yaml")))
        tgt = a.get("reverted_to")
        tdev = next((e.get("execution") for e in (cfg.get(tgt) or {}).values()
                     if isinstance(e, dict) and e.get("display") == "none"), None)
        # any bg_first_token after revert_start on the target device (the stopping old child
        # can also print its own first token inside the window)
        ft = next((e for e in evs["T1"] if e["ev"] == "bg_first_token" and rs is not None and e["mono"] >= rs
                   and e.get("device") == tdev), None)
        pce = a.get("placement_check_end") or {}
        pcr = a.get("placement_check_revert") or {}
        p = (a.get("path") == "revert" and a.get("revert_llm_move_needed") == "예" and par_s and par_r
             and any(e.get("outcome") == "loaded" for e in ch) and ft is not None and ft.get("device") == tdev
             and pcr.get("result") == "match" and pce.get("result") == "match")
        out["items"]["1"] = {"pass": p, "path": a.get("path"), "move_needed": a.get("revert_llm_move_needed"),
                             "bg_sync_parent": [par_s, par_r], "child_ready": [e.get("outcome") for e in ch],
                             "target_llm_device": tdev, "first_token_device": ft and ft.get("device"),
                             "placement_revert": pcr, "placement_end": pce}
    # 2
    if "T2" in an:
        a = an["T2"]
        pcr = a.get("placement_check_revert") or {}
        bg = pcr.get("bg") or ""
        llm_mis = any(x.split(">", 1)[0].split(":")[1] != x.split(">", 1)[1].split("(")[0]
                      for x in bg.split(",") if ">" in x)
        p = (a.get("path") == "revert" and a.get("revert_llm_move_needed") == "예"
             and a.get("revert_placement") == "불일치" and llm_mis)
        out["items"]["2"] = {"pass": p, "path": a.get("path"), "move_needed": a.get("revert_llm_move_needed"),
                             "revert_placement": a.get("revert_placement"), "placement_revert": pcr,
                             "llm_mismatch": llm_mis,
                             "stop_and_report": a.get("revert_placement") == "일치"}
    # 3
    if "T3" in an:
        a = an["T3"]; rs, rd, w = rwin("T3")
        bgw = [e["ev"] for e in w if e["ev"].startswith("bg_sync")]
        p = a.get("path") == "revert" and not bgw and a.get("revert_placement") == "일치"
        out["items"]["3"] = {"pass": p, "path": a.get("path"), "bg_sync_in_revert": bgw,
                             "revert_placement": a.get("revert_placement")}
    # 4
    if "T5" in an:
        o = order(an["T5"], evs["T5"])
        out["items"]["4"] = {"pass": o == JULY_ORDER, "t5_order": o, "july_order": JULY_ORDER}
    # 5
    j = {}
    for k, (d, pl, s) in sorted(R.items()):
        v = judge.judge(d, pl["method"])
        j[k] = {x: v.get(x) for x in ("verdict", "path", "missing", "v34_reasons", "n_exec_start",
                                       "last_minus_planned_s")}
        af = an[k].get("acct_final") or {}
        j[k]["acct_final_gap"] = {vn: x["gap"] for vn, x in (af.get("views") or {}).items() if x["arrived"]}
    out["items"]["5"] = {"pass": all(x["verdict"] == "유효" for x in j.values()) and len(j) == 5, "runs": j}
    # 6
    six = {k: an[k].get("sum_minus_endpoint_s") for k in ("T1", "T3") if k in an}
    out["items"]["6"] = {"pass": all(v is not None and abs(v) <= 0.01 for v in six.values()) and len(six) == 2,
                         "sum_minus_endpoint_s": six}
    # 7
    sc = os.path.join(HERE, "smoke_compare.txt")
    out["items"]["7"] = {"pass": None, "record": open(sc).read() if os.path.isfile(sc) else "확인 못 함"}
    # must report
    mr = {}
    if "T1" in an:
        a = an["T1"]
        mr["T1_revert"] = {k: a.get(k) for k in ("revert_bg_sync_s", "revert_vision_swap_s", "E3_s",
                                                 "E3_endpoint_s", "revert_bg_first_token", "revert_child_loaded",
                                                 "reverted_to", "L_s")}
    for k in ("T1", "T2"):
        if k in an:
            rows = list(csv.DictReader(open(os.path.join(R[k][0], "metrics.csv"))))
            mr[f"{k}_end"] = {"placement_end": an[k].get("placement_check_end"),
                              "llm_final_device": an[k].get("llm_final_device"),
                              "last_v_score": rows[-1].get("v_score") if rows else None,
                              "last_v_score_noreset": rows[-1].get("v_score_noreset") if rows else None}
    if "T4" in an:
        a = an["T4"]
        mr["T4"] = {"path": a.get("path"), "revert_placement": a.get("revert_placement"),
                    "revert_llm_move_needed": a.get("revert_llm_move_needed"), "committed": a.get("committed")}
    loads = []
    for k, (d, pl, s) in sorted(R.items()):
        rows, _ = EL.analyze(d, k)
        loads += rows
    with open(os.path.join(HERE, "load_pilot3.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EL.FIELDS)
        w.writeheader()
        w.writerows(loads)
    mr["load_post"] = {f"{r['run']}:{r['view']}": r["ratio"] for r in loads if r["segment"] == "post_load"}
    mr["transitions"] = {k: [{x: t.get(x) for x in ("phase", "who", "kind", "delta_s", "xfer_lost")}
                             for t in an[k].get("transitions") or []] for k in an}
    mr["per_run"] = {k: {x: an[k].get(x) for x in ("path", "committed", "reverted_to", "L_s", "E1_s", "E2_s",
                                                   "E3_s", "k_evaluated", "k_traversed", "xfer_lost",
                                                   "miss_rate_acct_final", "revert_placement",
                                                   "revert_llm_move_needed", "llm_final_device",
                                                   "pre_service_s_sum", "peak_V", "terminal_V")} for k in an}
    out["must_report"] = mr
    json.dump(out, open(os.path.join(HERE, "pilot3_analysis.json"), "w"), indent=1, ensure_ascii=False, default=str)
    for k, v in out["items"].items():
        print(k, v["pass"])


if __name__ == "__main__":
    main()
