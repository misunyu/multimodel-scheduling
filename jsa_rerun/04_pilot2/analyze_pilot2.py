#!/usr/bin/env python3
"""v3.4 C단계 pilot 2: pass items 1-11, the must-report items and the reference items.

Pass rules fixed before any pilot-2 run was started (2026-12-08; this docstring is not
changed after results are read). "on" = FSRR_PHASE_TS=1 + FSRR_ACCT_CUM=1 (R16 also
FSRR_SHED=1); "off" = no FSRR_* instrumentation switch. ON = R02 R04 R06 R07-R17 (14),
OFF = R01 R03 R05, SEG = R02 R04 R06 R07 R08. The last attempt of each run is used
(a run is attempted again only after 실행 실패 from an unintended restart, once).

  1  each OFF run: the executor decision sequence (pilot-1 milestones) equals that of at
     least one 7/29 q3 BoundGuard run, its metrics.csv header equals the 7/29 header,
     and its log has no [T] / [SHED] / [ACCT2] / [ACCT_FINAL] line.
  2  each ON run: judge.required_missing() is empty (1-6 events for the path it took,
     incl. the v3.4 placement_check / validate_end fields), an [ACCT_FINAL] line exists,
     every LLM start has a child bg_sync_ready outcome=loaded, no "load FAILED" line.
  3  each SEG run: |segment sum - (endpoint - first violation)| <= 0.01 s and no
     candidate with d_j < s_j. A run without first_violation: 해당 없음 (not a failure).
  4  each SEG run: (epoch - monotonic) over all [T] lines varies <= 10 ms; if the run
     moves the LLM after combination_stable, parent and child bg_sync records exist
     (not required for R07, which has no LLM).
  5  each ON run: per view with arrivals and per metrics row, acct_gap in [0, 3] except
     rows inside that view's apply_start..apply_done or a restart_start..restart_done
     window (+-1 s for the 1 s row grid) -- the pilot-1 tolerance; and at the run end
     every [ACCT_FINAL] view gap in [0, 3].
  6  each SEG run: every row from first warmup_reset + 3 s on has
     |v_score - v_score_noreset| <= 1e-6.
  7  R15: at every metrics row, sum_v qfull_cum >= drop_count.
  8  each ON run: judge verdict (v3.1 4.7 + v3.4 6절) is 유효.
  9  R08: a child bg_sync_ready device=npu outcome=loaded and a bg_first_token
     device=npu exist. first_violation is not required.
  10 R16: shed_judge actual_mono >= planned_mono; if shedding activated, the
     shed_first_drop monotonic time >= shed_judge actual_mono. No shed_judge event
     (criterion undefined / outside window) -> 판정 불가 (not PASS).
  11 check_schedules.json: n_checked 515, n_fail 0; campaign_plan.json rebuilt in memory
     equals the stored file, 505 runs, no duplicate run_id; and every pilot-2 run passes
     check_schedules.check_run against its scenario's main run.
"""
import csv, glob, importlib.util, json, os, re, statistics as st, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "03_offline"))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "04_pilot"))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "05_campaign"))
import export_phase_times as ept
import judge as J
import common

spec = importlib.util.spec_from_file_location("rfr", os.path.join(PROJECT, "scripts", "recompute_from_run.py"))
rfr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rfr)
spec = importlib.util.spec_from_file_location("ap1", os.path.join(PROJECT, "jsa_rerun", "04_pilot", "analyze_pilot.py"))

ON = ["R02", "R04", "R06", "R07", "R08", "R09", "R10", "R11", "R12", "R13", "R14", "R15", "R16", "R17"]
OFF = ["R01", "R03", "R05"]
SEG = ["R02", "R04", "R06", "R07", "R08"]
VIEWS = ("view1", "view2", "view3", "view4")

MILE = [(re.compile(r"\[Executor\] Starting schedule: (\S+)"), "start {}"),
        (re.compile(r"QoS-triggered advance: combo=\S+ placement identical"), "skip"),
        (re.compile(r"QoS-triggered advance: saturated"), "reject saturated"),
        (re.compile(r"QoS-triggered advance: backlog not draining"), "reject not_draining"),
        (re.compile(r"QoS-triggered advance: no-dwell"), "advance no_dwell"),
        (re.compile(r"QoS-trigger: combo=(\S+) validated \(V"), "commit_v {}"),
        (re.compile(r"QoS-trigger: combo=(\S+) validated \(backlog"), "commit_slope {}"),
        (re.compile(r"commit-and-stay: committed '(\S+)'"), "committed {}"),
        (re.compile(r"exhausted -> revert to best \(cand=(\S+),"), "revert_to {}"),
        (re.compile(r"\[bg-llm\] (start|stop) (\S+)"), "bg {} {}")]   # = pilot-1 analyze_pilot.MILE


def milestones(d):
    out = []
    for ln in open(os.path.join(d, "executor.log"), errors="replace"):
        for rx, fmt in MILE:
            m = rx.search(ln)
            if m:
                out.append(fmt.format(*m.groups()))
    return out


def rows_of(d):
    return list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))


def windows_for(ev, view):
    w, opn, opn_r = [], None, None
    for e in ev:
        if e.get("scope") == "view" and e.get("view") == view:
            if e["ev"] == "apply_start":
                opn = e["mono"]
            elif e["ev"] == "apply_done" and opn is not None:
                w.append((opn, e["mono"])); opn = None
        if e["ev"] == "restart_start":
            opn_r = e["mono"]
        if e["ev"] == "restart_done" and opn_r is not None:
            w.append((opn_r, e["mono"])); opn_r = None
    return w


def load_state():
    plan = {r["run_id"]: r for r in json.load(open(os.path.join(HERE, "pilot2_plan.json")))["runs"]}
    st_ = [json.loads(l) for l in open(os.path.join(HERE, "pilot2_state.jsonl"))]
    last, attempts = {}, {}
    for s in st_:
        last[s["run_id"]] = s
        attempts.setdefault(s["run_id"], []).append(s)
    P = {}
    for rid, s in last.items():
        key = rid.split("-")[1]
        P[key] = (os.path.join(PROJECT, s["run_dir"]) if s.get("run_dir") else None, plan[rid], s,
                  attempts[rid])
    return P


def one_ref(d):
    rows = rows_of(d)
    rep = rfr.compute(rfr.load_metrics(d), 1.0)
    tf = [float(r["total_fps"]) for r in rows]
    commit = [m.split(" ", 1)[1] for m in milestones(d) if m.startswith("committed ")]
    rv = [m.split(" ", 1)[1] for m in milestones(d) if m.startswith("revert_to ")]
    return {"persist_s": rep.get("persist_s"), "tfps_all": st.mean(tf), "tfps_last10": st.mean(tf[-10:]),
            "decided": (commit or rv or [None])[-1], "decision": "commit" if commit else "revert" if rv else None}


def main():
    P = load_state()
    R = {"items": {}, "must_report": {}, "reference": {}, "runs": {}}
    an = {}
    for k, (d, pl, s, att) in sorted(P.items()):
        R["runs"][k] = {"run_id": pl["run_id"], "switch": pl["switch"], "attempts": len(att),
                        "attempt_verdicts": [a.get("verdict") for a in att],
                        "attempt_dirs": [a.get("run_dir") for a in att],
                        "run_dir": os.path.relpath(d, PROJECT) if d else None, "verdict": s.get("verdict"),
                        "verdict_v31": s.get("verdict_v31"), "v34_reasons": s.get("v34_reasons"),
                        "path": s.get("path"), "rc": s.get("executor_rc"), "missing": s.get("missing"),
                        "n_exec_start": s.get("n_exec_start"), "n_exec_start_planned": s.get("n_exec_start_planned")}
        if d and os.path.isdir(d) and pl["switch"] == "on":
            an[k] = ept.analyze(d)
    old_bg = [r["dir"] for r in common.main_runs() if r["tag"] == "q3" and r["method"] == "BoundGuard"]
    old_hdr = open(os.path.join(old_bg[0], "metrics.csv")).readline()
    old_m = {os.path.basename(o): milestones(o) for o in old_bg}
    # 1
    it1 = {}
    for k in OFF:
        d = P[k][0]
        m = milestones(d)
        same = [n for n, mm in old_m.items() if mm == m]
        hdr = open(os.path.join(d, "metrics.csv")).readline() == old_hdr
        new_lines = sum(1 for l in open(os.path.join(d, "executor.log"), errors="replace")
                        if l.startswith(("[T] ", "[SHED]", "[ACCT2]", "[ACCT_FINAL]")))
        it1[k] = {"milestones": m, "identical_to_0729": same, "header_identical": hdr,
                  "instrumentation_lines": new_lines, "pass": bool(same) and hdr and new_lines == 0}
    R["items"]["1"] = {"pass": all(v["pass"] for v in it1.values()), "runs": it1,
                       "0729_milestones": old_m}
    # 2, 8
    it2, it8 = {}, {}
    for k in ON:
        d, pl, s, _ = P[k]
        lines = open(os.path.join(d, "executor.log"), errors="replace").read().splitlines()
        ev = ept.parse_T(os.path.join(d, "executor.log"))
        a = an[k]
        rows = rows_of(d)
        miss = J.required_missing(d, pl["method"], ev, a, rows)
        starts = sum(1 for e in ev if e["ev"] == "apply_start" and e.get("scope") == "bg" and e.get("action") == "start")
        loaded = sum(1 for e in ev if e["ev"] == "bg_sync_ready" and e.get("side") == "child"
                     and e.get("outcome") == "loaded")
        af = any(l.startswith("[ACCT_FINAL] ") for l in lines)
        lf = sum(1 for l in lines if "load FAILED" in l)
        it2[k] = {"missing": miss, "acct_final": af, "llm_starts": starts, "child_loaded": loaded,
                  "load_failed_lines": lf, "pass": not miss and af and loaded >= starts and lf == 0}
        it8[k] = {"verdict": s.get("verdict"), "attempts": [x.get("verdict") for x in P[k][3]],
                  "pass": s.get("verdict") == "유효"}
    R["items"]["2"] = {"pass": all(v["pass"] for v in it2.values()), "runs": it2}
    R["items"]["8"] = {"pass": all(v["pass"] for v in it8.values()), "runs": it8}
    # 3, 4, 6
    it3, it4, it6 = {}, {}, {}
    for k in SEG:
        d = P[k][0]; a = an[k]
        if a.get("t_first_violation_mono") is None:
            it3[k] = {"applicable": False, "pass": True, "note": "해당 없음 (first_violation 없음)"}
        else:
            diff = a.get("sum_minus_endpoint_s")
            dbs = a.get("decided_before_service") or []
            it3[k] = {"applicable": True, "path": a.get("path"), "sum_minus_endpoint_s": diff,
                      "decided_before_service": dbs,
                      "pass": diff is not None and abs(diff) <= 0.01 and not dbs}
        ev = ept.parse_T(os.path.join(d, "executor.log"))
        offs = [e["epoch"] - e["mono"] for e in ev]
        bg = a.get("bg_sync", [])
        moved = any(t["kind"] == "llm_start" for t in a.get("transitions", []) if t["phase"] != "combination_stable")
        par = any(x[0] == "bg_sync_start" and x[1] == "parent" for x in bg)
        chi = any(x[0] == "bg_sync_ready" and x[1] == "child" for x in bg)
        spread = (max(offs) - min(offs)) * 1000
        it4[k] = {"offset_spread_ms": round(spread, 2), "child_minus_parent_ms": a.get("clock_offset_child_minus_parent_ms"),
                  "llm_moved_after_stable": moved, "bg_parent": par, "bg_child": chi,
                  "pass": spread <= 10.0 and ((par and chi) if moved else True)}
        rows = rows_of(d)
        wr = next(e for e in ev if e["ev"] == "warmup_reset")
        bad = [(r["timestamp"], r["v_score"], r["v_score_noreset"]) for r in rows
               if float(r["mono_s"]) >= wr["mono"] + 3.0 and r["v_score_noreset"] != ""
               and abs(float(r["v_score"]) - float(r["v_score_noreset"])) > 1e-6]
        n_after = sum(1 for r in rows if float(r["mono_s"]) >= wr["mono"] + 3.0)
        it6[k] = {"rows_after": n_after, "rows_differ": len(bad), "first_differ": bad[:5], "pass": not bad}
    R["items"]["3"] = {"pass": all(v["pass"] for v in it3.values()), "runs": it3}
    R["items"]["4"] = {"pass": all(v["pass"] for v in it4.values()), "runs": it4}
    R["items"]["6"] = {"pass": all(v["pass"] for v in it6.values()), "runs": it6}
    # 5
    it5 = {}
    for k in ON:
        d = P[k][0]
        rows = rows_of(d)
        ev = ept.parse_T(os.path.join(d, "executor.log"))
        worst, worst_out, viol = {}, {}, []
        for v in VIEWS:
            col = f"{v}_acct_gap"
            if col not in rows[0] or not any(int(r[f"{v}_arrived_cum"]) for r in rows):
                continue
            ws = windows_for(ev, v)
            g_all = [int(r[col]) for r in rows]
            worst[v] = [min(g_all), max(g_all)]
            outs = []
            for r in rows:
                t = float(r["mono_s"])
                if not any(a0 - 1.0 <= t <= a1 + 1.0 for a0, a1 in ws):
                    g = int(r[col]); outs.append(g)
                    if g < 0 or g > 3:
                        viol.append((v, r["timestamp"], g))
            worst_out[v] = [min(outs), max(outs)] if outs else None
        af = an[k].get("acct_final") or {}
        endg = {v: x["gap"] for v, x in (af.get("views") or {}).items() if x["arrived"]}
        endbad = {v: g for v, g in endg.items() if not (0 <= g <= 3)}
        it5[k] = {"gap_min_max_all_rows": worst, "gap_min_max_outside_windows": worst_out,
                  "row_violations": viol[:10], "n_row_violations": len(viol), "end_gap": endg,
                  "pass": not viol and bool(af) and not endbad}
    R["items"]["5"] = {"pass": all(v["pass"] for v in it5.values()), "runs": it5}
    # 7
    d = P["R15"][0]
    rows = rows_of(d)
    bad, falls = [], []
    for i, r in enumerate(rows):
        qf = sum(int(r[f"{v}_qfull_cum"]) for v in VIEWS)
        if qf < int(r["drop_count"]):
            bad.append((r["timestamp"], qf, r["drop_count"]))
        if i and int(r["drop_count"]) < int(rows[i - 1]["drop_count"]):
            falls.append({"ts": r["timestamp"], "drop_before": int(rows[i - 1]["drop_count"]),
                          "qfull_cum_before": sum(int(rows[i - 1][f"{v}_qfull_cum"]) for v in VIEWS)})
    R["items"]["7"] = {"pass": not bad, "rows_violating": bad[:5], "drop_count_falls": falls,
                       "qfull_cum_last": sum(int(rows[-1][f"{v}_qfull_cum"]) for v in VIEWS),
                       "drop_count_last": int(rows[-1]["drop_count"])}
    # 9
    ev8 = ept.parse_T(os.path.join(P["R08"][0], "executor.log"))
    ld = [e for e in ev8 if e["ev"] == "bg_sync_ready" and e.get("side") == "child" and e.get("device") == "npu"]
    ft = [e for e in ev8 if e["ev"] == "bg_first_token" and e.get("device") == "npu"]
    R["items"]["9"] = {"pass": any(e.get("outcome") == "loaded" for e in ld) and bool(ft),
                       "npu_ready_child": [{k: e.get(k) for k in ("outcome", "load_ms", "mono")} for e in ld],
                       "npu_first_token": [{k: e.get(k) for k in ("n_out", "total_ms", "gen_start_mono", "mono")} for e in ft],
                       "first_violation": an["R08"].get("t_first_violation_mono"),
                       "L_pre_activation_s": an["R08"].get("L_pre_activation_s")}
    # 10
    ev16 = ept.parse_T(os.path.join(P["R16"][0], "executor.log"))
    sj = next((e for e in ev16 if e["ev"] == "shed_judge"), None)
    sf = next((e for e in ev16 if e["ev"] == "shed_first_drop"), None)
    shed_lines = [l.strip() for l in open(os.path.join(P["R16"][0], "executor.log"), errors="replace")
                  if l.startswith("[SHED]")]
    act = any(" activated " in l for l in shed_lines)
    if sj is None:
        p10 = "판정 불가"
    else:
        ok = float(sj["actual_mono"]) >= float(sj["planned_mono"])
        if act:
            ok = ok and sf is not None and sf["mono"] >= float(sj["actual_mono"])
        p10 = ok
    R["items"]["10"] = {"pass": p10, "shed_judge": sj and {k: sj.get(k) for k in ("planned_mono", "actual_mono", "late_ms", "resched")},
                        "activated": act, "shed_first_drop": sf and {"mono": sf["mono"], "view": sf.get("view"), "n": sf.get("n")},
                        "shed_lines": shed_lines}
    # 11
    cs = json.load(open(os.path.join(PROJECT, "jsa_rerun", "05_campaign", "check_schedules.json")))
    chk = subprocess.run([os.path.join(PROJECT, ".venv", "bin", "python3"),
                          os.path.join(PROJECT, "jsa_rerun", "05_campaign", "run_campaign_jsa.py"), "check"],
                         capture_output=True, text=True, cwd=PROJECT)
    cj = json.loads(chk.stdout.strip().splitlines()[-1])
    import check_schedules as CS
    import yaml
    plan = json.load(open(os.path.join(PROJECT, "jsa_rerun", "05_campaign", "campaign_plan.json")))["runs"]
    mains = {r["scenario"]: r for r in plan if r["bundle"] == 1 and r["method"] == "BoundGuard" and r["rep"] == 0}
    p2c = {}
    for k, (d, pl, s, _) in sorted(P.items()):
        if pl["scenario"] in mains:
            m = mains[pl["scenario"]]
            p2c[k] = CS.check_run(pl, CS.load(m["schedule"]), m) or "PASS"
        else:
            p2c[k] = "n/a (no main schedule for this scenario)"
    R["items"]["11"] = {"pass": cs["n_checked"] == 515 and cs["n_fail"] == 0 and cj["rebuilt_equals_stored"]
                        and cj["rebuilt"]["n"] == 505 and not cj["rebuilt"]["duplicates"]
                        and all(v in ("PASS",) or str(v).startswith("n/a") for v in p2c.values()),
                        "check_schedules": {"n_checked": cs["n_checked"], "n_fail": cs["n_fail"]},
                        "campaign_plan": cj, "pilot2_schedule_check": p2c}
    # must report
    mr = {}
    mr["revert_placement"] = {k: {"path": an[k].get("path"), "revert_placement": an[k].get("revert_placement"),
                                  "revert_llm_move_needed": an[k].get("revert_llm_move_needed"),
                                  "at_revert": an[k].get("placement_check_revert"),
                                  "at_end": an[k].get("placement_check_end")}
                              for k in an if an[k].get("path") == "revert"}
    mr["placement_end_all"] = {k: an[k].get("placement_check_end") for k in an}
    mr["R08"] = R["items"]["9"]
    mr["first_done"] = {k: [{"combo": c["combo"], **f} for c in an[k].get("candidates", []) for f in c["first_done"]]
                        for k in an}
    mr["revert_first_done"] = {k: an[k].get("revert_first_done") for k in an if an[k].get("revert_first_done")}
    mr["first_done_negative"] = {k: an[k].get("first_done_negative") for k in an if an[k].get("first_done_negative")}
    mr["shed_R16"] = R["items"]["10"]
    R["must_report"] = mr
    # reference
    ref = {}
    ref["q3_BoundGuard_0729"] = {os.path.basename(o): one_ref(o) for o in old_bg}
    ref["R01_R06"] = {k: {"switch": P[k][1]["switch"], **one_ref(P[k][0])} for k in ("R01", "R02", "R03", "R04", "R05", "R06")}
    ref["cand_rows"] = {k: [{x: c.get(x) for x in ("combo", "skip", "pre_service_s", "validate_window_s",
                                                    "service_to_decision_s", "ctrl_v", "ctrl_slope", "ctrl_sat_views",
                                                    "ctrl_drop_delta", "verdict", "bg_sync_s", "a_to_s_s")}
                            for c in an[k].get("candidates", [])] for k in an}
    ref["transitions"] = {k: [{x: t.get(x) for x in ("phase", "who", "kind", "delta_s", "xfer_lost")}
                              for t in an[k].get("transitions", [])] for k in an}
    ref["retired_pending_max"] = {k: an[k].get("retired_pending_max") for k in an}
    ref["acct_final"] = {k: {v: {x: y for x, y in vv.items() if x != "retired"} for v, vv in
                             ((an[k].get("acct_final") or {}).get("views") or {}).items() if vv["arrived"]}
                         for k in an}
    ref["retired_detail"] = {k: {v: vv["retired"] for v, vv in ((an[k].get("acct_final") or {}).get("views") or {}).items()
                                 if vv.get("retired")} for k in an}
    ref["phase"] = {k: {x: an[k].get(x) for x in ("path", "L_s", "L_pre_activation_s", "E1_s", "E2_s", "E3_s",
                                                   "E3_endpoint_s", "revert_service_rel_fv_s", "k_evaluated",
                                                   "k_traversed", "n_skip", "delta_max_observed_s", "cmp_L_k_TvDmax_s",
                                                   "cmp_T_Ncand_TvD_s", "t_r_v_score_noreset_rel_fv_s",
                                                   "t_r_v_score_rel_fv_s", "peak_V", "terminal_V", "xfer_lost",
                                                   "miss_rate_acct_final", "pre_service_s_sum", "llm_final_device",
                                                   "n_exec_start", "segments")} for k in an}
    ref["cand_time"] = {k: an[k].get("cand_time") for k in an}
    R["reference"] = ref
    json.dump(R, open(os.path.join(HERE, "pilot2_analysis.json"), "w"), indent=1, ensure_ascii=False, default=str)
    for k in sorted(R["items"], key=int):
        print(k, R["items"][k]["pass"])


if __name__ == "__main__":
    main()
