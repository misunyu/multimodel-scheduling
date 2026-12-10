#!/usr/bin/env python3
"""v3.1 3단계 pilot: pass items 1-10 and the reference items, from the pilot runs.

Pass rules fixed before the pilot results were read (this file was written while the
pilot was running):
  1  P1 (switches off): sequence of executor decisions and applied combos equals a 7/29
     q3 BoundGuard run; metrics.csv header equals 7/29.
  2  P2-P4, P9: judge.required_missing() is empty.
  3  P2-P4: |segment sum - endpoint| <= 0.1 s and no validation window overlapping or
     separated from its candidate's service start (validation_started_before_service
     empty, no negative segment).
  4  P2-P4: (epoch - monotonic) spread within the run <= 10 ms; for runs with an LLM
     move, both parent and child bg_sync lines are present.
  5  P2-P9: per view and per metrics row, acct_gap in [0, 3] (worker 1 + output queue 1
     + handler 1), except rows inside that view's own apply_start..apply_done window or
     a restart window (+1 s for the 1 s row grid).
  6  P2-P4: every row from first warmup_reset + 3 s on has |v_score_noreset - v_score|
     <= 1e-6 (the CSV precision).
  7  P6: at every metrics row, sum_v qfull_cum >= drop_count (incl. the row just before
     drop_count falls).
  8  P3, P9: judge verdict 유효.
  9  check_schedules.json: n_fail == 0.
  10 campaign_plan.json: no duplicate run_id, bundle counts match 4.6 (bundle 3 = 30 now).
"""
import csv, datetime, glob, importlib.util, json, math, os, re, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "03_offline"))
import export_phase_times as ept
import judge as J
import common

spec = importlib.util.spec_from_file_location("rfr", os.path.join(PROJECT, "scripts", "recompute_from_run.py"))
rfr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rfr)
spec = importlib.util.spec_from_file_location("aq", os.path.join(PROJECT, "scripts", "analyze_q15.py"))
aq = importlib.util.module_from_spec(spec); spec.loader.exec_module(aq)

state = [json.loads(l) for l in open(os.path.join(HERE, "pilot_state.jsonl"))]
plan = {r["run_id"]: r for r in json.load(open(os.path.join(HERE, "pilot_plan.json")))["runs"]}
last = {}
for s in state:
    last[s["run_id"]] = s
P = {rid.split("-")[1]: (os.path.join(PROJECT, s["run_dir"]) if s.get("run_dir") else None, plan[rid], s)
     for rid, s in last.items()}

MILE = [(re.compile(r"\[Executor\] Starting schedule: (\S+)"), "start {}"),
        (re.compile(r"QoS-triggered advance: combo=\S+ placement identical"), "skip"),
        (re.compile(r"QoS-triggered advance: saturated"), "reject saturated"),
        (re.compile(r"QoS-triggered advance: backlog not draining"), "reject not_draining"),
        (re.compile(r"QoS-triggered advance: no-dwell"), "advance no_dwell"),
        (re.compile(r"QoS-trigger: combo=(\S+) validated \(V"), "commit_v {}"),
        (re.compile(r"QoS-trigger: combo=(\S+) validated \(backlog"), "commit_slope {}"),
        (re.compile(r"commit-and-stay: committed '(\S+)'"), "committed {}"),
        (re.compile(r"exhausted -> revert to best \(cand=(\S+),"), "revert_to {}"),
        (re.compile(r"\[bg-llm\] (start|stop) (\S+)"), "bg {} {}")]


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


def ref_cell(dirs):
    vals = {"persist_s": [], "tfps_all": [], "tfps_last10": []}
    for d in dirs:
        rep = rfr.compute(rfr.load_metrics(d), 1.0)
        vals["persist_s"].append(rep.get("persist_s") if isinstance(rep.get("persist_s"), float) else None)
        rows = rows_of(d)
        tf = [float(r["total_fps"]) for r in rows]
        vals["tfps_all"].append(st.mean(tf)); vals["tfps_last10"].append(st.mean(tf[-10:]))
    out = {}
    for k, v in vals.items():
        v2 = [x for x in v if x is not None]
        if len(v2) >= 2:
            m, s = st.mean(v2), st.stdev(v2)
            out[k] = {"n": len(v2), "min": min(v2), "max": max(v2), "mean": m, "sd_n1": s,
                      "pi95": [m - 3.04 * s, m + 3.04 * s], "values": v2}
        else:
            out[k] = {"n": len(v2), "values": v2}
    return out


def one(d):
    rows = rows_of(d)
    rep = rfr.compute(rfr.load_metrics(d), 1.0)
    tf = [float(r["total_fps"]) for r in rows]
    return {"persist_s": rep.get("persist_s"), "tfps_all": st.mean(tf), "tfps_last10": st.mean(tf[-10:]),
            "recovered": rep.get("recovered"), "t0": rep.get("t0"), "t_r": rep.get("t_r")}


def windows_for(ev, view):
    w = []
    opn = opn_r = None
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


def main():
    R = {"items": {}, "reference": {}, "runs": {}}
    an = {}
    for p, (d, pl, s) in P.items():
        if d and os.path.isdir(d):
            an[p] = ept.analyze(d) if pl["env"].get("FSRR_PHASE_TS") == "1" else None
            R["runs"][p] = {"run_dir": os.path.relpath(d, PROJECT), "verdict": s.get("verdict"),
                            "path": s.get("path"), "rc": s.get("executor_rc"),
                            "missing": s.get("missing"), "last_minus_planned_s": s.get("last_minus_planned_s")}
    old_bg = [r["dir"] for r in common.main_runs() if r["tag"] == "q3" and r["method"] == "BoundGuard"]
    # 1
    d1 = P["P1"][0]
    m1 = milestones(d1)
    same = [os.path.basename(o) for o in old_bg if milestones(o) == m1]
    hdr_same = (open(os.path.join(d1, "metrics.csv")).readline() ==
                open(os.path.join(old_bg[0], "metrics.csv")).readline())
    R["items"]["1"] = {"pass": bool(same) and hdr_same, "p1_milestones": m1,
                       "identical_to_0729_runs": same, "n_0729_runs": len(old_bg), "header_identical": hdr_same,
                       "0729_milestones_r0": milestones(old_bg[0])}
    # 2, 8
    it2 = {}
    for p in ("P2", "P3", "P4", "P9"):
        d, pl, s = P[p]
        it2[p] = s.get("missing")
    R["items"]["2"] = {"pass": all(v == [] for v in it2.values()), "missing": it2}
    R["items"]["8"] = {"pass": all(P[p][2].get("verdict") == "유효" for p in ("P3", "P9")),
                       "verdicts": {p: P[p][2].get("verdict") for p in ("P3", "P9")}}
    # 3, 4, 6
    it3, it4, it6 = {}, {}, {}
    for p in ("P2", "P3", "P4"):
        d = P[p][0]; a = an[p]
        endp = "sum_minus_E1_s" if "sum_minus_E1_s" in a else "sum_minus_E3_s"
        diff = a.get(endp)
        negs = [sg for sg in a.get("segments", []) if (sg["T_v_s"] < 0) or (sg["delta_s"] is not None and sg["delta_s"] < 0)]
        it3[p] = {"path": a.get("path"), endp: diff, "overlap": a.get("validation_started_before_service"),
                  "negative_segments": negs,
                  "segments": a.get("segments"), "L_s": a.get("L_s"),
                  "pass": diff is not None and abs(diff) <= 0.1 and not a.get("validation_started_before_service") and not negs}
        ev = ept.parse_T(os.path.join(d, "executor.log"))
        offs = [e["epoch"] - e["mono"] for e in ev]
        bg = a.get("bg_sync", [])
        moved_llm = any(t["kind"] in ("llm_start",) for t in a.get("transitions", []) if t["phase"] != "combination_stable")
        par = any(x[0] == "bg_sync_start" and x[1] == "parent" for x in bg)
        chi = any(x[0] == "bg_sync_ready" and x[1] == "child" for x in bg)
        it4[p] = {"offset_spread_ms": round((max(offs) - min(offs)) * 1000, 2),
                  "child_minus_parent_ms": a.get("clock_offset_child_minus_parent_ms"),
                  "llm_moved_after_stable": moved_llm, "bg_parent": par, "bg_child": chi,
                  "pass": (max(offs) - min(offs)) <= 0.010 and ((par and chi) if moved_llm else True)}
        rows = rows_of(d)
        wr = next(e for e in ev if e["ev"] == "warmup_reset")
        bad = [(r["timestamp"], r["v_score"], r["v_score_noreset"]) for r in rows
               if float(r["mono_s"]) >= wr["mono"] + 3.0 and r["v_score_noreset"] != ""
               and abs(float(r["v_score"]) - float(r["v_score_noreset"])) > 1e-6]
        n_after = sum(1 for r in rows if float(r["mono_s"]) >= wr["mono"] + 3.0)
        it6[p] = {"rows_after": n_after, "rows_differ": len(bad), "first_differ": bad[:5], "pass": not bad}
    R["items"]["3"] = {"pass": all(v["pass"] for v in it3.values()), "runs": it3}
    R["items"]["4"] = {"pass": all(v["pass"] for v in it4.values()), "runs": it4}
    R["items"]["6"] = {"pass": all(v["pass"] for v in it6.values()), "runs": it6}
    # 5
    it5 = {}
    for p in ("P2", "P3", "P4", "P5", "P6", "P7", "P8on", "P8off", "P9"):
        d = P[p][0]
        rows = rows_of(d)
        ev = ept.parse_T(os.path.join(d, "executor.log"))
        worst, worst_out, viol = {}, {}, []
        for v in ("view1", "view2", "view3", "view4"):
            col = f"{v}_acct_gap"
            if col not in rows[0]:
                continue
            ws = windows_for(ev, v)
            g_all = [int(r[col]) for r in rows]
            if not any(int(r[f"{v}_arrived_cum"]) for r in rows):
                continue
            worst[v] = [min(g_all), max(g_all)]
            outs = []
            for r in rows:
                t = float(r["mono_s"])
                inside = any(a0 - 1.0 <= t <= a1 + 1.0 for a0, a1 in ws)
                if not inside:
                    g = int(r[col]); outs.append(g)
                    if g < 0 or g > 3:
                        viol.append((v, r["timestamp"], g))
            worst_out[v] = [min(outs), max(outs)] if outs else None
        it5[p] = {"gap_min_max_all_rows": worst, "gap_min_max_outside_windows": worst_out,
                  "violations": viol[:10], "n_violations": len(viol), "pass": not viol}
    R["items"]["5"] = {"pass": all(v["pass"] for v in it5.values()), "runs": it5}
    # 7
    d = P["P6"][0]
    rows = rows_of(d)
    bad = []
    falls = []
    for i, r in enumerate(rows):
        qf = sum(int(r[f"{v}_qfull_cum"]) for v in ("view1", "view2", "view3", "view4"))
        if qf < int(r["drop_count"]):
            bad.append((r["timestamp"], qf, r["drop_count"]))
        if i and int(r["drop_count"]) < int(rows[i - 1]["drop_count"]):
            pq = sum(int(rows[i - 1][f"{v}_qfull_cum"]) for v in ("view1", "view2", "view3", "view4"))
            falls.append({"ts": r["timestamp"], "drop_before": int(rows[i - 1]["drop_count"]),
                          "qfull_cum_before": pq, "drop_after": int(r["drop_count"]), "qfull_cum_after": qf})
    last_q = sum(int(rows[-1][f"{v}_qfull_cum"]) for v in ("view1", "view2", "view3", "view4"))
    R["items"]["7"] = {"pass": not bad, "rows_violating": bad[:5], "drop_count_falls": falls,
                       "qfull_cum_last": last_q, "drop_count_last": int(rows[-1]["drop_count"]),
                       "ref_0729_reset_incl_drop_gpu_b0.5": "238-269 (03_offline 1-3)"}
    # 9, 10
    cs = json.load(open(os.path.join(PROJECT, "jsa_rerun", "05_campaign", "check_schedules.json")))
    R["items"]["9"] = {"pass": cs["n_fail"] == 0, "n_checked": cs["n_checked"], "n_fail": cs["n_fail"]}
    cp = json.load(open(os.path.join(PROJECT, "jsa_rerun", "05_campaign", "campaign_plan.json")))["check"]
    R["items"]["10"] = {"pass": not cp["duplicates"] and all(cp["counts_match"].values()), **cp}
    # reference: P1, P2 vs 7/29 q3 BoundGuard; P7 vs 7/29 q15gpu BoundGuard b0.5
    R["reference"]["q3_BoundGuard_0729"] = ref_cell(old_bg)
    R["reference"]["P1"] = one(P["P1"][0]); R["reference"]["P2"] = one(P["P2"][0])
    q15 = sorted(glob.glob(os.path.join(common.RUNS, "*_q15gpu_BoundGuard_b0.5_r*")))
    q15v = [aq.one_run(x) for x in q15]
    def cellv(f):
        v = [x[f] for x in q15v]; m, s = st.mean(v), st.stdev(v)
        return {"min": min(v), "max": max(v), "mean": m, "sd_n1": s, "pi95": [m - 3.04 * s, m + 3.04 * s], "values": v}
    R["reference"]["q15gpu_BoundGuard_b0.5_0729"] = {f: cellv(f) for f in ("p99", "miss_15ms", "drop")}
    p7 = aq.one_run(P["P7"][0])
    R["reference"]["P7"] = {f: p7[f] for f in ("p99", "miss_15ms", "drop", "served", "late_15ms", "arrived")}
    rows = rows_of(P["P7"][0])
    tot = {k: sum(int(rows[-1][f"{v}_{k}_cum"]) for v in ("view1", "view2", "view3")) for k in
           ("arrived", "done", "late", "qfull", "policy", "xfer_lost")}
    R["reference"]["P7_new_formula"] = {**tot, "miss": (tot["late"] + tot["qfull"] + tot["policy"] + tot["xfer_lost"]) / tot["arrived"],
                                        "note": "run-level counters up to the last metrics row"}
    # P5: v_score vs v_score_noreset, drop_count vs qfull_cum
    rows = rows_of(P["P5"][0])
    dv = [abs(float(r["v_score"]) - float(r["v_score_noreset"])) for r in rows if r["v_score_noreset"] != ""]
    R["reference"]["P5"] = {"rows": len(rows), "max_abs_v_diff": max(dv), "rows_v_differ": sum(1 for x in dv if x > 1e-6),
                            "drop_count_last": int(rows[-1]["drop_count"]),
                            "qfull_cum_last": sum(int(rows[-1][f"{v}_qfull_cum"]) for v in ("view1", "view2", "view3")),
                            "n_start_execution": sum("Starting execution with duration" in l for l in open(os.path.join(P["P5"][0], "executor.log"), errors="replace"))}
    # P8: shedding records
    for p in ("P8on", "P8off"):
        lines = [l.strip() for l in open(os.path.join(P[p][0], "executor.log"), errors="replace") if l.startswith("[SHED]")]
        R["reference"][p] = {"shed_lines": lines, "path": an[p].get("path"), "committed": an[p].get("committed")}
    # candidate configured vs actual
    R["reference"]["cand_time"] = {p: an[p].get("cand_time") for p in an if an[p]}
    R["reference"]["phase"] = {p: {k: an[p].get(k) for k in ("path", "L_s", "L_pre_activation_s", "E1_s", "E2_s",
                                                              "E3_s", "k_evaluated", "k_traversed", "delta_max_observed_s",
                                                              "cmp_L_k_TvDmax_s", "cmp_T_Ncand_TvD_s",
                                                              "t_r_v_score_noreset_rel_fv_s", "t_r_v_score_rel_fv_s",
                                                              "peak_V", "terminal_V", "t_controller_active_rel_fv_s")}
                               for p in an if an[p]}
    R["reference"]["transitions"] = {p: [{k: t[k] for k in ("phase", "who", "kind", "delta_s")} for t in an[p]["transitions"]]
                                     for p in an if an[p]}
    json.dump(R, open(os.path.join(HERE, "pilot_analysis.json"), "w"), indent=1, ensure_ascii=False, default=str)
    for k in sorted(R["items"], key=int):
        print(k, R["items"][k]["pass"])


if __name__ == "__main__":
    main()
