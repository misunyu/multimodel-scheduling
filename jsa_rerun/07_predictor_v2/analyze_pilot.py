#!/usr/bin/env python3
"""N2 pilot analysis (instruction v5 6절). Criteria and rule values below were written
before any pilot result was read (2026-12-09, pilot started 05:48 UTC; this header was
written while the first run was in progress and before any label was computed).

Inputs: design/design.json (pilot list), pilot/pilot_state.jsonl (verdicts, run dirs),
labels_v2.compute(), 06_results/export_load.analyze() (v4.3 3.8 feeder_cfg arrival ratio,
segment post_load = from the first load-raising rate_change, here the first rate_change,
to the last row), feature_check.py (item 7), train_v2.py (item 8 smoke).

Order of work:
  R3  E_100 = floor(min over valid 100 s pilot runs of (planned_end_mono - t_wr) - 2);
      E_60 the same over valid 60 s runs. planned_end_mono from export_phase_times.analyze.
  R4  o: for every valid 100 s non-anchor run, y2_arr (labels_v2) at o = 10, 15, 25 with
      E_100. Runs where any of the three is None are left out (count written). median
      |y2(10) - y2(25)| <= 0.01 -> o = 10; else median |y2(15) - y2(25)| <= 0.01 -> 15; else 25.
  Then all labels use (o, E_100) for 100 s runs and (o, E_60) for 60 s runs.

Pass conditions (100 s runs, anchors included; range-point 100 s runs only for 1, 2, 3, 10):
  1  every 100 s pilot run_id is 유효 within 3 attempts. 배치 불가 of an all-accelerator
     placement, or of N01's all-CPU or "vision acc + LLM CPU" -> fail. Other 배치 불가:
     written, pass. 미완료 -> fail. Range-point 배치 불가 is not a fail (but blocks 60 s).
  2  every valid 100 s run: y1, y2_cfg, y2_arr states in {값, 0 확인}; 측정 부족 count 0
     (arrival-미확인 cases counted too).
  3  every 100 s run whose main SLO verdict is 판정 불가 is 정지 확인.
  4  every f = 0.5 100 s run (non-range): every vision view's post_load ratio_cfg >= 0.95.
  5  every 100 s run with an LLM: every bg_gen call ending in the label window has n_out and
     total_ms; checked per device (cpu / gpu / npu); calls with decode_tps counted.
  6  every 100 s run with the LLM on the accelerator: >= 3 calls ending in the label window,
     and no v4.3 4.7 bg_gen rule hit (state llm_reasons empty).
  7  feature_check.py: for every placement of the five conditions, the training-table
     features (featurize_window with the (model, device) infps map) equal the ranking-code
     features (featurize_from_combo of the condition-B combo), max abs diff <= 1e-9.
  8  train_v2.py --smoke: the pilot table trains end to end through train_groupkfold
     (475a208, adapter), fold models predict every candidate through the ranking path,
     and per target the prediction equals _oof.csv on rows with a held-out prediction
     (y3: rows in y3 training). Outputs in pilot/train_smoke/, not used further.
  9  per platform: (max - min) / median of the three anchors' y1 <= 0.05.
  10 every run (100 s and 60 s, valid): every vision view has slo_ms_v and deadline_ms_late.

Rules (not pass conditions):
  R1  rate level 미달: a level f of the N-group is 미달 if some vision view of some valid
      100 s pilot run of an N-group at that f (N01, N06, and the range point N10 at f = 1.0)
      has post_load ratio_cfg < 0.95. f = 1.0 미달 -> 8 more runs per platform (N01 and
      N06, the same four placements each, f = 0.75, 100 s); 0.75 not 미달 -> highest level
      0.75; 0.75 미달 too -> no highest level. f = 0.25 미달 -> dropped. Anchor follows to
      the highest remaining level. E-group levels are not judged here (load_short in N3).
  R2  between placements: per (platform, group, view), max - min of ratio_cfg vs
      0.05 + q_cfg(max run) + q_cfg(min run): "배치와 무관" when <=. Written only.
  R5  window boundary size: share of views with done_inc > arrived_inc; queue at the
      window start and end. Written only.
  R7  N3 estimate from the mean wall time of the pilot runs of the chosen length (LLM / no
      LLM separately) x 1.07 x run counts.

60 s criteria (all must hold, else 100 s for everything). Comparison set: the 54 non-anchor
100 s runs (range points included); "cut" = labels and verdict recomputed from the same log
with rows mono <= t_wr + E_60 only and no [ACCT_FINAL] (window [t_wr + o, t_wr + E_60]);
"full" = (o, E_100) with the whole log. A run whose cut window has a B or C boundary in some
view, or an arrival check other than 가 in the label window, is left out of a-e (count;
> 11 left out -> no 60 s).
  a  SLO verdict (with stop confirmation) equal cut vs full on every included run.
  b  y1: |cut - full| / full <= 0.10 on all, <= 0.05 on >= 90 %; full = 0 needs cut = 0.
  c  y2_cfg and y2_arr: |cut - full| <= 0.10 on all, <= 0.03 on >= 90 % (each label).
  d  y3_valid runs: |cut - full| / full <= 0.10 on all; every accelerator-LLM run has >= 3
     calls ending in the cut window.
  e  the 90 % parts of b and c hold inside each stratum: all-CPU runs, f = 1.0 runs,
     LLM-on-CPU runs, range-point runs (range points: in all 6, i.e. <= 0.05 / <= 0.03).
  f  the 30 real 60 s runs: all 유효; label 측정 부족 0; every 판정 불가 is 정지 확인; every
     accelerator-LLM run >= 3 calls in its window; accounting within v4.3 tolerance (part
     of 유효).
  g  real 60 s SLO verdict vs the same point's 100 s run: vs the cut verdict when that run
     is in the a-e set, else vs the full verdict. Points where either side is 판정 불가
     without stop confirmation are left out (count). Differences <= 2 of 30; the 6 range
     points: no difference and none left out. Differences listed.
  h  real 60 s labels vs the same point's 100 s full labels: y1 rel diff <= 0.10, y2_cfg and
     y2_arr abs diff <= 0.10, y3 rel diff <= 0.10 where y3_valid on both; all three hold at
     >= 27 of 30 points and at all 6 range points.
  A range point without a valid 100 s / 60 s pair, or whose pair's SLO verdict cannot be
  confirmed, -> no 60 s.
"Same point" = same platform, workload, f, placement code. Relative differences use the
100 s (full) value as the denominator.

usage: analyze_pilot.py  -> pilot/pilot_analysis.json, pilot/pilot_labels.csv
"""
import csv, json, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
import labels_v2 as LB
import export_load as EL
import export_phase_times as ept

O_CANDS = (10, 15, 25)


def valid_runs(state):
    out = {}
    for x in state:
        if x.get("run_status") == "완료":
            out[x["run_id"]] = x
    return out


def statuses(state):
    st_ = {}
    for x in state:
        if x.get("run_status"):
            st_[x["run_id"]] = x["run_status"]
    return st_


def cut_compute(rd, run, o, E):
    """Labels from the log cut at t_wr + E: rows after it and [ACCT_FINAL] are dropped."""
    orig_load = LB.load_run

    def cut_load(rd_):
        ev, rows, af, cfg = orig_load(rd_)
        wr = next(e for e in ev if e["ev"] == "warmup_reset")
        rows = [r for r in rows if r["_m"] <= wr["mono"] + E]
        ev = [e for e in ev if e["mono"] <= wr["mono"] + E]
        return ev, rows, None, cfg
    LB.load_run = cut_load
    try:
        return LB.compute(rd, run, o, E)
    finally:
        LB.load_run = orig_load


def slo_key(lab):
    s = lab["slo"]
    return s["verdict"] + (" (정지 확인)" if s.get("stop_confirmed") else "")


def main():
    d = json.load(open(os.path.join(HERE, "design", "design.json")))
    runs = {r["run_id"]: r for r in d["pilot"]}
    state = [json.loads(l) for l in open(os.path.join(HERE, "pilot", "pilot_state.jsonl")) if '"run_id"' in l]
    V, S = valid_runs(state), statuses(state)
    rd = lambda rid: os.path.join(PROJECT, V[rid]["run_dir"])
    res = {"n_run_ids": len(runs), "status_counts": {}, "statuses": S}
    for s in S.values():
        res["status_counts"][s] = res["status_counts"].get(s, 0) + 1
    r100 = [k for k, r in runs.items() if r["length_s"] == 100]
    r60 = [k for k, r in runs.items() if r["length_s"] == 60]
    # R3: E
    span = {}
    for k in V:
        a = ept.analyze(rd(k))
        ev = ept.parse_T(os.path.join(rd(k), "executor.log"))
        wr = next(e for e in ev if e["ev"] == "warmup_reset")
        span[k] = a["planned_end_mono"] - wr["mono"]
    E100 = math.floor(min(span[k] for k in r100 if k in V) - 2)
    E60 = math.floor(min(span[k] for k in r60 if k in V) - 2)
    res["R3"] = {"E_100": E100, "E_60": E60,
                 "span_100_min": min(span[k] for k in r100 if k in V),
                 "span_60_min": min(span[k] for k in r60 if k in V),
                 "span_100_max": max(span[k] for k in r100 if k in V),
                 "span_60_max": max(span[k] for k in r60 if k in V)}
    # R4: o
    y2o = {}
    for k in r100:
        if k in V and runs[k]["kind"] != "anchor":
            y2o[k] = {oo: LB.compute(rd(k), runs[k], oo, E100)["y2_arr"] for oo in O_CANDS}
    usable = {k: v for k, v in y2o.items() if all(v[oo] is not None for oo in O_CANDS)}
    m10 = st.median(abs(v[10] - v[25]) for v in usable.values())
    m15 = st.median(abs(v[15] - v[25]) for v in usable.values())
    o = 10 if m10 <= 0.01 else 15 if m15 <= 0.01 else 25
    res["R4"] = {"o": o, "median_abs_10_25": m10, "median_abs_15_25": m15, "n_used": len(usable),
                 "n_left_out": len(y2o) - len(usable)}
    # labels
    L = {}
    for k in V:
        L[k] = LB.compute(rd(k), runs[k], o, E100 if runs[k]["length_s"] == 100 else E60)
    loads = {}
    for k in V:
        recs, _ = EL.analyze(rd(k))
        loads[k] = {x["view"]: x for x in recs if x["segment"] == "post_load"}
    # pass conditions
    P = {}
    acc_codes = lambda r: set(r["placement_code"]) == {r["platform"][0]}
    bad1 = []
    for k in r100:
        s = S.get(k)
        r = runs[k]
        if s == "완료":
            continue
        crit = (acc_codes(r) or (r["workload"] == "N01" and r["placement_code"] in
                                 ("c" * len(r["ws"]), r["platform"][0] * len(r["vision"]) + "c")))
        if s == "배치 불가" and r.get("pilot_role") == "range":
            continue
        if s == "배치 불가" and not crit:
            continue
        bad1.append((k, s))
    P[1] = {"pass": not bad1, "bad": bad1,
            "placement_impossible": [k for k, s in S.items() if s == "배치 불가"]}
    v100 = [k for k in r100 if k in V]
    bad2 = [(k, L[k]["y1_state"], L[k]["y2_cfg_state"], L[k]["y2_arr_state"]) for k in v100
            if "측정 부족" in (L[k]["y1_state"], L[k]["y2_cfg_state"], L[k]["y2_arr_state"])]
    P[2] = {"pass": not bad2, "bad": bad2}
    bad3 = [k for k in v100 if L[k]["slo"]["verdict"] == "판정 불가" and not L[k]["slo"].get("stop_confirmed")]
    P[3] = {"pass": not bad3, "bad": bad3, "n_undecidable": sum(1 for k in v100 if L[k]["slo"]["verdict"] == "판정 불가")}
    bad4 = []
    for k in v100:
        r = runs[k]
        if r["f"] == 0.5 and r.get("pilot_role") != "range" and r["kind"] != "anchor":
            for v in [f"view{i}" for i in range(1, len(r["vision"]) + 1)]:
                rc = (loads[k].get(v) or {}).get("ratio_cfg")
                if rc is None or rc < 0.95:
                    bad4.append((k, v, rc))
    P[4] = {"pass": not bad4, "bad": bad4}
    bad5, dec5, dev5 = [], 0, {}
    for k in v100:
        if runs[k]["has_llm"]:
            lab = L[k]
            dev5[lab["llm_device"]] = dev5.get(lab["llm_device"], 0) + 1
            if not lab["llm_all_calls_have_fields"]:
                bad5.append(k)
            dec5 += lab["decode_tps_n"] or 0
    P[5] = {"pass": not bad5, "bad": bad5, "runs_per_device": dev5, "calls_with_decode_tps": dec5}
    bad6 = []
    for k in v100:
        r = runs[k]
        if r["has_llm"] and r["placement"]["llama1b"] != "cpu":
            if (L[k]["llm_calls"] or 0) < 3 or V[k].get("llm_reasons"):
                bad6.append((k, L[k]["llm_calls"], V[k].get("llm_reasons")))
    P[6] = {"pass": not bad6, "bad": bad6}
    fc_p = os.path.join(HERE, "pilot", "feature_check.json")
    fc = json.load(open(fc_p)) if os.path.isfile(fc_p) else None
    P[7] = {"pass": bool(fc) and fc["max_abs_diff"] <= 1e-9 and fc["n_errors"] == 0, "detail": fc}
    sm_p = os.path.join(HERE, "pilot", "train_smoke", "smoke_result.json")
    sm = json.load(open(sm_p)) if os.path.isfile(sm_p) else None
    P[8] = {"pass": bool(sm) and sm.get("pass") is True, "detail": sm}
    P[9] = {}
    for pl in ("npu", "gpu"):
        ys = [L[k]["y1"] for k in v100 if runs[k]["kind"] == "anchor" and runs[k]["platform"] == pl
              and L[k]["y1"] is not None]
        val = (max(ys) - min(ys)) / st.median(ys) if len(ys) == 3 and st.median(ys) > 0 else None
        P[9][pl] = {"y1": ys, "spread": val, "pass": val is not None and val <= 0.05}
    P[9]["pass"] = all(P[9][pl]["pass"] for pl in ("npu", "gpu"))
    bad10 = [k for k in V if any(vv.get("slo_ms_v") is None or vv.get("deadline_ms_late") is None
                                  for vv in L[k]["views"].values())]
    P[10] = {"pass": not bad10, "bad": bad10,
             "slo_equals_deadline_all": all(L[k]["slo_equals_deadline"] for k in V)}
    res["pass"] = {str(i): P[i] for i in P}
    res["all_pass"] = all(P[i]["pass"] for i in P)
    # R1 rate levels
    lev = {}
    for k in v100:
        r = runs[k]
        if r["family"] == "N" and r["kind"] != "anchor":
            for v in [f"view{i}" for i in range(1, len(r["vision"]) + 1)]:
                rc = (loads[k].get(v) or {}).get("ratio_cfg")
                lev.setdefault(r["f"], []).append((k, v, rc))
    res["R1"] = {str(f): {"min_ratio_cfg": min((x[2] for x in xs if x[2] is not None), default=None),
                          "under": [x for x in xs if x[2] is None or x[2] < 0.95]} for f, xs in sorted(lev.items())}
    res["R1"]["미달"] = [f for f in res["R1"] if res["R1"][f]["under"]]
    # R2 between placements
    grp = {}
    for k in v100:
        r = runs[k]
        if r["kind"] == "anchor":
            continue
        for v, x in loads[k].items():
            if x.get("ratio_cfg") is not None:
                grp.setdefault((r["platform"], r["workload"], r["f"], v), []).append((x["ratio_cfg"], x["q_cfg"] or 0, k))
    r2 = []
    for key, xs in grp.items():
        if len(xs) >= 2:
            hi, lo = max(xs), min(xs)
            r2.append({"group": "|".join(map(str, key)), "spread": round(hi[0] - lo[0], 4),
                       "limit": round(0.05 + hi[1] + lo[1], 4), "independent": hi[0] - lo[0] <= 0.05 + hi[1] + lo[1]})
    res["R2"] = {"n": len(r2), "n_independent": sum(1 for x in r2 if x["independent"]), "rows": r2}
    # R5
    nviews = sum(len(L[k]["views"]) for k in V)
    res["R5"] = {"views_done_gt_arrived": sum(L[k]["n_done_gt_arrived"] for k in V), "n_views": nviews,
                 "queue_start_max": max((vv["queue_start"] or 0) for k in V for vv in L[k]["views"].values()),
                 "queue_end_max": max((vv["queue_end"] or 0) for k in V for vv in L[k]["views"].values())}
    # 60 s criteria
    res["sixty"] = sixty(runs, V, L, rd, o, E60, E100)
    # R7 wall times
    walls = {}
    for x in state:
        if x.get("run_id") in runs and x.get("wall_s"):
            r = runs[x["run_id"]]
            walls.setdefault((r["length_s"], r["has_llm"]), []).append(x["wall_s"])
    res["R7_wall_mean_s"] = {f"{a}s_{'llm' if b else 'nollm'}": round(st.mean(v), 1) for (a, b), v in walls.items()}
    res["attempts"] = sum(1 for x in state if x.get("run_id") in runs)
    json.dump(res, open(os.path.join(HERE, "pilot", "pilot_analysis.json"), "w"), indent=1, ensure_ascii=False,
              default=str)
    with open(os.path.join(HERE, "pilot", "pilot_labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "platform", "workload", "f", "placement", "length_s", "role", "y1", "y1_state",
                    "y2_cfg", "y2_cfg_state", "y2_arr", "y2_arr_state", "y3", "y3_valid", "llm_calls",
                    "llm_done_tps", "slo", "stop_confirmed", "lossless_judge", "lossless_window", "arr_ratio_min",
                    "load_short"])
        for k in sorted(L, key=lambda k: runs[k]["order"]):
            r, lab = runs[k], L[k]
            w.writerow([k, r["platform"], r["workload"], r["f"], r["placement_code"], r["length_s"],
                        r.get("pilot_role"), lab["y1"], lab["y1_state"], lab["y2_cfg"], lab["y2_cfg_state"],
                        lab["y2_arr"], lab["y2_arr_state"], lab["y3"], lab["y3_valid"], lab["llm_calls"],
                        lab["llm_done_tps"], lab["slo"]["verdict"], lab["slo"].get("stop_confirmed"),
                        lab["slo"].get("lossless"), lab["lossless_window"], lab["arr_ratio_min"], lab["load_short"]])
    print(json.dumps({"all_pass": res["all_pass"], "pass": {i: P[i]["pass"] for i in P}, "R3": res["R3"],
                      "R4": res["R4"], "R1_미달": res["R1"]["미달"], "sixty_use": res["sixty"]["use_60"]},
                     ensure_ascii=False))


def rel(a, b):
    if b == 0:
        return 0.0 if a == 0 else math.inf
    return abs(a - b) / abs(b)


def sixty(runs, V, L, rd, o, E60, E100):
    out = {}
    pts = [k for k, r in runs.items() if r["length_s"] == 100 and r["kind"] != "anchor"]
    cut, left = {}, []
    for k in pts:
        if k not in V:
            left.append((k, "not valid"))
            continue
        c = cut_compute(rd(k), runs[k], o, E60)
        bad = [v for v, vv in c["views"].items() if vv["b_start"] != "A" or vv["b_end"] != "A"
               or vv["arr_window"]["case"] != "가"]
        if bad:
            left.append((k, bad))
        else:
            cut[k] = c
    out["n_compared"] = len(cut)
    out["left_out"] = left
    ok_left = len(left) <= 11
    # a
    a_diff = [(k, slo_key(c), slo_key(L[k])) for k, c in cut.items() if slo_key(c) != slo_key(L[k])]
    # b, c, d
    def b_c(keys):
        y1 = [rel(cut[k]["y1"], L[k]["y1"]) for k in keys]
        c1 = [abs(cut[k]["y2_cfg"] - L[k]["y2_cfg"]) for k in keys]
        c2 = [abs(cut[k]["y2_arr"] - L[k]["y2_arr"]) for k in keys]
        frac = lambda xs, t: (sum(1 for x in xs if x <= t) / len(xs)) if xs else None
        return {"n": len(keys), "y1_max": max(y1, default=None), "y1_frac_le_005": frac(y1, 0.05),
                "y2cfg_max": max(c1, default=None), "y2cfg_frac_le_003": frac(c1, 0.03),
                "y2arr_max": max(c2, default=None), "y2arr_frac_le_003": frac(c2, 0.03)}
    allk = list(cut)
    B = b_c(allk)
    b_ok = B["y1_max"] is not None and B["y1_max"] <= 0.10 and B["y1_frac_le_005"] >= 0.9
    c_ok = (B["y2cfg_max"] <= 0.10 and B["y2cfg_frac_le_003"] >= 0.9 and B["y2arr_max"] <= 0.10
            and B["y2arr_frac_le_003"] >= 0.9)
    d_rel = [rel(cut[k]["y3"], L[k]["y3"]) for k in allk if cut[k]["y3_valid"] and L[k]["y3_valid"]]
    d_calls = [(k, cut[k]["llm_calls"]) for k in allk if runs[k]["has_llm"] and runs[k]["placement"]["llama1b"] != "cpu"
               and (cut[k]["llm_calls"] or 0) < 3]
    d_ok = (not d_rel or max(d_rel) <= 0.10) and not d_calls
    strata = {
        "all_cpu": [k for k in allk if set(runs[k]["placement_code"]) == {"c"}],
        "f1.0": [k for k in allk if runs[k]["f"] == 1.0],
        "llm_cpu": [k for k in allk if runs[k]["has_llm"] and runs[k]["placement"]["llama1b"] == "cpu"],
        "range": [k for k in allk if runs[k].get("pilot_role") == "range"],
    }
    E = {}
    e_ok = True
    for nm, ks in strata.items():
        x = b_c(ks)
        need = 1.0 if nm == "range" else 0.9
        okk = bool(ks) and all(x[f] is not None and x[f] >= need for f in ("y1_frac_le_005", "y2cfg_frac_le_003",
                                                                            "y2arr_frac_le_003"))
        if nm == "range" and len(ks) != 6:
            okk = False
        E[nm] = dict(x, ok=okk)
        e_ok = e_ok and okk
    # f, g, h : real 60 s runs
    sixties = [k for k, r in runs.items() if r["length_s"] == 60]
    key = lambda r: (r["platform"], r["workload"], r["f"], r["placement_code"])
    twin = {key(runs[k]): k for k in pts}
    f_bad = []
    for k in sixties:
        if k not in V:
            f_bad.append((k, "not valid"))
            continue
        lab = L[k]
        if "측정 부족" in (lab["y1_state"], lab["y2_cfg_state"], lab["y2_arr_state"]):
            f_bad.append((k, "측정 부족"))
        if lab["slo"]["verdict"] == "판정 불가" and not lab["slo"].get("stop_confirmed"):
            f_bad.append((k, "판정 불가 정지 미확인"))
        r = runs[k]
        if r["has_llm"] and r["placement"]["llama1b"] != "cpu" and (lab["llm_calls"] or 0) < 3:
            f_bad.append((k, f"calls {lab['llm_calls']}"))
    g_diff, g_left, h_rows = [], [], []
    range_problem = []
    for k in sixties:
        r = runs[k]
        t = twin.get(key(r))
        is_range = r.get("pilot_role") == "range"
        if k not in V or t is None or t not in V:
            g_left.append((k, "no valid pair"))
            if is_range:
                range_problem.append((k, "no valid pair"))
            continue
        ref = cut[t] if t in cut else L[t]
        a_, b_ = slo_key(L[k]), slo_key(ref)
        undec = lambda s: s == "판정 불가"
        if undec(a_) or undec(b_):
            g_left.append((k, a_, b_))
            if is_range:
                range_problem.append((k, "verdict unconfirmable"))
            continue
        if a_ != b_:
            g_diff.append((k, a_, b_, "cut" if t in cut else "full"))
            if is_range:
                range_problem.append((k, "verdict differs"))
        # h
        lk, lt = L[k], L[t]
        conds = {}
        conds["y1"] = (lk["y1"] is not None and lt["y1"] is not None and rel(lk["y1"], lt["y1"]) <= 0.10)
        conds["y2_cfg"] = (lk["y2_cfg"] is not None and lt["y2_cfg"] is not None and abs(lk["y2_cfg"] - lt["y2_cfg"]) <= 0.10)
        conds["y2_arr"] = (lk["y2_arr"] is not None and lt["y2_arr"] is not None and abs(lk["y2_arr"] - lt["y2_arr"]) <= 0.10)
        conds["y3"] = (rel(lk["y3"], lt["y3"]) <= 0.10) if (lk["y3_valid"] and lt["y3_valid"]) else True
        h_rows.append({"run": k, "twin": t, "range": is_range, **conds, "all": all(conds.values()),
                       "y1": [lk["y1"], lt["y1"]], "y2_cfg": [lk["y2_cfg"], lt["y2_cfg"]],
                       "y2_arr": [lk["y2_arr"], lt["y2_arr"]], "y3": [lk["y3"], lt["y3"]]})
    g_ok = len(g_diff) <= 2 and not range_problem
    h_ok = (sum(1 for x in h_rows if x["all"]) >= 27 and all(x["all"] for x in h_rows if x["range"])
            and sum(1 for x in h_rows if x["range"]) == 6)
    out.update({"a": {"ok": not a_diff, "diff": a_diff}, "b": {"ok": b_ok, **B}, "c": {"ok": c_ok},
                "d": {"ok": d_ok, "y3_rel_max": max(d_rel, default=None), "n_y3": len(d_rel), "few_calls": d_calls},
                "e": {"ok": e_ok, **E}, "f": {"ok": not f_bad, "bad": f_bad},
                "g": {"ok": g_ok, "diff": g_diff, "left_out": g_left, "range_problem": range_problem},
                "h": {"ok": h_ok, "n_all": sum(1 for x in h_rows if x["all"]), "n": len(h_rows), "rows": h_rows},
                "left_out_ok": ok_left})
    out["use_60"] = all(out[x]["ok"] for x in "abcdefgh") and ok_left
    return out


if __name__ == "__main__":
    main()
