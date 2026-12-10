#!/usr/bin/env python3
"""JSA I6: phase times from the [T] lines of executor.log (FSRR_PHASE_TS=1 runs).

Durations are computed from the monotonic column only. Epoch is used only to line
events up with metrics.csv (its epoch_s column, FSRR_ACCT_CUM=1).

v3.4 F4 replaces the v3.1 I6 segments below (kept for reference):
  per non-skipped candidate j: a_j first apply_start, s_j last apply_done, v_j
  validate_start, d_j validate_end (A: advance | cand_timeout).
  L = s_first - t_fv; rejected j: (d_j - s_j) + (s_{j+1} - d_j); E1 = L + sum over
  rejected; E2 = E1 + (d - s) of the committed one; E3 = L + sum_j (d_j - s_j) + switches
  + (revert_done - d_last). The sum equals (endpoint - t_fv) by telescoping: it checks the
  aggregation code only, not that apply_done is the real service start (first_done_s).
  pre_service_s = max(0, s_j - v_j), validate_window_s = d_j - v_j (A: n/a).

v3.1 I6 segment definitions (superseded; all start at the first violation, t_fv):
  t_service(k)  = last per-view / bg apply_done of candidate k (the moment every moved
                  application is serving again); if nothing moved, the combo apply_done.
  L             = t_service(first non-skipped candidate) - t_fv
  T_v,i         = validate_end_i - validate_start_i            (A: advance_i - t_service_i)
  delta_i       = t_service(i+1) - validate_end_i              (rejection -> next in service)
  E1            = t_service(committed) - t_fv
  E2            = validate_end(committed) - t_fv
  E3 (revert)   = t_service(revert) - t_fv
  sum check     : L + sum_i (T_v,i + delta_i) against E1 / E3; the difference is
                  sum_i (t_service_i - validate_start_i), i.e. how far each validation
                  window started before (overlap, >0) or after (gap, <0) service.
Skipped candidates are not counted in k_evaluated; their time is inside L.

Comparison only (not claims): L + k*(T_v + max delta) and T + N_cand*(T_v + delta), with
the configured T_v = T = 3 s, N_cand = 5 and the observed maximum delta.

usage: export_phase_times.py RUN_DIR [RUN_DIR ...] --out DIR
"""
import argparse, csv, json, os, re, statistics as st, sys

TV_CFG, T_CFG, NCAND_CFG, EPS = 3.0, 3.0, 5, 1.0
RX = re.compile(r"^\[T\] (\d+\.\d+) (\d+\.\d+) (\S+)(.*)$")


def parse_T(log_path):
    ev = []
    for ln in open(log_path, errors="replace"):
        m = RX.match(ln.rstrip("\n"))
        if not m:
            continue
        kv = {}
        for tok in m.group(4).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        ev.append({"epoch": float(m.group(1)), "mono": float(m.group(2)), "ev": m.group(3), **kv})
    ev.sort(key=lambda e: e["mono"])
    return ev


def load_metrics(run_dir):
    p = os.path.join(run_dir, "metrics.csv")
    return list(csv.DictReader(open(p))) if os.path.isfile(p) else []


def strict_tr(series, eps=EPS):
    """series [(t, v)] -> (t0, t_r) with the canonical strict definition."""
    t0 = next((t for t, v in series if v > eps), None)
    for i, (t, v) in enumerate(series):
        if v <= eps and all(x <= eps for _, x in series[i:]):
            return t0, t
    return t0, None


def candidates(ev):
    """Split events into per-combo windows keyed by the combo apply_start."""
    starts = [i for i, e in enumerate(ev) if e["ev"] == "apply_start" and e.get("scope") == "combo"]
    out = []
    for n, i in enumerate(starts):
        j = starts[n + 1] if n + 1 < len(starts) else len(ev)
        win = ev[i:j]
        c = {"combo": ev[i]["combo"], "apply_start": ev[i]["mono"], "events": win,
             "backlog_total": ev[i].get("backlog_total")}
        for e in win:
            if e["ev"] == "apply_done" and e.get("scope") == "combo":
                c["apply_done_combo"] = e["mono"]; c["timer_s"] = e.get("timer_s"); c["run_s"] = e.get("run_s")
                c["path"] = e.get("path")
            elif e["ev"] == "skip":
                c["skip"] = e["mono"]
            elif e["ev"] == "validate_start":
                c["validate_start"] = e["mono"]
            elif e["ev"] == "validate_end":
                c["validate_end"] = e["mono"]; c["verdict"] = e.get("verdict")
            elif e["ev"] == "advance":
                c["advance"] = e["mono"]
            elif e["ev"] == "cand_timeout":
                c["cand_timeout"] = e["mono"]; c["cand_timeout_late_ms"] = e.get("late_ms")
            elif e["ev"] == "commit":
                c["commit"] = e["mono"]; c["commit_reason"] = e.get("reason"); c["hold_s"] = e.get("hold_s")
            elif e["ev"] == "revert_start":
                c["revert_start"] = e["mono"]; c["revert_to"] = e.get("to"); c["hold_s"] = e.get("hold_s")
            elif e["ev"] == "exhausted":
                c["exhausted"] = e["mono"]
        out.append(c)
    return out


def transitions(ev):
    """Per-view / bg apply_start -> apply_done pairs (delta by kind)."""
    open_, out = {}, []
    phase = "?"
    for e in ev:
        if e["ev"] == "apply_start" and e.get("scope") == "combo":
            phase = e["combo"]
        if e["ev"] == "revert_start":
            phase = "revert"
        if e["ev"] == "placement_check" and e.get("at") == "end":
            phase = "end"   # v4.1: the run-end LLM stop is not a revert transition
        if e.get("scope") in ("view", "bg") and e.get("side", "parent") == "parent":
            key = (e["scope"], e.get("view") or e.get("model"), e.get("action", e.get("kind", "swap")))
            if e["ev"] == "apply_start":
                open_[key] = (e, phase)
            elif e["ev"] == "apply_done" and key in open_:
                s, ph = open_.pop(key)
                kind = ("run_end" if ph == "end" else "revert" if ph == "revert" else
                        "llm_stop" if (e["scope"] == "bg" and key[2] == "stop") else
                        "llm_start" if e["scope"] == "bg" else "vision_hot_swap")
                out.append({"phase": ph, "scope": e["scope"], "who": key[1], "kind": kind,
                            "start": s["mono"], "done": e["mono"], "delta_s": e["mono"] - s["mono"],
                            "detail": {k: v for k, v in e.items() if k not in ("epoch", "mono", "ev")}})
    return out


def service_time(c, trans):
    """t_service of a candidate window: last per-view/bg apply_done whose start lies in it."""
    end = c["events"][-1]["mono"]
    ds = [t["done"] for t in trans if t["phase"] == c["combo"]
          and c["apply_start"] <= t["start"] <= end and t["kind"] != "llm_stop"]
    if ds:
        return max(ds), True
    return c.get("apply_done_combo"), False


def analyze(run_dir):
    log = os.path.join(run_dir, "executor.log")
    ev = parse_T(log)
    rows = load_metrics(run_dir)
    res = {"run_dir": os.path.basename(run_dir), "n_T": len(ev)}
    if not ev:
        return res
    off = [e["epoch"] - e["mono"] for e in ev]
    res["clock_offset_min_max_ms"] = [round(min(off) * 1000 - st.median(off) * 1000, 1),
                                      round(max(off) * 1000 - st.median(off) * 1000, 1)]
    child = [e["epoch"] - e["mono"] for e in ev if e.get("side") == "child"]
    par = [e["epoch"] - e["mono"] for e in ev if e.get("side") != "child"]
    if child:
        res["clock_offset_child_minus_parent_ms"] = round((st.median(child) - st.median(par)) * 1000, 1)
    first = lambda name, **f: next((e for e in ev if e["ev"] == name
                                    and all(e.get(k) == v for k, v in f.items())), None)
    fv = first("first_violation")
    rate = first("rate_change", combo="combination_burst")
    ctrl = first("controller_active")
    res["t_first_violation_mono"] = fv["mono"] if fv else None
    res["t_rate_change_burst_mono"] = rate["mono"] if rate else None
    res["L_pre_activation_s"] = (max(0.0, rate["mono"] - fv["mono"]) if (fv and rate) else None)
    res["t_controller_active_rel_fv_s"] = (ctrl["mono"] - fv["mono"]) if (ctrl and fv) else None
    trans = transitions(ev)
    cands = candidates(ev)
    cs = [c for c in cands if c["combo"].startswith("cand_")]
    for c in cands:
        c["t_service"], c["service_from_view"] = service_time(c, trans)
    # path
    commit = next((c for c in cands if "commit" in c), None)
    revert = next((c for c in cands if "revert_start" in c), None)
    exh = next((c for c in cands if "exhausted" in c), None)
    if revert:
        path = "revert"
    elif commit and commit.get("commit_reason") == "validated":
        path = "commit"
    elif commit:
        path = "exhausted_hold_current"
    elif exh:
        path = "exhausted_no_decision"
    else:
        path = "fixed"
    res["path"] = path
    res["k_traversed"] = len(cs)
    res["k_evaluated"] = sum(1 for c in cs if "validate_end" in c or "advance" in c
                             or ("cand_timeout" in c and "skip" not in c))
    res["n_skip"] = sum(1 for c in cs if "skip" in c)
    res["committed"] = commit["combo"] if commit else None
    res["reverted_to"] = revert.get("revert_to") if revert else None
    # planned observation end (mono)
    last_combo = cands[-1] if cands else None
    pe = None
    if path == "commit" or path == "exhausted_hold_current":
        pe = commit["commit"] + float(commit["hold_s"])
    elif path == "revert":
        pe = revert["revert_start"] + float(revert["hold_s"])
    elif path == "exhausted_no_decision":
        pe = exh["exhausted"]
    elif last_combo is not None and last_combo.get("apply_done_combo") is not None:
        tmr = float(last_combo["timer_s"])
        if last_combo.get("run_s"):
            tmr = min(tmr, float(last_combo["run_s"]))
        pe = last_combo["apply_done_combo"] + tmr
    res["planned_end_mono"] = pe
    med_off = st.median(par) if par else 0.0
    res["planned_end_epoch"] = (pe + med_off) if pe is not None else None
    # segments (v3.4 F4): per non-skipped candidate j the four times
    #   a_j first apply_start, s_j last apply_done (service start), v_j validate_start,
    #   d_j validate_end (A: advance | cand_timeout). Non-overlapping by construction.
    t_fv = fv["mono"] if fv else None
    fdone = [e for e in ev if e["ev"] == "first_done"]
    cand_rows = []
    for c in cs:
        row = {"combo": c["combo"], "skip": "skip" in c, "a": c["apply_start"],
               "s": c["t_service"], "v": c.get("validate_start"),
               "d": c.get("validate_end", c.get("advance", c.get("cand_timeout"))),
               "d_kind": ("validate_end" if "validate_end" in c else "advance" if "advance" in c
                          else "cand_timeout" if "cand_timeout" in c else None),
               "verdict": c.get("verdict")}
        ve = next((e for e in c["events"] if e["ev"] == "validate_end"), None)
        if ve:
            for k in ("v", "slope", "svc", "drops", "drop_delta", "sat_views", "lslo"):
                row[f"ctrl_{k}"] = ve.get(k)
        adv = next((e for e in c["events"] if e["ev"] == "advance"), None)
        if adv:
            row["ctrl_v"] = adv.get("v")
        if row["v"] is not None and row["s"] is not None:
            row["pre_service_s"] = max(0.0, row["s"] - row["v"])
        else:
            row["pre_service_s"] = None          # A: no validation window -> 해당 없음
        row["validate_window_s"] = (row["d"] - row["v"]) if (row["v"] is not None and row["d"] is not None) else None
        row["service_to_decision_s"] = (row["d"] - row["s"]) if (row["d"] is not None and row["s"] is not None) else None
        row["decided_before_service"] = (row["d"] is not None and row["s"] is not None and row["d"] < row["s"])
        bgw = [e for e in c["events"] if e["ev"] in ("bg_sync_start", "bg_sync_ready") and e.get("side") == "parent"]
        bs = next((e["mono"] for e in bgw if e["ev"] == "bg_sync_start"), None)
        br = next((e["mono"] for e in bgw if e["ev"] == "bg_sync_ready"), None)
        row["bg_sync_s"] = (br - bs) if (bs is not None and br is not None) else 0.0
        row["a_to_s_s"] = (row["s"] - row["a"]) if row["s"] is not None else None
        _rv = next((e["mono"] for e in c["events"] if e["ev"] == "revert_start"), None)
        row["first_done"] = [{"view": e.get("view"), "device": e.get("device"), "path": e.get("path"),
                              "first_done_s": (e["mono"] - row["s"]) if row["s"] is not None else None}
                             for e in c["events"] if e["ev"] == "first_done" and e.get("combo") == c["combo"]
                             and (_rv is None or e["mono"] < _rv)]
        cand_rows.append(row)
    res["candidates"] = cand_rows
    ne = [r for r in cand_rows if not r["skip"]]
    res["pre_service_s_sum"] = sum(r["pre_service_s"] for r in ne if r["pre_service_s"] is not None) if ne else None
    res["decided_before_service"] = [r["combo"] for r in ne if r["decided_before_service"]]
    res["first_done_negative"] = [f"{r['combo']}:{f['view']}" for r in ne for f in r["first_done"]
                                  if f["first_done_s"] is not None and f["first_done_s"] < 0]
    if t_fv is not None and ne and ne[0]["s"] is not None:
        res["L_s"] = ne[0]["s"] - t_fv
        term = next((r for r in ne if commit and r["combo"] == commit["combo"]), None) if path == "commit" else None
        rejected = ne[:ne.index(term)] if term else ne
        segs = []
        for i, r in enumerate(rejected):
            nxt = ne[i + 1] if i + 1 < len(ne) else None
            seg = {"combo": r["combo"], "service_to_decision_s": r["service_to_decision_s"]}
            if nxt is not None and r["d"] is not None and nxt["s"] is not None:
                seg["switch_s"] = nxt["s"] - r["d"]
                seg["gap_d_to_next_a_s"] = nxt["a"] - r["d"]
                seg["next_bg_sync_s"] = nxt["bg_sync_s"]
                seg["next_hot_swap_a_to_s_s"] = nxt["a_to_s_s"]
            segs.append(seg)
        res["segments"] = segs
        ssum = res["L_s"] + sum((g["service_to_decision_s"] or 0) + (g.get("switch_s") or 0) for g in segs)
        res["segment_sum_s"] = ssum
        if path == "commit" and term is not None:
            res["E1_s"] = ssum
            res["E1_endpoint_s"] = term["s"] - t_fv
            res["sum_minus_endpoint_s"] = ssum - res["E1_endpoint_s"]
            res["E2_s"] = ssum + (term["service_to_decision_s"] or 0)
        elif path == "revert":
            rd = next((e["mono"] for e in ev if e["ev"] == "revert_done"), None)
            last = ne[-1]
            if rd is not None and last["d"] is not None:
                res["E3_s"] = ssum + (rd - last["d"])
                res["E3_endpoint_s"] = rd - t_fv
                res["sum_minus_endpoint_s"] = res["E3_s"] - res["E3_endpoint_s"]
                rv = [t["done"] for t in trans if t["kind"] == "revert"]
                res["revert_service_rel_fv_s"] = (max(rv) - t_fv) if rv else None
                rstart = revert.get("revert_start")
                # v4.1 F8: the revert's LLM move and vision hot-swap, separately
                rw = [e for e in ev if rstart is not None and rstart <= e["mono"] <= rd]
                bs_ = next((e["mono"] for e in rw if e["ev"] == "bg_sync_start" and e.get("side") == "parent"), None)
                br_ = next((e["mono"] for e in rw if e["ev"] == "bg_sync_ready" and e.get("side") == "parent"), None)
                res["revert_bg_sync_s"] = (br_ - bs_) if (bs_ is not None and br_ is not None) else None
                vs_ = [t for t in trans if t["kind"] == "revert" and t["scope"] == "view"]
                res["revert_vision_swap_s"] = ((max(t["done"] for t in vs_) - min(t["start"] for t in vs_))
                                               if vs_ else None)
                # first token of the child the revert started (after its child bg_sync_ready)
                cr_ = next((e["mono"] for e in rw if e["ev"] == "bg_sync_ready" and e.get("side") == "child"), None)
                rft = [e for e in ev if e["ev"] == "bg_first_token" and cr_ is not None and e["mono"] >= cr_]
                res["revert_bg_first_token"] = ({"device": rft[0].get("device"), "rel_revert_start_s": rft[0]["mono"] - rstart}
                                                if rft else None)
                res["revert_child_loaded"] = [e.get("device") for e in rw if e["ev"] == "bg_sync_ready"
                                              and e.get("side") == "child" and e.get("outcome") == "loaded"]
                res["revert_first_done"] = [{"view": e.get("view"), "device": e.get("device"),
                                             "first_done_s": (e["mono"] - max(rv)) if rv else None}
                                            for e in fdone if rstart is not None and e["mono"] > rstart]
        sw = [g["switch_s"] for g in segs if g.get("switch_s") is not None]
        dmax = max(sw) if sw else 0.0
        res["delta_max_observed_s"] = dmax
        res["cmp_L_k_TvDmax_s"] = res["L_s"] + res["k_evaluated"] * (TV_CFG + dmax)
        res["cmp_T_Ncand_TvD_s"] = T_CFG + NCAND_CFG * (TV_CFG + dmax)
    # F5 per-run additions
    pcs = [e for e in ev if e["ev"] == "placement_check"]
    pc_rev = next((e for e in pcs if e.get("at") == "revert"), None)
    pc_end = next((e for e in pcs if e.get("at") == "end"), None)
    res["revert_placement"] = ({"match": "일치", "mismatch": "불일치"}.get(pc_rev.get("result"), "확인 불가")
                               if pc_rev else ("확인 불가" if path == "revert" else None))
    res["placement_check_revert"] = pc_rev and {k: pc_rev.get(k) for k in ("result", "views", "bg", "waited_s")}
    res["placement_check_end"] = pc_end and {k: pc_end.get(k) for k in ("result", "views", "bg", "combo")}
    res["llm_final_device"] = None
    if pc_end and pc_end.get("bg") not in (None, "none"):
        res["llm_final_device"] = ",".join(x.split(">", 1)[1] for x in pc_end["bg"].split(","))
    res["revert_llm_move_needed"] = None
    if path == "revert":
        try:
            import yaml
            cfg = yaml.safe_load(open(os.path.join(run_dir, "schedule_snapshot.yaml")))
            llm_dev = lambda combo: sorted((e.get("model"), e.get("execution")) for e in (cfg.get(combo) or {}).values()
                                           if isinstance(e, dict) and e.get("display") == "none")
            tgt, lastc = llm_dev(revert.get("revert_to")), llm_dev(ne[-1]["combo"]) if ne else None
            res["revert_llm_move_needed"] = ("확인 불가" if lastc is None else "예" if tgt != lastc else "아니오")
        except Exception:
            res["revert_llm_move_needed"] = "확인 불가"
    for nm in ("shed_due", "shed_judge", "shed_first_drop"):
        e = next((x for x in ev if x["ev"] == nm), None)
        res[nm] = e["mono"] if e else None
    sj = next((x for x in ev if x["ev"] == "shed_judge"), None)
    sd = next((x for x in ev if x["ev"] == "shed_due"), None)
    res["shed_planned_mono"] = float(sd["planned_mono"]) if sd else None
    res["shed_resched"] = int(sj["resched"]) if sj and sj.get("resched") not in (None, "") else None
    lines = open(log, errors="replace").read().splitlines()
    res["n_exec_start"] = sum(1 for l in lines if "Starting execution with duration" in l)
    res["load_failed_lines"] = sum(1 for l in lines if "load FAILED" in l)
    af = next((l for l in lines if l.startswith("[ACCT_FINAL] ")), None)
    res["acct_final"] = json.loads(af.split(" ", 3)[3]) if af else None
    if res["acct_final"]:
        vs = res["acct_final"]["views"]
        res["xfer_lost"] = sum(v["xfer_lost"] for v in vs.values())
        res["acct_final_gap_max"] = max(v["gap"] for v in vs.values())
        res["acct_final_gap_min"] = min(v["gap"] for v in vs.values())
        tot = {k: sum(v[k] for v in vs.values()) for k in ("arrived", "late", "qfull", "policy", "xfer_lost")}
        res["miss_rate_acct_final"] = ((tot["late"] + tot["qfull"] + tot["policy"] + tot["xfer_lost"]) / tot["arrived"]
                                       if tot["arrived"] else None)
        # confirmed per-transition xfer_lost: counted at the swap (lost + out_lost) plus what
        # was left in the queues that swap replaced
        for t in trans:
            if t["scope"] != "view":
                continue
            det = t["detail"]
            n = 0
            for k in ("lost", "out_lost"):
                try:
                    n += int(det.get(k) or 0)
                except ValueError:
                    pass
            # a replaced queue belongs to the swap whose apply_start..apply_done holds
            # the moment it was retired (a combo can be visited twice, e.g. revert);
            # v4.1: also the "fresh" path's replaced output queue
            for q in (vs.get(t["who"]) or {}).get("retired", []):
                if q["kind"] in ("hot_swap", "fresh") and t["start"] <= q["mono"] <= t["done"] + 0.005:
                    n += q["n"]
            t["xfer_lost"] = n
        # v4.1 E2: a Stop-restart halt is a transition of every view it touches: the
        # output-queue results it discarded ([T] xfer_lost where=restart_outq) plus what
        # is left in the queues it replaced (retired kind "restart")
        rs_ = [e["mono"] for e in ev if e["ev"] == "restart_start"]
        rd_ = [e["mono"] for e in ev if e["ev"] == "restart_done"]
        for a_ in rs_:
            b_ = next((x for x in rd_ if x >= a_), None)
            if b_ is None:
                continue
            for v_, c_ in vs.items():
                n = sum(int(e.get("n") or 0) for e in ev if e["ev"] == "xfer_lost" and e.get("view") == v_
                        and a_ <= e["mono"] <= b_)
                n += sum(q["n"] for q in c_.get("retired", []) if q["kind"] == "restart"
                         and a_ <= q["mono"] <= b_ + 0.005)
                if n:
                    trans.append({"phase": "restart", "scope": "view", "who": v_, "kind": "restart",
                                  "start": a_, "done": b_, "delta_s": b_ - a_, "detail": {},
                                  "xfer_lost": n})
    # configured vs actual candidate time
    res["cand_time"] = []
    for n, c in enumerate(cands):
        if not c["combo"].startswith("cand_"):
            continue
        nxt = cands[n + 1]["apply_start"] if n + 1 < len(cands) else None
        res["cand_time"].append({"combo": c["combo"], "configured_s": c.get("timer_s"),
                                 "actual_s": (nxt - c["apply_start"]) if nxt else None,
                                 "skip": "skip" in c, "verdict": c.get("verdict"),
                                 "cand_timeout_late_ms": c.get("cand_timeout_late_ms")})
    res["transitions"] = trans
    bgs = [(e["ev"], e.get("side"), e["mono"]) for e in ev if e["ev"].startswith("bg_sync")]
    res["bg_sync"] = bgs
    # recovery from metrics (both V columns)
    if rows and "epoch_s" in rows[0]:
        for col in ("v_score_noreset", "v_score"):
            ser = [(float(r["epoch_s"]), float(r[col])) for r in rows if r.get(col) not in (None, "")]
            t0, tr = strict_tr(ser)
            res[f"t_r_{col}_rel_fv_s"] = ((tr - (fv["epoch"])) if (tr and fv) else None)
            res[f"recovered_{col}"] = tr is not None and t0 is not None
        res["peak_V"] = max(float(r["v_score"]) for r in rows)
        rp = [int(r[c]) for r in rows for c in r if c.endswith("_retired_pending") and r[c] not in ("", None)]
        res["retired_pending_max"] = max(rp) if rp else None
        res["terminal_V"] = float(rows[-1]["v_score"])
        res["last_row_epoch"] = float(rows[-1]["epoch_s"])
        # v4.1 E4: (view, row) pairs whose acct_gap is outside [0, 3], rows inside that
        # view's apply_start..apply_done or a restart window (+-1 s) excluded -- the
        # pilot 2 item-5 definition; counted only, never a failure
        n_ex = 0
        for c in [c for c in rows[0] if c.endswith("_acct_gap")]:
            v_ = c[:-len("_acct_gap")]
            ws, opn, opn_r = [], None, None
            for e in ev:
                if e.get("scope") == "view" and e.get("view") == v_:
                    if e["ev"] == "apply_start":
                        opn = e["mono"]
                    elif e["ev"] == "apply_done" and opn is not None:
                        ws.append((opn, e["mono"])); opn = None
                if e["ev"] == "restart_start":
                    opn_r = e["mono"]
                if e["ev"] == "restart_done" and opn_r is not None:
                    ws.append((opn_r, e["mono"])); opn_r = None
            for r in rows:
                if r.get(c) in (None, "") or "mono_s" not in r:
                    continue
                t = float(r["mono_s"])
                if any(a0 - 1.0 <= t <= a1 + 1.0 for a0, a1 in ws):
                    continue
                if not (0 <= int(float(r[c])) <= 3):
                    n_ex += 1
        res["acct_row_exceed_n"] = n_ex
        ser = [(float(r["epoch_s"]), float(r["v_score_noreset"])) for r in rows
               if r.get("v_score_noreset") not in (None, "")]
        res["t_recover"] = strict_tr(ser)[1] if ser else None
    # v4.1 E4: five times (epoch) -- first violation, load increase, controller on,
    # commit, recovery (v_score_noreset, strict)
    import export_load as _el
    res["t_first_violation"] = fv["epoch"] if fv else None
    res["t_rate_change"] = _el.post_load_start(ev)
    ca = first("controller_active")
    res["t_controller_active"] = ca["epoch"] if ca else None
    cm = first("commit")
    res["t_commit"] = cm["epoch"] if cm else None
    try:
        lr, _ = _el.analyze(run_dir)
        post = {r["view"]: r["ratio"] for r in lr if r["segment"] == "post_load"}
        res["load_ratio_post"] = ",".join(f"{v}:{x}" for v, x in sorted(post.items()))
    except Exception as e:
        res["load_ratio_post"] = f"확인 못 함: {type(e).__name__}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    per, tr, cr = [], [], []
    for d in a.runs:
        r = analyze(d)
        per.append(r)
        for t in r.get("transitions", []):
            tr.append({"run_dir": r["run_dir"], **{k: v for k, v in t.items() if k != "detail"}})
        for c in r.get("candidates", []):
            cr.append({"run_dir": r["run_dir"], **{k: (json.dumps(v) if isinstance(v, list) else v)
                                                   for k, v in c.items()}})
    keys = sorted({k for r in per for k, v in r.items() if not isinstance(v, (list, dict))})
    with open(os.path.join(a.out, "phase_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in per:
            w.writerow({k: r.get(k) for k in keys})
    for name, rows_ in (("phase_transitions.csv", tr), ("phase_candidates.csv", cr)):
        if rows_:
            ks = list(dict.fromkeys(k for r in rows_ for k in r))
            with open(os.path.join(a.out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=ks); w.writeheader(); w.writerows(rows_)
    json.dump(per, open(os.path.join(a.out, "phase_runs.json"), "w"), indent=1, default=str)
    print(f"{len(per)} runs -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
