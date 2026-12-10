#!/usr/bin/env python3
"""v4.3 stage 5: per-attempt and per-cell aggregation of the stage-4 campaign.

Written after the campaign ended and before any value below was computed. The rules are
copied from instruction v4.3 sections 3.4, 3.8, 3.9, 3.10, 4.7 and 6; where the instruction
leaves a detail open, the choice is fixed here and not changed after seeing results.

Inputs (read only): 05_campaign/campaign_plan.json, campaign_state.jsonl,
common_window.json, every attempt's run directory (executor.log, metrics.csv,
schedule_snapshot.yaml, run_env.json). Helpers: export_phase_times.analyze (3.4 segments,
transitions, acct_final, recovery), export_load.analyze (3.8, both bases),
oracle_summary.run_verdict (4.2 SLO verdict of exhaustive runs).

Outputs (06_results/): per_run.csv (one row per attempt, failed ones too), transitions.csv,
load.csv, llm_calls.csv, cells.csv, cells_check.txt, aggregate_meta.json.

Units: epoch seconds for the five times; durations in seconds from monotonic [T] values or
from metrics epoch_s (the two clocks are only mixed through the [T] epoch column).
EPS = 1.0 (V threshold, as in every earlier script).

Valid run of a run_id: its 유효 attempt (the campaign stops a run_id after its first 유효
attempt; an exhaustive judge retry, if any, replaces it when that retry is 유효 -- 4.6).
first_attempt_valid = attempt 1 of that run_id is 유효.

Cell = run_id without "-seed<N>" and "-r<rep>" (bundle 1: scenario x method; bundle 2:
scenario x placement; bundle 3: scenario x comparison kind).

Five times (epoch): t_first_violation = [T] first_violation (v_score > EPS, 1 s tick);
t_rate_change = load-increase rate_change (export_load.post_load_start); t_controller_active
= [T] controller_active; t_commit = [T] commit; t_recover = first metrics row from which
v_score_noreset <= EPS holds to the last row, given some row > EPS (strict, export_phase_times
.strict_tr); t_recover_vscore = the same on v_score. Recovery status of a run: 복구 (t_recover
exists), 미복구 (a row > EPS and no t_recover), 위반 미발생 (no row with v_score_noreset > EPS).
fv_before_rate_change = t_first_violation < t_rate_change. t_fv_after_rate_change = first
metrics row at or after t_rate_change with v_score > EPS (the first_violation definition) and,
separately, with v_score_noreset > EPS.
Persistence: t_recover - t_first_violation and t_recover - t_rate_change (복구 runs only).
Search (탐색): E2 (commit path) or E3 (revert path), from export_phase_times.
Stabilisation (안정화): t_recover - decision time (commit epoch, or revert_done epoch);
revert runs also get stab_after_revert_s = t_recover - revert_done even when t_recover lies
outside the common window.
Planned end = export_phase_times planned_end_epoch; actual end = last metrics row epoch;
observation length = last row - first row. peak/terminal V on both v_score and
v_score_noreset.
Run-end counters and miss rate from [ACCT_FINAL] (sum over vision views): miss = (late +
qfull + policy + xfer_lost) / arrived; incomplete = arrived - done - qfull - policy -
xfer_lost (not in the numerator).

Shedding (4.4): [T] shed_due / shed_judge / shed_first_drop epochs; planned judge epoch =
shed_due planned_mono + (epoch - mono of the shed_due line); from the [SHED] log lines the
criterion kind and Q, mu, lam, D, T, and at the judge V and activate.

Common window (3.9): t0 = first rate_change with combo=combination_burst; W from
common_window.json for the run's scenario. Rows used: epoch_s in [t0, t0 + W].
  miss_common = sum over vision views of the increase of (late+qfull+policy+xfer_lost)_cum
    / increase of arrived_cum, first to last row in the window.
  viol_time_common = sum over window rows of dt where v_score_noreset > EPS; dt = next row's
    epoch - this row's epoch, the last window row runs to min(next row, t0 + W). The part
    from t0 to the first window row is not counted (no row value there).
  viol_integral_common = same sum of max(0, v_score_noreset - EPS) * dt.
  llm_tps_common = sum n_out of bg_gen calls whose end_epoch lies in [t0, t0 + W] / W; "해당
    없음" when the run has no background LLM.
  t_recover_common = first window row t such that every window row from t on has
    v_score_noreset <= EPS, given some window row > EPS.
  Verdict: 관측 부족 if the last window row is before t0 + W - 2, or rows in
    [t0 + W - 10, t0 + W] are fewer than 8, or two consecutive rows there are more than 2 s
    apart (the gap from t0 + W - 10 to the first row in it counts as a gap too);
    위반 미발생 if no window row > EPS; 복구 if t_recover_common <= t0 + W - 10; otherwise
    미복구 (W에서 중도절단). dur_common = t_recover_common - t0 for 복구 only.
  gaps_common = the lengths of row gaps > 2 s inside the window (e.g. during bg.sync).

LLM (3.10, F10 bg_gen lines, side=child). Per call: device, pid, seq, start/end epoch, n_out,
total_ms, decode_tps. y3 per call = decode_tps; if every call of the run has an empty
decode_tps, y3 per call = n_out / (total_ms / 1000) and the run is marked
"정의 다름 (prefill 포함)". y3_run = mean over calls; per device the mean over that device's
calls. Completed token/s: run = sum n_out of calls ending inside [first row, last row] /
(last row - first row); per device = sum n_out of that device's calls / residence on it.
Residence of a child = [parent apply_done scope=bg action=start outcome=ready pid=P, the next
parent apply_start scope=bg action=stop of pid P (or the last metrics row)], clipped to
[first row, last row].
  Correction (after the first run of this script; logged in changes_after_start.md): the
  per-device numerator counted every call of the device, also calls that ended after the
  clipped residence (the run-end stop waits for the running generate()), so numerator and
  denominator covered different intervals. Now the per-device numerator is the n_out of that
  device's calls whose end_epoch lies inside one of its residence intervals. Calls, median call length (total_ms). llm_final_device from
export_phase_times (placement_check at=end). LLM record flags from the campaign state.

Transitions (transitions.csv): one row per per-view / bg apply_start..apply_done pair and per
Stop-restart halt (export_phase_times.transitions + restart rows). Joined per candidate:
configured vs actual time, validate verdict, pre_service_s, validate_window_s, controller V,
slope, saturation views, svc rate, first_done_s of that view, and v_score_noreset of the
metrics row nearest (by mono_s) to validate_end. LLM moves: per parent bg_sync_start ..
bg_sync_ready pair, from = frm of the stop inside it ("none" when no stop), to = the device
in want=; kind llm_move (revert phase: llm_move_revert; run-end stops are not moves).
delta kinds for the 설정값/관측값 table: vision_hot_swap (per-view apply delta), llm_move by
direction (bg_sync length), revert (revert_done - revert_start), restart (halt length).

Load (3.8): every segment row of export_load for every attempt, both bases. Per run
load_ratio_post_cfg / load_ratio_post_sched per view (segment post_load). Cell value: mean
over valid runs per view of load_ratio_post_cfg. L1 per scenario over bundle-1 valid runs:
per view (max - min) of load_ratio_post_cfg; > 0.05 -> "부하 다름"; the same on the schedule
basis is listed separately. L2: (run, view, post_load) with ratio_cfg < 0.95 counted.
L3 per run: among segments (not post_load) with the same view and the same set_rate_cfg
(rounded to 0.001), the pair with the largest (max - min) of ratio_cfg; it passes when that
difference <= 0.05 + q_cfg(a) + q_cfg(b).

Cell statistics (6절 통계 규칙), computed twice: over all valid runs, and over valid runs
whose first attempt was valid. Recovery: k/n and two-sided 95 % Wilson interval (n = valid
runs). Times (persistence both bases, search, stabilisation, dur_common): mean, sd (n-1),
95 % t interval (df n-1) only when every valid run of the cell is 복구 (for search: every
valid run has the value); otherwise the values of the 복구 runs and their count, the others
"중도절단". n < 5 -> flagged; n < 3 -> no statistics, per-run values only. Other per-run
numbers (miss rate, common-window values, LLM token/s, load ratio) get mean and sd over the
runs that have them, with that count.

cells_check.txt: cells.csv is recomputed from per_run.csv as written and compared.

usage: aggregate_v43.py   (paths are fixed relative to this file)
"""
import csv, json, math, os, re, statistics as st, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
JSA = os.path.dirname(HERE)
PROJECT = os.path.dirname(JSA)
sys.path.insert(0, HERE)
import export_phase_times as EP  # noqa: E402
import export_load as EL  # noqa: E402
import oracle_summary as OS  # noqa: E402

EPS = 1.0
VIEWS = ("view1", "view2", "view3", "view4")
CAMP = os.path.join(JSA, "05_campaign")


# ------------------------------------------------------------------ helpers
def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def r6(x, n=4):
    return None if x is None else round(x, n)


def cell_of(run_id):
    return re.sub(r"-r\d+$", "", re.sub(r"-seed\d+", "", run_id))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def tstats(xs):
    from scipy.stats import t as T
    n = len(xs)
    m = st.mean(xs)
    if n < 2:
        return m, None, None, None
    s = st.stdev(xs)
    h = T.ppf(0.975, n - 1) * s / math.sqrt(n)
    return m, s, m - h, m + h


def metrics_rows(run_dir):
    p = os.path.join(run_dir, "metrics.csv")
    if not os.path.isfile(p):
        return []
    out = []
    for r in csv.DictReader(open(p)):
        t = fnum(r.get("epoch_s"))
        if t is None:
            continue
        r["_t"] = t
        r["_m"] = fnum(r.get("mono_s"))
        r["_vn"] = fnum(r.get("v_score_noreset"))
        r["_v"] = fnum(r.get("v_score"))
        out.append(r)
    return out


def cum(r, v, k):
    x = fnum(r.get(f"{v}_{k}"))
    return int(x) if x is not None else 0


# ------------------------------------------------------------------ LLM (3.10)
def llm_calls(ev):
    calls = []
    for e in ev:
        if e["ev"] == "bg_gen" and e.get("side") == "child":
            calls.append({"device": e.get("device"), "pid": e.get("pid"), "seq": e.get("seq"),
                          "start_epoch": fnum(e.get("start_epoch")), "end_epoch": fnum(e.get("end_epoch")),
                          "n_out": int(fnum(e.get("n_out")) or 0), "total_ms": fnum(e.get("total_ms")),
                          "decode_tps": fnum(e.get("decode_tps")), "model": e.get("model")})
    return calls


def llm_residence(ev, t_first, t_last):
    """{device: seconds} from parent ready -> next parent stop of the same pid."""
    ready = {}
    res = defaultdict(float)
    ivals = defaultdict(list)
    for e in ev:
        if e.get("scope") != "bg" or e.get("side", "parent") != "parent":
            continue
        if e["ev"] == "apply_done" and e.get("action") == "start" and e.get("outcome") == "ready":
            ready[e.get("pid")] = (e["epoch"], e.get("to"))
        elif e["ev"] == "apply_start" and e.get("action") == "stop" and e.get("pid") in ready:
            t0, dev = ready.pop(e.get("pid"))
            lo, hi = max(t0, t_first), min(e["epoch"], t_last)
            if hi > lo:
                res[dev] += hi - lo
                ivals[dev].append((lo, hi))
    for pid, (t0, dev) in ready.items():
        lo, hi = max(t0, t_first), t_last
        if hi > lo:
            res[dev] += hi - lo
            ivals[dev].append((lo, hi))
    return dict(res), dict(ivals)


def llm_summary(calls, residence, t_first, t_last, ivals=None):
    if not calls and not residence:
        return {"llm_present": False}
    no_dec = all(c["decode_tps"] is None for c in calls)

    def y3(c):
        if not no_dec:
            return c["decode_tps"]
        return (c["n_out"] / (c["total_ms"] / 1000.0)) if c["total_ms"] else None
    out = {"llm_present": True, "llm_n_calls": len(calls),
           "llm_y3_def": "정의 다름 (prefill 포함)" if no_dec else "학습 정의",
           "llm_call_ms_median": r6(st.median([c["total_ms"] for c in calls if c["total_ms"] is not None]), 1)
           if calls else None}
    ys = [y3(c) for c in calls if y3(c) is not None]
    out["llm_y3_run"] = r6(st.mean(ys)) if ys else None
    inside = [c for c in calls if c["end_epoch"] is not None and t_first <= c["end_epoch"] <= t_last]
    out["llm_tps_run"] = r6(sum(c["n_out"] for c in inside) / (t_last - t_first)) if t_last > t_first else None
    per = {}
    for dev in sorted(set(c["device"] for c in calls) | set(residence)):
        cs = [c for c in calls if c["device"] == dev]
        yd = [y3(c) for c in cs if y3(c) is not None]
        rs = residence.get(dev, 0.0)
        per[dev] = {"n_calls": len(cs), "y3": r6(st.mean(yd)) if yd else None,
                    "residence_s": r6(rs, 3),
                    "tps": r6(sum(c["n_out"] for c in cs if c["end_epoch"] is not None and any(
                        a <= c["end_epoch"] <= b for a, b in (ivals or {}).get(dev, []))) / rs) if rs > 0 else None}
    out["llm_per_device"] = json.dumps(per, ensure_ascii=False)
    return out


# ------------------------------------------------------------------ common window (3.9)
def common_window(ev, rows, W, calls, llm_present):
    t0e = next((e for e in ev if e["ev"] == "rate_change" and e.get("combo") == "combination_burst"), None)
    out = {"t0_common": None, "W_s": W}
    if t0e is None or W is None or not rows:
        out["verdict_common"] = "확인 못 함 (t0 또는 W 없음)"
        return out
    t0 = t0e["epoch"]
    t1 = t0 + W
    out["t0_common"] = t0
    win = [r for r in rows if t0 <= r["_t"] <= t1]
    after = [r for r in rows if r["_t"] > t1]
    fg = [v for v in VIEWS if rows and cum(rows[-1], v, "arrived_cum") > 0]
    if len(win) >= 2:
        a, b = win[0], win[-1]
        num = sum((cum(b, v, k) - cum(a, v, k)) for v in fg
                  for k in ("late_cum", "qfull_cum", "policy_cum", "xfer_lost_cum"))
        den = sum(cum(b, v, "arrived_cum") - cum(a, v, "arrived_cum") for v in fg)
        out["miss_common"] = r6(num / den, 5) if den > 0 else None
    else:
        out["miss_common"] = None
    vt = vi = 0.0
    for i, r in enumerate(win):
        nxt = win[i + 1]["_t"] if i + 1 < len(win) else min(after[0]["_t"] if after else t1, t1)
        dt = max(0.0, nxt - r["_t"])
        if r["_vn"] is not None and r["_vn"] > EPS:
            vt += dt
            vi += (r["_vn"] - EPS) * dt
    out["viol_time_common"] = r6(vt, 3)
    out["viol_integral_common"] = r6(vi, 3)
    if llm_present:
        n = sum(c["n_out"] for c in calls if c["end_epoch"] is not None and t0 <= c["end_epoch"] <= t1)
        out["llm_tps_common"] = r6(n / W)
    else:
        out["llm_tps_common"] = "해당 없음"
    gaps = [round(b["_t"] - a["_t"], 3) for a, b in zip(win, win[1:]) if b["_t"] - a["_t"] > 2.0]
    out["gaps_common"] = json.dumps(gaps)
    tail = [r for r in win if r["_t"] >= t1 - 10.0]
    tail_gaps = [b["_t"] - a["_t"] for a, b in zip(tail, tail[1:])]
    if tail:
        tail_gaps.append(tail[0]["_t"] - (t1 - 10.0))
    short = (not win or win[-1]["_t"] < t1 - 2.0 or len(tail) < 8 or any(g > 2.0 for g in tail_gaps))
    over = [r for r in win if r["_vn"] is not None and r["_vn"] > EPS]
    trc = None
    if over:
        last_over = max(i for i, r in enumerate(win) if r["_vn"] is not None and r["_vn"] > EPS)
        if last_over + 1 < len(win):
            trc = win[last_over + 1]["_t"]
    out["t_recover_common"] = trc
    if short:
        v = "관측 부족"
    elif not over:
        v = "위반 미발생"
    elif trc is not None and trc <= t1 - 10.0:
        v = "복구"
    else:
        v = "미복구 (W에서 중도절단)"
    out["verdict_common"] = v
    out["dur_common"] = r6(trc - t0, 3) if v == "복구" else None
    return out


# ------------------------------------------------------------------ transitions
def llm_moves(ev):
    moves, cur = [], None
    phase = "?"
    for e in ev:
        if e["ev"] == "apply_start" and e.get("scope") == "combo":
            phase = e["combo"]
        if e["ev"] == "revert_start":
            phase = "revert"
        if e["ev"] == "placement_check" and e.get("at") == "end":
            phase = "end"
        if e["ev"] == "bg_sync_start" and e.get("side") == "parent":
            want = e.get("want") or ""
            cur = {"phase": phase, "start": e["mono"], "to": want.split(":", 1)[1] if ":" in want else want,
                   "from": "none"}
        elif cur is not None and e["ev"] == "apply_start" and e.get("scope") == "bg" and e.get("action") == "stop" \
                and e.get("side", "parent") == "parent":
            cur["from"] = e.get("frm")
        elif cur is not None and e["ev"] == "bg_sync_ready" and e.get("side") == "parent":
            cur["done"] = e["mono"]
            cur["delta_s"] = e["mono"] - cur["start"]
            moves.append(cur)
            cur = None
    return moves


def nearest_row(rows, mono):
    rs = [r for r in rows if r["_m"] is not None]
    if not rs or mono is None:
        return None
    return min(rs, key=lambda r: abs(r["_m"] - mono))


def transition_rows(rid, attempt, ph, ev, rows):
    out = []
    cands = {c["combo"]: c for c in ph.get("candidates", [])}
    ctime = {c["combo"]: c for c in ph.get("cand_time", [])}
    for t in ph.get("transitions", []):
        c = cands.get(t["phase"], {})
        ct = ctime.get(t["phase"], {})
        fd = next((f["first_done_s"] for f in c.get("first_done", []) if f.get("view") == t["who"]), None)
        near = nearest_row(rows, c.get("d"))
        out.append({"run_id": rid, "attempt": attempt, "phase": t["phase"], "kind": t["kind"],
                    "scope": t["scope"], "who": t["who"], "delta_s": r6(t["delta_s"], 4),
                    "xfer_lost": t.get("xfer_lost"),
                    "llm_from": (t.get("detail") or {}).get("frm"), "llm_to": (t.get("detail") or {}).get("to"),
                    "cand_configured_s": ct.get("configured_s"), "cand_actual_s": r6(ct.get("actual_s"), 3),
                    "verdict": c.get("verdict"), "validate_s": r6(c.get("service_to_decision_s"), 3),
                    "pre_service_s": r6(c.get("pre_service_s"), 3),
                    "validate_window_s": r6(c.get("validate_window_s"), 3), "first_done_s": r6(fd, 3),
                    "ctrl_v": c.get("ctrl_v"), "v_noreset_at_decision": near["_vn"] if near else None,
                    "ctrl_slope": c.get("ctrl_slope"), "ctrl_sat_views": c.get("ctrl_sat_views"),
                    "ctrl_svc": c.get("ctrl_svc"), "bg_sync_s": r6(c.get("bg_sync_s"), 3)})
    for m in llm_moves(ev):
        if m["phase"] == "end":
            continue
        out.append({"run_id": rid, "attempt": attempt, "phase": m["phase"],
                    "kind": "llm_move_revert" if m["phase"] == "revert" else "llm_move",
                    "scope": "bg", "who": "llm", "delta_s": r6(m["delta_s"], 4),
                    "llm_from": m["from"], "llm_to": m["to"], "bg_sync_s": r6(m["delta_s"], 3)})
    rs = next((e["mono"] for e in ev if e["ev"] == "revert_start"), None)
    rd = next((e["mono"] for e in ev if e["ev"] == "revert_done"), None)
    if rs is not None and rd is not None:
        out.append({"run_id": rid, "attempt": attempt, "phase": "revert", "kind": "revert", "scope": "run",
                    "who": "all", "delta_s": r6(rd - rs, 4)})
    return out


# ------------------------------------------------------------------ one attempt
def attempt_row(s, plan_r, W):
    rid = s["run_id"]
    d = os.path.join(PROJECT, s["run_dir"])
    row = {"run_id": rid, "attempt": s["attempt"], "cell": cell_of(rid), "bundle": s["bundle"],
           "scenario": plan_r["scenario"], "method": plan_r["method"], "kind": s.get("kind"),
           "is_judge_retry": s.get("is_judge_retry"), "verdict": s["verdict"],
           "reasons": json.dumps((s.get("missing") or []) + (s.get("v34_reasons") or []) + (s.get("llm_reasons") or []),
                                 ensure_ascii=False),
           "run_status": s.get("run_status"), "executor_rc": s.get("executor_rc"),
           "n_exec_start": s.get("n_exec_start"), "n_exec_start_planned": s.get("n_exec_start_planned"),
           "llm_flags": json.dumps(s.get("llm_flags") or {}, ensure_ascii=False),
           "run_dir": s["run_dir"], "slo_verdict": s.get("slo_verdict"), "judge_retry": s.get("judge_retry")}
    extra = {"trans": [], "load": [], "calls": []}
    if not os.path.isfile(os.path.join(d, "executor.log")):
        row["note"] = "executor.log 없음"
        return row, extra
    try:
        ph = EP.analyze(d)
    except Exception as e:  # noqa: BLE001
        row["note"] = f"phase analyze 실패: {type(e).__name__}: {e}"
        return row, extra
    ev = EP.parse_T(os.path.join(d, "executor.log"))
    rows = metrics_rows(d)
    for k in ("path", "committed", "reverted_to", "k_evaluated", "k_traversed", "n_skip", "L_s", "E1_s", "E2_s",
              "E3_s", "pre_service_s_sum", "acct_row_exceed_n", "llm_final_device", "revert_placement",
              "revert_llm_move_needed", "revert_bg_sync_s", "xfer_lost", "delta_max_observed_s",
              "cmp_L_k_TvDmax_s", "cmp_T_Ncand_TvD_s", "planned_end_epoch", "t_first_violation",
              "t_controller_active", "t_commit", "shed_resched"):
        v = ph.get(k)
        row[k] = r6(v, 4) if isinstance(v, float) and k not in ("planned_end_epoch",) and not k.startswith("t_") else v
    row["t_rate_change"] = EL.post_load_start(ev)
    for nm in ("shed_due", "shed_judge", "shed_first_drop"):
        e = next((x for x in ev if x["ev"] == nm), None)
        row[f"{nm}_epoch"] = e["epoch"] if e else None
    sd = next((x for x in ev if x["ev"] == "shed_due"), None)
    row["shed_info"] = json.dumps({k: v for k, v in sd.items() if k not in ("epoch", "mono", "ev")}) if sd else None
    row["shed_planned_epoch"] = (float(sd["planned_mono"]) + sd["epoch"] - sd["mono"]) if sd else None
    for ln in open(os.path.join(d, "executor.log"), errors="replace"):
        if not ln.startswith("[SHED] "):
            continue
        parts = ln.split()
        kv = dict(p.split("=", 1) for p in parts[4:] if "=" in p)
        if parts[3] in ("criterion", "criterion_undefined", "criterion_missing", "not_applicable"):
            row["shed_criterion"] = parts[3]
            for k in ("Q", "mu", "lam", "D", "T", "reason"):
                if k in kv:
                    row[f"shed_{k}"] = kv[k]
        elif parts[3] == "judge":
            row["shed_judge_V"] = kv.get("V")
            row["shed_activate"] = kv.get("activate")
            row["shed_judge_views"] = kv.get("views")
    if rows:
        t_first, t_last = rows[0]["_t"], rows[-1]["_t"]
        row["first_row_epoch"], row["last_row_epoch"] = t_first, t_last
        row["obs_len_s"] = r6(t_last - t_first, 3)
        pe = ph.get("planned_end_epoch")
        row["last_minus_planned_s"] = r6(t_last - pe, 3) if pe else None
        for col, tag in (("_vn", ""), ("_v", "_vscore")):
            ser = [(r["_t"], r[col]) for r in rows if r[col] is not None]
            t0, tr = EP.strict_tr(ser, EPS)
            row[f"t_recover{tag}"] = tr if t0 is not None else None
        anyv = any(r["_vn"] is not None and r["_vn"] > EPS for r in rows)
        row["recovery"] = "복구" if row["t_recover"] else ("미복구" if anyv else "위반 미발생")
        row["peak_V_vscore"] = max((r["_v"] for r in rows if r["_v"] is not None), default=None)
        row["peak_V_noreset"] = max((r["_vn"] for r in rows if r["_vn"] is not None), default=None)
        row["terminal_V_vscore"] = rows[-1]["_v"]
        row["terminal_V_noreset"] = rows[-1]["_vn"]
        tr_ = row["t_rate_change"]
        if tr_ is not None:
            a = next((r["_t"] for r in rows if r["_t"] >= tr_ and r["_v"] is not None and r["_v"] > EPS), None)
            b = next((r["_t"] for r in rows if r["_t"] >= tr_ and r["_vn"] is not None and r["_vn"] > EPS), None)
            row["t_fv_after_rate_change"], row["t_fv_after_rate_change_noreset"] = a, b
    else:
        t_first = t_last = None
    fv, trc = row.get("t_first_violation"), row.get("t_rate_change")
    row["fv_before_rate_change"] = (fv < trc) if (fv is not None and trc is not None) else None
    if row.get("t_recover"):
        row["persist_from_fv_s"] = r6(row["t_recover"] - fv, 3) if fv is not None else None
        row["persist_from_rate_s"] = r6(row["t_recover"] - trc, 3) if trc is not None else None
    row["search_s"] = row.get("E2_s") if row.get("path") == "commit" else (row.get("E3_s") if row.get("path") == "revert" else None)
    rd = next((e["epoch"] for e in ev if e["ev"] == "revert_done"), None)
    row["t_revert_done"] = rd
    dec = row.get("t_commit") if row.get("path") == "commit" else (rd if row.get("path") == "revert" else None)
    if row.get("t_recover") and dec is not None:
        row["stab_s"] = r6(row["t_recover"] - dec, 3)
    if rd is not None and row.get("t_recover"):
        row["stab_after_revert_s"] = r6(row["t_recover"] - rd, 3)
    af = ph.get("acct_final")
    if af:
        vs = af["views"]
        tot = {k: sum(v[k] for v in vs.values()) for k in ("arrived", "done", "late", "qfull", "policy", "xfer_lost")}
        for k, v in tot.items():
            row[f"final_{k}"] = v
        row["final_incomplete"] = tot["arrived"] - tot["done"] - tot["qfull"] - tot["policy"] - tot["xfer_lost"]
        row["miss_rate"] = r6((tot["late"] + tot["qfull"] + tot["policy"] + tot["xfer_lost"]) / tot["arrived"], 5) \
            if tot["arrived"] else None
    # load
    try:
        lr, err = EL.analyze(d, rid)
    except Exception as e:  # noqa: BLE001
        lr, err = [], {"error": f"{type(e).__name__}: {e}"}
    for x in lr:
        x["attempt"] = s["attempt"]
    extra["load"] = lr
    post = [x for x in lr if x["segment"] == "post_load" and x.get("arrived_inc") is not None
            and x.get("expected_cfg") not in (None, 0)]
    row["load_ratio_post_cfg"] = ",".join(f"{x['view']}:{x['ratio_cfg']}" for x in post if x["ratio_cfg"] is not None)
    row["load_ratio_post_sched"] = ",".join(f"{x['view']}:{x['ratio']}" for x in post if x["ratio"] is not None)
    # LLM
    calls = llm_calls(ev)
    for c in calls:
        extra["calls"].append({"run_id": rid, "attempt": s["attempt"], **c})
    res, ivals = llm_residence(ev, t_first, t_last) if rows else ({}, {})
    has_bg = bool(calls) or bool(res) or bool(plan_r.get("background"))
    lsum = llm_summary(calls, res, t_first, t_last, ivals) if (rows and has_bg) else {"llm_present": False}
    row.update(lsum)
    # common window
    if rows:
        row.update(common_window(ev, rows, W, calls, lsum.get("llm_present")))
    # exhaustive SLO verdict
    if s["bundle"] == 2 and s["verdict"] == "유효":
        v = OS.run_verdict(d)
        row["slo_verdict_recomputed"] = v.get("verdict")
        row["slo_undecidable_why"] = v.get("why")
        row["slo_lossless"] = v.get("lossless")
    extra["trans"] = transition_rows(rid, s["attempt"], ph, ev, rows)
    return row, extra


# ------------------------------------------------------------------ cells
NUM_SIMPLE = ["miss_rate", "final_incomplete", "final_qfull", "final_policy", "final_xfer_lost",
              "miss_common", "viol_time_common", "viol_integral_common", "llm_tps_common", "llm_tps_run",
              "llm_y3_run", "peak_V_noreset", "terminal_V_noreset", "peak_V_vscore", "terminal_V_vscore",
              "k_evaluated", "L_s", "pre_service_s_sum"]
TIMES = ["persist_from_fv_s", "persist_from_rate_s", "search_s", "stab_s"]


def _stats_block(runs, prefix):
    out = {}
    n = len(runs)
    out[f"{prefix}n"] = n
    out[f"{prefix}n_flag"] = "n<5" if n < 5 else ""
    k = sum(1 for r in runs if r.get("recovery") == "복구")
    lo, hi = wilson(k, n)
    out[f"{prefix}recovered"] = f"{k}/{n}"
    out[f"{prefix}recovered_wilson95"] = f"[{lo}, {hi}]" if n else None
    out[f"{prefix}no_violation_n"] = sum(1 for r in runs if r.get("recovery") == "위반 미발생")
    if n < 3:
        out[f"{prefix}note"] = "n<3: 통계 없음, run별 값만"
        return out
    allrec = n > 0 and k == n
    for t in TIMES + ["dur_common"]:
        if t == "search_s":
            vals = [fnum(r.get(t)) for r in runs]
            full = all(v is not None for v in vals)
        elif t == "dur_common":
            vals = [fnum(r.get(t)) for r in runs]
            full = all(r.get("verdict_common") == "복구" for r in runs)
        else:
            vals = [fnum(r.get(t)) for r in runs]
            full = allrec
        got = [v for v in vals if v is not None]
        if full and got and len(got) == n:
            m, s, a, b = tstats(got)
            out[f"{prefix}{t}_mean"] = r6(m, 3)
            out[f"{prefix}{t}_sd"] = r6(s, 3)
            out[f"{prefix}{t}_ci95"] = f"[{r6(a, 3)}, {r6(b, 3)}]" if a is not None else None
        else:
            out[f"{prefix}{t}_censored"] = json.dumps({"값 있는 run": len(got), "값": [r6(v, 3) for v in got],
                                                       "나머지": "중도절단 또는 해당 없음"}, ensure_ascii=False)
    for c in NUM_SIMPLE:
        vals = [fnum(r.get(c)) for r in runs if fnum(r.get(c)) is not None]
        if vals:
            out[f"{prefix}{c}_mean"] = r6(st.mean(vals), 5)
            out[f"{prefix}{c}_sd"] = r6(st.stdev(vals), 5) if len(vals) > 1 else None
            out[f"{prefix}{c}_n"] = len(vals)
    vc = Counter(r.get("verdict_common") for r in runs)
    out[f"{prefix}common_verdicts"] = json.dumps(dict(vc), ensure_ascii=False)
    lv = defaultdict(list)
    for r in runs:
        for tok in (r.get("load_ratio_post_cfg") or "").split(","):
            if ":" in tok:
                v, x = tok.split(":")
                if fnum(x) is not None:
                    lv[v].append(float(x))
    out[f"{prefix}load_post_cfg_mean"] = json.dumps({v: r6(st.mean(x), 4) for v, x in sorted(lv.items())})
    return out


def cells(per_run):
    by_cell = defaultdict(list)
    for r in per_run:
        by_cell[r["cell"]].append(r)
    out = []
    for cell, rs in by_cell.items():
        rids = sorted({r["run_id"] for r in rs})
        valid = {}
        first_ok = set()
        for r in rs:
            if r["verdict"] == "유효":
                valid[r["run_id"]] = r
                if int(r["attempt"]) == 1:
                    first_ok.add(r["run_id"])
        firsts = [r for r in rs if int(r["attempt"]) == 1]
        fail = Counter()
        for r in firsts:
            if r["verdict"] != "유효":
                fail[r["verdict"]] += 1
        c = {"cell": cell, "bundle": rs[0]["bundle"], "scenario": rs[0]["scenario"], "method": rs[0]["method"],
             "n_run_ids": len(rids), "n_attempts": len(rs), "n_first_attempts": len(firsts),
             "first_attempt_fail": json.dumps(dict(fail), ensure_ascii=False),
             "n_incomplete": sum(1 for x in rids if x not in valid),
             "paths": json.dumps(dict(Counter(v.get("path") for v in valid.values())), ensure_ascii=False),
             "run_ids": " ".join(sorted(valid))}
        all_runs = [valid[k] for k in sorted(valid)]
        fa_runs = [valid[k] for k in sorted(valid) if k in first_ok]
        c.update(_stats_block(all_runs, "all_"))
        c.update(_stats_block(fa_runs, "first_"))
        same = all(c.get(k.replace("all_", "first_", 1)) == v for k, v in c.items() if k.startswith("all_")
                   and k not in ("all_n", "all_n_flag"))
        c["all_vs_first_same"] = same
        out.append(c)
    return out


def load_checks(per_run, load_rows):
    valid = {(r["run_id"], int(r["attempt"])) for r in per_run if r["verdict"] == "유효"}
    scen = {r["run_id"]: (r["bundle"], r["scenario"]) for r in per_run}
    l1 = defaultdict(lambda: defaultdict(list))
    l1s = defaultdict(lambda: defaultdict(list))
    l2_bad = []
    l3 = []
    by_run = defaultdict(list)
    for x in load_rows:
        key = (x["run"], int(x["attempt"]))
        if key not in valid:
            continue
        by_run[key].append(x)
        b, sc = scen[x["run"]]
        if x["segment"] == "post_load":
            if b == 1 and x.get("ratio_cfg") is not None:
                l1[sc][x["view"]].append(x["ratio_cfg"])
            if b == 1 and x.get("ratio") is not None:
                l1s[sc][x["view"]].append(x["ratio"])
            if x.get("ratio_cfg") is not None and x["ratio_cfg"] < 0.95:
                l2_bad.append((x["run"], x["view"], x["ratio_cfg"]))
    for key, xs in by_run.items():
        grp = defaultdict(list)
        for x in xs:
            if x["segment"] != "post_load" and x.get("ratio_cfg") is not None and x.get("set_rate_cfg") is not None:
                grp[(x["view"], round(x["set_rate_cfg"], 3))].append(x)
        worst = None
        for (v, rate), seg in grp.items():
            if len(seg) < 2:
                continue
            hi = max(seg, key=lambda s: s["ratio_cfg"])
            lo = min(seg, key=lambda s: s["ratio_cfg"])
            diff = hi["ratio_cfg"] - lo["ratio_cfg"]
            thr = 0.05 + (hi.get("q_cfg") or 0) + (lo.get("q_cfg") or 0)
            rec = {"run": key[0], "view": v, "rate": rate, "diff": round(diff, 4), "thr": round(thr, 4),
                   "segs": f"{hi['segment']}/{lo['segment']}", "pass": diff <= thr}
            if worst is None or (not rec["pass"] and worst["pass"]) or (rec["pass"] == worst["pass"] and diff - thr > worst["diff"] - worst["thr"]):
                worst = rec
        if worst:
            l3.append(worst)
    L1 = {sc: {v: {"max_minus_min": round(max(x) - min(x), 4), "n": len(x),
                   "판정": "같음" if max(x) - min(x) <= 0.05 else "부하 다름"} for v, x in sorted(d.items())}
          for sc, d in sorted(l1.items())}
    L1s = {sc: {v: round(max(x) - min(x), 4) for v, x in sorted(d.items())} for sc, d in sorted(l1s.items())}
    return {"L1_cfg": L1, "L1_schedule_basis": L1s, "L2_below_0.95": l2_bad,
            "L3_runs": len(l3), "L3_fail": [x for x in l3 if not x["pass"]]}


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    plan = {r["run_id"]: r for r in json.load(open(os.path.join(CAMP, "campaign_plan.json")))["runs"]}
    state = [json.loads(l) for l in open(os.path.join(CAMP, "campaign_state.jsonl"))]
    cw = json.load(open(os.path.join(CAMP, "common_window.json")))["scenarios"]
    per, tr, ld, cl = [], [], [], []
    for i, s in enumerate(state):
        pr = plan[s["run_id"]]
        W = (cw.get(pr["scenario"]) or {}).get("W_s")
        row, extra = attempt_row(s, pr, W)
        row["first_attempt_valid"] = None
        per.append(row)
        tr += extra["trans"]
        ld += extra["load"]
        cl += extra["calls"]
        if (i + 1) % 50 == 0:
            print(f"[aggregate] {i + 1}/{len(state)}", flush=True)
    fa = {r["run_id"]: r["verdict"] == "유효" for r in per if int(r["attempt"]) == 1}
    for r in per:
        r["first_attempt_valid"] = fa.get(r["run_id"])
    write_csv(os.path.join(HERE, "per_run.csv"), per)
    write_csv(os.path.join(HERE, "transitions.csv"), tr)
    write_csv(os.path.join(HERE, "load.csv"), ld, ["run", "attempt"] + EL.FIELDS)
    write_csv(os.path.join(HERE, "llm_calls.csv"), cl)
    cs = cells(per)
    write_csv(os.path.join(HERE, "cells.csv"), cs)
    # recompute cells from per_run.csv as written
    back = list(csv.DictReader(open(os.path.join(HERE, "per_run.csv"))))
    for r in back:
        for k, v in r.items():
            if v == "":
                r[k] = None
        r["bundle"] = int(r["bundle"])
    cs2 = {c["cell"]: c for c in cells(back)}
    diffs = []
    for c in cs:
        c2 = cs2.get(c["cell"], {})
        for k, v in c.items():
            v2 = c2.get(k)
            if str(v) != str(v2):
                fv, fv2 = fnum(v), fnum(v2)
                if fv is not None and fv2 is not None and abs(fv - fv2) < 1e-6:
                    continue
                diffs.append(f"{c['cell']} {k}: {v} | {v2}")
    open(os.path.join(HERE, "cells_check.txt"), "w").write(
        f"cells.csv vs recomputed from per_run.csv: {len(diffs)} differences\n" + "\n".join(diffs) + "\n")
    lc = load_checks(per, ld)
    json.dump(lc, open(os.path.join(HERE, "load_checks.json"), "w"), indent=1, ensure_ascii=False)
    json.dump({"n_attempts": len(per), "n_transitions": len(tr), "n_load_rows": len(ld), "n_calls": len(cl),
               "n_cells": len(cs), "cells_check_differences": len(diffs)},
              open(os.path.join(HERE, "aggregate_meta.json"), "w"), indent=1)
    print(f"[aggregate] attempts {len(per)} transitions {len(tr)} load {len(ld)} calls {len(cl)} "
          f"cells {len(cs)} check diffs {len(diffs)}")


if __name__ == "__main__":
    main()
