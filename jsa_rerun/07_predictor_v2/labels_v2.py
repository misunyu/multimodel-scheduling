#!/usr/bin/env python3
"""Labels, label states, arrival checks and the run SLO verdict for one new-predictor run.

Definitions are those of criteria v7 2절 and 6절 and instruction v5 3.3. Written before any
pilot result was read; o and E are parameters (fixed by the pilot rules, 6절).

Times: monotonic. t_wr = the `warmup_reset` [T] event. Label window [t_wr + o, t_wr + E];
W = E - o. Rows = metrics.csv rows (mono_s). Final record = [ACCT_FINAL] (time frozen_mono,
values = the frozen cumulative counters). Vision views = view1..view<n> of the schedule.

Boundary value at time T, per view (2절):
  A  a row with mono in [T - 2, T]: the latest such row's cumulative values.
  B  not A; the last row before T (none -> all 0) and the first record after T (next row,
     else [ACCT_FINAL]) have the same done_cum for that view: done_cum and late_cum = that
     value; arrived_cum and qfull_cum are not restorable.
  C  neither: the view's values are 측정 부족.

Arrival check per interval [a, b] and view (2절, v7): case 가 only -- at least two rows with
mono in [a, b] and arrived_cum rising by >= 1 between two of them. Case 나 is not used
(design.json arrival_check_case_b_allowed = false, n0_check.md 15). Otherwise 미확인.
Intervals: the label window and the judgement interval (last 10 s of the window).

Per-view label state (2절 table):
  값       both boundaries A.
  0 확인    no C; a B boundary; done increase over the window 0.
  측정 부족  otherwise (a C boundary, or a B boundary with a non-zero increase).
Run-level state of a label = the worst over the views it needs (측정 부족 > 0 확인 > 값).

Labels:
  y1           sum over vision views of done increase / W.
  y2_cfg       mean over vision views of (offered - on_time) / offered, capped at 1,
               offered = max(round(rate * W), done_inc), on_time = done_inc - late_inc.
  y2_arr       same with offered = max(arrived_inc, done_inc). Needs arrived at both
               boundaries (A) and the label-window arrival check; a 0 확인 view counts
               miss 1 when its arrival is confirmed; arrival 미확인 -> 측정 부족.
               (rc_cfg: a 0 확인 view counts miss 1 -- offered from the config is > 0.)
  y3 columns   calls = bg_gen lines (child, device = the LLM's placement) with end_mono in
               the window. y3_measured = mean of n_out / (total_ms / 1000) (prefill
               included; 06_results/aggregate_v43.llm_summary). llm_calls, llm_done_tps =
               sum n_out / W (0 without calls), decode_tps_n = calls with decode_tps.
               y3_valid = LLM on the accelerator, >= 1 call, every call has n_out and
               total_ms. y3 (training column) = y3_measured, 0 without calls (July: the
               LLM-on-CPU rows hold their measured value, 0; masked from y3 training).
Other columns: per view boundary cases, arrival check (case, A = arrived increase, L =
interval length) for both intervals, arrival ratio = arrived_inc / (rate * W), queue
(qlen + retired_pending) at both boundaries when A, done_inc > arrived_inc flags, SLO and
deadline per view, load_short (some view ratio < 0.95), lossless.

Run SLO verdict (6절; v4.3 5절 4.2 with the judgement interval = (t_wr + E - 10, t_wr + E]):
  판정 불가  < 8 rows in the interval, a gap > 2 s between consecutive rows in it, or a
             needed column missing, or no row 2.5 s before an interval row.
  미충족     some row v_score_noreset > 1.0, or some foreground view had arrivals but no
             completion over the preceding 3 s (reference = the latest row with mono <=
             t - 2.5). Foreground views = views with arrived_cum > 0 in the run.
  만족       otherwise.
  lossless   qfull_cum, policy_cum, xfer_lost_cum unchanged between the latest row with
             mono <= interval start and the latest row <= interval end, every fg view.
  정지 확인 (only for 판정 불가): < 8 rows in the interval; for every vision view the last
             row before the interval (none -> 0) and the first record after it (row, else
             [ACCT_FINAL]) have the same done_cum; every vision view's arrival in the
             interval is confirmed (case 가).
"""
import csv, json, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
from export_phase_times import parse_T  # noqa: E402
import yaml  # noqa: E402

EPS = 1.0
SLO_JUDGE_S = 10.0


def _i(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def load_run(rd):
    log = os.path.join(rd, "executor.log")
    ev = parse_T(log)
    rows = list(csv.DictReader(open(os.path.join(rd, "metrics.csv")))) if os.path.isfile(
        os.path.join(rd, "metrics.csv")) else []
    for r in rows:
        r["_m"] = float(r["mono_s"])
    af = None
    for ln in open(log, errors="replace"):
        if ln.startswith("[ACCT_FINAL] ") and "{" in ln:
            j = json.loads(ln.split(" ", 3)[3])
            af = {"mono": j["frozen_mono"], "views": j["views"]}
    cfg = yaml.safe_load(open(os.path.join(rd, "schedule_snapshot.yaml")))
    return ev, rows, af, cfg


def _first_after(rows, af, T):
    nxt = next((r for r in rows if r["_m"] > T), None)
    if nxt is not None:
        return ("row", nxt)
    if af is not None and af["mono"] > T:
        return ("final", af)
    return (None, None)


def _val(rec, v, k):
    kind, x = rec
    if kind == "row":
        return _i(x.get(f"{v}_{k}_cum"))
    if kind == "final":
        return x["views"][v][k]
    return None


def boundary(rows, af, v, T):
    a = [r for r in rows if T - 2.0 <= r["_m"] <= T]
    if a:
        r = a[-1]
        return {"case": "A", "done": _i(r[f"{v}_done_cum"]), "late": _i(r[f"{v}_late_cum"]),
                "arrived": _i(r[f"{v}_arrived_cum"]), "qfull": _i(r[f"{v}_qfull_cum"]),
                "queue": (_i(r[f"{v}_qlen"]) or 0) + (_i(r[f"{v}_retired_pending"]) or 0)}
    before = [r for r in rows if r["_m"] < T]
    d0 = _i(before[-1][f"{v}_done_cum"]) if before else 0
    l0 = _i(before[-1][f"{v}_late_cum"]) if before else 0
    rec = _first_after(rows, af, T)
    d1 = _val(rec, v, "done")
    if d1 is not None and d1 == d0:
        return {"case": "B", "done": d0, "late": l0, "arrived": None, "qfull": None, "queue": None}
    return {"case": "C", "done": None, "late": None, "arrived": None, "qfull": None, "queue": None}


def arrival_check(rows, v, a, b):
    rs = [r for r in rows if a <= r["_m"] <= b]
    if len(rs) >= 2:
        inc = _i(rs[-1][f"{v}_arrived_cum"]) - _i(rs[0][f"{v}_arrived_cum"])
        if inc >= 1:
            return {"case": "가", "A": inc, "L": round(b - a, 3), "n_rows": len(rs)}
    return {"case": "다", "A": None, "L": round(b - a, 3), "n_rows": len(rs)}


def slo_verdict(rows, af, views, a, b):
    out = {"interval": [round(a, 3), round(b, 3)]}
    if not rows or "v_score_noreset" not in rows[0]:
        out.update(verdict="판정 불가", why="열 없음")
    fg = [v for v in views if rows and _i(rows[-1].get(f"{v}_arrived_cum")) and _i(rows[-1][f"{v}_arrived_cum"]) > 0]
    win = [r for r in rows if a < r["_m"] <= b]
    gaps = [y["_m"] - x["_m"] for x, y in zip(win, win[1:])]
    out.update(n_rows=len(win), max_gap_s=round(max(gaps), 3) if gaps else None)
    if "verdict" not in out:
        if not fg:
            out.update(verdict="판정 불가", why="foreground 없음")
        elif len(win) < 8 or (gaps and max(gaps) > 2.0):
            out.update(verdict="판정 불가", why=", ".join(w for w, c in (("행 수 부족", len(win) < 8),
                                                                    ("공백", bool(gaps) and max(gaps) > 2.0)) if c))
        else:
            over = [round(float(r["v_score_noreset"]), 4) for r in win if r["v_score_noreset"] != ""
                    and float(r["v_score_noreset"]) > EPS]
            stopped, noref = [], False
            for r in win:
                ref = [x for x in rows if x["_m"] <= r["_m"] - 2.5]
                if not ref:
                    noref = True
                    break
                ref = ref[-1]
                for v in fg:
                    da = _i(r[f"{v}_arrived_cum"]) - _i(ref[f"{v}_arrived_cum"])
                    dd = _i(r[f"{v}_done_cum"]) - _i(ref[f"{v}_done_cum"])
                    if da > 0 and dd == 0:
                        stopped.append((round(r["_m"], 3), v))
            if noref:
                out.update(verdict="판정 불가", why="no row 3 s before a window row")
            else:
                out.update(verdict="미충족" if (over or stopped) else "만족", v_over=over[:5], stopped=stopped[:5])
    base = [x for x in rows if x["_m"] <= a]
    endr = [x for x in rows if x["_m"] <= b]
    if base and endr and fg:
        out["lossless"] = all(_i(endr[-1].get(f"{v}_{k}_cum")) == _i(base[-1].get(f"{v}_{k}_cum"))
                              for v in fg for k in ("qfull", "policy", "xfer_lost"))
    else:
        out["lossless"] = None
    # stop confirmation (보조) for 판정 불가
    if out["verdict"] == "판정 불가":
        conf = len(win) < 8
        det = {}
        for v in views:
            before = [r for r in rows if r["_m"] <= a]
            d0 = _i(before[-1][f"{v}_done_cum"]) if before else 0
            rec = _first_after(rows, af, b)
            d1 = _val(rec, v, "done")
            ac = arrival_check(rows, v, a, b)
            det[v] = {"done_before": d0, "done_after": d1, "after_kind": rec[0], "arrival": ac["case"]}
            if d1 is None or d1 != d0 or ac["case"] != "가":
                conf = False
        out["stop_confirmed"] = conf
        out["stop_detail"] = det
    else:
        out["stop_confirmed"] = None
    return out


def llm_calls(ev, device):
    return [e for e in ev if e["ev"] == "bg_gen" and e.get("side") == "child" and e.get("device") == device]


def compute(rd, run, o, E):
    """-> dict of labels and columns for one run directory."""
    ev, rows, af, cfg = load_run(rd)
    wr = next((e for e in ev if e["ev"] == "warmup_reset"), None)
    out = {"run_dir": os.path.relpath(rd, PROJECT), "o": o, "E": E}
    if wr is None:
        out["error"] = "no warmup_reset"
        return out
    t0, t1 = wr["mono"] + o, wr["mono"] + E
    W = E - o
    nv = len(run["vision"])
    views = [f"view{i}" for i in range(1, nv + 1)]
    rate = float(run["rate"])
    out.update(t_wr_mono=wr["mono"], win_start=t0, win_end=t1, W=W,
               n_rows_window=sum(1 for r in rows if t0 <= r["_m"] <= t1),
               last_row_to_planned_end_s=None)
    per = {}
    st1 = st2c = st2a = "값"
    order = {"값": 0, "0 확인": 1, "측정 부족": 2}
    worst = lambda a, b: a if order[a] >= order[b] else b
    y1 = 0.0
    m_cfg, m_arr = [], []
    for v in views:
        b0, b1 = boundary(rows, af, v, t0), boundary(rows, af, v, t1)
        acw = arrival_check(rows, v, t0, t1)
        acj = arrival_check(rows, v, t1 - SLO_JUDGE_S, t1)
        d = {"b_start": b0["case"], "b_end": b1["case"], "arr_window": acw, "arr_judge": acj,
             "queue_start": b0["queue"], "queue_end": b1["queue"]}
        cases = {b0["case"], b1["case"]}
        if "C" in cases:
            s = "측정 부족"
        elif cases == {"A"}:
            s = "값"
        else:
            s = "0 확인" if (b1["done"] - b0["done"]) == 0 else "측정 부족"
        d["state_done"] = s
        if s != "측정 부족":
            dn = b1["done"] - b0["done"]
            lt = b1["late"] - b0["late"]
            y1 += dn / W
            off = max(round(rate * W), dn)
            m_cfg.append(min(1.0, (off - (dn - lt)) / off) if off > 0 else 0.0)
            d.update(done_inc=dn, late_inc=lt)
            # rc_arr
            if s == "값":
                ar = b1["arrived"] - b0["arrived"]
                d["arrived_inc"] = ar
                d["arr_ratio"] = ar / (rate * W) if rate > 0 else None
                d["done_gt_arrived"] = dn > ar
                if acw["case"] == "가":
                    offa = max(ar, dn)
                    m_arr.append(min(1.0, (offa - (dn - lt)) / offa) if offa > 0 else 0.0)
                    d["state_arr"] = "값"
                else:
                    d["state_arr"] = "측정 부족"
            else:   # 0 확인
                d["state_arr"] = "0 확인" if acw["case"] == "가" else "측정 부족"
                if d["state_arr"] == "0 확인":
                    m_arr.append(1.0)
        else:
            d["state_arr"] = "측정 부족"
        st1 = worst(st1, s)
        st2c = worst(st2c, s)
        st2a = worst(st2a, d["state_arr"])
        # SLO / deadline (code rule: slo_ms if set else 1000/infps), from the snapshot
        ent = next((x for x in cfg["cand_1"].values() if x.get("display") == v), {})
        slo = float(ent["slo_ms"]) if ent.get("slo_ms") is not None else 1000.0 / float(ent.get("infps", 10.0))
        d["slo_ms_v"], d["deadline_ms_late"] = slo, slo
        per[v] = d
    out["views"] = per
    out["y1"] = y1 if st1 != "측정 부족" else None
    out["y1_state"] = st1
    out["y2_cfg"] = st.mean(m_cfg) if st2c != "측정 부족" else None
    out["y2_cfg_state"] = st2c
    out["y2_arr"] = st.mean(m_arr) if st2a != "측정 부족" else None
    out["y2_arr_state"] = st2a
    ratios = [d.get("arr_ratio") for d in per.values() if d.get("arr_ratio") is not None]
    out["arr_ratio_min"] = min(ratios) if ratios else None
    out["load_short"] = bool(ratios) and min(ratios) < 0.95
    out["n_done_gt_arrived"] = sum(1 for d in per.values() if d.get("done_gt_arrived"))
    out["slo_equals_deadline"] = all(d["slo_ms_v"] == d["deadline_ms_late"] for d in per.values())
    # lossless over the label window (flag)
    s0 = [r for r in rows if r["_m"] <= t0]
    s1 = [r for r in rows if r["_m"] <= t1]
    out["lossless_window"] = (all(_i(s1[-1][f"{v}_{k}_cum"]) == _i(s0[-1][f"{v}_{k}_cum"])
                                  for v in views for k in ("qfull", "policy", "xfer_lost"))
                              if (s0 and s1) else None)
    # LLM
    if run["has_llm"]:
        dev = run["placement"]["llama1b"]
        calls = [c for c in llm_calls(ev, dev) if c.get("end_mono") and t0 <= float(c["end_mono"]) <= t1]
        ok = [c for c in calls if c.get("n_out") not in (None, "") and c.get("total_ms") not in (None, "", "0")]
        vals = [int(c["n_out"]) / (float(c["total_ms"]) / 1000.0) for c in ok]
        out.update(llm_device=dev, llm_calls=len(calls),
                   y3_measured=st.mean(vals) if vals else None,
                   llm_done_tps=sum(int(c["n_out"]) for c in ok) / W,
                   decode_tps_n=sum(1 for c in calls if c.get("decode_tps") not in (None, "")),
                   y3_valid=(dev != "cpu" and len(calls) >= 1 and len(ok) == len(calls)),
                   llm_all_calls_have_fields=len(ok) == len(calls),
                   llm_calls_all_devices={d_: len(llm_calls(ev, d_)) for d_ in ("cpu", "gpu", "npu")})
        out["y3"] = out["y3_measured"] if out["y3_measured"] is not None else 0.0
    else:
        out.update(llm_device=None, llm_calls=None, y3_measured=None, llm_done_tps=None, decode_tps_n=None,
                   y3_valid=False, y3=0.0)
    out["slo"] = slo_verdict(rows, af, views, t1 - SLO_JUDGE_S, t1)
    return out
