#!/usr/bin/env python3
"""v4.1 E1/E4: per-segment arrival ratio of every vision view -> load.csv.

Inputs per run directory: executor.log ([T] lines, FSRR_PHASE_TS=1), metrics.csv (1 s rows
with epoch_s and <view>_arrived_cum, FSRR_ACCT_CUM=1), schedule_snapshot.yaml.

Definitions (fixed before any value was computed):
  * Set rate. Piecewise constant per view, taken from the `rate_change` events (rates=...).
    During a Stop-restart gap (restart_start -> the next rate_change) the set rate is 0: the
    feeder is not fed by design in that gap.
  * Segments, each starting at a boundary event and ending at the next one (or at the last
    metrics row):
      stable        rate_change of combination_stable
      burst         rate_change of combination_burst
      cand_j        rate_change of cand_j (skipped candidates keep their own label + "(skip)")
      hold          commit
      after_revert  revert_done (a rate_change inside [revert_start, revert_done] starts nothing)
    Extra boundaries (end a segment, start none): combo apply_start, revert_start,
    restart_start, exhausted.
  * Rows. Only metrics rows whose epoch_s lies inside [start, end] are used ("fully inside").
    arrival increment = arrived_cum(last row) - arrived_cum(first row); length = epoch
    difference of the same two rows. Fewer than 2 rows -> no ratio.
  * arrival ratio = increment / integral of the set rate over [first row, last row].
  * post_load = from the load-increase rate_change (the first rate_change where some view's
    rate is above its rate in the previous rate_change; if there is none, the first
    rate_change) to the last metrics row. Same row rule, same ratio.
  * Quantisation width q = n_copies / (set rate x length) with the nominal batch size
    n_copies = max(1, ceil(rate x src_interval)). src_interval is the feeder's source step:
    detection views (VideoFeeder) 1/source_fps of ./stockholm_1280x720.mp4 (29.97 fps),
    classification views (ResnetImageFeeder) its loop sleep 0.005 s. When F9 `feeder_cfg`
    lines exist, their src_interval_s is used instead. For a segment with several rates
    (post_load) the largest rate's n_copies and the mean rate are used.
  * Feeder kind per view comes from the model in schedule_snapshot.yaml for that combo and
    model_registry.MODELS[model]["task"] (detection -> video, classification -> image).

v4.3 3.8 addition (stage 5, written before any feeder_cfg-basis value was computed; logged
in 05_campaign/changes_after_start.md). The columns above are the "schedule 기준". A second
set expected (`*_cfg` columns) is the "feeder_cfg 기준":
  * Set rate per view = the `rate` of that view's latest `feeder_cfg` line (F9), piecewise
    constant; consecutive lines with the same rate count as one. There is no rate-0 gap at a
    Stop-restart: a feeder keeps the rate of its last feeder_cfg line until the next one.
    Before a view's first feeder_cfg line its rate is 0.
  * expected_cfg = integral of that rate over [first row, last row] of the segment (same rows
    as the schedule basis); ratio_cfg = arrived_inc / expected_cfg.
  * n_copies_cfg = the largest `n_copies` among the feeder_cfg lines in effect over the
    segment (the latest line at or before the first row, plus every line inside it);
    q_cfg = n_copies_cfg / expected_cfg.
  * The verdicts (L1-L3) use the feeder_cfg basis; the schedule basis is reported alongside.

usage: export_load.py RUN_DIR [RUN_DIR ...] --out load.csv [--label RUN_DIR=NAME ...]
"""
import argparse, csv, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from export_phase_times import parse_T  # noqa: E402

VIDEO_SRC_INTERVAL = 1.0 / 29.97002997002997   # cv2 CAP_PROP_FPS of stockholm_1280x720.mp4
IMAGE_SRC_INTERVAL = 0.005                     # ResnetImageFeeder.feed_queues min_sleep


def _registry_tasks():
    sys.path.insert(0, PROJECT)
    import model_registry as reg
    return {k: v.get("task") for k, v in reg.MODELS.items()}


def _snapshot(run_dir):
    import yaml
    txt = open(os.path.join(run_dir, "schedule_snapshot.yaml")).read()
    return yaml.safe_load(txt) or {}


def _rates(e):
    out = {}
    for tok in (e.get("rates") or "").split(","):
        if ":" in tok:
            v, r = tok.split(":", 1)
            try:
                out[v] = float(r)
            except ValueError:
                pass
    return out


def _metrics(run_dir):
    p = os.path.join(run_dir, "metrics.csv")
    if not os.path.isfile(p):
        return []
    rows = []
    for r in csv.DictReader(open(p)):
        try:
            r["_t"] = float(r["epoch_s"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append(r)
    return rows


def segments(ev, t_end):
    """[(label, start_epoch, end_epoch, combo)] from the [T] events."""
    starts, ends = [], []
    in_revert = False
    for e in ev:
        k = e["ev"]
        if k == "revert_start":
            in_revert = True
            ends.append(e["epoch"])
        elif k == "revert_done":
            in_revert = False
            starts.append(("after_revert", e["epoch"], e.get("to")))
        elif k == "rate_change" and not in_revert:
            c = e.get("combo", "?")
            lab = {"combination_stable": "stable", "combination_burst": "burst"}.get(c, c)
            starts.append((lab, e["epoch"], c))
        elif k == "commit":
            starts.append(("hold", e["epoch"], e.get("combo")))
        elif k == "apply_start" and e.get("scope") == "combo":
            ends.append(e["epoch"])
        elif k in ("restart_start", "exhausted"):
            ends.append(e["epoch"])
        elif k == "skip":
            for i in range(len(starts) - 1, -1, -1):
                if starts[i][2] == e.get("combo"):
                    starts[i] = (starts[i][0] + "(skip)", starts[i][1], starts[i][2])
                    break
    bounds = sorted([s[1] for s in starts] + ends + [t_end])
    out = []
    for lab, t0, combo in starts:
        t1 = next((b for b in bounds if b > t0), t_end)
        out.append((lab, t0, t1, combo))
    return out


def rate_fn(ev):
    """[(t, {view: rate})] change points; a restart gap has rate 0."""
    pts = []
    for e in ev:
        if e["ev"] == "rate_change":
            pts.append((e["epoch"], _rates(e)))
        elif e["ev"] == "restart_start" and pts:
            pts.append((e["epoch"], {v: 0.0 for v in pts[-1][1]}))
    return pts


def integral(pts, view, a, b):
    tot = 0.0
    for i, (t, rs) in enumerate(pts):
        t_next = pts[i + 1][0] if i + 1 < len(pts) else float("inf")
        lo, hi = max(a, t), min(b, t_next)
        if hi > lo:
            tot += rs.get(view, 0.0) * (hi - lo)
    return tot


def post_load_start(ev):
    rcs = [e for e in ev if e["ev"] == "rate_change"]
    for i in range(1, len(rcs)):
        prev, cur = _rates(rcs[i - 1]), _rates(rcs[i])
        if any(cur.get(v, 0.0) > prev.get(v, 0.0) for v in cur):
            return rcs[i]["epoch"]
    return rcs[0]["epoch"] if rcs else None


def feeder_cfg(ev):
    """F9 lines -> {view: [(epoch, src_interval_s, n_copies_nom)]}."""
    out = {}
    for e in ev:
        if e["ev"] == "feeder_cfg":
            try:
                out.setdefault(e["view"], []).append((e["epoch"], float(e["src_interval_s"])))
            except (KeyError, ValueError):
                pass
    return out


def cfg_rate_fn(ev):
    """feeder_cfg basis: {view: [(epoch, rate)]} merged, and {view: [(epoch, n_copies)]}."""
    rates, ncop = {}, {}
    for e in ev:
        if e["ev"] != "feeder_cfg":
            continue
        try:
            v, r = e["view"], float(e["rate"])
        except (KeyError, ValueError):
            continue
        lst = rates.setdefault(v, [])
        if not lst or lst[-1][1] != r:
            lst.append((e["epoch"], r))
        try:
            ncop.setdefault(v, []).append((e["epoch"], int(e.get("n_copies"))))
        except (TypeError, ValueError):
            pass
    return rates, ncop


def cfg_integral(pts, a, b):
    tot = 0.0
    for i, (t, r) in enumerate(pts):
        t_next = pts[i + 1][0] if i + 1 < len(pts) else float("inf")
        lo, hi = max(a, t), min(b, t_next)
        if hi > lo:
            tot += r * (hi - lo)
    return tot


def analyze(run_dir, name=None):
    ev = parse_T(os.path.join(run_dir, "executor.log"))
    rows = _metrics(run_dir)
    if not ev or not rows:
        return [], {"run": name or os.path.basename(run_dir), "error": "no [T] or no metrics rows"}
    tasks = _registry_tasks()
    snap = _snapshot(run_dir)
    pts = rate_fn(ev)
    f9 = feeder_cfg(ev)
    cfg_rates, cfg_ncop = cfg_rate_fn(ev)
    t_end = rows[-1]["_t"]
    views = sorted({v for _, rs in pts for v in rs})
    segs = segments(ev, t_end)
    pl = post_load_start(ev)
    if pl is not None:
        segs = segs + [("post_load", pl, t_end, None)]

    def model_of(view, combo):
        blk = snap.get(combo) or {}
        for m in blk.values():
            if isinstance(m, dict) and m.get("display") == view:
                return m.get("model"), m.get("execution")
        return None, None

    out = []
    for lab, t0, t1, combo in segs:
        inside = [r for r in rows if t0 <= r["_t"] <= t1]
        for v in views:
            model, dev = model_of(v, combo) if combo else (None, None)
            if model is None:  # post_load: model of the last combo that has this view
                for s in reversed(segs):
                    if s[3]:
                        model, dev = model_of(v, s[3])
                        if model:
                            break
            task = tasks.get(model)
            kind = "video" if task == "detection" else "image" if task == "classification" else None
            src = VIDEO_SRC_INTERVAL if kind == "video" else IMAGE_SRC_INTERVAL if kind == "image" else None
            if v in f9:
                prior = [x for x in f9[v] if x[0] <= max(t0, f9[v][0][0])]
                if prior:
                    src = prior[-1][1]
            rec = {"run": name or os.path.basename(run_dir), "view": v, "model": model, "device": dev,
                   "feeder": kind, "segment": lab, "t_start": round(t0, 3), "t_end": round(t1, 3),
                   "n_rows": len(inside)}
            col = f"{v}_arrived_cum"
            if len(inside) < 2 or col not in inside[0]:
                rec.update({"set_rate": None, "arrived_inc": None, "length_s": None,
                            "expected": None, "ratio": None, "q": None, "n_copies": None,
                            "set_rate_cfg": None, "expected_cfg": None, "ratio_cfg": None,
                            "q_cfg": None, "n_copies_cfg": None})
                out.append(rec)
                continue
            a, b = inside[0], inside[-1]
            try:
                inc = int(float(b[col])) - int(float(a[col]))
            except (TypeError, ValueError):
                inc = None
            length = b["_t"] - a["_t"]
            exp = integral(pts, v, a["_t"], b["_t"])
            at_a = [rs for t, rs in pts if t <= a["_t"]][-1:]
            during = [rs for t, rs in pts if a["_t"] < t < b["_t"]]
            rmax = max((rs.get(v, 0.0) for rs in at_a + during), default=0.0)
            mean_rate = exp / length if length > 0 else None
            ncop = max(1, math.ceil(rmax * src - 1e-9)) if (src and rmax > 0) else None
            q = (ncop / exp) if (ncop and exp > 0) else None
            rec.update({"set_rate": round(mean_rate, 3) if mean_rate is not None else None,
                        "arrived_inc": inc, "length_s": round(length, 3), "expected": round(exp, 2),
                        "ratio": round(inc / exp, 4) if (inc is not None and exp > 0) else None,
                        "q": round(q, 4) if q is not None else None, "n_copies": ncop})
            cp = cfg_rates.get(v)
            if cp:
                exp_c = cfg_integral(cp, a["_t"], b["_t"])
                nl = cfg_ncop.get(v, [])
                eff = [n for t, n in nl if t <= a["_t"]][-1:] + [n for t, n in nl if a["_t"] < t <= b["_t"]]
                nc = max(eff) if eff else None
                rec.update({"set_rate_cfg": round(exp_c / length, 3) if length > 0 else None,
                            "expected_cfg": round(exp_c, 2),
                            "ratio_cfg": round(inc / exp_c, 4) if (inc is not None and exp_c > 0) else None,
                            "q_cfg": round(nc / exp_c, 4) if (nc and exp_c > 0) else None,
                            "n_copies_cfg": nc})
            else:
                rec.update({"set_rate_cfg": None, "expected_cfg": None, "ratio_cfg": None,
                            "q_cfg": None, "n_copies_cfg": None})
            out.append(rec)
    return out, None


FIELDS = ["run", "view", "model", "device", "feeder", "segment", "t_start", "t_end", "n_rows",
          "set_rate", "arrived_inc", "length_s", "expected", "ratio", "q", "n_copies",
          "set_rate_cfg", "expected_cfg", "ratio_cfg", "q_cfg", "n_copies_cfg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", action="append", default=[], help="RUN_DIR=NAME")
    a = ap.parse_args()
    labels = dict(x.split("=", 1) for x in a.label)
    allrows, errs = [], []
    for d in a.runs:
        rows, err = analyze(d, labels.get(d))
        allrows += rows
        if err:
            errs.append(err)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(allrows)
    for e in errs:
        print("[export_load]", e)
    print(f"[export_load] {len(allrows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
