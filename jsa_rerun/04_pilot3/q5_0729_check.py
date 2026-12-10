"""E3 (read-only): 7/29 Q5 runs + Dec R08 -- stable placement (snapshot vs log) and
first_violation / load increase / controller activation times.

Reads only runs/20260729T*_q5_* and jsa_rerun/04_pilot2/runs/<R08>.
Writes only jsa_rerun/04_pilot3/q5_0729_check.json.
"""
import csv, glob, json, os, re, sys
from datetime import datetime

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "03_offline"))
import common  # noqa: E402

EPS = 1.0
R08 = os.path.join(PROJECT, "jsa_rerun/04_pilot2/runs/20261208T030417Z_jsa1p2r08q5_BoundGuard_r0")
RX_NAME = re.compile(r"^(\d{8}T\d{6}Z)_q5_(Static|Stop-restart|Adaptive|BoundGuard)_r(\d+)$")
RX_VIEW = re.compile(r"^\[UnifiedViewer\] Starting (view\d+) with (\S+) on (\S+) \(")
RX_BGSTART = re.compile(r"^\[bg-llm\] start (\S+) on (\S+) \(pid (\d+)\)")
RX_BGLOADED = re.compile(r"^\[bg-llm (\S+)/(\S+)\] loaded \((\d+) ms\)")
RX_GLOG_LLM = re.compile(r"^I\d{4} (\d\d:\d\d:\d\d\.\d+) (\d+) model_impl\.cc:\d+\] Model constructed\. \(.*Llama")
RX_T = re.compile(r"^\[T\] (\d+\.\d+) (\d+\.\d+) (\S+)(.*)$")
BURST_LINE = "[Executor] Starting schedule: combination_burst"
STABLE_LINE = "[Executor] Starting schedule: combination_stable"


def ts(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def snapshot_stable(d):
    snap = yaml.safe_load(open(os.path.join(d, "schedule_snapshot.yaml")))
    blk = snap.get("combination_stable")
    if not blk:
        return None
    return {e["model"]: str(e["execution"]).lower() for e in blk.values()}


def log_stable(lines):
    """Placement from log lines between 'Starting schedule: combination_stable' and
    'Starting schedule: combination_burst' (line order of executor.log)."""
    i0 = next((i for i, l in enumerate(lines) if l.strip() == STABLE_LINE), None)
    i1 = next((i for i, l in enumerate(lines) if l.strip() == BURST_LINE), None)
    out = {"stable_line": None if i0 is None else i0 + 1, "burst_line": None if i1 is None else i1 + 1,
           "placement": None, "evidence": [], "bg_loaded": []}
    if i0 is None:
        return out
    end = i1 if i1 is not None else len(lines)
    pl = {}
    bg_pids = {}
    for i in range(i0, end):
        l = lines[i]
        m = RX_VIEW.match(l)
        if m:
            pl[m.group(2)] = m.group(3).lower()
            out["evidence"].append([i + 1, l.strip()])
        m = RX_BGSTART.match(l)
        if m:
            pl[m.group(1)] = m.group(2).lower()
            bg_pids[m.group(3)] = (m.group(1), m.group(2).lower())
            out["evidence"].append([i + 1, l.strip()])
    # bg 'loaded' lines: first occurrence per model anywhere before the burst line OR in
    # the stderr block (July logs put stderr before stdout, not interleaved). Link by pid
    # via the preceding glog 'Model constructed (...Llama...)' line when available.
    seen = set()
    for i, l in enumerate(lines):
        m = RX_BGLOADED.match(l)
        if not m or m.group(1) in seen:
            continue
        seen.add(m.group(1))
        glog = None
        for j in range(i - 1, max(-1, i - 6), -1):
            g = RX_GLOG_LLM.match(lines[j])
            if g:
                glog = {"line": j + 1, "clock": g.group(1), "tid": g.group(2),
                        "tid_matches_stable_start_pid": g.group(2) in bg_pids}
                break
        out["bg_loaded"].append({"line": i + 1, "model": m.group(1), "device": m.group(2).lower(),
                                 "load_ms": int(m.group(3)), "before_burst_line": (i1 is None or i < i1),
                                 "glog": glog, "text": l.strip()})
    out["placement"] = pl or None
    return out


def compare(a, b):
    if a is None or b is None:
        return "확인 못 함", []
    diffs = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            diffs.append({"model": k, "snapshot": a.get(k), "log": b.get(k)})
    return ("일치" if not diffs else "불일치"), diffs


def july_times(d, lines):
    rows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
    t0 = ts(rows[0]["timestamp"])
    rel = lambda r: int((ts(r["timestamp"]) - t0).total_seconds())
    out = {"n_rows": len(rows), "first_row": rows[0]["timestamp"], "first_row_combination": rows[0]["combination"],
           "labels": []}
    for r in rows:
        if not out["labels"] or out["labels"][-1][0] != r["combination"]:
            out["labels"].append([r["combination"], 0])
        out["labels"][-1][1] += 1
    fv = next((i for i, r in enumerate(rows) if float(r["v_score"]) > EPS), None)
    out["first_violation"] = None if fv is None else {
        "row": fv + 1, "timestamp": rows[fv]["timestamp"], "rel_s": rel(rows[fv]),
        "v_score": float(rows[fv]["v_score"]), "combination": rows[fv]["combination"]}
    fb = next((i for i, r in enumerate(rows) if r["combination"] == "combination_burst"), None)
    out["load_increase"] = None if fb is None else {
        "row": fb + 1, "timestamp": rows[fb]["timestamp"], "rel_s": rel(rows[fb]),
        "prev_row_combination": rows[fb - 1]["combination"] if fb > 0 else None}
    # controller lines (no timestamp in July logs)
    burst_ln = next((i + 1 for i, l in enumerate(lines) if l.strip() == BURST_LINE), None)
    ctl = [[i + 1, l.strip()] for i, l in enumerate(lines) if l.startswith("[Executor] QoS-")]
    out["controller_lines"] = ctl
    out["burst_log_line"] = burst_ln
    brackets = []
    for ln, txt in ctl:
        if not (txt.startswith("[Executor] QoS-triggered advance") or txt.startswith("[Executor] QoS-trigger active")):
            continue
        combo = re.search(r"combo=(\S+)", txt).group(1)
        k = next((i for i, r in enumerate(rows) if r["combination"] == combo), None)
        brackets.append({"log_line": ln, "combo": combo,
                         "n_rows_with_label": sum(1 for r in rows if r["combination"] == combo),
                         "first_row_with_label": None if k is None else {
                             "timestamp": rows[k]["timestamp"], "rel_s": rel(rows[k])},
                         "row_before": None if not k else {
                             "timestamp": rows[k - 1]["timestamp"], "rel_s": rel(rows[k - 1]),
                             "combination": rows[k - 1]["combination"]}})
    out["controller_label_brackets"] = brackets
    return out


def r08_times(d, lines):
    rows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
    e0 = float(rows[0]["epoch_s"])
    T = []
    for i, l in enumerate(lines):
        m = RX_T.match(l)
        if m:
            T.append({"line": i + 1, "epoch": float(m.group(1)), "mono": float(m.group(2)),
                      "event": m.group(3), "rest": m.group(4).strip()})
    pick = lambda ev, cond=lambda t: True: next((t for t in T if t["event"] == ev and cond(t)), None)
    fv = pick("first_violation")
    rc = pick("rate_change", lambda t: "combo=combination_burst" in t["rest"])
    ca = pick("controller_active")
    pc = [t for t in T if t["event"] == "placement_check"]
    res = {"first_row_epoch": e0, "first_row_timestamp": rows[0]["timestamp"], "n_rows": len(rows)}
    for k, t in (("first_violation_T", fv), ("rate_change_burst_T", rc), ("controller_active_T", ca)):
        res[k] = None if t is None else dict(t, rel_s=round(t["epoch"] - e0, 3))
    res["placement_check_T"] = pc
    res["apply_T"] = [t for t in T if t["event"] in ("apply_start", "apply_done") and "scope=combo" in t["rest"]]
    # same metrics-based definitions as July, for side-by-side
    fvr = next((r for r in rows if float(r["v_score"]) > EPS), None)
    fbr = next((r for r in rows if r["combination"] == "combination_burst"), None)
    res["metrics_first_violation"] = None if fvr is None else {
        "timestamp": fvr["timestamp"], "epoch_s": float(fvr["epoch_s"]),
        "rel_s": round(float(fvr["epoch_s"]) - e0, 3), "v_score": float(fvr["v_score"]),
        "combination": fvr["combination"]}
    res["metrics_first_burst_row"] = None if fbr is None else {
        "timestamp": fbr["timestamp"], "epoch_s": float(fbr["epoch_s"]),
        "rel_s": round(float(fbr["epoch_s"]) - e0, 3)}
    res["qos_lines"] = [[i + 1, l.strip()] for i, l in enumerate(lines) if l.startswith("[Executor] QoS-")]
    return res


def order(items):
    known = [(k, v) for k, v in items if v is not None]
    known.sort(key=lambda kv: kv[1])
    s, prev = [], None
    for k, v in known:
        s.append(("= " if prev is not None and v == prev else ("< " if prev is not None else "")) + k)
        prev = v
    return " ".join(s)


def main():
    july_dirs = sorted(glob.glob(os.path.join(PROJECT, "runs", "20260729T*_q5_*")))
    helper = [r["name"] for r in common.main_runs() if r["tag"] == "q5" and r["stamp"].startswith("20260729")]
    out = {"eps": EPS, "n_glob": len(july_dirs), "n_helper_main_runs_q5": len(helper),
           "helper_matches_glob": sorted(helper) == sorted(os.path.basename(d) for d in july_dirs),
           "invalid": [], "runs": []}
    for d in july_dirs:
        name = os.path.basename(d)
        m = RX_NAME.match(name)
        if os.path.exists(os.path.join(d, "INVALID.md")):
            out["invalid"].append(name)
        lines = open(os.path.join(d, "executor.log"), errors="replace", newline="").read().split("\n")
        snap = snapshot_stable(d)
        lg = log_stable(lines)
        verdict, diffs = compare(snap, lg["placement"])
        man = json.load(open(os.path.join(d, "run_manifest.json")))
        tm = july_times(d, lines)
        out["runs"].append({
            "name": name, "method": m.group(2), "rep": int(m.group(3)),
            "manifest": {k: man.get(k) for k in ("adaptive_mode", "combo_durations", "combo_triggers")},
            "snapshot_stable": snap, "log_stable": lg, "verdict": verdict, "diffs": diffs, "times": tm,
            "order_metrics": order([("first_violation", (tm["first_violation"] or {}).get("rel_s")),
                                    ("load_increase", (tm["load_increase"] or {}).get("rel_s"))])})
    lines = open(os.path.join(R08, "executor.log"), errors="replace", newline="").read().split("\n")
    snap = snapshot_stable(R08)
    lg = log_stable(lines)
    verdict, diffs = compare(snap, lg["placement"])
    tm = r08_times(R08, lines)
    out["r08"] = {"name": os.path.basename(R08), "snapshot_stable": snap, "log_stable": lg,
                  "verdict": verdict, "diffs": diffs, "times": tm,
                  "order_T": order([(k, (tm[k + "_T"] or {}).get("epoch")) for k in
                                    ("first_violation", "rate_change_burst", "controller_active")])}
    p = os.path.join(HERE, "q5_0729_check.json")
    json.dump(out, open(p, "w"), indent=1, ensure_ascii=False)
    print("wrote", p)


if __name__ == "__main__":
    main()
