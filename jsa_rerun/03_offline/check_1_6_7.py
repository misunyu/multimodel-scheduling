"""1-6 end path of every 7/29 run + check of the planned-end rule on metrics.csv;
1-7 per-candidate elapsed time (metrics.csv label, 1 s resolution) vs configured cap."""
import collections, datetime, json, os, re, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common
TS = "%Y-%m-%d %H:%M:%S"
TV = 3

def ep(s):
    return time.mktime(datetime.datetime.strptime(s, TS).timetuple())

def caps(m):
    d = {}
    for x in m["combo_durations"]:
        k, v = x.split("="); d[k] = int(v)
    return d

def path_of(L, trig):
    txt = "\n".join(L)
    if "reverted to best placement" in txt:
        return "revert"
    if "exhausted -> revert to best" in txt and "best placement == current" in txt:
        return "exhausted_hold_current"          # _revert_to_best -> _commit_and_stay(current)
    if "exhausted: no candidate service-rate observations" in txt:
        return "exhausted_no_obs_hold"
    if "commit-and-stay: committed" in txt:
        return "commit"
    if trig:
        return "exhausted_no_decision"           # candidates ran out by their caps
    return "fixed"

def first_rows(rows):
    out = []
    for i, r in enumerate(rows):
        if i == 0 or r["combination"] != rows[i-1]["combination"]:
            out.append((ep(r["timestamp"]), r["combination"]))
    return out

def hold_after_commit(cap, combos, committed):
    idx = combos.index(committed)
    skipped = combos[idx+1:]
    return max(1, cap.get(committed) - TV + sum(cap.get(c) for c in skipped))

res, cand_elapsed = [], collections.defaultdict(lambda: collections.defaultdict(list))
for r in common.main_runs():
    m = common.manifest(r["dir"]); cap = caps(m); L = common.log_lines(r["dir"])
    rows = common.metrics(r["dir"])
    combos = [c for c in m["transitions"]["applied_sequence"]]
    sched_combos = ["combination_stable", "combination_burst"] + [f"cand_{i}" for i in range(1, 6)]
    if m.get("stop_after"):
        sched_combos = sched_combos[:sched_combos.index(m["stop_after"]) + 1]
    if r["method"] == "Static":
        sched_combos = ["combination_burst"]
    trig = bool(m["combo_triggers"])
    p = path_of(L, trig)
    fr = first_rows(rows)
    last = ep(rows[-1]["timestamp"]); first = ep(rows[0]["timestamp"])
    gaps = [ep(rows[i]["timestamp"]) - ep(rows[i-1]["timestamp"]) for i in range(1, len(rows))]
    ent = {"run": r["name"], "tag": r["tag"], "method": r["method"], "path": p, "rc": m["executor_rc"],
           "wallclock_s": m["wallclock_s"], "rows": len(rows), "first_to_last_s": last - first,
           "max_row_gap_s": max(gaps) if gaps else None,
           "n_start_execution": sum("Starting execution with duration" in l for l in L),
           "timed_shutdown_fired_in_mode1": (m["adaptive_mode"] == 1 and any("Execution duration completed" in l for l in L)),
           "labels": [c for _, c in fr]}
    # planned end relative to an anchor row (1 s resolution)
    if p == "fixed":
        lastc = sched_combos[-1]
        anc = next(t for t, c in fr if c == lastc)
        if r["method"] == "Static":
            ent["rule"] = "end = start_execution + cap(combination_burst); first row = start + 5 s"
            ent["expected_last_minus_first_row"] = cap["combination_burst"] - 5
            ent["residual_s"] = (last - first) - ent["expected_last_minus_first_row"]
        else:
            ent["rule"] = f"end = apply({lastc}) + cap({lastc})"
            ent["residual_s"] = (last - anc) - cap[lastc]
    elif p in ("commit",):
        comm = re.search(r"commit-and-stay: committed '(\S+)'", "\n".join(L)).group(1)
        ent["committed"] = comm
        anc = next(t for t, c in fr if c == comm)
        h = hold_after_commit(cap, sched_combos, comm)
        ent["rule"] = "end = validate(t_c ~ apply+T_v) + hold, hold = cap(k)-T_v + sum(cap(skipped))"
        ent["hold_s"] = h
        ent["residual_s"] = (last - anc) - (TV + h)
    elif p == "exhausted_hold_current":
        lastc = sched_combos[-1]
        anc = [t for t, c in fr if c == lastc][-1]
        ent["rule"] = "end = validate(last) + cap(last) - T_v"
        ent["residual_s"] = (last - anc) - cap[lastc]
    elif p == "revert":
        txt = "\n".join(L)
        best = re.search(r"reverted to best placement '(\S+)'", txt).group(1)
        ent["reverted_to"] = best
        lastc = sched_combos[-1]
        # final label run = reverted-to placement (A's candidates can be shorter than one row)
        anc = fr[-1][0] if fr[-1][1] == best else None
        ent["rule"] = "end = revert + cap(last) - T_v"
        ent["residual_s"] = ((last - anc) - (cap[lastc] - TV)) if anc else None
        ent["last_cand_label_seen"] = lastc in [c for _, c in fr]
    elif p == "exhausted_no_decision":
        lastc = sched_combos[-1]
        anc = [t for t, c in fr if c == lastc][-1]
        ent["rule"] = "end = apply(last) + cap(last)"
        ent["residual_s"] = (last - anc) - cap[lastc]
    # 1-7: label durations for traversing methods
    if trig:
        for i in range(len(fr) - 1):
            t, c = fr[i]
            if c.startswith("cand_"):
                cand_elapsed[(r["tag"], r["method"])][c].append(fr[i+1][0] - t)
    res.append(ent)

summ = collections.defaultdict(list)
for e in res:
    summ[(e["tag"], e["method"], e["path"])].append(e)
table = []
for k, es in sorted(summ.items()):
    rs = [e["residual_s"] for e in es if e.get("residual_s") is not None]
    table.append({"tag": k[0], "method": k[1], "path": k[2], "n": len(es),
                  "residual_min": min(rs) if rs else None, "residual_max": max(rs) if rs else None,
                  "wall_min": min(e["wallclock_s"] for e in es), "wall_max": max(e["wallclock_s"] for e in es),
                  "rows_min": min(e["rows"] for e in es), "rows_max": max(e["rows"] for e in es),
                  "max_gap": max(e["max_row_gap_s"] for e in es),
                  "committed": sorted({e.get("committed") for e in es if e.get("committed")}),
                  "reverted_to": sorted({e.get("reverted_to") for e in es if e.get("reverted_to")}),
                  "timed_shutdown_in_mode1": sum(e["timed_shutdown_fired_in_mode1"] for e in es)})
ce = {f"{t}/{me}": {c: {"n": len(v), "min": min(v), "median": st.median(v), "max": max(v)}
                     for c, v in sorted(d.items())} for (t, me), d in cand_elapsed.items()}
json.dump({"runs": res, "table": table, "cand_label_elapsed": ce},
          open(os.path.join(HERE, "check_1_6_7.json"), "w"), indent=1)
for t in table:
    print(t)
for k, v in ce.items():
    print(k, v)
