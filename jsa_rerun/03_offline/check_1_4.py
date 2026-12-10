"""1-4 warm-up reset: start_execution (= reset) count per run, drop_count falls in the
Stop-restart runs, and for Q1.5 Stop-restart a V(t) recomputed from perframe.csv
WITHOUT the window clear. V(t) definition copied from unified_viewer.py:1885-1927:
  ell_i(t) = mean e2e of frames completed in [t-0.2, t]  (_ELL_DELTA=0.2)
  v(t)    = mean_i max(0, ell_i/slo_i - 1) over views with >=1 frame in the window
  V(t)    = mean of v over ticks in the last 3 s          (_V_T_WINDOW=3.0)
The tick's sub-second phase is not recorded (metrics.csv has 1 s timestamps), so the
recomputation is done for 10 phases 0.0..0.9 s and the range is reported."""
import bisect, collections, csv, datetime, importlib.util, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common
spec = importlib.util.spec_from_file_location("rfr", os.path.join(common.PROJECT, "scripts", "recompute_from_run.py"))
rfr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rfr)
EPS, DELTA, TW, SLO = 1.0, 0.2, 3.0, 15.0
TS = "%Y-%m-%d %H:%M:%S"

def epoch(s):
    return time.mktime(datetime.datetime.strptime(s, TS).timetuple())

def n_starts(d):
    L = common.log_lines(d)
    return sum("Starting execution with duration" in l for l in L)

def falls(rows):
    out = []
    for i in range(1, len(rows)):
        a, b = int(rows[i-1]["drop_count"]), int(rows[i]["drop_count"])
        if b < a:
            out.append({"row": i, "ts": rows[i]["timestamp"], "combo": rows[i]["combination"],
                        "prev": {"ts": rows[i-1]["timestamp"], "v": float(rows[i-1]["v_score"]), "drop": a},
                        "this": {"v": float(rows[i]["v_score"]), "drop": b},
                        "next": ({"ts": rows[i+1]["timestamp"], "v": float(rows[i+1]["v_score"]),
                                  "drop": int(rows[i+1]["drop_count"])} if i + 1 < len(rows) else None)})
    return out

def tr_of(series):
    """strict t_r on [(t, v)]: first index with v<=eps staying <=eps to the end."""
    t0 = next((t for t, v in series if v > EPS), None)
    for i, (t, v) in enumerate(series):
        if v <= EPS and all(x <= EPS for _, x in series[i:]):
            return t0, t
    return t0, None

def v_noreset(d, rows, phase):
    pf = list(csv.DictReader(open(os.path.join(d, "perframe.csv"))))
    by = collections.defaultdict(list)
    for r in pf:
        by[r["view"]].append((float(r["ts"]), float(r["e2e_ms"])))
    for v in by.values():
        v.sort()
    keys = {v: [x[0] for x in by[v]] for v in by}
    ticks = [epoch(r["timestamp"]) + phase for r in rows]
    win, out = collections.deque(), []
    for t in ticks:
        vs, n = 0.0, 0
        for view, arr in by.items():
            lo = bisect.bisect_left(keys[view], t - DELTA); hi = bisect.bisect_right(keys[view], t)
            if hi > lo:
                li = sum(e for _, e in arr[lo:hi]) / (hi - lo)
                vs += max(0.0, li / SLO - 1.0); n += 1
        win.append((t, vs / n if n else 0.0))
        while win and win[0][0] < t - TW:
            win.popleft()
        out.append(sum(x for _, x in win) / len(win))
    return out

def main():
    OUT = {"starts_per_run": {}, "stop_restart": []}
    sr = [r for r in common.main_runs() if r["method"] == "Stop-restart"]
    sr += [dict(x, tag=f"q15{x['plat']}_b{x['beta']}") for x in common.q15_runs() if x["method"] == "Stop-restart"]
    for r in common.main_runs() + [dict(x, tag=f"q15{x['plat']}_b{x['beta']}") for x in common.q15_runs()]:
        OUT["starts_per_run"][r["name"]] = {"tag": r["tag"], "method": r["method"], "n_start_execution": n_starts(r["dir"])}
    for r in sr:
        rows = common.metrics(r["dir"])
        rep = rfr.compute(rfr.load_metrics(r["dir"]), EPS)
        ent = {"run": r["name"], "tag": r["tag"], "n_start_execution": n_starts(r["dir"]),
               "first_row": rows[0]["timestamp"], "first_row_combo": rows[0]["combination"],
               "combo_first_rows": [(rows[i]["timestamp"], rows[i]["combination"]) for i in range(len(rows))
                                    if i == 0 or rows[i]["combination"] != rows[i-1]["combination"]],
               "drop_falls": falls(rows), "csv_t0": rep.get("t0"), "csv_t_r": rep.get("t_r"),
               "csv_persist_s": rep.get("persist_s")}
        if os.path.isfile(os.path.join(r["dir"], "perframe.csv")):
            rec = []
            for ph in [i / 10 for i in range(10)]:
                V = v_noreset(r["dir"], rows, ph)
                ser = [(epoch(rows[i]["timestamp"]), V[i]) for i in range(len(rows))]
                t0, tr = tr_of(ser)
                rec.append({"phase": ph, "t0": t0, "t_r": tr,
                            "persist_s": (tr - t0) if (t0 is not None and tr is not None) else None})
            e0 = epoch(rows[0]["timestamp"])
            ent["noreset"] = {"t0_rel_first_row": sorted({x["t0"] - e0 for x in rec if x["t0"] is not None}),
                              "t_r_rel_first_row": sorted({x["t_r"] - e0 for x in rec if x["t_r"] is not None}),
                              "persist_s": sorted({x["persist_s"] for x in rec if x["persist_s"] is not None}),
                              "n_phase_censored": sum(1 for x in rec if x["t_r"] is None)}
            ent["csv_rel"] = {"t0": (epoch(rep["t0"]) - e0) if rep.get("t0") else None,
                              "t_r": (epoch(rep["t_r"]) - e0) if rep.get("t_r") else None}
        OUT["stop_restart"].append(ent)
        print(ent["run"], "starts", ent["n_start_execution"], "falls",
              [(f["ts"][11:], f["prev"]["drop"], f["this"]["drop"], round(f["prev"]["v"], 2), round(f["this"]["v"], 2)) for f in ent["drop_falls"]],
              "csv t0/tr", ent.get("csv_rel") or (ent["csv_t0"], ent["csv_t_r"]), ent["csv_persist_s"], "noreset", ent.get("noreset"))
    json.dump(OUT, open(os.path.join(HERE, "check_1_4.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
