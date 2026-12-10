#!/usr/bin/env python3
"""JSA A2 -- read-only audit of the 540x2 training windows behind gkf_*.

Inputs (all read-only): repo B collection jsonl / windows / schedules / static profile,
trace_scan.json (from trace_scan.py), the scratch copy of the training code
(scratch/b_475a208, byte-identical inputs, ROOT redirected) for the training table.
Output: audit_results.json next to this script. Prints a short summary.
"""
import json, hashlib, os, sys, collections, datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MOB = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")
FC = MOB / "xgboost_model/full_collection_540"
SCR = HERE / "scratch" / "b_475a208"
sys.path.insert(0, str(SCR / "xgboost_model/full_collection_540/scripts"))
import analysis_common as ac  # scratch copy, ROOT -> scratch/b_475a208

W = 180.0
SEED = 20261208
GEN = {"llama1b", "qwen2_vl"}
OUT = {}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def finfo(p):
    st = os.stat(p)
    return {"path": str(p), "sha256": sha(p), "bytes": st.st_size,
            "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


# ---------------------------------------------------------------- load
J, WIN, META = {}, {}, {}
for pl in ("gpu", "npu"):
    for l in open(FC / f"cpu_{pl}" / f"collect_{pl}_results.jsonl"):
        d = json.loads(l); J[(pl, d["combo"])] = d
    for w in json.load(open(FC / f"cpu_{pl}" / f"performance_{pl}_full540.json")):
        WIN[(pl, w["combination"])] = w
    META[pl] = json.load(open(MOB / f"xgboost_model/schedules/collection/collect_cpu_{pl}.yaml.meta.json"))
TS = {(r["platform"], r["combo"]): r for r in json.load(open(HERE / "trace_scan.json"))}
S = json.load(open(MOB / "xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json"))
STAT = {r["model"]: r for r in S["total_data"]}

TT = {}
for pl in ("gpu", "npu"):
    X, Y, M = ac.load_dataset(pl)
    TT[pl] = (X, Y, M, ac.normalize_targets(Y, M))

# ---------------------------------------------------------------- P0
p0 = {"inputs": [], "training_table": {}}
for rel in ["xgboost_model/full_collection_540/cpu_gpu/performance_gpu_full540.json",
            "xgboost_model/full_collection_540/cpu_npu/performance_npu_full540.json",
            "xgboost_model/full_collection_540/cpu_gpu/collect_gpu_results.jsonl",
            "xgboost_model/full_collection_540/cpu_npu/collect_npu_results.jsonl",
            "xgboost_model/full_collection_540/cpu_gpu/collect_gpu_anchor.jsonl",
            "xgboost_model/full_collection_540/cpu_npu/collect_npu_anchor.jsonl",
            "xgboost_model/schedules/collection/collect_cpu_gpu.yaml",
            "xgboost_model/schedules/collection/collect_cpu_npu.yaml",
            "xgboost_model/schedules/collection/collect_cpu_gpu.yaml.meta.json",
            "xgboost_model/schedules/collection/collect_cpu_npu.yaml.meta.json",
            "xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json",
            "xgboost_model/artifacts/deploy_cpu_gpu_features.json"]:
    p0["inputs"].append(finfo(MOB / rel))
for pl in ("gpu", "npu"):
    X, Y, M, Yn = TT[pl]
    p0["training_table"][pl] = {"rows": int(len(X)), "n_feature_cols": int(X.shape[1]),
                                "feature_cols": list(X.columns), "target_cols": list(Y.columns),
                                "meta_cols": list(M.columns)}
art = []
for d in [MOB / "xgboost_model/artifacts"]:
    for f in sorted(d.glob("gkf_cpu_*")) + sorted(d.glob("deploy_cpu_*")):
        art.append({"path": str(f), "mtime": datetime.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")})
A = Path("/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/xgboost_model/artifacts")
for f in sorted(A.glob("cpu_*/deploy_*.json")):
    art.append({"path": str(f), "mtime": datetime.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")})
p0["artifact_mtimes"] = art
OUT["P0"] = p0

# ---------------------------------------------------------------- P1
p1 = {"static": {}, "static_yolo_distinct": {}, "trace_inf_median": {}}
for m in ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "resnet50", "mobilenet_v2", "llama1b", "qwen2_vl"]:
    r = STAT[m]
    p1["static"][m] = {k: r.get(k) for k in ("cpu_infer", "gpu_infer", "npu_infer", "cpu_load", "gpu_load", "npu_load",
                                             "cpu_tokens_per_s", "gpu_tokens_per_s", "npu_tokens_per_s", "baseline_rate")}
for k in ("cpu_infer", "gpu_infer", "npu_infer", "cpu_load", "gpu_load", "npu_load"):
    vals = [STAT[f"yolo11{s}"][k] for s in "nsmlx"]
    p1["static_yolo_distinct"][k] = {"values_n_s_m_l_x": vals, "n_distinct": len(set(vals))}
# training-table check: per (model, device) the static_infer the featurizer used
used = collections.defaultdict(set)
for pl in ("gpu", "npu"):
    for (p, c), w in WIN.items():
        if p != pl:
            continue
        for v in w["models"].values():
            dev = v["execution"].lower()
            used[(v["model"], dev)].add(STAT[v["model"]].get(f"{dev}_infer"))
p1["static_used_in_table"] = {f"{m}|{d}": sorted(x) for (m, d), x in sorted(used.items())}
# trace medians of per-event inference_time_ms (median of window medians) per model/device/platform
agg = collections.defaultdict(list)
for (pl, c), r in TS.items():
    for v, x in r["views"].items():
        if x["inf_ms_median"] is not None:
            agg[(pl, x["model"], x["exec"])].append(x["inf_ms_median"])
p1["trace_inf_median"] = {f"{pl}|{m}|{d}": {"n_windows": len(v), "median_of_window_medians_ms": float(np.median(v)),
                                            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
                          for (pl, m, d), v in sorted(agg.items())}
# model loaded per view == scheduled model; device matches
mism = [(pl, c, v, x["model"], x["load_model"]) for (pl, c), r in TS.items() for v, x in r["views"].items()
        if x["load_model"] != x["model"]]
devm = [(pl, c, v) for (pl, c), r in TS.items() for v, x in r["views"].items()
        if x["trace_device"] and x["trace_device"].lower() != x["exec"].lower()]
p1["load_model_mismatch"] = mism
p1["device_mismatch"] = devm
p1["n_views_total"] = sum(len(r["views"]) for r in TS.values())
OUT["P1"] = p1

# ---------------------------------------------------------------- P2
def recompute(pl, c, shift=None):
    r = TS[(pl, c)]
    y1 = y3 = 0.0
    rates = []
    y3_cpu = 0.0
    for v, x in r["views"].items():
        s = x if shift is None else {**x, **x["shift"][shift]}
        n = s["n_comp_win"] if shift is None else s["n_comp"]
        if x["model"] not in GEN:
            y1 += n / W
        else:
            y3 += s["tok_mean"]
            if x["exec"] == "cpu":
                y3_cpu += s["tok_mean"]
        offered = max(int(round(x["infps"] * W)), n)
        rates.append(max(0, offered - s["on_time"]) / offered if offered else 0.0)
    return y1, min(1.0, sum(rates) / len(rates)), y3, y3_cpu


def table_raw(pl, c):
    X, Y, M, Yn = TT[pl]
    i = int(np.where(M["combination"].values == c)[0][0])
    return float(Y.iloc[i, 0]), float(Y.iloc[i, 1]), float(Y.iloc[i, 2]), bool(M["y3_valid"].iloc[i])


rng = np.random.RandomState(SEED)
sample = []
for pl in ("gpu", "npu"):
    sets = sorted({META[pl][c]["set"] for (p, c) in J if p == pl})
    for st in sets:
        combos = sorted([c for (p, c) in J if p == pl and META[pl][c]["set"] == st],
                        key=lambda s: int(s.split("_")[1]))
        sample.append((pl, st, combos[rng.randint(len(combos))]))

shifts = ["0.0", "0.25", "0.75", "1.0"]


def compare(pl, c):
    t1, t2, t3, valid = table_raw(pl, c)
    best = None
    for sh in [None] + shifts:
        y1, y2, y3, y3c = recompute(pl, c, sh)
        e = (abs(y1 - t1) / t1 if t1 else abs(y1), abs(y2 - t2), abs(y3 - t3) / t3 if t3 else abs(y3))
        if sh is None:
            base = (y1, y2, y3, y3c, e)
        if best is None or sum(e) < sum(best[1]):
            best = (sh, e)
    j = J[(pl, c)]
    return {"platform": pl, "combo": c, "set": META[pl][c]["set"], "rate": META[pl][c]["rate_factor"],
            "table_y1_raw": t1, "table_y2_raw": t2, "table_y3_raw": t3, "y3_valid": valid,
            "jsonl_y1": j["y1"], "jsonl_y2": j["y2"], "jsonl_y3": j["y3"],
            "re_y1": base[0], "re_y2": base[1], "re_y3": base[2], "re_y3_cpu_part": base[3],
            "err_y1_rel": base[4][0], "err_y2_abs": base[4][1], "err_y3_rel": base[4][2],
            "best_shift": best[0], "best_err": best[1]}


rows_all = [compare(pl, c) for (pl, c) in sorted(J)]
rows_s = [compare(pl, c) for (pl, st, c) in sample]
p2 = {"sample": rows_s, "seed": SEED}


def dist(v):
    v = np.asarray(v, float)
    return {"n": int(len(v)), "max": float(v.max()), "p99": float(np.percentile(v, 99)),
            "p95": float(np.percentile(v, 95)), "median": float(np.median(v))}


for nm, rows in (("sample", rows_s), ("all", rows_all)):
    p2[f"{nm}_err"] = {"y1_rel_base": dist([r["err_y1_rel"] for r in rows]),
                       "y2_abs_base": dist([r["err_y2_abs"] for r in rows]),
                       "y3_rel_base_valid": dist([r["err_y3_rel"] for r in rows if r["y3_valid"]]),
                       "y1_rel_best": dist([r["best_err"][0] for r in rows]),
                       "y2_abs_best": dist([r["best_err"][1] for r in rows]),
                       "y3_rel_best_valid": dist([r["best_err"][2] for r in rows if r["y3_valid"]])}
# identity checks: training raw y1 == sum of vision fps in jsonl; y2, y3 == jsonl totals
idn = {"y1_vision_sum_vs_table_maxabs": 0.0, "y2_vs_table_maxabs": 0.0, "y3_vs_table_maxabs": 0.0,
       "jsonl_y1_minus_allviews_fps_maxabs": 0.0, "jsonl_y1_minus_table_y1": []}
for (pl, c), j in J.items():
    t1, t2, t3, _ = table_raw(pl, c)
    vis = sum(f for m, (e, f, n) in j["models"].items() if m not in GEN)
    allf = sum(f for m, (e, f, n) in j["models"].items())
    idn["y1_vision_sum_vs_table_maxabs"] = max(idn["y1_vision_sum_vs_table_maxabs"], abs(vis - t1))
    idn["y2_vs_table_maxabs"] = max(idn["y2_vs_table_maxabs"], abs(j["y2"] - t2))
    idn["y3_vs_table_maxabs"] = max(idn["y3_vs_table_maxabs"], abs(j["y3"] - t3))
    idn["jsonl_y1_minus_allviews_fps_maxabs"] = max(idn["jsonl_y1_minus_allviews_fps_maxabs"], abs(j["y1"] - allf))
    idn["jsonl_y1_minus_table_y1"].append(j["y1"] - t1)
idn["jsonl_y1_minus_table_y1"] = dist(idn["jsonl_y1_minus_table_y1"])
p2["identity"] = idn
# y3 composition: valid windows whose recomputed y3 includes CPU generative tokens
cpu_tok = [(r["platform"], r["combo"], r["set"], r["re_y3_cpu_part"], r["re_y3"]) for r in rows_all
           if r["y3_valid"] and r["re_y3_cpu_part"] > 0]
p2["y3_valid_with_cpu_gen_tokens"] = {"n": len(cpu_tok),
                                      "by_platform": dict(collections.Counter(x[0] for x in cpu_tok)),
                                      "cpu_share_of_y3": dist([x[3] / x[4] for x in cpu_tok]) if cpu_tok else None,
                                      "list": cpu_tok}
p2["y3_invalid_values"] = dict(collections.Counter(
    r["platform"] + "|" + ("zero" if r["table_y3_raw"] == 0 else "nonzero") for r in rows_all if not r["y3_valid"]))
OUT["P2"] = p2

# ---------------------------------------------------------------- P3
p3 = {"view_classes": {}, "windows_below": {}, "y2_pos": {}, "all_accel": {}}
cls_count = collections.Counter()
win_rows = []
view_short = []
for (pl, c), r in sorted(TS.items()):
    num = den = 0.0
    for v, x in r["views"].items():
        # Queue state from the trace: wait_to_preprocess median below one mean
        # inter-arrival gap of the admitted requests => the input queue was normally
        # empty, so nothing was being dropped and admitted == offered; a shortfall
        # then lies upstream of the worker (feeder). Otherwise the queue was backed
        # up (drops not logged -> offered not observable).
        arr_rate = x["n_arr_win"] / W
        gap_ms = (1000.0 / arr_rate) if arr_rate > 0 else float("inf")
        qempty = (x["wait_ms_median"] is not None) and (x["wait_ms_median"] < gap_ms)
        if x["model"] in GEN:
            k = "gen_closed_loop"
        elif x["arr_ratio"] >= 0.95:
            k = "arrived"
        elif qempty:
            k = "short_consumer_idle"
        else:
            k = "short_consumer_busy"
        cls_count[(pl, k)] += 1
        if k == "short_consumer_idle":
            view_short.append((pl, c, x["model"], x["exec"], META[pl][c]["rate_factor"], round(x["infps"], 3),
                               round(x["arr_ratio"], 4), round(x["busy"], 3), x["wait_ms_median"]))
        if x["model"] not in GEN:
            num += x["n_arr_win"]; den += x["infps"] * W
    ratio = num / den
    win_rows.append((pl, c, META[pl][c]["set"], META[pl][c]["rate_factor"], ratio))
p3["view_classes"] = {f"{pl}|{k}": n for (pl, k), n in sorted(cls_count.items())}
below = [w for w in win_rows if w[4] < 0.95]
p3["windows_below"] = {"n": len(below), "by_platform": dict(collections.Counter(w[0] for w in below)),
                       "ratio_dist": dist([w[4] for w in win_rows]), "list": below}
p3["views_short_consumer_idle"] = {"n": len(view_short),
                                   "by_model": dict(collections.Counter(f"{v[0]}|{v[2]}|{v[3]}" for v in view_short)),
                                   "windows": len({(v[0], v[1]) for v in view_short}),
                                   "list": view_short}
# per model: max arrival ratio over all windows (feeder ceiling indicator)
mx = collections.defaultdict(list)
for (pl, c), r in TS.items():
    for v, x in r["views"].items():
        mx[(pl, x["model"], META[pl][c]["rate_factor"])].append((x["arr_ratio"], x["infps"], x["busy"]))
short_w = sorted({(v[0], v[1]) for v in view_short})
p3["windows_with_feeder_short_view"] = {
    "n": len(short_w), "by_platform": dict(collections.Counter(w[0] for w in short_w)),
    "by_platform_set": dict(collections.Counter(f"{w[0]}|{META[w[0]][w[1]]['set']}" for w in short_w)),
    "n_windows_total_by_set": dict(collections.Counter(f"{pl}|{META[pl][c]['set']}" for (pl, c) in TS)),
    "windows_without": sorted(set(TS) - set(short_w))}
p3["arr_ratio_by_model_rate"] = {f"{pl}|{m}|{rf}": {"infps": v[0][1], "n": len(v),
                                                    "max": max(a for a, _, _ in v), "median": float(np.median([a for a, _, _ in v])),
                                                    "min_busy": min(b for _, _, b in v)}
                                 for (pl, m, rf), v in sorted(mx.items())}
for pl in ("gpu", "npu"):
    X, Y, M, Yn = TT[pl]
    y2 = Y["y2_deadline_miss_rate"].values
    p3["y2_pos"][pl] = {"n_windows": int(len(y2)), "n_y2_gt0": int((y2 > 0).sum()),
                        "n_y2_ge_0.95": int((y2 >= 0.95).sum()), "min": float(y2.min()), "max": float(y2.max())}
# all-accelerator windows: achieved fps vs uncontended reference min(infps, 1000/static_infer)
for pl in ("gpu", "npu"):
    rows = []
    for (p, c), j in J.items():
        if p != pl or any(e.lower() == "cpu" for e, f, n in j["models"].values()):
            continue
        for m, (e, f, n) in j["models"].items():
            if m in GEN:
                continue
            inf = STAT[m][f"{e.lower()}_infer"]
            infps = [x["infps"] for x in TS[(pl, c)]["views"].values() if x["model"] == m][0]
            ref = min(infps, 1000.0 / inf)
            tv = [x for x in TS[(pl, c)]["views"].values() if x["model"] == m][0]
            ar = tv["n_arr_win"] / W
            backlog = (tv["wait_ms_median"] or 0.0) >= ((1000.0 / ar) if ar > 0 else float("inf"))
            rows.append((c, META[pl][c]["set"], META[pl][c]["rate_factor"], m, f, round(ref, 2), round(f / ref, 4),
                         round(ar, 2), bool(backlog)))
    drop = [r for r in rows if r[6] < 0.95]
    p3["all_accel"][pl] = {"n_windows": len({r[0] for r in rows}), "n_views": len(rows),
                           "n_views_below_0.95_of_ref": len(drop), "n_windows_with_drop": len({r[0] for r in drop}),
                           "ratio_dist": dist([r[6] for r in rows]),
                           "n_views_backlogged": sum(1 for r in rows if r[8]),
                           "n_windows_with_backlogged_view": len({r[0] for r in rows if r[8]}),
                           "rows": rows}
OUT["P3"] = p3

# ---------------------------------------------------------------- P4
p4 = {}
wimp = []
for (pl, c), j in J.items():
    best = max(((n, f) for m, (e, f, n) in j["models"].items() if m not in GEN and f > 0), default=None)
    if best is None:
        continue
    n, f = best
    wimp.append((pl, c, n / f, j["window"]))
diff = np.array([w[2] - 180.0 for w in wimp])
p4["window_field_values"] = dict(collections.Counter(j["window"] for j in J.values()))
p4["implied_window"] = {"n": len(wimp), "diff_s": dist(np.abs(diff)), "signed_min": float(diff.min()),
                        "signed_max": float(diff.max()), "signed_median": float(np.median(diff)),
                        "n_abs_diff_gt_9s(5%)": int((np.abs(diff) > 9.0).sum()),
                        "outside_5pct": [w for w in wimp if abs(w[2] - 180) > 9]}
p4["trace_run_span"] = {"t_first_minus_R": dist([r["t_first_minus_R"] for r in TS.values()]),
                        "t_last_minus_R": dist([r["t_last_minus_R"] for r in TS.values()]),
                        "t_last_minus_R_min": float(min(r["t_last_minus_R"] for r in TS.values()))}
cnt_rel = []
for (pl, c), r in TS.items():
    for v, x in r["views"].items():
        n = J[(pl, c)]["models"][x["model"]][2]
        if n >= 500:
            cnt_rel.append((x["n_comp_win"] - n) / n)
p4["trace_count_vs_jsonl_rel"] = {"n_views": len(cnt_rel), "min": float(min(cnt_rel)), "max": float(max(cnt_rel)),
                                  "median": float(np.median(cnt_rel))}
OUT["P4"] = p4

# ---------------------------------------------------------------- P5
p5 = {}
R_all = sorted((r["R"], pl) for (pl, c), r in TS.items())
p5["collection_span"] = {pl: {"first_run_start": datetime.datetime.fromtimestamp(min(r["R"] for (p, c), r in TS.items() if p == pl) - 0.5).isoformat(timespec="seconds"),
                              "last_run_start": datetime.datetime.fromtimestamp(max(r["R"] for (p, c), r in TS.items() if p == pl) - 0.5).isoformat(timespec="seconds")}
                         for pl in ("gpu", "npu")}
for pl in ("gpu", "npu"):
    X, Y, M, Yn = TT[pl]
    g = ac.group_keys(M)
    ng = list(zip(M["models"], M["workload"], M["rate_factor"]))
    dupe_combo = int(M["combination"].duplicated().sum())
    Xr = X.round(9)
    dupe_X = int(Xr.duplicated().sum())
    rf = M["rate_factor"].value_counts().sort_index()
    cov = json.load(open(MOB / f"xgboost_model/artifacts/gkf_cpu_{pl}_coverage.json"))
    model_sets = sorted(set(M["models"].astype(str)))
    cov_calc = {"model_sets": model_sets,
                "models": sorted({m for s in model_sets for m in s.split(",")}),
                "view_counts": sorted({len(s.split(",")) for s in model_sets}),
                "devices": sorted({d for s in M["devices"].astype(str) for d in s.split(",")}),
                "rate_factors": sorted({float(r) for r in M["rate_factor"]}),
                "rows": int(len(M))}
    infps_cols = [c for c in X.columns if "infps" in c or "load_factor" in c]
    p5[pl] = {"rows": int(len(X)), "cv_groups_(models,rate)": int(g.nunique()),
              "rows_per_cv_group": dict(collections.Counter(collections.Counter(g).values())),
              "norm_groups_(models,workload,rate)": int(len(set(ng))),
              "n_sets": int(len({META[pl][c]['set'] for c in M['combination']})),
              "dupe_combination_names": dupe_combo, "dupe_feature_rows": dupe_X,
              "rate_factor_counts": {str(k): int(v) for k, v in rf.items()},
              "rate_features_zero_rows": {c: int((X[c] == 0).sum()) for c in infps_cols},
              "views.sum.view.infps_min_max": [float(X["views.sum.view.infps"].min()), float(X["views.sum.view.infps"].max())],
              "y3_valid_rows": int(M["y3_valid"].sum()),
              "coverage_equal": cov == cov_calc,
              "coverage_diff_keys": [k for k in cov_calc if cov.get(k) != cov_calc[k]]}
    # duplicate feature rows: are they within the same set with different labels?
    d = Xr[Xr.duplicated(keep=False)]
    if len(d):
        grp = d.groupby(list(d.columns)).groups
        p5[pl]["dupe_feature_examples"] = [[M["combination"].iloc[i] for i in idx] for idx in list(grp.values())[:5]]
# NPU yolo postprocess medians from traces (fix a3b13ea: 243 ms -> ~7.7 ms)
post = collections.defaultdict(list)
for (pl, c), r in TS.items():
    for v, x in r["views"].items():
        if x["post_ms_median"] is not None and x["model"].startswith("yolo"):
            post[(pl, x["exec"])].append(x["post_ms_median"])
p5["yolo_post_ms_median"] = {f"{pl}|{e}": {"n": len(v), "median": float(np.median(v)), "max": float(max(v))}
                             for (pl, e), v in sorted(post.items())}
OUT["P5"] = p5

(HERE / "audit_results.json").write_text(json.dumps(OUT, indent=1, default=str))
print(json.dumps({k: OUT[k] for k in ()}))
print("P1 static distinct:", {k: v["n_distinct"] for k, v in p1["static_yolo_distinct"].items()})
print("P1 mism", len(mism), "devm", len(devm))
print("P2 sample err", json.dumps(p2["sample_err"], indent=0))
print("P2 all err", json.dumps(p2["all_err"], indent=0))
print("P2 identity", idn)
print("P2 y3 cpu", p2["y3_valid_with_cpu_gen_tokens"]["n"], p2["y3_valid_with_cpu_gen_tokens"]["by_platform"], p2["y3_valid_with_cpu_gen_tokens"]["cpu_share_of_y3"])
print("P2 y3 invalid", p2["y3_invalid_values"])
print("P3 classes", p3["view_classes"])
print("P3 below", p3["windows_below"]["n"], p3["windows_below"]["by_platform"], p3["windows_below"]["ratio_dist"])
print("P3 short idle", p3["views_short_consumer_idle"]["n"], p3["views_short_consumer_idle"]["windows"], p3["views_short_consumer_idle"]["by_model"])
print("P3 short windows", {k: v for k, v in p3["windows_with_feeder_short_view"].items()})
print("P3 y2", p3["y2_pos"])
print("P3 allacc", {pl: {k: v for k, v in p3["all_accel"][pl].items() if k != "rows"} for pl in ("gpu", "npu")})
print("P4", json.dumps({k: v for k, v in p4.items()}, default=str)[:1500])
print("P5", json.dumps({k: v for k, v in p5.items()}, default=str)[:3000])
