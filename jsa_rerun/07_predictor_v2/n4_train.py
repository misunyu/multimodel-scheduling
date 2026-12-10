#!/usr/bin/env python3
"""N4 (instruction v5 8절): training tables, training, repeat check, aux trainings, and the
all-candidate prediction table. Rules written before any N4 result was read.

Table (per platform; rc_cfg and rc_arr differ only in y2):
  one row per collection run_id of design_v2.json with a valid attempt (anchors excluded);
  row -> train_v2.window_of / infps_map_of -> featurize_window (475a208) via the adapter.
  y2 = y2_cfg (rc_cfg) or y2_arr (rc_arr). y3 column = labels_v2 "y3" (y3_measured, 0
  without calls; July way), y3_valid from the label (masked from y3 training by the code).
  A target in state 측정 부족 must be left out of that target's training; the 475a208 code
  has no per-target mask other than y3_valid, so the script stops if any such label exists.
  Groups (platform, workload, f) with < 2 labelled placements are dropped and listed.
Training: train_v2.train (git archive 475a208, ROOT line only, adapter, OMP_NUM_THREADS=4)
  into train/<name>/b_475a208; copied to models/<name>/ (full + fold boosters, features,
  coverage, metrics.json, _oof.csv) with SHA256SUMS and the xgboost version.
Repeat: rc_cfg and rc_arr are trained a second time (train/<name>_repeat); booster sha256
  compared file by file and written to models/repeat_check.json.
Aux (criteria 8.1):
  aux_setcv   : the same table (rc_arr) with ac.group_keys -> models only (outer folds and
                the inner CV groups), patched in the driver; nothing else changes.
  aux_leave_* : rc_arr table without every row whose model set equals a condition's set.
                Q1.3 GPU and Q1.3 NPU share one set, Q3 and Q5 share one set, so three
                tables: aux_leave_Q1.3, aux_leave_Q3_Q5, aux_leave_Q4 (each serves its
                conditions).
  aux_no_load_short: only if some run has load_short (none -> not trained, written).
pred/pred_all_<name>.csv for rc_cfg, rc_arr, aux_setcv: every 2^n candidate of every group
  (N0 9: the deployment code excludes none), DeployPredictor.predict_best_combination with
  the fold model of the fold that held the group out (fold from that training's _oof.csv),
  alpha 0.3, beta 1.0. rank_S = order of pred_score as the ranking code sorts it (1 = top).
  rank_miss (criteria 8.2): repeat -- among the remaining candidates take those with
  pred y2 <= (min remaining pred y2) + 0.01, pick the largest pred_score (then placement
  code) -- until none remain. outcome = 만족 / 미충족 / 판정 불가 (stop_confirmed) /
  배치 불가 / 미완료 from tables/labels.csv. Check: for measured rows, |pred - _oof| <= 1e-9
  per target where the _oof row has a held-out prediction (y3: y3_valid rows); any miss
  -> stop.
"""
import csv, glob, hashlib, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import train_v2 as T

P = lambda *a: os.path.join(HERE, *a)
SETCV_PATCH = """
def _gk(M, with_platform=False):
    import pandas as pd
    return pd.Series(list(M["models"]), index=M.index)
ac.group_keys = _gk
tg.ac.group_keys = _gk
"""
LEAVE = {"aux_leave_Q1.3": (["Q1.3 GPU", "Q1.3 NPU"], ["mobilenet_v2", "resnet50", "yolo11s"]),
         "aux_leave_Q3_Q5": (["Q3", "Q5"], ["llama1b", "mobilenet_v2", "resnet50", "yolo11s"]),
         "aux_leave_Q4": (["Q4"], ["resnet50", "yolo11l", "yolo11m", "yolo11x"])}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def mset(r):
    return sorted(r["vision"] + (["llama1b"] if r["has_llm"] else []))


def build_rows():
    d2 = json.load(open(P("design", "design_v2.json")))
    full = json.load(open(P("tables", "labels_full.json")))
    lab = {r["run_id"]: r for r in csv.DictReader(open(P("tables", "labels.csv")))}
    tables, dropped, short = {}, {}, []
    for kind, y2k in (("rc_cfg", "y2_cfg"), ("rc_arr", "y2_arr")):
        rows = {"gpu": [], "npu": []}
        for r in d2["collection"]:
            if r["kind"] == "anchor" or r["run_id"] not in full:
                continue
            L = full[r["run_id"]]
            for t in ("y1", y2k):
                if L[f"{t}_state"] == "측정 부족":
                    short.append((r["run_id"], t))
            rows[r["platform"]].append({
                "run_id": r["run_id"], "vision": r["vision"], "placement": r["placement"],
                "has_llm": r["has_llm"], "rate": r["rate"], "workload": r["workload"], "f": r["f"],
                "W": L["W"], "y2": L[y2k], "y3": L["y3"], "y3_valid": L["y3_valid"],
                "load_short": lab[r["run_id"]]["load_short"] == "True",
                "done_inc": {v: vv["done_inc"] for v, vv in L["views"].items()}})
        dk = {}
        for pl in rows:
            cnt = {}
            for x in rows[pl]:
                cnt[(x["workload"], x["f"])] = cnt.get((x["workload"], x["f"]), 0) + 1
            dk[pl] = [list(k) for k, n in cnt.items() if n < 2]
            rows[pl] = [x for x in rows[pl] if cnt[(x["workload"], x["f"])] >= 2]
        tables[kind], dropped[kind] = rows, dk
    if short:
        raise SystemExit(f"측정 부족 labels present, per-target masking not available: {short[:10]}")
    return tables, dropped


def run_training(name, rows, patch=""):
    dst = P("train", name)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    root = T.train(dst, rows, patch=patch)
    out = P("models", name)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    files = sorted(glob.glob(os.path.join(root, "xgboost_model/artifacts/gkf_cpu_*"))) + \
        sorted(glob.glob(os.path.join(root, "xgboost_model/full_collection_540/analysis/groupkfold_*")))
    for f in files:
        shutil.copy2(f, out)
    xv = subprocess.check_output([os.path.join(PROJECT, ".venv/bin/python3"), "-c",
                                  "import xgboost; print(xgboost.__version__)"], text=True).strip()
    with open(os.path.join(out, "SHA256SUMS"), "w") as fh:
        for f in sorted(os.listdir(out)):
            if f != "SHA256SUMS":
                fh.write(f"{sha(os.path.join(out, f))}  {f}\n")
    json.dump({"xgboost": xv, "train_dir": os.path.relpath(dst, HERE), "archive_root": os.path.relpath(root, HERE),
               "n_rows": {pl: len(v) for pl, v in rows.items()}, "patch": patch.strip() or None},
              open(os.path.join(out, "train_info.json"), "w"), indent=1)
    return root


def rank_miss(df):
    rem = df.copy()
    order = []
    while len(rem):
        lim = rem["pred_deadline_miss_rate"].min() + 0.01
        c = rem[rem["pred_deadline_miss_rate"] <= lim].sort_values(
            ["pred_score", "placement_code"], ascending=[False, True])
        order.append(c.index[0])
        rem = rem.drop(c.index[0])
    return {ix: i + 1 for i, ix in enumerate(order)}


def pred_all(name, root, tables_kind):
    import pandas as pd
    d2 = json.load(open(P("design", "design_v2.json")))
    lab = {(r["platform"], r["workload"], float(r["f"]), r["placement_code"]): r
           for r in csv.DictReader(open(P("tables", "labels.csv")))}
    code_of = {rr["run_id"]: rr["placement_code"] for rr in d2["collection"]}
    groups = {}
    for r in d2["collection"]:
        if r["kind"] != "anchor":
            groups.setdefault((r["platform"], r["workload"], r["f"]), r)
    an = os.path.join(root, "xgboost_model/full_collection_540/analysis")
    outdir = P("pred")
    os.makedirs(outdir, exist_ok=True)
    rows, checks, bad = [], [], []
    for pl in ("npu", "gpu"):
        oof = pd.read_csv(os.path.join(an, f"groupkfold_{pl}_oof.csv"), comment="#")
        for (p2, wl, f), r in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2])):
            if p2 != pl:
                continue
            g = oof[(oof["workload"] == wl) & (oof["rate_factor"] == f)]
            if len(g):
                fold = int(g["fold"].iloc[0])
                assert g["fold"].nunique() == 1
                prefix = T.bundle_prefix(root, pl, fold, P("train", name, "prefix"))
                used = f"fold{fold}"
            else:
                prefix = T.bundle_prefix(root, pl, None, P("train", name, "prefix"))
                used = "full (group not in any training)"
            df = T.predict_group(prefix, r["vision"], r["has_llm"], pl, r["rate"]).reset_index(drop=True)
            df["rank_S"] = range(1, len(df) + 1)
            rm = rank_miss(df)
            df["rank_miss"] = [rm[i] for i in df.index]
            ws = r["vision"] + (["llama1b"] if r["has_llm"] else [])
            for _, x in df.iterrows():
                code = x["placement_code"]
                L = lab.get((pl, wl, float(f), code))
                if L is None:
                    outcome, stop = "후보 (run 없음)", ""
                elif L["completion"] != "완료":
                    outcome, stop = L["completion"], ""
                else:
                    outcome, stop = L["slo_verdict"], L["stop_confirmed"]
                rows.append({"platform": pl, "workload": wl, "f": f, "group": f"{pl}|{wl}|{f}",
                             "placement_code": code,
                             "accel_set": ",".join(sorted(m for m, c in zip(ws, code) if c != "c")),
                             "pred_y1": x["pred_norm_throughput"], "pred_y2": x["pred_deadline_miss_rate"],
                             "pred_y3": x["pred_norm_tokens"], "has_generative": x["has_generative"],
                             "pred_S": x["pred_score"], "rank_S": x["rank_S"], "rank_miss": x["rank_miss"],
                             "model_used": used, "outcome": outcome, "stop_confirmed": stop,
                             "run_id": L["run_id"] if L else ""})
            for _, o in g.iterrows():
                code = code_of[o["combination"]]
                x = df[df["placement_code"] == code].iloc[0]
                for t, col in (("y1", "pred_norm_throughput"), ("y2", "pred_deadline_miss_rate"),
                               ("y3", "pred_norm_tokens")):
                    if t == "y3" and not bool(o["y3_valid"]):
                        continue
                    if pd.isna(o[f"{t}_pred"]):
                        continue
                    diff = abs(float(x[col]) - float(o[f"{t}_pred"]))
                    checks.append(diff)
                    if diff > 1e-9:
                        bad.append((o["combination"], t, diff))
    with open(os.path.join(outdir, f"pred_all_{name}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    res = {"name": name, "rows": len(rows), "groups": len({r["group"] for r in rows}), "n_checked": len(checks),
           "max_abs_diff": max(checks) if checks else None, "n_bad": len(bad), "bad": bad[:20],
           "excluded_placements": "none (N0 9: enumerate_placements applies no constraint)"}
    json.dump(res, open(os.path.join(outdir, f"pred_check_{name}.json"), "w"), indent=1)
    if bad:
        raise SystemExit(f"pred vs _oof mismatch ({name}): {bad[:5]}")
    return res


def main():
    os.makedirs(P("models"), exist_ok=True)
    tables, dropped = build_rows()
    # CV groups holding two evaluation groups (same platform, models, f)
    shared = []
    for pl in ("npu", "gpu"):
        seen = {}
        for x in tables["rc_arr"][pl]:
            seen.setdefault((tuple(mset(x)), x["f"]), set()).add(x["workload"])
        shared += [[pl, list(k[0]), k[1], sorted(v)] for k, v in seen.items() if len(v) > 1]
    summary = {"dropped_groups": dropped, "cv_groups_with_two_eval_groups": shared,
               "n_rows": {k: {pl: len(v) for pl, v in t.items()} for k, t in tables.items()}}
    roots = {}
    for name in ("rc_cfg", "rc_arr"):
        roots[name] = run_training(name, tables[name])
    rep = {}
    for name in ("rc_cfg", "rc_arr"):
        r2 = P("train", name + "_repeat")
        if os.path.isdir(r2):
            shutil.rmtree(r2)
        os.makedirs(r2)
        root2 = T.train(r2, tables[name])
        a = sorted(glob.glob(os.path.join(roots[name], "xgboost_model/artifacts/gkf_cpu_*.json")))
        same, diff = 0, []
        for f in a:
            g = os.path.join(root2, "xgboost_model/artifacts", os.path.basename(f))
            if os.path.isfile(g) and sha(f) == sha(g):
                same += 1
            else:
                diff.append(os.path.basename(f))
        rep[name] = {"n_files": len(a), "same_sha256": same, "different": diff}
    json.dump(rep, open(P("models", "repeat_check.json"), "w"), indent=1)
    summary["repeat_check"] = rep
    roots["aux_setcv"] = run_training("aux_setcv", tables["rc_arr"], patch=SETCV_PATCH)
    for name, (conds, ms) in LEAVE.items():
        rows = {pl: [x for x in v if mset(x) != ms] for pl, v in tables["rc_arr"].items()}
        summary.setdefault("leave", {})[name] = {"conditions": conds, "model_set": ms,
                                                 "rows_removed": {pl: len(tables["rc_arr"][pl]) - len(rows[pl])
                                                                  for pl in rows}}
        run_training(name, rows)
    ls = [x["run_id"] for v in tables["rc_arr"].values() for x in v if x["load_short"]]
    summary["aux_no_load_short"] = "not trained: no load_short run" if not ls else ls
    if ls:
        run_training("aux_no_load_short", {pl: [x for x in v if not x["load_short"]]
                                           for pl, v in tables["rc_arr"].items()})
    summary["pred_check"] = {}
    for name in ("rc_cfg", "rc_arr", "aux_setcv"):
        summary["pred_check"][name] = pred_all(name, roots[name], tables["rc_arr"])
    json.dump(summary, open(P("models", "n4_summary.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
