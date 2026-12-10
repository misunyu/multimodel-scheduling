#!/usr/bin/env python3
"""Training of rc_cfg / rc_arr with the unchanged 475a208 code, and candidate prediction
through the ranking code (instruction v5 8절; pilot item 8 smoke).

Code: `git archive 475a208` of repo B (read only) into <dst>/b_475a208/ (train_groupkfold.py,
analysis_common.py, the suite, model_registry.py, the static profile, the canonical
feature file). The only edited line is analysis_common.ROOT (-> the archive), as in P6; the
diff is written to <dst>/code_diff.txt. Feature list, hyperparameters, seed, folds, group,
normalisation and score formula are untouched. OMP_NUM_THREADS=4.

Input adapter (8절: "load_dataset() 이 새 형식을 읽지 못하면 같은 표를 메모리에 만드는
adapter"): analysis_common.load_dataset(platform, with_infps) is replaced in memory by a
function that builds the same (X, Y_raw, M) from the label table. Each label row becomes a
window in the July shape and goes through the suite's featurize_window():
  models   = one entry per vision view {model, execution, throughput_fps = done_inc / W}
             and, with an LLM, {llama1b, execution, tokens_per_s = y3}
  derived  = {deadline_miss_rate: y2_cfg (rc_cfg) or y2_arr (rc_arr)}
  infps    = {(model, device): rate} from the run's schedule (llama1b: 2), as the collection
             yaml map of load_dataset; with_infps=False -> no map (the legacy variant
             train_groupkfold.main also runs)
  workload = workload id, rate_factor = f, combination = run_id.
M["y3_valid"] is overwritten with the label's y3_valid (criteria v7 2절 definition); M gets
accel_set, has_gen, platform as load_dataset does. Rows without labels (배치 불가, 미완료)
are not in the table; groups with < 2 labelled placements are dropped (listed).

Candidate prediction (8절 "모든 후보의 예측"): DeployPredictor.predict_best_combination()
(repo A ranking code) over every 2^n placement of the group, with the fold model of the
fold the group was held out from (symlinked as a <prefix>_{y1,y2,y3}.json bundle) or the
full model; the predictor's predictions.csv side-effect write is blocked as in
01_rankings_gkf/regen_rankings_gkf.py. alpha 0.3, beta 1.0.

usage: train_v2.py --smoke   (pilot item 8; reads pilot/pilot_analysis.json for o, E)
"""
import argparse, copy, hashlib, io, itertools, json, os, shutil, subprocess, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
MOB = "/home/msyu/PycharmProjects/multimodel-scheduling-mobilint"
COMMIT = "475a208"
FILES = ["model_registry.py", "xgboost_model/deploy_selector_xgb_suite.py",
         "xgboost_model/artifacts/deploy_cpu_gpu_features.json",
         "xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json",
         "xgboost_model/full_collection_540/scripts/analysis_common.py",
         "xgboost_model/full_collection_540/scripts/train_groupkfold.py"]
ACC = {"gpu": "gpu", "npu": "npu"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def archive_code(dst):
    """git archive 475a208 <FILES> -> dst/b_475a208; edit only the ROOT line."""
    root = os.path.join(dst, "b_475a208")
    if os.path.isdir(root):
        shutil.rmtree(root)
    os.makedirs(root)
    tar = subprocess.check_output(["git", "-C", MOB, "archive", COMMIT] + FILES)
    tarfile.open(fileobj=io.BytesIO(tar)).extractall(root)
    ac = os.path.join(root, "xgboost_model/full_collection_540/scripts/analysis_common.py")
    src = open(ac).read()
    old = 'ROOT = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")'
    assert src.count(old) == 1
    open(ac, "w").write(src.replace(old, f'ROOT = Path("{root}")'))
    diff = subprocess.run(["git", "diff", "--no-index", "--",
                           "/dev/stdin", ac], input=subprocess.check_output(
        ["git", "-C", MOB, "show", f"{COMMIT}:xgboost_model/full_collection_540/scripts/analysis_common.py"]),
        capture_output=True).stdout.decode()
    open(os.path.join(dst, "code_diff.txt"), "w").write(diff)
    return root


def window_of(row):
    """Label row (dict) -> July-shaped window for featurize_window."""
    models = {}
    for i, m in enumerate(row["vision"], 1):
        models[f"view{i}"] = {"model": m, "execution": row["placement"][m],
                              "throughput_fps": row["done_inc"][f"view{i}"] / row["W"]}
    if row["has_llm"]:
        models["bg1"] = {"model": "llama1b", "execution": row["placement"]["llama1b"],
                         "tokens_per_s": row["y3"]}
    return {"models": models, "derived": {"deadline_miss_rate": row["y2"]},
            "workload": row["workload"], "rate_factor": row["f"], "combination": row["run_id"]}


def infps_map_of(row):
    m = {(v, row["placement"][v]): float(row["rate"]) for v in row["vision"]}
    if row["has_llm"]:
        m[("llama1b", row["placement"]["llama1b"])] = 2.0
    return m


def make_loader(ac, rows_by_platform):
    import numpy as np
    import pandas as pd

    def load_dataset(platform, with_infps=True):
        S = ac.load_static_profiles(ac.STATIC_JSON)
        Xr, Yr, Mr = [], [], []
        for row in rows_by_platform[platform]:
            w = window_of(row)
            X, (y1, y2, y3), meta = ac.featurize_window(w, S, infps_map=infps_map_of(row) if with_infps else None)
            if not np.isfinite(y2):
                y2 = 0.0
            Xr.append(X)
            Yr.append({"y1_total_throughput_fps": y1, "y2_deadline_miss_rate": y2, "y3_total_tokens_per_s": y3})
            meta["y3_valid"] = bool(row["y3_valid"])
            meta["accel_set"] = tuple(sorted(m for m, d in row["placement"].items() if d in ("gpu", "npu")))
            meta["has_gen"] = any(mm in ac.GEN_MODELS for mm in meta["models"].split(","))
            meta["platform"] = platform
            Mr.append(meta)
        X = pd.DataFrame(Xr).reindex(columns=ac.FEATURE_ORDER).fillna(0.0)
        return X, pd.DataFrame(Yr), pd.DataFrame(Mr)
    return load_dataset


def train(dst, rows_by_platform, patch=""):
    """Run train_groupkfold.main() on the adapter. Returns the archive root.
    patch: extra driver code run just before tg.main() (aux trainings only, e.g. the
    model-set CV group of criteria 8.1); empty for rc_cfg / rc_arr."""
    root = archive_code(dst)
    scripts = os.path.join(root, "xgboost_model/full_collection_540/scripts")
    os.makedirs(os.path.join(root, "xgboost_model/full_collection_540/analysis"), exist_ok=True)
    os.makedirs(os.path.join(root, "xgboost_model/artifacts"), exist_ok=True)
    json.dump(rows_by_platform, open(os.path.join(dst, "train_rows.json"), "w"), default=str)
    code = f"""
import json, sys
sys.path.insert(0, {scripts!r})
sys.path.insert(0, {HERE!r})
import analysis_common as ac, train_groupkfold as tg, train_v2
rows = json.load(open({os.path.join(dst, 'train_rows.json')!r}))
ac.load_dataset = train_v2.make_loader(ac, rows)
tg.ac.load_dataset = ac.load_dataset
# no finite per-group rho (e.g. < 2 y3 rows per group) gives None, which main()'s print
# format cannot take; None -> nan, both mean "not defined" (fix added 2026-12-09 at the smoke)
_rp = tg.run_platform
def _run_platform(*a, **k):
    res, oof, chosen = _rp(*a, **k)
    for t in res["targets"].values():
        for kk in ("oof_spearman_pooled", "group_spearman_mean"):
            if t.get(kk) is None:
                t[kk] = float("nan")
    return res, oof, chosen
tg.run_platform = _run_platform
{patch}
tg.main()
"""
    env = dict(os.environ, OMP_NUM_THREADS="4")
    p = subprocess.run([os.path.join(PROJECT, ".venv/bin/python3"), "-c", code], cwd=root, env=env,
                       capture_output=True, text=True)
    open(os.path.join(dst, "train_log.txt"), "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"training failed rc={p.returncode}: {p.stderr[-1500:]}")
    return root


def _guard_predictions_csv():
    sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "01_rankings_gkf"))
    import regen_rankings_gkf  # noqa: F401  (patches DataFrame.to_csv for <repo>/predictions.csv)


def bundle_prefix(root, platform, fold, outdir):
    """Symlink the fold (or full: fold=None) boosters as <outdir>/rc_<pl>[_fold<k>]_{y1,y2,y3,features}.json."""
    art = os.path.join(root, "xgboost_model/artifacts")
    name = f"rc_{platform}" + ("" if fold is None else f"_fold{fold}")
    os.makedirs(outdir, exist_ok=True)
    for t in ("y1", "y2", "y3"):
        src = os.path.join(art, f"gkf_cpu_{platform}_{t}" + ("" if fold is None else f"_fold{fold}") + ".json")
        dst = os.path.join(outdir, f"{name}_{t}.json")
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    fdst = os.path.join(outdir, f"{name}_features.json")
    if os.path.lexists(fdst):
        os.remove(fdst)
    os.symlink(os.path.join(art, f"gkf_cpu_{platform}_features.json"), fdst)
    return os.path.join(outdir, name)


def candidates(vision, has_llm, platform, rate):
    ws = list(vision) + (["llama1b"] if has_llm else [])
    combos, codes = {}, {}
    for i, assign in enumerate(itertools.product(["cpu", platform], repeat=len(ws))):
        blob = {}
        for j, (m, d) in enumerate(zip(ws, assign), 1):
            disp = f"view{j}" if m != "llama1b" else "bg1"
            blob[disp] = {"display": disp, "execution": d, "model": m,
                          "infps": (2 if m == "llama1b" else rate), "slo_ms": 15}
        name = f"combination_{i:04d}"
        combos[name] = blob
        codes[name] = "".join(a[0] for a in assign)
    return combos, codes


def predict_group(prefix, vision, has_llm, platform, rate):
    _guard_predictions_csv()
    sys.path.insert(0, PROJECT)
    from deploy_predictor_logic import DeployPredictor
    combos, codes = candidates(vision, has_llm, platform, rate)
    dp = DeployPredictor(log_callback=lambda m: None)
    _, df = dp.predict_best_combination(schedule_data=combos, model_input_path=prefix, alpha=0.3, beta=1.0)
    df["placement_code"] = df["combination"].map(codes)
    return df


def smoke():
    import pandas as pd
    sys.path.insert(0, HERE)
    import labels_v2 as LB
    out = os.path.join(HERE, "pilot", "train_smoke")
    os.makedirs(out, exist_ok=True)
    pa = json.load(open(os.path.join(HERE, "pilot", "pilot_analysis.json")))
    o, E = pa["R4"]["o"], pa["R3"]["E_100"]
    d = json.load(open(os.path.join(HERE, "design", "design.json")))
    runs = {r["run_id"]: r for r in d["pilot"]}
    state = [json.loads(l) for l in open(os.path.join(HERE, "pilot", "pilot_state.jsonl")) if '"run_id"' in l]
    valid = {x["run_id"]: x for x in state if x.get("run_status") == "완료"}
    res = {"o": o, "E": E}
    tables = {}
    for kind, y2k in (("rc_cfg", "y2_cfg"), ("rc_arr", "y2_arr")):
        rows = {"gpu": [], "npu": []}
        for rid, x in valid.items():
            r = runs[rid]
            if r["length_s"] != 100 or r["kind"] == "anchor":
                continue
            lab = LB.compute(os.path.join(PROJECT, x["run_dir"]), r, o, E)
            if lab[y2k] is None or lab["y1"] is None:
                continue
            rows[r["platform"]].append({"run_id": rid, "vision": r["vision"], "placement": r["placement"],
                                        "has_llm": r["has_llm"], "rate": r["rate"], "workload": r["workload"],
                                        "f": r["f"], "W": lab["W"], "y2": lab[y2k], "y3": lab["y3"],
                                        "y3_valid": lab["y3_valid"],
                                        "done_inc": {v: vv["done_inc"] for v, vv in lab["views"].items()}})
        dropped = {}
        for pl in rows:
            cnt = {}
            for rw in rows[pl]:
                cnt[(rw["workload"], rw["f"])] = cnt.get((rw["workload"], rw["f"]), 0) + 1
            dropped[pl] = [list(k) for k, n in cnt.items() if n < 2]
            rows[pl] = [rw for rw in rows[pl] if cnt[(rw["workload"], rw["f"])] >= 2]
        tables[kind] = rows
        dst = os.path.join(out, kind)
        os.makedirs(dst, exist_ok=True)
        root = train(dst, rows)
        r_kind = {"dropped_groups": dropped, "targets": {}}
        an = os.path.join(root, "xgboost_model/full_collection_540/analysis")
        ok_all = True
        for pl in ("gpu", "npu"):
            oof = pd.read_csv(os.path.join(an, f"groupkfold_{pl}_oof.csv"), comment="#")
            cmp_rows = []
            for (wl, f), g in oof.groupby(["workload", "rate_factor"]):
                rw = next(x for x in rows[pl] if x["workload"] == wl and x["f"] == f)
                fold = int(g["fold"].iloc[0])
                prefix = bundle_prefix(root, pl, fold, os.path.join(dst, "prefix"))
                df = predict_group(prefix, rw["vision"], rw["has_llm"], pl, rw["rate"])
                for _, orow in g.iterrows():
                    code = runs[orow["combination"]]["placement_code"]
                    p = df[df["placement_code"] == code].iloc[0]
                    cmp_rows.append({"run": orow["combination"], "y1": abs(p["pred_norm_throughput"] - orow["y1_pred"]),
                                     "y2": abs(p["pred_deadline_miss_rate"] - orow["y2_pred"]),
                                     "y3": (abs(p["pred_norm_tokens"] - orow["y3_pred"]) if orow["y3_valid"] else None)})
                df.to_csv(os.path.join(dst, f"pred_{pl}_{wl}_f{f}.csv"), index=False)
            mx = {t: max((c[t] for c in cmp_rows if c[t] is not None), default=None) for t in ("y1", "y2", "y3")}
            n = {t: sum(1 for c in cmp_rows if c[t] is not None) for t in ("y1", "y2", "y3")}
            ok = all(v is None or v <= 1e-9 for v in mx.values()) and n["y1"] > 0
            ok_all = ok_all and ok
            r_kind["targets"][pl] = {"max_abs_diff": mx, "n_compared": n, "ok": ok}
        r_kind["ok"] = ok_all
        res[kind] = r_kind
    res["pass"] = all(res[k]["ok"] for k in ("rc_cfg", "rc_arr"))
    json.dump(res, open(os.path.join(out, "smoke_result.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        smoke()
