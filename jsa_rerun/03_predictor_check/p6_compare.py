#!/usr/bin/env python3
"""JSA A2 / P6 -- compare the scratch refit (scratch/b_475a208/xgboost_model/artifacts/
gkf_cpu_*) with the shipped gkf_cpu_* boosters (repo B, read-only).

Input 1: all training rows (540 per platform), featurized by the training code itself.
Input 2: the inputs of the 88 rankings in jsa_rerun/01_rankings_gkf/out/ (scenario,
platform, rate condition, beta), scored through the same DeployPredictor path that
regen_rankings_gkf.py used. predictions.csv writes are blocked (regen module's guard)
and its hash is checked before/after. Nothing is written except p6_results.json.
The refit is used for this comparison only.
"""
import copy, hashlib, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FSRR = HERE.parents[1]
MOB = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")
SCR = HERE / "scratch" / "b_475a208"
sys.path.insert(0, str(SCR / "xgboost_model/full_collection_540/scripts"))
import analysis_common as ac  # scratch copy

sys.path.insert(0, str(FSRR / "jsa_rerun/01_rankings_gkf"))
import regen_rankings_gkf as rg  # patches DataFrame.to_csv for <repo>/predictions.csv
gr = rg.gr
from deploy_predictor_logic import DeployPredictor
import xgboost as xgb

PFX = {"gkf": {"cpu-gpu": str(MOB / "xgboost_model/artifacts/gkf_cpu_gpu"),
               "cpu-npu": str(MOB / "xgboost_model/artifacts/gkf_cpu_npu")},
       "refit": {"cpu-gpu": str(SCR / "xgboost_model/artifacts/gkf_cpu_gpu"),
                 "cpu-npu": str(SCR / "xgboost_model/artifacts/gkf_cpu_npu")}}
OUT = {"xgboost_version_runtime": xgb.__version__}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# version recorded in the model files
OUT["xgboost_version_in_files"] = {}
for kind in PFX:
    for pl, pfx in PFX[kind].items():
        for t in ("y1", "y2", "y3"):
            OUT["xgboost_version_in_files"][f"{kind}|{pl}|{t}"] = json.load(open(f"{pfx}_{t}.json")).get("version")
OUT["file_sha256_equal"] = {f"{pl}|{s}": sha(PFX["gkf"][pl] + s) == sha(PFX["refit"][pl] + s)
                            for pl in ("cpu-gpu", "cpu-npu")
                            for s in ("_y1.json", "_y2.json", "_y3.json", "_features.json", "_coverage.json")}

# ---------------- input 1: training rows
tr = {}
for pl, key in (("gpu", "cpu-gpu"), ("npu", "cpu-npu")):
    X, Y, M = ac.load_dataset(pl)
    preds = {}
    for kind in PFX:
        preds[kind] = {t: ac.predict_booster(ac.load_booster(Path(f"{PFX[kind][key]}_{t}.json")), X.values, clip=False)
                       for t in ("y1", "y2", "y3")}
    d = {t: float(np.max(np.abs(preds["gkf"][t] - preds["refit"][t]))) for t in ("y1", "y2", "y3")}
    s = {}
    for kind in PFX:
        p = {t: np.clip(preds[kind][t], 0, 1) for t in preds[kind]}
        s[kind] = ac.scores_from(p["y1"], p["y2"], p["y3"], M["has_gen"])
    d["score"] = float(np.max(np.abs(s["gkf"] - s["refit"])))
    groups = ac.group_keys(M).astype(str).values
    changed = 0
    for g in sorted(set(groups)):
        idx = np.where(groups == g)[0]
        if list(np.argsort(-s["gkf"][idx], kind="stable")) != list(np.argsort(-s["refit"][idx], kind="stable")):
            changed += 1
    d["n_rows"] = int(len(X)); d["n_groups"] = int(len(set(groups))); d["groups_with_rank_change"] = changed
    tr[pl] = d
OUT["training_rows"] = tr

# ---------------- input 2: the 88 rankings' inputs
idx = json.load(open(FSRR / "jsa_rerun/01_rankings_gkf/out/index.json"))
h0 = sha(FSRR / "predictions.csv")
dp = DeployPredictor(log_callback=lambda m: None)
res = []
for e in idx:
    if not e.get("file"):
        continue
    sc, pl, cond, beta = e["scenario"], e["platform"], e["cond"], e["beta"]
    stored = json.load(open(FSRR / "jsa_rerun/01_rankings_gkf/out" / e["file"]))
    ws = copy.deepcopy(gr.SCENARIOS[sc]["ws"])
    rates = stored["_jsa_rerun"]["rates_used"]
    for w in ws:
        w["infps"] = rates[w["model"]]
    combos = gr.enumerate_placements(ws, pl)
    out = {}
    for kind in PFX:
        _, df = dp.predict_best_combination(schedule_data=combos, model_input_path=PFX[kind][pl],
                                            alpha=gr.CANONICAL_ALPHA, beta=beta)
        df = df.sort_values("pred_score", ascending=False).reset_index(drop=True)
        out[kind] = df
    a = out["gkf"].set_index("combination")["pred_score"]
    b = out["refit"].set_index("combination")["pred_score"]
    maxdiff = float(np.max(np.abs(a - b.reindex(a.index))))
    same_order = list(out["gkf"]["combination"]) == list(out["refit"]["combination"])
    # sanity: the gkf recomputation reproduces the stored ranking when the stored one is gkf
    sanity = None
    if e["model"] == "gkf":
        mine = [round(float(x), 6) for x in out["gkf"]["pred_score"]]
        sanity = mine == [r["pred_score"] for r in stored["ranking"]]
    res.append({"file": e["file"], "model_in_file": e["model"], "n_candidates": int(len(a)),
                "max_score_diff": maxdiff, "same_order": same_order, "gkf_reproduces_stored": sanity})
h1 = sha(FSRR / "predictions.csv")
OUT["rankings"] = {"n": len(res), "max_score_diff": max(r["max_score_diff"] for r in res),
                   "n_order_changed": sum(1 for r in res if not r["same_order"]),
                   "gkf_sanity_checked": sum(1 for r in res if r["gkf_reproduces_stored"] is not None),
                   "gkf_sanity_ok": sum(1 for r in res if r["gkf_reproduces_stored"]),
                   "predictions_csv_unchanged": h0 == h1, "rows": res}
(HERE / "p6_results.json").write_text(json.dumps(OUT, indent=1))
print(json.dumps({k: v for k, v in OUT.items() if k != "rankings"}, indent=1))
print({k: v for k, v in OUT["rankings"].items() if k != "rows"})
