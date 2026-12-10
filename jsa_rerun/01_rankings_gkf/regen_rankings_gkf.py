#!/usr/bin/env python3
"""JSA rerun step 2 -- offline ranking recomputation with the gkf_* predictor.

Imports rankings/generate_rankings.py as a module and swaps only BUNDLE (and, for
condition B, the in-memory per-scenario rates). No repository file is modified:
  * outputs go to jsa_rerun/01_rankings_gkf/out/ only;
  * DeployPredictor.predict_best_combination writes <repo>/predictions.csv as a side
    effect -- that write is suppressed here and the file hash is checked before/after.

Matrix (2.3): model {deploy, gkf} x rate {A: representative, B: failure-phase offered}
x beta {1.0 canonical, 0.5 reference}; alpha = 0.3 always.
"""
import copy, hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FSRR = HERE.parents[1]
MOB = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")
OUT = HERE / "out"
sys.path.insert(0, str(FSRR))
sys.path.insert(0, str(FSRR / "rankings"))

import pandas as pd
import generate_rankings as gr  # rankings/generate_rankings.py (read-only import)

PRED_CSV = FSRR / "predictions.csv"
_orig_to_csv = pd.DataFrame.to_csv


def _guarded_to_csv(self, path_or_buf=None, *a, **k):
    # Block the predictor's side-effect write into the repository root.
    if path_or_buf is not None and os.path.abspath(str(path_or_buf)) == str(PRED_CSV):
        return None
    return _orig_to_csv(self, path_or_buf, *a, **k)


pd.DataFrame.to_csv = _guarded_to_csv

MODELS = {
    "deploy": {"cpu-gpu": str(FSRR / "xgboost_model/artifacts/cpu_gpu/deploy_cpu_gpu"),
               "cpu-npu": str(FSRR / "xgboost_model/artifacts/cpu_npu/deploy_cpu_npu")},
    "gkf":    {"cpu-gpu": str(MOB / "xgboost_model/artifacts/gkf_cpu_gpu"),
               "cpu-npu": str(MOB / "xgboost_model/artifacts/gkf_cpu_npu")},
}

# Condition B: offered rate the feeder was configured with in the FAILURE phase
# (combination_burst) of the 7/29 main rerun, read from each run's schedule_snapshot.yaml
# header/body (and docs/v39_conditions.md for Q5: 25/80, not 25/45). Vision = infps per
# view; generative = GEN_FPS req/s. None = no failure-phase schedule exists for that
# scenario in the 7/29 rerun -> condition B not computable.
COND_B = {
    "Q3Q6_paper_v3":    {"src": "runs/*_q3_*, *_q6_* schedule_snapshot.yaml (burst 80, generative 2)",
                         "rates": {"yolo11s": 80, "resnet50": 80, "mobilenet_v2": 80, "llama1b": 2}},
    "Q5_paper_v3":      {"src": "runs/*_q5_* schedule_snapshot.yaml (burst 80, generative 2); docs/v39_conditions.md:16-24",
                         "rates": {"yolo11s": 80, "resnet50": 80, "mobilenet_v2": 80, "llama1b": 2}},
    "Q4_heavy4":        {"src": "runs/*_q4_* schedule_snapshot.yaml (burst 90)",
                         "rates": {"yolo11x": 90, "yolo11l": 90, "yolo11m": 90, "resnet50": 90}},
    "Q4b_control_v3":   {"src": "runs/*_q4b_* schedule_snapshot.yaml (burst 45)",
                         "rates": {"yolo11s": 45, "resnet50": 45, "mobilenet_v2": 45}},
    "Q1_3_persist_v3":  {"src": "runs/*_q13gpuV2_*, *_q13npuV2_* schedule_snapshot.yaml (burst 45)",
                         "rates": {"yolo11s": 45, "resnet50": 45, "mobilenet_v2": 45}},
    "Q1_3_steady": None, "Q2_4b_load": None, "Q3_mispred_1gen": None,
    "Q3_mispred_2gen": None, "Q5_npu_1gen": None, "Q6_ablation_1gen": None,
}
# Supplementary B for the Q1.5 buffer sweep, which reuses the Q1_3_persist_v3 ranking
# at a different burst rate (scripts/generate_schedules.py: q15_buffer_gpu 41, _npu 31).
COND_B_EXTRA = {
    ("Q1_3_persist_v3", "cpu-gpu", "B_q15"): {"yolo11s": 41, "resnet50": 41, "mobilenet_v2": 41},
    ("Q1_3_persist_v3", "cpu-npu", "B_q15"): {"yolo11s": 31, "resnet50": 31, "mobilenet_v2": 31},
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run_one(scenario, platform, model_kind, cond, beta, rates=None):
    base = gr.SCENARIOS[scenario]
    saved_ws, saved_bundle = base["ws"], gr.BUNDLE[platform]
    try:
        gr.BUNDLE[platform] = MODELS[model_kind][platform]
        if rates is not None:
            ws = copy.deepcopy(saved_ws)
            for w in ws:
                w["infps"] = rates[w["model"]]
            base["ws"] = ws
        art = gr.generate(scenario, platform, gr.CANONICAL_ALPHA, beta)
    finally:
        base["ws"], gr.BUNDLE[platform] = saved_ws, saved_bundle
    # generate() hashes the deploy_* directory regardless of BUNDLE; overwrite with the
    # files that were actually used.
    prefix = MODELS[model_kind][platform]
    ps = art["_provenance"]["predictor_source"]
    ps["bundle_prefix"] = prefix
    ps["bundle_sha256"] = {os.path.basename(prefix) + s: sha(prefix + s)
                           for s in ("_y1.json", "_y2.json", "_y3.json", "_features.json", "_coverage.json")}
    art["_jsa_rerun"] = {"model": model_kind, "rate_condition": cond,
                         "rates_used": {w["model"]: w["infps"] for w in (base["ws"] if rates is None else
                                        [dict(w, infps=rates[w["model"]]) for w in base["ws"]])},
                         "cond_B_source": (COND_B.get(scenario) or {}).get("src") if cond.startswith("B") else None,
                         "alpha": gr.CANONICAL_ALPHA, "beta": beta}
    return art


def main():
    OUT.mkdir(exist_ok=True)
    h0 = sha(PRED_CSV)
    index = []
    for scenario, spec in gr.SCENARIOS.items():
        for platform in spec["platforms"]:
            conds = [("A", None)]
            if COND_B.get(scenario):
                conds.append(("B", COND_B[scenario]["rates"]))
            for (sc, pl, c), r in COND_B_EXTRA.items():
                if sc == scenario and pl == platform:
                    conds.append((c, r))
            for cond, rates in conds:
                for model_kind in ("deploy", "gkf"):
                    for beta in (1.0, 0.5):
                        art = run_one(scenario, platform, model_kind, cond, beta, rates)
                        name = f"ranking_{scenario}_{platform}__{model_kind}_{cond}_b{beta}.json"
                        json.dump(art, open(OUT / name, "w"), indent=2)
                        index.append({"file": name, "scenario": scenario, "platform": platform,
                                      "model": model_kind, "cond": cond, "beta": beta})
                        print(f"[{scenario}/{platform}] {model_kind} {cond} b={beta}: "
                              f"top1 score {art['ranking'][0]['pred_score']}")
            if not COND_B.get(scenario):
                index.append({"file": None, "scenario": scenario, "platform": platform,
                              "cond": "B", "note": "no failure-phase schedule in the 7/29 rerun"})
    json.dump(index, open(OUT / "index.json", "w"), indent=2)
    h1 = sha(PRED_CSV)
    print("predictions.csv unchanged:", h0 == h1, h1)
    if h0 != h1:
        raise SystemExit("predictions.csv changed -- abort")


if __name__ == "__main__":
    main()
