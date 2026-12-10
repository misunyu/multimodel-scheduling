#!/usr/bin/env python3
"""JSA rerun 2.1 -- read-only model checks. Writes only into this directory.

1. Rate-feature split counts of deploy_* (fsrr, deployed) vs gkf_* (mobilint, full-fit).
2. Rate-column value distribution in the 540-window training data, built two ways:
   (a) the legacy build path (schedule hint lookup; what deploy_* were trained on),
   (b) the gkf path (infps from the collection YAML; analysis_common.load_dataset).
3. Feature list of gkf_* vs the featurizer used by deploy_predictor_logic.py.
"""
import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FSRR = HERE.parents[1]
MOB = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")
sys.path.insert(0, str(FSRR))

import numpy as np
import xgboost as xgb

RATE_KEYS = ("infps", "load_factor")


def is_rate(f):
    return any(k in f for k in RATE_KEYS)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def split_table():
    rows = []
    for plat in ("cpu_gpu", "cpu_npu"):
        for y in ("y1", "y2", "y3"):
            for kind, path in (("deploy", FSRR / f"xgboost_model/artifacts/{plat}/deploy_{plat}_{y}.json"),
                               ("gkf", MOB / f"xgboost_model/artifacts/gkf_{plat}_{y}.json")):
                b = xgb.Booster(); b.load_model(str(path))
                sc = b.get_score(importance_type="weight")
                rows.append({"platform": plat, "target": y, "model": kind,
                             "path": str(path), "sha256": sha(path),
                             "splits_total": int(sum(sc.values())),
                             "rate_splits": int(sum(v for k, v in sc.items() if is_rate(k))),
                             "rate_splits_by_feature": {k: int(v) for k, v in sc.items() if is_rate(k)}})
    return rows


def data_distribution():
    # (a) legacy path: featurize_window with the infps map that build_dataset would build
    # from the window's schedule hint. The 540 windows carry no hint (checked below), so
    # build_dataset passes infps_map=None -> featurize_window uses infps=0.
    # (b) gkf path: analysis_common.load_dataset(with_infps=True).
    sys.path.insert(0, str(MOB / "xgboost_model/full_collection_540/scripts"))
    import analysis_common as ac  # mobilint; read-only use
    out = {}
    for plat in ("gpu", "npu"):
        wins = ac.load_windows(plat)
        hint = sum(1 for w in wins if (w.get("schedule file") or w.get("schedule_file") or w.get("schedule")))
        res = {"n_windows": len(wins), "windows_with_schedule_hint": hint}
        for label, with_infps in (("legacy_build_path", False), ("gkf_path", True)):
            X, _, M = ac.load_dataset(plat, with_infps=with_infps)
            cols = [c for c in X.columns if is_rate(c)]
            d = {}
            for c in cols:
                v = X[c].values.astype(float)
                d[c] = {"n_nonzero": int((v != 0).sum()), "min": float(v.min()),
                        "max": float(v.max()), "n_unique": int(len(np.unique(v)))}
            res[label] = d
            if with_infps:
                res["rate_factors"] = sorted({float(r) for r in M["rate_factor"].dropna()})
        out[plat] = res
    return out


def feature_match():
    from xgboost_model.deploy_selector_xgb_suite import load_static_profiles, featurize_from_combo
    S = load_static_profiles(FSRR / "xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json")
    combo = {"view1": {"display": "view1", "execution": "gpu", "model": "yolo11s", "infps": 80},
             "view5": {"display": "view5", "execution": "cpu", "model": "llama1b", "infps": 2}}
    produced = list(featurize_from_combo(S, combo).columns)
    res = {}
    for plat in ("cpu_gpu", "cpu_npu"):
        trained = json.load(open(MOB / f"xgboost_model/artifacts/gkf_{plat}_features.json"))
        res[plat] = {"n_trained": len(trained), "n_produced": len(produced),
                     "missing": [c for c in trained if c not in produced],
                     "extra": [c for c in produced if c not in trained],
                     "same_order": trained == produced,
                     "features_sha256": sha(MOB / f"xgboost_model/artifacts/gkf_{plat}_features.json"),
                     "deploy_features_sha256": sha(FSRR / f"xgboost_model/artifacts/{plat}/deploy_{plat}_features.json")}
        # booster's own feature names
        b = xgb.Booster(); b.load_model(str(MOB / f"xgboost_model/artifacts/gkf_{plat}_y1.json"))
        res[plat]["booster_feature_names_eq_trained"] = (list(b.feature_names or []) == trained)
    return res


if __name__ == "__main__":
    out = {"splits": split_table(), "data": data_distribution(), "feature_match": feature_match()}
    json.dump(out, open(HERE / "check_models.json", "w"), indent=2)
    for r in out["splits"]:
        print(f"{r['platform']} {r['target']} {r['model']:6} rate_splits={r['rate_splits']}/{r['splits_total']}")
    for plat, d in out["data"].items():
        print(plat, "hint", d["windows_with_schedule_hint"], "/", d["n_windows"])
        for lab in ("legacy_build_path", "gkf_path"):
            print(" ", lab, {c: v["n_nonzero"] for c, v in d[lab].items()})
    print(json.dumps(out["feature_match"], indent=1))
