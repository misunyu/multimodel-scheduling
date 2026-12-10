#!/usr/bin/env python3
"""Pilot item 7: feature equality, training-table path vs ranking path, for every placement
of the five conditions (condition-B input). Written before it was run.

Ranking path: the inputs regen_rankings_gkf.run_one() gives the ranking code for condition B
-- rankings/generate_rankings.SCENARIOS[stem]["ws"] with the COND_B rates, enumerated by
generate_rankings.enumerate_placements() -- through the suite's featurize_from_combo() (repo A).
Training path: the same placement as a label row -> train_v2.window_of() / infps_map_of() ->
featurize_window() of the 475a208 code (git archive into pilot/feature_check/b_475a208).
Both reindexed to the 37-column FEATURE_ORDER. Pass: max |diff| <= 1e-9 and no placement
missing. -> pilot/feature_check.json
"""
import copy, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import train_v2 as T

STEM = {"Q1.3 GPU": ("Q1_3_persist_v3", "cpu-gpu"), "Q1.3 NPU": ("Q1_3_persist_v3", "cpu-npu"),
        "Q3": ("Q3Q6_paper_v3", "cpu-gpu"), "Q5": ("Q5_paper_v3", "cpu-npu"), "Q4": ("Q4_heavy4", "cpu-gpu")}


def main():
    dst = os.path.join(HERE, "pilot", "feature_check")
    os.makedirs(dst, exist_ok=True)
    root = T.archive_code(dst)
    sys.path.insert(0, os.path.join(root, "xgboost_model/full_collection_540/scripts"))
    import analysis_common as ac
    T._guard_predictions_csv()
    sys.path.insert(0, os.path.join(PROJECT, "rankings"))
    import generate_rankings as gr
    import regen_rankings_gkf as rg
    from xgboost_model.deploy_selector_xgb_suite import featurize_from_combo, load_static_profiles
    import pandas as pd
    S_rank = load_static_profiles(os.path.join(PROJECT, "xgboost_model/performance_data/sample_profiling_data/"
                                                        "sample_profiling_data.json"))
    S_tr = ac.load_static_profiles(ac.STATIC_JSON)
    conds = json.load(open(os.path.join(HERE, "design", "conditions.json")))
    out = {"per_condition": {}, "errors": []}
    mx = 0.0
    for name, (stem, plat) in STEM.items():
        ws = copy.deepcopy(gr.SCENARIOS[stem]["ws"])
        rates = rg.COND_B[stem]["rates"]
        for w in ws:
            w["infps"] = rates[w["model"]]
        combos = gr.enumerate_placements(ws, plat)
        c = conds[name]
        vision = [v["model"] for v in c["views"]]
        has_llm = bool(c["background"])
        acc = plat.split("-")[1]
        n, worst = 0, 0.0
        for cname, blob in combos.items():
            Xr = featurize_from_combo(S_rank, blob).reindex(columns=ac.FEATURE_ORDER)
            pl = {v["model"]: v["execution"] for v in blob.values()}
            row = {"vision": vision, "placement": pl, "has_llm": has_llm, "rate": c["views"][0]["rate_B"],
                   "W": 1.0, "done_inc": {f"view{i}": 0 for i in range(1, len(vision) + 1)}, "y2": 0.0, "y3": 0.0,
                   "workload": "x", "f": 1.0, "run_id": cname}
            Xt, _, _ = ac.featurize_window(T.window_of(row), S_tr, infps_map=T.infps_map_of(row))
            Xt = pd.DataFrame([Xt]).reindex(columns=ac.FEATURE_ORDER).fillna(0.0)
            if Xr.isna().any().any() or Xt.isna().any().any():
                out["errors"].append(f"{name} {cname}: NaN")
            diff = float((Xr.values - Xt.values).__abs__().max())
            worst = max(worst, diff)
            n += 1
        if n != 2 ** len(ws):
            out["errors"].append(f"{name}: {n} placements, expected {2 ** len(ws)}")
        out["per_condition"][name] = {"n_placements": n, "max_abs_diff": worst,
                                      "ranking_rates": rates}
        mx = max(mx, worst)
    out["max_abs_diff"] = mx
    out["n_errors"] = len(out["errors"])
    out["n_features"] = len(ac.FEATURE_ORDER)
    json.dump(out, open(os.path.join(HERE, "pilot", "feature_check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
