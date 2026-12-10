#!/usr/bin/env python3
"""N5 evaluation (instruction v5 9절; criteria v7 4-8절, 11절). Rules below were written
before any N5 number was computed (2026-12-10, after N4 training, before pred_all was read).

Inputs: tables/labels.csv, tables/labels_full.json, pred/pred_all_{rc_arr,rc_cfg,aux_setcv}.csv,
models/<m>/groupkfold_{gpu,npu}_{oof.csv,metrics.json}, design/design_v2.json,
06_results/oracle_final.json (exhaustive values, read only, not recomputed),
01_rankings_gkf/out (gkf_* condition-B rankings), repo B gkf metrics (read only, reference).
Outputs: eval/*.csv, eval/*.json, eval/rankings_rc/, eval/EVAL.md, confirm/targets.json.

Scores (ranking code): S = y1 - 0.3*y2 (+ 1.0*y3 for sets with an LLM), on the training
normalisation (oof csv *_meas: y1, y3 / group max; y2 group min-max) for label scores.
Label y2 is the model's own (rc_arr: y2_arr, rc_cfg: y2_cfg). Group = (platform, workload, f).

CPU-placed LLM y3, case 3 (n0_check 10, criteria 2절): candidate rows with an LLM and
y3_valid false ("CPU-LLM rows") have no learning-rule y3 term. S_learn(t) puts t in {0, 1}
for those rows (others unchanged). The S-first set (joint first: S_max - S <= 0.01 x
(S_max - S_min)) under t = 0 and t = 1; equal -> "확정", else "판정 불가 (y3의 target 없음)".
Groups without an LLM or without CPU-LLM rows: S_learn = S_meas, 확정. Undetermined groups
are left out of: ranking error (5절), S-first verdicts / score-max limit (7절), the
"vs S-first" recommendation difference (4절), and 9.1 S-first targets; counted separately;
their measured-value S (S_meas = y1n - 0.3 y2n + y3n with y3_measured, = train_groupkfold
s_meas) results are given as 보조.
S_meas is given beside S_learn everywhere (보조); groups whose two S-first sets differ are
counted (for 확정 groups: S_learn first set vs S_meas first set).

Scope of first: "전체 1위" when every candidate has a label score (all labels 값 / 0 확인,
run 완료); else "측정된 후보 중 1위". 배치 불가 candidates are removed from the first's
candidates and counted.

Ranking error (5절, v4.3 6절 / 06_results/oof_rank.py rules): TOL = 1e-9. Label first set:
label S >= max - TOL. Predicted order = pred_all rank_S (ranking-code order); groups whose
top two predicted S are within TOL are counted. 1순위 일치: predicted rank 1 in the label first
set. For 확정 groups with CPU-LLM rows the label S is taken at t = 0 and t = 1: 일치 if in both
first sets, 불일치 if in neither, else "y3 항에 따라 다름" (counted apart). Score gap = max
over t of (max label S - label S of predicted rank 1); gap / range (range > TOL only). Top-5:
groups with > 5 candidates; some label-first member in predicted ranks 1-5 (both t). Predicted
rank 1 without a label -> "비교 불가". Groups with a candidate lacking a label score are flagged
and the values without them are also given.

Prediction error (4절): per model, platform, target from the oof csv (held-out): MAE, RMSE,
pooled Spearman (scipy), group Spearman mean and n as stored in metrics.json; y3 on
y3_valid rows. "정규화 단위". gkf_* values from repo B metrics.json as reference (label
definitions differ: not directly comparable). Real-range conversion (보조, "실측 범위를 알고
환산한 오차"): y1 pred x group max raw y1 (fps); y2 pred x (max - min) + min (raw y2, %p); y3
pred x group max raw y3 over y3_valid rows (token/s).

Recommendation difference (4절): groups "만족 배치 있음"; predicted rank 1 vs (a) the S-first
(확정 groups; joint first -> the member with the largest S_learn at t = 0) and (b) the 만족
placement with the largest S_learn (case 3: argmax at t = 0 and t = 1 must agree, else "값 없음
(y3의 target 없음)"). Values: y1 diff (fps), y2_arr diff (%p), llm_done_tps diff (token/s),
rank-1 minus comparator. Median and max over groups with a value.

Group evaluation (7절): candidate outcome = 만족 / 미충족 / 판정 불가 (정지 확인 or not) /
배치 불가 / 미완료 (pred_all outcome). Class: 만족 배치 있음 (some 만족) / 모든 배치 미충족 (all
미충족) / 분류 불가. 보조 class: 정지 확인 and 배치 불가 counted as 미충족. Key metric (main)
= 미충족 / (만족 + 미충족) of predicted rank 1 over 만족 배치 있음 groups; (보조) = (미충족 +
정지 확인 + 배치 불가) / (만족 + 미충족 + 정지 확인 + 배치 불가). 판정 불가 (정지 미확인) and
미완료 rank 1 are counted apart. rc_arr main, rc_cfg beside. Satisfied-alternative bins (groups
with > 5 candidates): 1순위 만족 / 상위 5개 안에 만족한 대안 (some of ranks 2-5 만족) /
상위 5개 안에 없음 (ranks 2-5 all 미충족, 정지 확인 or 배치 불가) / 상위 5개 내 만족 여부 미확인
(no 만족 in 2-5 and some 판정 불가 정지 미확인 or 미완료 or no run). S-first table (2 x 2,
"만족 배치 있음", 확정, 전체 1위; tie mix = joint first with 만족 and non-만족 members, counted
apart); 측정된 후보 중 1위 groups in a separate table. Score-max limit = 확정, 전체 1위, S-first
미충족 (all members), 만족 exists; 정지 확인 first counted apart. Measured miss-rate first (8.2
보조): smallest raw y2_arr, joint if within 0.01; same 2 x 2. Splits: platform, number of
candidates, f, model set (sets with >= 1 failure).

Aux 8.1: aux_setcv pred_all -> errors, ranking error, key metric, bins. Five conditions with
aux_leave_* full models. 8.2: rank_miss of pred_all beside rank_S: rank-1 outcome, key metric,
first 만족 rank, bins. 8.3: recommendation-failure groups (만족 exists, rank 1 not 만족): rule
placement = rank 1 with the LLM on CPU (no LLM / LLM already on CPU -> 규칙 적용 불가); outcome
만족 / 만족 아님 / 적용 불가 / 결과 없음 (판정 불가, 배치 불가, 미완료); is it in ranks 2-5. Tables
for LLM / no-LLM groups. Alternative = the 만족 placement with the best rank_S; type (LLM only
/ vision only / both moved), number of models moved and direction. Foreground (y2_arr %p, y1
fps) and background (llm_done_tps diff and alt / rank-1 ratio, LLM groups) differences, rank 1
minus alternative ("두 배치를 따로 잰 값의 차이").

Five conditions (7절, 4/5/6): rankings via 01_rankings_gkf/regen_rankings_gkf.run_one with
the model prefix swapped (condition B rates, beta 1.0) -> eval/rankings_rc/. Code = device
initials in view order. Exhaustive values from oracle_final.json. Rank-1 verdict: 5/5 1순위
만족, 1-4/5 경계, 0/5 추천 실패 (no 만족 placement -> 해당 없음). Measured S first: oracle S
(측정값 기준) and S_learn (n1 - 0.3 n2 + n3, CPU-LLM n3 -> t in {0, 1}; joint 1 %); measured
miss first: oracle y2 min, joint within 0.01. 정지 확인: exhaustive runs with 판정 불가 only.
Buffer 2 (E_Q1.3, user requirement): every E_Q1.3 run's SLO verdict beside its judge-interval
lossless flag; count of 만족 runs with a drop (all groups and E_Q1.3).
N6 targets (10절, criteria 9): 9.1 groups = 만족 배치 있음 with rc_arr rank 1 미충족 / 판정 불가
(정지 확인), or S-first (확정; joint: up to 3 in enumeration order = placement code order of
the candidate list) 미충족 / 판정 불가 (정지 확인); placements = those + the alternative.
9.2 = design sample groups, rc_arr rank 1. Same placement once. -> confirm/targets.json.
"""
import csv, json, math, os, statistics as st, sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
P = lambda *a: os.path.join(HERE, *a)
MOB = "/home/msyu/PycharmProjects/multimodel-scheduling-mobilint"
ALPHA, BETA, TOL = 0.3, 1.0, 1e-9
SAT = "만족"


def fnum(x):
    return None if x in ("", None) else float(x)


# ---------------------------------------------------------------- loading
def load_labels():
    lab = {}
    for r in csv.DictReader(open(P("tables", "labels.csv"))):
        lab[(r["platform"], r["workload"], float(r["f"]), r["placement_code"])] = r
    return lab


def load_oof(model):
    import pandas as pd
    out = {}
    for pl in ("gpu", "npu"):
        df = pd.read_csv(P("models", model, f"groupkfold_{pl}_oof.csv"), comment="#")
        for _, r in df.iterrows():
            out[r["combination"]] = r.to_dict()
    return out


def load_pred(model):
    g = defaultdict(list)
    for r in csv.DictReader(open(P("pred", f"pred_all_{model}.csv"))):
        for k in ("pred_y1", "pred_y2", "pred_y3", "pred_S"):
            r[k] = float(r[k])
        r["rank_S"], r["rank_miss"], r["f"] = int(r["rank_S"]), int(r["rank_miss"]), float(r["f"])
        g[(r["platform"], r["workload"], r["f"])].append(r)
    for k in g:
        g[k].sort(key=lambda r: r["rank_S"])
    return g


def outcome_of(r):
    o = r["outcome"]
    if o == "판정 불가":
        return "판정 불가 (정지 확인)" if r["stop_confirmed"] == "True" else "판정 불가 (정지 미확인)"
    return o


def first_set(S, rel=0.01):
    """joint-first set under the 1 % rule; S: {code: value}."""
    if not S:
        return set()
    mx, mn = max(S.values()), min(S.values())
    tol = rel * (mx - mn)
    return {c for c, v in S.items() if mx - v <= tol}


# ---------------------------------------------------------------- per group
def group_records(model, lab, oof, preds):
    G = {}
    for key, cands in preds.items():
        pl, wl, f = key
        has_llm = cands[0]["has_generative"] == "True"
        rec = {"key": key, "platform": pl, "workload": wl, "f": f, "has_llm": has_llm, "n_cand": len(cands),
               "cands": cands}
        y1n, y2n, y3n, raw, cpu_llm, scored = {}, {}, {}, {}, set(), True
        for c in cands:
            code = c["placement_code"]
            L = lab.get((pl, wl, f, code))
            c["outcome2"] = outcome_of(c)
            if L is None or L["completion"] != "완료" or L["run_id"] not in oof:
                if c["outcome2"] != "배치 불가":
                    scored = False
                continue
            o = oof[L["run_id"]]
            states_ok = all(L[f"{k}_state"] in ("값", "0 확인") for k in ("y1", "y2_cfg", "y2_arr"))
            if not states_ok:
                scored = False
                continue
            y1n[code], y2n[code], y3n[code] = o["y1_meas"], o["y2_meas"], o["y3_meas"]
            raw[code] = {"y1": float(L["y1"]), "y2_arr": float(L["y2_arr"]), "y2_cfg": float(L["y2_cfg"]),
                         "y3": float(L["y3"]), "y3_valid": L["y3_valid"] == "True",
                         "llm_done_tps": fnum(L["llm_done_tps"]) or 0.0, "lossless": L["lossless"],
                         "run_id": L["run_id"]}
            if has_llm and L["y3_valid"] != "True":
                cpu_llm.add(code)
        rec.update(y1n=y1n, y2n=y2n, y3n=y3n, raw=raw, cpu_llm=cpu_llm, scope="전체 1위" if scored else "측정된 후보 중 1위",
                   n_impossible=sum(1 for c in cands if c["outcome2"] == "배치 불가"))

        def S_learn(t):
            return {c: y1n[c] - ALPHA * y2n[c] + (BETA * ((t if c in cpu_llm else y3n[c])) if has_llm else 0.0)
                    for c in y1n}
        S_meas = {c: y1n[c] - ALPHA * y2n[c] + (BETA * y3n[c] if has_llm else 0.0) for c in y1n}
        S0, S1 = S_learn(0.0), S_learn(1.0)
        f0, f1 = first_set(S0), first_set(S1)
        rec.update(S0=S0, S1=S1, S_meas=S_meas, first0=f0, first1=f1, first_meas=first_set(S_meas))
        rec["determined"] = (not cpu_llm) or f0 == f1
        rec["s_first"] = f0 if rec["determined"] else None
        outs = [c["outcome2"] for c in cands]
        if SAT in outs:
            cls = "만족 배치 있음"
        elif all(o == "미충족" for o in outs):
            cls = "모든 배치 미충족"
        else:
            cls = "분류 불가"
        aux_bad = ("미충족", "판정 불가 (정지 확인)", "배치 불가")
        if SAT in outs:
            cls_aux = "만족 배치 있음"
        elif all(o in aux_bad for o in outs):
            cls_aux = "모든 배치 미충족"
        else:
            cls_aux = "분류 불가"
        rec.update(cls=cls, cls_aux=cls_aux)
        G[key] = rec
    return G


def rank1(rec, rank_col="rank_S"):
    return min(rec["cands"], key=lambda c: c[rank_col])


def bins(rec, rank_col="rank_S"):
    order = sorted(rec["cands"], key=lambda c: c[rank_col])
    if order[0]["outcome2"] == SAT:
        return "1순위 만족"
    r25 = [c["outcome2"] for c in order[1:5]]
    if SAT in r25:
        return "상위 5개 안에 만족한 대안"
    if all(o in ("미충족", "판정 불가 (정지 확인)", "배치 불가") for o in r25):
        return "상위 5개 안에 없음"
    return "상위 5개 내 만족 여부 미확인"


def key_metric(G, rank_col="rank_S"):
    c = Counter()
    fails = []
    for k, rec in G.items():
        if rec["cls"] != "만족 배치 있음":
            continue
        o = rank1(rec, rank_col)["outcome2"]
        c[o] += 1
        if o != SAT:
            fails.append(k)
    main_den = c[SAT] + c["미충족"]
    aux_num = c["미충족"] + c["판정 불가 (정지 확인)"] + c["배치 불가"]
    aux_den = main_den + c["판정 불가 (정지 확인)"] + c["배치 불가"]
    return {"counts": dict(c), "main": [c["미충족"], main_den], "aux": [aux_num, aux_den],
            "apart": {"판정 불가 (정지 미확인)": c["판정 불가 (정지 미확인)"], "미완료": c["미완료"]},
            "fail_groups": ["|".join(map(str, k)) for k in fails]}


def ratio(a):
    return f"{a[0]}/{a[1]}" + (f" ({a[0] / a[1]:.3f})" if a[1] else "")


# ---------------------------------------------------------------- ranking error
def ranking_error(G, model_oof_scores=None):
    rows = []
    for k, rec in G.items():
        if not rec["determined"]:
            continue
        cands = sorted(rec["cands"], key=lambda c: c["rank_S"])
        top = cands[0]["placement_code"]
        tie_pred = len(cands) > 1 and abs(cands[0]["pred_S"] - cands[1]["pred_S"]) <= TOL
        if top not in rec["S0"]:
            rows.append({"group": k, "match": "비교 불가", "tie_pred": tie_pred, "flag_missing": rec["scope"] != "전체 1위"})
            continue
        res = []
        for S in ((rec["S0"], rec["S1"]) if rec["cpu_llm"] else (rec["S0"],)):
            mx, mn = max(S.values()), min(S.values())
            fs = {c for c, v in S.items() if v >= mx - TOL}
            gap = mx - S[top]
            top5 = {c["placement_code"] for c in cands[:5]}
            res.append({"in": top in fs, "gap": gap, "range": mx - mn, "top5": bool(fs & top5)})
        if all(r["in"] for r in res):
            m = "일치"
        elif not any(r["in"] for r in res):
            m = "불일치"
        else:
            m = "y3 항에 따라 다름"
        gap = max(r["gap"] for r in res)
        rng = max(r["range"] for r in res)
        rows.append({"group": k, "match": m, "gap": gap, "gap_rel": gap / rng if rng > TOL else None,
                     "top5": (all(r["top5"] for r in res) if rec["n_cand"] > 5 else None), "tie_pred": tie_pred,
                     "flag_missing": rec["scope"] != "전체 1위", "n_cand": rec["n_cand"]})
    return rows


def summarize_rank(rows):
    def s(rr):
        m = Counter(r["match"] for r in rr)
        gaps = [r["gap"] for r in rr if "gap" in r]
        rel = [r["gap_rel"] for r in rr if r.get("gap_rel") is not None]
        t5 = [r["top5"] for r in rr if r.get("top5") is not None]
        return {"n": len(rr), "일치": m["일치"], "불일치": m["불일치"], "y3 항에 따라 다름": m["y3 항에 따라 다름"],
                "비교 불가": m["비교 불가"], "top1_rate": [m["일치"], m["일치"] + m["불일치"]],
                "gap_median": float(np.median(gaps)) if gaps else None, "gap_max": max(gaps) if gaps else None,
                "gap_rel_median": float(np.median(rel)) if rel else None, "n_rel": len(rel),
                "top5": [sum(t5), len(t5)], "tie_pred": sum(1 for r in rr if r["tie_pred"])}
    out = {"all": s(rows), "without_missing": s([r for r in rows if not r["flag_missing"]])}
    for pl in ("npu", "gpu"):
        out[pl] = s([r for r in rows if r["group"][0] == pl])
    return out


# ---------------------------------------------------------------- prediction error
def pred_error(model):
    import pandas as pd
    from scipy.stats import spearmanr
    out = {}
    for pl in ("npu", "gpu"):
        df = pd.read_csv(P("models", model, f"groupkfold_{pl}_oof.csv"), comment="#")
        met = json.load(open(P("models", model, f"groupkfold_{pl}_metrics.json")))
        for t in ("y1", "y2", "y3"):
            d = df[df["y3_valid"]] if t == "y3" else df
            e = d[f"{t}_pred"] - d[f"{t}_meas"]
            out[f"{pl}|{t}"] = {"n": int(len(d)), "mae": float(e.abs().mean()), "rmse": float(math.sqrt((e ** 2).mean())),
                                "spearman_pooled": float(spearmanr(d[f"{t}_meas"], d[f"{t}_pred"]).statistic),
                                "metrics_json": {k: met["targets"][t].get(k) for k in
                                                 ("oof_spearman_pooled", "oof_mae", "group_spearman_mean",
                                                  "n_rows_evaluated")}}
    return out


def gkf_reference():
    out = {}
    for pl in ("npu", "gpu"):
        p = os.path.join(MOB, f"xgboost_model/full_collection_540/analysis/groupkfold_{pl}_metrics.json")
        met = json.load(open(p))
        for t in ("y1", "y2", "y3"):
            out[f"{pl}|{t}"] = {k: met["targets"][t].get(k) for k in
                                ("oof_spearman_pooled", "oof_mae", "group_spearman_mean", "n_rows_evaluated")}
    return out


def real_range_error(G, oof, lab):
    acc = defaultdict(list)
    for k, rec in G.items():
        raw = rec["raw"]
        if not raw:
            continue
        y1max = max(v["y1"] for v in raw.values())
        y2s = [v["y2_arr"] for v in raw.values()]
        y3v = [v["y3"] for v in raw.values() if v["y3_valid"]]
        for code, v in raw.items():
            o = oof[v["run_id"]]
            acc[(k[0], "y1")].append(abs(o["y1_pred"] * y1max - v["y1"]))
            acc[(k[0], "y2")].append(100 * abs(o["y2_pred"] * (max(y2s) - min(y2s)) + min(y2s) - v["y2_arr"]))
            if v["y3_valid"] and y3v:
                acc[(k[0], "y3")].append(abs(o["y3_pred"] * max(y3v) - v["y3"]))
    return {f"{pl}|{t}": {"n": len(v), "mae": float(np.mean(v)), "median": float(np.median(v)), "max": float(max(v))}
            for (pl, t), v in sorted(acc.items())}


# ---------------------------------------------------------------- differences
def diff_vals(a, b, has_llm):
    return {"y1_fps": a["y1"] - b["y1"], "y2_pp": 100 * (a["y2_arr"] - b["y2_arr"]),
            "llm_tps": (a["llm_done_tps"] - b["llm_done_tps"]) if has_llm else None,
            "llm_ratio": ((b["llm_done_tps"] / a["llm_done_tps"]) if (has_llm and a["llm_done_tps"]) else None)}


def rec_difference(G):
    rows = []
    for k, rec in G.items():
        if rec["cls"] != "만족 배치 있음":
            continue
        top = rank1(rec)["placement_code"]
        if top not in rec["raw"]:
            rows.append({"group": k, "vs_first": "값 없음", "vs_best_sat": "값 없음"})
            continue
        r = {"group": k}
        if rec["determined"]:
            fs = max(rec["s_first"], key=lambda c: rec["S0"][c])
            r["vs_first"] = diff_vals(rec["raw"][top], rec["raw"][fs], rec["has_llm"]) | {"first": fs}
        else:
            r["vs_first"] = "판정 불가 (y3의 target 없음)"
        sat = [c["placement_code"] for c in rec["cands"] if c["outcome2"] == SAT and c["placement_code"] in rec["raw"]]
        b0 = max(sat, key=lambda c: rec["S0"][c])
        b1 = max(sat, key=lambda c: rec["S1"][c])
        r["vs_best_sat"] = (diff_vals(rec["raw"][top], rec["raw"][b0], rec["has_llm"]) | {"best_sat": b0}
                            if b0 == b1 else "값 없음 (y3의 target 없음)")
        rows.append(r)
    return rows


def med_max(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "median": float(np.median(vals)), "max": float(max(vals)), "min": float(min(vals))}


def alternatives(G, rank_col="rank_S"):
    rows = []
    for k, rec in G.items():
        if rec["cls"] != "만족 배치 있음":
            continue
        order = sorted(rec["cands"], key=lambda c: c[rank_col])
        top = order[0]
        if top["outcome2"] == SAT:
            continue
        alt = next(c for c in order if c["outcome2"] == SAT)
        tc, ac_ = top["placement_code"], alt["placement_code"]
        n = len(tc)
        llm_i = n - 1 if rec["has_llm"] else None
        moved = [i for i in range(n) if tc[i] != ac_[i]]
        mv_llm = llm_i in moved
        mv_vis = [i for i in moved if i != llm_i]
        typ = "LLM만" if (mv_llm and not mv_vis) else ("vision만" if not mv_llm else "둘 다")
        to_cpu = sum(1 for i in moved if ac_[i] == "c")
        rule = None
        if not rec["has_llm"] or tc[-1] == "c":
            rule_out, rule_code, rule_rank = "규칙 적용 불가", None, None
        else:
            rule_code = tc[:-1] + "c"
            rc = next(c for c in rec["cands"] if c["placement_code"] == rule_code)
            o = rc["outcome2"]
            rule_out = SAT if o == SAT else ("결과 없음" if o in ("판정 불가 (정지 미확인)", "판정 불가 (정지 확인)",
                                                                   "배치 불가", "미완료", "후보 (run 없음)") else "만족 아님")
            rule_rank = rc[rank_col]
        d = (diff_vals(rec["raw"][tc], rec["raw"][ac_], rec["has_llm"])
             if tc in rec["raw"] and ac_ in rec["raw"] else None)
        rows.append({"group": k, "has_llm": rec["has_llm"], "top": tc, "top_outcome": top["outcome2"], "alt": ac_,
                     "alt_rank": alt[rank_col], "type": typ, "n_moved": len(moved), "to_cpu": to_cpu,
                     "to_acc": len(moved) - to_cpu, "rule": rule_code, "rule_outcome": rule_out,
                     "rule_rank": rule_rank, "rule_in_2_5": (rule_rank is not None and 2 <= rule_rank <= 5),
                     "bin": bins(rec, rank_col), "diff": d})
    return rows


# ---------------------------------------------------------------- S-first tables
def s_first_tables(G, which="learn"):
    """2 x 2 over 만족 배치 있음 groups. which: learn (확정 only) / meas / miss."""
    main, side, apart = Counter(), Counter(), Counter()
    limit, limit_stop, mixed, undetermined, diff_meas = [], [], [], [], []
    for k, rec in G.items():
        if rec["cls"] != "만족 배치 있음":
            continue
        if which == "learn":
            if not rec["determined"]:
                undetermined.append(k)
                continue
            fs = rec["s_first"]
            if fs != rec["first_meas"]:
                diff_meas.append(k)
        elif which == "meas":
            fs = rec["first_meas"]
        else:
            y2 = {c: v["y2_arr"] for c, v in rec["raw"].items()}
            if not y2:
                continue
            mn = min(y2.values())
            fs = {c for c, v in y2.items() if v - mn <= 0.01}
        outs = {next(x["outcome2"] for x in rec["cands"] if x["placement_code"] == c) for c in fs}
        if SAT in outs and len(outs) > 1:
            mixed.append(k)
            continue
        fo = outs.pop() if len(outs) == 1 else "/".join(sorted(outs))
        po = rank1(rec)["outcome2"]
        row = "예측 1위 만족" if po == SAT else f"예측 1위 {po}"
        col = "1위 만족" if fo == SAT else f"1위 {fo}"
        (main if rec["scope"] == "전체 1위" else side)[(row, col)] += 1
        if rec["scope"] == "전체 1위" and fo == "미충족":
            limit.append(k)
        if rec["scope"] == "전체 1위" and fo == "판정 불가 (정지 확인)":
            limit_stop.append(k)
    f = lambda c: {f"{a} × {b}": n for (a, b), n in sorted(c.items())}
    return {"main": f(main), "measured_only": f(side), "limit": ["|".join(map(str, k)) for k in limit],
            "limit_stop": len(limit_stop), "tie_mixed": len(mixed), "undetermined": len(undetermined),
            "first_differs_from_meas": len(diff_meas)}


def splits(G, rank_col="rank_S"):
    out = {}
    for name, fn in (("platform", lambda r: r["platform"]), ("n_cand", lambda r: r["n_cand"]), ("f", lambda r: r["f"]),
                     ("llm", lambda r: "LLM 있음" if r["has_llm"] else "LLM 없음")):
        d = defaultdict(dict)
        for k, rec in G.items():
            d[fn(rec)][k] = rec
        out[name] = {str(v): key_metric(sub, rank_col)["main"] for v, sub in sorted(d.items(), key=lambda kv: str(kv[0]))}
    sets = defaultdict(lambda: [0, 0])
    for k, rec in G.items():
        if rec["cls"] == "만족 배치 있음":
            s = (rec["platform"], rec["workload"])
            sets[s][1] += 1
            if rank1(rec, rank_col)["outcome2"] != SAT:
                sets[s][0] += 1
    out["model_set"] = {pl: [sum(1 for (p, _), v in sets.items() if p == pl and v[0] > 0),
                             sum(1 for (p, _) in sets if p == pl)] for pl in ("npu", "gpu")}
    return out


# ---------------------------------------------------------------- five conditions
COND = {"q13gpu": ("Q1_3_persist_v3", "cpu-gpu"), "q13npu": ("Q1_3_persist_v3", "cpu-npu"),
        "q3": ("Q3Q6_paper_v3", "cpu-gpu"), "q5": ("Q5_paper_v3", "cpu-npu"), "q4": ("Q4_heavy4", "cpu-gpu")}
LEAVE_OF = {"q13gpu": "aux_leave_Q1.3", "q13npu": "aux_leave_Q1.3", "q3": "aux_leave_Q3_Q5",
            "q5": "aux_leave_Q3_Q5", "q4": "aux_leave_Q4"}


def code_of_entry(e):
    vs = sorted(e["placement"], key=lambda v: int(v.replace("view", "")))
    return "".join(e["placement"][v]["device"][0] for v in vs)


def make_rankings(models):
    sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "01_rankings_gkf"))
    import regen_rankings_gkf as rg
    outd = P("eval", "rankings_rc")
    os.makedirs(outd, exist_ok=True)
    res = {}
    for m in models:
        rg.MODELS[m] = {"cpu-gpu": P("models", m, "gkf_cpu_gpu"), "cpu-npu": P("models", m, "gkf_cpu_npu")}
        for c, (stem, plat) in COND.items():
            if m.startswith("aux_leave") and LEAVE_OF[c] != m:
                continue
            art = rg.run_one(stem, plat, m, "B", 1.0, rg.COND_B[stem]["rates"])
            name = f"ranking_{stem}_{plat}__{m}_B_b1.0.json"
            json.dump(art, open(os.path.join(outd, name), "w"), indent=2)
            res[(m, c)] = art
    return res


def rank_miss_entries(R):
    rem = list(R)
    order = []
    while rem:
        lim = min(e["pred_deadline_miss_rate"] for e in rem) + 0.01
        c = sorted([e for e in rem if e["pred_deadline_miss_rate"] <= lim],
                   key=lambda e: (-e["pred_score"], code_of_entry(e)))
        order.append(c[0])
        rem.remove(c[0])
    return order


def condition_table(c, R, ora):
    pls = {p["placement"]: p for p in ora["placements"]}
    ms = ora["measured_S"]
    codes = [code_of_entry(e) for e in R]
    has_sat = bool(ora["by_summary"]["만족"])
    n_ok = lambda code: f"{pls[code]['n_ok']}/{pls[code]['n_valid']}"

    def verdict(code):
        k = pls[code]["n_ok"]
        if not has_sat:
            return "해당 없음 (만족 배치 없음)"
        return "1순위 만족" if k == 5 else ("경계" if k > 0 else "추천 실패")
    sat_ranks = [i + 1 for i, code in enumerate(codes) if pls[code]["summary"] == SAT]
    best = min(sat_ranks) if sat_ranks else None
    gen = any(m in ("llama1b",) for m in [v["model"] for v in R[0]["placement"].values()])
    llm_i = len(codes[0]) - 1 if gen else None
    cpu = {code for code in ms if gen and code[llm_i] == "c"}
    Sl = lambda t: {code: v["n1"] - ALPHA * v["n2"] + ((t if code in cpu else v["n3"]) * BETA if gen else 0.0)
                    for code, v in ms.items()}
    f0, f1 = first_set(Sl(0.0)), first_set(Sl(1.0))
    fm = first_set({code: v["S"] for code, v in ms.items()})
    y2 = {code: v["y2"] for code, v in ms.items()}
    fy = {code for code, v in y2.items() if v - min(y2.values()) <= 0.01}
    miss_order = [code_of_entry(e) for e in rank_miss_entries(R)]
    rows = {"rank_1_5": [{"rank": i + 1, "placement": codes[i], "ok": n_ok(codes[i]), "summary": pls[codes[i]]["summary"]}
                         for i in range(5)],
            "rank1_verdict": verdict(codes[0]),
            "best_satisfied_rank": (best if best is not None and best <= 5 else ("상위 5개 안에 없음" if best else "만족 배치 없음")),
            "best_satisfied_rank_raw": best,
            "S_meas_first": [{"placement": code, "ok": n_ok(code), "rank": codes.index(code) + 1} for code in sorted(fm)],
            "S_learn_first": ([{"placement": code, "ok": n_ok(code), "rank": codes.index(code) + 1} for code in sorted(f0)]
                              if f0 == f1 else "판정 불가 (y3의 target 없음)"),
            "S_learn_first_t0": sorted(f0), "S_learn_first_t1": sorted(f1),
            "two_S_first_same": (f0 == fm) if f0 == f1 else None,
            "miss_first": [{"placement": code, "ok": n_ok(code), "rank": codes.index(code) + 1} for code in sorted(fy)],
            "miss_rank_1_5": [{"rank": i + 1, "placement": miss_order[i], "ok": n_ok(miss_order[i])} for i in range(5)],
            "miss_rank1_verdict": verdict(miss_order[0]),
            "stop_confirmed": "해당 없음 (판정 불가 run 0)" if all(p["n_undecidable"] == 0 for p in ora["placements"]) else "계산 필요",
            "boundary_ratio": f"{len(ora['by_summary']['경계'])}/{len(pls)}",
            "codes": codes, "pred": {code_of_entry(e): {"y1": e["pred_norm_throughput"], "y2": e["pred_deadline_miss_rate"],
                                                         "y3": e["pred_norm_tokens"], "S": e["pred_score"]} for e in R}}
    if has_sat and pls[codes[0]]["summary"] != SAT:
        tc = codes[0]
        alt = next(code for code in codes if pls[code]["summary"] == SAT)
        rule = (tc[:-1] + "c") if (gen and tc[-1] != "c") else None
        rows["rule"] = {"top": tc, "rule": rule, "rule_ok": n_ok(rule) if rule else "규칙 적용 불가",
                        "rule_rank": codes.index(rule) + 1 if rule else None, "alt": alt, "alt_rank": codes.index(alt) + 1,
                        "alt_ok": n_ok(alt),
                        "fg_bg": {"y2_pp": 100 * (ms[tc]["y2"] - ms[alt]["y2"]), "y1_fps": ms[tc]["y1"] - ms[alt]["y1"],
                                  "y3_top": ms[tc]["y3"], "y3_alt": ms[alt]["y3"]}}
    return rows


def gkf_rankings():
    out = {}
    for c, (stem, plat) in COND.items():
        out[c] = json.load(open(os.path.join(PROJECT, "jsa_rerun/01_rankings_gkf/out",
                                             f"ranking_{stem}_{plat}__gkf_B_b1.0.json")))["ranking"]
    return out


# ---------------------------------------------------------------- main
def main():
    os.makedirs(P("eval"), exist_ok=True)
    lab = load_labels()
    d2 = json.load(open(P("design", "design_v2.json")))
    out = {}
    Gs, oofs = {}, {}
    for m in ("rc_arr", "rc_cfg", "aux_setcv"):
        oofs[m] = load_oof(m)
        Gs[m] = group_records(m, lab, oofs[m], load_pred(m))
    G = Gs["rc_arr"]
    # 1 prediction error
    out["pred_error"] = {m: pred_error(m) for m in ("rc_arr", "rc_cfg", "aux_setcv")}
    out["pred_error"]["gkf_reference"] = gkf_reference()
    out["real_range_error"] = {m: real_range_error(Gs[m], oofs[m], lab) for m in ("rc_arr", "rc_cfg")}
    rd = rec_difference(G)
    out["rec_difference"] = {
        "n_groups": len(rd),
        "vs_first": {k: med_max([r["vs_first"][k] for r in rd if isinstance(r["vs_first"], dict)])
                     for k in ("y1_fps", "y2_pp", "llm_tps")},
        "vs_first_undetermined": sum(1 for r in rd if r["vs_first"] == "판정 불가 (y3의 target 없음)"),
        "vs_best_sat": {k: med_max([r["vs_best_sat"][k] for r in rd if isinstance(r["vs_best_sat"], dict)])
                        for k in ("y1_fps", "y2_pp", "llm_tps")},
        "vs_best_sat_none": sum(1 for r in rd if not isinstance(r["vs_best_sat"], dict))}
    # 2 ranking error
    out["ranking_error"] = {m: summarize_rank(ranking_error(Gs[m])) for m in ("rc_arr", "rc_cfg", "aux_setcv")}
    # 3 group evaluation
    cls = Counter(r["cls"] for r in G.values())
    cls_aux = Counter(r["cls_aux"] for r in G.values())
    out["groups"] = {"n": len(G), "by_platform": dict(Counter(k[0] for k in G)), "class": dict(cls),
                     "class_aux": dict(cls_aux),
                     "determined": sum(1 for r in G.values() if r["determined"]),
                     "undetermined_y3": sum(1 for r in G.values() if not r["determined"]),
                     "undetermined_y3_sat_groups": sum(1 for r in G.values() if not r["determined"] and r["cls"] == "만족 배치 있음"),
                     "scope": dict(Counter(r["scope"] for r in G.values())),
                     "n_impossible_candidates": sum(r["n_impossible"] for r in G.values())}
    out["key_metric"] = {m: key_metric(Gs[m]) for m in ("rc_arr", "rc_cfg", "aux_setcv")}
    out["bins"] = {m: dict(Counter(bins(r) for r in Gs[m].values() if r["cls"] == "만족 배치 있음" and r["n_cand"] > 5))
                   for m in ("rc_arr", "rc_cfg", "aux_setcv")}
    out["s_first"] = {"learn": s_first_tables(G, "learn"), "meas": s_first_tables(G, "meas"),
                      "miss": s_first_tables(G, "miss")}
    out["splits"] = {m: splits(Gs[m]) for m in ("rc_arr", "rc_cfg")}
    # all-unsatisfied groups by heavy model presence (criteria 6, N8)
    heavy = {"yolo11l", "yolo11x"}
    vis_of = {(r["platform"], r["workload"]): r["vision"] for r in d2["collection"] if r["kind"] != "anchor"}
    out["all_unsat"] = {"n": cls["모든 배치 미충족"],
                        "with_l_or_x": sum(1 for k, r in G.items() if r["cls"] == "모든 배치 미충족"
                                           and heavy & set(vis_of[(k[0], k[1])]))}
    # 8.2 miss ranking
    out["miss_rank"] = {"key_metric": key_metric(G, "rank_miss"),
                        "bins": dict(Counter(bins(r, "rank_miss") for r in G.values()
                                             if r["cls"] == "만족 배치 있음" and r["n_cand"] > 5)),
                        "first_sat_rank_S": dict(Counter(min(c["rank_S"] for c in r["cands"] if c["outcome2"] == SAT)
                                                         for r in G.values() if r["cls"] == "만족 배치 있음")),
                        "first_sat_rank_miss": dict(Counter(min(c["rank_miss"] for c in r["cands"] if c["outcome2"] == SAT)
                                                            for r in G.values() if r["cls"] == "만족 배치 있음"))}
    # 8.3 + alternatives
    alts = alternatives(G)
    out["alternatives"] = {
        "n": len(alts),
        "by_llm": {lab_: {"sat_groups": sum(1 for r in G.values() if r["cls"] == "만족 배치 있음" and r["has_llm"] == hl),
                          "fail": sum(1 for a in alts if a["has_llm"] == hl),
                          "bins": dict(Counter(a["bin"] for a in alts if a["has_llm"] == hl))}
                   for lab_, hl in (("LLM 있음", True), ("LLM 없음", False))},
        "rule": dict(Counter(a["rule_outcome"] for a in alts)),
        "rule_in_2_5": sum(1 for a in alts if a["rule_in_2_5"]),
        "type": dict(Counter(a["type"] for a in alts)),
        "type_by_set": {t: sorted({f"{a['group'][0]}|{a['group'][1]}" for a in alts if a["type"] == t})
                        for t in ("LLM만", "vision만", "둘 다")},
        "n_moved": dict(Counter(a["n_moved"] for a in alts)),
        "direction": {"to_cpu": sum(a["to_cpu"] for a in alts), "to_acc": sum(a["to_acc"] for a in alts)},
        "fg_bg": {k: med_max([a["diff"][k] for a in alts if a["diff"]]) for k in ("y2_pp", "y1_fps", "llm_tps", "llm_ratio")}}
    # buffer 2
    eq = [r for r in lab.values() if r["workload"] == "E_Q1.3"]
    out["buffer2"] = {"E_Q1.3_runs": len(eq), "E_Q1.3_sat": sum(1 for r in eq if r["slo_verdict"] == SAT),
                      "E_Q1.3_sat_with_drop": sum(1 for r in eq if r["slo_verdict"] == SAT and r["lossless"] != "True"),
                      "all_sat": sum(1 for r in lab.values() if r["slo_verdict"] == SAT),
                      "all_sat_with_drop": sum(1 for r in lab.values() if r["slo_verdict"] == SAT and r["lossless"] != "True"),
                      "by_buffer": {str(b): [sum(1 for r in lab.values() if r["buffer"] == str(b) and r["slo_verdict"] == SAT
                                                 and r["lossless"] != "True"),
                                             sum(1 for r in lab.values() if r["buffer"] == str(b) and r["slo_verdict"] == SAT)]
                                    for b in sorted({r["buffer"] for r in lab.values()}, key=int)}}
    with open(P("eval", "buffer2_E_Q1.3.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "platform", "f", "placement_code", "slo_verdict", "lossless_judge", "lossless_window", "y2_arr"])
        for r in sorted(eq, key=lambda r: (r["platform"], r["f"], r["placement_code"])):
            w.writerow([r["run_id"], r["platform"], r["f"], r["placement_code"], r["slo_verdict"], r["lossless"],
                        r["lossless_window"], r["y2_arr"]])
    # label_score.csv
    with open(P("eval", "label_score.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "placement_code", "outcome", "S_learn_t0", "S_learn_t1", "S_meas", "cpu_llm",
                    "in_S_learn_first", "in_S_meas_first", "scope", "determined"])
        for k, rec in sorted(G.items()):
            for c in rec["cands"]:
                code = c["placement_code"]
                if code not in rec["S0"]:
                    w.writerow(["|".join(map(str, k)), code, c["outcome2"], "", "", "", "", "", "", rec["scope"],
                                rec["determined"]])
                    continue
                w.writerow(["|".join(map(str, k)), code, c["outcome2"], rec["S0"][code], rec["S1"][code],
                            rec["S_meas"][code], code in rec["cpu_llm"],
                            (code in rec["s_first"]) if rec["determined"] else "판정 불가",
                            code in rec["first_meas"], rec["scope"], rec["determined"]])
    # per-group table
    with open(P("eval", "groups.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "has_llm", "n_cand", "class", "class_aux", "rank1_rc_arr", "rank1_outcome",
                    "rank1_rc_cfg", "rank1_rc_cfg_outcome", "bin", "S_first", "S_first_outcome", "S_meas_first",
                    "miss_rank1", "miss_rank1_outcome", "determined", "scope", "n_sat"])
        for k, rec in sorted(G.items()):
            t = rank1(rec)
            tc = rank1(Gs["rc_cfg"][k])
            mr = rank1(rec, "rank_miss")
            oc = {c["placement_code"]: c["outcome2"] for c in rec["cands"]}
            w.writerow(["|".join(map(str, k)), rec["has_llm"], rec["n_cand"], rec["cls"], rec["cls_aux"],
                        t["placement_code"], t["outcome2"], tc["placement_code"], tc["outcome2"],
                        bins(rec) if rec["cls"] == "만족 배치 있음" else "",
                        ",".join(sorted(rec["s_first"])) if rec["determined"] else "판정 불가 (y3의 target 없음)",
                        ",".join(oc[c] for c in sorted(rec["s_first"])) if rec["determined"] else "",
                        ",".join(sorted(rec["first_meas"])), mr["placement_code"], mr["outcome2"], rec["determined"],
                        rec["scope"], sum(1 for o in oc.values() if o == SAT)])
    json.dump(alts, open(P("eval", "alternatives.json"), "w"), indent=1, ensure_ascii=False, default=str)
    json.dump(rd, open(P("eval", "rec_difference.json"), "w"), indent=1, ensure_ascii=False, default=str)
    # five conditions
    ora = json.load(open(os.path.join(PROJECT, "jsa_rerun/06_results/oracle_final.json")))["conditions"]
    arts = make_rankings(["rc_arr", "rc_cfg", "aux_leave_Q1.3", "aux_leave_Q3_Q5", "aux_leave_Q4"])
    gk = gkf_rankings()
    cond = {}
    for c in COND:
        cond[c] = {"gkf": condition_table(c, gk[c], ora[c]),
                   "rc_arr": condition_table(c, arts[("rc_arr", c)]["ranking"], ora[c]),
                   "rc_cfg": condition_table(c, arts[("rc_cfg", c)]["ranking"], ora[c]),
                   "leave": condition_table(c, arts[(LEAVE_OF[c], c)]["ranking"], ora[c]),
                   "measured": {code: {k: v.get(k) for k in ("y1", "y2", "y3", "n1", "n2", "n3", "S", "summary")}
                                for code, v in ora[c]["measured_S"].items()}}
    out["conditions"] = cond
    # training range
    vis_rates = defaultdict(set)
    for r in d2["collection"]:
        if r["kind"] != "anchor":
            vis_rates[(r["platform"], tuple(sorted(r["vision"])), r["has_llm"])].add(r["rate"])
    rng_ = {}
    for c, (stem, plat) in COND.items():
        pl = plat.split("-")[1]
        ws = list(gk[c][0]["placement"].values())
        vis = tuple(sorted(v["model"] for v in ws if v["model"] != "llama1b"))
        llm = any(v["model"] == "llama1b" for v in ws)
        rates = sorted(vis_rates.get((pl, vis, llm), []))
        used = arts[("rc_arr", c)]["_jsa_rerun"]["rates_used"]
        rng_[c] = {"set_in_training": bool(rates), "training_rates_same_set": rates,
                   "condition_rate": sorted({r for m, r in used.items() if m != "llama1b"}),
                   "llm_rate": used.get("llama1b"),
                   "all_training_rates_platform": sorted({x for (p, _, _), v in vis_rates.items() if p == pl for x in v})}
    out["training_range"] = rng_
    # N6 targets
    targets = {"rule": "instruction v5 10절, criteria v7 9.1/9.2; written from eval tables only", "9.1": [], "9.2": []}
    place = {}
    for k, rec in sorted(G.items()):
        if rec["cls"] != "만족 배치 있음":
            continue
        top = rank1(rec)
        flagged = []
        if top["outcome2"] in ("미충족", "판정 불가 (정지 확인)"):
            flagged.append(("pred_rank1", top["placement_code"]))
        if rec["determined"]:
            fs = sorted(rec["s_first"])[:3]
            oc = {c["placement_code"]: c["outcome2"] for c in rec["cands"]}
            for code in fs:
                if oc[code] in ("미충족", "판정 불가 (정지 확인)"):
                    flagged.append(("S_first", code))
        if not flagged:
            continue
        alt = min((c for c in rec["cands"] if c["outcome2"] == SAT), key=lambda c: c["rank_S"])
        entry = {"group": "|".join(map(str, k)), "scope": rec["scope"], "flagged": flagged,
                 "alternative": alt["placement_code"], "alternative_rank": alt["rank_S"]}
        targets["9.1"].append(entry)
        for _, code in flagged + [("alt", alt["placement_code"])]:
            place.setdefault((k, code), set()).add("9.1")
    for pl, gl in d2["sample_groups"].items():
        for g in gl:
            p_, wl, f = g.split("|")
            k = (p_, wl, float(f))
            top = rank1(G[k])
            rep = top["outcome2"] in ("배치 불가", "미완료")
            targets["9.2"].append({"group": g, "rank1": top["placement_code"], "first_outcome": top["outcome2"],
                                   "repeatable": not rep})
            if not rep:
                place.setdefault((k, top["placement_code"]), set()).add("9.2")
    runs = []
    for (k, code), why in sorted(place.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        rid = lab[(k[0], k[1], k[2], code)]["run_id"]
        runs.append({"group": "|".join(map(str, k)), "placement_code": code, "base_run_id": rid,
                     "sets": sorted(why), "run_ids": [f"{rid}_r{i}" for i in range(2, 6)]})
    targets["placements"] = runs
    targets["n_placements"] = len(runs)
    targets["n_runs"] = 4 * len(runs)
    os.makedirs(P("confirm"), exist_ok=True)
    json.dump(targets, open(P("confirm", "targets.json"), "w"), indent=1, ensure_ascii=False)
    out["targets_summary"] = {"9.1_groups": len(targets["9.1"]), "9.2_groups": len(targets["9.2"]),
                              "placements": len(runs), "runs": 4 * len(runs)}
    json.dump(out, open(P("eval", "eval_n5.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: out[k] for k in ("groups", "key_metric", "bins", "s_first", "targets_summary", "buffer2")},
                     indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
