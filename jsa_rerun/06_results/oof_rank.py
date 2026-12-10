#!/usr/bin/env python3
"""JSA v4.3 5단계 -- Held-out 순위 분석 (`gkf_*`, 장비 없음).

물음: 학습에서 빠진 group에서, `gkf_*` 의 예측 1순위가 label 기준 1순위와 얼마나 같은가.
새 학습, 새 예측, 다운로드 없음. 입력은 모두 읽기만 한다. 출력은 이 파일 옆의
`oof_rank.csv` (group마다 한 줄) 와 `oof_rank.md` (집계표) 뿐이다.

아래 규칙은 계산 전에 적었다. 결과를 본 뒤 바꾸지 않는다.

입력
----
- repo B (읽기만): xgboost_model/full_collection_540/analysis/
  groupkfold_{gpu,npu}_oof.csv, groupkfold_{gpu,npu}_metrics.json. 경로와 sha256을 md에 적는다.
- 학습 표: `analysis_common.load_dataset(platform)` (A2 점검과 같은 import 경로:
  jsa_rerun/03_predictor_check/scratch/b_475a208/xgboost_model/full_collection_540/scripts,
  ROOT가 scratch로 바뀐 사본, 입력은 byte 동일). 쓴 scratch 입력 파일과 repo B 원본의
  sha256을 함께 적고 같은지 표시한다.

행 맞추기
---------
- OOF 행과 학습 표의 행을 `combination` 으로 맞춘다. 맞춘 행에서 `models`, `rate_factor`,
  `workload` 가 같아야 한다. `devices` 는 OOF csv에 열이 없으므로 학습 표의 값을 쓴다.
- `combination` 이 한쪽에만 있거나, 중복이거나, 위 열 중 하나라도 다르면 계산하지 않고
  md에 "확인 못 함"과 이유를 적고 끝낸다.

배치의 구분 (주의)
------------------
- 지시문은 "배치는 `devices` 로 구분한다"고 적었다. 학습 표의 `devices` 는 그 창에서 쓴
  장치의 집합이다 (값: "cpu", "gpu"/"npu", "cpu,gpu"/"cpu,npu"). Model별 장치 배정이 아니다.
  이 열로 나누면 group마다 2-3개로 묶이고 서로 다른 배정이 한 "배치"로 합쳐진다.
- 그래서 배치 key는 학습 표의 `accel_set` (가속기에 놓인 model의 정렬된 tuple) 으로 한다.
  `models` 가 group 안에서 같으므로 `accel_set` 이 model별 장치 배정을 정한다.
  `devices` 의 서로 다른 값 수도 csv에 같이 적는다 (n_devices_values).
- 같은 배치 key가 한 group에 여러 행이면 그 수를 적고, 배치별로 y1, y2, y3 (label과 예측
  각각) 를 산술평균한 뒤 점수를 계산한다.

점수 (ranking을 만든 code를 그대로)
-----------------------------------
Ranking (`jsa_rerun/01_rankings_gkf/out/ranking_*__gkf_B_b1.0.json`) 은
jsa_rerun/01_rankings_gkf/regen_rankings_gkf.py 가 만들었다.
- regen_rankings_gkf.py:87  `art = gr.generate(scenario, platform, gr.CANONICAL_ALPHA, beta)`
  (beta는 119행 `for beta in (1.0, 0.5):`, 쓰는 파일은 b1.0)
- rankings/generate_rankings.py:29-30  `CANONICAL_ALPHA = 0.3` / `CANONICAL_BETA = 1.0`
- rankings/generate_rankings.py:127-130  `dp.predict_best_combination(..., alpha=alpha, beta=beta)`
  뒤 `df.sort_values("pred_score", ascending=False)`
- deploy_predictor_logic.py:171-174
  `gen = combo_has_generative(combo_blob)`
  `y1_pred, y2_pred, y3_pred = predict_targets(model_prefix, X, with_y3=gen)`
  `score = score_combo(y1, y2, y3, gen, alpha, beta)`
- xgboost_model/deploy_selector_xgb_suite.py:730  `preds[tag] = np.clip(bst.predict(dmat), 0.0, 1.0)`
- xgboost_model/deploy_selector_xgb_suite.py:694-696
  `s = float(y1) - float(alpha) * float(y2)` / `if has_generative:` / `s += float(beta) * float(y3)`
즉 S = y1 − 0.3·y2 (+ 1.0·y3, 생성 model이 있는 set만). 예측값은 [0,1]로 clip한 값을 쓴다.
Ranking 경로는 예측값을 다시 정규화하지 않는다.

- 예측 점수: OOF csv의 y1_pred, y2_pred, y3_pred (held-out 예측). [0,1] clip을 적용한다
  (OOF는 predict_booster(clip=True) 로 이미 clip됨; clip으로 바뀐 값의 수를 적는다).
- Label 점수: OOF csv의 y1_meas, y2_meas, y3_meas. 이 값은 학습 target 정규화
  (deploy_selector_xgb_suite.py:425-476 `_normalize_targets`, group (models, workload, rate):
  y1, y3 = F/Fmax, y2 = min-max) 를 거친 label이다. 학습 표에서 다시 정규화한 값과의
  최대 절대 차를 적는다 (대조만; 계산에는 OOF csv의 값을 쓴다).
- y3 항: has_gen (OOF csv) 이 참인 group에만 넣는다. has_gen은 group 안에서 같아야 하며,
  ranking code의 `combo_has_generative` (registry kind가 llm/vlm) 와 같은지 대조해 적는다.
  y3_valid가 거짓인 행의 label y3는 csv에 저장된 값을 그대로 쓴다 (train_groupkfold의
  s_meas와 같은 처리). 그런 행의 수를 적는다.

동점 규칙
---------
- 허용치 TOL = 1e-9 (analysis_common.ranking_metrics의 동점 허용치와 같다).
- Label 1위 집합: label 점수 ≥ (group 최대 label 점수 − TOL) 인 배치 전부.
- 예측 순서: 예측 점수 내림차순. 예측 점수 차가 TOL 이하인 배치끼리는 배치 key 문자열
  오름차순으로 순서를 정한다. 예측 1위가 2위와 TOL 이내로 같은 group의 수를 적는다.
- 1순위 일치: 예측 순서 1번 배치가 label 1위 집합에 있으면 일치.
- 점수 차: (group 최대 label 점수) − (예측 1번 배치의 label 점수). 일치면 0 이하가 TOL 수준이다.
- 점수 차 / label 범위: 범위 = group label 점수의 최대 − 최소. 범위 ≤ TOL 이면 "해당 없음".
- Top-5 포함: 서로 다른 배치 수 > 5 인 group에서만. Label 1위 집합의 배치 중 하나라도 예측
  순서 1-5번 안에 있으면 포함. 배치 수 ≤ 5 이면 "해당 없음".

집계
----
- 1순위 일치율 = 일치 group 수 / group 수. Top-5 포함률 = 포함 group 수 / (배치 수 > 5 인
  group 수). 점수 차는 중앙값과 최댓값 (모든 group). 점수 차/범위는 범위 > TOL 인 group만
  (분모를 적는다). 중앙값은 numpy.median (짝수 개면 가운데 두 값의 평균).
- 나눔: platform별, 서로 다른 배치 수별, rate_factor별, model set별 (platform마다).
  Model set은 불일치가 한 번이라도 있는 set의 수를 platform마다, 그리고 두 platform을 합해
  (어느 한쪽이라도 불일치) 적는다.
- metrics.json의 target별 오차 지표 (oof_spearman_pooled, oof_mae, group_spearman_mean,
  n_rows_evaluated) 와 ranking 항목 (n_groups, top1, top5, group_spearman_mean) 을 저장된 값
  그대로 옮긴다. metrics.json의 top5는 모든 group을 분모로 한다 (위의 top-5 정의와 분모가 다르다).

표현: "기존 label 기준", "평가한 조건 (group) 에서의 비율", "순위 오차". 판정과 해석은 붙이지 않는다.
"""
import sys
sys.dont_write_bytecode = True  # 읽기만 하는 scratch / repo 디렉터리에 __pycache__ 를 만들지 않는다

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FSRR = HERE.parents[1]
MOB = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")
ANA = MOB / "xgboost_model/full_collection_540/analysis"
SCR = FSRR / "jsa_rerun/03_predictor_check/scratch/b_475a208"
sys.path.insert(0, str(SCR / "xgboost_model/full_collection_540/scripts"))
import analysis_common as ac  # noqa: E402  (scratch 사본, 읽기만)

ALPHA, BETA, TOL = 0.3, 1.0, 1e-9
PLATFORMS = ("gpu", "npu")
ACCEL = {"gpu": "gpu", "npu": "npu"}
NA = "해당 없음"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def score(y1, y2, y3, gen):
    y1, y2, y3 = (np.asarray(v, float) for v in (y1, y2, y3))
    s = y1 - ALPHA * y2
    return s + BETA * y3 if gen else s


def fmt(x, nd=4):
    return NA if x is None else f"{x:.{nd}f}"


def ratio(n, d):
    return f"{n}/{d}" + (f" ({n / d:.3f})" if d else "")


# ------------------------------------------------------------------ inputs
inputs = []
for pl in PLATFORMS:
    for nm in (f"groupkfold_{pl}_oof.csv", f"groupkfold_{pl}_metrics.json"):
        inputs.append(("repo B OOF/metrics", ANA / nm, sha(ANA / nm)))
scratch_used = [
    "xgboost_model/full_collection_540/scripts/analysis_common.py",
    "xgboost_model/deploy_selector_xgb_suite.py",
    "xgboost_model/full_collection_540/cpu_gpu/performance_gpu_full540.json",
    "xgboost_model/full_collection_540/cpu_npu/performance_npu_full540.json",
    "xgboost_model/schedules/collection/collect_cpu_gpu.yaml",
    "xgboost_model/schedules/collection/collect_cpu_npu.yaml",
    "xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json",
    "xgboost_model/artifacts/deploy_cpu_gpu_features.json",
    "model_registry.py",
]
scratch_rows = []
for rel in scratch_used:
    s1 = sha(SCR / rel)
    s2 = sha(MOB / rel) if (MOB / rel).exists() else None
    scratch_rows.append((rel, s1, s2))

# analysis_common.py: scratch 사본과 repo B 현재 파일의 차이가 어느 함수에 있는지 (기록만)
import difflib  # noqa: E402
_a = (MOB / scratch_used[0]).read_text().splitlines()
_b = (SCR / scratch_used[0]).read_text().splitlines()


def _enclosing(lines, i):
    for j in range(min(i, len(lines) - 1), -1, -1):
        if lines[j].startswith("def ") or lines[j].startswith("ROOT"):
            return lines[j].split("(")[0].replace("def ", "").split(" =")[0]
    return "(module)"


ac_diff = set()
for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, _a, _b).get_opcodes():
    if tag != "equal":
        ac_diff.add(_enclosing(_b, j1) if j2 > j1 else _enclosing(_a, i1))
ac_diff = sorted(ac_diff)

# ranking-code files quoted in the docstring
code_files = ["jsa_rerun/01_rankings_gkf/regen_rankings_gkf.py", "rankings/generate_rankings.py",
              "deploy_predictor_logic.py", "xgboost_model/deploy_selector_xgb_suite.py"]
code_rows = [(c, sha(FSRR / c)) for c in code_files]

import model_registry as _reg_scr  # noqa: E402  (scratch ROOT의 model_registry, analysis_common이 path에 넣음)


def kind(m):
    return _reg_scr.kind_of(m)


# ------------------------------------------------------------------ load + match
stop_reasons = []
checks = {}
G = []  # per-group rows
metrics = {}
for pl in PLATFORMS:
    oof = pd.read_csv(ANA / f"groupkfold_{pl}_oof.csv", comment="#")
    metrics[pl] = json.load(open(ANA / f"groupkfold_{pl}_metrics.json"))
    X, Y, M = ac.load_dataset(pl)
    ck = {"oof_rows": int(len(oof)), "table_rows": int(len(M))}
    if not oof["combination"].is_unique or not M["combination"].is_unique:
        stop_reasons.append(f"{pl}: combination 중복 (oof unique={oof['combination'].is_unique}, "
                            f"table unique={M['combination'].is_unique})")
        continue
    only_o = set(oof["combination"]) - set(M["combination"])
    only_m = set(M["combination"]) - set(oof["combination"])
    if only_o or only_m:
        stop_reasons.append(f"{pl}: combination이 한쪽에만 있음 (oof만 {len(only_o)}, 표만 {len(only_m)})")
        continue
    Mi = M.set_index("combination").loc[oof["combination"]].reset_index()
    for col in ("models", "workload"):
        bad = int((Mi[col].astype(str).values != oof[col].astype(str).values).sum())
        if bad:
            stop_reasons.append(f"{pl}: {col} 불일치 {bad}행")
    badr = int((~np.isclose(Mi["rate_factor"].astype(float).values,
                            oof["rate_factor"].astype(float).values, rtol=0, atol=1e-12)).sum())
    if badr:
        stop_reasons.append(f"{pl}: rate_factor 불일치 {badr}행")
    if stop_reasons:
        continue
    oof["devices"] = Mi["devices"].values
    oof["accel_set"] = Mi["accel_set"].values
    oof["place"] = [f"{ACCEL[pl]}:" + ("+".join(a) if len(a) else "-") for a in oof["accel_set"]]

    # label consistency vs re-normalized training table (record only)
    Yn = ac.normalize_targets(Y, M).set_index(M["combination"]).loc[oof["combination"]]
    ck["label_vs_table_maxabs"] = {
        t: float(np.max(np.abs(Yn[c].values - oof[f"{t}_meas"].values)))
        for t, c in ac.TARGETS}
    # normalization group vs CV group
    g = oof.groupby(["models", "rate_factor"])
    ck["cv_groups"] = int(g.ngroups)
    ck["workloads_per_cv_group_max"] = int(g["workload"].nunique().max())
    # clip
    nclip = 0
    for t in ("y1", "y2", "y3"):
        v = oof[f"{t}_pred"].values.astype(float)
        nclip += int(((v < 0) | (v > 1)).sum())
        oof[f"{t}_pred"] = np.clip(v, 0.0, 1.0)
    ck["pred_values_changed_by_clip"] = nclip
    ck["has_gen_not_const_groups"] = int((g["has_gen"].nunique() > 1).sum())
    reg_gen = oof["models"].map(lambda s: any(kind(m) in ("llm", "vlm") for m in s.split(",")))
    ck["has_gen_vs_registry_mismatch_rows"] = int((reg_gen.values != oof["has_gen"].astype(bool).values).sum())
    ck["rows_has_gen_y3_invalid"] = int((oof["has_gen"].astype(bool) & ~oof["y3_valid"].astype(bool)).sum())
    ck["groups_with_has_gen_y3_invalid"] = int(
        (oof["has_gen"].astype(bool) & ~oof["y3_valid"].astype(bool)).groupby(
            [oof["models"], oof["rate_factor"]]).any().sum())
    ck["devices_values"] = sorted(oof["devices"].unique().tolist())
    checks[pl] = ck

    for (models, rf), d in g:
        gen = bool(d["has_gen"].iloc[0])
        agg = d.groupby("place").agg(
            n=("combination", "size"),
            y1m=("y1_meas", "mean"), y2m=("y2_meas", "mean"), y3m=("y3_meas", "mean"),
            y1p=("y1_pred", "mean"), y2p=("y2_pred", "mean"), y3p=("y3_pred", "mean"))
        agg = agg.reset_index()
        agg["s_lab"] = score(agg.y1m, agg.y2m, agg.y3m, gen)
        agg["s_pred"] = score(agg.y1p, agg.y2p, agg.y3p, gen)
        n_pl = len(agg)
        n_dup = int(len(d) - n_pl)
        lab_max, lab_min = float(agg.s_lab.max()), float(agg.s_lab.min())
        lab_top = set(agg.place[agg.s_lab >= lab_max - TOL])
        # predicted order: score desc; within TOL ties -> place string asc
        pv = agg.s_pred.values
        order = sorted(range(n_pl), key=lambda i: (-pv[i], agg.place.iloc[i]))
        # make TOL-ties deterministic: group consecutive within TOL and sort by place
        ordered = []
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and pv[order[i]] - pv[order[j]] <= TOL:
                j += 1
            ordered += sorted(order[i:j], key=lambda k: agg.place.iloc[k])
            i = j
        pred_places = [agg.place.iloc[k] for k in ordered]
        pred_top = pred_places[0]
        pred_tie = n_pl > 1 and (pv[ordered[0]] - pv[ordered[1]] <= TOL)
        match = pred_top in lab_top
        gap = lab_max - float(agg.s_lab[agg.place == pred_top].iloc[0])
        rng = lab_max - lab_min
        gap_n = (gap / rng) if rng > TOL else None
        rank_of_lab_top = min(pred_places.index(p) + 1 for p in lab_top)
        top5 = (rank_of_lab_top <= 5) if n_pl > 5 else None
        G.append({
            "platform": pl, "models": models, "rate_factor": float(rf),
            "fold": int(d["fold"].iloc[0]), "has_gen": gen, "n_rows": int(len(d)),
            "n_placements": n_pl, "n_duplicate_rows": n_dup,
            "n_devices_values": int(d["devices"].nunique()),
            "n_rows_y3_invalid_with_gen": int((d["has_gen"].astype(bool) & ~d["y3_valid"].astype(bool)).sum()),
            "label_top_n": len(lab_top), "label_top": "|".join(sorted(lab_top)),
            "pred_top": pred_top, "pred_top1_tie": pred_tie, "top1_match": match,
            "label_score_max": lab_max, "label_score_of_pred_top": lab_max - gap,
            "score_gap": gap, "label_range": rng, "score_gap_over_range": gap_n,
            "pred_rank_of_label_top": rank_of_lab_top, "top5_included": top5,
        })

# ------------------------------------------------------------------ outputs
md = []
md.append("# Held-out 순위 분석 (`gkf_*`, 기존 label 기준)\n")
md.append("Script: `jsa_rerun/06_results/oof_rank.py`. 계산 규칙과 동점 규칙은 script 머리말에 있다.\n")
md.append("## 입력\n")
md.append("| 구분 | 경로 | sha256 |")
md.append("|---|---|---|")
for k, p, s in inputs:
    md.append(f"| {k} | `{p}` | `{s}` |")
md.append("\n학습 표 (`analysis_common.load_dataset()`, scratch 사본). Scratch 파일과 repo B 원본의 sha256:\n")
md.append("| 파일 (상대 경로) | scratch sha256 | repo B sha256 | 같음 |")
md.append("|---|---|---|---|")
for rel, s1, s2 in scratch_rows:
    md.append(f"| `{rel}` | `{s1}` | `{s2}` | {'예' if s1 == s2 else '아니오'} |")
md.append(f"\n- `analysis_common.py` 의 scratch 사본과 repo B 현재 파일이 다른 곳: {', '.join(ac_diff)}. "
          + ("이 분석이 쓴 함수 (`load_dataset`, `normalize_targets`, `infps_map_for`, `load_windows`, "
             "`load_schedule_doc`) 는 이 목록에 없다."
             if not set(ac_diff) & {"load_dataset", "normalize_targets", "infps_map_for", "load_windows",
                                    "load_schedule_doc"}
             else "이 분석이 쓴 함수가 이 목록에 있다."))
md.append("\n점수 식을 읽은 code (작업 저장소):\n")
md.append("| 파일 | sha256 |")
md.append("|---|---|")
for c, s in code_rows:
    md.append(f"| `{c}` | `{s}` |")

if stop_reasons:
    md.append("\n## 결과\n")
    md.append("확인 못 함. OOF 행을 학습 표의 행과 맞출 수 없다.\n")
    for r in stop_reasons:
        md.append(f"- {r}")
    (HERE / "oof_rank.md").write_text("\n".join(md) + "\n")
    print("STOP:", stop_reasons)
    sys.exit(1)

df = pd.DataFrame(G)
cols = list(df.columns)
with open(HERE / "oof_rank.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    for r in G:
        row = []
        for c in cols:
            v = r[c]
            if c == "score_gap_over_range" and v is None:
                v = NA
            elif c == "top5_included" and v is None:
                v = NA + " (배치 5개 이하)"
            elif isinstance(v, float):
                v = repr(v)
            row.append(v)
        w.writerow(row)

md.append("\n## 행 맞추기와 대조\n")
md.append("| 항목 | gpu | npu |")
md.append("|---|---|---|")
rows_ck = [
    ("OOF 행 수 / 학습 표 행 수", lambda c: f"{c['oof_rows']} / {c['table_rows']}"),
    ("`combination` 으로 맞춘 뒤 `models`, `rate_factor`, `workload` 불일치", lambda c: "0"),
    ("CV group 수 `(models, rate_factor)`", lambda c: str(c["cv_groups"])),
    ("CV group 안의 `workload` 종류 수 (최대)", lambda c: str(c["workloads_per_cv_group_max"])),
    ("학습 표의 `devices` 값", lambda c: ", ".join(c["devices_values"])),
    ("Label (OOF csv) − 학습 표 재정규화, 최대 절대 차 y1 / y2 / y3",
     lambda c: " / ".join(f"{c['label_vs_table_maxabs'][t]:.3g}" for t in ("y1", "y2", "y3"))),
    ("Clip으로 바뀐 예측값 수", lambda c: str(c["pred_values_changed_by_clip"])),
    ("`has_gen` 이 group 안에서 다른 group 수", lambda c: str(c["has_gen_not_const_groups"])),
    ("`has_gen` 과 registry kind (llm/vlm) 의 불일치 행", lambda c: str(c["has_gen_vs_registry_mismatch_rows"])),
    ("`has_gen` 참이고 `y3_valid` 거짓인 행 (group)",
     lambda c: f"{c['rows_has_gen_y3_invalid']} ({c['groups_with_has_gen_y3_invalid']})"),
]
for name, f in rows_ck:
    md.append(f"| {name} | {f(checks['gpu'])} | {f(checks['npu'])} |")
ndup = int(df.n_duplicate_rows.sum())
md.append("")
md.append("- 배치 key: 지시문의 `devices` 는 학습 표에서 \"그 창에서 쓴 장치의 집합\"이다 (위 표의 값). "
          "Model별 장치 배정을 구분하지 못한다. 그래서 배치는 `accel_set` (가속기에 놓인 model의 목록) 으로 구분했다. "
          "`devices` 로 나눈 값은 계산하지 않았다 (확인 못 함: `devices` 는 배치를 구분하지 않는다).")
md.append(f"- 같은 배치가 한 group에 여러 행인 경우: {ndup}행"
          + (" (배치별 평균으로 합쳤다)." if ndup else ". 평균으로 합친 배치는 없다."))
md.append(f"- 예측 1위가 2위와 동점 (차 ≤ {TOL:g}) 인 group: {int(df.pred_top1_tie.sum())}개.")
md.append(f"- Label 1위가 동점인 group (1위 배치 2개 이상): {int((df.label_top_n > 1).sum())}개.")


def agg_rows(sub):
    n = len(sub)
    m = int(sub.top1_match.sum())
    gaps = sub.score_gap.values
    gn = [v for v in sub.score_gap_over_range if v is not None and not (isinstance(v, float) and np.isnan(v))]
    t5 = sub[sub.n_placements > 5]
    t5n = int(sum(bool(v) for v in t5.top5_included))
    return {
        "top1": ratio(m, n),
        "gap_med": f"{np.median(gaps):.4f}", "gap_max": f"{np.max(gaps):.4f}",
        "gapn_med": f"{np.median(gn):.4f}" if gn else NA, "gapn_max": f"{np.max(gn):.4f}" if gn else NA,
        "gapn_n": len(gn),
        "top5": ratio(t5n, len(t5)) if len(t5) else NA,
    }


HDR = ("| {k} | 1순위 일치 | 점수 차 중앙값 | 점수 차 최댓값 | 점수 차/범위 중앙값 | 점수 차/범위 최댓값 "
       "| 점수 차/범위의 분모 | Top-5 포함 (배치 > 5) |")
SEP = "|---|---|---|---|---|---|---|---|"


def table(title, key, groups):
    md.append(f"\n## {title}\n")
    md.append(HDR.format(k=key))
    md.append(SEP)
    for lab, sub in groups:
        a = agg_rows(sub)
        md.append(f"| {lab} | {a['top1']} | {a['gap_med']} | {a['gap_max']} | {a['gapn_med']} "
                  f"| {a['gapn_max']} | {a['gapn_n']} | {a['top5']} |")


table("전체 (두 platform 합)", "범위", [("gpu + npu", df)])
table("Platform별", "platform", [(pl, df[df.platform == pl]) for pl in PLATFORMS])
table("서로 다른 배치 수별", "platform, 배치 수",
      [(f"{pl}, {k}", df[(df.platform == pl) & (df.n_placements == k)])
       for pl in PLATFORMS for k in sorted(df.n_placements.unique())]
      + [(f"합, {k}", df[df.n_placements == k]) for k in sorted(df.n_placements.unique())])
table("`rate_factor` 별", "platform, rate_factor",
      [(f"{pl}, {rf:g}", df[(df.platform == pl) & (df.rate_factor == rf)])
       for pl in PLATFORMS for rf in sorted(df.rate_factor.unique())]
      + [(f"합, {rf:g}", df[df.rate_factor == rf]) for rf in sorted(df.rate_factor.unique())])

md.append("\n## Model set별\n")
md.append("| model set | 배치 수 | gpu 1순위 일치 | gpu 점수 차 최댓값 | npu 1순위 일치 | npu 점수 차 최댓값 |")
md.append("|---|---|---|---|---|---|")
for ms in sorted(df.models.unique(), key=lambda s: (len(s.split(",")), s)):
    cells = []
    for pl in PLATFORMS:
        sub = df[(df.platform == pl) & (df.models == ms)]
        cells += [ratio(int(sub.top1_match.sum()), len(sub)), f"{sub.score_gap.max():.4f}"]
    npl = sorted(df[df.models == ms].n_placements.unique())
    md.append(f"| `{ms}` | {','.join(str(x) for x in npl)} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
nsets = df.models.nunique()
mis = {pl: set(df[(df.platform == pl) & (~df.top1_match)].models) for pl in PLATFORMS}
md.append("")
md.append(f"- 불일치가 한 번이라도 있는 model set: gpu {len(mis['gpu'])}/{nsets}, npu {len(mis['npu'])}/{nsets}, "
          f"두 platform 합 (어느 한쪽이라도) {len(mis['gpu'] | mis['npu'])}/{nsets}.")

md.append("\n## `metrics.json` 의 값 (그대로 옮김)\n")
md.append("| platform | target | oof_spearman_pooled | oof_mae | group_spearman_mean | n_rows_evaluated |")
md.append("|---|---|---|---|---|---|")
for pl in PLATFORMS:
    for t in ("y1", "y2", "y3"):
        x = metrics[pl]["targets"][t]
        md.append(f"| {pl} | {t} | {x['oof_spearman_pooled']!r} | {x['oof_mae']!r} "
                  f"| {x['group_spearman_mean']!r} | {x['n_rows_evaluated']!r} |")
md.append("")
md.append("| platform | ranking.n_groups | ranking.top1 | ranking.top5 | ranking.group_spearman_mean |")
md.append("|---|---|---|---|---|")
for pl in PLATFORMS:
    r = metrics[pl]["ranking"]
    md.append(f"| {pl} | {r['n_groups']!r} | {r['top1']!r} | {r['top5']!r} | {r['group_spearman_mean']!r} |")
md.append("")
for pl in PLATFORMS:
    r = metrics[pl]["ranking"]
    sub = df[df.platform == pl]
    same = abs(r["top1"] * r["n_groups"] - int(sub.top1_match.sum())) < 1e-6 and r["n_groups"] == len(sub)
    md.append(f"- {pl}: 이 분석의 1순위 일치 {int(sub.top1_match.sum())}/{len(sub)}, "
              f"`metrics.json` 의 top1 × n_groups = {r['top1'] * r['n_groups']:.6g}/{r['n_groups']}. "
              f"{'같다' if same else '다르다'}.")
md.append("- `metrics.json` 의 top5는 모든 group을 분모로 한다. 위 표의 Top-5 포함은 배치가 5개를 넘는 group만 분모로 한다.")

md.append("\n## 표 읽는 법 (모든 표에 해당)\n")
md.append("- 모든 값은 기존 label 기준이다. Label에는 `03_predictor_check/predictor_data_check.md` 의 부하 미달이 들어 있다.")
md.append(f"- 비율은 평가한 조건 (group) 에서의 비율이다. Group {len(df)}개는 두 platform의 합이다 "
          f"(platform마다 {len(df) // 2}개). 같은 model set이 여러 rate로 들어 있다.")
md.append("- Held-out의 단위는 `(models, rate_factor)` 다. 같은 model set의 다른 rate는 학습에 들어 있다.")
md.append("- 이 분석에는 SLO 판정이 없다. 1순위 불일치는 순위 오차다.")
md.append("- 점수 차는 label 점수 (S = y1 − 0.3·y2 + 1.0·y3[생성 set만], group 안 정규화 label) 의 차다. "
          "Group마다 정규화가 다르므로 group 사이의 점수 크기는 같은 척도가 아니다.")

(HERE / "oof_rank.md").write_text("\n".join(md) + "\n")
print("wrote", HERE / "oof_rank.csv", HERE / "oof_rank.md")
print(json.dumps(checks, indent=1, default=str))
