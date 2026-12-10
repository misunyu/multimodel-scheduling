# 2.1 모델 확인

작성 2026-12-07. Script는 `check_models.py` 이고 결과는 `check_models.json` 이다.

## 위치

- `deploy_*`: fsrr `xgboost_model/artifacts/{cpu_gpu,cpu_npu}/deploy_*_{y1,y2,y3,features,coverage}.json`.
- `gkf_*`: mobilint `xgboost_model/artifacts/gkf_cpu_{gpu,npu}_{y1,y2,y3,features,coverage}.json`. fsrr에는 없다.
- `gkf_*` 는 `train_groupkfold.py` 의 full-fit 모델이다 (`00_checks/report.md` 10번).

## (1) Rate feature split 개수

Rate feature는 이름에 `infps` 나 `load_factor` 가 들어간 9개다. 내용은 sum/mean/max × `view.infps`, `view.load_factor`, `x.infps__static_infer_sel` 이다.
Split 수는 `Booster.get_score(importance_type="weight")` 로 셌다.

| platform | target | deploy_* rate splits / 전체 | gkf_* rate splits / 전체 |
|---|---|---|---|
| cpu_gpu | y1 | 0 / 5089 | 1482 / 3690 |
| cpu_gpu | y2 | 0 / 4671 | 3810 / 8153 |
| cpu_gpu | y3 | 0 / 4743 | 1576 / 3300 |
| cpu_npu | y1 | 0 / 5597 | 2096 / 5692 |
| cpu_npu | y2 | 0 / 1811 | 2427 / 5745 |
| cpu_npu | y3 | 0 / 1694 | 2228 / 4946 |

Feature별 split 수는 `check_models.json` 의 `rate_splits_by_feature` 에 있다.

## (2) `deploy_*` 학습 data의 rate 열 분포

- `deploy_*` 와 `gkf_*` 의 `coverage.json` sha256이 같다.
  - cpu_gpu `9204ec68…`, cpu_npu `1dd4af4f…`.
  - 둘 다 rows=540, rate_factors [1, 1.5, 2, 3, 4], model set 15개다.
- 540창 data (`full_collection_540/cpu_{gpu,npu}/performance_*_full540.json`) 에는 schedule hint가 없다. `schedule file`, `schedule_file`, `schedule` 이 모두 비어 있다 (GPU 0/540, NPU 0/540).
- 같은 540창을 두 경로로 featurize했다. Rate 열 9개에서 0이 아닌 행 수는 다음과 같다.

| 경로 | GPU | NPU |
|---|---|---|
| 학습 경로 (schedule hint로 infps 조회) | 모두 0 / 540 | 모두 0 / 540 |
| gkf 경로 (`analysis_common.load_dataset(with_infps=True)`, collection YAML에서 infps 조회) | 모두 540 / 540 | 모두 540 / 540 |

- 첫 줄은 `deploy_*` 를 학습한 경로를 다시 실행한 결과다. 학습 당시의 feature 행렬 파일 자체는 저장소에 없다. 그래서 학습 경로를 다시 실행해 확인했다.

## (3) 학습 때 feature code가 rate를 넣는 방식

- `build_dataset_from_file` (`xgboost_model/deploy_selector_xgb_suite.py:403-421`; mobilint의 같은 함수와 동일) 은 다음 순서로 동작한다.
  1. 창의 schedule hint로 schedule 문서를 찾는다 (`_find_schedule`).
  2. 찾으면 `_build_infps_lookup` 으로 `(model, device) → infps` 표를 만든다.
  3. 찾지 못하면 `infps_map = None` 이다.
- `featurize_window` (`:297-317`) 는 `infps_map` 이 None이거나 key가 없으면 `infps = 0.0` 을 쓴다.
- 그 결과 `view.infps`, `view.load_factor` (= infps / capacity), `x.infps__static_infer_sel` 이 모두 0이 된다.
- Predict 경로 (`featurize_from_combo`, `:363-378`) 는 schedule의 `infps` 를 그대로 넣는다.
- mobilint `full_collection_540/scripts/analysis_common.py:1-12` docstring도 같은 내용을 적는다 ("every view.infps feature trains as 0 … a train/serve skew").

## Feature 목록 대조

| 항목 | cpu_gpu | cpu_npu |
|---|---|---|
| `gkf_*_features.json` 개수 | 37 | 37 |
| `deploy_predictor_logic.py` 경로 (`featurize_from_combo`) 가 만드는 개수 | 37 | 37 |
| 빠진 것 / 남는 것 | 없음 / 없음 | 없음 / 없음 |
| 순서 일치 | 예 | 예 |
| booster 내부 feature 이름 = features.json | 예 | 예 |
| `gkf_*` features sha256 = `deploy_*` features sha256 | 예 (`79e34d26…`) | 예 |

**판정: 일치한다.** 2단계를 계속했다.
