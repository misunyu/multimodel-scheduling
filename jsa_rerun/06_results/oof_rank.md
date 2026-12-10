# Held-out 순위 분석 (`gkf_*`, 기존 label 기준)

Script: `jsa_rerun/06_results/oof_rank.py`. 계산 규칙과 동점 규칙은 script 머리말에 있다.

## 입력

| 구분 | 경로 | sha256 |
|---|---|---|
| repo B OOF/metrics | `/home/msyu/PycharmProjects/multimodel-scheduling-mobilint/xgboost_model/full_collection_540/analysis/groupkfold_gpu_oof.csv` | `2e10bbead96a997132fb1571c95fe62d8fb257231aaaf78fa88476a656738ed0` |
| repo B OOF/metrics | `/home/msyu/PycharmProjects/multimodel-scheduling-mobilint/xgboost_model/full_collection_540/analysis/groupkfold_gpu_metrics.json` | `5f1b48849523ec171d8684cbc53d489fc89cb9d01e84e6801748ba3af9ff1998` |
| repo B OOF/metrics | `/home/msyu/PycharmProjects/multimodel-scheduling-mobilint/xgboost_model/full_collection_540/analysis/groupkfold_npu_oof.csv` | `7c65760df3ac1afd9e70ae01ad20ea5fea50f01196b35215386847d13aec87d3` |
| repo B OOF/metrics | `/home/msyu/PycharmProjects/multimodel-scheduling-mobilint/xgboost_model/full_collection_540/analysis/groupkfold_npu_metrics.json` | `0040264e8c84b99d269a41fd0dc7ec598d6ae5ae31633c830e08c53b9ef72199` |

학습 표 (`analysis_common.load_dataset()`, scratch 사본). Scratch 파일과 repo B 원본의 sha256:

| 파일 (상대 경로) | scratch sha256 | repo B sha256 | 같음 |
|---|---|---|---|
| `xgboost_model/full_collection_540/scripts/analysis_common.py` | `5a7f4feea2e951916af908b97731a3fde7313adc08d0e126796d8f5f072ca023` | `cb5c9772e0d5e7b1664e530880733440ab87ae943ee96a5991f5fb5ffe71fa10` | 아니오 |
| `xgboost_model/deploy_selector_xgb_suite.py` | `ee80caf0b939058643b89f55c4a783f0acbead4ae445de2480ec8286891e5532` | `ee80caf0b939058643b89f55c4a783f0acbead4ae445de2480ec8286891e5532` | 예 |
| `xgboost_model/full_collection_540/cpu_gpu/performance_gpu_full540.json` | `813c915250bc924308223211770639e1ffc89b78665cfbb7c916acd837ed6a9d` | `813c915250bc924308223211770639e1ffc89b78665cfbb7c916acd837ed6a9d` | 예 |
| `xgboost_model/full_collection_540/cpu_npu/performance_npu_full540.json` | `0fbf775ae5b59cf8a4b778115226334922a158e2db4a1179780e7480073e83d8` | `0fbf775ae5b59cf8a4b778115226334922a158e2db4a1179780e7480073e83d8` | 예 |
| `xgboost_model/schedules/collection/collect_cpu_gpu.yaml` | `db65e8ee56f1708a14957879336e9bf57b19ec762357e73e64871244d4a92d57` | `db65e8ee56f1708a14957879336e9bf57b19ec762357e73e64871244d4a92d57` | 예 |
| `xgboost_model/schedules/collection/collect_cpu_npu.yaml` | `bd6c9c2f72a4e7699ca716424db4fbb5ccd1fc07d5b7d3678430b8aed5001d6d` | `bd6c9c2f72a4e7699ca716424db4fbb5ccd1fc07d5b7d3678430b8aed5001d6d` | 예 |
| `xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json` | `7fec0eea36e9eb98700b87e908475e908d8b5dd23f602459fb56e85da8ba1d1b` | `7fec0eea36e9eb98700b87e908475e908d8b5dd23f602459fb56e85da8ba1d1b` | 예 |
| `xgboost_model/artifacts/deploy_cpu_gpu_features.json` | `79e34d26dbfe30a27f8a929eb52236b2afc34309638f50b15c7ca86aba2c5584` | `79e34d26dbfe30a27f8a929eb52236b2afc34309638f50b15c7ca86aba2c5584` | 예 |
| `model_registry.py` | `d66c50f684c80ef152a9ac333d30bf228524605e9997b85f0cd4f02a53e15fb5` | `d66c50f684c80ef152a9ac333d30bf228524605e9997b85f0cd4f02a53e15fb5` | 예 |

- `analysis_common.py` 의 scratch 사본과 repo B 현재 파일이 다른 곳: ROOT, cv_select_params, predict_booster, train_booster. 이 분석이 쓴 함수 (`load_dataset`, `normalize_targets`, `infps_map_for`, `load_windows`, `load_schedule_doc`) 는 이 목록에 없다.

점수 식을 읽은 code (작업 저장소):

| 파일 | sha256 |
|---|---|
| `jsa_rerun/01_rankings_gkf/regen_rankings_gkf.py` | `b7f2b596716fbe5e213aaeeeba4d48ac237628b41c95b58ac071d2e43612003f` |
| `rankings/generate_rankings.py` | `ff6a1560a365b1c4b7c11cb9c92b7a79e87479a27f18f278ba75b5cd342f6b1f` |
| `deploy_predictor_logic.py` | `6b5c3ac097c2979cfaeae195a3777f3d18131392548cc60b2638a596e9ac2bf2` |
| `xgboost_model/deploy_selector_xgb_suite.py` | `ee80caf0b939058643b89f55c4a783f0acbead4ae445de2480ec8286891e5532` |

## 행 맞추기와 대조

| 항목 | gpu | npu |
|---|---|---|
| OOF 행 수 / 학습 표 행 수 | 540 / 540 | 540 / 540 |
| `combination` 으로 맞춘 뒤 `models`, `rate_factor`, `workload` 불일치 | 0 | 0 |
| CV group 수 `(models, rate_factor)` | 45 | 45 |
| CV group 안의 `workload` 종류 수 (최대) | 1 | 1 |
| 학습 표의 `devices` 값 | cpu, cpu,gpu, gpu | cpu, cpu,npu, npu |
| Label (OOF csv) − 학습 표 재정규화, 최대 절대 차 y1 / y2 / y3 | 1.11e-16 / 1.11e-16 / 1.11e-16 | 1.11e-16 / 1.11e-16 / 1.11e-16 |
| Clip으로 바뀐 예측값 수 | 0 | 0 |
| `has_gen` 이 group 안에서 다른 group 수 | 0 | 0 |
| `has_gen` 과 registry kind (llm/vlm) 의 불일치 행 | 0 | 0 |
| `has_gen` 참이고 `y3_valid` 거짓인 행 (group) | 12 (3) | 12 (3) |

- 배치 key: 지시문의 `devices` 는 학습 표에서 "그 창에서 쓴 장치의 집합"이다 (위 표의 값). Model별 장치 배정을 구분하지 못한다. 그래서 배치는 `accel_set` (가속기에 놓인 model의 목록) 으로 구분했다. `devices` 로 나눈 값은 계산하지 않았다 (확인 못 함: `devices` 는 배치를 구분하지 않는다).
- 같은 배치가 한 group에 여러 행인 경우: 0행. 평균으로 합친 배치는 없다.
- 예측 1위가 2위와 동점 (차 ≤ 1e-09) 인 group: 0개.
- Label 1위가 동점인 group (1위 배치 2개 이상): 0개.

## 전체 (두 platform 합)

| 범위 | 1순위 일치 | 점수 차 중앙값 | 점수 차 최댓값 | 점수 차/범위 중앙값 | 점수 차/범위 최댓값 | 점수 차/범위의 분모 | Top-5 포함 (배치 > 5) |
|---|---|---|---|---|---|---|---|
| gpu + npu | 81/90 (0.900) | 0.0000 | 0.1665 | 0.0000 | 0.1048 | 90 | 78/78 (1.000) |

## Platform별

| platform | 1순위 일치 | 점수 차 중앙값 | 점수 차 최댓값 | 점수 차/범위 중앙값 | 점수 차/범위 최댓값 | 점수 차/범위의 분모 | Top-5 포함 (배치 > 5) |
|---|---|---|---|---|---|---|---|
| gpu | 42/45 (0.933) | 0.0000 | 0.1441 | 0.0000 | 0.0762 | 45 | 39/39 (1.000) |
| npu | 39/45 (0.867) | 0.0000 | 0.1665 | 0.0000 | 0.1048 | 45 | 39/39 (1.000) |

## 서로 다른 배치 수별

| platform, 배치 수 | 1순위 일치 | 점수 차 중앙값 | 점수 차 최댓값 | 점수 차/범위 중앙값 | 점수 차/범위 최댓값 | 점수 차/범위의 분모 | Top-5 포함 (배치 > 5) |
|---|---|---|---|---|---|---|---|
| gpu, 4 | 6/6 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 6 | 해당 없음 |
| gpu, 8 | 21/21 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 21 | 21/21 (1.000) |
| gpu, 16 | 9/9 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 9 | 9/9 (1.000) |
| gpu, 20 | 2/3 (0.667) | 0.0000 | 0.1441 | 0.0000 | 0.0762 | 3 | 3/3 (1.000) |
| gpu, 24 | 4/6 (0.667) | 0.0000 | 0.0847 | 0.0000 | 0.0483 | 6 | 6/6 (1.000) |
| npu, 4 | 6/6 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 6 | 해당 없음 |
| npu, 8 | 17/21 (0.810) | 0.0000 | 0.1665 | 0.0000 | 0.1048 | 21 | 21/21 (1.000) |
| npu, 16 | 8/9 (0.889) | 0.0000 | 0.1425 | 0.0000 | 0.1001 | 9 | 9/9 (1.000) |
| npu, 20 | 3/3 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3 | 3/3 (1.000) |
| npu, 24 | 5/6 (0.833) | 0.0000 | 0.1284 | 0.0000 | 0.0811 | 6 | 6/6 (1.000) |
| 합, 4 | 12/12 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 12 | 해당 없음 |
| 합, 8 | 38/42 (0.905) | 0.0000 | 0.1665 | 0.0000 | 0.1048 | 42 | 42/42 (1.000) |
| 합, 16 | 17/18 (0.944) | 0.0000 | 0.1425 | 0.0000 | 0.1001 | 18 | 18/18 (1.000) |
| 합, 20 | 5/6 (0.833) | 0.0000 | 0.1441 | 0.0000 | 0.0762 | 6 | 6/6 (1.000) |
| 합, 24 | 9/12 (0.750) | 0.0000 | 0.1284 | 0.0000 | 0.0811 | 12 | 12/12 (1.000) |

## `rate_factor` 별

| platform, rate_factor | 1순위 일치 | 점수 차 중앙값 | 점수 차 최댓값 | 점수 차/범위 중앙값 | 점수 차/범위 최댓값 | 점수 차/범위의 분모 | Top-5 포함 (배치 > 5) |
|---|---|---|---|---|---|---|---|
| gpu, 1 | 14/14 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14 | 13/13 (1.000) |
| gpu, 1.5 | 4/4 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4 | 4/4 (1.000) |
| gpu, 2 | 12/15 (0.800) | 0.0000 | 0.1441 | 0.0000 | 0.0762 | 15 | 13/13 (1.000) |
| gpu, 3 | 11/11 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11 | 9/9 (1.000) |
| gpu, 4 | 1/1 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1 | 해당 없음 |
| npu, 1 | 13/14 (0.929) | 0.0000 | 0.0684 | 0.0000 | 0.0412 | 14 | 13/13 (1.000) |
| npu, 1.5 | 4/4 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4 | 4/4 (1.000) |
| npu, 2 | 12/15 (0.800) | 0.0000 | 0.1665 | 0.0000 | 0.1048 | 15 | 13/13 (1.000) |
| npu, 3 | 9/11 (0.818) | 0.0000 | 0.1425 | 0.0000 | 0.1001 | 11 | 9/9 (1.000) |
| npu, 4 | 1/1 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1 | 해당 없음 |
| 합, 1 | 27/28 (0.964) | 0.0000 | 0.0684 | 0.0000 | 0.0412 | 28 | 26/26 (1.000) |
| 합, 1.5 | 8/8 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 8 | 8/8 (1.000) |
| 합, 2 | 24/30 (0.800) | 0.0000 | 0.1665 | 0.0000 | 0.1048 | 30 | 26/26 (1.000) |
| 합, 3 | 20/22 (0.909) | 0.0000 | 0.1425 | 0.0000 | 0.1001 | 22 | 18/18 (1.000) |
| 합, 4 | 2/2 (1.000) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2 | 해당 없음 |

## Model set별

| model set | 배치 수 | gpu 1순위 일치 | gpu 점수 차 최댓값 | npu 1순위 일치 | npu 점수 차 최댓값 |
|---|---|---|---|---|---|
| `resnet50,yolo11s` | 4 | 3/3 (1.000) | 0.0000 | 3/3 (1.000) | 0.0000 |
| `llama1b,resnet50,yolo11s` | 8 | 3/3 (1.000) | 0.0000 | 3/3 (1.000) | 0.0000 |
| `mobilenet_v2,resnet50,yolo11s` | 8 | 3/3 (1.000) | 0.0000 | 3/3 (1.000) | 0.0000 |
| `qwen2_vl,resnet50,yolo11s` | 4 | 3/3 (1.000) | 0.0000 | 3/3 (1.000) | 0.0000 |
| `llama1b,qwen2_vl,resnet50,yolo11l` | 8 | 3/3 (1.000) | 0.0000 | 2/3 (0.667) | 0.0800 |
| `llama1b,qwen2_vl,resnet50,yolo11m` | 8 | 3/3 (1.000) | 0.0000 | 1/3 (0.333) | 0.0684 |
| `llama1b,qwen2_vl,resnet50,yolo11n` | 8 | 3/3 (1.000) | 0.0000 | 3/3 (1.000) | 0.0000 |
| `llama1b,qwen2_vl,resnet50,yolo11s` | 8 | 3/3 (1.000) | 0.0000 | 3/3 (1.000) | 0.0000 |
| `llama1b,qwen2_vl,resnet50,yolo11x` | 8 | 3/3 (1.000) | 0.0000 | 2/3 (0.667) | 0.1665 |
| `llama1b,mobilenet_v2,qwen2_vl,resnet50,yolo11s` | 16 | 3/3 (1.000) | 0.0000 | 2/3 (0.667) | 0.1425 |
| `mobilenet_v2,resnet50,yolo11m,yolo11n,yolo11s` | 16 | 3/3 (1.000) | 0.0000 | 3/3 (1.000) | 0.0000 |
| `llama1b,mobilenet_v2,qwen2_vl,resnet50,yolo11m,yolo11s` | 16 | 3/3 (1.000) | 0.0000 | 3/3 (1.000) | 0.0000 |
| `llama1b,mobilenet_v2,qwen2_vl,resnet50,yolo11l,yolo11m,yolo11s` | 20 | 2/3 (0.667) | 0.1441 | 3/3 (1.000) | 0.0000 |
| `mobilenet_v2,resnet50,yolo11l,yolo11m,yolo11n,yolo11s,yolo11x` | 24 | 2/3 (0.667) | 0.0322 | 3/3 (1.000) | 0.0000 |
| `llama1b,mobilenet_v2,qwen2_vl,resnet50,yolo11l,yolo11m,yolo11s,yolo11x` | 24 | 2/3 (0.667) | 0.0847 | 2/3 (0.667) | 0.1284 |

- 불일치가 한 번이라도 있는 model set: gpu 3/15, npu 5/15, 두 platform 합 (어느 한쪽이라도) 7/15.

## `metrics.json` 의 값 (그대로 옮김)

| platform | target | oof_spearman_pooled | oof_mae | group_spearman_mean | n_rows_evaluated |
|---|---|---|---|---|---|
| gpu | y1 | 0.9847680677094757 | 0.02921438186942333 | 0.9886963472905052 | 540 |
| gpu | y2 | 0.9241326879670496 | 0.0810338976785215 | 0.9189954359319131 | 540 |
| gpu | y3 | 0.9808998105749718 | 0.03512566069077116 | 0.9132854786738217 | 372 |
| npu | y1 | 0.9552662552662566 | 0.061450587932727764 | 0.9619026039096034 | 540 |
| npu | y2 | 0.8944190880805969 | 0.09423468515933256 | 0.916861727720205 | 540 |
| npu | y3 | 0.9598472746685094 | 0.025885666009013746 | 0.9197148226336264 | 372 |

| platform | ranking.n_groups | ranking.top1 | ranking.top5 | ranking.group_spearman_mean |
|---|---|---|---|---|
| gpu | 45 | 0.9333333333333333 | 1.0 | 0.9859150120256595 |
| npu | 45 | 0.8666666666666667 | 1.0 | 0.9723705541204531 |

- gpu: 이 분석의 1순위 일치 42/45, `metrics.json` 의 top1 × n_groups = 42/45. 같다.
- npu: 이 분석의 1순위 일치 39/45, `metrics.json` 의 top1 × n_groups = 39/45. 같다.
- `metrics.json` 의 top5는 모든 group을 분모로 한다. 위 표의 Top-5 포함은 배치가 5개를 넘는 group만 분모로 한다.

## 표 읽는 법 (모든 표에 해당)

- 모든 값은 기존 label 기준이다. Label에는 `03_predictor_check/predictor_data_check.md` 의 부하 미달이 들어 있다.
- 비율은 평가한 조건 (group) 에서의 비율이다. Group 90개는 두 platform의 합이다 (platform마다 45개). 같은 model set이 여러 rate로 들어 있다.
- Held-out의 단위는 `(models, rate_factor)` 다. 같은 model set의 다른 rate는 학습에 들어 있다.
- 이 분석에는 SLO 판정이 없다. 1순위 불일치는 순위 오차다.
- 점수 차는 label 점수 (S = y1 − 0.3·y2 + 1.0·y3[생성 set만], group 안 정규화 label) 의 차다. Group마다 정규화가 다르므로 group 사이의 점수 크기는 같은 척도가 아니다.
