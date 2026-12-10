<!-- provenance
  generated_at: 2026-12-10T17:08:45+09:00
  git_commit: 457136d1674ecbe56e649978545d58dd4f52f325 (pre-commit HEAD)
  alpha: 0.3
  beta: 1.0
  seed: 42
  input_data: ['/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/07_predictor_v2/train/aux_leave_Q3_Q5/b_475a208/xgboost_model/full_collection_540/cpu_gpu/performance_gpu_full540.json', '/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/07_predictor_v2/train/aux_leave_Q3_Q5/b_475a208/xgboost_model/full_collection_540/cpu_npu/performance_npu_full540.json']
  experiment: P1 groupkfold ranking
  boosters: artifacts/gkf_cpu_{gpu,npu}_*.json
-->


# P1 — GroupKFold OOF 결과 (fold 누수 제거)

fold: `(models, rate_factor)` 그룹 단위 3-fold (seed=42), 정규화 통계는 그룹 내부로 한정.

## 점수 수준 (S = ŷ1 − 0.3·ŷ2 + 1.0·ŷ3[생성 세트만], 45그룹)

| 플랫폼 | Top-1 | Top-5 | 그룹 Spearman 평균 |
|---|---|---|---|
| CPU-GPU | 0.413 | 0.891 | +0.631 |
| CPU-NPU | 0.273 | 0.818 | +0.503 |

## target별 OOF (pooled / 그룹평균 Spearman, MAE)

| 플랫폼 | target | pooled ρ | 그룹 ρ 평균 | MAE | 평가 행수 |
|---|---|---|---|---|---|
| gpu | y1 | +0.944 | +0.925 | 0.0539 | 576 |
| gpu | y2 | +0.807 | +0.822 | 0.1379 | 576 |
| gpu | y3 | +0.896 | +0.873 | 0.0467 | 144 |
| npu | y1 | +0.922 | +0.909 | 0.0626 | 544 |
| npu | y2 | +0.618 | +0.815 | 0.1780 | 544 |
| npu | y3 | +0.728 | +0.603 | 0.0190 | 144 |

## 참고: infps=0 변형 (기존 아티팩트의 feature 결함 재현)

기존 학습 경로는 창에 schedule 힌트가 없어 view.infps 계열 feature가 전부 0으로 들어갔다. 동일 fold·동일 하이퍼파라미터로 feature만 바꾼 비교:

| 플랫폼 | 변형 | Top-1 | Top-5 | 그룹 Spearman | y1 ρ | y2 ρ | y3 ρ (pooled) |
|---|---|---|---|---|---|---|---|
| gpu | 실제 infps | 0.413 | 0.891 | +0.631 | +0.944 | +0.807 | +0.896 |
| gpu | infps=0 | 0.370 | 0.826 | +0.609 | +0.896 | +0.731 | +0.707 |
| npu | 실제 infps | 0.273 | 0.818 | +0.503 | +0.922 | +0.618 | +0.728 |
| npu | infps=0 | 0.341 | 0.750 | +0.440 | +0.767 | +0.503 | +0.758 |

채택 하이퍼파라미터·fold 구성은 `groupkfold_{platform}_metrics.json` 참조.
