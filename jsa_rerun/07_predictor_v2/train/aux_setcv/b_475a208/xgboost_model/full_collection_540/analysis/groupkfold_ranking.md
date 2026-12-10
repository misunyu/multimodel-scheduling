<!-- provenance
  generated_at: 2026-12-10T17:08:14+09:00
  git_commit: 457136d1674ecbe56e649978545d58dd4f52f325 (pre-commit HEAD)
  alpha: 0.3
  beta: 1.0
  seed: 42
  input_data: ['/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/07_predictor_v2/train/aux_setcv/b_475a208/xgboost_model/full_collection_540/cpu_gpu/performance_gpu_full540.json', '/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/07_predictor_v2/train/aux_setcv/b_475a208/xgboost_model/full_collection_540/cpu_npu/performance_npu_full540.json']
  experiment: P1 groupkfold ranking
  boosters: artifacts/gkf_cpu_{gpu,npu}_*.json
-->


# P1 — GroupKFold OOF 결과 (fold 누수 제거)

fold: `(models, rate_factor)` 그룹 단위 3-fold (seed=42), 정규화 통계는 그룹 내부로 한정.

## 점수 수준 (S = ŷ1 − 0.3·ŷ2 + 1.0·ŷ3[생성 세트만], 45그룹)

| 플랫폼 | Top-1 | Top-5 | 그룹 Spearman 평균 |
|---|---|---|---|
| CPU-GPU | 0.412 | 1.000 | +0.660 |
| CPU-NPU | 0.188 | 0.750 | +0.504 |

## target별 OOF (pooled / 그룹평균 Spearman, MAE)

| 플랫폼 | target | pooled ρ | 그룹 ρ 평균 | MAE | 평가 행수 |
|---|---|---|---|---|---|
| gpu | y1 | +0.938 | +0.933 | 0.0571 | 608 |
| gpu | y2 | +0.812 | +0.833 | 0.1461 | 608 |
| gpu | y3 | +0.645 | +0.850 | 0.0801 | 160 |
| npu | y1 | +0.887 | +0.895 | 0.0763 | 576 |
| npu | y2 | +0.668 | +0.715 | 0.1939 | 576 |
| npu | y3 | +0.405 | +0.420 | 0.0357 | 160 |

## 참고: infps=0 변형 (기존 아티팩트의 feature 결함 재현)

기존 학습 경로는 창에 schedule 힌트가 없어 view.infps 계열 feature가 전부 0으로 들어갔다. 동일 fold·동일 하이퍼파라미터로 feature만 바꾼 비교:

| 플랫폼 | 변형 | Top-1 | Top-5 | 그룹 Spearman | y1 ρ | y2 ρ | y3 ρ (pooled) |
|---|---|---|---|---|---|---|---|
| gpu | 실제 infps | 0.412 | 1.000 | +0.660 | +0.938 | +0.812 | +0.645 |
| gpu | infps=0 | 0.059 | 0.647 | +0.620 | +0.923 | +0.734 | +0.478 |
| npu | 실제 infps | 0.188 | 0.750 | +0.504 | +0.887 | +0.668 | +0.405 |
| npu | infps=0 | 0.250 | 0.500 | +0.486 | +0.765 | +0.635 | +0.356 |

채택 하이퍼파라미터·fold 구성은 `groupkfold_{platform}_metrics.json` 참조.
