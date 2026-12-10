# 원고 값과 12월 값 (paper_values.md)

- 지시문: v4.3 6절 '낼 파일'. 계산과 규칙: `paper_values.py` 머리말 (계산 전에 적음). 이 파일은 그 script가 썼다.
- 12월 값: commit `457136d`, `cells.csv`, `per_run.csv`, `transitions.csv`, `oracle.md`, `order_shuffle.md`, run 폴더의 `metrics.csv`, `executor.log`.
- 7월 값: `paper/main.tex` 에 인쇄된 값. 그림에만 있는 값은 `fig/confirmed_values.json` 의 id로 적었다.
- 12월 sd는 n−1로 나눈다. 7월 "±" 는 pstdev (ddof 0) 다 (`jsa_rerun/REPORT.md` 1절). 두 시기의 값을 한 통계로 합치지 않았다.
- 12월 V는 평가용 V (`v_score_noreset`) 다. Peak와 terminal은 run 전체 기준이다 (7월은 첫 행부터 94 s 창). 7월 정의로 다시 계산한 값은 비고에 따로 적었다.
- "첫 시도 유효만" 값은 전체 유효 run의 값과 다를 때만 적었다.
- Q3, Q5의 Stop-restart cell은 in-place (재시작 없음) 경로다.
- 원고와의 대조와 수정은 chat에서 한다. 이 파일은 값만 적는다.
- 유효 run 수는 모든 cell에서 `cells.csv` 의 `all_n`, `first_n` 과 같다.

행 수 277. 그중 "대응 cell 없음" 또는 "확인 못 함" 120, 12월 값이 있는 행 157.

숫자가 없는 표와 그림: `tab:dependability_mapping` (개념 표), `fig:architecture`. 설정값 (T, T_v, ε, Δ, N_cand, λ, B) 은 실험 결과가 아니므로 행으로 넣지 않았다.

## 1. 값별 대조

### tab:gpu_models (Table I)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:442 YOLO11n, Size (MB) | 11 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:442 YOLO11n, Latency (ms) | 5.07 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:442 YOLO11n, L_SLO (ms) | 25.4 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:443 YOLO11s, Size (MB) | 37 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:443 YOLO11s, Latency (ms) | 6.19 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:443 YOLO11s, L_SLO (ms) | 31.0 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:444 YOLO11m, Size (MB) | 77 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:444 YOLO11m, Latency (ms) | 8.36 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:444 YOLO11m, L_SLO (ms) | 41.8 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:445 YOLO11l, Size (MB) | 98 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:445 YOLO11l, Latency (ms) | 10.31 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:445 YOLO11l, L_SLO (ms) | 51.6 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:446 YOLO11x, Size (MB) | 218 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:446 YOLO11x, Latency (ms) | 13.07 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:446 YOLO11x, L_SLO (ms) | 65.4 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:447 ResNet50, Size (MB) | 98 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:447 ResNet50, Latency (ms) | 2.24 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:447 ResNet50, L_SLO (ms) | 11.2 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:448 MobileNet-v2, Size (MB) | 14 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:448 MobileNet-v2, Latency (ms) | 1.28 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:448 MobileNet-v2, L_SLO (ms) | 6.4 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:449 LLaMA-1B, Size (MB) | 2,357 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:449 LLaMA-1B, Latency (ms) | 302.0 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:449 LLaMA-1B, L_SLO (ms) | -- | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:450 Qwen2-VL, Size (MB) | 4,213 | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:450 Qwen2-VL, Latency (ms) | 840.0† | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |
| main.tex:450 Qwen2-VL, L_SLO (ms) | -- | 대응 cell 없음 | – | 확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절) | 격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md) |

### Section III (main.tex:365) hot-swap 자원 비용

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:365 vision 이동의 device memory overshoot 최대 | 574 MiB | 대응 cell 없음 | – | 7월 (2026-07-31 v38 측정, 재측정 안 함) | 이번 campaign은 memory를 재지 않는다 (fig/confirmed_values.json hs_*) |
| main.tex:365 card 대비 비율 | 1.8% | 대응 cell 없음 | – | 7월 (2026-07-31 v38 측정, 재측정 안 함) | 이번 campaign은 memory를 재지 않는다 (fig/confirmed_values.json hs_*) |
| main.tex:365 overshoot 지속 | on the order of a second | 대응 cell 없음 | – | 7월 (2026-07-31 v38 측정, 재측정 안 함) | 이번 campaign은 memory를 재지 않는다 (fig/confirmed_values.json hs_*) |
| main.tex:365 생성 모델 이동의 host memory transient (GPU) | 3099 MiB | 대응 cell 없음 | – | 7월 (2026-07-31 v38 측정, 재측정 안 함) | 이번 campaign은 memory를 재지 않는다 (fig/confirmed_values.json hs_*) |
| main.tex:365 NPU device memory 변화 최대 | 26 MiB | 대응 cell 없음 | – | 7월 (2026-07-31 v38 측정, 재측정 안 함) | 이번 campaign은 memory를 재지 않는다 (fig/confirmed_values.json hs_*) |
| main.tex:365 host transient GPU / NPU | 3099 / 3291 MiB | 대응 cell 없음 | – | 7월 (2026-07-31 v38 측정, 재측정 안 함) | 이번 campaign은 memory를 재지 않는다 (fig/confirmed_values.json hs_*) |
| main.tex:365 headroom GPU / NPU | 18× / 17× | 대응 cell 없음 | – | 7월 (2026-07-31 v38 측정, 재측정 안 함) | 이번 campaign은 memory를 재지 않는다 (fig/confirmed_values.json hs_*) |

### Section II

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:233 'nominally left 5% of spare capacity' | 5% | 대응 cell 없음 | – | 7월 (재측정 안 함) | C3 (Q1.4) 0.95 μ* cell을 가리킨다. C3는 다시 돌리지 않는다 |

### Q1 본문 (fig:bounded_recovery)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:555 해석식 T_recovery ≤ 3+5·(3+1)+10 | 33 s | 대응 cell 없음 | – | 해석식 | 실측이 아니다. T_stable≈10 s의 출처 미상 (jsa_rerun/REPORT.md 2절) |
| main.tex:558 CPU–GPU 복구 (첫 위반부터) | 30.4 ± 0.5 s | 26.60 ± 0.893 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 | 7월 ±는 pstdev, 12월은 n−1 |
| main.tex:558 CPU–NPU 복구 (첫 위반부터) | 27.2 ± 0.4 s | 32.18 ± 16.11 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 | 경로 {"revert": 1, "commit": 4} |
| main.tex:558 lead L, GPU | 9.0 s | 7.861 ± 0.671 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 | L = 건너뛰지 않은 첫 후보의 서비스 시작 − 첫 위반 (v4.3 3.4) |
| main.tex:558 lead L, NPU | 22.4 s | 25.13 ± 0.508 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:558 NPU에서 controller 활성 전 구간 | 9.6 s | 19.01 ± 0.274 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff per_run t_controller_active − t_first_violation | 새 값 12월 / 기존 값 7월 |  |

### fig:bounded_recovery (그림 값, fig/confirmed_values.json)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| Q3 lead (q3_lead) | 9.0 ± 0.6 s | 7.861 ± 0.671 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 |  |
| Q3 search, 첫 위반 → 확정 후보 서비스 시작 (q3_bg_search) | 26.6 ± 1.0 s | 22.46 ± 0.695 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff per_run E1_s | 새 값 12월 / 기존 값 7월 | cells.csv search_s 는 E2/E3 (확정 결정 또는 revert 끝) 라 정의가 다르다: 25.56 ± 0.653 (n=5) |
| Q3 drain, 확정 → V≤ε (q3_bg_drain) | 3.8 ± 0.7 s | 1.038 ± 0.373 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff stab_s | 새 값 12월 / 기존 값 7월 | 12월 값은 t_recover − 확정 시각. 음수는 확정 전에 V≤ε가 시작된 run |
| Q3 envelope (q3_bound) | 58.0 ± 4.3 s | 36.90 ± 0.888 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff per_run cmp_L_k_TvDmax_s | 새 값 12월 / 기존 값 7월 | 식 다름. 7월: lead + k(T_v+δ), k에 건너뛴 cand_1 포함, δ = 후보 label 간격 − T_v 의 최댓값 (REPORT.md 2절). 12월: L + k_evaluated·(T_v + 관측 δ 최댓값) |
| Q5 lead (q5_lead) | 22.4 ± 3.8 s | 25.13 ± 0.508 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 |  |
| Q5 search, 첫 위반 → 확정 후보 서비스 시작 (q5_bg_search) | 27.2 ± 0.4 s | 24.97 ± 0.394 (n=4) | B1-q5-BoundGuard-condB-n5-shedoff per_run E1_s | 새 값 12월 / 기존 값 7월 | cells.csv search_s 는 E2/E3 (확정 결정 또는 revert 끝) 라 정의가 다르다: 33.70 ± 12.59 (n=5) |
| Q5 drain, 확정 → V≤ε (q5_bg_drain) | 0.0 ± 0.0 s | -1.520 ± 3.524 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff stab_s | 새 값 12월 / 기존 값 7월 | 12월 값은 t_recover − 확정 시각. 음수는 확정 전에 V≤ε가 시작된 run |
| Q5 envelope (q5_bound) | 34.4 ± 1.2 s | 39.13 ± 24.97 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff per_run cmp_L_k_TvDmax_s | 새 값 12월 / 기존 값 7월 | 식 다름. 7월: lead + k(T_v+δ), k에 건너뛴 cand_1 포함, δ = 후보 label 간격 − T_v 의 최댓값 (REPORT.md 2절). 12월: L + k_evaluated·(T_v + 관측 δ 최댓값) |
| Q1.3 GPU lead (q13_gpu_lead) | 10.8 ± 0.4 s | 10.93 ± 0.673 (n=5) | B1-q13gpu-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 |  |
| Q1.3 GPU search, 첫 위반 → 확정 후보 서비스 시작 (q13_gpu_bg_search) | 10.8 ± 0.4 s | 10.93 ± 0.673 (n=5) | B1-q13gpu-BoundGuard-condB-n5-shedoff per_run E1_s | 새 값 12월 / 기존 값 7월 | cells.csv search_s 는 E2/E3 (확정 결정 또는 revert 끝) 라 정의가 다르다: 13.67 ± 0.520 (n=5) |
| Q1.3 GPU drain, 확정 → V≤ε (q13_gpu_bg_drain) | 2.4 ± 0.5 s | 0.701 ± 0.836 (n=5) | B1-q13gpu-BoundGuard-condB-n5-shedoff stab_s | 새 값 12월 / 기존 값 7월 | 12월 값은 t_recover − 확정 시각. 음수는 확정 전에 V≤ε가 시작된 run |
| Q1.3 GPU envelope (q13_gpu_bound) | 13.8 ± 0.4 s | 13.93 ± 0.673 (n=5) | B1-q13gpu-BoundGuard-condB-n5-shedoff per_run cmp_L_k_TvDmax_s | 새 값 12월 / 기존 값 7월 | 식 다름. 7월: lead + k(T_v+δ), k에 건너뛴 cand_1 포함, δ = 후보 label 간격 − T_v 의 최댓값 (REPORT.md 2절). 12월: L + k_evaluated·(T_v + 관측 δ 최댓값) |
| Q1.3 NPU lead (q13_npu_lead) | 10.8 ± 0.4 s | 10.59 ± 0.782 (n=5) | B1-q13npu-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 |  |
| Q1.3 NPU search, 첫 위반 → 확정 후보 서비스 시작 (q13_npu_bg_search) | 10.8 ± 0.4 s | 10.59 ± 0.782 (n=5) | B1-q13npu-BoundGuard-condB-n5-shedoff per_run E1_s | 새 값 12월 / 기존 값 7월 | cells.csv search_s 는 E2/E3 (확정 결정 또는 revert 끝) 라 정의가 다르다: 13.47 ± 0.515 (n=5) |
| Q1.3 NPU drain, 확정 → V≤ε (q13_npu_bg_drain) | 2.6 ± 0.5 s | 1.301 ± 0.895 (n=5) | B1-q13npu-BoundGuard-condB-n5-shedoff stab_s | 새 값 12월 / 기존 값 7월 | 12월 값은 t_recover − 확정 시각. 음수는 확정 전에 V≤ε가 시작된 run |
| Q1.3 NPU envelope (q13_npu_bound) | 13.8 ± 0.4 s | 13.59 ± 0.782 (n=5) | B1-q13npu-BoundGuard-condB-n5-shedoff per_run cmp_L_k_TvDmax_s | 새 값 12월 / 기존 값 7월 | 식 다름. 7월: lead + k(T_v+δ), k에 건너뛴 cand_1 포함, δ = 후보 label 간격 − T_v 의 최댓값 (REPORT.md 2절). 12월: L + k_evaluated·(T_v + 관측 δ 최댓값) |
| §4b lead (q4b_lead) | 10.2 ± 0.4 s | 10.48 ± 0.816 (n=5); 첫 시도 유효만: 10.60 ± 0.890 (n=4) | B1-q4b-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 |  |
| §4b search, 첫 위반 → 확정 후보 서비스 시작 (q4b_bg_search) | 10.2 ± 0.4 s | 10.48 ± 0.816 (n=5); 첫 시도 유효만: 10.60 ± 0.890 (n=4) | B1-q4b-BoundGuard-condB-n5-shedoff per_run E1_s | 새 값 12월 / 기존 값 7월 | cells.csv search_s 는 E2/E3 (확정 결정 또는 revert 끝) 라 정의가 다르다: 13.39 ± 0.424 (n=5); 첫 시도 유효만: 13.46 ± 0.453 (n=4) |
| §4b drain, 확정 → V≤ε (q4b_bg_drain) | 3.2 ± 0.7 s | 0.800 ± 0.894 (n=5); 첫 시도 유효만: 1.025 ± 0.853 (n=4) | B1-q4b-BoundGuard-condB-n5-shedoff stab_s | 새 값 12월 / 기존 값 7월 | 12월 값은 t_recover − 확정 시각. 음수는 확정 전에 V≤ε가 시작된 run |
| §4b envelope (q4b_bound) | 13.2 ± 0.4 s | 13.48 ± 0.816 (n=5) | B1-q4b-BoundGuard-condB-n5-shedoff per_run cmp_L_k_TvDmax_s | 새 값 12월 / 기존 값 7월 | 식 다름. 7월: lead + k(T_v+δ), k에 건너뛴 cand_1 포함, δ = 후보 label 간격 − T_v 의 최댓값 (REPORT.md 2절). 12월: L + k_evaluated·(T_v + 관측 δ 최댓값) |
| Q5 persist (q5_bg_persist) | 27.2 ± 0.4 s | 32.18 ± 16.11 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| Q3 persist (q3_bg_persist) | 30.4 ± 0.5 s | 26.60 ± 0.893 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| Q4 search (q4_search, 검열) | 0 (검열, 회복 후보 없음) | 25.01 ± 0.408 (n=5) | B1-q4-BoundGuard-condB-n5-shedoff search_s (E3, revert 끝까지) | 새 값 12월 / 기존 값 7월 | 경로 {"revert": 5}. 7월은 search를 정의하지 않았다 |
| Q4 envelope (q4_bound) | 30.8 ± 0.4 s | 24.65 ± 0.460 (n=5) | B1-q4-BoundGuard-condB-n5-shedoff per_run cmp_L_k_TvDmax_s | 새 값 12월 / 기존 값 7월 | 식 다름. 7월: lead + N_cand(T_v+δ) + δ, δ=1.0 s |

### Q1.1 (fig:runtime_overhead)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:580 throughput (모든 arm, 두 platform) | 12.1 fps, drop 0 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:580 view별 inference latency GPU | 2.4–2.6 ms | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:580 view별 inference latency NPU | 2.8–2.9 ms | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:580 executor CPU 점유 GPU | 16.5–16.7% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:580 executor CPU 점유 NPU | 17.4–17.7% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:580 반복 수 | 3 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:582 BoundGuard − Static CPU, GPU | −0.18 pp | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:582 BoundGuard − Static CPU, NPU | +0.12 pp | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:584 transition 실험 buffer | B = 2000 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:584 계정 오차 | 1–3 in-flight frames | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:584 이관된 backlog | several hundred frames | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:586 바뀌지 않은 view의 최대 완료 간격 | 0.15–0.21 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:586 이동한 view의 정지 | about 1.0 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| main.tex:586 Stop-restart 전체 정지 | 1.5–2.2 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.1은 다시 돌리지 않는다 |
| 그림 값 q11_* 18개 (throughput, infer_ms, cpu × 3 arm × 2 platform) | fig/confirmed_values.json q11_* | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |

### Q1.2 (fig:detection_sensitivity)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:599 re-windowing에 쓴 run 수 | 25 | 대응 cell 없음 | – | 7월 run의 offline 재계산 (재측정 안 함) | v4.3에 re-windowing 재계산이 없다. 12월 Q3/Q6 run으로 다시 계산하지 않았다 |
| main.tex:601 false-positive 수 | 0 | 대응 cell 없음 | – | 7월 run의 offline 재계산 (재측정 안 함) | v4.3에 re-windowing 재계산이 없다. 12월 Q3/Q6 run으로 다시 계산하지 않았다 |
| main.tex:601 detection lag T=1/3/5 | 0.6 / 2.0 / 4.0 s | 대응 cell 없음 | – | 7월 run의 offline 재계산 (재측정 안 함) | v4.3에 re-windowing 재계산이 없다. 12월 Q3/Q6 run으로 다시 계산하지 않았다 |
| main.tex:601 recovery latency T=1 → T=5 | 18.0 ± 5.3 → 21.8 ± 6.0 s | 대응 cell 없음 | – | 7월 run의 offline 재계산 (재측정 안 함) | v4.3에 re-windowing 재계산이 없다. 12월 Q3/Q6 run으로 다시 계산하지 않았다 |
| main.tex:603 recovery latency T=1 / T=3 | 18.0 / 20.2 s | 대응 cell 없음 | – | 7월 run의 offline 재계산 (재측정 안 함) | v4.3에 re-windowing 재계산이 없다. 12월 Q3/Q6 run으로 다시 계산하지 않았다 |
| main.tex:603 detection lag T=1 / T=3 | 0.6 / 2.0 s | 대응 cell 없음 | – | 7월 run의 offline 재계산 (재측정 안 함) | v4.3에 re-windowing 재계산이 없다. 12월 Q3/Q6 run으로 다시 계산하지 않았다 |
| 그림 값 q12_* 36개 (T × ε × 4 지표) | fig/confirmed_values.json q12_* | 대응 cell 없음 | – | 7월 run의 offline 재계산 (재측정 안 함) |  |

### Q1.3 본문

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:626 반복 수 | 5 | GPU 5/5/5/5, NPU 5/5/5/5 | B1-q13{gpu,npu}-* all_n | 새 값 12월 / 기존 값 7월 | Static, Stop-restart, Adaptive, BoundGuard 순 |
| main.tex:626 Static 종단 V | ≈13.8 | GPU 13.75 ± 0.107 (n=5); NPU 13.88 ± 0.140 (n=5) | B1-q13{gpu,npu}-Static terminal_V_noreset | 새 값 12월 / 기존 값 7월 | run 전체 마지막 행. 7월 정의 (94 s 창, v_score) 값: GPU 13.76 ± 0.113 (n=5); NPU 13.91 ± 0.122 (n=5) |
| main.tex:626 Static 관측 창 길이 | 94 s | GPU 93.80 ± 0.447 (n=5); NPU 94.00 ± 0.001 (n=5) | per_run obs_len_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:626 Static 누적 위반, GPU | 1279 ± 1 | 원고 정의 ∫V dt (94 s): 1295 ± 6.166 (n=5); 위반 적분 (공통 구간): 746.4 ± 7.835 (n=5) | B1-q13gpu-Static-condB-n5-shedoff (원고 정의는 이 script, 3.9절) | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| main.tex:626 Static 누적 위반, NPU | 1295 ± 7 | 원고 정의 ∫V dt (94 s): 1299 ± 3.496 (n=5); 위반 적분 (공통 구간): 746.3 ± 3.227 (n=5) | B1-q13npu-Static-condB-n5-shedoff (원고 정의는 이 script, 3.9절) | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| main.tex:626 세 reconfiguring method 복구 | every run | GPU Stop-restart 5/5; GPU Adaptive 5/5; GPU BoundGuard 5/5; NPU Stop-restart 5/5; NPU Adaptive 5/5; NPU BoundGuard 5/5 | B1-q13* all_recovered | 새 값 12월 / 기존 값 7월 |  |
| main.tex:626 persistence 범위 (세 method, 두 platform) | 13.2–15.2 s | 13.98–14.80 s (cell 평균의 범위) | B1-q13*-{Stop-restart,Adaptive,BoundGuard} persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:626 누적 위반 범위 (세 method) | 147–162 | 원고 정의 ∫V dt (94 s): 156.6–230.1; 위반 적분 (공통 구간): 142.6–215.4 | B1-q13*-{Stop-restart,Adaptive,BoundGuard} | 새 값 12월 / 기존 값 7월 | cell 평균의 범위 |
| main.tex:626 Static / reconfiguring 누적 위반 비, GPU | 8.3× | 원고 정의: 5.6–7.8×; 위반 적분 (공통 구간): 3.5–4.9× | B1-q13gpu-Static ÷ 각 method | 새 값 12월 / 기존 값 7월 | 7월 비율의 계산식은 저장소에서 확인 못 함. 여기서는 Static 평균 ÷ 세 method 평균 각각의 최소–최대 |
| main.tex:626 Static / reconfiguring 누적 위반 비, NPU | 8.4× | 원고 정의: 6.7–8.3×; 위반 적분 (공통 구간): 4.1–5.2× | B1-q13npu-Static ÷ 각 method | 새 값 12월 / 기존 값 7월 | 7월 비율의 계산식은 저장소에서 확인 못 함. 여기서는 Static 평균 ÷ 세 method 평균 각각의 최소–최대 |
| main.tex:628 BoundGuard k, GPU | k = 1 | 1.000 ± 0.000 (n=5) | B1-q13gpu-BoundGuard-condB-n5-shedoff k_evaluated | 새 값 12월 / 기존 값 7월 |  |
| main.tex:628 BoundGuard search = harness lead L, GPU | 10.8 s | L 10.93 ± 0.673 (n=5); E1 10.93 ± 0.673 (n=5) | B1-q13gpu-BoundGuard-condB-n5-shedoff L_s, per_run E1_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:628 BoundGuard k, NPU | k = 1 | 1.000 ± 0.000 (n=5) | B1-q13npu-BoundGuard-condB-n5-shedoff k_evaluated | 새 값 12월 / 기존 값 7월 |  |
| main.tex:628 BoundGuard search = harness lead L, NPU | 10.8 s | L 10.59 ± 0.782 (n=5); E1 10.59 ± 0.782 (n=5) | B1-q13npu-BoundGuard-condB-n5-shedoff L_s, per_run E1_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:628 no-dwell 변형 (Q6 pred.-match) 복구 | 2 of 5 | 0/3 복구; 첫 시도 유효만: 0/2 [n<5] | B1-q4b-A-condB-n5-shedoff all_recovered | 새 값 12월 / 기존 값 7월 | 유효 run 3개, 미완료 2 |
| main.tex:628 no-dwell 변형 transition 수 대 나머지 | 15 대 6 | A 17.00 ± 0.000 (n=3); 첫 시도 유효만: run별 17.00, 17.00 (n=2, 통계 없음); BoundGuard 6.000 ± 0.000 (n=5); 첫 시도 유효만: 6.000 ± 0.000 (n=4); B 6.000 ± 0.000 (n=5); 첫 시도 유효만: 6.000 ± 0.000 (n=4); C 6.000 ± 0.000 (n=5); Adaptive 6.000 ± 0.000 (n=5); 첫 시도 유효만: 6.000 ± 0.000 (n=4) | B1-q4b-* executor.log 'hot-swap complete' 수 | 새 값 12월 / 기존 값 7월 | 7월과 같은 세는 법 |

### fig:q13-persistence (그림 값)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| GPU Stop-restart persistence (q13_gpu_sr_persist) | 15.2 ± 0.4 s | 14.80 ± 0.445 (n=5); 첫 시도 유효만: 14.74 ± 0.497 (n=4) | B1-q13gpu-Stop-restart-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| GPU Adaptive persistence (q13_gpu_adaptive_persist) | 14.0 ± 0.0 s | 14.77 ± 0.461 (n=5); 첫 시도 유효만: 14.71 ± 0.510 (n=4) | B1-q13gpu-Adaptive-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| GPU BoundGuard persistence (q13_gpu_bg_persist) | 13.2 ± 0.7 s | 14.37 ± 1.122 (n=5) | B1-q13gpu-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| NPU Stop-restart persistence (q13_npu_sr_persist) | 13.8 ± 0.4 s | 14.80 ± 0.448 (n=5) | B1-q13npu-Stop-restart-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| NPU Adaptive persistence (q13_npu_adaptive_persist) | 13.6 ± 0.5 s | 13.98 ± 0.689 (n=5) | B1-q13npu-Adaptive-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| NPU BoundGuard persistence (q13_npu_bg_persist) | 13.4 ± 0.5 s | 14.78 ± 1.077 (n=5) | B1-q13npu-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| Static 종단 V (q13_static_lastV, 두 platform 합 n=10) | 13.75 ± 0.2 (GPU 13.61 / NPU 13.93) | GPU 13.75 ± 0.107 (n=5); NPU 13.88 ± 0.140 (n=5) | B1-q13{gpu,npu}-Static terminal_V_noreset | 새 값 12월 / 기존 값 7월 | platform을 합치지 않았다 |
| GPU 복구 수 (left panel) | Static 0/5, 나머지 5/5 | Static 0/5; Stop-restart 5/5; Adaptive 5/5; BoundGuard 5/5 | B1-q13gpu-* all_recovered | 새 값 12월 / 기존 값 7월 |  |
| NPU 복구 수 (left panel) | Static 0/5, 나머지 5/5 | Static 0/5; Stop-restart 5/5; Adaptive 5/5; BoundGuard 5/5 | B1-q13npu-* all_recovered | 새 값 12월 / 기존 값 7월 |  |

### fig:q13-cumulative (그림 값)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| GPU Static 누적 위반 (q13_gpu_static_cumV) | 1279 ± 1 | 원고 정의 ∫V dt (94 s): 1295 ± 6.166 (n=5); 위반 적분 (공통 구간): 746.4 ± 7.835 (n=5) | B1-q13gpu-Static-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| GPU Stop-restart 누적 위반 (q13_gpu_sr_cumV) | 162 ± 5 | 원고 정의 ∫V dt (94 s): 230.1 ± 77.49 (n=5); 첫 시도 유효만: 246.3 ± 79.16 (n=4); 위반 적분 (공통 구간): 215.4 ± 77.42 (n=5); 첫 시도 유효만: 231.6 ± 79.01 (n=4) | B1-q13gpu-Stop-restart-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| GPU Adaptive 누적 위반 (q13_gpu_adaptive_cumV) | 155 ± 7 | 원고 정의 ∫V dt (94 s): 180.3 ± 9.328 (n=5); 첫 시도 유효만: 180.0 ± 10.74 (n=4); 위반 적분 (공통 구간): 165.5 ± 9.125 (n=5); 첫 시도 유효만: 165.3 ± 10.52 (n=4) | B1-q13gpu-Adaptive-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| GPU BoundGuard 누적 위반 (q13_gpu_bg_cumV) | 147 ± 5 | 원고 정의 ∫V dt (94 s): 166.4 ± 3.727 (n=5); 위반 적분 (공통 구간): 152.0 ± 3.155 (n=5) | B1-q13gpu-BoundGuard-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| NPU Static 누적 위반 (q13_npu_static_cumV) | 1295 ± 7 | 원고 정의 ∫V dt (94 s): 1299 ± 3.496 (n=5); 위반 적분 (공통 구간): 746.3 ± 3.227 (n=5) | B1-q13npu-Static-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| NPU Stop-restart 누적 위반 (q13_npu_sr_cumV) | 159 ± 10 | 원고 정의 ∫V dt (94 s): 195.1 ± 24.96 (n=5); 위반 적분 (공통 구간): 180.3 ± 25.11 (n=5) | B1-q13npu-Stop-restart-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| NPU Adaptive 누적 위반 (q13_npu_adaptive_cumV) | 151 ± 8 | 원고 정의 ∫V dt (94 s): 156.6 ± 7.761 (n=5); 위반 적분 (공통 구간): 142.6 ± 7.220 (n=5) | B1-q13npu-Adaptive-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| NPU BoundGuard 누적 위반 (q13_npu_bg_cumV) | 150 ± 7 | 원고 정의 ∫V dt (94 s): 181.2 ± 13.09 (n=5); 위반 적분 (공통 구간): 166.3 ± 12.35 (n=5) | B1-q13npu-BoundGuard-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |

### Q1.4 (fig:fluid_validation)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:636 sweep 부하 | 0.70 / 0.90 / 0.95 × μ* | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| main.tex:645 accumulation slope 오차 | 0.2% (18 cell) | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| main.tex:645 drain slope 회귀 GPU / NPU | 1.007 / 1.083 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| main.tex:647 역산 service rate 산포 GPU / NPU | ±0.15 / ±0.79 fps | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| main.tex:647 anchor 대비 차이 GPU / NPU | −6.8% / +12.5% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| main.tex:647 saturation GPU / NPU | 79 / 65 fps | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| main.tex:647 effective drain rate GPU / NPU | 113 / 97 fps | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| main.tex:647 inference alone GPU / NPU | 144 / 231 fps | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| main.tex:649 0.95 μ* 에서 effective 비 | 1.02 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다 |
| 그림 값 c3_* 45개 | fig/confirmed_values.json c3_* | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |

### Q1.5 (tab:b2)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:665 GPU Static, p99 | 33.7 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:665 GPU Static, p999 | 37.5 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:665 GPU Static, Miss | 63% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:665 GPU Static, drop:late | 65:35 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:666 GPU Stop-restart, p99 | 10.1 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:666 GPU Stop-restart, p999 | 10.8 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:666 GPU Stop-restart, Miss | 20% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 기록에서 reset으로 누락된 drop을 보정해 재계산한 miss rate: 22.93% (03_offline/offline_report.md 1-3). 한계는 아래 Q1.5 절 |
| main.tex:666 GPU Stop-restart, drop:late | 0:100 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 같은 reset의 영향을 받는다. 복원한 drop 수 (하한) 250.2, late 1122.4 (offline_report.md 1-3) |
| main.tex:667 GPU Adaptive, p99 | 7.6 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:667 GPU Adaptive, p999 | 8.3 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:667 GPU Adaptive, Miss | 19% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:667 GPU Adaptive, drop:late | 9:91 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:668 GPU BoundGuard, p99 | 7.4 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:668 GPU BoundGuard, p999 | 8.2 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:668 GPU BoundGuard, Miss | 19% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:668 GPU BoundGuard, drop:late | 8:92 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:670 NPU Static, p99 | 32.5 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:670 NPU Static, p999 | 33.1 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:670 NPU Static, Miss | 63% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:670 NPU Static, drop:late | 54:46 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:671 NPU Stop-restart, p99 | 9.5 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:671 NPU Stop-restart, p999 | 10.4 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:671 NPU Stop-restart, Miss | 20% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 7월 기록에서 reset으로 누락된 drop을 보정해 재계산한 miss rate: 22.42% (03_offline/offline_report.md 1-3). 한계는 아래 Q1.5 절 |
| main.tex:671 NPU Stop-restart, drop:late | 0:100 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 같은 reset의 영향을 받는다. 복원한 drop 수 (하한) 141.0, late 887.8 (offline_report.md 1-3) |
| main.tex:672 NPU Adaptive, p99 | 6.8 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:672 NPU Adaptive, p999 | 7.6 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:672 NPU Adaptive, Miss | 18% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:672 NPU Adaptive, drop:late | 6:94 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:673 NPU BoundGuard, p99 | 7.0 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:673 NPU BoundGuard, p999 | 7.8 s | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:673 NPU BoundGuard, Miss | 19% | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |
| main.tex:673 NPU BoundGuard, drop:late | 7:93 | 대응 cell 없음 | – | 7월 (재측정 안 함) | 1절 결정: Q1.5는 다시 돌리지 않는다 |

### Q1.5 본문

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:685 GPU Static drop β_B 0.5 → 1.5 | 1979 → 958 | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:685 GPU Static miss β_B 0.5 → 1.5 | 63% → 53% | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:685 Static tail 변화 | 0.4% 이내 | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:687 reconfiguring method miss / p99 | about 19% / 6.8–10.1 s | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:687 tail 비 / miss 비 | 3.3–4.7 / more than three | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:689 Stop-restart 대 in-place p99 | 10.1 s 대 7.4–7.6 s | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:689 tail 감소 | 26% | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:689 in-place drop:late | 8:92 | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:691 BoundGuard 대 Adaptive p99 차 | at most 3% | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |
| main.tex:691 BoundGuard hot-swap 수 | a single hot-swap | 대응 cell 없음 | – | 7월 (재측정 안 함) | 'a single hot-swap' 의 1을 낸 집계는 저장소에 없다 (00_checks/report.md 5절) |

### Q1.5 (fig:b2)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| 그림 값 q15_* (β_B × method × platform: p99, drop) | fig/confirmed_values.json q15_* | 대응 cell 없음 | – | 7월 (재측정 안 함) |  |

### Q2 본문

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:701 reconfiguring method 복구 | all five runs | BoundGuard 5/5; Adaptive 5/5; B 5/5; C 5/5 | B1-q4b-* all_recovered | 새 값 12월 / 기존 값 7월 |  |
| main.tex:701 복구 시간 범위 (BoundGuard, Adaptive, B, C) | 13.0–13.8 s | 13.98–14.57 s (cell 평균의 범위) | B1-q4b-* persist_from_fv_s | 새 값 12월 / 기존 값 7월 | BoundGuard 14.19 ± 0.841 (n=5); 첫 시도 유효만: 14.49 ± 0.595 (n=4); Adaptive 13.98 ± 0.688 (n=5); 첫 시도 유효만: 13.99 ± 0.794 (n=4); B 14.57 ± 1.127 (n=5); 첫 시도 유효만: 14.96 ± 0.817 (n=4); C 14.19 ± 1.085 (n=5) |
| main.tex:701 no-dwell 변형 복구 | two runs of five | 0/3 복구; 첫 시도 유효만: 0/2 [n<5] | B1-q4b-A-condB-n5-shedoff all_recovered | 새 값 12월 / 기존 값 7월 | 유효 3, 미완료 2 |

### Q3 본문 (fig:misprediction)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:713 baseline이 머무는 V | ≈3.7–4.1 | peak: Static 3.351 ± 0.212 (n=5); Stop-restart 3.092 ± 0.121 (n=5); Adaptive 3.107 ± 0.061 (n=5) \| terminal: Static 2.782 ± 0.084 (n=5); Stop-restart 2.835 ± 0.187 (n=5); Adaptive 2.817 ± 0.095 (n=5) | B1-q3-{Static,Stop-restart,Adaptive} | 새 값 12월 / 기존 값 7월 | Stop-restart: in-place (재시작 없음). 원고 값이 peak인지 확인 못 함 (7월 maxV 3.8–4.1, fig/confirmed_values.json) |
| main.tex:713 baseline 복구 | do not recover | Static 0/5; Stop-restart 0/5; Adaptive 0/5 | B1-q3-* all_recovered | 새 값 12월 / 기존 값 7월 | Stop-restart: in-place (재시작 없음) |
| main.tex:715 기각 후보 수와 확정 후보 | top + next three 기각, 다섯째 확정 (cand_1 건너뜀, REPORT.md 3절) | k_evaluated 4.000 ± 0.000 (n=5); 착지 확정 cand_5 ×5 | B1-q3-BoundGuard-condB-n5-shedoff k_evaluated, per_run committed | 새 값 12월 / 기존 값 7월 | 후보 배치는 order_shuffle.md q3 (cand_5 = gggc) |
| main.tex:715 BoundGuard 복구 | every time (5/5) | 5/5 복구 | B1-q3-BoundGuard-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| main.tex:715 지속시간 (첫 위반부터) | 30.4 ± 0.5 s | 26.60 ± 0.893 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:715 search (첫 위반 → 확정 후보 서비스 시작) | 26.6 ± 1.0 s | 22.46 ± 0.695 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff per_run E1_s | 새 값 12월 / 기존 값 7월 | cells.csv search_s (E2, 확정 결정까지): 25.56 ± 0.653 (n=5) |
| main.tex:715 stabilization | 3.8 ± 0.7 s | 1.038 ± 0.373 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff stab_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:715 baseline 종단 V | ≈3.5 | Static 2.782 ± 0.084 (n=5); Stop-restart 2.835 ± 0.187 (n=5); Adaptive 2.817 ± 0.095 (n=5) | B1-q3-* terminal_V_noreset | 새 값 12월 / 기존 값 7월 | Stop-restart: in-place (재시작 없음) |
| main.tex:715 harness lead L | 9.0 ± 0.6 s | 7.861 ± 0.671 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:715 envelope L + k(T_v+δ) | 58.0 ± 4.3 s | 36.90 ± 0.888 (n=5) | B1-q3-BoundGuard-condB-n5-shedoff per_run cmp_L_k_TvDmax_s | 새 값 12월 / 기존 값 7월 | k, δ 정의 다름 (fig:bounded_recovery 행 참조) |
| main.tex:715 vision in-place hot-swap δ | about a second | n=30, 최솟값 0.040, 중앙값 0.124, 최댓값 1.002 s | B1-q3-BoundGuard-condB-n5-shedoff transitions.csv vision_hot_swap delta_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:715 LLM 이동 δ | δ ≈ 2.9 s | n=5, 최솟값 3.682, 중앙값 3.882, 최댓값 3.978 s | B1-q3-BoundGuard-condB-n5-shedoff transitions.csv llm_move gpu→cpu (bg.sync 길이) | 새 값 12월 / 기존 값 7월 |  |

### Q3 (fig:misprediction 그림 값)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| q3_baseline_lastV | 3.5 ± 0.1 | Static 2.782 ± 0.084 (n=5); Stop-restart 2.835 ± 0.187 (n=5); Adaptive 2.817 ± 0.095 (n=5) | B1-q3-* terminal_V_noreset | 새 값 12월 / 기존 값 7월 | Stop-restart: in-place (재시작 없음) |

### Q4 본문 (fig:bounded)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:740 YOLO11x 단독 지속 rate | 61.5 ± 5.3 fps | 대응 cell 없음 | – | 7월 (2026-07-31 probe, 재측정 안 함) |  |
| main.tex:740 top-N_cand 후보가 모두 infeasible | every candidate saturates | oracle.md q4: 조건 B 1–5위 모두 0/5 실패. 전수 측정 qfull 평균: gggg 7915; gggc 12829; gcgg 11060; ggcg 11850; cggg 9479 | oracle.md q4, B2-q4-exh-* all_final_qfull_mean | 새 값 12월 / 기존 값 7월 |  |
| main.tex:740 네 method 모두 위반 진입 | all four | BoundGuard 위반 미발생 0; A 위반 미발생 0; B 위반 미발생 0; C 위반 미발생 0; Adaptive 위반 미발생 0 | B1-q4-* all_no_violation_n | 새 값 12월 / 기존 값 7월 |  |
| main.tex:742 BoundGuard 후보 평가와 경로 | all rejected, revert | k_evaluated 4.000 ± 0.000 (n=5); 경로 {"revert": 5}; revert_placement 일치 5 | B1-q4-BoundGuard-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | '관측한 최선의 배치로 복귀' 서술은 revert_placement 일치 run에만 쓴다 |
| main.tex:742 BoundGuard 종단 V | 362 ± 112 | 326.2 ± 159.7 (n=5) | B1-q4-BoundGuard-condB-n5-shedoff terminal_V_noreset | 새 값 12월 / 기존 값 7월 | 7월 정의 (94 s 창, v_score): 326.2 ± 159.7 (n=5) |
| main.tex:742 list를 순회하지 않는 변형의 종단 V | 293–315 | 273.1–275.3 (B, C, Adaptive cell 평균의 범위) | B1-q4-{B,C,Adaptive} terminal_V_noreset | 새 값 12월 / 기존 값 7월 |  |
| main.tex:742 BoundGuard peak V | 480 ± 46 | 586.6 ± 66.90 (n=5) | B1-q4-BoundGuard-condB-n5-shedoff peak_V_noreset | 새 값 12월 / 기존 값 7월 | 7월 정의 (94 s 창): 586.6 ± 66.90 (n=5) |
| main.tex:742 비순회 변형 peak V | 298–323 | 281.5–282.3 (B, C, Adaptive) | B1-q4-{B,C,Adaptive} peak_V_noreset | 새 값 12월 / 기존 값 7월 |  |
| main.tex:742 비순회 변형 transition 수 | no transitions at all | B 0.000 ± 0.000 (n=5); C 0.000 ± 0.000 (n=5); Adaptive 0.000 ± 0.000 (n=5) | B1-q4-* executor.log 'hot-swap complete' 수 | 새 값 12월 / 기존 값 7월 |  |
| main.tex:744 순회한 run 수와 saturation 경로 기각 수 | 10 runs, 45 of 45 | BoundGuard 5 run: validate_end {'saturated': 20}; C 5 run: validate_end {'saturated': 25} | B1-q4-{BoundGuard,C} executor.log validate_end | 새 값 12월 / 기존 값 7월 | A는 검증 창이 없다 (validate_end 없음) |
| main.tex:744 측정 service rate 최고 / 최저 후보 | 231 fps (cand_2) / 176 fps (cand_5, 예측 최하위) | 최고 cand_3 293.1 / 최저 cand_2 181.8 fps. 후보별: cand_2 181.8 ± 9.8 (n=5); cand_3 293.1 ± 11.0 (n=5); cand_4 205.0 ± 0.8 (n=5); cand_5 238.2 ± 2.6 (n=5) | B1-q4-BoundGuard-condB-n5-shedoff executor.log validate_end svc | 새 값 12월 / 기존 값 7월 | 후보 배치는 oracle.md q4 조건 B 1–5위 (gggg, gggc, gcgg, ggcg, cggg). Q4 top-5는 7월과 같은 5개, 순서 다름 (jsa_rerun/REPORT.md 4절) |
| main.tex:744 BoundGuard peak 대 baseline peak | 146 대 75–78 | 대응 cell 없음 | – | 7/24 (증발한 q4_bsf_out, per-model SLO) | 00_checks/report.md 7절. 12월 Q4 cell에는 Static, Stop-restart가 없다. 12월 peak는 아래 Q4 표 |

### Q4 본문 (2-gen)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:746 Q3 회복 배치 순위 (GPU) | rank five | 조건 B 5위 (만족 배치의 최고 순위 5) | oracle.md q3 | 새 값 12월 / 기존 값 7월 |  |
| main.tex:746 Q5 회복 배치 순위 (NPU) | rank two | 조건 B 2위 (만족 배치의 최고 순위 2) | oracle.md q5 | 새 값 12월 / 기존 값 7월 |  |
| main.tex:746 두 생성 모델을 CPU로 옮긴 배치의 V 대 top-ranked | 0 대 51–59 | 대응 cell 없음 | – | 12월 재측정 없음 (기존 값의 측정 시기 확인 못 함) | 2-gen working set (Q3_mispred_2gen) 은 이번 campaign에 없다 |
| main.tex:746 회복 배치의 순위 | rank twelve | 대응 cell 없음 | – | 12월 재측정 없음 (기존 값의 측정 시기 확인 못 함) | 2-gen working set (Q3_mispred_2gen) 은 이번 campaign에 없다 |
| main.tex:748 BoundGuard 대 baseline 종단 V (NPU) | ≈25 대 54–60 | 대응 cell 없음 | – | 12월 재측정 없음 (기존 값의 측정 시기 확인 못 함) |  |
| main.tex:748 생성 모델 하나만 옮긴 두 배치의 V | ≈26, ≈40 | 대응 cell 없음 | – | 12월 재측정 없음 (기존 값의 측정 시기 확인 못 함) |  |

### fig:bounded (caption)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:733 BoundGuard가 기각한 후보 수 | all five | 4.000 ± 0.000 (n=5) | B1-q4-BoundGuard-condB-n5-shedoff k_evaluated | 새 값 12월 / 기존 값 7월 | 건너뛴 cand_1은 k에 세지 않는다 |
| main.tex:733 'ends below the baselines' | (서술) | BoundGuard terminal 326.2; B/C/Adaptive 273.1–275.3 | B1-q4-* terminal_V_noreset | 새 값 12월 / 기존 값 7월 | 값만 적는다 |

### fig:bounded (그림 값)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| q4_bg_lastV | 362.5 ± 112.2 | 326.2 ± 159.7 (n=5) | B1-q4-BoundGuard-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |

### fig:budget-rank

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:753 caption 단일 δ | δ = 1 s (in-place vision swap) | n=30, 최솟값 0.040, 중앙값 0.124, 최댓값 1.002 s | B1-q3-BoundGuard-condB-n5-shedoff transitions.csv vision_hot_swap | 새 값 12월 / 기존 값 7월 | 그림은 해석식이다 |
| main.tex:753 생성 모델 이동 δ | ≈2.9 s | n=5, 최솟값 3.682, 중앙값 3.882, 최댓값 3.978 s | B1-q3-BoundGuard-condB-n5-shedoff transitions.csv llm_move gpu→cpu | 새 값 12월 / 기존 값 7월 |  |
| main.tex:753 Q3 bound / 그림 값 | 24–26 s / 23 s | 대응 cell 없음 | – | 해석식 | 생성 code (fig/sim_d2.py) 가 저장소에 없다 (REPORT.md 2절) |
| operating point k* (Q3 / 2-gen) | 5 / 12 | Q3 5 (oracle.md q3); 2-gen 대응 cell 없음 | oracle.md q3 | 새 값 12월 / 기존 값 7월 |  |

### Q5 본문 (fig:npu_violation)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:774 부하 증가 전 V | ≈7 | Static 값 없음; Stop-restart 12.73 ± 0.348 (n=5); Adaptive 13.01 ± 0.575 (n=5); 첫 시도 유효만: 12.88 ± 0.614 (n=3); BoundGuard 12.44 ± 0.308 (n=5) | B1-q5-* metrics.csv (rate_change 직전 행의 v_score_noreset) | 새 값 12월 / 기존 값 7월 | 7월 값의 정의 확인 못 함. Static은 burst rate로 시작해 rate_change 앞의 행이 없다 |
| main.tex:774 top-ranked 배치의 V (부하 증가 뒤) | ≈34–49 | 전수 측정 nnnn: peak 29.63 ± 0.906 (n=5); 첫 시도 유효만: 29.67 ± 1.042 (n=4), terminal 27.94 ± 1.028 (n=5); 첫 시도 유효만: 27.96 ± 1.186 (n=4) | B2-q5-exh-nnnn | 새 값 12월 / 기존 값 7월 | 7월 값의 정의 확인 못 함 |
| main.tex:774 LLM을 CPU로 옮긴 배치의 V | 0 | 전수 측정 nnnc: terminal 0.013 ± 0.014 (n=5); oracle 만족 5/5 | B2-q5-exh-nnnc, oracle.md q5 | 새 값 12월 / 기존 값 7월 |  |
| main.tex:774 vision 속도 비 | 4.4× | 확인 못 함 | – | 새 값 12월 / 기존 값 7월 | 원고 4.4×의 정의 (처리량 비 또는 latency 비) 를 확인 못 함. 참고 값: oracle.md cand_1 처리량 nnnc 240.01, nnnn 95.88 fps |
| main.tex:774 회복 배치의 순위 | position two | 조건 B 2위 | oracle.md q5 | 새 값 12월 / 기존 값 7월 |  |
| main.tex:776 baseline 종단 V | ≈27 | Static 27.34 ± 0.527 (n=5); Stop-restart 27.77 ± 1.218 (n=5); Adaptive 27.51 ± 0.588 (n=5); 첫 시도 유효만: 27.18 ± 0.321 (n=3) | B1-q5-* terminal_V_noreset | 새 값 12월 / 기존 값 7월 | Stop-restart: in-place (재시작 없음) |
| main.tex:776 baseline 복구 | never reach ε | Static 0/5; Stop-restart 0/5; Adaptive 0/5 | B1-q5-* all_recovered | 새 값 12월 / 기존 값 7월 | Stop-restart: in-place (재시작 없음) |
| main.tex:776 BoundGuard 복구 (첫 위반부터) | 27.2 ± 0.4 s | 5/5 복구; 32.18 ± 16.11 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 | 경로 {"revert": 1, "commit": 4}; 부하 증가부터: 23.17 ± 15.95 (n=5) |
| main.tex:776 lead | 22.4 ± 3.8 s | 25.13 ± 0.508 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff L_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:776 controller 활성 전 구간 | 9.6 s | 19.01 ± 0.274 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff per_run | 새 값 12월 / 기존 값 7월 |  |
| main.tex:776 같은 후보에서 확정 | all five, same candidate | 착지 복귀 cand_2 ×1, 확정 cand_2 ×4; revert_placement 일치 1 | B1-q5-BoundGuard-condB-n5-shedoff per_run committed / reverted_to | 새 값 12월 / 기존 값 7월 | revert run은 cand_2로 복귀 (order_shuffle.md q5 r0) |
| main.tex:776 stabilization 구간 없음 | no separate stabilization | -1.520 ± 3.524 (n=5) | B1-q5-BoundGuard-condB-n5-shedoff stab_s | 새 값 12월 / 기존 값 7월 |  |
| main.tex:776 LLM 이동 δ | δ ≈ 2.9 s | n=5, 최솟값 4.891, 중앙값 6.089, 최댓값 6.263 s | B1-q5-BoundGuard-condB-n5-shedoff transitions.csv llm_move npu→cpu | 새 값 12월 / 기존 값 7월 |  |

### Q5 (그림 값)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| q5_bg_search (첫 위반 → 확정 후보 서비스 시작) | 27.2 ± 0.4 s | 24.97 ± 0.394 (n=4) | B1-q5-BoundGuard-condB-n5-shedoff per_run E1_s | 새 값 12월 / 기존 값 7월 | revert run은 E1 없음 |
| q5_baseline_lastV | 26.7 ± 0.6 | Static 27.34 ± 0.527 (n=5); Stop-restart 27.77 ± 1.218 (n=5); Adaptive 27.51 ± 0.588 (n=5); 첫 시도 유효만: 27.18 ± 0.321 (n=3) | B1-q5-* terminal_V_noreset | 새 값 12월 / 기존 값 7월 | Stop-restart: in-place (재시작 없음) |

### Q6 (tab:c2-ablation)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:792 BoundGuard, Pred.-match | 5/5 | 5/5 복구; 첫 시도 유효만: 4/4 | B1-q4b-BoundGuard-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:792 BoundGuard, Mispred. | 5/5 | 5/5 복구 | B1-q6-BoundGuard-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:792 BoundGuard, Infeasible | 0/5 bounded | 0/5 복구; 경로 {"revert": 5} | B1-q4-BoundGuard-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 | 12월 경로 이름: revert, exhausted_hold_current, fixed, commit |
| main.tex:793 A, Pred.-match | 2/5 | 0/3 복구; 첫 시도 유효만: 0/2 [n<5] | B1-q4b-A-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:793 A, Mispred. | 0/5 | 0/5 복구; 첫 시도 유효만: 0/3 | B1-q6-A-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:793 A, Infeasible | 0/5 bounded | 0/5 복구; 첫 시도 유효만: 0/4; 경로 {"revert": 2, "exhausted_hold_current": 3} | B1-q4-A-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 | 12월 경로 이름: revert, exhausted_hold_current, fixed, commit |
| main.tex:794 B, Pred.-match | 5/5 | 5/5 복구; 첫 시도 유효만: 4/4 | B1-q4b-B-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:794 B, Mispred. | 0/5 | 0/5 복구 | B1-q6-B-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:794 B, Infeasible | 0/5 bounded | 0/5 복구; 경로 {"fixed": 5} | B1-q4-B-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 | 12월 경로 이름: revert, exhausted_hold_current, fixed, commit |
| main.tex:795 C, Pred.-match | 5/5 | 5/5 복구 | B1-q4b-C-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:795 C, Mispred. | 0/5 | 0/5 복구 | B1-q6-C-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:795 C, Infeasible | 0/5 bounded | 0/5 복구; 경로 {"exhausted_hold_current": 5} | B1-q4-C-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 | 12월 경로 이름: revert, exhausted_hold_current, fixed, commit |
| main.tex:797 Adaptive, Pred.-match | 5/5 | 5/5 복구; 첫 시도 유효만: 4/4 | B1-q4b-Adaptive-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:797 Adaptive, Mispred. | 0/5 | 0/5 복구 | B1-q6-Adaptive-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 |  |
| main.tex:797 Adaptive, Infeasible | 0/5 bounded | 0/5 복구; 경로 {"fixed": 5} | B1-q4-Adaptive-condB-n5-shedoff all_recovered, paths | 새 값 12월 / 기존 값 7월 | 12월 경로 이름: revert, exhausted_hold_current, fixed, commit |

### Q6 본문

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| main.tex:816 B, C 종단 V (misprediction) | ≈3.3 | B 2.858 ± 0.092 (n=5); C 2.923 ± 0.181 (n=5) | B1-q6-{B,C} terminal_V_noreset | 새 값 12월 / 기존 값 7월 |  |
| main.tex:816 B, C transition 수 (misprediction) | not a single transition | B 0.000 ± 0.000 (n=5); C 0.000 ± 0.000 (n=5) | B1-q6-{B,C} executor.log 'hot-swap complete' 수 | 새 값 12월 / 기존 값 7월 |  |
| main.tex:818 A 종단 V (misprediction) | 51.7 ± 0.2 | 21.69 ± 25.79 (n=5); 첫 시도 유효만: 18.65 ± 27.28 (n=3) | B1-q6-A-condB-n5-shedoff terminal_V_noreset | 새 값 12월 / 기존 값 7월 | 경로 {"revert": 5}; 착지 복귀 cand_2 ×3, 복귀 cand_4 ×2; 7월 정의 (94 s 창): 21.69 ± 25.79 (n=5); 첫 시도 유효만: 18.65 ± 27.28 (n=3) |
| main.tex:818 A / 무전환 변형 종단 V 비 | 16 times | 7.4–7.6× | B1-q6-A ÷ B1-q6-{B,C,Adaptive} | 새 값 12월 / 기존 값 7월 | Cell 평균의 비의 최소–최대 |
| main.tex:818 A 대 BoundGuard transition 수 | 7 대 6 | A 7.000 ± 0.000 (n=5); 첫 시도 유효만: 7.000 ± 0.000 (n=3); BoundGuard 6.000 ± 0.000 (n=5) | B1-q6-* executor.log 'hot-swap complete' 수 | 새 값 12월 / 기존 값 7월 |  |
| main.tex:818 누적 위반 A 대 Adaptive | 2226 ± 34 대 264 ± 4 | 원고 정의 ∫V dt (94 s): A 1476 ± 1149 (n=5); 첫 시도 유효만: 1503 ± 1020 (n=3); Adaptive 231.4 ± 4.026 (n=5) \| 위반 적분 (공통 구간): A 1002 ± 667.0 (n=5); 첫 시도 유효만: 1089 ± 482.5 (n=3); Adaptive 90.66 ± 2.790 (n=5) | B1-q6-{A,Adaptive} | 새 값 12월 / 기존 값 7월 | 정의 차이는 3.9절 |
| main.tex:818 A 복구와 transition (pred.-match) | 2 of 5, 15 대 6 | 0/3 복구; 첫 시도 유효만: 0/2 [n<5]; A 17.00 ± 0.000 (n=3); 첫 시도 유효만: run별 17.00, 17.00 (n=2, 통계 없음); 나머지 BoundGuard 6.000, B 6.000, C 6.000, Adaptive 6.000 | B1-q4b-* | 새 값 12월 / 기존 값 7월 |  |
| main.tex:820 A가 깨진 run (pred.-match) | 3 of 5 | 미복구 3/3 | B1-q4b-A-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 | 유효 run 3개 |
| main.tex:822 fluid simulation 재현 오차 | 8% | 대응 cell 없음 | – | 해석 (simulation) |  |

### fig:c2-ablation (그림 값)

| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |
|---|---|---|---|---|---|
| q6_bg_lastV | 0.0 ± 0.0 | 0.091 ± 0.181 (n=5) | B1-q6-BoundGuard-condB-n5-shedoff terminal_V_noreset | 새 값 12월 / 기존 값 7월 |  |
| q6_bg_recoveries | 5/5 | 5/5 복구 | B1-q6-BoundGuard-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q6_bg_hotswaps | 6 | 6.000 ± 0.000 (n=5) | B1-q6-BoundGuard-condB-n5-shedoff executor.log | 새 값 12월 / 기존 값 7월 |  |
| q6_a_lastV | 51.7 ± 0.2 | 21.69 ± 25.79 (n=5); 첫 시도 유효만: 18.65 ± 27.28 (n=3) | B1-q6-A-condB-n5-shedoff terminal_V_noreset | 새 값 12월 / 기존 값 7월 |  |
| q6_a_recoveries | 0/5 | 0/5 복구; 첫 시도 유효만: 0/3 | B1-q6-A-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q6_a_hotswaps | 7 | 7.000 ± 0.000 (n=5); 첫 시도 유효만: 7.000 ± 0.000 (n=3) | B1-q6-A-condB-n5-shedoff executor.log | 새 값 12월 / 기존 값 7월 |  |
| q6_b_lastV | 3.2 ± 0.1 | 2.858 ± 0.092 (n=5) | B1-q6-B-condB-n5-shedoff terminal_V_noreset | 새 값 12월 / 기존 값 7월 |  |
| q6_b_recoveries | 0/5 | 0/5 복구 | B1-q6-B-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q6_b_hotswaps | 0 | 0.000 ± 0.000 (n=5) | B1-q6-B-condB-n5-shedoff executor.log | 새 값 12월 / 기존 값 7월 |  |
| q6_c_lastV | 3.4 ± 0.1 | 2.923 ± 0.181 (n=5) | B1-q6-C-condB-n5-shedoff terminal_V_noreset | 새 값 12월 / 기존 값 7월 |  |
| q6_c_recoveries | 0/5 | 0/5 복구 | B1-q6-C-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q6_c_hotswaps | 0 | 0.000 ± 0.000 (n=5) | B1-q6-C-condB-n5-shedoff executor.log | 새 값 12월 / 기존 값 7월 |  |
| q6_adaptive_lastV | 3.2 ± 0.1 | 2.854 ± 0.139 (n=5) | B1-q6-Adaptive-condB-n5-shedoff terminal_V_noreset | 새 값 12월 / 기존 값 7월 |  |
| q6_adaptive_recoveries | 0/5 | 0/5 복구 | B1-q6-Adaptive-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q6_adaptive_hotswaps | 0 | 0.000 ± 0.000 (n=5) | B1-q6-Adaptive-condB-n5-shedoff executor.log | 새 값 12월 / 기존 값 7월 |  |
| q4b_bg_persist | 13.4 ± 0.8 s | 14.19 ± 0.841 (n=5); 첫 시도 유효만: 14.49 ± 0.595 (n=4) | B1-q4b-BoundGuard-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| q4b_b_persist | 13.2 ± 0.4 s | 14.57 ± 1.127 (n=5); 첫 시도 유효만: 14.96 ± 0.817 (n=4) | B1-q4b-B-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| q4b_c_persist | 13.8 ± 1.2 s | 14.19 ± 1.085 (n=5) | B1-q4b-C-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| q4b_adaptive_persist | 13.0 ± 0.6 s | 13.98 ± 0.688 (n=5); 첫 시도 유효만: 13.99 ± 0.794 (n=4) | B1-q4b-Adaptive-condB-n5-shedoff persist_from_fv_s | 새 값 12월 / 기존 값 7월 |  |
| q4b_bg_recoveries | 5/5 | 5/5 복구; 첫 시도 유효만: 4/4 | B1-q4b-BoundGuard-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q4b_a_recoveries | 2/5 | 0/3 복구; 첫 시도 유효만: 0/2 [n<5] | B1-q4b-A-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q4b_b_recoveries | 5/5 | 5/5 복구; 첫 시도 유효만: 4/4 | B1-q4b-B-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q4b_c_recoveries | 5/5 | 5/5 복구 | B1-q4b-C-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |
| q4b_adaptive_recoveries | 5/5 | 5/5 복구; 첫 시도 유효만: 4/4 | B1-q4b-Adaptive-condB-n5-shedoff | 새 값 12월 / 기존 값 7월 |  |

## 2. Q4: method별 terminal V와 peak V

12월 세 정의를 나란히 둔다. 평가용 V run 전체 (`cells.csv`), controller V run 전체 (`cells.csv`), 7월 정의 (v_score, 첫 행부터 94 s 창, 이 script).

| Method | 기존 terminal (7월) | 새 terminal, v_score_noreset | 새 terminal, v_score | 새 terminal, 94 s 창 | 기존 peak (7월) | 새 peak, v_score_noreset | 새 peak, v_score | 새 peak, 94 s 창 | 12월 경로 |
|---|---|---|---|---|---|---|---|---|---|
| BoundGuard | 362.5 ± 112.2 | 326.2 ± 159.7 (n=5) | 326.2 ± 159.7 (n=5) | 326.2 ± 159.7 (n=5) | 480.3 ± 46.4 | 586.6 ± 66.90 (n=5) | 586.6 ± 66.90 (n=5) | 586.6 ± 66.90 (n=5) | {"revert": 5} |
| A | 352.1 ± 130.5 | 327.9 ± 44.30 (n=5); 첫 시도 유효만: 320.3 ± 47.30 (n=4) | 327.9 ± 44.30 (n=5); 첫 시도 유효만: 320.3 ± 47.30 (n=4) | 327.9 ± 44.30 (n=5); 첫 시도 유효만: 320.3 ± 47.30 (n=4) | 670.8 ± 148.4 | 395.2 ± 34.83 (n=5); 첫 시도 유효만: 389.5 ± 37.51 (n=4) | 395.2 ± 34.83 (n=5); 첫 시도 유효만: 389.5 ± 37.51 (n=4) | 395.2 ± 34.83 (n=5); 첫 시도 유효만: 389.5 ± 37.51 (n=4) | {"revert": 2, "exhausted_hold_current": 3} |
| B | 294.2 ± 2.8 | 275.3 ± 3.798 (n=5) | 275.3 ± 3.798 (n=5) | 275.0 ± 3.966 (n=5) | 298.2 ± 3.0 | 281.9 ± 1.917 (n=5) | 281.9 ± 1.917 (n=5) | 281.9 ± 1.917 (n=5) | {"fixed": 5} |
| C | 292.6 ± 3.7 | 273.1 ± 4.774 (n=5) | 273.1 ± 4.774 (n=5) | 273.1 ± 4.774 (n=5) | 298.7 ± 3.2 | 282.3 ± 2.116 (n=5) | 282.3 ± 2.116 (n=5) | 282.3 ± 2.116 (n=5) | {"exhausted_hold_current": 5} |
| Adaptive | 315.1 ± 10.7 | 274.2 ± 3.681 (n=5) | 274.2 ± 3.681 (n=5) | 274.6 ± 3.731 (n=5) | 322.8 ± 10.9 | 281.5 ± 2.620 (n=5) | 281.5 ± 2.620 (n=5) | 281.5 ± 2.620 (n=5) | {"fixed": 5} |

- 근거 cell: `B1-q4-<method>-condB-n5-shedoff`. 기존 값: `fig/confirmed_values.json` `q4_*_lastV`, `q4_*_maxV` (7/29, n=5, pstdev).
- 원고 L744의 "146" 과 "75–78" 은 7/24 run의 값이다. 대응 cell 없음 (1절 Q4 행).

## 3. 3.9 확인: 원고의 누적 위반 지표와 공통 구간의 두 값

원고의 정의 (인용):

- `main.tex:609`: "Failure persistence measures the duration for which $V(t) > \epsilon$, while cumulative violation captures the time-integrated excess above the threshold."
- `main.tex:621` (fig:q13-cumulative caption): "Cumulative QoS violation $\int V(t)\,dt$ over the same runs."
- `main.tex:626`: "computed over a window fixed at $94$\,s for every method so that the ratio is not an artifact of unequal observation lengths."
- 7월 값을 낸 code (`scripts/aggregate_v33_campaign.py` 머리말): "cumV    time-weighted integral of v_score over the window (1 s samples -> sum)", 창은 "a window of fixed length from the first sample".

공통 구간의 정의 (`aggregate_v43.py` 머리말, 인용):

- "viol_time_common = sum over window rows of dt where v_score_noreset > EPS; dt = next row's epoch - this row's epoch, the last window row runs to min(next row, t0 + W). The part from t0 to the first window row is not counted (no row value there)."
- "viol_integral_common = same sum of max(0, v_score_noreset - EPS) * dt."
- 창: "t0 = first rate_change with combo=combination_burst; W from common_window.json". 주 실험의 W (`per_run.csv` `W_s`): q13gpu 64 s; q13npu 64 s; q3 64 s; q4 52 s; q4b 52 s; q5 64 s; q6 52 s.
- 지시문 v4.3 3.9의 표: 위반 시간 = "`v_score_noreset > ε` 인 시간 (s). 행의 값이 다음 행까지 이어진다고 보고 실제 시각으로 더한다", 위반 적분 = "max(0, `v_score_noreset` − ε) 를 같은 방식으로 시간에 대해 더한 값".

**판정: 다름.**

| 항목 | 원고 | 위반 적분 (공통 구간) | 위반 시간 (공통 구간) |
|---|---|---|---|
| 피적분 | caption: V(t). 본문: "excess above the threshold". 7월 code: v_score (ε를 빼지 않음) | max(0, V − ε) | V > ε 인 시간 (적분이 아니라 길이) |
| V | v_score (reset이 있는 V) | v_score_noreset | v_score_noreset |
| 창의 시작 | 첫 metrics 행 | burst의 첫 rate_change | burst의 첫 rate_change |
| 창의 길이 | 94 s (run이 짧으면 run 전체) | W (64 또는 52 s) | W |
| 시간 가중 | 7월 code는 1 s 행의 합 | 행 간격 dt | 행 간격 dt |

- 원고 안에서도 caption (∫V dt) 과 본문 (threshold 위의 초과분) 이 다르다. 그래서 원고 정의로 두 가지를 냈다.
- 원고의 "failure persistence" 는 본문에서 "V > ε 인 시간" 이다. 7월 값은 t_recover − 첫 위반이다 (`docs/main_rerun_report.md` 1절). 위반 시간 (공통 구간) 과도 정의가 다르다. 12월의 t_recover − 첫 위반은 `cells.csv` `persist_from_fv_s` 다.

원고 정의로 다시 계산한 값 (cell별, 유효 run 전체, 첫 시도 유효만 값은 다를 때 덧붙임). 규칙은 script 머리말:

| Cell | n | ∫V dt, v_score, 94 s | Σ V (행 합), v_score, 94 s (7월 code) | ∫max(0,V−ε) dt, v_score, 94 s | ∫V dt, v_score_noreset, 94 s | ∫max(0,V−ε) dt, v_score_noreset, 94 s | 위반 적분 (공통) | 위반 시간 (공통, s) | 구간 안의 판정 |
|---|---|---|---|---|---|---|---|---|---|
| B1-q13gpu-Adaptive-condB-n5-shedoff | 5 | 180.3 ± 9.328 (n=5); 첫 시도 유효만: 180.0 ± 10.74 (n=4) | 180.4 ± 9.369 (n=5); 첫 시도 유효만: 180.1 ± 10.79 (n=4) | 165.5 ± 9.126 (n=5); 첫 시도 유효만: 165.3 ± 10.52 (n=4) | 180.3 ± 9.328 (n=5); 첫 시도 유효만: 180.0 ± 10.74 (n=4) | 165.5 ± 9.126 (n=5); 첫 시도 유효만: 165.3 ± 10.52 (n=4) | 165.5 ± 9.125 (n=5); 첫 시도 유효만: 165.3 ± 10.52 (n=4) | 14.76 ± 0.463 (n=5); 첫 시도 유효만: 14.70 ± 0.513 (n=4) | {"복구": 5} |
| B1-q13gpu-BoundGuard-condB-n5-shedoff | 5 | 166.4 ± 3.727 (n=5) | 166.4 ± 3.714 (n=5) | 152.0 ± 3.155 (n=5) | 166.4 ± 3.727 (n=5) | 152.0 ± 3.155 (n=5) | 152.0 ± 3.155 (n=5) | 14.37 ± 1.122 (n=5) | {"복구": 5} |
| B1-q13gpu-Static-condB-n5-shedoff | 5 | 1295 ± 6.166 (n=5) | 1306 ± 4.401 (n=5) | 1201 ± 6.044 (n=5) | 1295 ± 6.166 (n=5) | 1201 ± 6.044 (n=5) | 746.4 ± 7.835 (n=5) | 58.25 ± 0.199 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q13gpu-Stop-restart-condB-n5-shedoff | 5 | 230.1 ± 77.49 (n=5); 첫 시도 유효만: 246.3 ± 79.16 (n=4) | 219.3 ± 75.29 (n=5); 첫 시도 유효만: 232.7 ± 79.72 (n=4) | 215.4 ± 77.42 (n=5); 첫 시도 유효만: 231.6 ± 79.01 (n=4) | 230.1 ± 77.49 (n=5); 첫 시도 유효만: 246.3 ± 79.16 (n=4) | 215.4 ± 77.42 (n=5); 첫 시도 유효만: 231.6 ± 79.01 (n=4) | 215.4 ± 77.42 (n=5); 첫 시도 유효만: 231.6 ± 79.01 (n=4) | 14.80 ± 0.445 (n=5); 첫 시도 유효만: 14.75 ± 0.497 (n=4) | {"복구": 5} |
| B1-q13npu-Adaptive-condB-n5-shedoff | 5 | 156.6 ± 7.761 (n=5) | 156.6 ± 7.825 (n=5) | 142.6 ± 7.219 (n=5) | 156.6 ± 7.761 (n=5) | 142.6 ± 7.219 (n=5) | 142.6 ± 7.220 (n=5) | 13.98 ± 0.689 (n=5) | {"복구": 5} |
| B1-q13npu-BoundGuard-condB-n5-shedoff | 5 | 181.2 ± 13.09 (n=5) | 181.3 ± 13.14 (n=5) | 166.3 ± 12.35 (n=5) | 181.2 ± 13.09 (n=5) | 166.3 ± 12.35 (n=5) | 166.3 ± 12.35 (n=5) | 14.78 ± 1.077 (n=5) | {"복구": 5} |
| B1-q13npu-Static-condB-n5-shedoff | 5 | 1299 ± 3.496 (n=5) | 1305 ± 6.160 (n=5) | 1205 ± 3.496 (n=5) | 1299 ± 3.496 (n=5) | 1205 ± 3.496 (n=5) | 746.3 ± 3.227 (n=5) | 58.16 ± 0.059 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q13npu-Stop-restart-condB-n5-shedoff | 5 | 195.1 ± 24.96 (n=5) | 186.7 ± 17.93 (n=5) | 180.3 ± 25.11 (n=5) | 195.1 ± 24.96 (n=5) | 180.3 ± 25.11 (n=5) | 180.3 ± 25.11 (n=5) | 14.80 ± 0.447 (n=5) | {"복구": 5} |
| B1-q3-Adaptive-condB-n5-shedoff | 5 | 230.5 ± 3.708 (n=5) | 233.3 ± 3.719 (n=5) | 148.5 ± 3.368 (n=5) | 230.5 ± 3.708 (n=5) | 148.5 ± 3.368 (n=5) | 112.3 ± 2.769 (n=5) | 61.31 ± 0.707 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q3-BoundGuard-condB-n5-shedoff | 5 | 387.3 ± 58.15 (n=5) | 267.4 ± 48.43 (n=5) | 358.0 ± 58.51 (n=5) | 387.3 ± 58.15 (n=5) | 358.0 ± 58.51 (n=5) | 358.0 ± 58.51 (n=5) | 26.40 ± 1.016 (n=5) | {"복구": 5} |
| B1-q3-Static-condB-n5-shedoff | 5 | 268.1 ± 3.761 (n=5) | 270.3 ± 3.575 (n=5) | 174.9 ± 3.661 (n=5) | 268.1 ± 3.761 (n=5) | 174.9 ± 3.661 (n=5) | 110.0 ± 2.674 (n=5) | 58.33 ± 0.085 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q3-Stop-restart-condB-n5-shedoff | 5 | 233.8 ± 12.07 (n=5) | 236.6 ± 12.24 (n=5) | 151.6 ± 11.86 (n=5) | 233.8 ± 12.07 (n=5) | 151.6 ± 11.86 (n=5) | 114.4 ± 8.633 (n=5) | 61.51 ± 0.838 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q4-A-condB-n5-shedoff | 5 | 11844 ± 1272 (n=5); 첫 시도 유효만: 12077 ± 1340 (n=4) | 12173 ± 1234 (n=5); 첫 시도 유효만: 12403 ± 1294 (n=4) | 11789 ± 1272 (n=5); 첫 시도 유효만: 12022 ± 1340 (n=4) | 11844 ± 1272 (n=5); 첫 시도 유효만: 12077 ± 1340 (n=4) | 11789 ± 1272 (n=5); 첫 시도 유효만: 12022 ± 1340 (n=4) | 10853 ± 1371 (n=5); 첫 시도 유효만: 11076 ± 1475 (n=4) | 51.11 ± 0.275 (n=5); 첫 시도 유효만: 51.05 ± 0.289 (n=4) | {"미복구 (W에서 중도절단)": 5} |
| B1-q4-Adaptive-condB-n5-shedoff | 5 | 20728 ± 113.4 (n=5) | 20728 ± 113.4 (n=5) | 20644 ± 113.4 (n=5) | 20728 ± 113.4 (n=5) | 20644 ± 113.4 (n=5) | 11845 ± 52.91 (n=5) | 50.81 ± 0.011 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q4-B-condB-n5-shedoff | 5 | 20813 ± 169.1 (n=5) | 20924 ± 229.1 (n=5) | 20729 ± 169.1 (n=5) | 20813 ± 169.1 (n=5) | 20729 ± 169.1 (n=5) | 11909 ± 119.1 (n=5) | 51.40 ± 0.547 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q4-BoundGuard-condB-n5-shedoff | 5 | 18647 ± 750.1 (n=5) | 18970 ± 655.8 (n=5) | 18581 ± 749.7 (n=5) | 18646 ± 750.1 (n=5) | 18581 ± 749.7 (n=5) | 13196 ± 481.5 (n=5) | 51.20 ± 0.418 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q4-C-condB-n5-shedoff | 5 | 16358 ± 133.1 (n=5) | 16631 ± 136.8 (n=5) | 16290 ± 133.2 (n=5) | 16358 ± 133.1 (n=5) | 16290 ± 133.2 (n=5) | 11879 ± 123.3 (n=5) | 50.80 ± 0.001 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q4b-A-condB-n5-shedoff | 3 | 606.9 ± 12.21 (n=3); 첫 시도 유효만: run별 603.0, 597.0 (n=2, 통계 없음) | 617.5 ± 12.22 (n=3); 첫 시도 유효만: run별 613.8, 607.6 (n=2, 통계 없음) | 549.2 ± 10.86 (n=3); 첫 시도 유효만: run별 546.1, 540.2 (n=2, 통계 없음) | 606.9 ± 12.21 (n=3); 첫 시도 유효만: run별 603.0, 597.0 (n=2, 통계 없음) | 549.2 ± 10.86 (n=3); 첫 시도 유효만: run별 546.1, 540.2 (n=2, 통계 없음) | 326.5 ± 6.490 (n=3); 첫 시도 유효만: 값 없음 | 33.68 ± 0.592 (n=3); 첫 시도 유효만: 값 없음 | {"미복구 (W에서 중도절단)": 3} |
| B1-q4b-Adaptive-condB-n5-shedoff | 5 | 169.0 ± 7.379 (n=5); 첫 시도 유효만: 167.6 ± 7.744 (n=4) | 169.1 ± 7.392 (n=5); 첫 시도 유효만: 167.7 ± 7.756 (n=4) | 154.5 ± 7.187 (n=5); 첫 시도 유효만: 153.3 ± 7.624 (n=4) | 169.0 ± 7.379 (n=5); 첫 시도 유효만: 167.6 ± 7.744 (n=4) | 154.5 ± 7.187 (n=5); 첫 시도 유효만: 153.3 ± 7.624 (n=4) | 154.5 ± 7.187 (n=5); 첫 시도 유효만: 153.3 ± 7.624 (n=4) | 13.98 ± 0.688 (n=5); 첫 시도 유효만: 13.99 ± 0.794 (n=4) | {"복구": 5} |
| B1-q4b-B-condB-n5-shedoff | 5 | 174.5 ± 12.05 (n=5); 첫 시도 유효만: 178.8 ± 8.486 (n=4) | 174.6 ± 12.08 (n=5); 첫 시도 유효만: 178.9 ± 8.458 (n=4) | 159.7 ± 11.03 (n=5); 첫 시도 유효만: 163.5 ± 8.060 (n=4) | 174.5 ± 12.05 (n=5); 첫 시도 유효만: 178.8 ± 8.486 (n=4) | 159.7 ± 11.03 (n=5); 첫 시도 유효만: 163.5 ± 8.060 (n=4) | 159.7 ± 11.03 (n=5); 첫 시도 유효만: 163.5 ± 8.060 (n=4) | 14.57 ± 1.127 (n=5); 첫 시도 유효만: 14.96 ± 0.817 (n=4) | {"복구": 5} |
| B1-q4b-BoundGuard-condB-n5-shedoff | 5 | 164.9 ± 9.673 (n=5); 첫 시도 유효만: 167.8 ± 8.312 (n=4) | 165.0 ± 9.694 (n=5); 첫 시도 유효만: 167.9 ± 8.322 (n=4) | 150.5 ± 9.383 (n=5); 첫 시도 유효만: 153.3 ± 8.088 (n=4) | 164.9 ± 9.673 (n=5); 첫 시도 유효만: 167.8 ± 8.312 (n=4) | 150.5 ± 9.383 (n=5); 첫 시도 유효만: 153.3 ± 8.088 (n=4) | 150.5 ± 9.383 (n=5); 첫 시도 유효만: 153.3 ± 8.088 (n=4) | 14.19 ± 0.841 (n=5); 첫 시도 유효만: 14.49 ± 0.595 (n=4) | {"복구": 5} |
| B1-q4b-C-condB-n5-shedoff | 5 | 165.4 ± 15.80 (n=5) | 165.4 ± 15.80 (n=5) | 151.1 ± 16.30 (n=5) | 165.4 ± 15.80 (n=5) | 151.1 ± 16.30 (n=5) | 151.1 ± 16.30 (n=5) | 14.19 ± 1.086 (n=5) | {"복구": 5} |
| B1-q5-Adaptive-condB-n5-shedoff | 5 | 2376 ± 17.77 (n=5); 첫 시도 유효만: 2372 ± 6.929 (n=3) | 2403 ± 18.25 (n=5); 첫 시도 유효만: 2399 ± 7.188 (n=3) | 2283 ± 17.80 (n=5); 첫 시도 유효만: 2279 ± 6.986 (n=3) | 2381 ± 19.52 (n=5); 첫 시도 유효만: 2381 ± 15.43 (n=3) | 2288 ± 19.33 (n=5); 첫 시도 유효만: 2287 ± 14.91 (n=3) | 1646 ± 9.401 (n=5); 첫 시도 유효만: 1645 ± 7.192 (n=3) | 63.71 ± 0.223 (n=5); 첫 시도 유효만: 63.64 ± 0.288 (n=3) | {"미복구 (W에서 중도절단)": 5} |
| B1-q5-BoundGuard-condB-n5-shedoff | 5 | 676.5 ± 326.9 (n=5) | 480.8 ± 195.0 (n=5) | 637.4 ± 313.7 (n=5) | 681.1 ± 330.8 (n=5) | 642.0 ± 317.6 (n=5) | 529.8 ± 311.4 (n=5) | 19.84 ± 9.232 (n=5) | {"복구": 5} |
| B1-q5-Static-condB-n5-shedoff | 5 | 2547 ± 73.04 (n=5) | 2569 ± 63.18 (n=5) | 2454 ± 72.66 (n=5) | 2568 ± 65.07 (n=5) | 2475 ± 64.72 (n=5) | 1539 ± 38.17 (n=5) | 57.98 ± 0.138 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q5-Stop-restart-condB-n5-shedoff | 5 | 2367 ± 35.87 (n=5) | 2395 ± 36.72 (n=5) | 2274 ± 35.85 (n=5) | 2378 ± 36.83 (n=5) | 2285 ± 36.89 (n=5) | 1641 ± 26.62 (n=5) | 63.41 ± 0.222 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q6-A-condB-n5-shedoff | 5 | 1476 ± 1149 (n=5); 첫 시도 유효만: 1503 ± 1020 (n=3) | 924.4 ± 1013 (n=5); 첫 시도 유효만: 808.8 ± 1050 (n=3) | 1410 ± 1145 (n=5); 첫 시도 유효만: 1435 ± 1020 (n=3) | 1476 ± 1149 (n=5); 첫 시도 유효만: 1503 ± 1020 (n=3) | 1410 ± 1145 (n=5); 첫 시도 유효만: 1435 ± 1020 (n=3) | 1002 ± 667.0 (n=5); 첫 시도 유효만: 1089 ± 482.5 (n=3) | 45.27 ± 6.278 (n=5); 첫 시도 유효만: 48.01 ± 0.210 (n=3) | {"미복구 (W에서 중도절단)": 5} |
| B1-q6-Adaptive-condB-n5-shedoff | 5 | 231.4 ± 4.026 (n=5) | 234.3 ± 4.088 (n=5) | 149.4 ± 4.171 (n=5) | 231.4 ± 4.026 (n=5) | 149.4 ± 4.171 (n=5) | 90.66 ± 2.790 (n=5) | 49.31 ± 0.001 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q6-B-condB-n5-shedoff | 5 | 235.4 ± 3.044 (n=5) | 238.3 ± 3.092 (n=5) | 152.9 ± 2.958 (n=5) | 235.4 ± 3.044 (n=5) | 152.9 ± 2.958 (n=5) | 92.17 ± 2.441 (n=5) | 50.21 ± 0.549 (n=5) | {"미복구 (W에서 중도절단)": 5} |
| B1-q6-BoundGuard-condB-n5-shedoff | 5 | 399.0 ± 28.71 (n=5) | 284.2 ± 30.11 (n=5) | 370.9 ± 28.58 (n=5) | 399.0 ± 28.71 (n=5) | 370.9 ± 28.58 (n=5) | 370.9 ± 28.58 (n=5) | 26.79 ± 1.319 (n=5) | {"복구": 5} |
| B1-q6-C-condB-n5-shedoff | 5 | 190.6 ± 10.46 (n=5) | 193.5 ± 10.63 (n=5) | 124.2 ± 10.30 (n=5) | 190.6 ± 10.46 (n=5) | 124.2 ± 10.30 (n=5) | 94.43 ± 8.063 (n=5) | 50.11 ± 0.449 (n=5) | {"미복구 (W에서 중도절단)": 5} |

- 94 s 창은 첫 metrics 행부터다. Run이 94 s보다 짧은 cell (예: q4 A, q3 BoundGuard) 은 run 전체를 쓴다. 7월 code와 같다.
- Run의 마지막 행은 dt = 0 이다. 행이 2 s 넘게 빈 곳은 앞 행의 값이 이어진다고 본다 (시간 가중 값만).

## 4. Q1.5의 7월 값

- Q1.5는 다시 돌리지 않았다. `tab:b2` 의 값은 모두 7월 값이다.
- Stop-restart β_B=0.5의 22.93% (GPU) 와 22.42% (NPU) 는 "7월 기록에서 reset으로 누락된 drop을 보정해 재계산한 miss rate"다. 원고의 20% 는 마지막 행의 drop (0) 으로 계산한 값이다 (`03_offline/offline_report.md` 1-3: 0.1957, 0.1996).
- 복원한 drop 수는 하한이다: GPU 평균 250.2 (run별 238–269), NPU 평균 141.0 (run별 120–155).
- 한계:
  - Drop은 1 s 간격으로만 남아 있다. Reset 직전의 증가분은 빠질 수 있다.
  - 종료 시 미완료 요청은 7월 기록에 없다. 도착 수는 `served + 복원한 drop` 으로 계산했다.
  - 미완료 요청이 없다는 한계는 Q1.5의 모든 cell에 해당한다.
- Pilot 2차의 R15는 새 계측의 검산이다. 7월 값을 확정한 것이 아니다.

## 5. 7/29 결과와 달라진 cell

비교 대상: `docs/main_rerun_report.md` 1절의 7/29 cell 표. 12월 값의 정의는 7월과 맞췄다. 회복 k/n과 persist는 `cells.csv` (평가용 V), 종단 V와 cumV는 7월 code의 정의 (v_score, 첫 행부터 94 s 창, 행 합), hot-swap은 `executor.log` 의 "hot-swap complete" 줄 수, 착지는 복구한 run의 마지막 `metrics.csv` 행의 combination (복구 run이 없으면 "—"). 달라짐의 규칙은 script 머리말 (7월 표의 자릿수로 반올림해 다르면 달라짐). 해석은 붙이지 않는다.

| Cell | 달라진 항목 (7월 → 12월) |
|---|---|
| B1-q13gpu-BoundGuard-condB-n5-shedoff | persist 13.2 ± 0.7 → 14.4 ± 1.1; cumV (94 s 창, 7월 code) 147 ± 5 → 166.4 ± 3.714 (n=5) |
| B1-q13gpu-Adaptive-condB-n5-shedoff | persist 14.0 ± 0.0 → 14.8 ± 0.5; cumV (94 s 창, 7월 code) 155 ± 7 → 180.4 ± 9.369 (n=5) |
| B1-q13gpu-Stop-restart-condB-n5-shedoff | persist 15.2 ± 0.4 → 14.8 ± 0.4; cumV (94 s 창, 7월 code) 162 ± 5 → 219.3 ± 75.29 (n=5) |
| B1-q13gpu-Static-condB-n5-shedoff | cumV (94 s 창, 7월 code) 1279 ± 1 → 1306 ± 4.401 (n=5) |
| B1-q13npu-BoundGuard-condB-n5-shedoff | persist 13.4 ± 0.5 → 14.8 ± 1.1; cumV (94 s 창, 7월 code) 150 ± 7 → 181.3 ± 13.14 (n=5) |
| B1-q13npu-Adaptive-condB-n5-shedoff | persist 13.6 ± 0.5 → 14.0 ± 0.7; cumV (94 s 창, 7월 code) 151 ± 8 → 156.6 ± 7.825 (n=5) |
| B1-q13npu-Stop-restart-condB-n5-shedoff | persist 13.8 ± 0.4 → 14.8 ± 0.4; cumV (94 s 창, 7월 code) 159 ± 10 → 186.7 ± 17.93 (n=5) |
| B1-q13npu-Static-condB-n5-shedoff | cumV (94 s 창, 7월 code) 1295 ± 7 → 1305 ± 6.160 (n=5) |
| B1-q3-BoundGuard-condB-n5-shedoff | persist 30.4 ± 0.5 → 26.6 ± 0.9; 종단 V (94 s 창) 0.0 → 0.096 ± 0.133 (n=5); cumV (94 s 창, 7월 code) 280 ± 33 → 267.4 ± 48.43 (n=5) |
| B1-q3-Adaptive-condB-n5-shedoff | 종단 V (94 s 창) 3.5 ± 0.1 → 2.816 ± 0.095 (n=5); cumV (94 s 창, 7월 code) 292 ± 4 → 233.3 ± 3.719 (n=5) |
| B1-q3-Stop-restart-condB-n5-shedoff | 종단 V (94 s 창) 3.4 ± 0.1 → 2.835 ± 0.187 (n=5); cumV (94 s 창, 7월 code) 289 ± 8 → 236.6 ± 12.24 (n=5) |
| B1-q3-Static-condB-n5-shedoff | 종단 V (94 s 창) 3.5 ± 0.1 → 2.780 ± 0.080 (n=5); cumV (94 s 창, 7월 code) 336 ± 6 → 270.3 ± 3.575 (n=5) |
| B1-q6-BoundGuard-condB-n5-shedoff | 종단 V (94 s 창) 0.0 → 0.091 ± 0.181 (n=5); cumV (94 s 창, 7월 code) 303 ± 59 → 284.2 ± 30.11 (n=5) |
| B1-q6-A-condB-n5-shedoff | 종단 V (94 s 창) 51.7 ± 0.2 → 21.69 ± 25.79 (n=5); cumV (94 s 창, 7월 code) 2226 ± 34 → 924.4 ± 1013 (n=5) |
| B1-q6-C-condB-n5-shedoff | 종단 V (94 s 창) 3.4 ± 0.1 → 2.923 ± 0.181 (n=5); cumV (94 s 창, 7월 code) 216 ± 6 → 193.5 ± 10.63 (n=5) |
| B1-q6-B-condB-n5-shedoff | 종단 V (94 s 창) 3.2 ± 0.1 → 2.858 ± 0.092 (n=5); cumV (94 s 창, 7월 code) 265 ± 2 → 238.3 ± 3.092 (n=5) |
| B1-q6-Adaptive-condB-n5-shedoff | 종단 V (94 s 창) 3.2 ± 0.1 → 2.854 ± 0.139 (n=5); cumV (94 s 창, 7월 code) 264 ± 4 → 234.3 ± 4.088 (n=5) |
| B1-q5-BoundGuard-condB-n5-shedoff | persist 27.2 ± 0.4 → 32.2 ± 16.1; 종단 V (94 s 창) 0.0 → 0.344 ± 0.246 (n=5); cumV (94 s 창, 7월 code) 382 ± 8 → 480.8 ± 195.0 (n=5) |
| B1-q5-Adaptive-condB-n5-shedoff | 종단 V (94 s 창) 26.7 ± 0.6 → 27.51 ± 0.588 (n=5); cumV (94 s 창, 7월 code) 2390 ± 30 → 2403 ± 18.25 (n=5) |
| B1-q5-Stop-restart-condB-n5-shedoff | 종단 V (94 s 창) 26.9 ± 0.6 → 27.77 ± 1.218 (n=5) |
| B1-q5-Static-condB-n5-shedoff | 종단 V (94 s 창) 27.6 ± 1.3 → 27.39 ± 0.583 (n=5); cumV (94 s 창, 7월 code) 2544 ± 45 → 2569 ± 63.18 (n=5) |
| B1-q4b-BoundGuard-condB-n5-shedoff | persist 13.4 ± 0.8 → 14.2 ± 0.8; cumV (94 s 창, 7월 code) 146 ± 6 → 165.0 ± 9.694 (n=5) |
| B1-q4b-C-condB-n5-shedoff | persist 13.8 ± 1.2 → 14.2 ± 1.1; cumV (94 s 창, 7월 code) 153 ± 10 → 165.4 ± 15.80 (n=5) |
| B1-q4b-B-condB-n5-shedoff | persist 13.2 ± 0.4 → 14.6 ± 1.1; cumV (94 s 창, 7월 code) 147 ± 5 → 174.6 ± 12.08 (n=5) |
| B1-q4b-Adaptive-condB-n5-shedoff | persist 13.0 ± 0.6 → 14.0 ± 0.7; cumV (94 s 창, 7월 code) 146 ± 6 → 169.1 ± 7.392 (n=5) |
| B1-q4b-A-condB-n5-shedoff | 회복 2/5 → 0/3; cumV (94 s 창, 7월 code) 374 ± 183 → 617.5 ± 12.22 (n=3); hot-swap 15 → 17.00 ± 0.000 (n=3) |
| B1-q4-BoundGuard-condB-n5-shedoff | 종단 V (94 s 창) 362.5 ± 112.2 → 326.2 ± 159.7 (n=5); cumV (94 s 창, 7월 code) 17059 ± 250 → 18970 ± 655.8 (n=5) |
| B1-q4-A-condB-n5-shedoff | 종단 V (94 s 창) 352.1 ± 130.5 → 327.9 ± 44.30 (n=5); cumV (94 s 창, 7월 code) 15410 ± 2411 → 12173 ± 1234 (n=5); hot-swap 9 → 7.400 ± 0.548 (n=5) |
| B1-q4-B-condB-n5-shedoff | 종단 V (94 s 창) 294.2 ± 2.8 → 275.0 ± 3.966 (n=5); cumV (94 s 창, 7월 code) 22367 ± 226 → 20924 ± 229.1 (n=5) |
| B1-q4-C-condB-n5-shedoff | 종단 V (94 s 창) 292.6 ± 3.7 → 273.1 ± 4.774 (n=5); cumV (94 s 창, 7월 code) 17724 ± 184 → 16631 ± 136.8 (n=5) |
| B1-q4-Adaptive-condB-n5-shedoff | 종단 V (94 s 창) 315.1 ± 10.7 → 274.6 ± 3.731 (n=5); cumV (94 s 창, 7월 code) 23746 ± 837 → 20728 ± 113.4 (n=5) |

달라지지 않은 cell: 없음.

Q1.5, Q1.1, C3 (Q1.4) 는 다시 돌리지 않았으므로 이 목록에 없다.

달라진 조건 (v4.3 1절, 3절):

- `xfer_lost` (전환 중 유실) 를 센다. Miss rate의 분자에 들어간다 (`(late + qfull + policy + xfer_lost) / arrived`, run 전체).
- F8: revert가 LLM도 복귀 목표로 되돌린다 (`FSRR_REVERT_BG_SYNC=1`). LLM이 있는 revert run의 동작이 7월과 다르다.
- LLM load 시간이 다르다 (`HF_HUB_OFFLINE=1`, cache의 `W8` snapshot).
- Ranking이 다르다: `gkf_*` + 조건 B (7/29는 `deploy_*`). 후보 순서와 구성이 scenario마다 다르다 (`jsa_rerun/REPORT.md` 4절).
- 복구 판정은 `v_score_noreset` 으로 한다. sd는 n−1로 나눈다.

