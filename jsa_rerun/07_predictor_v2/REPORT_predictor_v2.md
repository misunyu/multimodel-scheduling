# BoundGuard JSA: 새 predictor의 수집·학습·평가 보고 (지시문 v5, 평가 기준 v7)

- 작성: 2026-12-10. 숫자는 모두 이 directory의 파일에서 옮겼다. 파일이 없는 값은 "확인 못 함"과 이유를 적었다.
- "새 predictor"는 `rc_arr` 다 (재수집 data, 도착 기준 y2). `rc_cfg` 는 옆에 둔다.
- 지시문 (v3부터) 과 평가 기준 (v5부터) 은 campaign의 결과가 나온 뒤에 고친 판이다. 10절에 고친 곳과 근거를 적었다.
- 재수집 (N3) 과 재확인 (N6) 의 값은 배치마다 빈 상태에서 따로 잰 값이다. "복구"는 N7의 run에서만 말한다.

## 1. 설계

자세한 값은 `design/design.md`, `design/design_v2.json`, `pilot/PILOT_REPORT.md` 에 있다.

- **Group.** 평가 group 94개 (NPU 46, GPU 48). Group = (platform, workload, f).
- **뽑힌 set.** N-group 14개 (N01–N14, 두 platform 공통, seed 20261209, 다시 뽑은 횟수 2). LLM이 있는 set은 N01–N05, N13, N14 (llama1b). E-group은 다섯 조건의 set이다 (E_Q1.3, E_Q3, E_Q5, E_Q4).
- **Rate.** r_ref = 80 fps (조건 B rate 16개 값의 중앙값). N-group은 f = 0.25, 0.5, 1.0 (20, 40, 80 fps). E-group은 조건 rate의 0.75배와 1.25배다.
- **SLO.** 모든 vision view에 `slo_ms` 15. 평가용 V의 SLO와 `late_cum` 의 deadline이 같다 (수집 run 1184개 모두 `slo_equals_deadline` = True).
- **Buffer.** 지시문 3.1의 규칙이 동률이라 정해지지 않았다. 수집 전에 사용자가 정했다. E-group은 그 조건의 값 (E_Q1.3 2, E_Q3·E_Q5 12, E_Q4 300), N-group은 12.
- **바꾼 rate 수준.** 없다. Pilot에서 미달인 수준이 없었다 (수준별 최소 도착 비 0.9995, 0.9997, 0.9997).
- **Run 길이.** 60 s. Pilot의 기준 a–h가 모두 성립했다 (`PILOT_REPORT.md` 4절).
  - a: SLO 판정이 다른 run 0. b: y1 max rel diff 0.0265. c: y2_cfg와 y2_arr max abs diff 0.0160. d: y3 max rel diff 0.0246. e: 층별 모두 성립. f: 실제 60 s run 30개 bad 0. g: 60 s 대 100 s 판정이 다른 점 0. h: label 30 / 30 성립.
- **o와 E.** o = 10 (median |y2(10) − y2(25)| = 0.00028). E_60 = 52, E_100 = 92. Label 창은 [t_wr + 10, t_wr + 52], W = 42 s다.
- **도착 확인.** 경우 가만 쓴다. N0의 15번에서 feeder가 짧은 구간에서 설정 rate × 길이 + 상수를 넘지 않는다는 것이 code로 성립하지 않았다 (`arrival_check_case_b_allowed` = false).
- **미리 뽑은 group 30개.** Seed 20261211. Platform마다 15개 (`design/design.md`).

## 2. 수집 (N3)

`runs/collect_summary.md` 의 값이다.

- 2026-12-09 08:12:53 – 2026-12-10 08:03:37 UTC. 23.85 h (예상 24.01 h). 정지 규칙에 걸린 적 없다.
- Run: `run_id` 1241개 (수집 1184, anchor 57). 시도 1312번.
- 유효 (완료) 1241. 미완료 0. 배치 불가 목록: 없음.
- 실행 실패한 시도 71번. 모두 "의도하지 않은 재시작" (`n_exec_start` ≠ 1) 이다. 71 / 71 시도에서 `combination_stable` 의 실행 timer 종료 줄이 burst 전환 앞에 있었다. 실패가 있었던 `run_id` 67개는 모두 3번 안에 유효였다.
- Label 상태 (수집 1184 run): y1, y2_cfg, y2_arr 모두 값 1184, 0 확인 0, 측정 부족 0.
- y3_valid: LLM 있는 run 640개 가운데 True 320 (가속기), False 320 (CPU).
- SLO 판정: 만족 136, 미충족 1048, 판정 불가 0.

**Anchor (`tables/anchors.csv`).** Base = block 시작의 base anchor 3개의 y1 median. 이탈 = |y1 − base| / base > 0.05.

| platform | anchor 수 | base (y1) | y1 최소–최대 | 최대 |차이| / base | 이탈 |
|---|---|---|---|---|---|
| NPU | 28 | 94.48 | 90.57–95.45 | 0.0413 | 0 |
| GPU | 29 | 224.17 | 219.17–224.95 | 0.0223 | 0 |

Anchor별 값은 `runs/collect_summary.md` 4절의 표다.

## 3. 예측 오차

### 3.1 정규화 단위 (held-out, `eval/eval_n5.json` `pred_error`)

y3는 y3_valid 행만이다. Group Spearman 평균은 학습 code의 `metrics.json` 값이다.

| model | platform | target | n | MAE | RMSE | pooled Spearman | group Spearman 평균 |
|---|---|---|---|---|---|---|---|
| `rc_arr` | NPU | y1 | 576 | 0.0619 | 0.0821 | 0.927 | 0.909 |
| `rc_arr` | NPU | y2 | 576 | 0.1796 | 0.2804 | 0.631 | 0.805 |
| `rc_arr` | NPU | y3 | 160 | 0.0198 | 0.0263 | 0.693 | 0.581 |
| `rc_arr` | GPU | y1 | 608 | 0.0531 | 0.0755 | 0.938 | 0.917 |
| `rc_arr` | GPU | y2 | 608 | 0.1640 | 0.2330 | 0.729 | 0.797 |
| `rc_arr` | GPU | y3 | 160 | 0.0581 | 0.0797 | 0.845 | 0.849 |
| `rc_cfg` | NPU | y2 | 576 | 0.1782 | 0.2837 | 0.623 | 0.805 |
| `rc_cfg` | GPU | y2 | 608 | 0.1643 | 0.2321 | 0.731 | 0.795 |

- `rc_cfg` 의 y1과 y3는 `rc_arr` 와 같은 값이다 (두 model은 y2의 offered만 다르다).
- 참고: `gkf_*` 의 학습 code 값 (repo B `groupkfold_<pl>_metrics.json`, 7월 data, label 정의가 다르다. 직접 비교하지 않는다): NPU y1 MAE 0.0615 / pooled 0.955, y2 0.0942 / 0.894, y3 0.0259 / 0.960. GPU y1 0.0292 / 0.985, y2 0.0810 / 0.924, y3 0.0351 / 0.981.

### 3.2 실측 범위로 환산한 오차 (보조)

"실측 범위를 알고 환산한 오차"다. 실행 전에 이 단위의 오차를 알 수는 없다.

| model | platform | target | MAE | median | max |
|---|---|---|---|---|---|
| `rc_arr` | NPU | y1 (fps) | 8.70 | 5.16 | 58.55 |
| `rc_arr` | NPU | y2 (%p) | 6.84 | 5.07 | 37.10 |
| `rc_arr` | NPU | y3 (token/s) | 0.40 | 0.31 | 1.70 |
| `rc_arr` | GPU | y1 (fps) | 7.78 | 4.82 | 78.12 |
| `rc_arr` | GPU | y2 (%p) | 7.02 | 5.00 | 40.31 |
| `rc_arr` | GPU | y3 (token/s) | 12.15 | 8.55 | 50.50 |

### 3.3 추천으로 인한 실제 차이 (`rec_difference`, 예측 1순위 − 비교 배치)

- 대상: "만족 배치 있음" group 61개.
- 비교 배치가 학습 규칙 S 1위인 경우 (1위가 확정된 34개): y1 median 0.0, min −1.98 fps, max 0.02 fps. y2_arr median 0.0, min −0.03 %p, max 3.56 %p. 1위가 판정 불가 (y3의 target 없음) 라 값이 없는 group 27개.
- 비교 배치가 S가 가장 큰 만족 배치인 경우 (값 있는 47개): y1 median 0.0, min −1.98 fps. y2_arr median 0.0, min −16.54 %p, max 8.75 %p. LLM 완료 token/s (13개) median 0.0, min −141.71. 값 없음 14개.

## 4. 순위 오차 (`ranking_error`, TOL 1e-9)

대상은 1위가 확정된 group 48개다 (판정 불가 (y3의 target 없음) 46개는 뺐다).

| model | 범위 | n | 1순위 일치 | 불일치 | gap median | gap max | top-5 | 예측 동률 |
|---|---|---|---|---|---|---|---|---|
| `rc_arr` | 전체 | 48 | 31 | 17 | 0.0 | 0.0523 | 47 / 48 | 3 |
| `rc_arr` | NPU | 23 | 12 | 11 | 0.0 | 0.0523 | 23 / 23 | 2 |
| `rc_arr` | GPU | 25 | 19 | 6 | 0.0 | 0.0443 | 24 / 25 | 1 |
| `rc_cfg` | 전체 | 48 | 32 | 16 | 0.0 | 0.0522 | 48 / 48 | 4 |

- "y3 항에 따라 다름" 0, "비교 불가" 0. 점수가 없는 후보가 있는 group 0.

## 5. Group 평가

`eval/eval_n5.json`, `eval/groups.csv`. 재수집 1회 측정이다.

- **구성.** 94개 가운데 "만족 배치 있음" 61, "모든 배치 미충족" 33, 분류 불가 0. 보조 분류도 같다. 모든 group이 "전체 1위" 범위다 ("측정된 후보 중 1위" 0). 배치 불가 후보 0.
- **핵심 지표 (주).** 예측 1순위가 미충족인 비율. `rc_arr` 1 / 61 (gpu N14 f = 0.5, 1순위 `ggc`). `rc_cfg` 1 / 61 (같은 group). 보조 지표도 1 / 61. 따로 센 것 (판정 불가 정지 미확인, 미완료) 0.
- **만족한 대안의 순위 (`rc_arr`).** 1순위 만족 60. 상위 5개 안에 만족한 대안 1 (2위 `ggg`). 상위 5개 안에 없음 0. 미확인 0.
- **나눈 표 (`rc_arr`, 실패 / group).** Platform: GPU 1 / 31, NPU 0 / 30. 후보 수: 8개 1 / 30, 16개 0 / 31. f: 0.5 1 / 25, 나머지 0. LLM 있음 1 / 27, 없음 0 / 34.
- **실측 S 1위의 판정 (학습 규칙, 주).** 1위가 확정된 "만족 배치 있음" group 34개 모두 "예측 1위 만족 × S 1위 만족"이다. S 1위가 미충족인 group 0. 판정 불가 (y3의 target 없음) 27개 (만족 배치 있음 group 가운데).
- **실측 S 1위 (측정값 기준 y3, 보조).** 61개 가운데 "예측 1위 만족 × S 1위 만족" 46, "예측 1위 만족 × S 1위 미충족" 14, "예측 1위 미충족 × S 1위 만족" 1. S 1위가 미충족인 14개: npu E_Q5 0.75, N01 0.25, N01 0.5, N02 0.25, N03 0.25, N04 0.25, N04 0.5, N05 0.25, N05 0.5, N13 0.25, N13 0.5, N14 0.25, N14 0.5, gpu N03 0.5.
- **두 실측 S의 1위가 다른 group** (확정 group에서 학습 규칙 대 측정값 기준): 0.
- **실측 miss rate 1위의 판정 (보조).** "예측 1위 만족 × miss 1위 만족" 53, "예측 1위 만족 × miss 1위 미충족" 7, "예측 1위 미충족 × miss 1위 미충족" 1. Miss 1위가 미충족인 8개: npu N02 0.25, N08 0.25, N08 0.5, N12 0.25, N12 0.5, gpu N02 0.25, N14 0.25, N14 0.5.
- 실측 S 1위 (학습 규칙) 가 위반이고 실측 miss rate 1위가 만족인 group: 0 (학습 규칙의 S 1위 위반이 0이다). 측정값 기준 S (보조) 로는 14개 가운데 13개다 (npu N02 0.25만 두 열 모두 미충족).
- **"모든 배치 미충족" 33개** 가운데 yolo11l이나 yolo11x가 든 set의 group 23개.

## 6. 다섯 조건의 표

전수 측정 (`06_results/oracle_final.json`, 5회) 의 판정을 옆에 둔다. `rc_arr` 순위는 조건 B 입력 (`eval/rankings_rc/`) 이다. 형식: 배치 (만족 수 / 5).

| 조건 | model | 1–5위 | 1순위 판정 | 만족한 첫 순위 |
|---|---|---|---|---|
| Q1.3 GPU | `gkf_*` | ggg (5), ggc (5), gcg (0), cgg (0), gcc (0) | 1순위 만족 | 1 |
| Q1.3 GPU | `rc_arr` | ggc (5), ggg (5), gcg (0), gcc (0), cgc (0) | 1순위 만족 | 1 |
| Q1.3 NPU | `gkf_*` | nnn (5), nnc (5), ncn (0), cnn (0), cnc (0) | 1순위 만족 | 1 |
| Q1.3 NPU | `rc_arr` | nnn (5), nnc (5), ncn (0), ncc (0), cnn (0) | 1순위 만족 | 1 |
| Q3 | `gkf_*` | gggg (0), ggcg (0), gcgg (0), cggg (0), gggc (5) | 추천 실패 | 5 |
| Q3 | `rc_arr` | ggcg (0), ggcc (5), gggc (5), gggg (0), cgcc (0) | 추천 실패 | 2 |
| Q5 | `gkf_*` | nnnn (0), nnnc (5), ncnn (0), nncn (0), cnnn (0) | 추천 실패 | 2 |
| Q5 | `rc_arr` | nnnc (5), nncc (5), cnnc (0), cncc (0), ncnc (0) | 1순위 만족 | 1 |
| Q4 | `gkf_*` | gggg (0), gggc (0), gcgg (0), ggcg (0), cggg (0) | 해당 없음 (만족 배치 없음) | — |
| Q4 | `rc_arr` | cggg (0), gggg (0), gcgg (0), ggcg (0), ccgg (0) | 해당 없음 (만족 배치 없음) | — |

| 조건 | 실측 S 1위 (측정값 기준) | 실측 S 1위 (학습 규칙) | 실측 miss rate 1위 | `rc_arr` 예측 miss 1순위 |
|---|---|---|---|---|
| Q1.3 GPU | ggc, ggg (5, 5) | ggc, ggg (5, 5) | ggc, ggg (5, 5) | ggc (5) |
| Q1.3 NPU | nnc, nnn (5, 5) | nnc, nnn (5, 5) | nnc, nnn (5, 5) | nnn (5) |
| Q3 | ggcg (0) | 판정 불가 (y3의 target 없음). t = 0: ggcg, gggg. t = 1: ggcc, gggc | ggcc, gggc (5, 5) | ggcg (0) |
| Q5 | nncn (0) | 판정 불가 (y3의 target 없음). t = 0: nncn. t = 1: nnnc | nnnc (5) | cnnc (0) |
| Q4 | gggg (0) | gggg (0) | ccgg (0) | cggg (0) |

- 판정 불가 run 0 (다섯 조건 모두 "정지 확인 해당 없음"). 경계 비율 0 / 8, 0 / 8, 0 / 16, 0 / 16, 0 / 16.
- 학습 범위 (`training_range`): 다섯 조건의 set이 모두 학습에 있다. 같은 set의 학습 rate는 조건 rate의 0.75배와 1.25배다 (Q1.3 33.75 / 56.25, 조건 45. Q3·Q5 60 / 100, 조건 80. Q4 67.5 / 112.5, 조건 90).

## 7. 보조 분석

### 7.1 Model set 단위 교차검증 (`aux_setcv`)

- 예측 오차 (정규화 단위, MAE / pooled Spearman): NPU y1 0.0763 / 0.887, y2 0.1939 / 0.668, y3 0.0357 / 0.405. GPU y1 0.0571 / 0.938, y2 0.1461 / 0.812, y3 0.0801 / 0.646.
- 순위 오차: 1순위 일치 34 / 48, gap max 0.484, top-5 48 / 48.
- 핵심 지표 1 / 61 (gpu N14 f = 0.5). 만족한 대안의 순위: 1순위 만족 60, 상위 5개 안 1.
- 다섯 조건에서, 그 조건의 set을 뺀 학습 (`aux_leave_*`) 의 1순위: Q1.3 GPU ggg (5/5), Q1.3 NPU nnn (5/5), Q3 ggcc (5/5), Q5 nnnc (5/5), Q4 cggg (0/5, 만족 배치 없음). 뺀 행 수는 `models/n4_summary.json` `leave` 에 있다.

### 7.2 예측 miss rate 기준 순위 (`miss_rank`, `rc_arr`)

- 1순위가 미충족 9 / 61: npu N08 0.5, N12 0.5, gpu N08 0.5, N09 0.25, N09 0.5, N10 0.5, N12 0.5, N14 0.25, N14 0.5.
- 만족한 첫 순위: 1위 52, 2위 4, 3위 4, 4위 1. (S 기준은 1위 60, 2위 1.)

### 7.3 단순 규칙 (LLM만 CPU로) 과의 비교

- 추천 실패 1개 가운데 0개에서 단순 규칙의 배치가 만족이었다. 그 1개 (gpu N14 f = 0.5) 는 1순위에서 LLM이 이미 CPU라 "규칙 적용 불가"다.
- LLM이 없는 group의 추천 실패는 0개였다.

### 7.4 대안 배치와의 차이 (두 배치를 따로 잰 값의 차이)

- 대상 1개 (gpu N14 f = 0.5). 1순위 `ggc` (LLM CPU), 대안 `ggg`. 유형: LLM만 옮김 (1개, CPU → 가속기).
- 1순위 − 대안: 전경 y2_arr −16.54 %p, y1 −0.02 fps. 배경 LLM 완료 token/s −141.71. 대안 / 1순위의 LLM 완료 token/s 비 94.0.

### 7.5 Buffer 2인 E-group (E_Q1.3) 의 무손실 여부

`eval/buffer2_E_Q1.3.csv` 에 run마다 SLO 판정과 판정 구간의 무손실 여부를 나란히 적었다.

- E_Q1.3 run 32개 가운데 만족 8개. 그 가운데 drop이 있는데 "만족"으로 나온 run 1개.
- 전체 만족 136 run 가운데 drop이 있는 run 11개 (buffer 12에서 10 / 128, buffer 2에서 1 / 8, buffer 300에서 만족 0).

## 8. 재확인 run (N6)

`confirm/confirm_tables.md`, `confirm/table_9_1.csv`, `confirm/table_9_2.csv`. 두 표를 따로 둔다. 첫 판정은 재수집의 1회다. 정지 확인 run은 0개다.

- 2026-12-10 08:13:44 – 10:54:26 UTC. 2.68 h (예상 2.63 h). Run 136개 (재확인 128, anchor 8), 시도 147번.
- 유효가 아닌 시도 11번. 모두 "의도하지 않은 재시작" (`n_exec_start` 2 또는 6). 모두 3번 안에 유효였다 (`jsa2_gpu_N01_f1.0_ggcc_r4` 는 3번째 시도).
- Anchor 8개 모두 이탈 아님 (|차이| / base 최대 0.0277, NPU anchor 4).

### 8.1 최초 실패 사례 (평가 기준 9.1)

| group | 역할 | 배치 | 첫 판정 | 새 4회 만족 | 합계 만족 | 분류 |
|---|---|---|---|---|---|---|
| gpu N14 f = 0.5 | 예측 1순위 (`rc_arr`) | ggc | 미충족 | 4/4 | 4/5 | 재확인되지 않음 |
| gpu N14 f = 0.5 | 대안 (2위) | ggg | 만족 | 3/4 | 4/5 | 재확인되지 않음 |

- 최초 실패 1개 중 0개에서 재확인됐다. 대상 group은 "전체 1위" 범위다. "측정된 후보 중 1위"인 group은 0개다.
- 실측 S 1위가 걸린 group은 없다 (5절: 학습 규칙의 S 1위 위반 0).

### 8.2 미리 뽑은 group 30개의 1순위 (평가 기준 9.2)

- 미리 뽑은 30개 group의 1순위 가운데 0개에서 5회의 판정이 갈렸다.
- 5회 모두 만족 17. 5회 모두 만족이 아님 13. 반복 불가 0.
- Group별 값은 `confirm/confirm_tables.md` 의 표다. 30개 group의 변동을 보여 주는 표본이다. 더 잰 120회를 독립 표본으로 세지 않는다.

## 9. 추가 run (N7)

`extra_runs/n7_values.md`, `extra_runs/per_run_n7.csv`, `extra_runs/plan.json` 의 값이다. Run id의 가운데 `-rc_arr-BoundGuard` 는 줄였다.

### 9.1 대상 조건

- 다섯 조건 모두 후보 순서가 `gkf_*` 와 달랐다 (`plan.json` 의 `same_order` 모두 false). 그래서 다섯 조건 모두 돌렸다. "순서 같음"인 조건은 없다.
- Schedule 5개 모두 `check_schedules.py` 대조 OK. Stable 블록과 burst 블록은 주 실험 schedule에서 그대로 복사했다.
- 조건마다 BoundGuard 5회, 25 run. 시도 26번. 유효가 아닌 시도 1번 (B7-q3-r0 시도 1, `n_exec_start` 6, 의도하지 않은 재시작). 2번째 시도에서 유효였다. 미완료 0.

| 조건 | burst 배치 | `rc_arr` cand_1..5 | `gkf_*` cand_1..5 |
|---|---|---|---|
| q13gpu | ccc | ggc, ggg, gcg, gcc, cgc | ggg, ggc, gcg, cgg, gcc |
| q13npu | ccc | nnn, nnc, ncn, ncc, cnn | nnn, nnc, ncn, cnn, cnc |
| q3 | gggg | ggcg, ggcc, gggc, gggg, cgcc | gggg, ggcg, gcgg, cggg, gggc |
| q5 | nnnn | nnnc, nncc, cnnc, cncc, ncnc | nnnn, nnnc, ncnn, nncn, cnnn |
| q4 | gggg | cggg, gggg, gcgg, ggcg, ccgg | gggg, gggc, gcgg, ggcg, cggg |

- **건너뛰기 규칙의 차이.** `extra_n7.py` 는 "burst 배치와 같은 후보를 뺀 순서"로 순서를 대조했다. 실제 runtime은 "그때의 배치와 같은 후보"만 건너뛴다. 그래서 cand_1이 아닌 자리의 burst 배치는 건너뛰지 않는다.
  - q4: cand_2 (gggg, burst 배치와 같다) 를 평가했다. k = 5, `n_skip` = 0 (5 run 모두). 계획의 순서에는 4개였다.
  - q3: cand_4 (gggg) 는 cand_2에서 확정해 닿지 않았다.
  - Campaign의 q3, q4 BoundGuard는 cand_1 (gggg) 을 건너뛰었다 (`n_skip` 1, k = 4).
  - 실제 규칙으로 다시 보아도 다섯 조건 모두 순서가 다르다. 대상은 같다.

### 9.2 Run별 값

같은 W (`05_campaign/common_window.json`: q13gpu, q13npu, q3, q5 64 s, q4 52 s). 전경은 miss와 위반 시간, 배경은 LLM 완료 token/s다. q13gpu, q13npu, q4에는 LLM이 없다 ("해당 없음"). 복구 시각은 t_rate_change부터의 초다.

| run | 시도 | 판정 | 경로 | 확정 후보 | k | E1 s | E2 s | E3 s | 복구 | 복구 시각 s | 공통 구간 판정 | miss (전경) | 위반 시간 s (전경) | LLM token/s (배경) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B7-q13gpu-r0 | 1 | 유효 | commit | ggc | 1 | 10.458 | 13.6 |  | 복구 | 14.46 | 복구 | 0.1338 | 14.001 | 해당 없음 |
| B7-q13gpu-r1 | 1 | 유효 | commit | ggc | 1 | 9.989 | 13.099 |  | 복구 | 13.954 | 복구 | 0.14043 | 12.999 | 해당 없음 |
| B7-q13gpu-r2 | 1 | 유효 | commit | ggc | 1 | 10.874 | 14.036 |  | 복구 | 14.946 | 복구 | 0.12095 | 14.93 | 해당 없음 |
| B7-q13gpu-r3 | 1 | 유효 | commit | ggc | 1 | 9.99 | 13.1 |  | 복구 | 13.978 | 복구 | 0.12302 | 13.0 | 해당 없음 |
| B7-q13gpu-r4 | 1 | 유효 | commit | ggc | 1 | 9.96 | 12.899 |  | 복구 | 14.951 | 복구 | 0.12858 | 14.001 | 해당 없음 |
| B7-q13npu-r0 | 1 | 유효 | commit | nnn | 1 | 10.134 | 13.098 |  | 복구 | 14.949 | 복구 | 0.13346 | 13.999 | 해당 없음 |
| B7-q13npu-r1 | 1 | 유효 | commit | nnn | 1 | 10.934 | 14.033 |  | 복구 | 14.937 | 복구 | 0.13352 | 14.93 | 해당 없음 |
| B7-q13npu-r2 | 1 | 유효 | commit | nnn | 1 | 11.071 | 14.043 |  | 복구 | 14.946 | 복구 | 0.1274 | 14.941 | 해당 없음 |
| B7-q13npu-r3 | 1 | 유효 | commit | nnn | 1 | 11.074 | 14.04 |  | 복구 | 14.945 | 복구 | 0.13838 | 14.94 | 해당 없음 |
| B7-q13npu-r4 | 1 | 유효 | commit | nnn | 1 | 11.895 | 14.041 |  | 복구 | 14.943 | 복구 | 0.12972 | 14.939 | 해당 없음 |
| B7-q3-r0 | 1 | 실행 실패 | commit | ggcc | 2 | 15.973 | 19.098 |  | 복구 | 16.126 | 복구 | 0.1645 | 15.988 | 36.0 |
| B7-q3-r0 | 2 | 유효 | commit | ggcc | 2 | 15.423 | 18.597 |  | 복구 | 17.133 | 복구 | 0.16438 | 15.436 | 38.0 |
| B7-q3-r1 | 1 | 유효 | commit | ggcc | 2 | 13.631 | 16.799 |  | 복구 | 17.339 | 복구 | 0.16713 | 13.645 | 39.0 |
| B7-q3-r2 | 1 | 유효 | commit | ggcc | 2 | 16.28 | 19.4 |  | 복구 | 17.974 | 복구 | 0.16946 | 16.29 | 39.0 |
| B7-q3-r3 | 1 | 유효 | commit | ggcc | 2 | 15.077 | 18.099 |  | 복구 | 17.283 | 복구 | 0.16402 | 15.089 | 38.0 |
| B7-q3-r4 | 1 | 유효 | commit | ggcc | 2 | 15.182 | 18.3 |  | 복구 | 17.38 | 복구 | 0.16091 | 15.19 | 39.0 |
| B7-q5-r0 | 1 | 유효 | commit | nnnc | 1 | 25.345 | 28.4 |  | 복구 | 16.048 | 복구 | 0.3356 | 15.354 | 8.0 |
| B7-q5-r1 | 1 | 유효 | commit | nnnc | 1 | 25.386 | 28.589 |  | 복구 | 16.111 | 복구 | 0.33453 | 15.418 | 8.0 |
| B7-q5-r2 | 1 | 유효 | commit | nnnc | 1 | 22.477 | 25.5 |  | 복구 | 15.692 | 복구 | 0.31183 | 15.498 | 8.0 |
| B7-q5-r3 | 1 | 유효 | commit | nnnc | 1 | 24.434 | 27.599 |  | 복구 | 15.13 | 복구 | 0.33478 | 14.441 | 8.0 |
| B7-q5-r4 | 1 | 유효 | commit | nnnc | 1 | 25.958 | 29.1 |  | 복구 | 16.158 | 복구 | 0.34008 | 15.968 | 8.0 |
| B7-q4-r0 | 1 | 유효 | revert | 없음 | 5 |  |  | 28.897 | 미복구 |  | 미복구 (W에서 중도절단) | 0.72163 | 51.307 | 해당 없음 |
| B7-q4-r1 | 1 | 유효 | revert | 없음 | 5 |  |  | 28.411 | 미복구 |  | 미복구 (W에서 중도절단) | 0.71764 | 50.806 | 해당 없음 |
| B7-q4-r2 | 1 | 유효 | revert | 없음 | 5 |  |  | 28.467 | 미복구 |  | 미복구 (W에서 중도절단) | 0.71984 | 50.805 | 해당 없음 |
| B7-q4-r3 | 1 | 유효 | revert | 없음 | 5 |  |  | 28.343 | 미복구 |  | 미복구 (W에서 중도절단) | 0.72604 | 50.81 | 해당 없음 |
| B7-q4-r4 | 1 | 유효 | revert | 없음 | 5 |  |  | 27.479 | 미복구 |  | 미복구 (W에서 중도절단) | 0.71722 | 50.805 | 해당 없음 |

- B7-q3-r0 시도 1은 실행 실패라 집계에 넣지 않는다. 값은 기록으로만 적었다.

### 9.3 조건별 결과

- **q13gpu.** 5 / 5 run이 cand_1 (ggc) 을 확정했다 (k = 1). 5 / 5 run에서 복구했다. 복구 시각 13.95–14.95 s.
- **q13npu.** 5 / 5 run이 cand_1 (nnn) 을 확정했다 (k = 1). 5 / 5 run에서 복구했다. 복구 시각 14.94–14.95 s.
- **q3.** 5 / 5 run이 cand_1 (ggcg) 을 평가하고 넘어가 cand_2 (ggcc) 를 확정했다 (k = 2). 5 / 5 run에서 복구했다. 복구 시각 17.13–17.97 s. LLM의 마지막 장치는 5 run 모두 CPU다. 배경 LLM 38–39 token/s.
- **q5.** 5 / 5 run이 cand_1 (nnnc) 을 확정했다 (k = 1). 5 / 5 run에서 복구했다. 복구 시각 15.13–16.16 s. LLM의 마지막 장치는 5 run 모두 CPU다. 배경 LLM 8 token/s.
- **q4.** 5 / 5 run이 후보 5개를 모두 평가했다 (k = 5). 확정한 후보 없음. 모두 revert다. 복귀한 후보는 cand_2 (gggg) 4 run, cand_1 (cggg) 1 run (`executor.log` 의 `revert_done`). 5 / 5 run이 미복구다 (공통 구간 판정 "미복구 (W에서 중도절단)").

**조건별 평균과 campaign의 같은 조건 (참고).** Campaign은 2026-12-08, N7은 2026-12-10에 돌렸다. 시기가 다르다. 한 통계로 합치지 않는다. 같은 시기의 `gkf_*` run은 돌리지 않았다.

| 조건 | 묶음 | n | 경로 | 공통 구간 판정 | miss (전경) 평균 | 위반 시간 s (전경) 평균 | LLM token/s (배경) 평균 |
|---|---|---|---|---|---|---|---|
| q13gpu | N7 BoundGuard (`rc_arr`) | 5 | commit 5 | 복구 5 | 0.1294 | 13.7862 | 해당 없음 |
| q13gpu | campaign Static (참고) | 5 | fixed 5 | 미복구 (W에서 중도절단) 5 | 0.6698 | 58.2508 | 해당 없음 |
| q13gpu | campaign Adaptive (참고) | 5 | fixed 5 | 복구 5 | 0.1299 | 14.764 | 해당 없음 |
| q13gpu | campaign BoundGuard (참고) | 5 | commit 5 | 복구 5 | 0.1303 | 14.37 | 해당 없음 |
| q13npu | N7 BoundGuard (`rc_arr`) | 5 | commit 5 | 복구 5 | 0.1325 | 14.7498 | 해당 없음 |
| q13npu | campaign Static (참고) | 5 | fixed 5 | 미복구 (W에서 중도절단) 5 | 0.6691 | 58.1622 | 해당 없음 |
| q13npu | campaign Adaptive (참고) | 5 | fixed 5 | 복구 5 | 0.1313 | 13.9784 | 해당 없음 |
| q13npu | campaign BoundGuard (참고) | 5 | commit 5 | 복구 5 | 0.1383 | 14.7758 | 해당 없음 |
| q3 | N7 BoundGuard (`rc_arr`) | 5 | commit 5 | 복구 5 | 0.1652 | 15.13 | 38.6 |
| q3 | campaign Static (참고) | 5 | fixed 5 | 미복구 (W에서 중도절단) 5 | 0.3416 | 58.3346 | 158.8 |
| q3 | campaign Adaptive (참고) | 5 | fixed 5 | 미복구 (W에서 중도절단) 5 | 0.3387 | 61.3066 | 158.6 |
| q3 | campaign BoundGuard (참고) | 5 | commit 5 | 복구 5 | 0.2303 | 26.4042 | 58.0 |
| q5 | N7 BoundGuard (`rc_arr`) | 5 | commit 5 | 복구 5 | 0.3314 | 15.3358 | 8.0 |
| q5 | campaign Static (참고) | 5 | fixed 5 | 미복구 (W에서 중도절단) 5 | 1.0 | 57.982 | 20.4 |
| q5 | campaign Adaptive (참고) | 5 | fixed 5 | 미복구 (W에서 중도절단) 5 | 0.9999 | 63.706 | 20.8 |
| q5 | campaign BoundGuard (참고) | 5 | revert 1, commit 4 | 복구 5 | 0.3738 | 19.8442 | 9.4 |
| q4 | N7 BoundGuard (`rc_arr`) | 5 | revert 5 | 미복구 (W에서 중도절단) 5 | 0.7205 | 50.9066 | 해당 없음 |
| q4 | campaign Static (참고) | | | campaign에 없음 | | | |
| q4 | campaign Adaptive (참고) | 5 | fixed 5 | 미복구 (W에서 중도절단) 5 | 0.708 | 50.8102 | 해당 없음 |
| q4 | campaign BoundGuard (참고) | 5 | revert 5 | 미복구 (W에서 중도절단) 5 | 0.749 | 51.2042 | 해당 없음 |

- q4의 campaign Static cell은 campaign에 없다.
- Campaign BoundGuard의 확정 후보 (참고, `06_results/per_run.csv`): q13gpu, q13npu cand_1 (k = 1), q3 cand_5 (k = 4), q5 cand_2 4 run (k = 1) 과 revert 1 run (k = 4, 복귀 cand_2), q4 revert 5 run (k = 4, 복귀 cand_3).

### 9.4 Burst 배치와 새 predictor의 1순위 (run 없음)

주 실험 schedule이 burst 배치를 정할 때 쓴 것과 같은 입력 (조건 B) 으로 `rc_arr` 의 1순위를 계산했다 (`eval/rankings_rc/`). 판정은 전수 측정 표 (`06_results/oracle_final.json`) 의 값이다.

| 조건 | burst 배치 | burst 배치의 전수 판정 | `rc_arr` 1순위 | burst 배치와 같은가 | `rc_arr` 1순위의 전수 판정 |
|---|---|---|---|---|---|
| q13gpu | ccc | 0/5 (실패) | ggc | 다르다 | 5/5 (만족) |
| q13npu | ccc | 0/5 (실패) | nnn | 다르다 | 5/5 (만족) |
| q3 | gggg | 0/5 (실패) | ggcg | 다르다 | 0/5 (실패) |
| q5 | nnnn | 0/5 (실패) | nnnc | 다르다 | 5/5 (만족) |
| q4 | gggg | 0/5 (실패) | cggg | 다르다 | 0/5 (실패) |

- 다섯 조건 모두 `rc_arr` 의 1순위가 burst 배치와 다르다.
- 대상 조건은 순서가 다른지 (`same_order`) 만으로 골랐다. 이 표의 판정은 대상 선택에 쓰지 않았다.

## 10. 원고에 밝힐 사실

해석은 붙이지 않는다.

- **고친 판.** 이 지시문 (v3부터) 과 평가 기준 (v5부터) 은 campaign의 결과가 나온 뒤에 고친 판이다. 평가 기준 v7을 저장할 때 `06_results/oracle.md` 가 이미 있었다 (`n0_check.md` 3절). 고친 곳과 근거 (평가 기준 0절):
  - y3의 정의: `decode_tps` 에서 호출별 출력 token 수 / 호출 길이 (prefill 포함) 로. Campaign의 모든 `bg_gen` 호출에서 `decode_tps` 가 비어 있었다.
  - 새 set의 rate 수준: 0.5, 1.0, 1.5배에서 0.25, 0.5, 1.0배로. 1.5배 (120 fps) 는 본실험의 어느 조건 (45–90 fps) 보다 높고, 단독 latency로 어림한 전부-가속기 부하가 14개 set 모두에서 1.0을 넘는다.
  - `slo_ms`: 모든 vision view에 15. 다섯 조건이 모두 15를 쓴다.
  - 실측 miss rate 1위의 열을 다섯 조건에도 냈다. 쓴 쪽은 그때 `oracle.md` 의 y2 값을 이미 보았다.
  - v6, v7에서 바뀐 곳 (도착 확인, CPU에 놓인 LLM의 y3의 경우 3, 실측 1위의 범위, 재확인의 결론 문장, 단순 규칙과의 비교) 은 외부 검토에서 나왔다. 단순 규칙 비교를 더할 때 쓴 쪽은 Q3, Q5의 전수 측정 결과를 이미 보았다.
- **E-group의 buffer.** Group마다 buffer가 다르다 (E-group). E_Q1.3 2, E_Q3·E_Q5 12, E_Q4 300, N-group 12. 지시문 3.1의 규칙이 동률이라 수집 전에 사용자가 정했다. Buffer는 feature 37개에 들어 있지 않다. 그래서 buffer만 다른 group은 feature가 같다.
- **Buffer 2의 무손실 여부.** E_Q1.3 만족 8 run 가운데 drop이 있는데 "만족"으로 나온 run 1개. 전체 만족 136 run 가운데 11개.
- **구간별 도착 확인.** View 3776개 (수집 1184 run). Label 창과 판정 구간 모두 경우 가로 확인 3776개. 경우 나로 확인한 view 0개. 도착 미확인 view 0개.
- **도착 확인에 경우 나를 쓰지 않았다** (N0의 15번). 행이 없어 "판정 불가"로 남은 run 0개.
- **CPU에 놓인 LLM의 y3 (N0의 10번, 경우 3).**
  - 학습 target: 7월 방식 그대로다. `y3_valid` 가 거짓인 행의 y3 열에 `y3_measured` 를 넣고, y3 학습에서 뺐다.
  - 배포 ranking: LLM이 CPU인 후보에도 β·ŷ3를 더한다. 그 후보의 y3 항을 따로 정하는 규칙이 없다.
  - 실측 S: 학습 규칙의 S에서 그 후보의 y3 항을 0과 1로 두고 1위가 같은지 보았다. 측정값 기준 S (`y3_measured`) 는 보조로 옆에 냈다.
  - 두 실측 S의 1위가 다른 group (1위가 확정된 group): 0개.
- **판정 불가 (y3의 target 없음).** LLM이 있는 group 46개 모두다 (만족 배치 있음 group 가운데 27개). 그래서 실측 S 1위의 판정과 순위 오차는 1위가 확정된 48개 (만족 배치 있음 34개) 에서만 냈다.
- **실측 1위의 범위.** "측정된 후보 중 1위"인 group 0개.
- **Run 길이의 검산 범위.** 범위 점은 vision 4개 set (N10 f = 1.0, E_Q4 f = 1.25) 과 가장 높은 rate의 E-group (E_Q5 f = 1.25, E_Q4 f = 1.25) 이다. 범위 점 6 run에서 기준 e가 성립했다 (y1 max rel diff 0.0052, y2 max 0.0007). 기준 g에서 범위 점 문제 0.
- **재수집과 재확인은 빈 상태에서 시작한 run이다.** N3와 N6의 결과는 배치마다 빈 상태에서 따로 잰 값이다. "복구"는 N7의 run에서만 말한다.
- **y3의 정의.** "prefill을 포함한 호출별 token/s"다. 7월의 decode 속도와 다르다. 전수 측정의 y3와는 식이 같다.
- **새 set의 SLO.** 모든 view에 15 ms다. "모든 배치 미충족" group 33개. 그 가운데 단독 latency가 10 ms를 넘는 model (yolo11l, yolo11x) 이 든 set의 group 23개.
- **수집 run의 구조.** 전수 측정과 다르다. 구조 F다. Block은 stable, burst, `cand_1` (15, 10, 35 s) 이고, 세 block의 배치와 rate가 모두 대상 값이다. 전환도 rate 변화도 없다. 빈 상태에서 시작한다. 전수 측정은 burst 배치에서 넘어온 상태로 잰다. 길이 60 s.
- **Label이 7월과 다른 곳.**

  | 항목 | 새 수집 | 7월 |
  |---|---|---|
  | 창 길이 | W = 42 s ([t_wr + 10, t_wr + 52]) | 확인 못 함 (7월 수집 code를 이번에 다시 읽지 않았다) |
  | Warm-up | `warmup_reset` 뒤 10 s를 뺀다 | 확인 못 함 (같은 이유) |
  | y2에 들어가는 view | Vision view만의 평균 | 확인 못 함 (같은 이유) |
  | y3의 정의 | 호출별 출력 token 수 / 호출 길이 (prefill 포함) 의 평균 | decode 구간 ((출력 token 수 − 1) / decode 시간) (평가 기준 2절) |
  | y3의 LLM 수 | Background LLM 1개 (llama1b) | 생성 view별 평균의 합 (평가 기준 2절) |
  | Deadline | `slo_ms` 15 ms | `1000/infps × 3` |

  y2는 구간 집계로 계산한 miss 추정값이다. 분모와 분자가 같은 요청 집합이 아니다. 창 안에서 완료 > 도착인 view가 340개 있었다 (수집 run).
- **SLO와 deadline.** 같다 (수집 run 1184개 모두).
- **평가 범위.** LLM이 있으면 vision 3개까지, 없으면 4개까지. 7월은 model 2–8개였다.
- **Rate 수준과 model set을 줄인 것.** Rate 수준은 새 set 셋 (0.25, 0.5, 1.0), 실험 조건 둘 (0.75, 1.25). Model set은 14개 (vision 4개와 LLM이 함께 든 set은 뺐다). 까닭: 측정 시간 (지시문 v2의 변경 이력).
- **다섯 조건의 model set이 학습에 들어 있다.** 조건 rate의 0.75배와 1.25배로 들어 있다. 조건 rate 자체로는 들어 있지 않다.
- **재수집 run은 1회다.** 재확인은 실패 사례의 확인 (9.1) 과 1순위 판정의 변동 (9.2) 까지 답한다. 실패율의 재현은 확인하지 않았다.
- **View별 도착 비의 분포** (label 창, view 3776개): 최소 0.975, 1 % 0.976, 5 % 0.9994, 중앙 1.000, 95 % 1.0012, 최대 1.025. 0.95 미만 0. `load_short` 0개.
- **`anchor_flag` 와 `gap_with_done`.** 둘 다 붙은 run 0개.
- **y3의 오차를 말할 수 있는 범위.** 가속기에 놓인 LLM의 행 (y3_valid, platform마다 160행) 뿐이다.
- **`gkf_*` 와 재수집 model의 차이**에는 runtime, workload, 수집 시기, label 정의 (y2의 deadline, y3) 의 차이가 함께 들어 있다.
- **Runtime의 재시작.** `combination_stable` 의 실행 timer (`run_s` = 16) 가 burst 전환보다 먼저 끝나면, burst가 hot swap이 아니라 `start_execution` 으로 다시 시작한다. 그 시도는 "의도하지 않은 재시작"으로 실행 실패가 된다. Pilot 3 / 93, N3 71 / 1312, N6 11 / 147, N7 1 / 26 시도. Runtime code는 고치지 않았다. 규칙대로 다시 돌렸다.
- **학습 code의 위치.** 보관본 `475a208` 은 `train/b_475a208` 이 아니라 model마다 `train/<model 이름>/b_475a208` 에 풀었다 (예: `train/rc_arr/b_475a208`). `analysis_common.py` 의 `ROOT` 한 줄만 바꿨다.
- **학습 driver의 adapter.** 학습 code의 출력 줄이 group Spearman이 None이면 멈춘다. `train_v2.py` 에 None을 NaN으로 바꾸는 in-memory adapter를 넣었다 (pilot의 smoke에서 발견). 보관본의 code와 숫자는 바꾸지 않았다.
- **`aux_no_load_short` 는 학습하지 않았다.** `load_short` 인 run이 없었다.
- **N7의 건너뛰기.** 순서 대조는 "burst 배치와 같은 후보를 뺀 순서"로 했다. Runtime은 "그때의 배치와 같은 후보"만 건너뛴다. q4의 N7 run은 cand_2 (gggg, burst 배치와 같다) 를 평가했다 (k = 5, 5 run 모두). 실제 규칙으로도 다섯 조건 모두 순서가 다르다 (9.1절).
- **N7의 q4는 5 / 5 run이 미복구다.** 복귀한 후보는 burst 배치와 같은 gggg 4 run, cggg 1 run이다. `rc_arr` 1순위 (cggg) 의 전수 판정은 0/5다.

## 11. 단계별 예상 소요시간과 실제 걸린 시간

| 단계 | 예상 | 실제 | 근거 파일 |
|---|---|---|---|
| N0 | 장비 없음 | 2026-12-09 05:45 UTC에 `n0_check.md` 작성 | `n0_check.md` |
| N1 | 장비 없음 | 2026-12-09 05:46:46 UTC에 `design.json` 작성 | `design/design.md` |
| N2 pilot | 2.54 h | 2.37 h (05:48:20 – 08:10:31) | `pilot/PILOT_REPORT.md` |
| N3 재수집 | 24.01 h | 23.85 h (2026-12-09 08:12:53 – 2026-12-10 08:03:37) | `runs/collect_summary.md` |
| N4 label·학습·예측 | 적지 않음 (장비 없음) | 08:04 – 08:12:54 UTC (label 표 08:04:10, 예측 끝 08:12:54, 파일 시각) | `tables/labels.csv`, `models/n4_summary.json` |
| N5 평가 | 적지 않음 (장비 없음) | 08:13:18 UTC에 끝 (파일 시각) | `eval/eval_n5.json` |
| N6 재확인 | 2.63 h | 2.68 h (08:13:44 – 10:54:26) | `confirm/confirm_tables.md` |
| N7 추가 run | 0.94 h (예상 끝 11:52, 재시도는 넣지 않음) | 1.02 h (10:55:47 – 11:57:08, 끝은 `extra_state.jsonl` 의 파일 시각) | `extra_runs/n7_estimate.json` |

## 12. 확인하지 못한 항목과 이유

- 7월 label의 창 길이, warm-up, y2에 들어가는 view: 확인 못 함. 이번 단계에서 7월 수집 code를 다시 읽지 않았다.
- `collect_n3.py` 가 state 파일에 `anchor_deviation` 을 남기지 못했다 (줄을 쓴 뒤에 값을 넣었다). S5 판정은 메모리의 값으로 했다. 이탈 값은 `tables/anchors.csv` 에서 다시 계산했다.
- N4, N5의 시작 시각은 따로 기록하지 않았다. 파일 시각으로만 적었다.
- N7: 마지막 run의 끝 시각은 state에 적지 않았다. `extra_state.jsonl` 과 `extra_driver.log` 의 파일 시각으로 적었다.

## 13. 새로 쓴 파일과 건드리지 않은 것

모든 새 파일의 sha256은 `files_sha256.txt` 에 있다 (12686개, `__pycache__` 와 이 보고는 뺐다). `files_sha256.txt` 의 sha256은 `4567fc4ccf59a938…` 이다. 아래 표는 앞 16자다.

### 13.1 Script

| 파일 | sha256 (앞 16자) |
|---|---|
| `analyze_pilot.py` | `ef37c5a1f340e1ed` |
| `check_design.py` | `3399c6675d558f91` |
| `collect_n3.py` | `1018513ad111b099` |
| `confirm_n6.py` | `2fdd89d95a52449e` |
| `design_n1.py` | `42acfa26e1fa9f35` |
| `eval_n5.py` | `bda22a2a8b1a8544` |
| `export_labels.py` | `03ae0f1421a11ada` |
| `extra_n7.py` | `23de85dc912c212f` |
| `feature_check.py` | `690f0a341dd2c45e` |
| `finalize_design_v2.py` | `2047313bcec7064e` |
| `gen_schedules_v2.py` | `850f8171d7d0eef4` |
| `labels_v2.py` | `78f6e09784c2536e` |
| `make_collect_summary.py` | `343a09c45e13b606` |
| `make_confirm_tables.py` | `f16416c450257f53` |
| `make_pilot_report.py` | `531b905482c323a0` |
| `n0_checks.py` | `a608620d47d19700` |
| `n4_train.py` | `0763f2c4a3f8bb0b` |
| `n7_values.py` | `faed0a315726a37d` |
| `run_collect_v2.py` | `817173e21903781e` |
| `train_v2.py` | `56452a07ff7e6af1` |

- `n7_values.py` 는 결과를 낸 뒤 한 줄을 더했다 (`sys.dont_write_bytecode = True`). 다시 돌려 출력 세 파일의 sha256이 같은 것을 확인했다 (13.3절).

### 13.2 주요 산출물

| 파일 | sha256 (앞 16자) |
|---|---|
| `n0_check.md` | `1cbe92b605f36a5e` |
| `n0_values.json` | `5891cd907649f6c7` |
| `BoundGuard_새predictor_평가기준_20261209_v7.md` | `e9614e7b121eff46` |
| `instruction_v5.md` | `0aee6ad599df04cd` |
| `design/design.json` | `edc624a844d69760` |
| `design/design_v2.json` | `35642db60f273fbe` |
| `pilot/PILOT_REPORT.md` | `a077dabe852171fa` |
| `runs/collect_summary.md` | `ed74a54e7fb85bf3` |
| `tables/labels.csv` | `55fc0de58adcf3da` |
| `models/n4_summary.json` | `90acff218ee0f637` |
| `eval/eval_n5.json` | `8f78924f8bf4dbbc` |
| `confirm/targets.json` | `3fea9fd7fcf1375e` |
| `confirm/confirm_tables.json` | `5ac05e3f3613322c` |
| `extra_runs/plan.json` | `d9c659cf6814427f` |
| `extra_runs/n7_estimate.json` | `f94e4491a6c233bd` |
| `extra_runs/extra_state.jsonl` | `c4290e3fc4521d3a` |
| `extra_runs/per_run_n7.csv` | `a931a948c905e27b` |
| `extra_runs/n7_values.json` | `db7f27c2d3afc9f8` |
| `extra_runs/n7_values.md` | `cf264d146bdc8343` |

Directory별 파일 수 (`files_sha256.txt`): `runs/` 7947, `design/` 2375, `confirm/` 903, `pilot/` 688, `train/` 336, `models/` 213, `extra_runs/` 168, `eval/` 21, `pred/` 6, `tables/` 3, 맨 위 26.

- `BoundGuard_새predictor_평가기준_20261208.md` 와 `_v3.md` 는 이전 판이다. 그대로 두었다.

### 13.3 건드리지 않은 것의 확인 (2026-12-10 12:00 UTC)

- **Runtime 파일.** `git status --porcelain` 에서 추적 파일의 변경 0. `git diff --stat HEAD` 빈 출력. Branch `jsa_impl`, HEAD `457136d`. Commit과 `git push` 는 하지 않았다.
- **2절 4번의 directory.** `n0_check.md` (2026-12-09 05:45:12 UTC) 보다 새 파일을 찾았다. `xgboost_model/artifacts/`, `jsa_rerun/01_rankings_gkf/out/`, `jsa_rerun/05_campaign/`, `rankings/`, `schedules/`, `runs/`, `docs/`, `fig/`, `paper/`, `manuscript/`, `model_registry.py`, `predictions.csv`, HF cache (`~/.cache/huggingface`): 0개.
- **`jsa_rerun/06_results/`.** 기존 파일은 바뀌지 않았다. `n7_values.py` 가 `aggregate_v43` 를 import할 때 `06_results/__pycache__/aggregate_v43.cpython-310.pyc` 가 새로 생겼다 (2026-12-10 11:57:13 UTC). 이 파일을 지우고 위의 한 줄을 더했다. 그래서 `06_results/__pycache__` directory의 mtime만 바뀌었다.
- **`predictions.csv`.** sha256 `5c90bb2d89550f356c4e03b8222345c46c027931b55729c742b19691f55678bf`. 그대로다.
- **Repo B** (`multimodel-scheduling-mobilint`) 는 읽기와 `git archive` 만 했다. `ubuntu_gpu_fsrr` 는 건드리지 않았다.
- **Runtime이 쓴 파일.** Runtime은 run마다 `results/performance_<시각>.json` 을 쓴다 (campaign 때와 같은 동작이다). 이 기간에 1578개가 생겼다 (`performance_20261209_144820.json` – `performance_20261210_205539.json`, 파일 이름의 시각은 KST). git에서 추적하지 않는 파일이다. 지우지 않았다.
- 그 밖에 이 기간에 바뀐 파일은 `.idea/workspace.xml` (PyCharm) 하나다. 이 작업에서 쓰지 않았다.
