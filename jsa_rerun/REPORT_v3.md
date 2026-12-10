# BoundGuard JSA 재실험 v4.3: 마지막 보고 (REPORT_v3)

- 작성: 2026-12-09. 지시문 v4.3 (`04_pilot4/instruction_v4.3.md`, sha256 `37bb8e38…`) 6절의 순서를 따른다.
- 측정: 2026-12-08 09:15 – 2026-12-09 03:11 UTC. Code는 `jsa_impl` `457136d`. 모든 run에서 `HF_HUB_OFFLINE=1`, `FSRR_PHASE_TS=1`, `FSRR_ACCT_CUM=1`, `FSRR_REVERT_BG_SYNC=1` 이다. `FSRR_SHED=1` 은 shedding 켬 run에만 줬다.
- 이 보고의 수는 모두 `06_results/` 의 파일에서 왔다. 판정에는 해석을 붙이지 않는다. 표마다 측정 시기를 적는다. 이 보고의 새 값은 모두 12월 값이다.
- 자세한 표: `per_run.csv`, `transitions.csv`, `load.csv`, `cells.csv`, `llm_calls.csv`, `oracle.md`, `order_shuffle.md`, `oof_rank.md`, `train_range.md`, `paper_values.md`, `report_tables.md`.
- 집계 script와 계산 규칙: `aggregate_v43.py`, `oracle_final.py`, `order_shuffle.py`, `report_tables.py`, `oof_rank.py`, `train_range.py`, `paper_values.py`. 규칙은 각 script 머리말에 값을 보기 전에 적었다. 시작 뒤에 고친 곳은 `05_campaign/changes_after_start.md` 에 있다.
- `cells.csv` 를 `per_run.csv` 에서 다시 계산해 대조했다. 차이는 0개다 (`cells_check.txt`).

## 1. 묶음별 run 수

| 묶음 | 계획 run_id | 유효 | 미완료 | 시도 수 | 다시 돌린 run_id |
|---|---|---|---|---|---|
| 1 | 155 | 153 | 2 | 170 | 13 |
| 2 | 320 | 320 | 0 | 342 | 21 |
| 3 | 80 | 80 | 0 | 82 | 2 |

다시 돌린 run_id와 실패한 시도:

- B1-q13gpu-Stop-restart-condB-n5-shedoff-r2 시도 1: 실행 실패; n_exec_start 7 != planned 3 (unintended restart)
- B1-q13gpu-Adaptive-condB-n5-shedoff-r0 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B1-q5-Adaptive-condB-n5-shedoff-r0 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B1-q5-Adaptive-condB-n5-shedoff-r2 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B1-q6-A-condB-n5-shedoff-r1 시도 1: 계측 실패; acct_final gap outside [0,3]: {'view3': 15}
- B1-q6-A-condB-n5-shedoff-r4 시도 1: 계측 실패; acct_final gap outside [0,3]: {'view2': 15}
- B1-q4b-BoundGuard-condB-n5-shedoff-r4 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B1-q4b-A-condB-n5-shedoff-r2 시도 1: 계측 실패; acct_final gap outside [0,3]: {'view1': 4}
- B1-q4b-A-condB-n5-shedoff-r2 시도 2: 계측 실패; transition xfer_lost sum != acct_final (sum, final): {'view2': (3, 4)}
- B1-q4b-A-condB-n5-shedoff-r2 시도 3: 계측 실패; acct_final gap outside [0,3]: {'view1': 4, 'view3': 4}, transition xfer_lost sum != acct_final (sum, final): {'view2': (5, 6)}
- B1-q4b-A-condB-n5-shedoff-r3 시도 1: 계측 실패; transition xfer_lost sum != acct_final (sum, final): {'view2': (3, 4)}
- B1-q4b-A-condB-n5-shedoff-r4 시도 1: 계측 실패; acct_final gap outside [0,3]: {'view1': 5}, transition xfer_lost sum != acct_final (sum, final): {'view2': (3, 4)}
- B1-q4b-A-condB-n5-shedoff-r4 시도 2: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B1-q4b-A-condB-n5-shedoff-r4 시도 3: 계측 실패; acct_final gap outside [0,3]: {'view3': 4}
- B1-q4b-B-condB-n5-shedoff-r0 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B1-q4b-Adaptive-condB-n5-shedoff-r4 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B1-q4-A-condB-n5-shedoff-r2 시도 1: 계측 실패; acct_final gap outside [0,3]: {'view4': 75}
- B2-q13gpu-exh-gcg-r0 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q13gpu-exh-gcc-r1 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q13gpu-exh-gcc-r4 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q13gpu-exh-ccg-r1 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q13gpu-exh-ccg-r1 시도 2: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q13gpu-exh-ccc-r0 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q13npu-exh-cnc-r2 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q3-exh-gggc-r1 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q3-exh-gggc-r3 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q3-exh-gggc-r4 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q3-exh-ccgc-r1 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q3-exh-ccgc-r2 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q3-exh-cccc-r0 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q5-exh-nnnn-r4 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q5-exh-nncn-r1 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q5-exh-nncc-r4 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q5-exh-ncnc-r3 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q5-exh-nccn-r1 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q4-exh-gggg-r0 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q4-exh-gcgc-r3 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)
- B2-q4-exh-gcgc-r4 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B2-q4-exh-cccg-r1 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B3-q13gpu-oracle-first-r4 시도 1: 실행 실패; n_exec_start 6 != planned 1 (unintended restart)
- B3-q5-oracle-direct-r0 시도 1: 실행 실패; n_exec_start 2 != planned 1 (unintended restart)

- 미완료 2개는 모두 §4b 변형 A다 (`B1-q4b-A-…-r2`, `-r4`). 세 번의 시도가 모두 유효가 아니었다. 이유는 위 목록에 있다 (`acct_final` gap이 [0, 3] 밖, 전환별 `xfer_lost` 합과 `acct_final` 의 차이, 의도하지 않은 재시작). 그래서 그 cell의 n은 3이다.
- 정지 조건에는 걸리지 않았다. 미완료는 20개에 닿지 않았다. 한 scenario에서 `load FAILED` 가 연속 2번 나온 적이 없다. 묶음마다 장비 확인과 switch, commit 확인이 통과했다.
- 전수 측정의 판정 재시도는 0번이다. 판정 불가인 run이 없었다.
- 실행 실패는 모두 `n_exec_start` 가 예정과 다른 경우 (의도하지 않은 재시작) 다. 종료 코드는 594 시도 모두 0이다.

## 2. 첫 시도 실패율

| cell | 첫 시도 | 실패 | 실패율 | 이유별 |
|---|---|---|---|---|
| B1-q13gpu-Static | 5 | 0 | 0.00 | - |
| B1-q13gpu-Stop-restart | 5 | 1 | 0.20 | {"실행 실패": 1} |
| B1-q13gpu-Adaptive | 5 | 1 | 0.20 | {"실행 실패": 1} |
| B1-q13gpu-BoundGuard | 5 | 0 | 0.00 | - |
| B1-q13npu-Static | 5 | 0 | 0.00 | - |
| B1-q13npu-Stop-restart | 5 | 0 | 0.00 | - |
| B1-q13npu-Adaptive | 5 | 0 | 0.00 | - |
| B1-q13npu-BoundGuard | 5 | 0 | 0.00 | - |
| B1-q3-Static | 5 | 0 | 0.00 | - |
| B1-q3-Stop-restart | 5 | 0 | 0.00 | - |
| B1-q3-Adaptive | 5 | 0 | 0.00 | - |
| B1-q3-BoundGuard | 5 | 0 | 0.00 | - |
| B1-q5-Static | 5 | 0 | 0.00 | - |
| B1-q5-Stop-restart | 5 | 0 | 0.00 | - |
| B1-q5-Adaptive | 5 | 2 | 0.40 | {"실행 실패": 2} |
| B1-q5-BoundGuard | 5 | 0 | 0.00 | - |
| B1-q6-BoundGuard | 5 | 0 | 0.00 | - |
| B1-q6-A | 5 | 2 | 0.40 | {"계측 실패": 2} |
| B1-q6-B | 5 | 0 | 0.00 | - |
| B1-q6-C | 5 | 0 | 0.00 | - |
| B1-q6-Adaptive | 5 | 0 | 0.00 | - |
| B1-q4b-BoundGuard | 5 | 1 | 0.20 | {"실행 실패": 1} |
| B1-q4b-A | 5 | 3 | 0.60 | {"계측 실패": 3} |
| B1-q4b-B | 5 | 1 | 0.20 | {"실행 실패": 1} |
| B1-q4b-C | 5 | 0 | 0.00 | - |
| B1-q4b-Adaptive | 5 | 1 | 0.20 | {"실행 실패": 1} |
| B1-q4-BoundGuard | 5 | 0 | 0.00 | - |
| B1-q4-A | 5 | 1 | 0.20 | {"계측 실패": 1} |
| B1-q4-B | 5 | 0 | 0.00 | - |
| B1-q4-C | 5 | 0 | 0.00 | - |
| B1-q4-Adaptive | 5 | 0 | 0.00 | - |
| B3-q3-random | 5 | 0 | 0.00 | - |
| B3-q5-random | 5 | 0 | 0.00 | - |
| B3-c3npu070-BoundGuard-shedon | 5 | 0 | 0.00 | - |
| B3-c3npu070-BoundGuard-shedoff | 5 | 0 | 0.00 | - |
| B3-q3-BoundGuard-condA-n5 | 5 | 0 | 0.00 | - |
| B3-q3-BoundGuard-condA-n7 | 5 | 0 | 0.00 | - |
| B3-q3-shuffle | 5 | 0 | 0.00 | - |
| B3-q5-shuffle | 5 | 0 | 0.00 | - |
| B3-q13gpu-oracle-direct | 5 | 0 | 0.00 | - |
| B3-q13gpu-oracle-first | 5 | 1 | 0.20 | {"실행 실패": 1} |
| B3-q13npu-oracle-direct | 5 | 0 | 0.00 | - |
| B3-q13npu-oracle-first | 5 | 0 | 0.00 | - |
| B3-q3-oracle-direct | 5 | 0 | 0.00 | - |
| B3-q3-oracle-first | 5 | 0 | 0.00 | - |
| B3-q5-oracle-direct | 5 | 1 | 0.20 | {"실행 실패": 1} |
| B3-q5-oracle-first | 5 | 0 | 0.00 | - |
| 전수 측정 전체 (64 cell) | 320 | 21 | 0.07 | {"실행 실패": 21} |
| 전수 측정 q13gpu | 40 | 5 | 0.12 | |
| 전수 측정 q13npu | 40 | 1 | 0.03 | |
| 전수 측정 q3 | 80 | 6 | 0.07 | |
| 전수 측정 q4 | 80 | 4 | 0.05 | |
| 전수 측정 q5 | 80 | 5 | 0.06 | |

## 3. 주 실험의 cell별 결과 (run 전체 기준, 12월)

- 복구 여부는 `v_score_noreset` 의 `t_recover` 로 정한다 (6절). 시간 통계는 cell의 유효 run이 모두 복구했을 때만 낸다. 그 밖에는 "중도절단/해당 없음" 이다.
- Q3, Q5의 Stop-restart는 in-place (재시작 없음) 다.
- 공통 구간 기준의 표는 10절에 따로 있다. 두 기준을 섞지 않는다.

Stop-restart의 Q3, Q5 cell은 in-place (재시작 없음) 다. 시간 단위는 s다.

| cell | n | 복구 k/n [Wilson 95%] | 지속시간 (첫 위반부터) | 지속시간 (부하 증가부터) | 탐색 (E2/E3) | 안정화 | miss rate 평균 | 끝난 경로 | 첫 시도 유효만과 같은가 |
|---|---|---|---|---|---|---|---|---|---|
| B1-q13gpu-Static | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.66931 | {"fixed": 5} | 같음 |
| B1-q13gpu-Stop-restart | 5 | 5/5 [0.5655, 1.0] | 14.796 ± 0.445 [14.243, 15.349] | 15.59 ± 0.498 [14.972, 16.208] | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.10422 | {"fixed": 5} | 다름 (아래) |
| B1-q13gpu-Adaptive | 5 | 5/5 [0.5655, 1.0] | 14.765 ± 0.461 [14.193, 15.337] | 15.154 ± 0.843 [14.106, 16.201] | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.09243 | {"fixed": 5} | 다름 (아래) |
| B1-q13gpu-BoundGuard | 5 | 5/5 [0.5655, 1.0] | 14.37 ± 1.122 [12.977, 15.763] | 14.761 ± 0.834 [13.725, 15.797] | 13.669 ± 0.52 [13.024, 14.314] | 0.701 ± 0.836 [-0.338, 1.739] | 0.06121 | {"commit": 5} | 같음 |
| B1-q13npu-Static | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.66839 | {"fixed": 5} | 같음 |
| B1-q13npu-Stop-restart | 5 | 5/5 [0.5655, 1.0] | 14.801 ± 0.448 [14.245, 15.356] | 15.783 ± 0.455 [15.218, 16.349] | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.1119 | {"fixed": 5} | 같음 |
| B1-q13npu-Adaptive | 5 | 5/5 [0.5655, 1.0] | 13.979 ± 0.689 [13.123, 14.834] | 14.545 ± 0.573 [13.833, 15.257] | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.09704 | {"fixed": 5} | 같음 |
| B1-q13npu-BoundGuard | 5 | 5/5 [0.5655, 1.0] | 14.776 ± 1.077 [13.439, 16.113] | 15.352 ± 0.897 [14.239, 16.466] | 13.475 ± 0.515 [12.836, 14.114] | 1.301 ± 0.895 [0.19, 2.412] | 0.07179 | {"commit": 5} | 같음 |
| B1-q3-Static | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.34421 | {"fixed": 5} | 같음 |
| B1-q3-Stop-restart (in-place) | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.3231 | {"fixed": 5} | 같음 |
| B1-q3-Adaptive | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.3235 | {"fixed": 5} | 같음 |
| B1-q3-BoundGuard | 5 | 5/5 [0.5655, 1.0] | 26.598 ± 0.893 [25.488, 27.707] | 29.09 ± 0.415 [28.576, 29.605] | 25.559 ± 0.653 [24.748, 26.37] | 1.038 ± 0.373 [0.576, 1.501] | 0.20962 | {"commit": 5} | 같음 |
| B1-q5-Static | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.99841 | {"fixed": 5} | 같음 |
| B1-q5-Stop-restart (in-place) | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.99186 | {"fixed": 5} | 같음 |
| B1-q5-Adaptive | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.99209 | {"fixed": 5} | 다름 (아래) |
| B1-q5-BoundGuard | 5 | 5/5 [0.5655, 1.0] | 32.183 ± 16.113 [12.176, 52.19] | 23.174 ± 15.95 [3.37, 42.979] | 33.703 ± 12.591 [18.069, 49.337] | -1.52 ± 3.524 [-5.896, 2.855] | 0.31317 | {"revert": 1, "commit": 4} | 같음 |
| B1-q6-BoundGuard | 5 | 5/5 [0.5655, 1.0] | 26.789 ± 1.318 [25.152, 28.426] | 29.08 ± 0.663 [28.257, 29.903] | 25.719 ± 0.664 [24.894, 26.544] | 1.069 ± 0.69 [0.212, 1.927] | 0.20743 | {"commit": 5} | 같음 |
| B1-q6-A | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 28.762 ± 0.649 [27.957, 29.567] | 중도절단/해당 없음 | 0.29217 | {"revert": 5} | 다름 (아래) |
| B1-q6-B | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.32428 | {"fixed": 5} | 같음 |
| B1-q6-C | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.32086 | {"exhausted_hold_current": 5} | 같음 |
| B1-q6-Adaptive | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.32628 | {"fixed": 5} | 같음 |
| B1-q4b-BoundGuard | 5 | 5/5 [0.5655, 1.0] | 14.188 ± 0.841 [13.145, 15.232] | 14.852 ± 0.897 [13.738, 15.966] | 13.388 ± 0.424 [12.862, 13.914] | 0.8 ± 0.894 [-0.31, 1.911] | 0.06083 | {"commit": 5} | 다름 (아래) |
| B1-q4b-A | 3 (n<5) | 0/3 [0.0, 0.5615] | 중도절단/해당 없음 | 중도절단/해당 없음 | 35.789 ± 1.9 [31.069, 40.508] | 중도절단/해당 없음 | 0.28662 | {"revert": 3} | 다름 (아래) |
| B1-q4b-B | 5 | 5/5 [0.5655, 1.0] | 14.57 ± 1.127 [13.171, 15.969] | 14.957 ± 0.998 [13.718, 16.195] | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.09246 | {"fixed": 5} | 다름 (아래) |
| B1-q4b-C | 5 | 5/5 [0.5655, 1.0] | 14.189 ± 1.085 [12.842, 15.537] | 14.95 ± 0.997 [13.713, 16.188] | 13.288 ± 0.422 [12.764, 13.813] | 0.901 ± 1.0 [-0.341, 2.142] | 0.05968 | {"commit": 5} | 같음 |
| B1-q4b-Adaptive | 5 | 5/5 [0.5655, 1.0] | 13.981 ± 0.688 [13.127, 14.835] | 14.554 ± 0.548 [13.873, 15.235] | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.0915 | {"fixed": 5} | 다름 (아래) |
| B1-q4-BoundGuard | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 25.014 ± 0.408 [24.508, 25.52] | 중도절단/해당 없음 | 0.7263 | {"revert": 5} | 같음 |
| B1-q4-A | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 값 2개 [13.853, 13.491], 나머지 중도절단/해당 없음 | 중도절단/해당 없음 | 0.7013 | {"revert": 2, "exhausted_hold_current": 3} | 다름 (아래) |
| B1-q4-B | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.70961 | {"fixed": 5} | 같음 |
| B1-q4-C | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.70065 | {"exhausted_hold_current": 5} | 같음 |
| B1-q4-Adaptive | 5 | 0/5 [0.0, 0.4345] | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 중도절단/해당 없음 | 0.70891 | {"fixed": 5} | 같음 |

첫 시도가 유효였던 run만의 값이 다른 cell:

- B1-q13gpu-Stop-restart: n 4, 복구 4/4 [0.5101, 1.0], 지속시간 (첫 위반부터) 14.745 ± 0.497 [13.955, 15.536], miss rate 0.10492.
- B1-q13gpu-Adaptive: n 4, 복구 4/4 [0.5101, 1.0], 지속시간 (첫 위반부터) 14.707 ± 0.51 [13.895, 15.518], miss rate 0.09222.
- B1-q5-Adaptive: n 3, 복구 0/3 [0.0, 0.5615], 지속시간 (첫 위반부터) 중도절단/해당 없음, miss rate 0.99227.
- B1-q6-A: n 3, 복구 0/3 [0.0, 0.5615], 지속시간 (첫 위반부터) 중도절단/해당 없음, miss rate 0.29155.
- B1-q4b-BoundGuard: n 4, 복구 4/4 [0.5101, 1.0], 지속시간 (첫 위반부터) 14.486 ± 0.595 [13.539, 15.432], miss rate 0.06065.
- B1-q4b-A: n 2, 복구 0/2 [0.0, 0.6576], 지속시간 (첫 위반부터) n<3: 통계 없음, run별 값만, miss rate .
- B1-q4b-B: n 4, 복구 4/4 [0.5101, 1.0], 지속시간 (첫 위반부터) 14.962 ± 0.817 [13.662, 16.262], miss rate 0.09285.
- B1-q4b-Adaptive: n 4, 복구 4/4 [0.5101, 1.0], 지속시간 (첫 위반부터) 13.987 ± 0.794 [12.723, 15.251], miss rate 0.0914.
- B1-q4-A: n 4, 복구 0/4 [0.0, 0.4899], 지속시간 (첫 위반부터) 중도절단/해당 없음, miss rate 0.70247.

## 4. Oracle 결과와 정답 배치 (전수 측정, 12월)

상세: `oracle.md`. 정답 배치는 규칙으로만 정했다. 묶음 2 직후의 결정 (`oracle/oracle_after_bundle2.json`) 과 최종 결과가 다섯 조건 모두 같다.

| 조건 | 만족 배치 (만족 수/5) | 정답 배치 | 무손실 | 조건 B 1순위 (만족 수/5) | 1순위의 판정 | 만족 배치의 최고 순위 | 실측 S 1위 (요약, 조건 B 순위) |
|---|---|---|---|---|---|---|---|
| Q1.3 GPU | ggg 5/5, ggc 5/5 | ggg | 예 | ggg (5/5, 만족) | 1순위 만족 | 1 | ggg (만족, 1위), ggc (만족, 2위) |
| Q1.3 NPU | nnn 5/5, nnc 5/5 | nnn | 예 | nnn (5/5, 만족) | 1순위 만족 | 1 | nnn (만족, 1위), nnc (만족, 2위) |
| Q3 | gggc 5/5, ggcc 5/5 | gggc | 예 | gggg (0/5, 실패) | 1순위 추천 실패 | 5 | ggcg (실패, 2위) |
| Q5 | nnnc 5/5, nncc 5/5 | nnnc | 예 | nnnn (0/5, 실패) | 1순위 추천 실패 | 2 | nncn (실패, 4위) |
| Q4 | 없음 | oracle 없음 (모든 배치가 실패) | - | gggg (0/5, 실패) | 해당 없음 (만족 배치 없음) | 없음 | gggg (실패, 1위) |

- 1순위의 판정 (만족 배치가 있는 네 조건): 1순위 만족 2개, 1순위 경계 0개, 1순위 추천 실패 2개. 1순위가 판정 불가인 조건은 없다.
- 예측 1위와 실측 S 1위 (만족 배치가 있는 조건):

| | 실측 S 1위가 만족 | 실측 S 1위가 만족이 아님 |
|---|---|---|
| 예측 1위가 만족 | 2 | 0 |
| 예측 1위가 만족이 아님 | 0 | 2 |

- 조건별 내역 ("만족이 아님" 은 경계, 실패, 판정 불가로 나눠 적는다): q13gpu (예측 1위 ggg: 만족; 실측 S 1위 ggg:만족, ggc:만족); q13npu (예측 1위 nnn: 만족; 실측 S 1위 nnn:만족, nnc:만족); q3 (예측 1위 gggg: 실패; 실측 S 1위 ggcg:실패); q5 (예측 1위 nnnn: 실패; 실측 S 1위 nncn:실패). 이 표의 정의는 결과를 보기 전에 정했다. 조건이 다섯 개뿐이므로 비율로 일반화하지 않는다.
- 실측 S의 정의: y1은 학습 정의와 같은 꼴이다. y2는 정의가 다르다. 실험의 `late` deadline은 view의 `slo_ms` (15 ms) 이고, 학습은 `1000/infps × 3` 이다. y3도 정의가 다르다. 모든 호출에서 `decode_tps` 가 비어 있어 `n_out / 호출 길이` (prefill 포함) 로 계산했다. 그래서 학습 정의 그대로의 실측 S는 "확인 못 함" 이다. 위 값은 정의가 다른 항을 쓴 값이다.
- 전수 측정의 판정은 평가용 V (`v_score_noreset`) 로 한다. Controller가 확정에 쓰는 V와는 다른 지표다.

## 5. 비교 대상, shedding, N_cand 민감도 (12월)

### 5.1 같은 후보, 다른 순서 (`order_shuffle.md`)

#### q3
- 부하 증가 때의 배치 (combination_burst): gggg.
- 주 실험 후보 (예측 순서): 1. gggg (실패, 건너뜀), 2. ggcg (실패), 3. gcgg (실패), 4. cggg (실패), 5. gggc (만족).
- 예측 순서에서 첫 만족 배치의 위치 (건너뛴 후보 제외): 4.
- 무작위 순열 120개에서의 기대 위치 (정확한 값): 2.8000.
- 예측 순서 5 run: 복구 5/5; 평균 {"k_evaluated": 4.0, "miss_common": 0.2303, "viol_time_common": 26.4042, "viol_integral_common": 358.0112, "llm_tps_common": 58.0, "miss_rate": 0.2096}.
- 섞은 순서 5 run (순위 정보를 쓰지 않을 때의 기대): 복구 5/5; 평균 {"k_evaluated": 3.6, "miss_common": 0.2195, "viol_time_common": 23.22, "viol_integral_common": 204.9288, "llm_tps_common": 52.2, "miss_rate": 0.1899}.
#### q5
- 부하 증가 때의 배치 (combination_burst): nnnn.
- 주 실험 후보 (예측 순서): 1. nnnn (실패, 건너뜀), 2. nnnc (만족), 3. ncnn (실패), 4. nncn (실패), 5. cnnn (실패).
- 예측 순서에서 첫 만족 배치의 위치 (건너뛴 후보 제외): 1.
- 무작위 순열 120개에서의 기대 위치 (정확한 값): 2.8000.
- 예측 순서 5 run: 복구 5/5; 평균 {"k_evaluated": 1.6, "miss_common": 0.3738, "viol_time_common": 19.8442, "viol_integral_common": 529.8198, "llm_tps_common": 9.4, "miss_rate": 0.3132}.
- 섞은 순서 5 run (순위 정보를 쓰지 않을 때의 기대): 복구 5/5; 평균 {"k_evaluated": 3.0, "miss_common": 0.4208, "viol_time_common": 22.9392, "viol_integral_common": 598.9436, "llm_tps_common": 10.2, "miss_rate": 0.3625}.

- Run별 값 (순서, 경로, 확정 배치, k, E1–E3, 공통 구간 지표) 은 `order_shuffle.md` 의 표에 있다. 섞은 순서의 평균은 "순위 정보를 쓰지 않을 때의 기대" 로 읽는다.

### 5.2 순위 없는 탐색, 고정 기본 배치, Oracle 비교 run, N_cand, shedding

- 무작위 5개 안에 만족 배치가 하나 이상 들어갈 확률 (offline): Q3 0.5417, Q5 0.5417 (2^N = 16, K = 2).
- 고정 기본 배치 (all-CPU) 는 전수 측정의 `cccc` run이다. Q3, Q5 모두 5/5 미충족이다.
- Run별 값 전체는 아래에 있다.

#### 순위 없는 탐색 Q3 (`B3-q3-random`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | revert |  | cand_1 | 5 |  | 39.258 | 미복구 |  | 0.38622 | 미복구 (W에서 중도절단) | 0.42638 | 120.0 |
| r1 | revert |  | cand_1 | 5 |  | 54.1 | 미복구 |  | 0.40341 | 미복구 (W에서 중도절단) | 0.46644 | 76.0 |
| r2 | revert |  | cand_4 | 5 |  | 36.489 | 미복구 |  | 0.42763 | 미복구 (W에서 중도절단) | 0.47897 | 121.0 |
| r3 | commit | cand_1 |  | 1 | 14.198 |  | 복구 | 11.162 | 0.12779 | 복구 | 0.15271 | 29.0 |
| r4 | exhausted_hold_current | cand_5 |  | 5 |  |  | 미복구 |  | 0.39618 | 미복구 (W에서 중도절단) | 0.45272 | 73.0 |

#### 순위 없는 탐색 Q5 (`B3-q5-random`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | revert |  | cand_4 | 5 |  | 59.48 | 미복구 |  | 0.63387 | 미복구 (W에서 중도절단) | 0.68668 | 12.0 |
| r1 | revert |  | cand_2 | 5 |  | 74.637 | 미복구 |  | 0.54995 | 관측 부족 | 0.66132 | 12.0 |
| r2 | revert |  | cand_2 | 5 |  | 54.656 | 미복구 |  | 0.65927 | 미복구 (W에서 중도절단) | 0.71606 | 10.0 |
| r3 | commit | cand_1 |  | 1 | 28.801 |  | 복구 | 29.96 | 0.28407 | 복구 | 0.35877 | 9.0 |
| r4 | revert |  | cand_1 | 5 |  | 74.09 | 미복구 |  | 0.58507 | 관측 부족 | 0.66137 | 11.0 |

#### N_cand 5 (Q3, 조건 A) (`B3-q3-BoundGuard-condA-n5`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | revert |  | cand_2 | 4 |  | 23.271 | 미복구 |  | 0.36567 | 미복구 (W에서 중도절단) | 0.38991 | 166.0 |
| r1 | revert |  | cand_2 | 4 |  | 21.768 | 미복구 |  | 0.36211 | 미복구 (W에서 중도절단) | 0.38595 | 165.0 |
| r2 | revert |  | cand_2 | 4 |  | 21.601 | 미복구 |  | 0.36438 | 미복구 (W에서 중도절단) | 0.38866 | 164.0 |
| r3 | revert |  | cand_2 | 4 |  | 22.771 | 미복구 |  | 0.37421 | 미복구 (W에서 중도절단) | 0.39901 | 165.0 |
| r4 | revert |  | cand_2 | 4 |  | 20.762 | 미복구 |  | 0.37252 | 미복구 (W에서 중도절단) | 0.39508 | 158.0 |

#### N_cand 7 (Q3, 조건 A) (`B3-q3-BoundGuard-condA-n7`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | commit | cand_7 |  | 6 | 31.8 |  | 복구 | 32.989 | 0.24297 | 복구 | 0.28717 | 78.0 |
| r1 | commit | cand_7 |  | 6 | 34.4 |  | 복구 | 35.501 | 0.24293 | 복구 | 0.28351 | 79.0 |
| r2 | commit | cand_7 |  | 6 | 33.898 |  | 복구 | 33.904 | 0.24885 | 복구 | 0.29286 | 79.0 |
| r3 | commit | cand_7 |  | 6 | 33.1 |  | 복구 | 34.0 | 0.24914 | 복구 | 0.29645 | 80.0 |
| r4 | commit | cand_7 |  | 6 | 32.4 |  | 복구 | 33.5 | 0.249 | 복구 | 0.29331 | 80.0 |

#### Oracle-direct Q1.3 GPU (`B3-q13gpu-oracle-direct`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | fixed |  |  | 1 |  |  | 복구 | 13.0 | 0.09334 | 복구 | 0.1244 | 해당 없음 |
| r1 | fixed |  |  | 1 |  |  | 복구 | 13.0 | 0.09346 | 복구 | 0.1296 | 해당 없음 |
| r2 | fixed |  |  | 1 |  |  | 복구 | 13.999 | 0.09475 | 복구 | 0.131 | 해당 없음 |
| r3 | fixed |  |  | 1 |  |  | 복구 | 14.0 | 0.0941 | 복구 | 0.13084 | 해당 없음 |
| r4 | fixed |  |  | 1 |  |  | 복구 | 14.955 | 0.09342 | 복구 | 0.12958 | 해당 없음 |

#### Oracle-first Q1.3 GPU (`B3-q13gpu-oracle-first`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | commit | cand_1 |  | 1 | 13.1 |  | 복구 | 13.001 | 0.06089 | 복구 | 0.1266 | 해당 없음 |
| r1 | commit | cand_1 |  | 1 | 13.099 |  | 복구 | 12.999 | 0.06221 | 복구 | 0.12855 | 해당 없음 |
| r2 | commit | cand_1 |  | 1 | 13.098 |  | 복구 | 14.001 | 0.06253 | 복구 | 0.13046 | 해당 없음 |
| r3 | commit | cand_1 |  | 1 | 13.102 |  | 복구 | 14.999 | 0.06289 | 복구 | 0.13165 | 해당 없음 |
| r4 | commit | cand_1 |  | 1 | 14.038 |  | 복구 | 14.938 | 0.0586 | 복구 | 0.12455 | 해당 없음 |

#### Oracle-direct Q1.3 NPU (`B3-q13npu-oracle-direct`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | fixed |  |  | 1 |  |  | 복구 | 15.936 | 0.10243 | 복구 | 0.13674 | 해당 없음 |
| r1 | fixed |  |  | 1 |  |  | 복구 | 14.952 | 0.09957 | 복구 | 0.13391 | 해당 없음 |
| r2 | fixed |  |  | 1 |  |  | 복구 | 15.905 | 0.10087 | 복구 | 0.13492 | 해당 없음 |
| r3 | fixed |  |  | 1 |  |  | 복구 | 14.0 | 0.0981 | 복구 | 0.13268 | 해당 없음 |
| r4 | fixed |  |  | 1 |  |  | 복구 | 14.0 | 0.09653 | 복구 | 0.13029 | 해당 없음 |

#### Oracle-first Q1.3 NPU (`B3-q13npu-oracle-first`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | commit | cand_1 |  | 1 | 13.1 |  | 복구 | 14.0 | 0.06913 | 복구 | 0.13625 | 해당 없음 |
| r1 | commit | cand_1 |  | 1 | 13.099 |  | 복구 | 14.0 | 0.07374 | 복구 | 0.14188 | 해당 없음 |
| r2 | commit | cand_1 |  | 1 | 14.047 |  | 복구 | 15.947 | 0.06717 | 복구 | 0.13567 | 해당 없음 |
| r3 | commit | cand_1 |  | 1 | 13.1 |  | 복구 | 15.0 | 0.06921 | 복구 | 0.13602 | 해당 없음 |
| r4 | commit | cand_1 |  | 1 | 13.1 |  | 복구 | 13.0 | 0.07079 | 복구 | 0.13623 | 해당 없음 |

#### Oracle-direct Q3 (`B3-q3-oracle-direct`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | fixed |  |  | 1 |  |  | 복구 | 10.58 | 0.12779 | 복구 | 0.14279 | 29.0 |
| r1 | fixed |  |  | 1 |  |  | 복구 | 10.836 | 0.13012 | 복구 | 0.14521 | 30.0 |
| r2 | fixed |  |  | 1 |  |  | 복구 | 12.179 | 0.14282 | 복구 | 0.15786 | 30.0 |
| r3 | fixed |  |  | 1 |  |  | 복구 | 11.034 | 0.12979 | 복구 | 0.14285 | 29.0 |
| r4 | fixed |  |  | 1 |  |  | 복구 | 12.033 | 0.12815 | 복구 | 0.14009 | 29.0 |

#### Oracle-first Q3 (`B3-q3-oracle-first`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | commit | cand_1 |  | 1 | 14.7 |  | 복구 | 11.691 | 0.12016 | 복구 | 0.14392 | 30.0 |
| r1 | commit | cand_1 |  | 1 | 15.396 |  | 복구 | 12.337 | 0.1202 | 복구 | 0.14168 | 30.0 |
| r2 | commit | cand_1 |  | 1 | 14.498 |  | 복구 | 11.44 | 0.11997 | 복구 | 0.14227 | 29.0 |
| r3 | commit | cand_1 |  | 1 | 15.401 |  | 복구 | 12.286 | 0.13394 | 복구 | 0.1545 | 30.0 |
| r4 | commit | cand_1 |  | 1 | 16.199 |  | 복구 | 13.082 | 0.12217 | 복구 | 0.14419 | 30.0 |

#### Oracle-direct Q5 (`B3-q5-oracle-direct`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | fixed |  |  | 1 |  |  | 복구 | 24.648 | 0.30611 | 복구 | 0.31853 | 8.0 |
| r1 | fixed |  |  | 1 |  |  | 복구 | 24.807 | 0.31659 | 복구 | 0.33918 | 9.0 |
| r2 | fixed |  |  | 1 |  |  | 복구 | 25.601 | 0.31491 | 복구 | 0.3348 | 9.0 |
| r3 | fixed |  |  | 1 |  |  | 복구 | 25.156 | 0.30678 | 복구 | 0.33344 | 9.0 |
| r4 | fixed |  |  | 1 |  |  | 복구 | 25.645 | 0.31335 | 복구 | 0.33596 | 9.0 |

#### Oracle-first Q5 (`B3-q5-oracle-first`)

| run | 경로 | 확정 | 복귀 | k | E2 | E3 | 복구 | 지속시간 (첫 위반) | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | commit | cand_1 |  | 1 | 28.001 |  | 복구 | 24.911 | 0.25968 | 복구 | 0.32456 | 8.0 |
| r1 | commit | cand_1 |  | 1 | 28.1 |  | 복구 | 24.906 | 0.26737 | 복구 | 0.34127 | 9.0 |
| r2 | commit | cand_1 |  | 1 | 28.701 |  | 복구 | 25.63 | 0.26345 | 복구 | 0.33692 | 8.0 |
| r3 | commit | cand_1 |  | 1 | 27.601 |  | 복구 | 24.461 | 0.26185 | 복구 | 0.3214 | 8.0 |
| r4 | commit | cand_1 |  | 1 | 28.099 |  | 복구 | 25.057 | 0.27325 | 복구 | 0.36347 | 9.0 |

#### 고정 기본 배치 (all-CPU, 전수 측정의 cccc run)


q3:

| run | SLO 판정 | 복구 | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|
| r0 | 미충족 | 미복구 | 0.58186 | 미복구 (W에서 중도절단) | 0.58617 | 30.0 |
| r1 | 미충족 | 미복구 | 0.58039 | 미복구 (W에서 중도절단) | 0.58592 | 30.0 |
| r2 | 미충족 | 미복구 | 0.58062 | 미복구 (W에서 중도절단) | 0.58565 | 30.0 |
| r3 | 미충족 | 미복구 | 0.58374 | 미복구 (W에서 중도절단) | 0.58934 | 29.0 |
| r4 | 미충족 | 미복구 | 0.58182 | 미복구 (W에서 중도절단) | 0.58877 | 30.0 |

q5:

| run | SLO 판정 | 복구 | miss | 공통 판정 | miss (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|
| r0 | 미충족 | 미복구 | 0.70222 | 미복구 (W에서 중도절단) | 0.70157 | 8.0 |
| r1 | 미충족 | 미복구 | 0.70875 | 미복구 (W에서 중도절단) | 0.71125 | 8.0 |
| r2 | 미충족 | 미복구 | 0.71068 | 미복구 (W에서 중도절단) | 0.71682 | 8.0 |
| r3 | 미충족 | 미복구 | 0.71182 | 미복구 (W에서 중도절단) | 0.7156 | 8.0 |
| r4 | 미충족 | 미복구 | 0.70903 | 미복구 (W에서 중도절단) | 0.71342 | 8.0 |

#### Shedding (C3 NPU 0.70, BoundGuard)


`B3-c3npu070-BoundGuard-shedon`:

| run | 경로 | 기준 | Q | μ̂ | λ̂ | D (s) | 발동 | 판정 때 V | 예정 판정 시각 | 실제 판정 시각 | 첫 policy drop | 위반 지속시간 | 복구 | miss | policy drop | queue-full drop | 종료 시 미완료 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | commit | criterion | 1325 | 329.87 | 186.50 | 9.242 | 1 | 217.4843 | 1796777504.694 | 1796777504.695 | 1796777504.706 | 34.998 | 복구 | 0.42705 | 1129 | 0 | 0 |
| r1 | commit | criterion | 1315 | 332.94 | 185.39 | 8.912 | 1 | 213.2091 | 1796777564.365 | 1796777564.367 | 1796777564.401 | 34.0 | 복구 | 0.42692 | 1140 | 0 | 2 |
| r2 | commit | criterion | 1021 | 432.03 | 185.20 | 4.136 | 1 | 275.3113 | 1796777619.59 | 1796777619.59 | 1796777619.629 | 29.998 | 복구 | 0.40484 | 1464 | 0 | 2 |
| r3 | commit | criterion | 1005 | 433.45 | 184.90 | 4.043 | 1 | 261.7259 | 1796777678.496 | 1796777678.498 | 1796777678.526 | 30.0 | 복구 | 0.41213 | 1413 | 0 | 2 |
| r4 | commit | criterion | 1029 | 432.62 | 186.55 | 4.182 | 1 | 254.8025 | 1796777737.634 | 1796777737.635 | 1796777737.647 | 30.0 | 복구 | 0.40699 | 1409 | 0 | 1 |

`B3-c3npu070-BoundGuard-shedoff`:

| run | 경로 | 기준 | Q | μ̂ | λ̂ | D (s) | 발동 | 판정 때 V | 예정 판정 시각 | 실제 판정 시각 | 첫 policy drop | 위반 지속시간 | 복구 | miss | policy drop | queue-full drop | 종료 시 미완료 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0 | commit |  |  |  |  |  |  |  |  |  |  | 47.001 | 복구 | 0.43585 | 0 | 0 | 2 |
| r1 | commit |  |  |  |  |  |  |  |  |  |  | 45.999 | 복구 | 0.43363 | 0 | 0 | 0 |
| r2 | commit |  |  |  |  |  |  |  |  |  |  | 49.003 | 복구 | 0.44962 | 0 | 0 | 2 |
| r3 | commit |  |  |  |  |  |  |  |  |  |  | 47.001 | 복구 | 0.42153 | 0 | 0 | 2 |
| r4 | commit |  |  |  |  |  |  |  |  |  |  | 46.0 | 복구 | 0.42952 | 0 | 0 | 3 |

## 6. 부하의 표

- 판정은 `feeder_cfg` 기준이다 (3.8). Schedule 기준의 값도 함께 적는다.
- 전수 측정의 배치별 도착 비 (같은 조건, 같은 view의 최대 − 최소) 는 `oracle.md` 의 조건별 마지막 줄에 있다. 다섯 조건 모두 0.001 이하다.

L1 (묶음 1, 같은 scenario의 method 사이, view별 post_load 도착 비의 최대 − 최소):

| scenario | view | feeder_cfg 기준 | n | 판정 | schedule 기준 |
|---|---|---|---|---|---|
| q13gpu | view1 | 0.0023 | 20 | 같음 | 0.0178 |
| q13gpu | view2 | 0.0025 | 20 | 같음 | 0.0193 |
| q13gpu | view3 | 0.0031 | 20 | 같음 | 0.018 |
| q13npu | view1 | 0.0012 | 20 | 같음 | 0.0173 |
| q13npu | view2 | 0.0038 | 20 | 같음 | 0.0171 |
| q13npu | view3 | 0.0028 | 20 | 같음 | 0.0171 |
| q3 | view1 | 0.0007 | 20 | 같음 | 0.0007 |
| q3 | view2 | 0.0004 | 20 | 같음 | 0.0004 |
| q3 | view3 | 0.0004 | 20 | 같음 | 0.0004 |
| q4 | view1 | 0.0008 | 25 | 같음 | 0.0008 |
| q4 | view2 | 0.001 | 25 | 같음 | 0.001 |
| q4 | view3 | 0.0008 | 25 | 같음 | 0.0008 |
| q4 | view4 | 0.0004 | 25 | 같음 | 0.0004 |
| q4b | view1 | 0.0011 | 23 | 같음 | 0.0011 |
| q4b | view2 | 0.0026 | 23 | 같음 | 0.0026 |
| q4b | view3 | 0.0027 | 23 | 같음 | 0.0027 |
| q5 | view1 | 0.0004 | 20 | 같음 | 0.0004 |
| q5 | view2 | 0.0003 | 20 | 같음 | 0.0003 |
| q5 | view3 | 0.0004 | 20 | 같음 | 0.0004 |
| q6 | view1 | 0.0007 | 25 | 같음 | 0.0007 |
| q6 | view2 | 0.0001 | 25 | 같음 | 0.0001 |
| q6 | view3 | 0.0003 | 25 | 같음 | 0.0003 |

L2 (도착 비 < 0.95 인 run, view, feeder_cfg 기준, post_load): 0개.

L3 (한 run 안 같은 view, 같은 rate 구간 사이): 판정한 run 533개, '배치와 무관' 이 아닌 run 10개.

- B1-q4-BoundGuard-condB-n5-shedoff-r0 view1 rate 90.0: 차 0.1535 > 허용 0.0707 (cand_5/burst)
- B1-q4-BoundGuard-condB-n5-shedoff-r3 view3 rate 90.0: 차 0.1367 > 허용 0.0879 (cand_5/cand_4)
- B1-q4-BoundGuard-condB-n5-shedoff-r4 view3 rate 90.0: 차 0.1277 > 허용 0.0806 (cand_5/cand_3)
- B3-q5-random-seed20261208-r1 view3 rate 80.0: 차 0.062 > 허용 0.0555 (cand_3/burst)
- B3-q5-random-seed20261209-r2 view2 rate 80.0: 차 0.0794 > 허용 0.0605 (cand_1/cand_3)
- B3-q5-random-seed20261211-r4 view3 rate 80.0: 차 0.0654 > 허용 0.0603 (cand_3/cand_5)
- B3-c3npu070-BoundGuard-shedon-r4 view3 rate 60.0: 차 0.0626 > 허용 0.0567 (cand_1/burst)
- B3-q3-BoundGuard-condA-n5-r0 view2 rate 80.0: 차 0.0924 > 허용 0.0605 (cand_5/cand_4)
- B3-q3-BoundGuard-condA-n7-r2 view2 rate 80.0: 차 0.0781 > 허용 0.0604 (cand_5/cand_2)
- B3-q3-BoundGuard-condA-n7-r3 view3 rate 80.0: 차 0.1003 > 허용 0.0585 (cand_5/cand_6)

## 7. Held-out 순위 분석 (`gkf_*`, 기존 label 기준, 장비 없음)

상세: `oof_rank.md`, `oof_rank.csv`. 입력 파일의 경로와 sha256은 `oof_rank.md` 머리에 있다. 새로 학습하지 않았다.

- 평가한 조건 (group) 에서의 비율이다. Group 90개는 두 platform의 합이다. 같은 model set이 여러 rate로 들어 있다.
- 1순위 일치: 81/90 (gpu 42/45, npu 39/45). `metrics.json` 의 top-1 값과 같다.
- 점수 차 (label 1위의 label 점수 − 예측 1위의 label 점수): 중앙값 0.0000, 최댓값 0.1665. Label 점수 범위로 나눈 값: 중앙값 0.0000, 최댓값 0.1048 (분모 90).
- Top-5 포함 (서로 다른 배치가 5개를 넘는 group): 78/78.
- 불일치가 한 번이라도 있는 model set: gpu 3/15, npu 5/15.
- **지시문과 다르게 한 곳.** 지시문은 배치를 `devices` 로 구분하라고 한다. 학습 표의 `devices` 는 "그 창에서 쓴 장치의 집합" (`cpu`, `gpu`, `cpu,gpu` 등) 이다. Group마다 서로 다른 값이 2–3개뿐이라 배치를 구분하지 못한다. 그래서 `accel_set` (가속기에 놓인 model의 목록) 으로 구분했다. Group마다 4–24개다. 이 선택은 계산 전에 script 머리말에 적었다. `devices` 기준의 값은 "확인 못 함" 이다.
- Held-out의 단위는 `(models, rate_factor)` 다. 같은 model set의 다른 rate는 학습에 들어 있다. Label에는 `predictor_data_check.md` 의 부하 미달이 들어 있다. SLO 판정이 없으므로 "순위 오차" 로만 적는다.

## 8. 7/29 결과와 달라진 cell (해석 없음)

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

## 9. 설정값과 관측값

- 설정값: T_v 3 s, N_cand 5, 설정된 후보 시간 20 s (마지막 후보 45 s). N_cand 7 run은 cand_1..6 20 s, cand_7 45 s.

| 전환 종류 | 개수 | 최솟값 (s) | 중앙값 (s) | 관측된 최댓값 (s) |
|---|---|---|---|---|
| vision hot-swap (view별 apply) | 1580 | 0.012 | 0.166 | 3.158 |
| LLM 이동 cpu → gpu (bg.sync) | 6 | 7.788 | 10.970 | 11.323 |
| LLM 이동 cpu → npu (bg.sync) | 7 | 7.837 | 11.009 | 11.344 |
| LLM 이동 gpu → cpu (bg.sync) | 82 | 3.623 | 3.825 | 4.228 |
| LLM 이동 none → gpu (bg.sync) | 155 | 3.003 | 3.005 | 3.507 |
| LLM 이동 none → npu (bg.sync) | 120 | 3.002 | 3.505 | 3.509 |
| LLM 이동 npu → cpu (bg.sync) | 67 | 3.578 | 5.837 | 6.662 |
| LLM 이동 (revert) cpu → gpu (bg.sync) | 5 | 13.486 | 14.131 | 14.148 |
| LLM 이동 (revert) npu → cpu (bg.sync) | 5 | 4.025 | 4.976 | 5.776 |
| LLM child 정지, CPU에서 (apply_start → apply_done) | 149 | 0.765 | 7.538 | 9.904 |
| LLM child 정지, GPU에서 | 166 | 0.515 | 0.717 | 1.022 |
| LLM child 정지, NPU에서 | 122 | 0.517 | 2.542 | 3.658 |
| revert (revert_start → revert_done) | 28 | 0.101 | 1.345 | 15.156 |
| Stop-restart 정지 (유실 있는 view) | 1 | 1.518 | 1.518 | 1.518 |

'none → 장치' 는 run 시작 때의 첫 load다. 'none → 장치' 가 아닌 이동은 이전 child의 정지를 포함한다.

후보 시간 (설정된 값과 실제 경과, 건너뛴 후보 제외, 다음 후보의 apply_start까지):

| 설정된 후보 시간 (s) | 개수 | 실제 최솟값 | 실제 중앙값 | 실제 최댓값 |
|---|---|---|---|---|
| 20.000 | 185 | 0.522 | 3.599 | 20.370 |

실제 경과가 비어 있는 후보 (마지막 후보, 확정 뒤) 는 개수에서 빠진다.

### LLM 처리량 (장치별, 두 지표)

y3 정의: 정의 다름 (prefill 포함): 호출별 n_out / 호출 길이. decode_tps가 모든 호출에서 비어 있다.

| 장치 | 호출 수 | y3 호출 평균 (token/s) | 호출 길이 중앙값 (ms) | 완료 token/s (run별, 장치에 머문 시간 기준): run 수 / 최솟값 / 중앙값 / 최댓값 |
|---|---|---|---|---|
| cpu | 1105 | 6.18 | 10474 | 145 / 0.00 / 5.97 / 6.11 |
| gpu | 27549 | 176.83 | 370 | 155 / 157.59 / 175.74 / 204.94 |
| npu | 2384 | 20.36 | 3128 | 120 / 19.06 / 20.43 / 23.83 |

### Revert로 끝난 run (F8)

- 28개. revert_placement: {'일치': 28}. revert_llm_move_needed: {'예': 10, '아니오': 18}.
- LLM이 이동한 revert의 `bg.sync` 길이 (s): 10 | 4.025 | 9.631 | 14.148 (개수 | 최솟값 | 중앙값 | 최댓값).
- 예정 끝보다 실제 마지막 행이 늦은 양 (s): 28 | -1.000 | -0.299 | 13.916.
- Revert 뒤 안정화 (t_recover − revert_done, s): 1 | 4.783 | 4.783 | 4.783; 복구 못 한 revert run 27개.
- 보류 cell: 없음 (불일치나 확인 불가가 없다).

종료 코드: 모든 시도 594개가 {'0': 594}.

행 단위 계정 초과 (`acct_row_exceed_n` > 0) 인 유효 run: 41개.

## 10. 공통 구간 지표 (foreground와 LLM을 나란히, 12월)

- 정의: 3.9. t0는 burst의 `rate_change` 다. W는 S4에서 정한 값이다 (`05_campaign/common_window.json`). 구간 안의 판정은 `t_recover_common` 으로 한다.
- 원고의 누적 위반 지표와의 정의 대조: 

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

#### q13gpu (W = 64 s)

| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |
|---|---|---|---|---|---|---|---|
| B1-q13gpu-Static | 5 | 0.66979 | 58.2508 | 746.363 | 해당 없음 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q13gpu-Stop-restart | 5 | 0.1332 | 14.796 | 215.351 | 해당 없음 | {"복구": 5} | 15.59 ± 0.498 [14.972, 16.208] |
| B1-q13gpu-Adaptive | 5 | 0.12986 | 14.764 | 165.5134 | 해당 없음 | {"복구": 5} | 15.154 ± 0.843 [14.106, 16.201] |
| B1-q13gpu-BoundGuard | 5 | 0.13028 | 14.37 | 151.9932 | 해당 없음 | {"복구": 5} | 14.761 ± 0.834 [13.725, 15.797] |
| B3-q13gpu-oracle-direct | 5 | 0.12908 | 13.7908 | 154.8284 | 해당 없음 | {"복구": 5} | 14.45 ± 0.708 [13.571, 15.329] |
| B3-q13gpu-oracle-first | 5 | 0.12836 | 13.9876 | 154.9386 | 해당 없음 | {"복구": 5} | 14.752 ± 0.831 [13.72, 15.783] |

#### q13npu (W = 64 s)

| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |
|---|---|---|---|---|---|---|---|
| B1-q13npu-Static | 5 | 0.66906 | 58.1622 | 746.2558 | 해당 없음 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q13npu-Stop-restart | 5 | 0.13306 | 14.8002 | 180.348 | 해당 없음 | {"복구": 5} | 15.783 ± 0.455 [15.218, 16.349] |
| B1-q13npu-Adaptive | 5 | 0.1313 | 13.9784 | 142.5704 | 해당 없음 | {"복구": 5} | 14.545 ± 0.573 [13.833, 15.257] |
| B1-q13npu-BoundGuard | 5 | 0.1383 | 14.7758 | 166.2986 | 해당 없음 | {"복구": 5} | 15.352 ± 0.897 [14.239, 16.466] |
| B3-q13npu-oracle-direct | 5 | 0.13371 | 14.9578 | 143.9466 | 해당 없음 | {"복구": 5} | 15.339 ± 0.555 [14.65, 16.029] |
| B3-q13npu-oracle-first | 5 | 0.13721 | 14.3894 | 155.8724 | 해당 없음 | {"복구": 5} | 15.15 ± 0.838 [14.11, 16.19] |

#### q3 (W = 64 s)

| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |
|---|---|---|---|---|---|---|---|
| B1-q3-Static | 5 | 0.34155 | 58.3346 | 109.9706 | 158.8 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q3-Stop-restart | 5 | 0.33842 | 61.505 | 114.4204 | 158.2 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q3-Adaptive | 5 | 0.33873 | 61.3066 | 112.3294 | 158.6 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q3-BoundGuard | 5 | 0.23025 | 26.4042 | 358.0112 | 58.0 | {"복구": 5} | 29.09 ± 0.415 [28.576, 29.605] |
| B3-q3-random | 5 | 0.39544 | 50.8974 | 1119.4096 | 83.8 | {"미복구 (W에서 중도절단)": 4, "복구": 1} | 값 1개 [13.851], 나머지 중도절단/해당 없음 |
| B3-q3-BoundGuard-condA-n5 | 5 | 0.39172 | 61.607 | 344.209 | 163.6 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B3-q3-BoundGuard-condA-n7 | 5 | 0.29066 | 33.7688 | 538.7404 | 79.2 | {"복구": 5} | 36.07 ± 0.585 [35.344, 36.796] |
| B3-q3-shuffle | 5 | 0.21951 | 23.22 | 204.9288 | 52.2 | {"복구": 5} | 24.914 ± 3.871 [20.107, 29.72] |
| B3-q3-oracle-direct | 5 | 0.14576 | 11.3322 | 18.6622 | 29.4 | {"복구": 5} | 13.828 ± 0.128 [13.669, 13.987] |
| B3-q3-oracle-first | 5 | 0.14531 | 12.1672 | 20.6116 | 29.8 | {"복구": 5} | 13.86 ± 0.158 [13.664, 14.056] |

#### q5 (W = 64 s)

| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |
|---|---|---|---|---|---|---|---|
| B1-q5-Static | 5 | 1.0 | 57.982 | 1539.0138 | 20.4 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q5-Stop-restart | 5 | 0.99996 | 63.4074 | 1641.2242 | 20.2 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q5-Adaptive | 5 | 0.99993 | 63.706 | 1645.845 | 20.8 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q5-BoundGuard | 5 | 0.37377 | 19.8442 | 529.8198 | 9.4 | {"복구": 5} | 23.174 ± 15.95 [3.37, 42.979] |
| B3-q5-random | 5 | 0.61684 | 54.4164 | 1953.5818 | 10.8 | {"미복구 (W에서 중도절단)": 2, "관측 부족": 2, "복구": 1} | 값 1개 [20.655], 나머지 중도절단/해당 없음 |
| B3-q5-shuffle | 5 | 0.42084 | 22.9392 | 598.9436 | 10.2 | {"복구": 5} | 23.332 ± 4.942 [17.196, 29.468] |
| B3-q5-oracle-direct | 5 | 0.33238 | 15.5698 | 384.038 | 8.8 | {"복구": 5} | 15.969 ± 0.407 [15.463, 16.474] |
| B3-q5-oracle-first | 5 | 0.33752 | 15.3904 | 376.9104 | 8.4 | {"복구": 5} | 15.787 ± 0.434 [15.248, 16.325] |

#### q6 (W = 52 s)

| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |
|---|---|---|---|---|---|---|---|
| B1-q6-BoundGuard | 5 | 0.25743 | 26.7884 | 370.9394 | 70.15384 | {"복구": 5} | 29.08 ± 0.663 [28.257, 29.903] |
| B1-q6-A | 5 | 0.29445 | 45.267 | 1002.353 | 109.78462 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q6-B | 5 | 0.33898 | 50.2064 | 92.1732 | 157.53848 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q6-C | 5 | 0.33938 | 50.1076 | 94.4302 | 158.27692 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q6-Adaptive | 5 | 0.34217 | 49.3056 | 90.6626 | 158.76924 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |

#### q4b (W = 52 s)

| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |
|---|---|---|---|---|---|---|---|
| B1-q4b-BoundGuard | 5 | 0.15674 | 14.1884 | 150.541 | 해당 없음 | {"복구": 5} | 14.852 ± 0.897 [13.738, 15.966] |
| B1-q4b-A | 3 | 0.30319 | 33.68167 | 326.53567 | 해당 없음 | {"미복구 (W에서 중도절단)": 3} | 중도절단/해당 없음 |
| B1-q4b-B | 5 | 0.15847 | 14.5696 | 159.6962 | 해당 없음 | {"복구": 5} | 14.957 ± 0.998 [13.718, 16.195] |
| B1-q4b-C | 5 | 0.15587 | 14.189 | 151.1258 | 해당 없음 | {"복구": 5} | 14.95 ± 0.997 [13.713, 16.188] |
| B1-q4b-Adaptive | 5 | 0.15654 | 13.9798 | 154.5354 | 해당 없음 | {"복구": 5} | 14.554 ± 0.548 [13.873, 15.235] |

#### q4 (W = 52 s)

| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |
|---|---|---|---|---|---|---|---|
| B1-q4-BoundGuard | 5 | 0.74901 | 51.2042 | 13195.5074 | 해당 없음 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q4-A | 5 | 0.72534 | 51.1054 | 10853.327 | 해당 없음 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q4-B | 5 | 0.70754 | 51.4046 | 11909.2908 | 해당 없음 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q4-C | 5 | 0.70833 | 50.8046 | 11878.697 | 해당 없음 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |
| B1-q4-Adaptive | 5 | 0.70803 | 50.8102 | 11844.537 | 해당 없음 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |

#### c3npu070 (W = 53 s)

| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |
|---|---|---|---|---|---|---|---|
| B3-c3npu070-BoundGuard-shedon | 5 | 0.43007 | 31.799 | 10797.123 | 해당 없음 | {"복구": 5} | 33.81 ± 2.419 [30.806, 36.814] |
| B3-c3npu070-BoundGuard-shedoff | 5 | 0.45658 | 47.0008 | 12336.4486 | 해당 없음 | {"미복구 (W에서 중도절단)": 5} | 중도절단/해당 없음 |

행이 2 s 넘게 빈 곳이 있는 run: 145개. 길이의 최댓값 14.472 s. Run별 값은 per_run.csv `gaps_common`.

관측 부족인 run: B3-q5-random-seed20261208-r1, B3-q5-random-seed20261211-r4.

## 11. `gkf_*` 의 학습 범위와 controller가 켜지는 시각

상세: `train_range.md` (code 인용 포함), 그리고 run별 값은 `per_run.csv`.

| 조건 | 학습 표 | Model set (schedule) | 학습 data에 있음 | 범위 밖 (model, 구간, rate) 수 | Schedule 수 (bundle 1) |
|---|---|---|---|---|---|
| Q1.3 GPU | gpu | `mobilenet_v2,resnet50,yolo11s` | 있음 | 7 | 2 |
| Q1.3 NPU | npu | `mobilenet_v2,resnet50,yolo11s` | 있음 | 7 | 2 |
| Q3 | gpu | `llama1b,mobilenet_v2,resnet50,yolo11s` | 없음 | 10 | 2 |
| Q5 | npu | `llama1b,mobilenet_v2,resnet50,yolo11s` | 없음 | 10 | 2 |
| Q4 | gpu | `resnet50,yolo11l,yolo11m,yolo11x` | 없음 | 10 | 2 |

- Q1.3 GPU: bundle 1 method = Adaptive, BoundGuard, Static, Stop-restart. 같은 구간에 같은 model이 두 번 나오는 곳 없음.
- Q1.3 NPU: bundle 1 method = Adaptive, BoundGuard, Static, Stop-restart. 같은 구간에 같은 model이 두 번 나오는 곳 없음.
- Q3: bundle 1 method = Adaptive, BoundGuard, Static, Stop-restart. 같은 구간에 같은 model이 두 번 나오는 곳 없음.
- Q5: bundle 1 method = Adaptive, BoundGuard, Static, Stop-restart. 같은 구간에 같은 model이 두 번 나오는 곳 없음.
- Q4: bundle 1 method = A, Adaptive, B, BoundGuard, C. 같은 구간에 같은 model이 두 번 나오는 곳 없음.

- 범위 안인 것: yolo11s의 burst와 후보 rate (45, 80; 학습 44.928–179.712), Q4 yolo11l과 yolo11m의 stable rate 25. 나머지는 범위 밖이다. 예: mobilenet_v2 학습 814.332–2442.996, resnet50 157.332–629.328, llama1b 설정 2 (학습 0.138–0.414), Q4 burst 90. 전체 표는 `train_range.md`.

- Controller가 켜지는 시각: `[T] controller_active` 는 `boundguard.py:1349-1351` (`_maybe_start_qos_trigger`) 한 곳에서만 찍힌다. 그 combo에 trigger policy가 있을 때 run에서 처음 한 번, V를 읽기 전에 찍힌다. `cand_1` 로 넘어가는 시각은 구간 timer (stable 15 s, burst 10 s) 로 정해진다. 곧 schedule의 구간 길이로 정해진다. V의 관측으로 정해지지 않는다.

| cell | run 수 | controller_active − rate_change (s): 최솟값 / 중앙값 / 최댓값 | controller_active − 첫 위반 (s): 최솟값 / 중앙값 / 최댓값 |
|---|---|---|---|
| B1-q13gpu-BoundGuard | 5 | 10.88 / 10.92 / 10.93 | 9.96 / 10.87 / 10.92 |
| B1-q13npu-BoundGuard | 5 | 10.89 / 10.90 / 10.92 | 9.95 / 9.96 / 10.89 |
| B1-q3-BoundGuard | 5 | 10.00 / 10.00 / 10.01 | 6.81 / 7.81 / 8.31 |
| B1-q5-BoundGuard | 5 | 10.00 / 10.00 / 10.00 | 18.81 / 18.81 / 19.31 |
| B1-q6-BoundGuard | 5 | 9.99 / 10.00 / 10.00 | 6.81 / 7.80 / 8.81 |
| B1-q6-A | 5 | 10.00 / 10.00 / 10.00 | 7.31 / 7.81 / 8.31 |
| B1-q6-C | 5 | 10.00 / 10.00 / 10.00 | 7.31 / 8.31 / 8.31 |
| B1-q4b-BoundGuard | 5 | 10.90 / 10.92 / 10.92 | 9.96 / 9.98 / 10.89 |
| B1-q4b-A | 3 | 10.88 / 10.88 / 10.90 | 9.96 / 10.88 / 10.88 |
| B1-q4b-C | 5 | 10.89 / 10.90 / 10.91 | 9.94 / 9.96 / 10.89 |
| B1-q4-BoundGuard | 5 | 10.00 / 10.00 / 10.01 | 8.81 / 9.30 / 9.81 |
| B1-q4-A | 5 | 10.00 / 10.00 / 10.00 | 8.81 / 9.30 / 9.31 |
| B1-q4-C | 5 | 10.00 / 10.00 / 10.01 | 8.81 / 8.81 / 8.82 |
| B3-q3-random | 5 | 10.03 / 10.22 / 13.86 | 6.84 / 7.53 / 11.67 |
| B3-q5-random | 5 | 10.03 / 10.24 / 16.44 | 19.34 / 20.04 / 25.75 |
| B3-c3npu070-BoundGuard-shedon | 5 | 21.88 / 21.91 / 22.01 | 15.96 / 15.97 / 16.96 |
| B3-c3npu070-BoundGuard-shedoff | 5 | 21.89 / 21.97 / 22.00 | 15.95 / 16.95 / 16.95 |
| B3-q3-BoundGuard-condA-n5 | 5 | 9.99 / 10.00 / 10.00 | 6.31 / 7.31 / 8.81 |
| B3-q3-BoundGuard-condA-n7 | 5 | 10.00 / 10.00 / 10.00 | 6.31 / 7.81 / 9.31 |
| B3-q3-shuffle | 5 | 10.00 / 10.06 / 10.14 | 7.95 / 8.37 / 8.80 |
| B3-q5-shuffle | 5 | 10.00 / 10.03 / 10.16 | 18.81 / 18.97 / 19.34 |
| B3-q13gpu-oracle-first | 5 | 10.90 / 10.92 / 10.94 | 9.96 / 9.98 / 10.89 |
| B3-q13npu-oracle-first | 5 | 10.89 / 10.90 / 10.94 | 9.94 / 9.95 / 10.94 |
| B3-q3-oracle-first | 5 | 13.62 / 13.88 / 14.02 | 11.43 / 12.28 / 13.08 |
| B3-q5-oracle-first | 5 | 15.15 / 15.81 / 16.25 | 24.46 / 24.91 / 25.62 |

controller_active가 없는 유효 run: 430개 (trigger가 없는 method).

## 12. 원고에 밝힐 사실 (해석 없음)

1. **학습 data의 부하 미달** (`03_predictor_check/predictor_data_check.md`, 7월 수집 data).
   - Feeder가 설정 rate를 못 넣은 view가 있는 창: 580 / 1,080 (gpu 324 / 540, npu 256 / 540). 15개 set 모두에 걸린다. View 수는 1,038이다.
   - mobilenet_v2의 설정 rate는 814–2,443 req/s, 받은 rate는 최대 143 req/s다 (비 ≤ 0.176). resnet50은 설정 157–629 req/s, 받은 rate는 최대 160 req/s다.
   - 걸리는 label은 y1, y2다. y2의 offered는 `infps × 창 길이` 라서, 도착하지 않은 request도 miss로 센다. Feature `view.infps` 도 실제 도착 rate와 다르다.
2. **실험의 실제 도착 rate와 묶음 도착 (`n_copies`, 12월).** 부하 증가 뒤 전체 구간의 도착 비 (`feeder_cfg` 기준) 는 모든 유효 run, 모든 view에서 0.9994–1.0035다. Video feeder는 한 번에 `n_copies` 개를 넣는다. 45 fps에서 2, 60과 80 fps에서 3, 90 fps에서 4다. Image feeder는 1이다. Scenario와 view별 표:

   | scenario | view | 설정 rate (feeder_cfg, 구간 평균) 최솟값–최댓값 | n_copies | 도착 비 (feeder_cfg) 최솟값–최댓값 |
   |---|---|---|---|---|
   | c3npu070 | view1 | 60.0–60.0 | [3] | 0.9997–1.0 |
   | c3npu070 | view2 | 60.0–60.0 | [1] | 0.9997–1.0003 |
   | c3npu070 | view3 | 60.0–60.0 | [1] | 1.0–1.0003 |
   | q13gpu | view1 | 45.0–45.0 | [2] | 0.9995–1.0021 |
   | q13gpu | view2 | 45.0–45.0 | [1] | 0.9998–1.0027 |
   | q13gpu | view3 | 45.0–45.0 | [1] | 0.9998–1.0029 |
   | q13npu | view1 | 45.0–45.0 | [2] | 0.9994–1.0018 |
   | q13npu | view2 | 45.0–45.0 | [1] | 0.9997–1.0035 |
   | q13npu | view3 | 45.0–45.0 | [1] | 1.0–1.0035 |
   | q3 | view1 | 80.0–80.0 | [3] | 0.9996–1.0005 |
   | q3 | view2 | 80.0–80.0 | [1] | 0.9998–1.0002 |
   | q3 | view3 | 80.0–80.0 | [1] | 0.9998–1.0002 |
   | q4 | view1 | 90.0–90.0 | [4] | 0.9996–1.0006 |
   | q4 | view2 | 90.0–90.0 | [4] | 0.9996–1.0006 |
   | q4 | view3 | 90.0–90.0 | [4] | 0.9996–1.0005 |
   | q4 | view4 | 90.0–90.0 | [1] | 0.9998–1.0002 |
   | q4b | view1 | 45.0–45.0 | [2] | 0.9998–1.0009 |
   | q4b | view2 | 45.0–45.0 | [1] | 1.0–1.0026 |
   | q4b | view3 | 45.0–45.0 | [1] | 1.0–1.0027 |
   | q5 | view1 | 80.0–80.0 | [3] | 0.9997–1.0005 |
   | q5 | view2 | 80.0–80.0 | [1] | 0.9997–1.0001 |
   | q5 | view3 | 80.0–80.0 | [1] | 0.9998–1.0002 |
   | q6 | view1 | 80.0–80.0 | [3] | 0.9997–1.0004 |
   | q6 | view2 | 80.0–80.0 | [1] | 0.9999–1.0 |
   | q6 | view3 | 80.0–80.0 | [1] | 0.9999–1.0002 |

3. **F8로 바뀐 동작.** Revert가 LLM도 복귀 목표로 되돌린다 (`bg.sync` 를 부른 뒤 vision hot-swap). Revert로 끝난 유효 run은 28개다. 그중 LLM 이동이 필요했던 run은 10개다. 그 `bg.sync` 길이는 4.025–14.148 s (중앙값 9.631 s) 다. 그래서 실제 마지막 행이 예정 끝 (`revert_start + hold_s`) 보다 최대 13.916 s 늦다. 예정 끝의 정의는 바꾸지 않았다. `revert_placement` 는 28개 모두 "일치" 다.
4. **Controller의 V와 평가용 V.** Controller는 `v_score` 와 검증 창의 값을 쓴다. `v_score` 는 reset (`_begin_measurement_window`) 으로 latency window가 비워진다. 평가용 V는 `v_score_noreset` 이다. Reset으로 비워지지 않는 window로 같은 식을 계산한다.
   - 유효 run 553개에서, run 전체의 복구 시각 (`t_recover`) 과 peak V는 두 V가 모두 같았다.
   - 검증 결정 때 controller가 쓴 V (`validate_end` 의 V, `advance` 의 V) 와, 시각이 가장 가까운 1 s 행의 `v_score_noreset` 을 대조했다. 후보 295개 가운데 ε의 같은 쪽인 것은 256개다. Controller V > ε 이고 평가용 V ≤ ε 인 것은 3개, 그 반대는 36개다. 두 값은 같은 시각의 값이 아니다 (가장 가까운 행).
5. **검증이 서비스 시작보다 먼저 시작한 양 (`pre_service_s`).**

   - 검증 창이 있는 후보 243개. > 0 인 것 207개. 중앙값 0.030 s, 최댓값 1.014 s.
   - Run별 합 (`pre_service_s_sum`): run 533개, 최댓값 2.033 s.

6. **학습 data를 모은 runtime (repo B `69dffc4`) 과 실험 runtime (repo A `12b77b4`) 의 차이** (`04_pilot3/collect_link_check.md` 3절). 양쪽에 있고 내용이 다른 파일의 diff 줄 수: `unified_viewer.py` 2,355, `view_handlers.py` 647, `model_processors.py` 541, `utils.py` 211, `input_rate_dialog.ui` 119, `run_tests_schedules.sh` 122, `schedule_generator_display.ui` 87, `timing_utils.py` 58. 전체 목록은 그 문서에 있다.
7. **전환 중 유실 수의 분포 (전환 종류별, 유효 run, 12월).**

   | 전환 종류 | 전환 수 | 유실 합 | 유실 > 0 인 전환 수 | 최댓값 |
   |---|---|---|---|---|
   | restart | 1 | 1 | 1 | 1 |
   | revert | 44 | 50 | 28 | 8 |
   | vision_hot_swap | 1580 | 2833 | 803 | 44 |

   [ACCT_FINAL] 의 xfer_lost 합 (유효 run): 2884.

   - Hot-swap에서 한 frame이 `done` 과 `xfer_lost` 에 함께 들어갈 수 있는 경쟁 구간이 하나 있다. 옛 output queue를 재고 비우는 사이에, handler가 옛 queue에서 하나를 이미 꺼내던 중인 경우다 (`04_pilot3/xfer_once_check.md` 2절). 일어났는지는 frame 단위 기록이 없어 확인 못 함이다.
8. **CPU의 LLM child를 멈출 때의 대기와 `bg.sync` 의 길이 (방향별).** CPU child의 정지 (apply_start → apply_done) 는 149번이다. 0.765–9.904 s, 중앙값 7.538 s다. GPU child는 중앙값 0.717 s, NPU child는 2.542 s다. CPU에서 나오는 이동 (`bg.sync`) 은 cpu → gpu 7.788–11.323 s, cpu → npu 7.837–11.344 s다. Revert의 cpu → gpu 이동은 13.486–14.148 s다. 전체 표는 9절에 있다.
9. **장치별 LLM 처리량 (두 지표).** 9절의 "LLM 처리량" 표다. y3는 `decode_tps` 가 비어 있어 "정의 다름 (prefill 포함)" 으로 계산했다. 호출 평균 y3: cpu 6.18, gpu 176.83, npu 20.36 token/s. 장치에 머문 시간 기준 완료 token/s의 run별 중앙값: cpu 5.97, gpu 175.74, npu 20.43 token/s.
10. **Controller가 켜지는 시각은 무엇으로 정해지는가.** Schedule의 구간 길이 (stable 15 s, burst 10 s 의 timer) 로 정해진다 (11절). `controller_active − rate_change` 의 cell별 중앙값: 묶음 1은 10.00–10.92 s다. 묶음 3은 같은 후보 다른 순서 10.03–10.06 s, 순위 없는 탐색 10.22–10.24 s, N_cand 10.00 s, Oracle-first Q1.3 10.90–10.92 s, Oracle-first Q3 13.88 s, Oracle-first Q5 15.81 s, C3 21.91–21.97 s다. Run별 값은 11절 표와 `per_run.csv` 에 있다.
11. **첫 위반이 부하 증가보다 앞선 run의 수.**

   - 유효 run 553개 가운데 115개.
   - Cell별 (bundle 1, 3): B1-q5-Stop-restart 5/5; B1-q5-Adaptive 5/5; B1-q5-BoundGuard 5/5; B3-q5-random 5/5; B3-q5-shuffle 5/5; B3-q5-oracle-direct 5/5; B3-q5-oracle-first 5/5.
   - 전수 측정: 80/320.

## 13. 확인하지 못한 항목, 지시문과 다르게 된 곳

### 확인하지 못한 항목

| 항목 | 까닭 |
|---|---|
| 학습 정의 그대로의 y3 (`decode_tps`) | 모든 `bg_gen` 호출에서 `decode_tps` 가 비어 있다. `LLMEngine.infer()` 가 decode 시간을 주지 않는다. 3.10의 대체 계산 (`n_out / 호출 길이`, prefill 포함) 을 쓰고 "정의 다름" 으로 적었다. 완료 token/s는 영향이 없다 |
| 학습 정의 그대로의 실측 점수 S | y2의 deadline이 다르다 (실험 `slo_ms` 15 ms, 학습 `1000/infps × 3`). Frame 단위 기록이 없어 학습의 deadline으로 `late` 를 다시 셀 수 없다. y3도 정의가 다르다. 정의가 다른 항으로 계산한 값만 냈다 (4절, `oracle.md`) |
| Held-out 분석의 `devices` 기준 배치 구분 | `devices` 는 창에서 쓴 장치의 집합이라 배치를 구분하지 못한다. `accel_set` 으로 구분했다 (7절) |
| Hot-swap 경쟁 구간에서 한 frame이 `done` 과 `xfer_lost` 에 함께 들어갔는지 | Frame 단위 기록이 없다 |
| 공통 구간 판정이 "관측 부족" 인 run 2개 (`B3-q5-random-seed20261208-r1`, `B3-q5-random-seed20261211-r4`) | 구간의 마지막 10 s에 `bg.sync` 동안의 행 공백 (11.4–11.5 s) 이 있다. 규칙대로 "관측 부족" 으로 두었다 |
| Stop-restart의 재시작 시 attach 경로 (손실이 0이 아닌 경우) | 이번 campaign의 Stop-restart run에서 재시작 때 잃은 frame은 1건 (view2, 1개) 뿐이다 |

### 지시문과 다르게 된 곳

1. **종류별 첫 run 관문의 종류 분류 (`run_campaign_jsa.py` `kind_of`).** 주 실험의 `run_id` 에 모두 `shedoff` 가 들어 있다. 그래서 묶음 1의 170 시도가 모두 "Shedding 끔" 으로 분류됐다. 관문은 묶음 1의 첫 run (`B1-q13gpu-Static-…-r0`) 에서만 확인됐다. Method별 (Static, Stop-restart 둘, Adaptive, BoundGuard, 변형 A, B, C) 로는 따로 확인되지 않았다.
   - 뒤에서 지시문의 종류대로 다시 나눠 대조했다. 종류마다 처음 나온 run의 첫 시도는 모두 "유효" 였다. Adaptive만 첫 시도가 "실행 실패" 였고, 이것은 관문에 넣지 않는 판정이다. 그 run의 두 번째 시도는 유효였다. 따라서 바른 분류였어도 관문에 걸린 종류는 없다.
   - Campaign 중에는 실행 script를 고치지 않는다는 규칙에 따라 고치지 않았다.
2. **LLM 완료 token/s의 장치별 값.** 첫 집계에서 분자와 분모의 구간이 달랐다. 고쳐서 다시 냈다 (`changes_after_start.md` 2번).
3. **`export_load.py` 에 `feeder_cfg` 기준을 더한 것은 campaign이 끝난 뒤다** (`changes_after_start.md` 1번). 기존 열은 바꾸지 않았다.
4. **`campaign_plan.json` 의 sha256이 시작 때와 다르다.** 묶음 2 뒤 oracle 비교 run 40개를 규칙대로 덧붙였기 때문이다 (4.6). 앞의 505개는 `campaign_plan_v41_505.json` 과 같다. 515개 뒤에 붙은 40개는 모두 묶음 3의 oracle run이다. 다른 실행 script의 sha256은 `campaign_code_sha256.txt` 와 같다.

### 수로만 적는 것 (실패가 아니다)

- 행 단위 계정 초과 (`acct_row_exceed_n` > 0) 인 유효 run: 41개. Run별 횟수는 `per_run.csv`.
- L3 ("배치와 무관") 을 넘은 run: 10개 (6절). Run을 빼지 않았다.

## 14. 고친 파일과 commit, 건드리지 않은 것의 확인

### Commit (`jsa_impl`, `12b77b4` 위에 새 commit만, push 없음)

| commit | 내용 |
|---|---|
| `bae4117` | JSA I1–I3: phase timestamps, run-level accounting, latest-value shedding |
| `bb46836` | JSA I1: carry run_s on the combo apply_done event |
| `23c2e31` | JSA v3.4 F1–F3, F7 |
| `60e0adf` | JSA v4.1 F8, F9 (revert moves the LLM back; feeder config records) |
| `457136d` | JSA v4.3 F10 (per-call `bg_gen`, `bg_gen_end`). 4단계의 모든 run이 이 commit이다 |

- `12b77b4` 와 `457136d` 사이에 바뀐 파일은 여섯 개다. `adaptive_deploy.py`, `boundguard.py`, `runtime/background_llm.py`, `runtime/bg_entry.py`, `unified_viewer.py`, `view_handlers.py`. 모두 규칙 5번이 허용한 파일이다. `scripts/run_scenario.py` 는 바뀌지 않았다.
- Tracked 파일에 commit되지 않은 변경이 없다 (`git status`).

### 건드리지 않은 것의 확인 (2026-12-09)

- `ubuntu_gpu_fsrr` 는 `12b77b4f…` 그대로다.
- `xgboost_model/artifacts/`, `rankings/`, `schedules/`, `runs/`, `docs/`, `fig/`, `paper/`, `manuscript/`, `model_registry.py`: tracked 변경 없음. 위 경로에 새 untracked 파일도 없다 (`rankings/__pycache__/` 는 ignore 대상이다).
- 최상위 `predictions.csv`: sha256 `5c90bb2d89550f35…`. 이전 점검 때와 같다.
- 기존 `results/performance_*.json` (tracked) 은 바뀌지 않았다. 실험 중에 새 `results/performance_2026120*.json` 이 untracked로 생겼다 (runtime이 쓰는 파일).
- `jsa_rerun/01_rankings_gkf/out/`, `jsa_rerun/05_campaign/schedules/`: campaign 시작 (2026-12-08 09:15 UTC) 뒤에 바뀐 파일이 없다.
- `/home/msyu/PycharmProjects/multimodel-scheduling-mobilint` (repo B) 는 읽기만 했다.
- HF cache는 건드리지 않았다. `HF_HUB_OFFLINE` 은 wrapper만 준다.
- 원고와 그림은 고치지 않았다. 원고와의 대조와 수정은 chat에서 한다.

### 5단계에서 새로 만든 파일 (`jsa_rerun/06_results/`)

- Script: `aggregate_v43.py`, `oracle_final.py`, `order_shuffle.py`, `report_tables.py`, `oof_rank.py`, `train_range.py`, `paper_values.py`, `make_report_v3.py`.
- 결과: `per_run.csv`, `transitions.csv`, `load.csv`, `llm_calls.csv`, `cells.csv`, `cells_check.txt`, `load_checks.json`, `aggregate_meta.json`, `oracle.md`, `oracle_final.json`, `order_shuffle.md`, `oof_rank.csv`, `oof_rank.md`, `train_range.md`, `paper_values.md`, `report_tables.md`.
- 고친 집계 script: `export_load.py` (`changes_after_start.md` 1번). `oracle_summary.py`, `export_phase_times.py`, `judge.py` 는 고치지 않았다.
