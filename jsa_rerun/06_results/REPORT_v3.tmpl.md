# BoundGuard JSA 재실험 v4.3: 마지막 보고 (REPORT_v3)

- 작성: 2026-12-09. 지시문 v4.3 (`04_pilot4/instruction_v4.3.md`, sha256 `37bb8e38…`) 6절의 순서를 따른다.
- 측정: 2026-12-08 09:15 – 2026-12-09 03:11 UTC. Code는 `jsa_impl` `457136d`. 모든 run에서 `HF_HUB_OFFLINE=1`, `FSRR_PHASE_TS=1`, `FSRR_ACCT_CUM=1`, `FSRR_REVERT_BG_SYNC=1` 이다. `FSRR_SHED=1` 은 shedding 켬 run에만 줬다.
- 이 보고의 수는 모두 `06_results/` 의 파일에서 왔다. 판정에는 해석을 붙이지 않는다. 표마다 측정 시기를 적는다. 이 보고의 새 값은 모두 12월 값이다.
- 자세한 표: `per_run.csv`, `transitions.csv`, `load.csv`, `cells.csv`, `llm_calls.csv`, `oracle.md`, `order_shuffle.md`, `oof_rank.md`, `train_range.md`, `paper_values.md`, `report_tables.md`.
- 집계 script와 계산 규칙: `aggregate_v43.py`, `oracle_final.py`, `order_shuffle.py`, `report_tables.py`, `oof_rank.py`, `train_range.py`, `paper_values.py`. 규칙은 각 script 머리말에 값을 보기 전에 적었다. 시작 뒤에 고친 곳은 `05_campaign/changes_after_start.md` 에 있다.
- `cells.csv` 를 `per_run.csv` 에서 다시 계산해 대조했다. 차이는 0개다 (`cells_check.txt`).

## 1. 묶음별 run 수

{{SEC1}}

- 미완료 2개는 모두 §4b 변형 A다 (`B1-q4b-A-…-r2`, `-r4`). 세 번의 시도가 모두 유효가 아니었다. 이유는 위 목록에 있다 (`acct_final` gap이 [0, 3] 밖, 전환별 `xfer_lost` 합과 `acct_final` 의 차이, 의도하지 않은 재시작). 그래서 그 cell의 n은 3이다.
- 정지 조건에는 걸리지 않았다. 미완료는 20개에 닿지 않았다. 한 scenario에서 `load FAILED` 가 연속 2번 나온 적이 없다. 묶음마다 장비 확인과 switch, commit 확인이 통과했다.
- 전수 측정의 판정 재시도는 0번이다. 판정 불가인 run이 없었다.
- 실행 실패는 모두 `n_exec_start` 가 예정과 다른 경우 (의도하지 않은 재시작) 다. 종료 코드는 594 시도 모두 0이다.

## 2. 첫 시도 실패율

{{SEC2}}

## 3. 주 실험의 cell별 결과 (run 전체 기준, 12월)

- 복구 여부는 `v_score_noreset` 의 `t_recover` 로 정한다 (6절). 시간 통계는 cell의 유효 run이 모두 복구했을 때만 낸다. 그 밖에는 "중도절단/해당 없음" 이다.
- Q3, Q5의 Stop-restart는 in-place (재시작 없음) 다.
- 공통 구간 기준의 표는 10절에 따로 있다. 두 기준을 섞지 않는다.

{{SEC3}}

## 4. Oracle 결과와 정답 배치 (전수 측정, 12월)

상세: `oracle.md`. 정답 배치는 규칙으로만 정했다. 묶음 2 직후의 결정 (`oracle/oracle_after_bundle2.json`) 과 최종 결과가 다섯 조건 모두 같다.

| 조건 | 만족 배치 (만족 수/5) | 정답 배치 | 무손실 | 조건 B 1순위 (만족 수/5) | 1순위의 판정 | 만족 배치의 최고 순위 | 실측 S 1위 (요약, 조건 B 순위) |
|---|---|---|---|---|---|---|---|
{{ORACLE_ROWS}}

- 1순위의 판정 (만족 배치가 있는 네 조건): 1순위 만족 {{R1_OK}}개, 1순위 경계 {{R1_B}}개, 1순위 추천 실패 {{R1_F}}개. 1순위가 판정 불가인 조건은 없다.
- 예측 1위와 실측 S 1위 (만족 배치가 있는 조건):

| | 실측 S 1위가 만족 | 실측 S 1위가 만족이 아님 |
|---|---|---|
{{S_TABLE}}

- 조건별 내역 ("만족이 아님" 은 경계, 실패, 판정 불가로 나눠 적는다): {{S_NOT}}. 이 표의 정의는 결과를 보기 전에 정했다. 조건이 다섯 개뿐이므로 비율로 일반화하지 않는다.
- 실측 S의 정의: y1은 학습 정의와 같은 꼴이다. y2는 정의가 다르다. 실험의 `late` deadline은 view의 `slo_ms` (15 ms) 이고, 학습은 `1000/infps × 3` 이다. y3도 정의가 다르다. 모든 호출에서 `decode_tps` 가 비어 있어 `n_out / 호출 길이` (prefill 포함) 로 계산했다. 그래서 학습 정의 그대로의 실측 S는 "확인 못 함" 이다. 위 값은 정의가 다른 항을 쓴 값이다.
- 전수 측정의 판정은 평가용 V (`v_score_noreset`) 로 한다. Controller가 확정에 쓰는 V와는 다른 지표다.

## 5. 비교 대상, shedding, N_cand 민감도 (12월)

### 5.1 같은 후보, 다른 순서 (`order_shuffle.md`)

{{SHUFFLE}}

### 5.2 순위 없는 탐색, 고정 기본 배치, Oracle 비교 run, N_cand, shedding

- 무작위 5개 안에 만족 배치가 하나 이상 들어갈 확률 (offline): Q3 {{P_Q3}}, Q5 {{P_Q5}} (2^N = 16, K = 2).
- 고정 기본 배치 (all-CPU) 는 전수 측정의 `cccc` run이다. Q3, Q5 모두 5/5 미충족이다.
- Run별 값 전체는 아래에 있다.

{{SEC5}}

## 6. 부하의 표

- 판정은 `feeder_cfg` 기준이다 (3.8). Schedule 기준의 값도 함께 적는다.
- 전수 측정의 배치별 도착 비 (같은 조건, 같은 view의 최대 − 최소) 는 `oracle.md` 의 조건별 마지막 줄에 있다. 다섯 조건 모두 0.001 이하다.

{{SEC6}}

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

{{SEC8}}

## 9. 설정값과 관측값

{{SEC9}}

## 10. 공통 구간 지표 (foreground와 LLM을 나란히, 12월)

- 정의: 3.9. t0는 burst의 `rate_change` 다. W는 S4에서 정한 값이다 (`05_campaign/common_window.json`). 구간 안의 판정은 `t_recover_common` 으로 한다.
- 원고의 누적 위반 지표와의 정의 대조: {{CUMDEF}}

{{SEC10}}

## 11. `gkf_*` 의 학습 범위와 controller가 켜지는 시각

상세: `train_range.md` (code 인용 포함), 그리고 run별 값은 `per_run.csv`.

{{TRAIN}}

- Controller가 켜지는 시각: `[T] controller_active` 는 `boundguard.py:1349-1351` (`_maybe_start_qos_trigger`) 한 곳에서만 찍힌다. 그 combo에 trigger policy가 있을 때 run에서 처음 한 번, V를 읽기 전에 찍힌다. `cand_1` 로 넘어가는 시각은 구간 timer (stable 15 s, burst 10 s) 로 정해진다. 곧 schedule의 구간 길이로 정해진다. V의 관측으로 정해지지 않는다.

{{CTRL}}

## 12. 원고에 밝힐 사실 (해석 없음)

{{FACTS}}

## 13. 확인하지 못한 항목, 지시문과 다르게 된 곳

{{UNCONF}}

## 14. 고친 파일과 commit, 건드리지 않은 것의 확인

{{SEC14}}
