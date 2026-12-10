# N2 pilot 보고 (지시문 v5 6절)

- Pilot: 2026-12-09 05:48:20 – 08:10:31 UTC. 걸린 시간 2.37 h (예상 2.54 h).
- `run_id` 90개, 시도 93번. 완료 판정: 완료 90.
- **통과 조건 10개 모두 통과 (`all_pass` = true).** 60 s 기준 a–h 모두 성립. N3는 60 s로 간다.
- **N3 시작: 2026-12-09 08:12:53 UTC.** Run 1241개 (수집 1184, anchor 57). 예상 24.01 h, 예상 종료 2026-12-10T08:13+00:00 UTC.

## 1. 실행 실패한 시도

3번. 모두 v4.3 4.7의 "의도하지 않은 재시작" 규칙 (`n_exec_start` ≠ 1) 이다. 같은 `run_id` 의 다음 시도는 모두 유효였다.

| run_id | 시도 | 이유 |
|---|---|---|
| `jsa2p_npu_N01_f0.5_cccc_L100` | 1 | n_exec_start 3 != planned 1 (unintended restart) |
| `jsa2p_npu_N06_f0.25_nnn_L100` | 1 | n_exec_start 2 != planned 1 (unintended restart) |
| `jsa2p_gpu_N06_f0.25_ggc_L100` | 1 | n_exec_start 2 != planned 1 (unintended restart) |

Log에서 읽은 것: 세 시도 모두 `combination_stable` 의 실행 timer (`run_s` = 16) 가 block 전환보다 먼저 끝났다 ("Execution duration completed, stopping model execution..." 가 `[Executor] Starting schedule: combination_burst` 앞에 있다). 그래서 `combination_burst` 가 hot swap이 아니라 `start_execution` 으로 다시 시작했다. 시도 93번 전체를 보면, burst 전환 앞에 이 줄이 있는 것은 실패한 3번뿐이다. 유효한 90번에는 없다. 런타임 code는 고치지 않는다. 규칙대로 다시 돌렸다. N3의 정지 규칙 (미완료 4 %) 에는 세 번 연속 실패만 들어간다.

## 2. 통과 조건 10개

| # | 내용 | 결과 | 값 |
|---|---|---|---|
| 1 | 100 s `run_id` 모두 3번 안에 유효 | 통과 | bad 0, 배치 불가 0 |
| 2 | Label 상태 값 / 0 확인, 측정 부족 0 | 통과 | bad 0 |
| 3 | 판정 불가는 모두 정지 확인 | 통과 | 판정 불가 0 |
| 4 | f = 0.5 run의 도착 비 ≥ 0.95 | 통과 | bad 0 |
| 5 | `bg_gen` 호출마다 n_out, total_ms | 통과 | 장치별 run 수 npu 10, cpu 12, gpu 9; `decode_tps` 있는 호출 0 |
| 6 | 가속기 LLM: 창 안 호출 ≥ 3, bg_gen 규칙 위반 없음 | 통과 | bad 0 |
| 7 | Feature 일치 (학습 표 대 ranking) | 통과 | 37 feature, 64 배치, max abs diff 0.0, 오류 0 |
| 8 | 학습 smoke (475a208, adapter) | 통과 | rc_cfg, rc_arr 모두 ok. max abs diff y1 1.1e-16, y2 1.1e-16, y3 0.0e+00 |
| 9 | Anchor 3개 y1의 (max − min) / median ≤ 0.05 | 통과 | NPU 0.0182 (y1 93.78, 95.27, 93.56); GPU 0.0046 (y1 224.83, 223.79, 224.55) |
| 10 | 모든 view에 slo_ms_v, deadline_ms_late | 통과 | bad 0; SLO = deadline 모두 True |

항목 8의 smoke는 처음에 `train_groupkfold.main()` 의 출력 줄에서 멈췄다. Pilot 표에서는 group마다 y3_valid 행이 1–2개라 group Spearman이 하나도 정의되지 않아 None이 되고, print 서식이 None을 받지 못했다. `train_v2.py` 의 학습 driver에 None을 NaN으로 바꾸는 in-memory adapter를 넣고 처음부터 다시 돌렸다. 보관본 (`475a208`) 의 code와 숫자는 바꾸지 않았다. Smoke에서는 행이 2개 미만인 group ({'gpu': [['E_Q4', 1.25]], 'npu': [['E_Q5', 1.25]]}) 을 뺐다. Smoke 결과는 더 쓰지 않는다.

## 3. 규칙으로 정한 값

- **R3 창의 끝.** E_100 = 92 (100 s run의 t_wr → 예정 종료 94.30–95.31 s), E_60 = 52 (54.31–55.31 s).
- **R4 창의 시작.** o = 10. median |y2(10) − y2(25)| = 0.00028 ≤ 0.01. 쓴 run 54, 뺀 run 0.
- **R1 rate 수준.** 미달 없음. 수준별 최소 도착 비 (ratio_cfg): f = 0.25 0.9995, f = 0.5 0.9997, f = 1.0 0.9997. 수준을 바꾸지 않았다.
- **R2 배치 사이의 도착 비.** (platform, group, view) 44개 가운데 "배치와 무관" 44개. 최대 spread 0.0006.
- **R5 구간 경계.** 창 안에서 완료 > 도착인 view 17 / 280. 창 시작의 대기 요청 수 최대 300, 창 끝 최대 300.
- **Run 길이.** 60 s. 기준 a–h가 모두 성립했다 (4절).
- **Anchor base.** Pilot anchor는 100 s라 60 s 수집과 길이가 다르다. 그래서 block마다 시작에 base anchor 3개를 두고 그 y1 median을 base로 쓴다 (`design_v2.json` `changes`).
- **R7 run당 시간 (벽시계 평균, s).** 100s_llm 106.8, 60s_llm 67.5, 60s_nollm 62.0, 100s_nollm 102.0.

`design_v2.json` 의 바뀐 곳: window o = 10, E_100 = 92, E_60 = 52; run length 60 s; anchor base: three base anchors at each block start (pilot anchors differ in length).

## 4. 60 s 기준 a–h

비교 집합 54 run, a–e에서 뺀 run 0.

| 기준 | 결과 | 값 |
|---|---|---|
| a SLO 판정 같음 | 성립 | 다른 run 0 |
| b y1 | 성립 | max rel diff 0.0265; ≤ 0.05 비율 1.00 |
| c y2_cfg, y2_arr | 성립 | max abs diff y2_cfg 0.0160, y2_arr 0.0160; ≤ 0.03 비율 1.00, 1.00 |
| d y3 | 성립 | y3_valid run 13, max rel diff 0.0246; 호출 < 3 run 0 |
| e 층별 | 성립 | 5절 표 |
| f 실제 60 s run 30개 | 성립 | bad 0 |
| g 60 s 대 100 s SLO 판정 | 성립 | 다른 점 0, 뺀 점 0, 범위 점 문제 0 |
| h 60 s 대 100 s label | 성립 | 셋 모두 성립한 점 30 / 30 |

## 5. 층별 값

### 기준 e (자른 60 s 대 100 s 전체)

| 층 | run | y1 max rel diff | y1 ≤ 0.05 | y2_cfg max | y2_cfg ≤ 0.03 | y2_arr max | y2_arr ≤ 0.03 | 결과 |
|---|---|---|---|---|---|---|---|---|
| 모두 CPU | 14 | 0.0168 | 1.00 | 0.0035 | 1.00 | 0.0035 | 1.00 | 성립 |
| f = 1.0 | 20 | 0.0265 | 1.00 | 0.0160 | 1.00 | 0.0160 | 1.00 | 성립 |
| LLM이 CPU | 12 | 0.0168 | 1.00 | 0.0042 | 1.00 | 0.0042 | 1.00 | 성립 |
| 범위 점 | 6 | 0.0052 | 1.00 | 0.0007 | 1.00 | 0.0007 | 1.00 | 성립 |

### Label (platform, group, f, 길이별)

Label 창은 o = 10과 그 길이의 E다. 값은 그 층 run의 최소–최대다.

| platform | group | f | 길이 | run | y1 | y2_cfg | y2_arr | y3 (y3_valid) | SLO 만족 / 미충족 / 판정 불가 |
|---|---|---|---|---|---|---|---|---|---|
| npu | E_Q5 | 1.25 | 100 | 1 | 95.659–95.659 | 1.000–1.000 | 1.000–1.000 | 20.87–20.87 (1) | 0 / 1 / 0 |
| npu | E_Q5 | 1.25 | 60 | 1 | 97.190–97.190 | 1.000–1.000 | 1.000–1.000 | 20.82–20.82 (1) | 0 / 1 / 0 |
| npu | N01 | 0.25 | 100 | 4 | 37.488–60.012 | 0.013–0.829 | 0.013–0.829 | 19.36–20.90 (2) | 1 / 3 / 0 |
| npu | N01 | 0.5 | 100 | 4 | 58.280–119.988 | 0.139–1.000 | 0.139–1.000 | 19.11–20.35 (2) | 1 / 3 / 0 |
| npu | N01 | 0.5 | 60 | 4 | 57.452–119.976 | 0.133–1.000 | 0.133–1.000 | 19.22–20.38 (2) | 1 / 3 / 0 |
| npu | N01 | 1.0 | 100 | 7 | 92.256–212.720 | 0.360–1.000 | 0.360–1.000 | 18.91–20.30 (5) | 0 / 7 / 0 |
| npu | N01 | 1.0 | 60 | 4 | 90.857–211.690 | 0.375–1.000 | 0.375–1.000 | 18.97–20.20 (2) | 0 / 4 / 0 |
| npu | N06 | 0.25 | 100 | 4 | 25.537–60.000 | 0.001–1.000 | 0.001–1.000 | — (0) | 1 / 3 / 0 |
| npu | N06 | 0.5 | 100 | 4 | 25.561–119.976 | 0.154–1.000 | 0.155–1.000 | — (0) | 1 / 3 / 0 |
| npu | N06 | 0.5 | 60 | 2 | 25.595–120.071 | 0.167–1.000 | 0.167–1.000 | — (0) | 1 / 1 / 0 |
| npu | N06 | 1.0 | 100 | 4 | 25.500–215.817 | 0.667–1.000 | 0.667–1.000 | — (0) | 0 / 4 / 0 |
| npu | N06 | 1.0 | 60 | 2 | 25.476–215.429 | 0.668–1.000 | 0.668–1.000 | — (0) | 0 / 2 / 0 |
| npu | N10 | 1.0 | 100 | 2 | 88.902–273.646 | 0.751–0.752 | 0.751–0.752 | — (0) | 0 / 2 / 0 |
| npu | N10 | 1.0 | 60 | 2 | 88.857–263.548 | 0.751–0.761 | 0.751–0.755 | — (0) | 0 / 2 / 0 |
| gpu | E_Q4 | 1.25 | 100 | 1 | 272.573–272.573 | 0.763–0.763 | 0.763–0.763 | — (0) | 0 / 1 / 0 |
| gpu | E_Q4 | 1.25 | 60 | 1 | 273.857–273.857 | 0.760–0.760 | 0.760–0.760 | — (0) | 0 / 1 / 0 |
| gpu | N01 | 0.25 | 100 | 4 | 37.744–60.000 | 0.049–0.743 | 0.049–0.743 | 195.83–212.20 (2) | 2 / 2 / 0 |
| gpu | N01 | 0.5 | 100 | 4 | 56.841–120.000 | 0.110–0.730 | 0.110–0.730 | 168.74–215.88 (2) | 2 / 2 / 0 |
| gpu | N01 | 0.5 | 60 | 4 | 56.929–122.857 | 0.113–0.734 | 0.113–0.734 | 169.56–215.44 (2) | 2 / 2 / 0 |
| gpu | N01 | 1.0 | 100 | 7 | 96.768–230.146 | 0.347–0.742 | 0.347–0.742 | 136.92–210.54 (5) | 0 / 7 / 0 |
| gpu | N01 | 1.0 | 60 | 4 | 96.833–230.405 | 0.351–0.734 | 0.351–0.734 | 137.39–208.87 (2) | 0 / 4 / 0 |
| gpu | N06 | 0.25 | 100 | 4 | 25.488–59.988 | 0.004–1.000 | 0.004–1.000 | — (0) | 1 / 3 / 0 |
| gpu | N06 | 0.5 | 100 | 4 | 25.439–120.024 | 0.105–1.000 | 0.105–1.000 | — (0) | 1 / 3 / 0 |
| gpu | N06 | 0.5 | 60 | 2 | 25.262–119.976 | 0.100–1.000 | 0.100–1.000 | — (0) | 1 / 1 / 0 |
| gpu | N06 | 1.0 | 100 | 4 | 25.378–239.305 | 0.516–1.000 | 0.516–1.000 | — (0) | 0 / 4 / 0 |
| gpu | N06 | 1.0 | 60 | 2 | 25.476–238.905 | 0.535–1.000 | 0.535–1.000 | — (0) | 0 / 2 / 0 |
| gpu | N10 | 1.0 | 100 | 2 | 88.854–296.463 | 0.750–0.751 | 0.750–0.751 | — (0) | 0 / 2 / 0 |
| gpu | N10 | 1.0 | 60 | 2 | 88.857–294.690 | 0.748–0.751 | 0.748–0.751 | — (0) | 0 / 2 / 0 |

## 6. Run당 시간

| 길이 | LLM | 시도 | 벽시계 평균 (s) | 최소–최대 (s) |
|---|---|---|---|---|
| 60 s | 없음 | 13 | 62.0 | 60.8–62.7 |
| 60 s | 있음 | 17 | 67.5 | 65.0–73.0 |
| 100 s | 없음 | 31 | 102.0 | 101.0–103.2 |
| 100 s | 있음 | 32 | 106.8 | 104.4–113.8 |

(R7의 평균은 `pilot_analysis.json` 의 값이다. 위 표는 실패한 시도를 포함한 모든 시도다.)

## 7. N3의 run 수와 예상

- Run 1241개: LLM 있음 697, 없음 544 (anchor 포함). npu 604, gpu 637.
- 식: R7: mean wall of 60 s pilot runs (LLM / no LLM) x 1.07 x run_ids. 시도당 LLM 67.5 s, 없음 62.0 s.
- 예상 86430 s = 24.01 h. 예상 종료 2026-12-10T08:13+00:00 UTC (설계 때 60 s 예상 25.18 h).
- 시작 2026-12-09 08:12:53 UTC (`runs/collect_driver.log` 첫 줄).
- 창: o = 10, E_60 = 52. `design_v2.json` sha256은 `design/design_v2.sha256`.

## 8. N0에서 "적는다"로 둔 항목

자세한 내용과 code 위치는 `n0_check.md` 다. 여기에는 결론만 옮긴다.

- **Buffer (4절).** 지시문 3.1의 규칙이 동률이라 정해지지 않았다. 수집 전에 사용자가 정했다. E-group은 조건의 buffer (E_Q1.3 2, E_Q3와 E_Q5 12, E_Q4 300), N-group은 두 platform 모두 12.
- **SLO (5번).** 다섯 조건의 모든 view가 `slo_ms` 15. 7월의 `1000/infps × 3` 과 다르다.
- **`cand_1` 이 burst와 같았던 전수 측정 run (6번).** 25 run, 경로 `fixed`, `cand_1` 구간 74–75행, `skip` 없음.
- **Buffer는 feature 37개에 없다 (8번).** Buffer만 다른 group은 feature가 같다. E-group마다 buffer가 다르다는 사실을 최종 보고의 "원고에 밝힐 사실"에 넣는다.
- **CPU에 놓인 LLM의 y3 (10번).** 경우 3. 평가 기준 2절의 "경우 3일 때"를 따른다.
- **Feeder의 상한 (15번).** Code로 성립하지 않는다. 도착 확인은 경우 가만 쓴다 (`arrival_check_case_b_allowed` = false).
- **`warmup_reset` (11번).** 전수 측정 320 / 320 run에 있다. **CPU child 시작 (14번).** 154번, 모두 ready, 3.003–3.509 s.

## 9. Buffer 2 group의 무손실 여부

Pilot에는 E_Q1.3 run이 0개다 (범위 점은 E_Q5, E_Q4). 그래서 buffer 2의 확인은 N3 표로 한다. Pilot 전체에서 SLO "만족"인데 판정 구간이 무손실이 아닌 run은 0개다 (만족 15개).

## 10. Pilot run별 SLO 판정

적기만 한다. 이 표를 보고 model set, rate 수준, SLO를 바꾸지 않는다. 판정 구간은 (t_wr + E − 10, t_wr + E].

| run_id | platform | set | f | 배치 | 길이 | 역할 | SLO 판정 | 정지 확인 | 판정 구간 무손실 |
|---|---|---|---|---|---|---|---|---|---|
| `jsa2p_npu_anchor_1` | npu | N01 | 1.0 | nnnn | 100 | anchor | 미충족 | — | False |
| `jsa2p_npu_N01_f1.0_cccn_L100` | npu | N01 | 1.0 | cccn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f1.0_nnnn_L060` | npu | N01 | 1.0 | nnnn | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N10_f1.0_nnnn_L060` | npu | N10 | 1.0 | nnnn | 60 | range | 미충족 | — | False |
| `jsa2p_npu_N01_f0.25_cccc_L100` | npu | N01 | 0.25 | cccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f0.5_cccn_L100` | npu | N01 | 0.5 | cccn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N10_f1.0_nnnn_L100` | npu | N10 | 1.0 | nnnn | 100 | range | 미충족 | — | False |
| `jsa2p_npu_N01_f0.5_nnnn_L100` | npu | N01 | 0.5 | nnnn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f1.0_cccc_L100` | npu | N01 | 1.0 | cccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_E_Q5_f1.25_nnnn_L100` | npu | E_Q5 | 1.25 | nnnn | 100 | range | 미충족 | — | False |
| `jsa2p_npu_N01_f0.5_cccn_L060` | npu | N01 | 0.5 | cccn | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N01_f0.25_nnnc_L100` | npu | N01 | 0.25 | nnnc | 100 | pilot | 만족 | — | True |
| `jsa2p_npu_N01_f0.5_nnnc_L100` | npu | N01 | 0.5 | nnnc | 100 | pilot | 만족 | — | True |
| `jsa2p_npu_N06_f0.25_ccn_L100` | npu | N06 | 0.25 | ccn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f0.25_cccn_L100` | npu | N01 | 0.25 | cccn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N06_f0.25_ccc_L100` | npu | N06 | 0.25 | ccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_E_Q5_f1.25_nnnn_L060` | npu | E_Q5 | 1.25 | nnnn | 60 | range | 미충족 | — | False |
| `jsa2p_npu_N01_f0.5_nnnn_L060` | npu | N01 | 0.5 | nnnn | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N01_f0.5_cccc_L060` | npu | N01 | 0.5 | cccc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N06_f1.0_ccc_L060` | npu | N06 | 1.0 | ccc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N10_f1.0_cccc_L060` | npu | N10 | 1.0 | cccc | 60 | range | 미충족 | — | False |
| `jsa2p_npu_N06_f0.5_nnn_L060` | npu | N06 | 0.5 | nnn | 60 | pilot60 | 만족 | — | True |
| `jsa2p_npu_anchor_2` | npu | N01 | 1.0 | nnnn | 100 | anchor | 미충족 | — | False |
| `jsa2p_npu_N01_f1.0_cccn_L060` | npu | N01 | 1.0 | cccn | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N06_f1.0_ccc_L100` | npu | N06 | 1.0 | ccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N06_f1.0_ccn_L100` | npu | N06 | 1.0 | ccn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N06_f0.5_nnn_L100` | npu | N06 | 0.5 | nnn | 100 | pilot | 만족 | — | True |
| `jsa2p_npu_N10_f1.0_cccc_L100` | npu | N10 | 1.0 | cccc | 100 | range | 미충족 | — | False |
| `jsa2p_npu_N01_f1.0_cccc_L060` | npu | N01 | 1.0 | cccc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N01_f0.5_cccc_L100` | npu | N01 | 0.5 | cccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N06_f0.25_nnn_L100` | npu | N06 | 0.25 | nnn | 100 | pilot | 만족 | — | True |
| `jsa2p_npu_N06_f0.25_nnc_L100` | npu | N06 | 0.25 | nnc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f0.5_nnnc_L060` | npu | N01 | 0.5 | nnnc | 60 | pilot60 | 만족 | — | True |
| `jsa2p_npu_N06_f0.5_ccn_L100` | npu | N06 | 0.5 | ccn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N06_f1.0_nnn_L060` | npu | N06 | 1.0 | nnn | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N06_f0.5_ccc_L100` | npu | N06 | 0.5 | ccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N06_f0.5_nnc_L100` | npu | N06 | 0.5 | nnc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f0.25_nnnn_L100` | npu | N01 | 0.25 | nnnn | 100 | pilot | 미충족 | — | True |
| `jsa2p_npu_N06_f1.0_nnn_L100` | npu | N06 | 1.0 | nnn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f1.0_nnnn_L100` | npu | N01 | 1.0 | nnnn | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f1.0_nnnc_L060` | npu | N01 | 1.0 | nnnc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N06_f0.5_ccc_L060` | npu | N06 | 0.5 | ccc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_npu_N06_f1.0_nnc_L100` | npu | N06 | 1.0 | nnc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_N01_f1.0_nnnc_L100` | npu | N01 | 1.0 | nnnc | 100 | pilot | 미충족 | — | False |
| `jsa2p_npu_anchor_3` | npu | N01 | 1.0 | nnnn | 100 | anchor | 미충족 | — | False |
| `jsa2p_gpu_anchor_1` | gpu | N01 | 1.0 | gggg | 100 | anchor | 미충족 | — | False |
| `jsa2p_gpu_N01_f1.0_cccg_L100` | gpu | N01 | 1.0 | cccg | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N01_f1.0_gggg_L060` | gpu | N01 | 1.0 | gggg | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N10_f1.0_gggg_L060` | gpu | N10 | 1.0 | gggg | 60 | range | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.25_cccc_L100` | gpu | N01 | 0.25 | cccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.5_cccg_L100` | gpu | N01 | 0.5 | cccg | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N10_f1.0_gggg_L100` | gpu | N10 | 1.0 | gggg | 100 | range | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.5_gggg_L100` | gpu | N01 | 0.5 | gggg | 100 | pilot | 만족 | — | True |
| `jsa2p_gpu_N01_f1.0_cccc_L100` | gpu | N01 | 1.0 | cccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_E_Q4_f1.25_gggg_L100` | gpu | E_Q4 | 1.25 | gggg | 100 | range | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.5_cccg_L060` | gpu | N01 | 0.5 | cccg | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.25_gggc_L100` | gpu | N01 | 0.25 | gggc | 100 | pilot | 만족 | — | True |
| `jsa2p_gpu_N01_f0.5_gggc_L100` | gpu | N01 | 0.5 | gggc | 100 | pilot | 만족 | — | True |
| `jsa2p_gpu_N06_f0.25_ccg_L100` | gpu | N06 | 0.25 | ccg | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.25_cccg_L100` | gpu | N01 | 0.25 | cccg | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N06_f0.25_ccc_L100` | gpu | N06 | 0.25 | ccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_E_Q4_f1.25_gggg_L060` | gpu | E_Q4 | 1.25 | gggg | 60 | range | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.5_gggg_L060` | gpu | N01 | 0.5 | gggg | 60 | pilot60 | 만족 | — | True |
| `jsa2p_gpu_N01_f0.5_cccc_L060` | gpu | N01 | 0.5 | cccc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N06_f1.0_ccc_L060` | gpu | N06 | 1.0 | ccc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N10_f1.0_cccc_L060` | gpu | N10 | 1.0 | cccc | 60 | range | 미충족 | — | False |
| `jsa2p_gpu_N06_f0.5_ggg_L060` | gpu | N06 | 0.5 | ggg | 60 | pilot60 | 만족 | — | True |
| `jsa2p_gpu_anchor_2` | gpu | N01 | 1.0 | gggg | 100 | anchor | 미충족 | — | False |
| `jsa2p_gpu_N01_f1.0_cccg_L060` | gpu | N01 | 1.0 | cccg | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N06_f1.0_ccc_L100` | gpu | N06 | 1.0 | ccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N06_f1.0_ccg_L100` | gpu | N06 | 1.0 | ccg | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N06_f0.5_ggg_L100` | gpu | N06 | 0.5 | ggg | 100 | pilot | 만족 | — | True |
| `jsa2p_gpu_N10_f1.0_cccc_L100` | gpu | N10 | 1.0 | cccc | 100 | range | 미충족 | — | False |
| `jsa2p_gpu_N01_f1.0_cccc_L060` | gpu | N01 | 1.0 | cccc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.5_cccc_L100` | gpu | N01 | 0.5 | cccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N06_f0.25_ggg_L100` | gpu | N06 | 0.25 | ggg | 100 | pilot | 만족 | — | True |
| `jsa2p_gpu_N06_f0.25_ggc_L100` | gpu | N06 | 0.25 | ggc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.5_gggc_L060` | gpu | N01 | 0.5 | gggc | 60 | pilot60 | 만족 | — | True |
| `jsa2p_gpu_N06_f0.5_ccg_L100` | gpu | N06 | 0.5 | ccg | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N06_f1.0_ggg_L060` | gpu | N06 | 1.0 | ggg | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N06_f0.5_ccc_L100` | gpu | N06 | 0.5 | ccc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N06_f0.5_ggc_L100` | gpu | N06 | 0.5 | ggc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N01_f0.25_gggg_L100` | gpu | N01 | 0.25 | gggg | 100 | pilot | 만족 | — | True |
| `jsa2p_gpu_N06_f1.0_ggg_L100` | gpu | N06 | 1.0 | ggg | 100 | pilot | 미충족 | — | True |
| `jsa2p_gpu_N01_f1.0_gggg_L100` | gpu | N01 | 1.0 | gggg | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N01_f1.0_gggc_L060` | gpu | N01 | 1.0 | gggc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N06_f0.5_ccc_L060` | gpu | N06 | 0.5 | ccc | 60 | pilot60 | 미충족 | — | False |
| `jsa2p_gpu_N06_f1.0_ggc_L100` | gpu | N06 | 1.0 | ggc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_N01_f1.0_gggc_L100` | gpu | N01 | 1.0 | gggc | 100 | pilot | 미충족 | — | False |
| `jsa2p_gpu_anchor_3` | gpu | N01 | 1.0 | gggg | 100 | anchor | 미충족 | — | False |

