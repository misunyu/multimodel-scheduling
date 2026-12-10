# BoundGuard JSA: 새 predictor의 수집·학습·평가 지시문 v5 (2026-12-09)

**이 문서의 지위**

- v4를 대체한다. v1–v4는 쓰지 않는다. 바뀐 곳은 14절에 있다.
- **v3부터는 campaign (v4.3) 의 결과가 나온 뒤에 고친 판이다.** `REPORT_v3.md`, `oracle.md`, `paper_values.md`, `per_run.csv` 를 보고 고쳤다. Campaign에서 읽어 쓴 것은 기록의 유무 (`decode_tps`), 설정값 (`slo_ms`), run당 시간, 재시도 비율이다. 전수 측정의 SLO 판정은 설계 값의 근거로 쓰지 않았다. v4는 v3와 평가 기준 (v5) 에 대한 외부 검토 (한 번) 를 받아 고쳤다. 새 predictor의 data는 아직 없다. v5도 v4와 평가 기준 (v6) 에 대한 외부 검토 (한 번) 를 받아 고쳤다. 장비 run은 바뀌지 않았다.
- v4.3 campaign 뒤에 하는 일이다. v4.3 (`BoundGuard_ClaudeCode_지시문_20261208_v4.3_통합.md`) 을 대체하지 않는다. 계측과 판정의 정의는 v4.3의 것을 그대로 쓴다 (3절, 5절 4.2, 5절 4.7, 6절).
- 함께 받는 파일이 하나 있다. `BoundGuard_새predictor_평가기준_20261209_v7.md` 다. **무엇을 재고 어떻게 세는지는 그 문서가 정한다.** 이 지시문은 어떻게 실행하는지를 정한다. 둘이 다르면 평가 기준 v7을 따르고, 다른 곳을 보고에 적는다.
- 평가 기준 문서는 고치지 않는다. 이전 판 (v3–v6) 도 지우지 않는다.

| 단계 | 내용 | 장비 측정 | 예상 소요시간 |
|---|---|---|---|
| N0 | 시작 조건, 읽기 전용 확인, 평가 기준 v7 저장 | 없음 | |
| N1 | 설계 고정 (group, rate, 배치, 순서, schedule, 표본 group) | 없음 | |
| N2 | 수집 pilot (100 s run 60개, 60 s run 30개) | 있음 | 약 2.5 h |
| 보고 | `PILOT_REPORT.md` | | |
| N3 | 재수집 (약 1,230 run) | 있음. N2가 모두 통과하면 바로 시작 | Run이 60 s면 약 25 h, 100 s면 약 40 h |
| N4 | Label, 학습 표, 학습, 모든 후보의 예측 | 없음 | 1–2 h |
| N5 | 평가 | 없음 | 1–2 h |
| N6 | 재확인 run | 있음 | 4 × (다시 재는 배치 수) × run 길이. 약 6–11 h |
| N7 | 추가 run (최대 25 run) | 있음 | 약 0.8 h |
| N8 | 보고 `REPORT_predictor_v2.md` | | |

**N2의 통과 조건이 모두 통과하면 보고를 쓰고 N3을 바로 시작한다. 하나라도 실패하면 보고를 쓰고 멈춘다. N3이 끝나면 N4–N8을 이어서 한다. 승인을 다시 받지 않는다.**

**규모를 줄인 까닭.** v1은 시간 때문에 규모를 줄이지 않는다고 했다. v1의 장비 측정은 약 95–135 h였다. 너무 길어서 v2에서 셋을 줄였다. Rate 수준 (새 set은 다섯에서 셋, 실험 조건의 set은 넷에서 둘). 가장 큰 model set (vision 4개와 LLM). 재확인 run의 범위. Run의 길이는 pilot의 기준을 통과할 때만 줄인다. 줄이지 않은 것은 group 안의 모든 배치를 재는 것, pilot, 배치별 label과 SLO 판정의 규칙이다. 이 문서가 정한 것 밖에서는 더 줄이지 않는다. v3에서는 규모를 바꾸지 않았다. 새 set의 rate 수준의 값만 옮겼다 (3.1, 14절).

**예상 소요시간.** 오래 걸리는 단계 (N2, N3, N6, N7) 를 시작하기 전에 run 수, 예상 소요시간, 예상 종료 시각을 먼저 적는다 (2절 8번). 장비 측정의 합은 약 34–54 h로 본다. Campaign의 실제 시간으로 계산한 값이다 (2절 8번).

## 0. 답하려는 물음

"실험 runtime에서 새로 모은 data로, 같은 방법으로 학습한 predictor도, SLO를 만족하는 배치가 있는데 다른 배치를 1순위로 추천하는가."

- 세는 것은 넷이다. 예측 오차, 순위 오차, 배치 추천 실패, 점수 최대화의 한계 (평가 기준 1절).
- 결과가 어느 쪽으로 나와도 같은 표로 보고한다 (평가 기준 11절).
- 이 predictor를 "새 predictor"라고 부른다. "정확한 predictor"라고 부르지 않는다.

## 1. 전제가 되는 결정

아래는 정해진 것이다. 구현 중에 바꾸지 않는다. 다르게 해야 할 이유가 보이면 멈추고 보고한다.

| 항목 | 결정 |
|---|---|
| 시작 조건 | v4.3의 4단계와 5단계가 끝났다 (`jsa_rerun/REPORT_v3.md` 가 있다). 끝나지 않았으면 시작하지 않는다. Campaign을 늦추지 않는다 |
| Code | Campaign을 돌린 commit 그대로다. **Runtime code를 하나도 고치지 않는다.** 필요한 기록이 나오지 않으면 고치지 않고 멈춰서 보고한다 |
| Runtime | Repo A다. Repo B의 runner (`collect_run.py`), 수집 schedule, `schedule_executor_main.py` 는 쓰지 않는다. Repo B는 읽기만 한다 |
| 실행 경로 | 전수 측정과 같다. Adaptive 경로, mode 1, trigger 없음, `--stop-after cand_1`. Wrapper도 같다 (`05_campaign/run_scenario_jsa.py`) |
| Run의 구조 | 구조 F (3.2). 처음부터 대상 배치와 대상 rate로 돈다. 전환이 없다 |
| Run의 길이 | 100 s가 기본이다. 6절의 기준을 모두 통과할 때만 60 s로 줄인다. 통과하지 못하면 100 s를 유지한다 |
| 학습 방법 | 그대로 둔다. Script (`train_groupkfold.py`, commit `475a208`), feature 37개, hyperparameter (grid 4개, seed 42, 300 round), CV group `(models, rate_factor)`, 정규화, 점수 식 (S = y1 + β·y3 − α·y2, α=0.3, β=1.0) |
| `gkf_*` | 고치지 않는다. 다시 만들지 않는다. 비교에만 쓴다 |
| 전수 측정의 320 run | 학습, 조정, 설계의 선택에 쓰지 않는다. 평가 (N5) 에만 쓴다. 이 지시문의 설계 값은 아래 규칙으로만 정한다. 전수 측정의 결과를 보고 바꾸지 않는다 |
| 다섯 실험 조건 | Q1.3 GPU, Q1.3 NPU, Q3, Q5, Q4다. 이 조건의 group (그 model set과 그 rate) 은 수집하지 않고 학습에 넣지 않는다. 같은 model set의 0.75배와 1.25배 rate는 넣는다 (3.1) |
| 입력 rate | 설정 rate (`infps`) 다. `gkf_*` 와 같다 |
| y3의 정의 | 호출별 출력 token 수 / 호출 길이 (prefill 포함) 다. 전수 측정의 y3와 같은 식이다. Campaign의 모든 `bg_gen` 호출에서 `decode_tps` 가 비어 있었다 (`REPORT_v3.md` 13절). Runtime을 고치지 않으므로 7월 정의로는 잴 수 없다 |
| SLO | 모든 vision view에 `slo_ms` 15다. 다섯 조건과 같다 (N0에서 확인한다) |
| Model 셋 | `gkf_*` (기존), `rc_cfg` (재수집·설정 기준), `rc_arr` (재수집·도착 기준). 새 predictor는 `rc_arr` 다 |
| 순위를 매기는 배치 | 실행 전의 모든 후보 배치다. 측정에 실패한 배치도 넣는다 (평가 기준 7절) |
| 재확인 | 최초 실패 group의 배치를 4회 더 잰다. 설계 때 미리 뽑은 group 30개의 1순위도 4회 더 잰다 (10절). 최초 성공 group을 따로 더 재지 않는다 |
| 자동 시작 | N2가 모두 통과하면 N3을 바로 시작한다 |
| 7월과 12월 | 두 시기의 data를 한 표, 한 통계로 합치지 않는다 |
| Feeder | 고치지 않는다. 새 set의 rate 수준 가운데 부하 미달인 것은 뺀다 (6절) |
| 불리한 결과 | 그대로 적는다. 오차가 크게 나와도 feature, hyperparameter, split, 수준을 바꾸지 않는다 |

## 2. 공통 규칙

v4.3 2절의 규칙을 그대로 따른다. 아래만 다르다.

1. **Runtime 파일을 고치지 않는다** (v4.3 규칙 4의 목록도 이번에는 고치지 않는다). 새 script만 쓴다.
2. 새 script와 산출물은 `jsa_rerun/07_predictor_v2/` 아래에만 둔다. Run tag는 pilot이 `jsa2p`, 수집이 `jsa2`, 재확인 run이 `jsa2c`, 추가 run이 `jsa2x` 다.
3. v4.3 규칙 11 가운데 "predictor를 다시 학습하지 않는다"는 `gkf_*` 에 대한 것이다. `rc_cfg` 와 `rc_arr` 의 학습은 이 지시문이 시킨다. Ranking과 본실험 schedule은 다시 만들지 않는다. 새 ranking은 새 directory에만 쓴다.
4. `xgboost_model/artifacts/`, `jsa_rerun/01_rankings_gkf/out/`, `jsa_rerun/05_campaign/`, `jsa_rerun/06_results/` 의 기존 파일을 고치거나 지우지 않는다.
5. 측정 run이 도는 동안 같은 장비에서 다른 무거운 일을 돌리지 않는다. 학습과 집계는 측정이 없을 때 한다.
6. 규칙, 기준값, seed는 계산하기 전에 script 머리말과 `design/design.json` 에 적는다. 결과를 보고 바꾸지 않는다.
7. 숫자는 파일이나 명령 출력에서 읽은 값만 쓴다. 확인하지 못한 것은 "확인 못 함"이라고 쓰고 이유를 적는다.
8. 오래 걸리는 단계 (N2, N3, N6, N7) 를 시작하기 전에 run 수와 예상 소요시간, 예상 종료 시각을 출력하고 그 단계의 보고 파일 첫머리에 적는다. 예상은 (시도 수) × (시도당 벽시계 시간) 으로 계산한다. Pilot 전에는 campaign의 값을 쓴다. 100 s run의 시도 하나는 LLM이 없으면 103 s, 있으면 113 s다 (전수 측정의 중앙값). 60 s run은 거기서 40 s를 뺀다. 시도 수는 `run_id` 수의 1.07배로 본다 (전수 측정은 342 / 320). Pilot 뒤에는 pilot의 값을 쓴다. 단계가 끝나면 실제 걸린 시간을 옆에 적는다.
9. Run의 출력 root는 `jsa_rerun/07_predictor_v2/` 아래로 준다. Wrapper가 root를 바꾸는 인자를 받지 않으면 wrapper를 `07_predictor_v2/` 에 복사해 root만 바꾼다. 복사본과 원본의 diff를 남긴다. `05_campaign/` 의 원본은 고치지 않는다.

## 3. 정의

### 3.1 Workload group

**Model.**

- Vision pool (순서 고정): `yolo11n`, `yolo11s`, `yolo11m`, `yolo11l`, `yolo11x`, `resnet50`, `mobilenet_v2`.
- Background LLM: 다섯 실험 조건에 나온 LLM model만 쓴다 (N0에서 확인한다). Background 설정은 그 platform에서 LLM이 있는 조건의 주 실험 설정을 그대로 쓴다. 그 platform에 그런 조건이 없으면 다른 platform 조건의 설정을 쓰고 그 사실을 적는다.
- Buffer: 그 platform의 실험 조건들이 쓰는 값이다. 조건마다 다르면 가장 많이 쓰인 값을 쓰고 적는다.
- **SLO.** 다섯 조건의 schedule은 모든 vision view에 `slo_ms` 15를 쓴다 (`06_results/oracle.md`). N-group도 모든 vision view에 15를 쓴다. E-group은 그 조건의 값을 그대로 쓴다. N0에서 schedule을 읽어 확인한다 (4절 5번). 15가 아닌 view가 있으면 멈춘다.
- Vision view는 4개 이하다 (`view1`–`view4`). LLM은 background로만 돈다.

**E-group (실험 조건의 model set, 다른 rate).**

- 다섯 조건 c마다 만든다. Model set M_c, platform, view별 조건 B rate의 vector b_c는 N0에서 주 실험 schedule로 읽는다.
- Rate vector는 f × b_c다. **f ∈ {0.75, 1.25}.** 평가 rate (1.0) 의 아래와 위다.
- f = 1.0은 실험 조건 자체다. 수집하지 않는다.

**N-group (새 model set).**

- 두 platform에 같은 set 14개를 쓴다. 다음 규칙으로 뽑는다.

```
pool = [yolo11n, yolo11s, yolo11m, yolo11l, yolo11x, resnet50, mobilenet_v2]
rng  = random.Random(20261209)
plan = [(3, LLM 있음)] × 5 + [(3, LLM 없음)] × 4 + [(4, LLM 없음)] × 3 + [(2, LLM 있음)] × 2
plan의 항목마다 차례로:
    s = rng.sample(pool, k) 를 pool 순서로 정렬한 것
    (s, LLM 여부) 가 이미 뽑은 set이나 다섯 조건의 model set과 같으면 다시 뽑는다
```

- View 순서는 pool 순서다. 첫 model이 `view1` 이다.
- Rate vector는 모든 vision view에 같은 값 f × r_ref다. **f ∈ {0.25, 0.5, 1.0}.**
- r_ref는 다섯 조건의 조건 B rate (모든 view) 의 중앙값이다. Campaign의 값 (45 fps가 6개, 80 fps가 6개, 90 fps가 4개) 이면 80 fps다. 그러면 수준은 20, 40, 80 fps다. N0에서 계산해 적는다. 80이 아니면 그 값을 쓰고 적는다.
- 수준을 옮긴 까닭은 평가 기준 3절에 있다. v2의 가장 높은 수준 (120 fps) 은 본실험의 어느 조건보다 높았다.

**공통.**

- Schedule이 정수 rate만 받으면 반올림한다. 실제로 쓴 값을 `design.json` 에 적는다.
- 배치는 set의 model마다 CPU나 가속기다. 2^n개를 모두 수집한다. 열거 순서는 전수 측정과 같다.
- Model set과 rate vector가 다른 group과 같은 group은 하나만 둔다. 다섯 조건과 같아진 group은 뺀다.
- 이름: workload id는 E-group이 `E_<조건>` (예: `E_Q3`), N-group이 뽑힌 순서대로 `N01`–`N14` 다. `N01`–`N05` 는 vision 3개와 LLM, `N06`–`N09` 는 vision 3개, `N10`–`N12` 는 vision 4개, `N13`–`N14` 는 vision 2개와 LLM이다. `rate_factor` 는 f다.
- **평가 group**은 (platform, workload id, f) 하나다. Rate vector 하나에 해당한다. 순위와 SLO의 지표는 평가 group 단위로 낸다.
- **CV fold**는 학습 script가 `(models, rate_factor)` 로 나눈다. 평가 group 둘이 한 CV group에 들어갈 수 있다 (model set과 f가 같은 두 E-group). 그러면 둘이 함께 held-out이 된다. 그대로 둔다. 그런 경우의 목록을 적는다.
- **평가 범위.** LLM이 있는 workload는 vision 3개까지다. LLM이 없는 workload는 vision 4개까지다. 보고에 적는다.

**예상 규모.** 다섯 조건의 배치 수가 8, 8, 16, 16, 16이면 E-group은 128 run이다. N-group은 f 하나에 배치가 176개이므로 platform마다 528 run이다. 합은 1,184 run, 평가 group은 94개다. Anchor (약 47 run) 를 더하면 약 1,230 run이다. 실제 수는 N1에서 센다.

### 3.2 Run의 구조 (구조 F) 와 길이

- Schedule 형식과 실행 경로는 전수 측정과 같다. Block은 `combination_stable`, `combination_burst`, `cand_1` 이다.
- **세 block의 배치가 모두 대상 배치다. Rate는 세 block 모두 대상 rate다.** 전환도 rate 변화도 없다.
- 길이는 둘 가운데 하나다.

| 길이 | Block (stable, burst, `cand_1`) |
|---|---|
| 100 s | 15, 10, 75 s (전수 측정과 같다) |
| 60 s | 15, 10, 35 s |

- 빈 상태에서 시작한다. 전수 측정은 burst 배치에서 넘어온 상태로 잰다. 이 차이를 보고에 적는다 (평가 기준 6절).
- 전수 측정에서 `cand_1` 이 burst 배치와 같았던 run과 같은 경우다. 그 run이 어떻게 처리됐는지는 N0에서 읽어 적는다.
- Run 하나가 (평가 group, 배치) 하나다.

### 3.3 Label 창, label, SLO 판정

정의는 평가 기준 v7의 2절과 6절이다. 여기에는 실행에 필요한 것만 적는다.

- **창.** [t_wr + o, t_wr + E] 다. t_wr은 `warmup_reset` 의 monotonic 시각이다. o와 E는 N2에서 6절의 규칙으로 정한다. 모든 run에 같은 값을 쓴다. 첫 행이나 마지막 행을 기준으로 쓰지 않는다.
- **경계 값.** 창의 시작과 끝에서 view마다 A (행 있음), B (완료 없음 확인), C (복원 불가) 로 정한다.
- **Label과 상태.** y1, y2 (`rc_cfg` 정의와 `rc_arr` 정의), y3. Label마다 상태를 적는다. 값, 0 확인, 측정 부족. `rc_arr` 의 y2와 정지 확인에는 구간별 도착 확인이 필요하다.
- **도착 확인.** Label 창과 판정 구간 (창의 마지막 10 s) 각각에서, view마다 평가 기준 2절의 규칙으로 한다. 가 (구간 안의 행에서 직접 확인) 가 기본이다. 나 (감싸는 기록으로 확인) 는 N0의 15번에서 feeder의 상한이 입증된 경우에만 쓴다. Run 전체의 도착 수로 대신하지 않는다. 경우와 A, L의 값을 적는다. 도착 미확인인 view는 정지로 보지 않고 "측정 부족"으로 둔다.
- **y3.** 창 안에 끝난 `bg_gen` 호출마다 출력 token 수 / 호출 길이를 내고 평균한다 (prefill 포함. v4.3 3.10의 "정의 다름 (prefill 포함)"과 같은 식이다). 열은 `y3_valid`, `y3_measured`, `llm_done_tps`, `llm_calls`, `decode_tps_n` 이다. 7월 정의 (`decode_tps`) 의 값과 한 열에 섞지 않는다.
- **CPU에 놓인 LLM의 y3.** N0의 10번에서 읽은 규칙을 쓴다 (평가 기준 2절). 새 규칙을 만들지 않는다. 실측 S는 둘을 낸다. 학습 규칙의 S와 측정값 기준의 S다. 분석에는 학습 규칙의 S를 쓴다. 평가 기준 2절의 경우 3이면, 실측 S 1위가 정해지지 않는 group을 "판정 불가 (y3의 target 없음)"로 두고 측정값 기준의 결과를 보조로 낸다.
- **SLO 판정.** 주 판정은 v4.3 5절 4.2의 run 판정이다. 판정 구간은 창의 마지막 10 s다. 판정 불가인 run에는 정지 확인 열을 낸다.
- **SLO와 deadline.** Run마다, vision view마다 평가용 V가 쓴 SLO 값과 `late_cum` 이 쓴 deadline 값을 저장한다.
- **대기 요청 수.** 창의 시작과 끝의 `qlen` + `retired_pending` 을 view마다 적는다 (경계가 A일 때).
- **`load_short`.** 창 안의 도착 비가 0.95 미만인 view가 있는 run에 붙인다. 빼지 않는다.

### 3.4 완료 판정과 재시도

v4.3 5절 4.7을 쓰되 아래를 바꾼다. 멈춘 배치가 빠지지 않게 하려는 것이다.

| 판정 | 조건 |
|---|---|
| 유효 | Process가 예정 관측 종료 시각까지 돌았다 (wrapper가 적은 종료 시각으로 본다. `metrics.csv` 행의 시각으로 보지 않는다). `warmup_reset` 과 그 경로의 필수 event가 있다. `[ACCT_FINAL]` 이 있다. `run_manifest.json` 과 `run_env.json` 이 있다. `n_exec_start` 가 1이다. v4.3 4.7의 추가 규칙 (load 실패, `bg_gen` 규칙, 계정 차이) 에 걸리지 않는다 |
| 계측 실패 | 예정된 끝까지 돌았지만 위의 기록이 빠졌다 |
| 실행 실패 | 예정된 끝 전에 process가 끝났다. 또는 v4.3 4.7의 실행 실패다 |

- **"마지막 행이 예정 끝 − 2 s 이후"라는 조건은 쓰지 않는다.** 완료가 없는 tick에는 행이 쓰이지 않는다. 행이 모자란 run은 유효로 두고, label의 상태와 SLO 판정에서 다룬다 (3.3).
- 행이 2 s 넘게 빈 곳의 앞뒤에서 어느 vision view의 `done_cum` 이 늘었으면 `gap_with_done` 을 붙인다. 다시 돌리지 않는다. 수를 적는다.
- Run의 종류는 셋이다. "수집 (LLM 있음)", "수집 (LLM 없음)", "anchor". 종류별 첫 run 관문을 쓴다. 재확인 run은 수집과 같은 종류로 본다. 종류는 `design.json` 의 `kind` 필드로 정한다. `run_id` 의 문자열로 나누지 않는다. Campaign에서는 문자열로 나눠 주 실험이 한 종류로 묶였다 (`REPORT_v3.md` 13절).
- 의도하지 않은 재시작 (`n_exec_start` 가 1이 아님) 은 전수 측정의 첫 시도 320개 가운데 21개에서 나왔다. 실행 실패로 보고 같은 `run_id` 로 다시 돌린다. 원인을 고치려고 code를 바꾸지 않는다.
- 한 `run_id` 의 시도는 3회까지다.
- **배치 불가.** 세 번 모두 model load 실패로 끝난 `run_id` 는 "배치 불가"로 적는다. 이유 (log의 줄) 를 남긴다. **미완료**는 세 번 모두 다른 이유로 실패한 것이다. 둘을 따로 센다. 둘 다 후보 배치에서 빼지 않는다.
- 실패한 directory는 지우지 않는다.

### 3.5 미리 뽑는 group 30개

- 평가 기준 9.2의 표본이다. N1에서 뽑는다.
- Platform마다 그 platform의 평가 group 전체에서 15개를 뽑는다. `random.Random(20261211).sample` 을 쓴다. Group의 순서는 `design.json` 의 순서다.
- 뽑은 목록을 `design.json` 에 적는다. 그 뒤로 바꾸지 않는다. N2에서 rate 수준이 빠져 group이 없어지면, 그 group은 표본에서 빠진 것으로 적고 다른 group으로 채우지 않는다.

## 4. N0: 시작 조건과 읽기 전용 확인

장비를 쓰지 않는다. 결과는 `jsa_rerun/07_predictor_v2/n0_check.md` 에 적는다.

| 번호 | 확인할 것 | 실패하면 |
|---|---|---|
| 1 | `REPORT_v3.md` 가 있다. Campaign process가 없다. `campaign_state.jsonl` 에서 묶음 3까지 끝났다 | 멈춘다 |
| 2 | HEAD가 campaign의 commit `457136d` 다 (campaign의 `run_env.json` 과 대조한다). Tracked 파일에 commit되지 않은 변경이 없다. Untracked 파일은 목록만 적는다. Campaign이 untracked 결과 파일 (`results/performance_*.json` 등) 을 남겼다 | HEAD가 다르거나 tracked 변경이 있으면 멈춘다 |
| 3 | 평가 기준 v7을 `07_predictor_v2/` 에 그대로 저장한다. sha256과 저장 시각을 적는다. `06_results/oracle.md` 는 이미 있다 (평가 기준은 v5부터 그 결과가 나온 뒤에 쓴 판이다). 그 사실을 적는다. 이전 판은 그대로 둔다 | 멈춘다 |
| 4 | 다섯 조건의 표를 만든다 (`design/conditions.json`). Scenario, platform, model set (view 순서), 조건 B의 view별 rate, stable rate, buffer, background 설정, 배치 수 | 멈춘다 |
| 5 | **SLO.** 다섯 조건의 schedule에서 view별 `slo_ms` 를 읽는다. 모두 15인가. 평가용 V가 쓰는 SLO와 `late_cum` 의 deadline이 그 값인가 (식과 code 위치). 7월의 `1000/infps × 3` 과 다른 점을 적는다 | 15가 아닌 view가 있으면 멈춘다. 나머지는 적는다 |
| 6 | 전수 측정에서 `cand_1` 이 burst 배치와 같았던 run (예: `B2-q3-exh-gggg`, `B2-q5-exh-nnnn`, `B2-q4-exh-gggg`). `per_run.csv` 에서 이 run은 모두 유효고 경로가 `fixed` 다. 한 run의 log에서 `cand_1` 구간의 행 수, `skip` 과 `apply_*` event의 유무를 읽어 적는다 | 적기만 한다. 구조 F가 되는지는 N2가 정한다 |
| 7 | 전수 측정 schedule을 만든 script로 임의의 (model set, rate, 배치, 길이) 의 schedule을 만들 수 있는가 | 못 만들면 `07_predictor_v2/` 에 생성 script를 새로 쓴다. 전수 측정 schedule 하나를 다시 만들어 기존 파일과 block이 같은지 대조한다 |
| 8 | `01_rankings_gkf` 를 만든 code에서 (model set, 장치, rate) 로 feature 37개를 만드는 함수. LLM을 어떻게 표현하는가 | 멈춘다 |
| 9 | 배포 code (ranking을 만드는 code) 가 실행 전에 후보에서 빼는 배치의 규칙 | 적는다. 그 규칙만 후보에서 뺀다 |
| 10 | 학습 code (`475a208`) 가 읽는 입력의 형식. A2 점검 (P6) 에서 scratch로 다시 학습한 방법. Fold model 파일. Group이 어느 fold에서 빠졌는지 되찾는 방법. **CPU에 놓인 LLM의 y3 (평가 기준 2절).** 셋을 code 위치와 함께 적는다. 7월 학습 표가 `y3_valid` 가 거짓인 행의 y3를 어떻게 두었는가 (값, 빈칸). 학습 code가 그 행을 y3 학습에서 빼는가. Ranking code가 LLM이 CPU인 후보의 y3 항과 정규화를 어떻게 계산하는가. 그리고 평가 기준 2절의 세 경우 가운데 어느 것인지 정해 적는다 | 읽지 못하거나 경우를 정하지 못하면 멈춘다. 경우 3이라는 것만으로는 멈추지 않는다 (평가 기준 2절의 "경우 3일 때"를 따른다) |
| 11 | 전수 측정의 run에 `warmup_reset` 이 찍혔는가. Wrapper가 쓰는 "예정 관측 종료 시각"의 정의. `[ACCT_FINAL]` 줄의 view별 값의 형식 | `warmup_reset` 이 없으면 멈춘다 |
| 12 | `bg_gen` 줄의 형식. 출력 token 수와 호출 길이 (또는 시작과 끝의 시각) 의 필드 이름. `06_results/` 의 집계 script가 "정의 다름 (prefill 포함)"의 y3를 계산한 식 (같은 식을 쓴다). `decode_tps` 는 campaign의 모든 호출에서 비어 있다 | 두 값이 없으면 멈춘다 |
| 13 | Background로 돌릴 수 있는 LLM model. Feeder가 받는 rate의 형식 (정수, 실수) 과 `n_copies` 가 정해지는 식 | 적는다 |
| 14 | 첫 block부터 LLM을 CPU에 두는 schedule을 runtime이 받는가. Campaign에는 그런 run이 없다 (LLM의 첫 load는 모두 가속기다. `REPORT_v3.md` 9절). Schedule 형식과 background LLM을 시작하는 code에서 읽는다 | 받지 못하면 멈추고 보고한다. 받는 것으로 보이면 N2가 확인한다 |
| 15 | **Feeder의 상한 (평가 기준 2절의 도착 확인).** 현재 commit의 feeder code에서 읽는다. 한 번에 넣는 frame 수 (`n_copies`) 가 어떻게 정해지는가. 경과 시간으로 계산해, 밀린 양을 뒤에 몰아서 넣는가. 한 번에 넣는 수에 상한이 있는가. Code 위치와 함께 적는다. "어떤 구간에서도 도착 수가 설정 rate × 길이 + 상수 이하"가 code로 성립하는지 정한다 | 성립하면 도착 확인에 경우 나를 쓴다. 성립하지 않거나 정하지 못하면 나를 쓰지 않는다 (가만 쓴다). 멈추지 않는다. 어느 쪽인지 `n0_check.md` 와 `design.json` 에 적는다 |

- 6번, 11번, 12번에서는 run이 유효했는지와 기록의 모양만 읽는다. SLO 판정과 측정값은 이 단계에서 쓰지 않는다.

## 5. N1: 설계 고정

장비를 쓰지 않는다. 산출물은 `jsa_rerun/07_predictor_v2/design/` 에 둔다.

1. 3.1의 규칙으로 E-group과 N-group을 만든다. r_ref와 뽑힌 set 14개를 적는다.
2. Group마다 배치 2^n개를 열거한다. `run_id` 는 `jsa2_<platform>_<workload id>_f<f>_<배치 code>` 다. 배치 code는 전수 측정이 쓴 표기를 따른다.
3. 순서를 정한다. Platform block은 NPU 다음 GPU다. Block 안에서는 `random.Random(20261209)` 로 섞는다.
4. **Anchor.** Block 안에서 25 run마다 anchor run 하나를 넣는다. Anchor는 `N01` 의 f = 1.0, 전부-가속기 배치다. `N01` 이 그 platform에서 배치 불가면 전부-가속기가 되는 첫 N-set을 쓴다 (N2에서 확인한다). 기준을 잡는 법은 7절에 있다.
5. Schedule을 두 길이로 만든다 (`design/schedules_100/`, `design/schedules_060/`). SLO는 N0의 5번 규칙으로 넣는다. 검사 script (`check_design.py`) 로 모든 schedule을 확인한다. 세 block의 배치와 rate가 같다. 길이가 3.2의 표와 같다. Buffer, background 설정, SLO가 3.1과 같다. 다섯 조건의 (model set, rate vector) 와 같은 schedule이 없다. `run_id` 중복이 없다.
6. 3.5의 규칙으로 group 30개를 뽑는다.
7. Pilot의 run 목록을 만든다 (6절).
8. `design.json` (group, rate, SLO, 배치, 순서, anchor, 표본 group, seed, 규칙의 값), `design.md` (사람이 읽는 표), `design.sha256` 을 쓴다. 그 뒤로 `design.json` 을 고치지 않는다. 6절의 규칙으로 rate 수준을 빼거나 길이를 정한 뒤에는 `design_v2.json` 을 새로 쓰고 바뀐 곳을 적는다.
9. 단계별 run 수와 예상 소요시간을 두 길이로 적는다.

## 6. N2: 수집 pilot

산출물은 `jsa_rerun/07_predictor_v2/pilot/` 에 둔다. 판정 기준과 아래 규칙의 기준값은 `analyze_pilot.py` 의 머리말에 먼저 적는다.

**환경.** Campaign과 같다. `HF_HUB_OFFLINE=1`, `FSRR_PHASE_TS=1`, `FSRR_ACCT_CUM=1`, `FSRR_REVERT_BG_SYNC=1`. Wrapper가 주는 다른 변수도 campaign과 같다. 첫 run의 `run_env.json` 에서 switch와 commit을 확인한다. 다르면 멈춘다.

**100 s run (platform마다 27개).**

- Set은 둘이다. LLM이 있는 첫 N-set (`N01`) 과 LLM이 없는 첫 N-set (`N06`).
- f는 0.25, 0.5, 1.0이다.
- `N01` 의 배치는 넷이다. 전부-CPU. 전부-가속기. Vision은 가속기고 LLM은 CPU. Vision은 CPU고 LLM은 가속기.
- `N06` 의 배치는 넷이다. 전부-CPU. 전부-가속기. 열거 순서에서 이 둘을 뺀 첫째와 마지막.
- 여기에 anchor 3회를 더한다.

**60 s run (platform마다 12개).** 단축을 검산하려는 것이다. 위와 같은 점을 60 s schedule로 잰다.

- 전부-CPU: `N01` 과 `N06`, f = 0.5와 1.0 (4개).
- 전부-가속기: `N01` 과 `N06`, f = 0.5와 1.0 (4개).
- `N01` 의 "vision은 가속기, LLM은 CPU"와 "vision은 CPU, LLM은 가속기": f = 0.5와 1.0 (4개).

**범위 점 (platform마다 3개, 100 s와 60 s를 한 번씩).** 수집의 범위 가운데 `N01` 과 `N06` 이 덮지 못하는 곳을 잰다. 두 set은 vision 3개고 가장 높은 rate가 80 fps다. 수집에는 vision 4개인 set과 E-group의 1.25배 rate가 있다. 점은 결과를 보기 전에 아래 규칙으로 정한다.

- 가장 높은 rate. 그 platform의 E-group 가운데 view별 rate의 최댓값이 가장 큰 것의 f = 1.25, 전부-가속기 배치다. Campaign의 값이면 GPU는 `E_Q4` (vision 4개, 112.5 fps), NPU는 `E_Q5` (vision 3개와 LLM, 100 fps) 다.
- Vision 4개. 첫 vision 4개 set (`N10`) 의 f = 1.0, 전부-가속기 배치와 전부-CPU 배치다.
- 세 점을 100 s와 60 s로 한 번씩 잰다. Platform마다 6 run이다.

Pilot run은 학습에 쓰지 않는다. N3에서 같은 점을 다시 잰다.

**통과 조건.** 100 s run으로 본다. 범위 점의 100 s run에는 1, 2, 3, 10번을 적용한다. 범위 점의 "배치 불가"는 1번의 실패로 보지 않는다. 다만 그 점이 빠지면 60 s를 쓰지 않는다 (아래).

| 번호 | 조건 | 기준 |
|---|---|---|
| 1 | 완료 | 모든 pilot run이 "유효"다 (재시도 3회 안). 전부-가속기 배치가 "배치 불가"면 실패다. LLM을 CPU에 둔 `N01` 의 두 배치 (전부-CPU, vision은 가속기고 LLM은 CPU) 가 "배치 불가"여도 실패다. LLM을 처음부터 CPU에 두는 run은 campaign에 없었다. 다른 배치의 "배치 불가"는 적고 통과로 둔다 |
| 2 | 고정 창의 label 복원 | 모든 유효 run에서 y1과 y2 (두 정의) 의 상태가 "값"이나 "0 확인"이다. "측정 부족"이 0건이다 (도착 미확인으로 생긴 것도 센다) |
| 3 | SLO 판정 | 주 판정이 "판정 불가"인 run은 모두 정지 확인이다 |
| 4 | 도착 비 | f = 0.5의 모든 run에서 vision view의 도착 비 (`feeder_cfg` 기준, v4.3 3.8) 가 0.95 이상이다 |
| 5 | y3의 기록 | LLM이 있는 모든 run에서, 창 안에 끝난 `bg_gen` 호출마다 출력 token 수와 호출 길이가 있다. 장치 (CPU, GPU, NPU) 마다 확인한다. `decode_tps` 가 있는 호출의 수를 적는다 (통과 조건은 아니다) |
| 6 | LLM 호출 수 | LLM이 가속기에 있는 run마다 창 안에 끝난 호출이 3회 이상이다. v4.3 4.7의 `bg_gen` 규칙에 걸린 run이 없다 |
| 7 | Feature 일치 | 다섯 조건의 모든 배치에서, 학습 표를 만드는 code (8절) 가 낸 feature 37개가 ranking code가 만든 값과 같다 (절대 차 1e-9 이하) |
| 8 | 학습과 예측의 pipeline | Pilot run으로 만든 표로 학습 script가 끝까지 돈다. Fold model로 모든 후보 배치를 예측한다. Target마다, held-out 예측이 있는 행에서 예측값이 `_oof.csv` 와 같다 (y3는 y3 학습에 든 행). 결과는 `pilot/train_smoke/` 에 두고 쓰지 않는다 |
| 9 | Anchor 반복 | Platform마다 anchor 3회의 y1에서 (최대 − 최소) / 중앙값이 0.05 이하다 |
| 10 | SLO와 deadline의 기록 | 모든 run의 모든 vision view에 두 값이 저장됐다 |

**규칙으로 정하는 것 (통과 조건이 아니다).** 아래 순서로 정한다.

1. **미달인 rate 수준.** 어느 수준에서 도착 비가 0.95 미만인 view가 있으면 그 수준은 "미달"이다. 가장 높은 수준 (f = 1.0) 은 다음 순서로 정한다. 1.0이 미달이 아니면 1.0을 그대로 쓴다. 1.0이 미달일 때만 같은 set과 배치로 f = 0.75를 더 잰다 (platform마다 8 run). 0.75가 미달이 아니면 가장 높은 수준을 0.75로 바꾼다. 0.75도 미달이면 가장 높은 수준 없이 간다. 가장 낮은 수준 (f = 0.25) 이 미달이면 그 수준 없이 간다. 바꾼 것을 적는다. Anchor의 수준 (f = 1.0) 이 빠지면 anchor는 남은 가장 높은 수준으로 옮긴다. E-group의 두 수준 (0.75, 1.25) 은 pilot에서 따로 재지 않는다. 재수집에서 `load_short` 로 표시하고, 그 run을 뺀 보조 학습을 낸다 (8절).
2. **배치 사이의 도착 비.** 같은 group, 같은 view에서 (최대 − 최소) 를 낸다. 0.05 + (최대인 run과 최소인 run의 q의 합) 이하면 "배치와 무관"이다. q는 v4.3 3.8의 양자화 폭이다. 적기만 한다.
3. **창의 끝 E.** E_100은 100 s run들의 (예정 관측 종료 − t_wr) 의 최솟값에서 2 s를 빼고 내림한 정수다. E_60은 60 s run들로 같은 방식으로 정한다.
4. **창의 시작 o.** 100 s run마다 o = 10, 15, 25 s로 y2 (`rc_arr` 정의) 를 계산한다. |y2(10) − y2(25)| 의 중앙값이 0.01 이하면 o = 10이다. 아니고 |y2(15) − y2(25)| 의 중앙값이 0.01 이하면 o = 15다. 둘 다 아니면 o = 25다.
5. **구간 경계의 크기.** 창 안에서 완료 수가 도착 수보다 큰 view의 비율, 창의 시작과 끝의 대기 요청 수를 적는다.
6. **Run의 길이.** 아래 "60 s를 쓰는 기준"으로 정한다.
7. **예상 소요시간.** 정해진 길이의 pilot run의 평균 벽시계 시간으로 N3의 예상 소요시간과 예상 종료 시각을 다시 계산해 적는다.

**60 s를 쓰는 기준.** 아래를 모두 만족하면 N3과 N6을 60 s로 돌린다. 하나라도 어긋나면 100 s를 유지한다. 비교는 100 s run 54개 (anchor 제외, 범위 점 포함) 를 60 s에서 자른 것과 자르지 않은 것 사이에서 한다. 자른 쪽의 창은 [t_wr + o, t_wr + E_60] 이다.

| 번호 | 기준 |
|---|---|
| a | SLO 판정 (정지 확인 포함) 이 모든 run에서 같다 |
| b | y1의 상대 차이가 모든 run에서 0.10 이하고, 90% 이상의 run에서 0.05 이하다 (y1이 0인 run은 둘 다 0이어야 한다) |
| c | y2 (두 정의) 의 절대 차이가 모든 run에서 0.10 이하고, 90% 이상의 run에서 0.03 이하다 |
| d | `y3_valid` 인 run에서 y3의 상대 차이가 모두 0.10 이하다. 60 s의 창 안에 끝난 호출이 모든 가속기 LLM run에서 3회 이상이다 |
| e | b와 c의 90% 조건이 네 층 각각에서도 성립한다. 전부-CPU run. f = 1.0 run. LLM이 CPU에 있는 run. 범위 점의 run (6개이므로 모두에서 성립해야 한다) |
| f | 실제 60 s run 30개에서, label의 "측정 부족"이 0건이다. 판정 불가는 모두 정지 확인이다. 가속기 LLM run의 창 안 호출이 3회 이상이다. `[ACCT_FINAL]` 의 계정이 v4.3의 허용치 안이다 |
| g | 실제 60 s run의 SLO 판정을 같은 점의 100 s run과 비교한다. 100 s run을 60 s에서 자른 판정을 복원할 수 있으면 그 판정과 비교한다. 복원할 수 없으면 (a–e에서 뺀 run) 100 s run 전체의 판정과 직접 비교한다. 어느 한쪽이 판정 불가 (정지 미확인) 인 점은 근거에서 빼고 수를 적는다. 다른 점이 30개 중 2개 이하다. 범위 점 6개에서는 다른 점도, 근거에서 빠진 점도 없다. 다른 점은 목록으로 적는다 |
| h | 실제 60 s run과, 같은 점의 100 s run (서로 다른 run) 의 label을 비교한다. y1의 상대 차이가 0.10 이하다. y2 (두 정의) 의 절대 차이가 0.10 이하다. `y3_valid` 인 점은 y3의 상대 차이가 0.10 이하다. 30개 점 가운데 27개 이상에서 셋이 모두 성립하고, 범위 점 6개에서는 모두 성립한다 |

- a–e는 자른 log의 비교다. f, g, h는 실제로 짧게 돌린 run의 검산이다. 종료 기록에 기대는 값 (경계 B, 도착 확인의 경우 나, 정지 확인) 은 자른 log로는 확인되지 않기 때문이다.
- 자른 쪽의 창에서 경계가 B나 C인 view가 있는 run, 도착 확인이 경우 나인 view가 있는 run은 a–e에서 뺀다. 수를 적는다. 그런 run은 f, g, h로만 검산한다. 뺀 run이 54개 중 11개를 넘으면 60 s를 쓰지 않는다.
- h는 run 사이의 변동이 함께 들어간 비교다. 그래서 "모든 run"의 기준값 (0.10) 을 쓴다.
- 범위 점 6개 가운데 유효한 쌍 (100 s와 60 s) 이 없거나, 쌍의 SLO 판정을 확인할 수 없는 점이 있으면 60 s를 쓰지 않는다. 검산이 수집의 범위를 덮지 못했기 때문이다.
- 기준이 어긋나면 모든 run을 100 s로 둔다. 일부 조건만 100 s로 두지 않는다. Label의 창이 group마다 달라지면 안 된다.
- 기준값은 계산 전에 정한 것이다. 결과를 보고 바꾸지 않는다.

**보고 (`pilot/PILOT_REPORT.md`).** 통과 조건 10개의 결과. 규칙으로 정한 값 (바꾼 rate 수준, E, o, run의 길이와 기준 a–h의 결과). 층별 값. Run당 시간. N3의 run 수와 예상 소요시간, 예상 종료 시각. N0에서 "적는다"로 둔 항목. 통과면 N3을 시작한 시각을 적는다. Pilot run별 SLO 판정의 표 (set, f, 배치, 판정) 도 낸다. 이 표는 적기만 한다. 이 표를 보고 model set, rate 수준, SLO를 바꾸지 않는다.

## 7. N3: 재수집

산출물은 `jsa_rerun/07_predictor_v2/runs/` 에 둔다.

- 환경과 switch는 N2와 같다. Run의 길이는 N2에서 정한 값이다. Block을 시작할 때마다 장비 (GPU, `/dev/aries0`) 를 확인한다. 실패하면 멈춘다. Block의 첫 run에서 `run_env.json` 을 다시 확인한다.
- `design_v2.json` 의 순서대로 돈다. 순서를 바꾸지 않는다.
- Run이 끝날 때마다 `collect_state.jsonl` 에 한 줄을 더한다. `run_id`, 시도 번호, 완료 판정, SLO 판정과 정지 확인, label의 상태, 벽시계 시간이다. 다시 시작하면 끝난 `run_id` 만 건너뛴다.
- 완료 판정과 재시도는 3.4를 따른다. 결과 값 (y1, y2, y3, SLO 판정) 은 완료 판정에 쓰지 않는다. 값이 나쁘다고 다시 돌리지 않는다.

**멈추는 조건.**

| 경우 | 처리 |
|---|---|
| 종류별 첫 run의 첫 시도가 "계측 실패"다 | 멈추고 보고한다 |
| 서로 다른 `run_id` 에서 model load 실패가 연속 5번이다 | 멈추고 보고한다 (장비 문제일 수 있다) |
| 미완료 `run_id` 가 전체의 4%에 닿았다 ("배치 불가"는 빼고 센다) | 멈추고 보고한다 |
| Label이 "측정 부족"인 run이 끝난 run의 5%에 닿았다 (100 run 뒤부터 센다) | 멈추고 보고한다 |
| Anchor가 연속 2번 "이탈"이다 | 멈추고 보고한다 |

**Anchor의 판정.** 기준은 그 platform의 pilot anchor 3회의 y1 중앙값이다. N3의 anchor가 pilot의 anchor와 set, f, 배치, run의 길이 가운데 하나라도 다르면 그 기준을 쓰지 않는다. 그때는 block을 시작할 때 anchor를 3회 연달아 돌리고 그 중앙값을 기준으로 쓴다. 이 3회는 25 run마다 넣는 anchor와 별개다. Anchor의 y1이 기준에서 5% 넘게 벗어나면 "이탈"이다. 한 번의 이탈은 표시만 한다. 직전 anchor와 다음 anchor 사이의 run에 `anchor_flag` 를 붙인다. 그 run을 빼지 않는다.

**끝나면 (`runs/collect_summary.md`).** Platform별 run 수, 유효 수, 미완료 수, 배치 불가 수와 목록, label 상태별 수, `load_short` 와 `gap_with_done` 의 수, 전체 시도 수, 예상 시간과 걸린 시간, anchor의 표 (시각, y1, y2, y3, 이탈 여부), 장비 확인 기록.

## 8. N4: Label, 학습 표, 학습, 모든 후보의 예측

장비 측정이 없을 때 한다. 산출물은 `tables/`, `train/`, `models/`, `pred/` 에 둔다.

**Label (`tables/labels.csv`, script `export_labels.py`).**

- `run_id` 마다 한 줄이다. 유효하지 않은 `run_id` (배치 불가, 미완료) 도 한 줄을 두고 label을 비운다.
- 열: `run_id`, platform, workload id, f, 배치, 완료 판정, 창의 시작과 끝, 창의 길이, 창 안의 행 수, 마지막 행부터 예정 끝까지의 시간, y1과 상태, y2 둘과 상태, y3과 3.3의 열, view별 경계의 경우 (A, B, C), view별 도착 확인 (label 창과 판정 구간. 경우와 A, L), view별 도착 비, view별 창 시작과 끝의 대기 요청 수, 완료 수가 도착 수보다 큰 view의 수, view별 SLO와 deadline, SLO 판정과 정지 확인, 무손실 여부, `load_short`, `gap_with_done`, `anchor_flag`.
- Anchor run은 표에 따로 둔다. 학습에 넣지 않는다.

**학습 표.**

- Feature는 N0의 8번 함수로 만든다. 새로 정하지 않는다. 열 37개의 이름과 순서가 `gkf_*` 의 feature 파일과 같아야 한다.
- Static profile은 `gkf_*` 가 쓴 파일 그대로다 (`sample_profiling_data.json`).
- Meta 열을 채운다. `workload` (workload id), `rate_factor` (f), `models`, `devices`, `y3_valid`, `has_gen`, `accel_set`, `platform`. 배치는 `accel_set` (가속기에 놓인 model의 목록) 으로 구분한다. `devices` 는 7월 표와 같은 뜻 (쓴 장치의 집합) 으로 채운다. 배치를 구분하는 데 쓰지 않는다 (`REPORT_v3.md` 7절).
- 표는 platform마다 둘이다. `rc_cfg` 와 `rc_arr` 다. 두 표는 y2만 다르다.
- Label이 없는 행 (배치 불가, 미완료) 은 학습 표에 넣지 않는다. 상태가 "측정 부족"인 target은 그 target의 학습에서 뺀다. "0 확인"은 값으로 넣는다.
- `y3_valid` 가 거짓인 행 (LLM이 CPU인 배치 등) 의 y3는 N0의 10번에서 읽은 7월의 방식 그대로 둔다. 새 규칙을 만들지 않는다.
- Label이 있는 배치가 2개 미만인 평가 group은 학습 표에서 빼고 목록에 적는다.

**학습.**

- A2 점검 (P6) 과 같은 방법이다. `git archive 475a208` 로 학습 code를 `train/b_475a208/` 에 푼다. Repo B에는 아무것도 쓰지 않는다.
- 고치는 곳은 입력을 가리키는 줄뿐이다. `load_dataset()` 이 새 형식을 읽지 못하면 같은 표를 메모리에 만드는 adapter를 `train/` 에 새로 쓴다. 고친 줄의 diff를 남긴다.
- Feature 목록, hyperparameter, seed, fold의 수, group의 정의, 정규화, 점수 식은 건드리지 않는다. Thread 수는 P6과 같게 둔다 (`OMP_NUM_THREADS=4`).
- 결과는 `models/rc_cfg/` 와 `models/rc_arr/` 에 둔다. 전체 model, fold model, `_oof.csv`, `metrics.json`, feature 파일이다. 파일마다 sha256을 적는다. xgboost version을 적는다.
- 같은 입력으로 한 번 더 학습해 model 파일의 sha256이 같은지 확인한다. 다르면 그 사실을 적는다.

**모든 후보의 예측 (`pred/pred_all.csv`).**

- 평가 group마다 후보 배치를 모두 적는다. 2^n개에서 N0의 9번 규칙에 걸린 것만 뺀다. 뺀 배치의 목록을 남긴다.
- 그 group이 학습에 없었던 fold의 model로 y1, y2, y3를 예측한다. 점수와 정규화는 ranking을 만든 code의 것을 그대로 쓴다. 정규화의 범위는 그 group의 후보 배치다.
- 학습 표에 없는 평가 group은 전체 model로 예측한다. 그 group은 어느 학습에도 없었다. 그렇게 표시한다.
- 열: 평가 group, 배치 (`accel_set` 과 배치 code), 예측 y1, y2, y3, 예측 S, S 기준 순위, 예측 miss rate 기준 순위 (평가 기준 8.2), 쓴 model (fold 번호나 전체), 배치의 결과 (평가 기준 7절의 다섯).
- **검산.** 측정된 배치의 예측값이 `_oof.csv` 의 값과 같아야 한다. Target마다, held-out 예측이 실제로 있는 행에만 대조한다 (y3는 y3 학습에 든 행). 다르면 멈추고 보고한다.
- `rc_cfg` 와 `rc_arr` 를 따로 낸다.

**보조 분석용 학습 (평가 기준 8.1).**

- Model set 단위 교차검증: group을 `models` 로 둔 것만 다르다. 결과는 `models/aux_setcv/` 에 둔다.
- 다섯 조건마다, 그 조건의 model set의 행을 모두 뺀 표로 학습한다. 결과는 `models/aux_leave_<조건>/` 에 둔다.
- `load_short` 인 run이 있으면 그 run을 뺀 표로도 학습한다 (`models/aux_no_load_short/`). 없으면 하지 않는다.

## 9. N5: 평가

산출물은 `eval/` 에 둔다. 평가 기준 v7의 4–8절과 11절을 따른다. 계산 규칙과 동점 규칙은 script 머리말에 먼저 적는다.

| 번호 | 내용 | 근거 |
|---|---|---|
| 1 | **예측 오차.** Model 셋의 held-out 지표 (정규화 단위). 실측 범위로 환산한 오차 (보조, 그 이름으로). 추천으로 인한 실제 차이 (fps, %p, token/s) | 평가 기준 4절 |
| 2 | **순위 오차.** 평가 group마다 1순위 일치, 점수 차, top-5 포함. Label 점수는 실측 S (학습 규칙) 다. 예측 1위에 label이 없으면 "비교 불가". Label 점수가 빠진 후보가 있는 group을 표시하고, 그 group을 뺀 값도 낸다 | 평가 기준 5절 |
| 3 | **Group 평가.** Group의 분류 (주, 보조). 핵심 지표 (주, 보조) 와 분자, 분모. 만족한 대안의 순위 (네 구간). 실측 S 1위의 판정과 네 경우의 표, 동점 혼합의 수. 주표에는 "전체 1위"가 확정된 group만 넣고, "측정된 후보 중 1위"인 group은 따로 낸다. 실측 S (측정값 기준) 의 표를 보조로 낸다. 실측 miss rate 1위의 판정 (보조). CPU에 놓인 LLM의 y3가 경우 3이면, 1위가 정해지지 않는 group을 "판정 불가 (y3의 target 없음)"로 두고 주표에서 뺀다 | 평가 기준 2절, 7절, 8.2 |
| 4 | **다섯 조건의 표.** 새 model로 조건 B의 ranking을 만든다 (`eval/rankings_rc/`). Ranking을 만든 code와 입력은 `01_rankings_gkf` 와 같고 model만 바꾼다. 평가 기준 7절의 열을 낸다 (실측 S 1위와 실측 miss rate 1위의 판정을 넣는다). 실측 S는 둘을 낸다. `oracle.md` 의 S는 그대로 두고, 실측 S (학습 규칙) 를 새 열로 더한다. 정지 확인 열과 경계 비율을 함께 낸다. `gkf_*` 의 표와 나란히 둔다 | 평가 기준 7절 |
| 5 | **실측값과 예측값.** 다섯 조건의 배치마다 전수 측정의 y1, y2, y3와 예측값 (y3의 식은 새 label과 같다) | 평가 기준 4절 |
| 6 | **학습 범위.** 다섯 조건의 model set과 rate가 새 학습 data의 범위 안인지 | 평가 기준 7절 |
| 7 | **보조 분석.** Model set 단위 교차검증의 결과. 다섯 조건의 "그 model set을 뺀 model"의 표. 예측 miss rate 기준 순위와 예측 S 기준 순위를 나란히 놓은 표 | 평가 기준 8절 |
| 8 | **단순 규칙, 대안 배치와의 차이.** 추천 실패인 group에서 단순 규칙 (예측 1순위에서 LLM만 CPU로) 의 배치가 만족인지 센다. LLM이 있는 group과 없는 group을 나눠 낸다. 대안 배치의 유형 (LLM만, vision만, 둘 다) 을 센다. 예측 1위와 대안 배치 사이의 전경 (y2, y1) 과 배경 (`llm_done_tps`) 의 차이를 낸다. 두 배치를 따로 잰 값의 차이라고 적는다. 다섯 조건에도 낸다 | 평가 기준 4절, 8.3 |

- 2번과 3번의 예측 순위는 `pred_all.csv` 의 것이다. 모든 후보 배치의 held-out 예측이다. 4번과 5번은 전체 data로 학습한 model을 쓴다.
- N3과 N6의 결과에는 "복구했다"고 쓰지 않는다. "만족한 대안이 상위 5개 안에 있었다"까지다. 배치마다 빈 상태에서 따로 잰 값이기 때문이다. "복구했다"는 N7의 run에만 쓴다 (평가 기준 7절, 11절). 2–5위에 결과가 없는 배치가 있는 group은 "상위 5개 내 만족 여부 미확인"으로 둔다.
- 실측 S는 `eval/label_score.csv` 에 둔다. 평가 group마다, label이 있는 배치의 실측 S를 둘 적는다 (학습 규칙, 측정값 기준). 점수가 없는 후보의 목록과 까닭 (배치 불가, 미완료, 측정 부족) 을 적는다. 1위의 범위 (전체 1위, 측정된 후보 중 1위) 를 적는다. 두 S의 1위가 다른 group의 수를 적는다.
- 전수 측정의 값은 `06_results/` 의 산출물에서 읽는다. 다시 계산하지 않는다. 정지 확인 열만 이미 있는 run 기록으로 새로 계산한다.
- 3번의 SLO 판정은 재수집의 1회 측정이다. 빈 상태에서 시작한 run이다. 표 아래에 그렇게 적는다.
- 3번과 4번의 결과를 한 통계로 합치지 않는다.
- "평가한 조건에서의 비율"이라고 적는다. 일반적인 실패 빈도로 쓰지 않는다. 판정에 해석을 붙이지 않는다.
- 3번이 끝나면 N6의 대상 목록을 만든다 (`confirm/targets.json`).

## 10. N6: 재확인 run

평가 기준 v7의 9절을 따른다. 산출물은 `confirm/` 에 둔다.

**대상.**

| 묶음 | Group | 다시 재는 배치 (각 4회) |
|---|---|---|
| 9.1 최초 실패 사례 | "만족 배치 있음"이고, 예측 1순위 (`rc_arr`) 나 실측 S 1위의 결과가 미충족이거나 판정 불가 (정지 확인) 인 group | 걸린 배치 (예측 1순위, 실측 S 1위. 공동 1위는 평가 기준 9.1의 규칙) 와 대안 배치 |
| 9.2 미리 뽑은 group 30개 | N1에서 뽑은 group | 그 group의 예측 1순위 (`rc_arr`) |

- 같은 배치는 한 번만 잰다. 두 묶음에 겹치면 그 4회를 두 표에 함께 쓴다.
- 9.2에서 1순위가 배치 불가나 미완료면 "반복 불가"로 적는다. 다른 group으로 바꾸지 않는다.
- 대상은 `targets.json` 에 적은 뒤 바꾸지 않는다. 다른 결과를 보고 더하거나 빼지 않는다.

**실행.**

- 구조, 길이, schedule, 환경, 완료 판정, 재시도는 재수집과 같다 (3.2, 3.4, 7절). Tag는 `jsa2c` 다. `run_id` 는 재수집의 것 뒤에 `_r2`–`_r5` 를 붙인다.
- 순서는 platform block (NPU 다음 GPU) 안에서 `random.Random(20261210)` 으로 섞는다. Anchor는 5절 4번처럼 25 run마다 넣고, 판정은 7절을 따른다.
- 시작하기 전에 run 수와 예상 소요시간을 적는다 (2절 8번). Run 수는 4 × (다시 재는 배치 수) 다. Anchor와 재시도는 따로 적는다.
- 재확인 run은 학습에 쓰지 않는다. Model은 N4에서 끝난 그대로다.

**표.**

- 9.1: 배치마다 첫 판정, 새 4회의 `만족 수/4`, 합계 `만족 수/5`. Group의 분류 (추천 실패 재확인, 점수 최대화의 한계의 SLO 판정 재확인, 재확인되지 않음, 확인 불가). "최초 실패 G개 중 F개에서 재확인됐다"의 G와 F. 실측 S 1위에 대한 결론은 "첫 측정에서 S 1위였던 배치가 0/5, 대안이 5/5"까지다 (평가 기준 9.1). "측정된 후보 중 1위"인 group은 따로 센다.
- 9.2: Group마다 1순위의 합계 `만족 수/5` 와 분류 (5회 모두 만족, 5회 모두 만족이 아님, 갈림, 반복 불가). "30개 group의 1순위 가운데 R개에서 판정이 갈렸다"의 R.
- 두 표를 따로 둔다. 합치지 않는다. 해석은 붙이지 않는다.

## 11. N7: 추가 run

평가 기준 v7의 10절을 따른다. 산출물은 `extra_runs/` 에 둔다.

- **검증하는 것.** 같은 실패 상태에서, 새 순위 (`rc_arr`) 로 BoundGuard가 복구했는가.
- 대상은 다섯 조건 가운데, 건너뛰기를 적용한 뒤의 후보 순서 (`cand_1..5`) 가 `gkf_*` 와 다른 조건이다. 순서가 같으면 돌리지 않고 "순서 같음"으로 적는다.
- 전수 측정의 판정을 보고 대상을 고르지 않는다. 순서가 다른지만 본다.
- 조건마다 BoundGuard 5회다. 최대 25 run이다.
- Schedule은 그 조건의 주 실험 schedule에서 stable 블록과 burst 블록을 그대로 복사하고 `cand_*` 만 새로 쓴다. `check_schedules.py` 로 대조한다. 길이는 주 실험과 같다.
- Switch, 완료 판정, 재시도는 v4.3과 같다 (3.4의 바뀐 규칙이 아니다). Tag는 `jsa2x` 다.
- Run마다 낼 값: 끝난 경로, 확정한 후보, 평가한 후보 수 k, 끝점 E1–E3, 복구 여부와 시각, 공통 구간 지표 (v4.3 3.9, 같은 W). 공통 구간 지표에서 전경 (miss, 위반 시간) 과 배경 (LLM 완료 token/s) 을 나란히 적는다. Campaign의 같은 조건 값 (Static, Adaptive, BoundGuard) 을 참고로 옆에 둔다. 시기가 다르다고 적는다.
- **Run 없이 대조할 것.** 주 실험 schedule이 burst 배치를 정할 때 쓴 것과 같은 입력으로 새 predictor의 1순위를 계산한다. 그것이 burst 배치와 같은지 적는다. 전수 측정 표에서 그 배치의 판정을 함께 적는다.
- Campaign의 run과 한 통계로 합치지 않는다. "기존 순위보다 빠르다, 느리다"는 비교는 쓰지 않는다.

## 12. N8: 보고 (`jsa_rerun/07_predictor_v2/REPORT_predictor_v2.md`)

1. 설계. Group의 수, 뽑힌 set, rate의 값, r_ref, SLO의 값, 바꾼 rate 수준, run의 길이와 그 근거 (기준 a–h), o와 E.
2. 수집. Run 수, 유효 수, 미완료 수, 배치 불가의 목록, label 상태별 수, 걸린 시간, anchor의 표.
3. 예측 오차 (model 셋, 정규화 단위). 실측 범위로 환산한 오차 (보조). 추천으로 인한 실제 차이.
4. 순위 오차.
5. Group 평가. 핵심 지표 (주, 보조), 만족한 대안의 순위, 실측 S 1위의 판정, 실측 miss rate 1위의 판정 (보조).
6. 다섯 조건의 표.
7. 보조 분석 (model set 단위 교차검증, 예측 miss rate 기준 순위, 단순 규칙과의 비교). 대안 배치와의 차이 (전경과 배경).
8. 재확인 run의 표 둘.
9. 추가 run의 결과.
10. **원고에 밝힐 사실.** 해석은 붙이지 않는다.
    - 이 지시문 (v3부터) 과 평가 기준 (v5부터) 은 campaign의 결과가 나온 뒤에 고친 판이라는 것. 고친 곳 (y3의 정의, 새 set의 rate 수준, `slo_ms`, 실측 miss rate 1위의 열) 과 근거.
    - 구간별 도착 확인의 결과. 경우 나로 확인한 view의 수와 도착 미확인인 view의 수.
    - CPU에 놓인 LLM의 y3를 학습 target, 배포 ranking, 실측 S에 어떻게 넣었는지 (N0의 10번). 두 실측 S의 1위가 다른 group의 수.
    - 실측 1위가 "측정된 후보 중 1위"인 group의 수.
    - Run 길이의 검산이 덮은 범위 (범위 점의 결과).
    - 도착 확인에 경우 나를 썼는지 (N0의 15번의 결과). 쓰지 않았으면, 행이 없어 "판정 불가"로 남은 run의 수.
    - CPU에 놓인 LLM의 y3가 경우 3이면, "판정 불가 (y3의 target 없음)"인 group의 수.
    - N3과 N6의 결과는 배치마다 빈 상태에서 따로 잰 값이라는 것. "복구"는 N7의 run에서만 말한다는 것.
    - y3의 정의가 7월과 다르다는 것 (prefill 포함). 전수 측정의 y3와는 식이 같다.
    - 새 set의 SLO가 모든 view에 15 ms라는 것. "모든 배치 미충족"인 group의 수. 그 가운데 단독 latency가 10 ms를 넘는 model (yolo11l, yolo11x) 이 든 set의 group 수.
    - 수집 run의 구조가 전수 측정과 다른 점 (빈 상태에서 시작, 전환 없음). Run의 길이.
    - Label이 7월과 다른 곳 (창 길이, warm-up, y2에 들어가는 view, y3의 정의, y3의 LLM 수, deadline). y2가 구간 집계 추정값이라는 것.
    - SLO와 deadline이 같은지.
    - 평가 범위 (LLM이 있으면 vision 3개까지, 없으면 4개까지). 7월은 model 2–8개였다.
    - Rate 수준과 model set을 줄인 것과 그 까닭.
    - 다섯 조건의 model set이 0.75배와 1.25배 rate로 학습에 들어 있다는 것.
    - 재수집 run은 1회라는 것. 재확인이 답하는 범위 (실패 사례의 확인, 1순위 판정의 변동). 실패율의 재현은 확인하지 않았다는 것.
    - View별 도착 비의 분포. `load_short` 의 수.
    - `anchor_flag` 와 `gap_with_done` 이 붙은 run의 수.
    - y3의 오차를 말할 수 있는 범위 (가속기에 놓인 LLM).
    - `gkf_*` 와 재수집 model의 차이에는 runtime, workload, 수집 시기의 차이가 함께 들어 있다는 것.
11. 단계별 예상 소요시간과 실제 걸린 시간.
12. 확인하지 못한 항목과 이유.
13. 새로 쓴 파일의 목록과 sha256. Runtime 파일과 2절 4번의 directory를 건드리지 않았다는 확인.

쓸 수 있는 문장은 평가 기준 v7의 11절을 따른다.

## 13. 이 지시문에서 하지 않는 것

- Runtime code의 수정. Feeder의 수정.
- Run 전체의 도착 수로 구간의 도착을 대신하는 일. 도착 미확인인 view를 정지로 세는 일.
- CPU에 놓인 LLM의 y3에 새 규칙을 만드는 일. 그 규칙을 결과를 본 뒤에 정하는 일.
- 일부 조건만 run의 길이를 다르게 두는 일.
- N3이나 N6의 결과로 "BoundGuard가 복구했다"고 쓰는 일.
- Feeder의 상한이 code로 입증되지 않았는데 감싸는 기록으로 도착을 확인하는 일.
- 평가 기준 문서의 수정.
- `gkf_*` 의 재학습과 교체. 기존 ranking과 본실험 schedule의 재생성.
- 전수 측정의 320 run을 학습, 조정, 설계의 선택에 쓰는 일.
- 다섯 조건의 group을 수집하거나 학습에 넣는 일.
- 결과를 보고 feature, hyperparameter, split, 수준, 창, 기준값, seed를 바꾸는 일.
- 값이 나쁘게 나온 run을 다시 돌리는 일. 유효 run 수를 채우려고 `run_id` 를 새로 만드는 일.
- 측정에 실패한 배치를 후보에서 빼고 순위를 만드는 일.
- 7월 정의 (`decode_tps`) 의 y3와 새 정의의 y3를 한 열에 섞는 일. `decode_tps` 를 얻으려고 runtime을 고치는 일.
- Pilot run의 SLO 판정을 보고 model set, rate 수준, SLO를 바꾸는 일.
- Repo B의 runner와 수집 schedule을 쓰는 일. 7월 수집의 조건을 다시 만드는 일.
- 7월 data와 새 data를 합치는 일.
- Model을 새로 받는 일. `model_registry.py` 의 수정.
- N7 밖의 본실험 run. v4.3의 run을 다시 돌리는 일.
- 이 문서가 정한 것 밖에서 group, rate 수준, 반복, 창, run의 길이를 줄이는 일. 6절의 기준을 통과하지 못했는데 60 s를 쓰는 일.
- 재확인 run의 대상을 `targets.json` 밖의 결과로 고르는 일. 표본 group을 바꾸는 일.
- 원고 수정과 그림 다시 그리기.
- "정확한 predictor"라는 표현. "상한", "보장"이라는 말. "실패율이 반복해도 같다"는 표현.

## 14. 바뀐 곳

### v4에서 v5로 (외부 검토)

| 곳 | v4 | v5 | 이유 |
|---|---|---|---|
| 평가 기준 | v6 | v7 (함께 받는다) | 아래의 수정 |
| 도착 확인 | 구간 안의 행 (가) 이나 감싸는 기록 (나) | 가가 기본이다. 나는 N0의 15번에서 feeder의 상한이 입증될 때만 쓴다 | Feeder가 밀린 양을 뒤에 몰아서 넣으면 나는 틀린다 |
| CPU에 놓인 LLM의 y3, 경우 3 | `y3_measured` 를 학습 규칙의 S에 넣었다 | 1위가 정해지지 않는 group은 주 분석에서 "판정 불가"다 | Target이 없는 값을 "정확한 예측"이라 할 수 없다 |
| Pilot의 기준 g | 자른 판정과만 비교 | 자른 판정을 복원할 수 없는 점은 실제 100 s run의 판정과 직접 비교한다 | v4에서는 a–e에서 뺀 run을 g가 다시 요구했다 |
| Rate 수준의 규칙 | "미달이 아니면 0.75로 바꾼다" | 1.0이 미달이 아니면 유지한다. 미달일 때만 0.75를 재고, 0.75가 미달이 아니면 대체한다 | 문장이 두 가지로 읽혔다 |
| `_oof.csv` 와의 대조 | 측정된 모든 배치 | Target마다 held-out 예측이 있는 행 | y3는 y3 학습에 든 행에만 예측이 있다 |
| 만족한 대안의 순위 | "검증이 도울 수 있는 구간" (셋) | 이름을 바꾸고 "미확인"을 더했다 (넷) | 대안이 있었다는 것과 복구했다는 것은 다르다 |
| 보고의 문장 | 구분 없음 | "복구했다"는 N7의 run에만 쓴다 | 재수집은 빈 상태에서 따로 잰 값이다 |
| 변경 이력의 문장 | "다섯 조건의 만족 배치가 모두 LLM만 CPU로 옮긴 배치" | Q3와 Q5에 대한 정확한 문장으로 바꿨다 | 앞 문장은 틀렸다 |
| 예상 소요시간 | Pilot 약 2.5 h, 장비 합 약 34–54 h | 같다 | 장비 run은 그대로다 |

### v3에서 v4로 (외부 검토)

| 곳 | v3 | v4 | 이유 |
|---|---|---|---|
| 평가 기준 | v5 | v6 (함께 받는다) | 아래의 수정 |
| 도착 확인 | Run 전체의 도착 수로 확인 | Label 창과 판정 구간에서 따로 확인한다 (3.3) | 마지막 10 s에 입력이 없었던 경우를 정지로 잘못 볼 수 있다 |
| CPU에 놓인 LLM의 y3 | "7월 표가 한 대로"만 적음 | N0의 10번에서 세 곳의 규칙을 읽는다. 읽지 못하면 멈춘다. 실측 S를 둘 낸다 | NPU group에서는 정규화 값으로 약 0.3의 차이다. 결과를 본 뒤에 정하면 안 된다 |
| 실측 1위의 범위 | Label이 있는 배치 가운데 1위 | 전체 1위와 측정된 후보 중 1위를 구분한다 | 점수가 빠진 후보가 실제 1위였을 수 있다 |
| 재확인의 결론 | "점수 최대화의 한계 재확인" | "첫 측정의 S 1위가 0/5, 대안이 5/5"까지 | 반복 측정은 SLO 판정만 다시 잰다 |
| Pilot의 범위 | `N01`, `N06` (vision 3개, 최고 80 fps) | 범위 점을 더했다 (가장 높은 rate의 E-group, vision 4개 set). 100 s와 60 s를 한 쌍으로 잰다. 기준 h를 더했다 | 수집에는 vision 4개와 1.25배 rate가 있다. 수치의 차이를 실제 60 s run으로도 본다 |
| N0의 git 조건 | `git status` 가 깨끗하다 | HEAD가 `457136d` 고 tracked 변경이 없다 | Campaign이 untracked 결과 파일을 남겼다. v3대로면 N0에서 멈춘다 |
| Anchor의 기준 | 길이가 다를 때만 다시 잡는다 | Set, f, 배치, 길이 가운데 하나라도 다르면 다시 잡는다 | v3대로면 anchor가 바뀐 경우에 수집이 멈춘다 |
| 보조 분석 | Model set 단위 교차검증, 예측 miss rate 기준 순위 | 단순 규칙 (LLM만 CPU로) 과의 비교, 대안 배치의 유형, 대안 배치와의 차이 (전경과 배경) 를 더했다 (N5의 8번). 장비 측정은 늘지 않는다 | `gkf_*` 의 1순위가 실패한 Q3와 Q5에서는, vision 배치를 그대로 두고 LLM만 CPU로 옮긴 배치가 각각 5/5로 만족했다. 다른 model set에서도 그런지 본다 |
| 예상 소요시간 | Pilot 약 2.2 h | Pilot 약 2.5 h. 나머지는 같다 | 범위 점 12 run |

### v2에서 v3로 (campaign의 결과가 나온 뒤)

| 곳 | v2 | v3 | 이유 |
|---|---|---|---|
| 평가 기준 | v4 | v5 (함께 받는다) | 아래의 수정 |
| y3 | `decode_tps` 로 계산된 값만 target. Pilot 통과 조건 5번이 그 기록을 요구했다 | 호출별 출력 token 수 / 호출 길이 (prefill 포함). 통과 조건 5번은 두 값의 기록을 본다 | Campaign의 모든 호출에서 `decode_tps` 가 비어 있다. v2대로면 pilot이 반드시 멈춘다 |
| 새 set의 rate 수준 | 0.5, 1.0, 1.5배 (40, 80, 120 fps) | 0.25, 0.5, 1.0배 (20, 40, 80 fps) | 120 fps는 본실험의 어느 조건보다 높다. 단독 latency로 어림한 부하가 14개 set 모두에서 1.0을 넘는다 (평가 기준 3절) |
| Pilot의 수준 | f = 0.5, 1.0, 1.5. 60 s run은 1.0과 1.5. 도착 비 조건은 1.0 | f = 0.25, 0.5, 1.0. 60 s run은 0.5와 1.0. 도착 비 조건은 0.5 | 위와 같다 |
| SLO | N0에서 규칙을 읽는다 | 모든 view에 `slo_ms` 15. N0에서 확인한다 | 다섯 조건이 모두 15다 |
| 구조 F의 근거 | 확인하지 못함 | 전수 측정에서 `cand_1` 이 burst 배치와 같은 run이 모두 유효였다 (N0의 6번) | `per_run.csv` |
| LLM의 시작 장치 | 없음 | N0의 14번. Pilot 통과 조건 1번에 넣었다 | Campaign에는 LLM을 처음부터 CPU에 둔 run이 없다 |
| Run의 종류 | 정하는 법이 없음 | `design.json` 의 `kind` 필드 | Campaign에서 `run_id` 문자열로 나눠 잘못 묶였다 |
| 배치를 구분하는 열 | 정하지 않음 | `accel_set` | 학습 표의 `devices` 는 배치를 구분하지 못한다 |
| 실측 miss rate 1위의 판정 | 평가 기준 8.2 (group) | 다섯 조건의 표에도 넣는다 | 점수 식의 한계와 예측 오차를 가른다 |
| Pilot 보고 | SLO 판정의 표 없음 | Run별 SLO 판정의 표 (적기만 한다) | 만족 배치가 있는 group이 얼마나 나올지 먼저 본다 |
| 예상 소요시간 | 재수집 약 22 h (60 s) 또는 36 h (100 s). 합 약 30–49 h | 약 25 h 또는 40 h. 합 약 34–54 h | Campaign의 시도당 시간 (103 s, 113 s) 과 재시도 비율 (1.07배) |

### v1에서 v2로

| 곳 | v1 | v2 | 이유 |
|---|---|---|---|
| 평가 기준 | v3 | v4 (함께 받는다. N0에서 저장한다) | 아래의 수정이 v3의 문장과 어긋났다 |
| Rate 수준 | 새 set 다섯, 실험 조건 넷 | 새 set 셋 (0.5, 1.0, 1.5), 실험 조건 둘 (0.75, 1.25) | 측정 시간. 실험 조건은 평가 rate의 아래와 위에서 하나씩 |
| Model set | 15개 | 14개. Vision 4개와 LLM을 뺐다 | 측정 시간. 본실험에 없는 구성이다 |
| Run의 길이 | 100 s | 100 s가 기본. Pilot의 기준 a–g를 통과하면 60 s | 측정 시간. 판정이 달라지지 않을 때만 줄인다 |
| Label의 창 | 첫 행 + o부터 마지막 행까지 | `warmup_reset` 기준으로 고정 | 완료가 없는 run에는 행이 없다. 배치마다 창이 달라지면 안 된다 |
| 경계 값 | 정하지 않음 | A, B, C의 규칙. Label의 상태 | 멈춘 배치의 값을 정한다 |
| 완료 판정 | "마지막 행이 예정 끝 − 2 s 이후"가 필요 | 그 조건을 뺐다 | 멈춘 배치가 미완료로 빠지지 않게 한다 |
| SLO | 정하지 않음 | N0에서 규칙을 읽는다. 없으면 멈춘다. View별 SLO와 deadline을 저장한다 | v1에 빠져 있었다 |
| y3 | 대체 계산을 "정의 다름"으로 표시 | 같은 정의의 값만 target. 다른 값은 다른 열 | 정의가 섞이지 않게 한다 |
| 순위 | 학습 표의 배치 (`_oof.csv`) | 모든 후보 배치 (`pred_all.csv`) | 측정 실패한 1순위가 빠지지 않게 한다 |
| 예측 오차 | 단위를 정하지 않음 | 정규화 단위. 추천으로 인한 실제 차이 | 실행 전의 실제 단위 오차는 정해지지 않는다 |
| 실측 S 1위의 판정 | 다섯 조건만 | Group 평가에도 | 점수 최대화의 한계를 group에서 센다 |
| 보조 분석 | 없음 | Model set 단위 교차검증. 예측 miss rate 기준 순위 | 장비 측정 없이 두 물음에 답한다 |
| 재확인 run | 만족 배치가 있는 group 전부의 1순위 | 최초 실패 group의 배치와, 미리 뽑은 group 30개의 1순위 | 측정 시간. 답하는 범위를 사례의 확인과 1순위 판정의 변동으로 좁혔다 |
| Pilot | 58 run | 100 s run 54개와 60 s run 24개. 통과 조건에 "고정 창의 label 복원"과 "같은 정의의 y3"를 넣었다 | 단축의 검산. 긴 수집을 시작할 근거 |
| 시간 | 예산을 두지 않고 줄이지 않는다 | 위와 같이 줄였다. 약 30–49 h | 측정 시간 |
