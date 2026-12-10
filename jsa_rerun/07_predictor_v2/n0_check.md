# N0: 시작 조건과 읽기 전용 확인 (수집 지시문 v5 4절)

- 작성: 2026-12-09. 장비를 쓰지 않았다. 숫자는 `n0_values.json` 과 `design/conditions.json` (script `n0_checks.py`) 과 아래 명령 출력에서 왔다.
- 결과: **15개 항목 모두 멈출 조건에 걸리지 않았다.** N1로 간다.

| 번호 | 결과 |
|---|---|
| 1 | 통과. `REPORT_v3.md` 있음. Campaign process 0개. `campaign_state.jsonl`: 묶음 1 완료 153 + 미완료 2, 묶음 2 완료 320, 묶음 3 완료 80 |
| 2 | 통과. HEAD `457136d1674ecbe56e649978545d58dd4f52f325`. 유효 run 553개의 `run_env.json` commit도 모두 이 값. Tracked 변경 0. Untracked: `jsa_rerun/`, `results/` 아래 648개 (campaign 등이 남긴 `performance_*.json`), 최상위 `배치검증_명세서_20260930.docx` 1개 |
| 3 | 통과. 아래 |
| 4 | 통과. `design/conditions.json`. 아래 표 |
| 5 | 통과. 아래 |
| 6 | 적음. 아래 |
| 7 | 통과. 아래 |
| 8 | 통과. 아래 |
| 9 | 적음. 빼는 배치 없음 |
| 10 | 통과. **경우 3**. 아래 |
| 11 | 통과. 아래 |
| 12 | 통과. 아래 |
| 13 | 적음. 아래 |
| 14 | 받는 것으로 보임. N2가 확인한다 |
| 15 | **성립하지 않음 → 도착 확인에 경우 나를 쓰지 않는다 (가만 쓴다).** 아래 |

## 3. 평가 기준 v7 저장

- `07_predictor_v2/BoundGuard_새predictor_평가기준_20261209_v7.md`. sha256 `e9614e7b121eff46035eb97eae786e825a9e84ba867eccf6da6c0cd2c85b33f8` (받은 파일과 같다). 저장 시각 2026-12-09T05:33:44Z. 읽기 전용 (444) 으로 두었다.
- 그 시각에 `06_results/oracle.md` 가 이미 있었다 (수정 시각 2026-12-09 12:23:46 KST = 03:23:46Z). 평가 기준은 v5부터 그 결과가 나온 뒤에 쓴 판이다.
- 이전 판 (`…_20261208.md`, `…_20261208_v3.md`) 은 그대로 있다.
- 수집 지시문 v5도 `instruction_v5.md` 로 저장했다. sha256 `0aee6ad599df04cdf28f430e0181d955bd617a5be51e558316cee4b5dc4d78ff`.

## 4. 다섯 조건 (`design/conditions.json`)

| 조건 | platform | model (view 순서) | 조건 B rate | stable rate | buffer | background | 배치 수 |
|---|---|---|---|---|---|---|---|
| Q1.3 GPU | cpu-gpu | yolo11s, resnet50, mobilenet_v2 | 45, 45, 45 | 25 | 2 | 없음 | 8 |
| Q1.3 NPU | cpu-npu | yolo11s, resnet50, mobilenet_v2 | 45, 45, 45 | 25 | 2 | 없음 | 8 |
| Q3 | cpu-gpu | yolo11s, resnet50, mobilenet_v2 (+ llama1b) | 80, 80, 80 | 25 | 12 | llama1b, infps 2, `--background` | 16 |
| Q5 | cpu-npu | yolo11s, resnet50, mobilenet_v2 (+ llama1b) | 80, 80, 80 | 25 | 12 | llama1b, infps 2, `--background` | 16 |
| Q4 | cpu-gpu | yolo11x, yolo11l, yolo11m, resnet50 | 90, 90, 90, 90 | 25 | 300 | 없음 | 16 |

- 조건 B rate 16개 값: 45가 6개, 80이 6개, 90이 4개. 중앙값 r_ref = **80**. 지시문의 값과 같다.
- Background LLM은 다섯 조건에서 llama1b 하나다. GPU는 Q3, NPU는 Q5의 설정을 쓴다 (`max_new_tokens` 64 = executor 기본값).

### Buffer의 결정 (사용자 결정, 수집 전)

- **지시문 3.1의 규칙 ("그 platform의 실험 조건들이 쓰는 값. 조건마다 다르면 가장 많이 쓰인 값") 이 동률이라 값이 정해지지 않았다.** GPU 조건은 2 (Q1.3 GPU), 12 (Q3), 300 (Q4) 가 하나씩이다. NPU 조건은 2 (Q1.3 NPU), 12 (Q5) 가 하나씩이다. 주 실험의 scenario (GPU: 2, 12, 12, 2, 300) 로 세어도, 주 실험 run 수 (GPU 45 대 45, NPU 20 대 20) 로 세어도 2와 12가 동률이다.
- 까닭: buffer는 SLO 판정에 영향을 준다. Buffer 2에서는 과부하가 queue-full drop으로 나타나 평가용 V가 낮게 유지된다. 12와 300에서는 latency로 나타난다. 그래서 규칙을 새로 만들지 않고 사용자에게 물었다.
- **사용자 결정 (2026-12-09, 수집 전, 결과 없음): E-group은 그 조건의 buffer를 그대로 쓴다 (E_Q1.3 GPU와 NPU 2, E_Q3와 E_Q5 12, E_Q4 300). N-group은 두 platform 모두 12다.** 12는 두 platform에 모두 있는 LLM 조건 (Q3, Q5) 의 값이다.
- Buffer는 feature 37개에 들어 있지 않다 (8번). 그래서 group마다 buffer가 다르다는 사실 (E-group) 을 보고의 "원고에 밝힐 사실"에 넣는다.
- Buffer 2인 E-group (E_Q1.3 GPU, E_Q1.3 NPU) 은 SLO 판정 옆에 무손실 여부를 반드시 함께 낸다. Drop이 있는데 "만족"으로 나온 배치의 수를 적는다.

## 5. SLO

- 다섯 조건이 쓰는 schedule (주 실험과 전수 측정, 조건마다 10–18개) 의 모든 vision view가 `slo_ms` 15다 (`n0_values.json` item5).
- 평가용 V: `unified_viewer.py:2030-2032` (`v_score_noreset`) 와 `:1990-1996` (`v_score`). `slo_ms` 가 있으면 그 값을 L_SLO로 쓴다. 없으면 `1000/infps`.
- `late_cum`: `view_handlers.py:199-205` (`_acct_complete`) 가 `_deadline_ms` (`view_handlers.py:250-259`) 를 쓴다. 같은 규칙이다 (`slo_ms` 가 있으면 그 값, 없으면 `1000/infps`).
- 따라서 두 값이 모두 15 ms다. 7월 학습 label의 deadline은 `1000/infps × 3` 이었다 (`REPORT_v3.md` 4절). 이 점이 다르다.
- 15가 아닌 view가 없다. 멈추지 않는다.

## 6. `cand_1` 이 burst 배치와 같았던 전수 측정 run

- 해당 run은 25개다 (Q1.3 GPU `ccc`, Q1.3 NPU `ccc`, Q3 `gggg`, Q5 `nnnn`, Q4 `gggg`, 각 5회). 모두 유효 시도가 있고, 경로는 모두 `fixed` 다.
- `cand_1` 구간의 행 수: 74 또는 75. `skip` event 0개. `cand_1` 의 event는 `apply_start`/`apply_done` (scope=combo), `rate_change`, `cand_timeout`, `placement_check` 다. View 단위 `apply_start` 는 0개다.
- Rate가 같아도 `rate_change` 는 combo마다 찍힌다. 판정 기록의 모양만 읽었다. SLO 판정과 측정값은 쓰지 않았다.

## 7. Schedule 생성

- 전수 측정 schedule은 `scripts/generate_schedules.py` 의 `emit_combo()` 로 만들었다 (`05_campaign/gen_schedules_jsa.py` 가 import). 이 함수는 (이름, 배치, model 목록, rate, 생성 model) 을 받으므로 임의의 (model set, rate, 배치) 의 block을 만든다. 길이는 schedule이 아니라 run 인자 (`--combo-duration`) 다.
- 새 script `gen_schedules_v2.py` 는 이 함수만 부른다. `exh_q3_misprediction_gggc.yaml` 의 세 block을 (배치, rate) 로 다시 만들어 대조했다. **같다** (`item7_regen_equal: true`).
- `emit_combo()` 는 rate를 그대로 적는다 (`infps: 33.75`). Feeder는 `float(infps)` 로 읽는다 (`view_handlers.py:563`, `:583`, `:727`, `:757`). 정수로 반올림하지 않는다.

## 8. Feature 함수와 LLM의 표현

- 학습 (`475a208`): `analysis_common.load_dataset()` → suite의 `featurize_window(window, S, infps_map)`. infps는 collection schedule에서 `(model, device)` 별로 읽는다 (`_build_infps_lookup`).
- Ranking (`01_rankings_gkf/regen_rankings_gkf.py` → `rankings/generate_rankings.generate()` → `DeployPredictor.predict_best_combination()`): suite의 `featurize_from_combo(S, combo)`. infps는 combo의 값이다.
- 두 함수 모두 view마다 `_view_features(model, device, infps, S)` 를 만들고 `_aggregate()` 로 합친다 (`xgboost_model/deploy_selector_xgb_suite.py:250-294`). 열은 `views.{sum,mean,max}.<12개>` 와 `views.count.views` 의 37개다. 순서는 `gkf_cpu_{gpu,npu}_features.json` (두 파일 sha256 `79e34d26…` 같음).
- **LLM의 표현.** View 하나로 들어간다. `view.is_llm` = 1, `view.is_vision` = 0, `view.exec_*` 는 장치, static 값 (`infer`, `load`, `tokens_per_s`) 은 그 장치의 profile 값이다. `view.infps` 는 schedule의 값이다. 조건 B ranking의 llama1b는 infps 2다 (`regen_rankings_gkf.py` `COND_B`). 새 수집의 background도 infps 2다. 7월 collection의 llama1b infps는 0.138–0.414였다.
- Static profile: `xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json` (sha256 `7fec0eea…`). P6 scratch 사본과 같다.
- **Buffer는 feature에 없다.** 37개 열 어디에도 buffer나 queue 길이가 없다. Feature는 model, 장치, static profile, infps만으로 정해진다. 그래서 buffer만 다른 두 group은 feature가 같다. 이번 설계에서는 E-group마다 buffer가 다르다 (2, 12, 300). 보고의 "원고에 밝힐 사실"에 넣는다.

## 9. 배포 code가 실행 전에 빼는 배치

- `rankings/generate_rankings.py` `enumerate_placements()`: model마다 [cpu, 가속기] 의 모든 조합 (`itertools.product`) 을 만든다. `DEVICE_CONSTRAINTS` 를 적용하지 않는다 (code 주석: runtime도 적용하지 않는다).
- `DeployPredictor.predict_best_combination()`: static profile이 없는 model이 있으면 멈춘다 (`ValueError`). 배치를 빼지는 않는다.
- 따라서 빼는 배치는 없다. 2^n개 모두 후보다.
- 참고: ranking code는 예측값을 다시 정규화하지 않는다. Booster 출력을 [0, 1] 로 clip한 값으로 `score_combo()` 를 계산한다 (`deploy_selector_xgb_suite.py:681-697`, `:711-731`).

## 10. 학습 code의 입력, 재학습 방법, fold, CPU에 놓인 LLM의 y3

- **입력.** `analysis_common.load_dataset(platform)` 이 `full_collection_540/cpu_{gpu,npu}/performance_{gpu,npu}_full540.json` (창 목록) 과 `schedules/collection/collect_cpu_{gpu,npu}.yaml` (infps) 을 읽는다. 창마다 `models` (view별 model, execution, `throughput_fps`, `tokens_per_s`), `derived.deadline_miss_rate`, `workload`, `rate_factor`, `combination` 이 있다. 새 형식은 이 모양이 아니다. N4에서 같은 (X, Y_raw, M) 을 메모리에 만드는 adapter를 쓴다.
- **재학습 방법 (P6).** `git archive 475a208` 을 scratch에 풀고 `analysis_common.py` 의 `ROOT` 한 줄만 바꿔 `train_groupkfold.main()` 을 그대로 돌렸다. `OMP_NUM_THREADS=4`. 결과 file 28개가 repo B의 gkf file과 byte 단위로 같았다 (`03_predictor_check/predictor_data_check.md` P6).
- **Fold model과 fold 찾기.** `train_groupkfold.run_platform()` 이 `gkf_cpu_<pl>_<target>_fold<k>.json` 을 쓴다. Fold k model은 fold ≠ k인 행으로 학습했다. Group의 fold는 `assign_group_folds()` (group `(models, rate_factor)` 를 정렬해 `RandomState(42).permutation` 으로 돌려 나눈다) 로 정해지고, `groupkfold_<pl>_metrics.json` 의 `group_to_fold` 와 `_oof.csv` 의 `fold` 열에 남는다.
- **정규화.** `_normalize_targets()` (suite `:425-476`). Group 키 `(models, workload, rate_factor)`. y1, y3는 group 최대로 나눈다. y2는 group 안 min-max. `y3_valid` 가 거짓인 행도 정규화에 들어간다.
- **CPU에 놓인 LLM의 y3.**
  - 7월 학습 표: `featurize_window()` 가 LLM view의 `tokens_per_s` 를 그대로 y3에 넣는다. `y3_valid` 는 LLM이 가속기에 하나라도 있을 때만 참이다 (`:307-329`). 7월 표에서 `y3_valid` 가 거짓인 생성 행은 platform마다 12개다. 그 행의 y3 원값은 12개 모두 0이고, 정규화 값도 0이다 (빈칸이 아니라 값 0).
  - 학습 code: y3 booster는 `y3_valid` 인 행으로만 학습한다 (`train_groupkfold.py` `valid = y3_valid if tag == "y3"`). 그 행은 y3 학습에서 빠진다. 예측은 모든 held-out 행에 낸다 (commit message: "y3 fold boosters train on y3_valid rows only but predict every held-out row").
  - Ranking code: `combo_has_generative()` 는 set에 LLM이 있는지만 본다. LLM이 CPU인 후보에도 `β·ŷ3` 를 더한다. 그 후보의 y3 항을 따로 정하는 규칙이 없다.
  - **판정: 경우 3** (평가 기준 v7 2절). 경우 1이 아니다 (ranking code에 별도 규칙 없음). 경우 2가 아니다 (표에 0이 있지만 학습에서 뺐다). 그래서 LLM이 CPU인 후보에는 학습 규칙의 y3 target이 없다. 평가 기준 2절의 "경우 3일 때"를 따른다 (y3 항을 0과 1로 두고 1위가 같은지 본다). 멈추지 않는다.
  - 새 학습 표도 7월 방식 그대로 둔다. `y3_valid` 가 거짓인 행의 y3 열에는 `y3_measured` (창 안 호출이 없으면 0) 를 넣고, y3 학습에서는 뺀다.

## 11. `warmup_reset`, 예정 관측 종료 시각, `[ACCT_FINAL]`

- 전수 측정 유효 run 320개 모두에 `warmup_reset` 이 있다. 찍는 곳: `unified_viewer.py:1569` (`_begin_measurement_window`). 첫 combo의 `apply_done` 약 5 s 뒤다.
- 예정 관측 종료 시각: `06_results/export_phase_times.analyze()` 의 `planned_end_mono`. 경로가 `fixed` 면 마지막 combo의 `apply_done` + min(`timer_s`, `run_s`) 다. Wrapper (`run_scenario_jsa.py`) 는 같은 정의를 `run_env.json` 의 `planned_end_rule` 에 적는다. Process의 끝은 `run_manifest.json` 의 `finished_utc` (초 단위) 와 `[ACCT_FINAL]` 줄의 시각으로 읽는다.
- `[ACCT_FINAL] <epoch> <mono> <json>`. json 최상위: `frozen_epoch`, `frozen_mono`, `views`, `xfer_active_at_final`, `xfer_active_at_freeze`. View마다: `arrived`, `done`, `late`, `qfull`, `policy`, `xfer_lost`, `xfer_lost_run`, `retired`, `retired_residual`, `qlen_end`, `outq_end`, `gap`. 값은 freeze 시점 (`frozen_mono`) 의 누적이다 (`boundguard.py:990-1033`).
- 참고: `metrics.csv` 행은 그 tick의 vision fps 합이 0이면 쓰이지 않는다 (`unified_viewer.py:1957`, `:2076`).

## 12. `bg_gen` 줄과 y3의 식

- 형식: `[T] <epoch> <mono> bg_gen side=child model= device= seq= start_mono= end_mono= start_epoch= end_epoch= n_out= total_ms= decode_tps= t_decode_s= pid=`. 끝에 `bg_gen_end … n_calls= n_out_sum=` 이 있다.
- 출력 token 수 `n_out`, 호출 길이 `total_ms` (와 시작/끝 시각) 가 있다. `decode_tps` 는 campaign의 모든 호출에서 비어 있다.
- `06_results/aggregate_v43.py` `llm_summary()` 의 식: `n_out / (total_ms / 1000)` ("정의 다름 (prefill 포함)"). 같은 식을 쓴다.
- 참고: 호출은 쉬지 않고 이어진다 (예: GPU에서 100 s에 260회). Schedule의 infps 2는 feature에만 들어간다.

## 13. LLM model, feeder rate, `n_copies`

- Registry의 생성 model: `llama1b` (llm), `qwen2_vl` (vlm). 다섯 조건은 llama1b만 쓴다. 새 수집도 llama1b만 쓴다.
- Feeder rate: 실수 (`float(infps)`), interval = 1/rate.
- `n_copies`: `scripts/run_scenario.py` 가 `FSRR_RATE_REPLICATE=1` 을 준다. 그때 한 번에 넣는 수는 `int((now − last_ts) / interval)` 이고, `last_ts` 는 정수 개의 interval만큼 나아간다 (`view_handlers.py:647-657` video, `:819-825` image). Video feeder는 source frame (≈1/30 s) 마다, image feeder는 5 ms loop마다 돈다. `feeder_cfg` 줄의 `n_copies` 는 `max(1, ceil(rate × src_interval))` 로 적는다 (`view_handlers.py:231-247`).

## 14. 첫 block부터 LLM을 CPU에 두는 schedule

- `BackgroundManager.sync()` (`runtime/background_llm.py:66-99`) 는 combo마다 원하는 장치를 받아, 없으면 그 장치로 child를 시작한다. 첫 combo도 같은 경로다 (`boundguard.py:370-377`, 모든 early return 앞). `runtime/bg_entry.py` 는 `--device cpu` 를 받는다.
- Campaign에서 CPU로 LLM child를 시작한 것은 154번이다 (모두 run 중간의 이동). 모두 `outcome=ready`, 3.003–3.509 s다.
- 첫 block부터 CPU인 run은 campaign에 없다. 받는 것으로 보인다. N2 통과 조건 1번이 확인한다.

## 15. Feeder의 상한

- `FSRR_RATE_REPLICATE=1` 에서 feeder는 `n_copies = int((now − last_ts) / interval)` 개를 한 번에 넣고 `last_ts += n_copies × interval` 로 나아간다 (`view_handlers.py:647-657`, `:819-825`). `n_copies` 에 상한이 없다.
- 그래서 feeder thread가 멈췄다가 (예: `video_queue.get` 대기, GIL) 다시 돌면, 밀린 시간만큼을 한 번에 몰아서 넣는다. 누적 도착은 시작부터의 설정 rate × 시간 + 1을 넘지 않지만, 짧은 구간 하나에서는 설정 rate × 길이 + 상수를 넘을 수 있다.
- **"어떤 구간에서도 도착 수 ≤ 설정 rate × 길이 + 상수" 가 code로 성립하지 않는다. 도착 확인에 경우 나를 쓰지 않는다. 경우 가만 쓴다.** `design.json` 의 `arrival_check_case_b_allowed: false` 로 적는다. 결과를 본 뒤에 바꾸지 않는다.
- 결과: 모든 view가 멈춰 행이 없는 run은 정지 확인을 받지 못하고 "판정 불가"로 남는다. 그 수를 따로 적는다 (평가 기준 2절).
