# PRESTART_REPORT (v4.3 S단계)

작성 2026-12-08 (UTC). 지시문 사본: `04_pilot4/instruction_v4.3.md` (sha256 `37bb8e38…`).
판정 규칙은 run 전에 `04_pilot4/analyze_pilot4.py` 머리말에 적었다. 결과를 본 뒤 바꾸지 않았다.

**결론: S단계 통과 조건 8개가 모두 통과다. 4단계를 시작한다.**

## 1. S1: code와 문서

| 항목 | 값 |
|---|---|
| Commit | `457136d` (`jsa_impl`, `60e0adf` 위에 하나) "JSA v4.3 F10: per-call bg_gen records and bg_gen_end in the LLM child" |
| 바꾼 파일 | `runtime/bg_entry.py` 하나 (+20줄). `runtime/background_llm.py` 는 바꾸지 않았다. Child의 stdout이 이미 부모 log로 이어진다 |
| `ubuntu_gpu_fsrr` | `12b77b4` 그대로 |
| 평가 기준 문서 v3 | `07_predictor_v2/BoundGuard_새predictor_평가기준_20261208_v3.md`, sha256 `a1f0981c03395cf321924a3fb9a52dfb164a4e17a9776d3a8616b97e85cfad24`, 저장 2026-12-08T08:55:11Z. v1 (`1764b8e0…`) 은 그대로 있다. 내용은 실행하지 않았다 |

**F10의 내용.**

- `generate()` 호출 하나가 끝날 때마다 `[T] bg_gen` 한 줄을 찍는다. Field는 `seq`, `start_mono`, `end_mono`, `start_epoch`, `end_epoch`, `n_out`, `total_ms`, `decode_tps`, `t_decode_s`, `device`, `model`, `pid` 다.
- 시작은 (반환 시각 − engine의 `total_ms`) 다. `total_ms` 는 engine이 `model.generate()` 하나를 잰 값이다. 그래서 `bg_first_token` 의 `gen_start_mono` 와 같은 정의다.
- Loop가 끝나면 `[T] bg_gen_end` (`n_calls`, `n_out_sum`) 를 찍는다.
- `generate()` 의 인자, 호출 순서, 대기는 바꾸지 않았다. `bg_first_token` 도 그대로다.
- **`decode_tps` 와 `t_decode_s` 는 비어 있다.** `bg_entry` 는 `engine.infer()` 를 `measure_prefill` 없이 부른다. 그래서 engine이 decode 시간을 주지 않는다 (`runtime/llm_engine.py` 의 `infer`: `prefill_ms = 0`). 다른 식으로 값을 만들지 않았다. 이 값은 "확인 못 함"이다.
- 확인한 사실이 하나 있다. 7월 수집 code (repo B `model_processors.py:506`) 는 `engine.infer_stream()` 을 썼다. 그 `tokens_per_s` 는 (stream으로 받은 조각 수) / (prefill을 포함한 전체 시간) 이다. 지시문이 적은 "(출력 token 수 − 1) / decode 시간"과 다르다. `runtime/llm_engine.py` 는 두 저장소에서 같은 파일이다 (diff 없음).

## 2. S2: switch를 끈 smoke test 3회

명령은 pilot 1–3과 같다 (`analyze_pilot4.py` 머리말). 기준 log는 `12b77b4` 의 pilot 1 log다. 모든 log는 `04_pilot4/smoke/` 에 있다. 결과 파일은 `s2_result.json` 이다.

| 회 | 1 줄 수와 순서 (숫자와 부호를 가림) | 2 후보별 결정 | 3 header | 4 `[T]`/`ACCT`/`feeder_cfg`/`bg_gen` 줄 | 판정 |
|---|---|---|---|---|---|
| s2_1 | 같음 (71/71, diff 없음) | 같음 | 같음 | 0 | 통과 |
| s2_2 | 같음 (71/71) | 같음 | 같음 | 0 | 통과 |
| s2_3 | 같음 (71/71) | 같음 | 같음 | 0 | 통과 |

결정 (모든 log 같음): cand_1 advance (saturated), cand_2 commit (V ≤ ε), 끝 경로 committed cand_2.

**`backlog_slope` 의 원값.** 결정 임계값은 `qos_slope_threshold` = 0.5다. 기울기로 확정하려면 slope < −0.5여야 한다. 이 검사는 saturated가 아니고 V > ε일 때만 한다 (`boundguard.py` 의 `check_validate`).

| log | cand_1 | cand_2 |
|---|---|---|
| 기준 (`12b77b4`) | 0.43 | 0.00 |
| Pilot 3 (`60e0adf`, 1줄 다름으로 남긴 것) | −0.29 | 0.00 |
| s2_1 (`457136d`) | −0.57 | 0.00 |
| s2_2 | −0.72 | 0.00 |
| s2_3 | −0.86 | 0.00 |

- s2_1–s2_3의 cand_1 값은 임계값 −0.5의 반대쪽에 있다 (기준은 0.43). Cand_1은 세 회 모두 saturated 판정이 먼저 났다. 그래서 기울기 검사를 하지 않았다. 결정은 기준과 같다.
- 판정은 미리 적은 규칙 1–4로 했다. Pilot 3의 1회 (`60e0adf`) 는 이 판정에 넣지 않았다. 그 기록은 "1줄 다름 (측정값의 부호)"로 남긴다.

## 3. S3: 읽기 전용 확인

**1. Pilot 3의 commit.** T1–T5의 `run_manifest.json` 에서 `repo_commit` 은 모두 `60e0adfb8c9f…` 다. `run_env.json` 의 `git_tracked_dirty` 는 모두 빈 값이다 (commit되지 않은 수정 없음).

**2. Wrapper의 종료.**

- `run_scenario_jsa.py` 는 `scripts/run_scenario.py` 의 `main()` 을 부른다. 그 함수는 `subprocess.call(..., timeout=duration*6+300)` 으로 executor가 스스로 끝나기를 기다린다 (`scripts/run_scenario.py:209`). 정한 시각에 끝내지 않는다.
- Timeout은 안전장치다. Campaign의 duration은 100 (495 run) 과 60 (10 run) 이다. Timeout은 900 s와 660 s다.
- 지금까지 가장 긴 run의 wallclock은 150.6 s다 (pilot 2 R08, Q5). Pilot 4 P1 (revert, F8) 은 102.0 s다. 여유가 30 s보다 훨씬 크다. Wrapper는 바꾸지 않았다.

**3. `oracle_summary.py` 검산** (`s3_oracle_check.py`, `s3_oracle_check.json`).

- 검산 전에 v4.3 4.2에 맞춰 두 곳을 더했다. 판정 불가의 이유를 나눠 적는다 (행 수 부족, 공백, 열 없음). 마지막 행부터 `acct_final` 까지의 도착과 완료 증가를 적는다. "oracle 없음"의 이유를 셋으로 적는다 ("모든 배치가 실패", "경계인 배치가 있음", "정답 미정"). 판정 규칙은 바꾸지 않았다.
- Run 판정. 손 계산은 마지막 10 s의 행을 따로 쓴 loop로 했다.

| Run | 행 수 | 최대 공백 (s) | 손 계산 | `oracle_summary` | 같음 |
|---|---|---|---|---|---|
| Pilot 2 R13 (Q1.3 GPU Adaptive) | 11 | 1.001 | 만족 | 만족 (무손실 True) | 예 |
| Pilot 4 P5 (Q3 cccc) | 11 | 1.002 | 미충족 | 미충족 (`v_score_noreset` 68.06–68.39, 무손실 False) | 예 |

- 배치 요약과 정답 배치 규칙. 손으로 만든 다섯 조건에서 기대값과 모두 같았다.

| 조건 | 넣은 것 | 기대 = 결과 |
|---|---|---|
| X | 5/5 둘 (처리량 100, 99.5; 순위 3, 1), 3/5, 0/5, 4/5 + 판정 불가 1 | 정답 b (1% 안 동점 → 순위 1). 경계 c, 실패 d, 판정 불가 e. 1순위 만족 |
| Y | 1/5, 0/5 | oracle 없음 ("경계인 배치가 있음") |
| Z | 0/5, 0/5 | oracle 없음 ("모든 배치가 실패") |
| W | 판정 불가 1 + 미충족 4, 0/5 | oracle 없음 ("정답 미정") |
| V | 5/5 셋 (100, 98.9, 50) | 정답 k (98.9는 1% 밖). 만족 배치 최고 순위 1 |

## 4. S4: schedule, 계획, 공통 구간

**같은 후보, 다른 순서 (schedule 10개)** — `05_campaign/schedules_v43/`, 생성 script `gen_shuffle_v43.py`, 목록 `schedules_v43_index.json`.

- 예측 순서: Q3 `gggg ggcg gcgg cggg gggc`, Q5 `nnnn nnnc ncnn nncn cnnn` (tag 순서는 yolo11s, resnet50, mobilenet_v2, llama1b).
- 열 번 모두 순열이 예측 순서와 달랐다. Seed에 1000을 더한 경우는 없다.

| Rep | Seed | 순열 (0부터) | Q3 순서 | Q5 순서 |
|---|---|---|---|---|
| 0 | 20261208 | [3,0,2,1,4] | cggg gggg gcgg ggcg gggc | nncn nnnn ncnn nnnc cnnn |
| 1 | 20261209 | [0,3,1,4,2] | gggg cggg ggcg gggc gcgg | nnnn nncn nnnc cnnn ncnn |
| 2 | 20261210 | [0,3,1,2,4] | gggg cggg ggcg gcgg gggc | nnnn nncn nnnc ncnn cnnn |
| 3 | 20261211 | [2,4,0,1,3] | gcgg gggc gggg ggcg cggg | ncnn cnnn nnnn nnnc nncn |
| 4 | 20261212 | [3,0,1,4,2] | cggg gggg ggcg gggc gcgg | nncn nnnn nnnc cnnn ncnn |

- `check_schedules.py`: 계획 515개와 pilot 10개, 모두 525개를 확인했다. FAIL 0이다. 섞은 10개는 stable 블록, burst 블록, 후보의 집합이 주 실험과 같고 순서가 다르다 (`s4_shuffle_check.json`).
- 기존 `05_campaign/schedules/` 는 바뀌지 않았다 (생성 전후 sha256 목록이 같다).
- 계획: `campaign_plan.json` 에 묶음 3의 끝에 10개를 더했다. 모두 515개다 (묶음 1: 155, 2: 320, 3: 40). 중복 0이다. 앞의 505개는 v4.1의 사본 (`campaign_plan_v41_505.json`) 과 같다 (`run_campaign_jsa.py check` 통과).

**공통 구간** (`05_campaign/common_window.json`). Schedule과 고정 상수만으로 계산했다. 전환 시간은 0, T_v는 3 s다. 식과 대입값은 파일에 있다.

| Scenario | 가장 이른 끝 (− t0, s) 의 주요 값 | W (s) | W를 정한 경우 |
|---|---|---|---|
| Q1.3 GPU, Q1.3 NPU | Static 100, Stop-restart 89, Adaptive 85, BoundGuard 확정 115, BoundGuard revert 64 | 64 | BoundGuard, Oracle-first의 revert (평가 4개) |
| Q3, Q5 | Static 100, Stop-restart 87, Adaptive 85, BoundGuard revert 64, 순위 없는 탐색 revert 67, 섞은 순서 revert 64 | 64 | BoundGuard, 섞은 순서, Oracle-first, N_cand 5의 revert |
| Q6, §4b, Q4 | A revert 52, A 소진 55, BoundGuard revert 64, C revert 67, B, Adaptive 85 | 52 | A의 revert (즉시 넘김) |
| C3 NPU 0.70 | BoundGuard 확정 또는 revert 53 | 53 | 둘 다 |

## 5. S5: pilot 4차 통과 판정

모든 run은 `457136d` 에서 돌렸다. Dirty 없음, switch 셋과 `HF_HUB_OFFLINE=1` 이 `run_env.json` 에 있다. 다섯 run 모두 첫 시도에 유효였다. 다시 돌린 run은 없다. 결과 파일은 `pilot4_analysis.json` 이다.

| Run | 경로 | Wallclock (s) | 마지막 행 − 예정 끝 (s) |
|---|---|---|---|
| P1 Q3 진단 schedule | revert (cand_2로) | 102.0 | +10.600 |
| P2 Q3 주 실험 | 확정 cand_5 | 96.9 | −0.898 |
| P3 Q5 주 실험 | 확정 cand_2 | 150.4 | −0.298 |
| P4 Q1.3 GPU Stop-restart | 고정 길이 | 107.0 | −0.935 |
| P5 Q3 전수 측정 cccc | 고정 길이 | 117.8 | −0.119 |

| 번호 | 내용 | 결과 | 판정 |
|---|---|---|---|
| 1 | P1 revert와 LLM 이동 | 경로 revert. `revert_llm_move_needed` 예. Revert 구간에 부모 `bg_sync_start`, `bg_sync_ready`, child `outcome=loaded` 가 있다. 목표 장치 gpu의 `bg_first_token` 이 있다. `placement_check` 는 revert 직후 match, run 끝 match (vision gpu/gpu/cpu, LLM gpu) | 통과 |
| 2 | P2 결정 순서 | cand_1 skip, cand_2–4 reject, cand_5 commit. 7/29와 같다 | 통과 |
| 3 | P1–P5 완료 판정 | 다섯 모두 유효. `v34_reasons`, `llm_reasons` 없음 | 통과 |
| 4 | `bg_gen` 기록 | 아래 표 | 통과 |
| 5 | P3 NPU 손 검산 | 아래 표 | 통과 (decode 부분은 확인 못 함) |
| 6 | P4 재시작 | `n_exec_start` 3. 계정 합 검사 통과 (전환 합 0 = `acct_final` 0). 아래 주 참고 | 통과 |
| 7 | P5 run 판정 | 손 계산 미충족 = `oracle_summary` 미충족 | 통과 |
| 8 | S2 3회 | 3/3 통과 | 통과 |

**항목 4: child별 `bg_gen`** (순번 1..n에 빠짐 없음. 첫 `bg_gen` 과 `bg_first_token` 의 시작과 끝 차이는 모두 0.000 s다).

| Run | Child (pid, 장치) | `bg_gen` 줄 | `bg_gen_end` 의 `n_calls` 일치 |
|---|---|---|---|
| P1 | 572190 gpu | 95 | 예 |
| P1 | 573014 cpu | 1 | 예 |
| P1 | 573222 gpu (revert 뒤) | 100 | 예 |
| P2 | 573960 gpu | 94 | 예 |
| P2 | 574832 cpu | 5 | 예 |
| P3 | 575800 npu | 9 | 예 |
| P3 | 576721 cpu | 11 | 예 |
| P5 | 580428 gpu | 72 | 예 |
| P5 | 581078 cpu | 8 | 예 |

- 모든 child에 `bg_gen_end` 가 있었다. 모든 child에 "decode 시간 없음" 표시가 붙는다.

**항목 5: P3 NPU 세 줄** (pid 575800).

| seq | 시작 mono | 끝 mono | 끝 − 시작 (s) | `total_ms` | `n_out` | 길이 일치 (≤ 0.002 s) |
|---|---|---|---|---|---|---|
| 2 | 1220404.194 | 1220407.267 | 3.073 | 3073 | 64 | 예 |
| 5 | 1220413.379 | 1220416.601 | 3.222 | 3222 | 64 | 예 |
| 9 | 1220425.899 | 1220429.064 | 3.165 | 3164 | 64 | 예 |

- `t_decode_s` 가 없어서 (`n_out` − 1) / `t_decode_s` 검산은 "확인 못 함"이다. 미리 적은 규칙대로 통과 조건에서 뺐다.

**항목 6의 주.** P4에서 재시작은 두 번 있었다 (`restart_start` / `restart_done` 2쌍, `n_exec_start` 3). 두 재시작에서 버린 output queue 결과와 옛 queue의 잔량은 모두 0이었다. `[ACCT_FINAL]` 의 retired 목록에 kind `restart`, n 0인 queue가 view1–3마다 4개 있다. `[T] xfer_lost where=restart_outq` 줄은 n이 0이면 찍히지 않는다. 그래서 **0이 아닌 재시작 유실이 전환에 붙는 경로는 이번 run으로 확인하지 못했다.** Campaign에서는 judge의 합 검사가 run마다 이 대조를 한다. 다르면 "계측 실패"가 된다. 종류별 첫 run 관문 ("Stop-restart (재시작 있음)") 이 그 첫 run에 걸린다.

## 6. `bg_gen` 으로 낸 값

| Run | 장치 | 호출 수 | 호출 길이 중앙값 (s) | 출력 token 합 | 장치에 있던 구간의 token/s | 부하 증가 뒤 끝난 호출의 token 합 | `decode_tps` |
|---|---|---|---|---|---|---|---|
| P1 | gpu | 195 | 0.418 | 12480 | 127.69 | 9664 | 확인 못 함 |
| P1 | cpu | 1 | 10.604 | 64 | 6.04 | 64 | 확인 못 함 |
| P2 | gpu | 94 | 0.383 | 6016 | 162.96 | 3264 | 확인 못 함 |
| P2 | cpu | 5 | 10.669 | 320 | 6.13 | 320 | 확인 못 함 |
| P3 | npu | 9 | 3.138 | 576 | 20.56 | 320 | 확인 못 함 |
| P3 | cpu | 11 | 10.481 | 704 | 6.16 | 704 | 확인 못 함 |
| P5 | gpu | 72 | 0.337 | 4608 | 174.23 | 1600 | 확인 못 함 |
| P5 | cpu | 8 | 10.554 | 512 | 6.14 | 512 | 확인 못 함 |

- "장치에 있던 구간의 token/s"는 그 장치의 첫 호출 시작부터 마지막 호출 끝까지로 나눈 값이다. 3.9의 공통 구간 값이 아니다. 공통 구간 값은 5단계에서 낸다.
- 모든 호출의 `n_out` 은 64였다 (`max_new_tokens` 64).

## 7. 새로 확인된 사실

1. Engine이 decode 시간을 주지 않는다. 그래서 4단계의 y3 (학습 정의) 는 3.10의 대체 계산 (호출별 `n_out` / 호출 길이의 평균, "정의 다름 (prefill 포함)") 으로 낸다. 7월 수집 code의 `tokens_per_s` 도 prefill을 포함한 값이었다 (1절).
2. P1의 revert: `bg.sync` 11.463 s, vision hot-swap 0.202 s, E3 38.080 s, L 8.659 s. GPU의 첫 token은 `revert_start` 뒤 +12.006 s였다. Pilot 3 T1은 11.403 s, 0.224 s, 38.038 s, +11.931 s였다.
3. P1의 CPU child는 호출 1회 (10.604 s) 를 끝낸 뒤 멈췄다. CPU child를 멈출 때 진행 중인 `generate()` 를 기다리는 것과 맞는다 (3.7).
4. P1의 실제 끝은 예정 끝보다 10.600 s 늦었다 (F8, 3.7). 예정 끝의 정의는 그대로다.
5. P3 (Q5) 는 cand_2 (`nnnc`, LLM CPU) 에서 첫 평가로 확정했다 (k 1). L은 26.131 s다.
6. P5 (Q3 all-CPU) 는 미충족이다. 마지막 10 s의 `v_score_noreset` 은 68.06–68.39였다.
7. Run별 도착 비 ("부하 증가 뒤 전체", schedule 기준): P1–P3, P5는 0.9999–1.0002. P4는 1.0169 (세 view). P4의 값은 재시작 공백을 rate 0으로 둔 schedule 기준이다. `feeder_cfg` 기준 (3.8) 은 5단계의 `export_load.py` 에 더한다. 지금 script에는 아직 없다.
8. GPU LLM은 run 하나에 `bg_gen` 줄을 약 100–200개 남긴다.

## 8. 4단계 준비 (S단계 뒤, 시작 전)

- 실행 driver `run_campaign_jsa.py` 에 `campaign` 명령을 더했다. 4.6과 4.7의 규칙을 넣었다.
  - `run_id` 당 3회 시도 뒤 "미완료"로 두고 계속한다. 미완료 20개면 멈춘다.
  - 전수 측정 run의 판정 재시도 1회. 상태 ("필요 없음", "대기", "끝남") 와 SLO 판정을 완료 판정과 다른 field로 적는다. 재개 때 "대기"를 다시 돌린다.
  - 종류별 첫 run 관문. 같은 scenario에서 `load FAILED` 가 연속 2번이면 멈춘다.
  - 묶음마다 장비를 확인하고, 묶음의 첫 run에서 switch 넷과 commit을 확인한다.
  - 묶음 2가 끝나면 `oracle_summary.py` 로 정답 배치를 정한다. 그다음 `gen_oracle_v43.py` 로 schedule을 만들고 (`schedules_v43/`), `check_schedules` 를 통과시키고, 계획에 더한 뒤 묶음 3을 이어 돌린다.
  - 가짜 결과로 이 흐름을 시험했다. 3회 실패 → 미완료, 판정 재시도 성공과 실패, 재개 때 건너뛰기를 확인했다.
- `judge.py` 에 4.7의 `bg_gen` 규칙을 더했다 (`llm_rules`). F10 이전 commit의 run에는 적용하지 않는다.
- 시작 명령: `run_campaign_jsa.py campaign --plan 05_campaign/campaign_plan.json --state 05_campaign/campaign_state.jsonl --out-root 05_campaign/runs --expect-commit 457136d --add-env FSRR_REVERT_BG_SYNC=1`.
- 시작할 때 실행과 집계 script의 sha256을 `05_campaign/campaign_code_sha256.txt` 에 적는다.

## 9. 확인한 것

- `jsa_impl` HEAD `457136d`, tracked 파일 수정 없음. `ubuntu_gpu_fsrr` `12b77b4`.
- `12b77b4..457136d` 에서 바뀐 파일은 허용된 6개뿐이다 (`adaptive_deploy.py`, `boundguard.py`, `runtime/background_llm.py`, `runtime/bg_entry.py`, `unified_viewer.py`, `view_handlers.py`).
- 보호된 경로는 tracked 변경이 없다. 새 산출물은 `jsa_rerun/` 과 실행기가 쓴 `results/performance_*.json` 뿐이다.
