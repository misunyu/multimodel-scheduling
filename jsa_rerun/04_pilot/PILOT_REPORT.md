# 3단계 pilot 보고 (v3.1)

작성 2026-12-07. Pilot 10 run을 돌리고 여기서 멈춘다. 4단계는 시작하지 않았다.

| 항목 | 위치 |
|---|---|
| 1단계 보고 | `jsa_rerun/03_offline/offline_report.md` |
| 구현 | branch `jsa_impl`: `bae4117`, `bb46836` (local commit, push 안 함) |
| Pilot 계획과 상태 | `04_pilot/pilot_plan.json`, `04_pilot/pilot_state.jsonl`, `04_pilot/pilot_driver.log` |
| Pilot run | `04_pilot/runs/20261207T12*_jsa1p*` (10개) |
| 판정 계산 | `04_pilot/analyze_pilot.py` → `04_pilot/pilot_analysis.json` |
| 시간 추정 | `04_pilot/time_inputs_0729.json`, `04_pilot/time_estimate.json` |

## 1. `offline_report.md` 요약

- 1-1: 서로 다른 조건은 다섯 개다 (Q1.3 GPU = §4b, Q1.3 NPU, Q3 = Q6, Q5, Q4). Schedule 본문과 run 설정이 같다.
- 1-2: Q1.5, C3 모든 묶음이 "1위 동일" 이다. Q1.1과 `c3mustar_*` 는 "ranking 미사용" 이다.
- 1-3: 88개 run 모두 `deadline_ms` 15.00이다. 잠정값과 같다.

  | Cell | Reset 포함 drop | Miss (마지막 행) | Miss (reset 포함) |
  |---|---|---|---|
  | GPU Stop-restart β_B=0.5 | 250.2 | 0.1957 | 0.2293 |
  | NPU Stop-restart β_B=0.5 | 141.0 | 0.1996 | 0.2242 |

  나머지 22개 cell은 두 방식이 같다.
- 1-4: Warm-up reset은 mode 1, Static에서 run당 1번 (stable 안) 이다. Stop-restart는 Q1.3, Q1.5에서 3번, Q3, Q5에서 1번이다.
  - Q3, Q5 Stop-restart는 정지와 재시작을 한 번도 하지 않았다 (배치가 같아 in-place).
  - 7/29 run에서 reset이 검증 구간에 들어간 경우는 없다.
  - Q1.5 Stop-restart를 reset 없이 다시 계산하면 strict t_r이 0–2 s 늦다.
- 1-5: −6 종료 16 run 모두 마지막 필수 기록 뒤에 끝났다.
- 1-6: 경로 다섯 개와 method별 필수 event, 예정 관측 종료 시각 규칙을 표로 만들었다. 7/29 155 run의 잔차는 −2 ~ 0 s다 (§4b A의 2 run만 −4 s, 이유는 보고서에 적었다).
- 1-7: 탐색 경로의 timer는 모두 Qt main thread다. `bg.sync` 는 후보 timer를 걸기 전에 끝나므로 후보 시간에 들어가지 않고 그 앞에 더해진다.
  - Revert는 `bg.sync` 를 부르지 않는다. LLM은 마지막 후보의 배치에 남는다.
- 1-8: 주 실험의 burst 배치는 7개 scenario 모두 7/29와 같다.

## 2. 통과 항목 판정

| 번호 | 내용 | 판정 | 근거 |
|---|---|---|---|
| 1 | P1 event 순서, `metrics.csv` 열 | 통과 | 결정 순서가 7/29 q3 BoundGuard 5 run 모두와 같다 (skip, saturated ×3, cand_5 확정). Header가 같다 |
| 2 | P2–P4, P9 필수 event | **실패** | P4: `bg_sync_ready side=child` 1개 < LLM 시작 2번. 3절 (a) |
| 3 | P2–P4 구간 합 차이 ≤ 0.1 s, 겹침 없음 | **실패** | P2 0.105 s, P3 0.128 s. 검증 구간이 서비스 시작보다 먼저 시작했다. P4는 위반이 없어 계산할 수 없다. 3절 (c) |
| 4 | P2–P4 (epoch − monotonic) 일정, `bg.sync` 부모·child 시각 | 통과 | 세 run 모두 변동 1 ms. P2, P4는 부모와 child 줄이 모두 있다. child − 부모 = 0.0 ms. P3은 LLM이 없다 |
| 5 | P2–P9 계정 식 (차이 ≤ 처리 중 3개) | **실패** | 9 run 중 6 run에서 위반. 3절 (d) |
| 6 | P2–P4 warm-up 3 s 뒤 `v_score_noreset` = `v_score` | **실패** | P2 0/73, P4 0/124 행이 다르다. P3은 4/74 행이 다르다 (최대 차이 0.006). 3절 (e) |
| 7 | P6 `qfull_cum` ≥ reset 전 `drop_count` | 통과 | Reset 행 직전 `drop_count` 219, 같은 행 `qfull_cum` 219. 모든 행에서 `qfull_cum` ≥ `drop_count` |
| 8 | P3, P9 완료 판정 유효 | 통과 | P3 유효 (revert 경로, 마지막 행 − 예정 끝 = −0.8 s). P9 유효 (소진 후 현재 유지, −0.53 s) |
| 9 | `check_schedules.py` | 통과 | 515 run 검사, FAIL 0 |
| 10 | `campaign_plan.json` `run_id` | 통과 | 505개, 중복 0. 묶음 1 155, 묶음 2 320, 묶음 3 30 (oracle 비교 40 (+10) 은 묶음 2 뒤에 더한다) |

- 통과 규칙은 pilot 결과를 읽기 전에 `analyze_pilot.py` 머리말에 적어 두었다. 결과를 보고 바꾸지 않았다.
- 10 run의 완료 판정 (4.7): 유효 8, 계측 실패 1 (P4), 판정 대상 아님 1 (P1, switch 꺼짐). 모든 run의 `executor_rc` 는 0이다.

## 3. 실패한 항목과 새로 확인된 사실

### (a) NPU LLM이 load되지 않는다 (항목 2, P4)

- P4 log: `[bg-llm llama1b/npu] load FAILED: OSError: W8 is not a valid git identifier (branch name, tag name or commit id) that exists for this model name.`
- `model_registry.py:104` 가 `revision: "W8"` 을 지정한다. Hub의 `mobilint/Llama-3.2-1B-Instruct` 를 읽기만 하는 질의로 조회했다. 지금은 branch가 `main` (`cd23a7f0…`) 하나뿐이고 tag가 없다.
- Local cache에는 `refs/W8 → f53e1b5a2d1c960b86a028ec7dad38a9a1f76b48` 이 남아 있다 (2026-07-08).
- 7/29 Q5 run은 모두 `[bg-llm llama1b/npu] loaded (3.8–4.8 s)` 였다.
- `bg_entry.py` 는 load에 실패해도 ready 파일을 쓴다 (`:43-47`). 그래서 부모 쪽 `apply_done` 은 `outcome=ready` 로 찍혔다. 판정기는 child 쪽 ready 줄이 없는 것으로 이 run을 계측 실패로 잡았다.
- 결과: P4에서 Q5의 실패 상태가 생기지 않았다. 최대 V = 0.807로 ε 아래다. 첫 위반이 없어 `L_pre_activation` 을 확인할 수 없었다.
- 영향 범위 (4단계): Q5를 쓰는 모든 run이다. 주 실험 20, 전수 측정 80, 무작위 순서 5, Oracle 비교 10. 이 문제가 풀리기 전에는 Q5 run이 의미가 없다.
- 고치는 방법은 정하지 않았다. 후보는 다음과 같다.
  - `HF_HUB_OFFLINE=1` 로 cache의 `W8` snapshot을 쓰게 한다. 환경 변수만 바꾼다.
  - `model_registry.py` 의 revision을 바꾼다. 이 파일은 고쳐도 되는 목록 (1절 4번) 에 없다.
  - Cache snapshot이 7/29에 쓴 것과 같은지는 확인 못 함. 7/29 log에 revision hash가 없다.

### (b) Qt CoarseTimer 때문에 timer 순서가 바뀐다 (P5, 7/29 2 run)

- P5 (Q3 Stop-restart) 에서 stable 끝에 `timed_shutdown` (16 s) 이 `_after_stop` (15 s) 보다 먼저 실행됐다. Viewer가 멈췄고 burst에서 재시작이 한 번 일어났다 (`start_execution` 2번, 재시도 4번).
  - 원래 이 run은 재시작이 없어야 한다 (1-4).
- 같은 현상이 7/29에 2 run 있었다 (`q3_Adaptive_r2`, `q5_Stop-restart_r1`, 1-4).
- Code 판단: 두 timer 모두 Qt 기본 timer type (`Qt::CoarseTimer`) 이다. Qt 문서상 이 type은 간격의 약 5% 안에서 일찍 또는 늦게 울릴 수 있다. 15 s와 16 s timer는 서로 1 s 차이라 순서가 뒤바뀔 수 있다.
- Pilot에서 본 일찍 울린 예:
  - P6 cand_1 timer가 설정보다 400 ms 일찍 울렸다 (`cand_timeout late_ms=-400`).
  - P8on shedding 판정 timer가 70 ms 일찍 울렸다.
- 바꾸지 않았다. 바꾸면 실행 동작이 바뀐다. 4단계에서는 같은 일이 일정 확률로 생긴다. 이 run들은 완료 판정에서 유효로 나올 수 있다 (P5도 유효였다).

### (c) 검증 구간이 서비스 시작보다 먼저 시작한다 (항목 3)

- 검증 시작 (`validate_start`, `entered_at`) 은 hot-swap 완료 (`apply_done`) 보다 10–68 ms 먼저다. Hot-swap은 watcher thread에서 비동기로 끝난다.

  | Run | 후보별 (서비스 시작 − 검증 시작) | 합 |
  |---|---|---|
  | P2 | cand_2 0.010 s, cand_3 0.027 s, cand_4 0.068 s | 0.105 s |
  | P3 | cand_2 −0.004 s, cand_3 0.046 s, cand_4 0.026 s, cand_5 0.060 s | 0.128 s |

- 차이가 통과 기준 0.1 s를 넘었다. 구간 정의 (`export_phase_times.py` 머리말) 를 바꾸지 않았다.
- LLM 이동 후보 (P2 cand_5) 는 `bg.sync` 가 검증 시작 전에 끝나므로 이 차이가 거의 없다.

### (d) Hot-swap에서 세지 못한 frame 유실 (항목 5)

| Run | 처리 중 3개를 넘은 행 수 | 끝의 계정 차이 (`[ACCT2]` gap) |
|---|---|---|
| P2 | 0 | view1 13 (cand_5 hot-swap 뒤부터) |
| P3 | 47 | view2 7 |
| P4 | 1 | – |
| P5 | 1 | – |
| P6, P7 | 0 | – |
| P8on | 49 | view3 4–5 (첫 행부터) |
| P8off | 83 | view1 4, view2 14 (첫 행부터) |
| P9 | 85 | view2 10, view4 7 |

- 차이가 커지는 행은 모두 그 view의 hot-swap 직후다. 그 뒤로는 일정하게 남는다.
- 모든 run에서 `arrived − qfull − enqueued = 0` 이다. 그래서 frame은 어느 queue에는 들어갔다. 그 뒤 처리도, 전환 중 유실 counter도 거치지 않았다.
- Worker는 frame을 하나씩 처리하고 조용히 버리지 않는다 (`model_processors.py:296-326`, `:390-424`).
- 가능성이 높은 경로 (code 판단, 확인 못 함):
  - Feeder는 view의 queue 참조를 잡은 뒤 `n_copies` 개를 연달아 넣는다. `FSRR_RATE_REPLICATE=1` 에서는 여러 개다. ResNet feeder는 한 개마다 `cv2.imread` 를 한다.
  - 그 사이에 hot-swap이 두 번째 `_transfer` 를 마치면, 나머지 frame은 아무도 읽지 않는 옛 queue에 들어간다.
- 이것은 계측만의 문제가 아니라 기존 hot-swap 경로에서 실제로 생기는 유실이다. 지금 counter로는 세지 못한다. 그래서 miss rate 분자에서 빠지고 종료 시 미완료로 보인다.
- 고칠 수 있는 방법 (계측만): 교체된 옛 queue의 참조를 남겨 두고, 거기 남은 frame 수를 `xfer_lost` 로 센다 (`adaptive_deploy.py`, `unified_viewer.py`). 동작은 바꾸지 않는다. 고친 뒤에는 이 항목을 다시 확인해야 한다.

### (e) `v_score_noreset` 계산 시각의 차이 (항목 6, P3)

- P3에서 74행 중 4행이 다르다. 21:35:53 (0.0145 대 0.0204) 과 revert 직후 3행 (예: 465.652 대 465.656) 이다.
- 원인 (code): `v_score` 는 view마다 handler가 부를 때의 `now` 로 Δ 창을 자른다. 내가 넣은 `v_score_noreset` 은 그 loop 뒤의 `_nowv` 로 자른다. 창 경계의 frame이 다르게 들어간다. Reset과는 관계가 없다.
- 고칠 수 있는 방법: 두 값을 같은 `now` 로 계산한다 (`unified_viewer.py`). 고친 뒤 다시 확인해야 한다.

## 4. 참고 항목 (통과 조건이 아니다)

**P1, P2 대 7/29 q3 BoundGuard 5 run**

| 값 | 7/29 최소–최대 | 7/29 95% 예측구간 (평균 ± 3.04·s, s는 n−1) | P1 (switch 끔) | P2 (switch 켬) |
|---|---|---|---|---|
| Persistence (s, strict t_r − t0, `metrics.csv`) | 30–31 | 28.7–32.1 | 30 | 30 |
| Throughput 전체 평균 (`total_fps`) | 547.7–570.4 | 529.8–593.2 | 554.0 | 591.1 |
| Throughput 마지막 10행 평균 | 662.5–697.7 | 635.1–726.7 | 685.9 | **746.8 (범위 밖)** |

- P2 마지막 10행 throughput이 예측구간 밖이다. 점검 결과는 다음과 같다.
  - Switch를 끈 같은 후보 구성 run (P1) 은 범위 안이다 (685.9). P1의 7/29 schedule과 P2의 새 schedule은 후보 5개가 같다 (`check_schedules.json` `vs_0729`).
  - 환경: pilot은 Intel Core Ultra 9 285K, RTX 5090 (`run_env.json`) 이다. 7/29 run에는 환경 기록이 없어 대조하지 못했다.
  - 범위 밖이라는 것만으로 구현 실패로 판정하지 않는다 (지시문).

**P7 대 7/29 q15gpu BoundGuard β_B=0.5 5 run** (`scripts/analyze_q15.one_run` 과 같은 식)

| 값 | 7/29 최소–최대 | 7/29 95% 예측구간 | P7 |
|---|---|---|---|
| p99 (ms) | 7069.4–7681.8 | 6443.3–8408.7 | 7078.7 |
| Miss (15 ms, 마지막 행 drop) | 0.1770–0.1928 | 0.1632–0.2085 | 0.1895 |
| Drop (마지막 행) | 70–100 | 42.6–131.0 | 69 |

- P7을 6절의 새 식으로 계산한 값: arrived 5441, late 984, qfull 69, policy 0, xfer_lost 3, miss 0.1941. 마지막 metrics 행까지의 값이다.

**P6** (Q1.5 GPU β_B=0.5 Stop-restart)
- 새 run의 reset 직전 `drop_count` 는 219, `qfull_cum` 은 끝까지 219다.
- 1-3의 7/29 run별 reset 포함 drop은 238–269다. 새 run 하나로 기존 값을 확정하지 않는다.

**P5** (Q3 Stop-restart)
- `v_score` 와 `v_score_noreset` 이 3/94행에서 다르다 (최대 0.0076).
- 마지막 행 `drop_count` 266, `qfull_cum` 합 531.
- 이 run에는 3절 (b) 의 의도하지 않은 재시작이 있었다.

**P8** (C3 NPU 0.70 BoundGuard)

| 값 | P8on (`FSRR_SHED=1`) | P8off |
|---|---|---|
| 확정 | cand_1, 기울기 기준 (`commit_slope`) | cand_1, 기울기 기준 |
| `[SHED]` 줄 | criterion, judge, activated | 없음 (shedding code가 실행되지 않았다) |
| Q(t_c) | 1281 | – |
| μ̂ / λ̂ (fps, 검증 구간 3.134 s) | 335.34 / 184.10 | – |
| D | 8.470 s | – |
| 판정 예정 / 실제 (monotonic) | 1147008.070 / 1147008.000 (70 ms 일찍 울림) | – |
| 판정 시 V | 240.10 > ε | – |
| 발동 | 예, view1 (3 s 평균 latency 10108.0 ms > SLO 15 ms) | – |
| 첫 위반부터 strict t_r (`v_score_noreset`) | 34.0 s | 45.0 s |

**구간 기록 (확인용 값)**

| Run | 경로 | L (s) | E1 (s) | E2 (s) | E3 (s) | k_evaluated / k_traversed |
|---|---|---|---|---|---|---|
| P2 Q3 | 확정 cand_5 | 8.649 | 26.333 | 29.400 | – | 4 / 5 |
| P3 Q4 | revert → cand_3 | 9.767 | – | – | 25.116 | 4 / 5 |
| P7 Q1.5 | 확정 cand_1 | 5.299 | 5.299 | 7.600 | – | 1 / 1 |
| P8on | 확정 cand_1 | 15.478 | 15.478 | 18.599 | – | 1 / 1 |
| P8off | 확정 cand_1 | 15.504 | 15.504 | 18.599 | – | 1 / 1 |
| P9 Q4 A | 소진 후 현재 유지 | 9.308 | – | – | – | 5 / 5 |

- `L_pre_activation` 은 P2, P3, P7, P8, P9 모두 0이다. 부하 주입 뒤에 첫 위반이 났다. P4는 위반이 없었다 (3절 (a)).

**전환 시간 δ (종류별, 관측값, stable 전환 제외)**

| 종류 | 개수 | 최솟값 | 중앙값 | 관측된 최댓값 |
|---|---|---|---|---|
| Vision hot-swap (view별 `apply_start`→`apply_done`) | 38 | 0.018 s | 0.169 s | 1.032 s |
| LLM 시작 (부모 쪽, 정지 후 load까지) | 2 | 6.007 s | 6.010 s | 6.014 s |
| LLM 정지 | 5 | 0.000 s | 0.966 s | 7.401 s |
| Revert (view별) | 2 | 0.177 s | 0.741 s | 1.305 s |

- LLM 정지 7.401 s는 P4 run 끝의 종료 처리다. 후보 사이 전환이 아니다.
- `bg.sync` 의 시간 배분 (P2, P4): 정지 ≈ 0–1 s, 새 child process 시작부터 child `bg_sync_ready` 까지 5.6 s (이 중 model load 3.8–4.0 s, child가 보고한 `load_ms`), child ready → 부모 ready 0.36 s (부모 0.5 s polling).

**후보별 설정된 시간과 실제 경과 시간** (`[T]` 기준)

| Run | 후보 (설정된 후보 시간 → 실제) |
|---|---|
| P2 | cand_1 20 → 0.31 (skip), cand_2 20 → 3.49, cand_3 20 → 3.60, cand_4 20 → 3.60, cand_5 45 → hold |
| P3 | cand_1 20 → 0.31 (skip), cand_2 20 → 3.49, cand_3 20 → 3.60, cand_4 20 → 3.60, cand_5 45 → revert |
| P9 | cand_1 20 → 0.52, cand_2 20 → 0.64, cand_3 20 → 0.77, cand_4 20 → 0.70, cand_5 45 → hold |

- `cand_timeout` 이 울린 run은 P6 하나다. 설정 37 s 대비 400 ms 일찍 울렸다 (3절 (b)).

## 5. Pilot에서 확인하지 못한 실행 경로 (1-6 표 기준)

| Method | 경로 | Pilot |
|---|---|---|
| Static | 고정 길이 | 확인 못 함 (pilot에 없음) |
| Stop-restart | 고정 길이, 재시작 있음 | P6 |
| Stop-restart | 고정 길이, in-place | P5 (단, 3절 (b) 의 재시작이 섞였다) |
| Adaptive, B | 고정 길이 | 확인 못 함 (pilot에 없음) |
| BoundGuard | 확정 | P2, P7, P8 |
| BoundGuard | revert | P3 |
| BoundGuard | 소진 후 현재 유지 | 확인 못 함 |
| A | revert | 확인 못 함 |
| A | 소진 후 현재 유지 | P9 |
| A | 소진, 결정 없음 (`exhausted`) | 확인 못 함 |
| C | 확정 / 소진 후 현재 유지 | 확인 못 함 (pilot에 없음) |
| NPU에서 LLM 이동 (Q5) | – | 확인 못 함 (3절 (a)) |

## 6. 4단계의 run 수와 예상 시간

| 묶음 | 내용 | Run | 예상 시간 | 근거 |
|---|---|---|---|---|
| 1 | 주 실험 | 155 | 4.67 h | 7/29 155 run `wallclock_s` 합 16795 s |
| 2 | 전수 측정 | 320 | 9.33 h | 조건별 7/29 Adaptive 평균 × run 수 |
| 3 | 무작위 순서, shedding, N_cand | 30 | 0.92 h | Q3/Q5 BoundGuard 평균, C3 7/30 평균, N_cand 7은 설정 시간 합 190 s |
| 3 | Oracle-direct, Oracle-first | 40 | 1.44 h | Adaptive 평균 + cand_1 확정 BoundGuard 평균 |
| 3 | Q4 oracle (있을 때) | (+10) | (+0.35 h) | 같음 |
| 합 | | 545 (+10) | 16.35 h (+0.35 h) | |

- Run 사이 간격, 다시 돌리는 run, 판정 불가 재실행은 넣지 않았다.
- 3절 (a) 가 풀리지 않으면 Q5 115 run은 돌려도 실패 상태가 생기지 않는다.

## 7. 정해 주셔야 할 것

1. NPU LLM revision 문제 (3절 (a)) 를 어떻게 할지. 4단계의 Q5 run 전부가 걸려 있다.
2. 계측 수정 두 가지를 넣을지 (3절 (d) 옛 queue 잔량을 `xfer_lost` 로 세기, 3절 (e) 같은 `now` 로 계산). 넣으면 해당 pilot (P2–P9 일부) 을 다시 돌려 항목 5, 6을 확인해야 한다.
3. 항목 3 (검증 구간이 서비스 시작보다 10–68 ms 먼저 시작) 을 그대로 기록만 할지.
4. CoarseTimer 순서 역전 (3절 (b)) 을 그대로 둘지. 고치면 실행 동작이 바뀐다.
5. 4단계 시작 여부.

## 8. 저장소 상태

- `ubuntu_gpu_fsrr` 는 `12b77b4` 그대로다.
- `jsa_impl` 의 변경은 1절 4번 목록의 6개 파일뿐이다 (`git diff --stat 12b77b4 jsa_impl`: 514 줄 추가, 13 줄 삭제).
- 5번 규칙의 파일과 폴더는 고치지 않았다. `predictions.csv` sha256은 `5c90bb2d…` 그대로다.
- `results/` 에 새 `performance_20261207_*.json` 13개가 생겼다. CPU smoke test 3개와 pilot 10개다 (실행기가 쓴 새 파일, 허용).
- `jsa_rerun/` 은 untracked다. 실행에 쓴 wrapper script의 sha256은 run마다 `run_env.json` 의 `wrapper_sha256` 에 있다.
- Smoke test (CPU 전용, 장비 측정 아님) 는 scratchpad에서 했다. Switch를 모두 끈 상태의 log 순서와 `metrics.csv` header가 `12b77b4` 와 같았다.
