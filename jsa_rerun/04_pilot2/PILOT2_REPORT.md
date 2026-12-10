# Pilot 2차 보고 (v3.4)

작성 2026-12-08. A, A2, B, C단계를 마치고 여기서 멈춘다. 4단계는 시작하지 않았다.

| 항목 | 위치 |
|---|---|
| A단계 | `04_pilot2/llm_load_check.md` (+ `llm_load_check.py`, `load_check/`, `llm_cache_snapshot.tsv`) |
| A2단계 | `03_predictor_check/predictor_data_check.md` (+ `audit_results.json`, `p6_results.json`, `scratch/`) |
| 계획, 상태, log | `04_pilot2/pilot2_plan.json`, `pilot2_state.jsonl`, `pilot2_driver.log` |
| Run | `04_pilot2/runs/20261208T0*_jsa1p2r*` (18개: 17 run + R14 재실행 1) |
| 판정 계산 | `04_pilot2/analyze_pilot2.py` → `pilot2_analysis.json`. 통과 규칙은 이 파일 머리말에 run 전에 적었다 |
| R7 frame 대조 | `04_pilot2/frame_check_r07.py` → `frame_check_r07.json` |

## 1. A단계와 A2단계

### A단계: NPU LLM load — 통과

- Cache의 `refs/W8` 는 `f53e1b5a2d1c960b86a028ec7dad38a9a1f76b48` (mtime 2026-07-08) 이다. Snapshot은 그것 하나다.
- 7/29에 `f53e1b5a…` 를 썼다고 **확인**했다. 7/28–30 run 403개 가운데 NPU LLM을 띄운 29개 log 모두 `snapshots/f53e1b5a…/Llama-3.2-1B-Instruct-W8.mxq` 를 load했다. 다른 경로는 없다.
- 같은 기간 `load FAILED` 는 0개 run이다. LLM start 109회, loaded 109회다.
- `HF_HUB_OFFLINE=1` 로 띄우면 NPU LLM이 load되고 생성한다 (1298 ms, 같은 snapshot). GPU, CPU LLM과 campaign의 vision 15쌍도 모두 load되었다.
- 대안 switch (LLM child에만 주기) 는 필요 없어서 만들지 않았다.
- Wrapper가 그 run의 process에만 `HF_HUB_OFFLINE=1` 을 준다. `run_env.json` 에 `HF_HUB_OFFLINE`, LLM checkpoint별 snapshot commit, model 파일 sha256을 적는다. Pilot 2차 18개 run 모두 `HF_HUB_OFFLINE=1`, NPU LLM commit `f53e1b5a` 다.

### A2단계: predictor 학습 data — 전체 판정 **결함 있음**

점검은 subagent가 했다. 나는 P3와 P6의 수치를 원자료 요약 (`trace_scan.json`) 과 파일 비교로 다시 확인했다.

| 항목 | 결함 유형 | 판정 |
|---|---|---|
| P1 | E1 이름이 다른 model이 같은 파일 | 구분됨 |
| P2 y1 | E2 throughput = latency 역수 | 일치 (30창 재계산, 상대오차 최대 0.77%) |
| P2 y2 | E3 drop을 일부 instance만 셈 | 일치 (절대오차 최대 0.00045) |
| P2 y3 | (E2 형태) | 일치 (상대오차 최대 0.049%). 정의 주의 2건 (아래) |
| P3 | E5 부하가 들어가지 않음 | **일부 미달**: feeder 부족 view가 있는 창 580 / 1,080 (gpu 324, npu 256) |
| P4 | E4 측정 창이 짧음 | 일치 (180 s와의 차이 최대 0.34 s) |
| P5 | 출처와 순서 | 수정 뒤에 수집함 (6개 수정 모두) |
| P6 | 재현 | 같음 (재학습 파일 24개가 `gkf_*` 와 byte 단위로 같다. 점수 차 0, 순위 변화 0, xgboost 3.2.0) |

- 원자료: 창별 frame trace가 `/home/msyu/trace_backup/full_collection_540_traces.tar.zst` (1,140 파일) 에 남아 있었다.
- 결함이 걸리는 곳 (P3):
  - 대상 label은 y1, y2이다. Feature `infps` 와 실제 도착 rate도 다르다.
  - 창 단위 (vision view 도착 합 / 설정) 로는 1,080창 모두 0.95 미만이다 (중앙값 0.091). 여기에는 queue가 밀려 offered를 알 수 없는 view가 섞여 있다.
  - Queue가 비어 있었는데도 도착이 모자란 view (feeder 부족) 는 1,038개다. 15개 set 모두에 걸린다.
  - mobilenet_v2는 설정 814–2,443 req/s에 받은 rate가 최대 143 req/s다. resnet50은 설정 157–629 req/s에 최대 160 req/s다.
  - y2는 `infps × 창 길이` 를 offered로 센다. 그래서 도착하지 않은 request도 miss로 들어간다.
  - 경합이 생긴 창은 있다 (전부-가속기 배치에서 queue가 밀린 창 gpu 20, npu 28).
- y3 정의 주의 (사실만):
  - y3는 "창 안 완료 token 수 / 창 길이"가 아니다. 생성 1회의 decode 속도를 view별로 평균해 생성 view들에 대해 더한 값이다.
  - y3가 유효한 창 156개에서 CPU에 놓인 llama1b의 속도가 섞여 있다 (비중 중앙값 3.7%, 최대 29.7%).
- 확인 못 함:
  - Queue가 밀린 view의 실제 offered 수. Trace에 drop이 없다.
  - 수집 당시 working tree의 미commit 변경.
  - BGR/RGB 수정의 data 상 효과. Timing에 드러나지 않는다.
  - 지금 디스크의 model 파일이 수집 때와 같은지. 그때 hash를 남기지 않았다.
- Repo B (mobilint) 에서 오늘 mtime이 바뀐 것은 `.git` 뿐이다 (git 명령의 index 갱신). 작업 파일의 `git status` 는 점검 전과 같다.
- 추출한 trace (9.7 GB) 는 agent가 점검 뒤 지웠다. `trace_scan.py` 로 archive에서 다시 만들 수 있다.

## 2. 고친 파일과 commit

`jsa_impl` 에 commit 하나를 더했다. Push는 하지 않았다.

| Commit | 내용 |
|---|---|
| `23c2e31` | F1–F3, F7. `boundguard.py`, `unified_viewer.py`, `view_handlers.py`, `adaptive_deploy.py`, `runtime/bg_entry.py` (+429 / −18) |

- **F1** (`FSRR_ACCT_CUM`):
  - 교체된 queue를 view별 목록에 run 끝까지 둔다. 대상은 hot-swap의 입력·출력 queue, 새 view 시작의 출력 queue, 재시작 때 새로 만드는 출력 queue다.
  - 재시작은 입력 queue를 바꾸지 않는다 (code 사실: 입력 queue는 처음 한 번만 만든다). 그래도 feeder의 queue map이 바뀌면 남기도록 했다.
  - `metrics.csv` 에 `<view>_retired_pending` 열을 더했다. 계정 식에도 이 항을 넣었다.
  - Run 끝 (viewer가 재시작이 아닌 정지를 하는 순간, 또는 executor의 종료 경로) 에 counter와 그 순간의 queue 길이를 고정한다.
  - Qt loop가 끝난 뒤 feeder와 worker를 멈춘다. 진행 중인 hot-swap 이관이 끝나기를 최대 10 s 기다리고 0.5 s를 더 둔다.
  - 그다음 옛 queue에 남은 수를 `xfer_lost` 에 더해 `[ACCT_FINAL]` 줄 하나로 낸다. 남은 frame의 enqueue 시각도 꺼내지 않고 읽어 적는다.
- **F2**: `v_score_noreset` 을 handler가 그 행의 `v_score` 에 쓴 것과 같은 `now` 와 같은 마지막 frame까지로 계산한다.
- **F3** (`FSRR_PHASE_TS`):
  - `validate_end` 에 controller L_SLO, view별 drop 차분, saturation view, ε, 기울기 기준을 더했다.
  - Child `bg_sync_ready` 에 `outcome` (loaded / load_failed) 을 더했다.
  - 새 event: `bg_first_token`, `first_done`, `placement_check`, `shed_due` / `shed_judge` / `shed_first_drop`.
  - `bg_first_token` 은 token 단위 기록이 없다. 그래서 "첫 `generate()` 호출이 끝난 시각" 과 그 호출의 시작 (끝 − total_ms) 을 적는다 (`basis=first_generate_return`). 첫 token은 그 구간 안에 있다.
- **F7** (`FSRR_SHED`): 판정 callback이 예정 시각보다 이르면 판정하지 않고 남은 시간만큼 다시 예약한다. 이 timer만 `Qt.PreciseTimer` 로 잡는다. 다른 timer는 건드리지 않았다.
- **확인**: Switch를 모두 끈 CPU smoke test에서 log 순서 (숫자 가림) 와 `metrics.csv` header가 `12b77b4` 와 같았다.
- **집계 code** (`jsa_rerun/`, untracked):
  - `06_results/export_phase_times.py`: F4 구간과 F5 열.
  - `06_results/judge.py`: F6 (v3.4 6절 규칙).
  - `05_campaign/run_scenario_jsa.py`: `HF_HUB_OFFLINE`, snapshot 기록.
  - `05_campaign/run_campaign_jsa.py`: `plan2`, `check`, `--max-attempts`.
- **결과를 본 뒤 고친 것** (통과 규칙과 허용치는 바꾸지 않았다):
  1. `export_phase_times.py`: 전환별 `xfer_lost` 에 옛 queue 잔량을 붙이는 기준을 combo 이름에서 시각 (그 전환의 apply_start–apply_done 안에서 교체된 queue) 으로 바꿨다. R07에서 cand_3을 두 번 방문해 (후보, revert) 잔량이 두 번 붙었다. 고친 뒤 전환별 합이 `acct_final` 과 같다.
  2. `export_phase_times.py`: 후보의 `first_done` 을 그 후보 구간 안, revert 전의 기록으로 제한했다. R07의 revert 뒤 기록이 원래 cand_3에 붙어 11.29 s, 11.44 s가 나왔다. Revert의 `first_done` 은 따로 낸다.
  3. `analyze_pilot2.py`: 보고용 항목 `revert_first_done` 을 더했다.

## 3. 통과 항목

| 번호 | 내용 | 판정 |
|---|---|---|
| 1 | 끈 run 3개: 결정 순서와 header가 7/29와 같다 | PASS. R01, R03, R05 모두 7/29 q3 BoundGuard 5 run과 결정 순서가 같다. Header가 같다. 새 기록 줄 0 |
| 2 | 켠 run 14개: 필수 event, `acct_final`, LLM loaded, `load FAILED` 없음 | PASS. 누락 0. LLM start와 child loaded 수가 모든 run에서 같다 (R02, R04, R06, R08, R10 2/2, R14 1/1) |
| 3 | 구간 합 차이 ≤ 0.01 s, d < s 없음 | PASS. R02, R04, R06, R07, R08 모두 차이 0.0 s, d < s 없음 |
| 4 | 시각 변동 ≤ 10 ms, LLM 이동 run의 부모·child 기록 | PASS. 변동 1.0 ms. Child − 부모 0.0 ms |
| 5 | 행과 run 끝의 계정 차이 [0, 3] | **FAIL**. R07 1행 (view3 4, view4 7), R09 1행 (view2 4) |
| 6 | reset + 3 s 뒤 `v_score_noreset` = `v_score` | **FAIL**. R07 1행, R08 1행 |
| 7 | R15: `qfull_cum` ≥ `drop_count` | PASS. Reset 직전 drop 249 = qfull_cum 249. 마지막 행 qfull_cum 249, drop_count 0 |
| 8 | 켠 run 14개 유효 | PASS. R14는 첫 시도가 실행 실패 (의도하지 않은 재시작), 재실행이 유효다 |
| 9 | R08: NPU LLM loaded, NPU 첫 token | PASS. loaded 1363 ms. 첫 `generate()` 64 token, 3097 ms |
| 10 | R16: 실제 판정 ≥ 예정, 첫 drop ≥ 판정 | PASS. 예정 1199444.757, 실제 1199444.759 (2.2 ms 뒤), 재예약 0회. 첫 policy drop 1199444.772 |
| 11 | schedule 확인, plan 확인 | PASS. 515개 확인 FAIL 0. Plan을 메모리에서 다시 만들면 저장된 파일과 같다 (505개, 중복 0). Pilot 2 run 14개 PASS, 3개 (R15–R17) 는 main schedule이 없는 scenario |

## 4. 실패한 항목과 새로 확인된 사실

### (a) 항목 5: 행 하나에서 계정 차이가 3을 넘음

| Run | 행 | view: 차이 | 앞 행 | 다음 행 | 그 view의 전환 창 안인가 |
|---|---|---|---|---|---|
| R07 | 12:03:33 (mono +1.086 s, 평소 +1.000 s) | view3: 4, view4: 7 | 1, 1 | 1, 0 | 아니다. 같은 행 앞 0.29 s에 revert (view1, view2 hot-swap) 가 시작했다 |
| R09 | 12:07:52 | view2: 4 | 1 | 1 | 아니다. 앞뒤 4 s 안에 전환 기록이 없다 |

- 두 경우 모두 다음 행에서 1 이하로 돌아온다. Run 끝의 `acct_final` 차이는 14개 run 모두 0–2다.
- Pilot 1의 "전환 뒤 계속 남는 차이" (6/9 run) 는 이번에 나오지 않았다.
- 원인은 확인 못 했다. 한 행 안에서 queue 길이와 counter를 다른 순간에 읽는 것과 맞는 모양이다. 지시문 (F1 "가설이 틀렸을 때") 에 따라 다른 원인을 추측해 고치지 않았다.

### (b) 항목 6: reset 직후 tick이 3 s 창에 남은 행

| Run | warm-up reset 뒤 tick | 다른 행 (reset 기준) | `v_score` | `v_score_noreset` |
|---|---|---|---|---|
| R07 | +0.061 s | +3.061 s | 0.035473 | 0.018737 |
| R08 | +0.001 s | +3.001 s | 9.937241 | 13.135090 |

- 다음 행 (+4.06 s, +4.00 s) 부터는 같다.
- Metrics의 V 창은 `now − 3.0` 보다 이른 tick만 뺀다. 그래서 +3.0x s 행에 reset 직후 tick이 아직 들어 있다. 그 tick에서는 handler 창이 비워져 있고 run 단위 창은 비워지지 않는다.
- 규칙의 "reset + 3 s" 경계와 tick 간격 (1 s, 시작점에 따라 +0.001 또는 +0.061) 이 맞물린 결과다. F2 code가 다른 `now` 를 쓴 것은 아니다 (차이는 이 한 행뿐이다).
- 통과 규칙은 바꾸지 않았다.

### (c) 의도하지 않은 재시작 (R14 첫 시도)

- Q3 Stop-restart에서 `Starting execution` 이 2회였다 (예정 1). 판정기가 실행 실패로 잡았다. 규칙대로 한 번 다시 돌렸고 유효였다. 실패한 directory는 남겼다 (`20261208T031423Z_jsa1p2r14q3_Stop-restart_r0`).
- Pilot 1의 P5와 같은 경우다. 같은 scenario와 method에서 pilot 두 번 동안 3 시도 가운데 2번이다.

### (d) F1 frame 대조 (R07): **가설 확인**

| view | 교체된 queue | 남은 수 | enqueue 시각 − 그 전환 apply_start | − apply_done | 완료 기록 가운데 그 시각 (−2 ms, +50 ms) 에 enqueue된 것 |
|---|---|---|---|---|---|
| view4 | cand_3 입력 | 15 (모두 같은 enqueue 시각) | +0.045 s | −0.037 s | 0 |
| view2 | revert (cand_3) 입력 | 1 | −0.002 s | −0.154 s | 0 |

- 15개가 한 enqueue 시각을 가진다. Feeder가 한 번에 넣은 묶음 (`n_copies`) 이다.
- view4 완료 기록은 그 시각 앞 0.166 s부터 뒤 0.074 s까지 하나도 없다. 그 앞뒤로는 있다 (±0.3 s 안 39개).
- Perframe에는 enqueue 시각이 없다. "완료 기록 시각 − e2e" 로 추정했다. 이 값은 실제 enqueue보다 전후처리 시간만큼 늦다.
- R02에서도 view3에 7개가 한 enqueue 시각으로 남았다.

### (e) 새로 확인된 사실

- R08 (Q5) 에서 NPU LLM이 load되고 위반이 났다. 첫 위반은 stable 단계였다 (`L_pre_activation` 9.311 s). 경로는 commit (cand_2).
- 처음 짠 F1 code에서는 마지막 후보가 끝나는 경로 (worker가 먼저 멈춤) 에서 `placement_check` 가 "unknown"이었다. Smoke test에서 찾아 run 전에 고쳤다 (counter 고정과 함께 viewer의 마지막 정지 순간으로 옮김).
- 경로에 따라 `[ACCT2]` 줄 (pilot 1 형식) 이 viewer 정지 뒤에 찍힌다. 그 줄에는 정지 뒤 도착이 섞인다. 판정과 miss는 `[ACCT_FINAL]` 로 계산한다.
- `cand_timeout` 이 R13에서 450 ms, R15에서 425 ms 일찍 울렸다.
- 2.3 GB LLM 파일의 sha256은 (경로, 크기, mtime) 이 같으면 `05_campaign/llm_sha256_cache.json` 의 값을 쓴다. 처음 한 번 계산했다.

## 5. 반드시 보고하는 것

### Revert 뒤의 배치

| Run | 경로 | revert 직후 (hot-swap 끝까지 1.106 s 기다림) | run 끝 | `revert_placement` | LLM 이동 필요 |
|---|---|---|---|---|---|
| R07 (Q4 BoundGuard) | revert → cand_3 | view1 yolo11x gpu>gpu, view2 yolo11l cpu>cpu, view3 yolo11m gpu>gpu, view4 resnet50 gpu>gpu | 같음 | 일치 | 확인 불가 (LLM 없음) |

- R10 (Q6 A) 은 revert하지 않았다. 최선 배치가 현재 배치라서 `hold_current` 로 끝났다.
- 그래서 **LLM 복귀 경로 미검증**이다. LLM 이동이 필요한 revert는 pilot 2에서 한 번도 일어나지 않았다.
- Run 끝의 `placement_check` 는 14개 run 모두 일치다. LLM이 있는 run의 마지막 LLM 장치는 R02, R04, R06, R08, R10 CPU, R14 GPU다.

### R08의 위반

- 위반이 났다. `L_pre_activation` 9.311 s, L 24.742 s, E1 24.742 s, E2 27.800 s.

### `first_done_s` (첫 완료 − 그 후보의 마지막 apply_done)

- 46개다 (hot-swap 43, restart 3). 최소 −0.472 s, 중앙값 0.145 s, 최대 1.507 s.
- 음수 5개: R04 cand_3 view3, cand_3 view2, cand_4 view2; R10 cand_3 view2; R13 cand_1 view2. 모두 그 view의 hot-swap이 다른 view보다 먼저 끝난 경우다 (s_j는 마지막 view의 apply_done).
- R07 revert의 `first_done` 은 revert의 마지막 apply_done 기준 view1 −0.444 s, view2 −0.298 s다.
- 값별 목록은 `pilot2_analysis.json` 의 `must_report.first_done` 에 있다.

### Shedding 시각 (R16)

| 예정 판정 | 실제 판정 | 늦음 | 재예약 | 첫 policy drop | 발동 view |
|---|---|---|---|---|---|
| 1199444.757 | 1199444.759 | 2.2 ms | 0회 | 1199444.772 (524개) | view1 |

## 6. 참고 항목

### Switch의 영향 (Q3 BoundGuard, 새 schedule)

| Run | switch | persistence (s) | `total_fps` 전체 평균 | 마지막 10행 평균 | 확정 |
|---|---|---|---|---|---|
| R01 | 끔 | 26.0 | 610.0 | 744.4 | cand_5 |
| R02 | 켬 | 34.0 | 635.4 | 751.5 | cand_5 |
| R03 | 끔 | 27.0 | 606.0 | 751.5 | cand_5 |
| R04 | 켬 | 26.0 | 660.9 | 803.5 | cand_5 |
| R05 | 끔 | 26.0 | 641.8 | 761.3 | cand_5 |
| R06 | 켬 | 27.0 | 642.9 | 770.8 | cand_5 |

| 묶음 | persistence | 전체 평균 | 마지막 10행 |
|---|---|---|---|
| 끔 3 | 26.0–27.0 | 606.0–641.8 | 744.4–761.3 |
| 켬 3 | 26.0–34.0 | 635.4–660.9 | 751.5–803.5 |
| 7/29 5 | 30.0–31.0 | 547.7–570.4 | 662.5–697.7 |

- 켬과 끔의 범위는 세 값 모두 겹친다.
- 7/29 범위와 비교:
  - 전체 평균과 마지막 10행은 끔, 켬 모두 7/29 범위와 겹치지 않는다.
  - Persistence는 끔 묶음 (26.0–27.0) 이 7/29 범위 (30.0–31.0) 와 겹치지 않는다. 켬 묶음 (26.0–34.0) 은 겹친다.

### 후보별 검증 구간 (non-skip 후보 24개)

| 값 | 최소 | 중앙값 | 최대 |
|---|---|---|---|
| `pre_service_s` | 0.000 | 0.020 | 0.971 (0보다 큰 것 17개) |
| `validate_window_s` (설정 T_v 3.0) | 3.036 | 3.095 | 3.197 |
| 다음 후보로의 전환 (s_(j+1) − d_j) | 0.305 | 0.546 | 4.424 |

A (R09, R10) 는 검증 창이 없어 두 열이 "해당 없음"이다.

### 전환별 유실과 옛 queue 잔량

| Run | `xfer_lost` (acct_final) | 실행 중 `retired_pending` 최대 | miss rate (acct_final) |
|---|---|---|---|
| R02 | 11 | 7 | 0.2242 |
| R04 | 8 | 5 | 0.2077 |
| R06 | 4 | 0 | 0.2131 |
| R07 | 30 | 15 | 0.7330 |
| R08 | 0 | 0 | 0.2832 |
| R09 | 1 | 3 | 0.6928 |
| R10 | 12 | 1 | 0.1790 |
| R11 | 0 | 0 | 0.6996 |
| R12 | 0 | 0 | 0.6682 |
| R13 | 7 | 2 | 0.0921 |
| R14 | 0 | 0 | 0.3933 |
| R15 | 0 | 0 | 0.2243 |
| R16 | 5 | 3 | 0.4133 |
| R17 | 4 | 1 | 0.4422 |

전환별 값은 `pilot2_analysis.json` `reference.transitions` 에 있다.

### Controller V와 같은 시각의 `v_score` (`validate_end` 24개)

| Run | 후보 | controller V | 가장 가까운 행의 `v_score` | 행 − 결정 (s) |
|---|---|---|---|---|
| R02 | cand_2 / 3 / 4 / 5 | 3.375 / 19.722 / 61.580 / 0.039 | 3.228 / 15.699 / 38.332 / 0.000 | 0.199 / −0.400 / 0.000 / −0.001 |
| R04 | cand_2 / 3 / 4 / 5 | 3.197 / 18.581 / 66.218 / 0.000 | 3.350 / 19.659 / 30.816 / 0.000 | −0.300 / 0.098 / −0.499 / 0.027 |
| R06 | cand_2 / 3 / 4 / 5 | 3.196 / 19.585 / 59.352 / 0.000 | 3.250 / 19.574 / 33.614 / 12.075 | −0.301 / 0.101 / −0.499 / 0.078 |
| R07 | cand_2 / 3 / 4 / 5 | 417.946 / 367.633 / 464.603 / 506.982 | 286.634 / 321.300 / 357.262 / 415.207 | 0.203 / −0.400 / −0.001 / 0.286 |
| R08 | cand_2 | 0.067 | 0.014 | 0.100 |
| R11 | cand_1 / 2 / 3 / 4 / 5 | 354.449 / 380.604 / 374.595 / 374.793 / 384.342 | 232.717 / 281.088 / 277.405 / 277.625 / 280.416 | −0.399 / 0.200 / −0.199 / 0.401 / −0.001 |
| R16 | cand_1 | 425.773 | 576.239 | −0.099 |
| R17 | cand_1 | 426.839 | 584.830 | −0.100 |

정의 (code 사실):

- Controller V (`reactive_deploy._collect_vscore`): L_SLO = 1000/infps. 200 ms poll마다 부르고, 마지막 3회 (`qos_window_t`) 의 평균이다.
- `v_score`: L_SLO = `slo_ms`, Δ = 0.2 s. 1 s metrics tick마다 계산하고, 3 s 창의 평균이다.
- `first_violation` 과 `first_below_eps` 는 `v_score` 를 1 s tick마다 읽는다 (ε = 1).

### Shedding 기준 값

| Run | Q | μ̂ | λ̂ | D | 판정 V | 발동 |
|---|---|---|---|---|---|---|
| R16 (켬) | 1249 | 359.37 | 184.81 | 7.155 s | 214.5706 | view1 |
| R17 (끔) | `[SHED]` 줄 없음 | | | | | |

### 전환 시간 δ (pilot 2만, combination_stable 제외)

| 종류 | 개수 | 최소 | 중앙값 | 관측 최대 |
|---|---|---|---|---|
| vision hot-swap | 55 | 0.020 | 0.166 | 1.212 |
| LLM start | 5 | 3.003 | 3.005 | 3.006 |
| LLM stop | 11 | 0.618 | 2.129 | 9.851 |
| revert | 2 | 0.152 | 0.731 | 1.311 |

### 경로별 시간 (s)

| Run | 경로 | L | L_pre_activation | k_eval / k_trav / skip | E1 | E2 | E3 |
|---|---|---|---|---|---|---|---|
| R02 | commit | 7.644 | 0.0 | 4 / 5 / 1 | 22.025 | 25.001 | |
| R04 | commit | 9.111 | 0.0 | 4 / 5 / 1 | 22.793 | 25.898 | |
| R06 | commit | 8.146 | 0.0 | 4 / 5 / 1 | 22.922 | 25.899 | |
| R07 | revert | 9.762 | 0.0 | 4 / 5 / 1 | | | 24.060 |
| R08 | commit | 24.742 | 9.311 | 1 / 2 / 1 | 24.742 | 27.800 | |
| R09 | hold_current (A) | 8.806 | 0.0 | 5 / 5 / 0 | | | |
| R10 | hold_current (A) | 6.807 | 0.0 | 5 / 5 / 0 | | | |
| R11 | hold_current (C) | 9.306 | 0.0 | 5 / 5 / 0 | | | |
| R16 | commit | 16.985 | 0.0 | 1 / 1 / 0 | 16.985 | 20.100 | |
| R17 | commit | 15.979 | 0.0 | 1 / 1 / 0 | 15.979 | 19.099 | |

## 7. 아직 확인하지 못한 실행 경로 (1-6 표 기준)

| Method | 경로 | 상태 |
|---|---|---|
| BoundGuard | 소진 후 현재 유지 (`hold_current`, `no_obs_hold_current`) | 미관측 (5절에서 허용) |
| A | 소진, 결정 없음 (`exhausted`) | 미관측 (5절에서 허용) |
| A | revert | 미관측 |
| C | commit, revert | 미관측 (R11은 hold_current) |
| 모든 method | LLM 이동이 필요한 revert | 미관측. **LLM 복귀 경로 미검증** |

관측한 경로: BoundGuard commit (R02, R04, R06, R08, R16, R17), BoundGuard revert (R07), A hold_current (R09, R10), C hold_current (R11), Static (R12), Adaptive (R13), Stop-restart in-place (R14), Stop-restart 재시작 (R15, 시작 3회).

## 8. 4단계 run 수와 예상 시간

- 바뀌지 않았다. 545 (+10) run, 16.35 h (+0.35 h) 다. 다시 돌리는 run은 들어 있지 않다.
- Pilot 2 run의 `wallclock_s` 는 52.3–150.6 s다.
- Q3 Stop-restart는 pilot 두 번 동안 3 시도 가운데 2번이 의도하지 않은 재시작이었다. 4단계에서 이 cell의 재실행이 생길 수 있다. 그 수는 추정하지 않았다.

## 9. 정해 주셔야 할 것

1. **A2 결함 (P3, 전체 판정 "결함 있음")**. 4단계의 시작 조건이다. 선택지는 지시문의 셋이다.
   - 원자료로 label을 다시 계산해 재학습한다.
   - Data를 다시 수집한다.
   - 그대로 쓰고 원고에 밝힌다.
   - 나는 어느 것도 고르거나 실행하지 않았다. Predictor가 바뀌면 이 지시문으로는 4단계를 시작하지 않는다 (6절).
2. **항목 5 실패** (run 2개에서 한 행씩 차이 4–7, run 끝은 모두 0–2). 이대로 4단계로 갈지, 원인을 찾을지 정해 주셔야 한다.
3. **항목 6 실패** (reset + 3.0x s 행 하나가 reset 직후 tick을 포함). 규칙의 경계를 어떻게 볼지 정해 주셔야 한다.
4. **LLM 복귀 경로 미검증**. LLM 이동이 필요한 revert를 일부러 만들 scenario가 지금 계획에는 없다. 그대로 갈지 정해 주셔야 한다.
5. **4단계 시작 여부**.

## 10. 저장소 상태

- `jsa_impl` HEAD `23c2e31`. 추적 파일에 commit되지 않은 수정은 없다.
- `ubuntu_gpu_fsrr` = `12b77b4`. `predictions.csv` sha256 `5c90bb2d…` 는 그대로다.
- `results/` 에 `performance_20261208_*.json` 26개가 새로 생겼다. A단계 load 확인, smoke test, pilot 2 run이 쓴 것이다 (실행기가 쓴 새 파일, 허용).
- `jsa_rerun/` 은 untracked다. Pilot 1의 파일은 건드리지 않았다.
- Wrapper의 sha256 cache (`05_campaign/llm_sha256_cache.json`) 가 새로 생겼다.
- HF cache는 읽기만 했다. Model을 새로 받지 않았다.
