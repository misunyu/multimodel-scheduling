# BoundGuard JSA 재실험: Claude Code 지시문 v4.1 통합본 (2026-12-08)

**이 문서 하나만 읽는다.** v4.0을 대체한다. v3.1, v3.4, v3.5도 쓰지 않는다. v4.0에서 바뀐 곳은 10절에 적었다.

함께 받는 파일이 하나 있다. `BoundGuard_새predictor_평가기준_20261208.md` 다. 이 파일은 실행 지시가 아니다. E6-1에서 그대로 저장만 한다.

남은 일은 다음 순서다.

| 단계 | 내용 | 장비 측정 |
|---|---|---|
| E1 | Pilot 2차 data로 실제 부하를 대조한다 | 없음 |
| E2 | `xfer_lost` 가 miss에 한 번만 들어가는지 확인한다 | 없음 |
| E3 | 7월 Q5의 stable 배치와 시각을 확정한다 | 없음 |
| E4 | Code 수정 (F8, F9) 과 집계 추가 | 없음 |
| E5 | 진단 run 5개 (pilot 3차) | 있음 |
| E6 | 읽기 전용 확인 (평가 기준 문서 저장, 수집 경로 연결, 7월 trace) | 없음 |
| 멈춤 | `PRECAMPAIGN_REPORT.md` 를 쓰고 멈춘다 | |
| 4단계 | 재실행 campaign (545 run) | 승인 뒤 |
| 5단계 | 집계와 보고 | 4단계 뒤 |

**이번 승인은 E1–E6까지다. 보고를 쓰고 멈춘다. 미선님의 승인 문장을 따로 받기 전에는 4단계를 시작하지 않는다.**

## 0. 지금까지 끝난 것

| 한 일 | 결과가 있는 곳 |
|---|---|
| 기존 실험의 읽기 전용 확인, ranking 재계산 | `jsa_rerun/00_checks/`, `01_rankings_gkf/`, `02_plans/`, `REPORT.md` |
| 장비 없이 하는 확인 (1-1 ~ 1-8) | `03_offline/offline_report.md` |
| 계측 구현 | Branch `jsa_impl`: `bae4117`, `bb46836`, `23c2e31` |
| Schedule과 계획 | `05_campaign/schedules/` (515개 확인 통과), `campaign_plan.json` (505개, 중복 0) |
| Pilot 1차 (10 run) | `04_pilot/PILOT_REPORT.md` |
| NPU LLM load 확인 | `04_pilot2/llm_load_check.md` (통과) |
| Predictor 학습 data 점검 | `03_predictor_check/predictor_data_check.md` (결함 있음: 부하 미달) |
| Pilot 2차 (17 run) | `04_pilot2/PILOT2_REPORT.md` (통과 9/11) |

- 이 산출물들은 지우거나 고치지 않는다.
- 실행 경로와 경로별 필수 event의 표는 `offline_report.md` 1-6에 있다. 완료 판정은 그 표를 쓴다.

## 1. 전제가 되는 결정

아래는 정해진 것이다. 구현 중에 바꾸지 않는다. 다르게 해야 할 이유가 보이면 멈추고 보고한다.

| 항목 | 결정 |
|---|---|
| Ranking | `gkf_*` + 조건 B (failure 구간에 schedule이 설정한 rate). `jsa_rerun/01_rankings_gkf/out/` 의 것을 그대로 쓴다 |
| Predictor | `gkf_*` 를 고정해 쓴다. 재학습하지 않고 바꾸지 않는다. 학습 data의 결함은 원고에 밝힌다 |
| 새 predictor | 이 지시문의 범위가 아니다. 수집, 학습, ranking, 추가 run은 별도 지시문으로 한다. 여기서는 평가 기준 문서를 저장하고 읽기 전용 확인만 한다 (E6) |
| 고정 값 | n=5, N_cand=5, α=0.3, β=1.0, ε=1, T_v=3 s, T=3 s |
| 주 실험 | 7/29와 같은 155 cell을 최종 code로 전부 다시 돌린다. Shedding은 off다 |
| NPU LLM | `HF_HUB_OFFLINE=1` 로 cache의 `W8` snapshot (`f53e1b5a…`) 을 쓴다. `model_registry.py` 는 고치지 않는다 |
| `bg.sync` | 동작을 고치지 않는다. 시각 기록으로 길이만 잰다. Revert에서 부르게 하는 것 (F8) 만 더한다 |
| Bound의 k, L | k는 실제로 적용하고 검증한 후보만 센다. L은 첫 위반부터, 건너뛰지 않은 첫 후보가 서비스를 시작할 때까지다 |
| 측정과 주장 | 이 지시문은 시간을 재기만 한다. 상한을 주장하지 않는다. 설정값과 관측값을 나눠 적는다 |
| Miss rate | (늦게 완료 + queue-full drop + policy drop + 전환 중 유실) / 전체 도착. 구간은 run 전체다 (6절) |
| 복구 시각 | 평가용 V로 판정한다. Controller의 확정 시각과 따로 낸다 (6절) |
| 배치의 SLO 판정 | 전수 측정의 판정은 평가용 V (`v_score_noreset`) 로 한다. Controller가 후보를 확정하는 기준과는 다른 지표다 (5절 4.2) |
| 실제 부하 | 모든 run에서 view별 도착 비를 낸다. Feeder는 고치지 않는다 |
| Oracle 기준 | 5절 4.2에 적었다. 전수 측정은 64개 배치 × 5회다 |
| 비교 대상 | 순위 없는 탐색 (무작위 순서) 을 Q3, Q5에 넣는다. 고정 기본 배치 (all-CPU) 는 전수 측정의 해당 run을 쓴다 |
| N_cand 민감도 | Q3, 조건 A ranking, 예산 5와 7, 각 5회. 주 실험과 섞지 않는다 |
| Shedding 사례 | C3 NPU 0.70 (60 fps/view, B=8000, vision-3, CPU–NPU) 하나. On 5회, off 5회 |
| Q1.5, Q1.1, C3 | 다시 돌리지 않는다. 7월 값은 이번 campaign으로 바뀌지 않는다 |
| 7월과 12월 | 두 시기의 값을 한 통계로 합치지 않는다 |
| 재시도 | 한 `run_id` 의 시도는 3회까지다. 닿으면 미완료로 두고 campaign은 계속한다 |
| Hot-swap의 frame 유실 | 유실이 생기는 동작은 고치지 않는다. 세기만 한다 |
| 기존 timer | 바꾸지 않는다. 의도하지 않은 재시작이 난 run은 "실행 실패"로 판정한다 |
| Q3, Q5의 Stop-restart | 재시작이 없는 in-place 경로다. 그대로 돌리고 결과표에 표시한다 |
| Section II 동기 실험 | 다시 재지 않는다 |
| 장비 | CPU는 Intel Core Ultra 9 285K다. 7월 run도 같은 장비였다 (미선님 확인) |
| 통계 | 표준편차는 n−1로 나눈다. 규칙은 6절에 적었다 |

## 2. 공통 규칙

**저장소와 파일**

1. 작업 저장소는 `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling` 이다. `/home/msyu/PycharmProjects/multimodel-scheduling-mobilint` 는 읽기만 한다. 그 저장소에서 checkout, worktree, stash를 하지 않는다.
2. Code 수정은 branch `jsa_impl` 에서만 한다. 새 commit은 `23c2e31` 위에 쌓는다. 기존 commit을 고쳐 쓰지 않는다. `git push` 는 하지 않는다. `ubuntu_gpu_fsrr` (`12b77b4`) 는 건드리지 않는다.
3. Tracked 파일에 commit되지 않은 수정이 있으면 측정 run을 시작하지 않는다. Run manifest의 `repo_commit` 이 실행한 code를 가리켜야 한다.
4. 고쳐도 되는 기존 파일은 다음뿐이다. `boundguard.py`, `adaptive_deploy.py`, `unified_viewer.py`, `view_handlers.py`, `runtime/background_llm.py`, `runtime/bg_entry.py`, `scripts/run_scenario.py`. 이 안에서 할 수 없는 기록은 만들지 않고 "확인 못 함"으로 보고한다.
5. 고치지도 지우지도 않는 것: `xgboost_model/artifacts/`, `rankings/`, `schedules/`, `runs/`, `docs/`, `fig/`, `paper/`, `manuscript/`, `model_registry.py`, 저장소 최상위 `predictions.csv`, 기존 `results/performance_*.json`, `jsa_rerun/01_rankings_gkf/out/`, `jsa_rerun/05_campaign/schedules/`. 실행기가 `results/` 에 새 파일을 쓰는 것은 괜찮다.
6. 새 script와 산출물은 `jsa_rerun/` 아래에만 둔다. 이번 E단계의 산출물은 `jsa_rerun/04_pilot3/` 에 둔다. Run tag는 `jsa1p3` 로 시작한다. Campaign의 tag는 `jsa1` 로 시작한다.
7. Hugging Face cache의 파일을 고치거나 지우지 않는다. Model을 새로 받지 않는다. `HF_HUB_OFFLINE` 은 wrapper가 그 run의 환경에만 준다.

**동작**

8. 새 동작은 모두 환경 변수 switch 뒤에 둔다. 기본값은 꺼짐이다. Switch를 모두 끄면 동작과 출력 형식이 `12b77b4` 와 같아야 한다.
9. 실행 동작을 바꾸는 수정은 F8 하나뿐이다. 그 밖의 수정은 기록만 한다.
10. Queue에 들어가는 frame의 자료 구조를 바꾸지 않는다. Feeder의 동작을 바꾸지 않는다.
11. Predictor를 다시 학습하지 않는다. Ranking과 본실험 schedule을 다시 만들지 않는다. 원고를 고치지 않는다. 그림을 다시 그리지 않는다.

**판정과 보고**

12. 판정 기준은 계산하기 전에 script 머리말에 적는다 (E단계는 `check_load.py`, `analyze_pilot3.py`). 결과를 보고 조건, 기준, 허용치, seed를 바꾸지 않는다. 통과시키려고 실행 동작, 통과 규칙, 구간 정의를 바꾸지 않는다.
13. 숫자는 파일이나 명령 출력에서 읽은 값만 쓴다. 확인하지 못한 것은 "확인 못 함"이라고 쓰고 이유를 적는다.
14. 논문에 불리한 결과도 그대로 적는다. 판정에는 해석을 붙이지 않는다. 표와 정해진 판정 값만 적는다.
15. "상한", "보장"이라는 말을 보고에 쓰지 않는다. 대표 상수를 정하지 않는다.
16. 보고는 한국어로 쓰고 기술 용어는 영어로 둔다. 문장은 짧게 쓴다.

## 3. 이미 구현된 계측의 정의 (참조)

집계와 판정이 이 정의를 쓴다. 새로 구현하는 것은 4절의 F8, F9뿐이다.

### 3.1 Switch

| Switch | 내용 |
|---|---|
| `FSRR_PHASE_TS=1` | 구간별 시각 기록 (`[T]` 줄) |
| `FSRR_ACCT_CUM=1` | Run 단위 누적 counter와 `v_score_noreset` |
| `FSRR_SHED=1` | Queue shedding |
| `FSRR_REVERT_BG_SYNC=1` | Revert가 LLM도 되돌린다 (F8, 이번에 구현) |

### 3.2 `[T]` event

한 줄의 형식은 `[T] <epoch_s.ms> <mono_s.ms> <event> key=value …` 다. 구간 길이는 monotonic 값으로만 계산한다. Epoch은 `metrics.csv` 와 대조할 때만 쓴다.

| Event | 뜻 |
|---|---|
| `rate_change` | 부하 주입 (feeder rate가 실제로 바뀐 시각) |
| `first_violation`, `first_below_eps` | `v_score` 가 처음 ε을 넘은 시각, 처음 ε 이하로 내려온 시각. 1 s tick마다 읽는다 |
| `controller_active` | Controller가 켜진 시각 |
| `skip` | 이미 실행 중인 배치라 건너뛴 후보 |
| `apply_start`, `apply_done` | 후보 적용의 시작과 끝. View별, background 모델별. `apply_start` 에는 그 시점의 backlog가 붙는다 |
| `first_done` | 전환으로 바뀐 view마다, 새 worker가 처음 완료한 시각 |
| `validate_start`, `validate_end` | 검증의 시작과 끝. 끝에는 판정과 controller가 쓴 값 (V, L_SLO, 기울기, `svc_rate`, view별 drop 차분) 이 붙는다 |
| `advance` | 검증 없이 trigger가 다음 후보로 넘긴 시각 (`v-above`) |
| `cand_timeout` | 후보당 시간이 다 된 시각. 설정된 시각과 실제 시각이 붙는다 |
| `exhausted` | 후보를 다 썼는데 확정도 revert도 없는 경우 |
| `commit` | 확정 |
| `revert_start`, `revert_done` | Revert의 시작과 끝 |
| `restart_start`, `restart_done` | Stop-restart의 정지와 재개 |
| `bg_sync_start`, `bg_sync_ready` | `bg.sync` 의 시작과 끝. 부모 쪽과 child 쪽. Child에는 `outcome` (loaded / load_failed) 과 `load_ms` 가 붙는다 |
| `bg_first_token` | LLM의 첫 `generate()` 호출이 끝난 시각과 그 호출의 시작 |
| `placement_check` | `revert_done` 직후와 run 끝. View와 background 모델마다 목표 장치와 실제 장치 |
| `warmup_reset` | `_begin_measurement_window` 가 실행된 시각 |
| `shed_due`, `shed_judge`, `shed_first_drop` | Shedding의 예정 판정 시각, 실제 판정 시각, 첫 policy drop 시각 |

### 3.3 누적 counter (`metrics.csv` 의 view별 열)

Run 시작부터 세고 어떤 reset에도 지워지지 않는다. BoundGuard의 판단은 기존 값을 쓴다. 새 값은 기록에만 쓴다.

| 열 | 뜻 |
|---|---|
| `arrived_cum` | Feeder가 만든 frame 수. Queue에 들어간 것과 거절된 것을 모두 센다 |
| `done_cum` | 완료한 frame 수 |
| `late_cum` | 완료했지만 deadline을 넘긴 frame 수 |
| `qfull_cum` | Queue가 가득 차서 거절된 frame 수 |
| `policy_cum` | Shedding 정책이 지운 frame 수 |
| `xfer_lost_cum` | 전환 때 잃은 frame 수 |
| `retired_pending` | 교체된 옛 queue에 지금 들어 있는 frame 수. 실행 중에는 유실로 세지 않는다 |
| `qlen` | 그 시점의 queue 길이 |

- `v_score_noreset`: reset으로 비워지지 않는 latency window로 같은 식의 V(t) 를 계산한 값이다.
- 계정 식: `arrived = done + qfull + policy + xfer_lost + qlen + retired_pending + 처리 중`.
- `[ACCT_FINAL]`: Run 종료 처리에서 feeder와 worker가 멈추고 이관이 끝난 뒤의 view별 마지막 값이다. 옛 queue에 남은 수는 여기서 `xfer_lost` 로 확정된다. Miss rate와 종료 계정은 이 줄로 계산한다.

### 3.4 구간과 끝점 (`06_results/export_phase_times.py`)

건너뛰지 않은 후보 j마다 시각 넷을 쓴다 (monotonic).

| 기호 | 뜻 |
|---|---|
| a_j | 그 후보의 첫 `apply_start` |
| s_j | 그 후보의 마지막 `apply_done` (서비스 시작) |
| v_j | `validate_start` |
| d_j | `validate_end` (결정 시각) |

| 값 | 정의 |
|---|---|
| L | (건너뛰지 않은 첫 후보의 s) − 첫 위반 시각. 건너뛰는 데 든 시간이 여기에 들어간다 |
| 서비스 뒤 검증 시간 | d_j − s_j |
| 다음 후보로의 전환 시간 | s_(j+1) − d_j. 간격 (d_j → a_(j+1)), `bg.sync`, hot-swap (a → s) 으로 나눠 낸다 |
| E1 | 확정된 후보가 서비스를 시작한 시각까지. L + 기각된 후보마다 (서비스 뒤 검증 시간 + 다음 후보로의 전환 시간) |
| E2 | 확정 결정 시각까지. E1 + 확정된 후보의 (d − s) |
| E3 | Revert가 끝난 시각까지 (revert 경로만). L + 모든 후보의 (d_j − s_j) + 후보 사이 전환 시간 + (`revert_done` − d_마지막) |

- 구간의 합과 (끝점 − 첫 위반 시각) 의 대조는 집계 code의 점검일 뿐이다. `apply_done` 이 실제 서비스 시작인지는 `first_done_s` = (`first_done` 시각) − s_j 로 따로 본다. 값만 적고 판정하지 않는다. 음수는 따로 표시한다.
- `pre_service_s` = max(0, s_j − v_j). `validate_window_s` = d_j − v_j.
- `v-above` (A) 에는 검증 창이 없다. d_j 자리에 `advance` 나 `cand_timeout` 의 시각을 쓰고 위 두 열은 "해당 없음"으로 둔다.
- 건너뛴 후보는 k에 세지 않는다. `k_evaluated` 와 `k_traversed` 를 둘 다 낸다.
- 비교용으로 두 값도 낸다. `L + k·(T_v + max δ)` 와 `T + N_cand·(T_v + δ)`.

### 3.5 Queue shedding의 설계

- Class는 둘이다. Vision foreground는 latest-value다. LLM은 지우지 않는다.
- Latest-value 삭제: 켜진 view는 put 직전에 queue의 frame을 모두 지우고 새 frame을 넣는다.
- 발동은 확정된 뒤에만 판단한다. Revert로 끝난 run에는 적용하지 않는다.
- 확정 시각 `t_c` 에 `D = Q(t_c) / (μ̂ − λ̂)` 를 계산한다. `μ̂` 와 `λ̂` 는 확정된 후보의 검증 구간에서 잰다.
- `t_c + D + T` 에 `V(t) > ε` 이면 발동한다. `μ̂ − λ̂ ≤ 0` 이면 "기준 미정의"로 기록하고 발동하지 않는다.
- 판정은 예정 시각 이후에만 한다. Timer가 이르게 울리면 다시 예약한다.
- 적용 대상은 그 시점에 view별 latency의 3 s 평균이 SLO보다 큰 view다.
- 정책이 지운 frame은 `policy_cum` 으로 따로 센다.

### 3.6 Run 환경과 schedule

- Wrapper (`05_campaign/run_scenario_jsa.py`) 가 run마다 `run_env.json` 을 쓴다. `run_id`, 장비 (CPU model, GPU model과 driver, memory, NPU 장치, kernel), Python과 주요 package version, branch와 commit, 켜진 switch, `HF_HUB_OFFLINE`, LLM snapshot의 commit과 model 파일 sha256, 예정 관측 종료 시각의 규칙이 들어간다.
- Campaign은 `05_campaign/run_campaign_jsa.py` 로 돌린다. 출력 root는 `jsa_rerun/05_campaign/runs/` 다. Tag는 `jsa1` 로 시작하고 밑줄 없이 붙인다.
- 새 schedule을 만들 때의 규칙 (Oracle 비교 run, 진단 run):
  - 그 scenario의 주 실험 schedule에서 `combination_stable` 과 `combination_burst` 블록을 그대로 복사하고 `cand_*` 블록만 새로 쓴다.
  - Ranking을 바꿔 생성기에 주지 않는다. 그러면 burst 배치까지 바뀐다.
  - `check_schedules.py` 로 초기 배치, burst 배치, rate, duration, buffer, background 설정을 주 실험 schedule과 대조한다. 하나라도 다르면 실행하지 않는다.

## 4. E단계: 본실험 전 확인

### E1. 실제 부하 대조 (`04_pilot3/load_check.md`)

**물음.** 같은 scenario의 method들이 같은 부하를 받았는가. 설정한 rate가 실제로 들어갔는가. 부하가 배치에 따라 달라지는가.

대상은 pilot 2차의 켠 run 14개다. R14의 실패한 첫 시도는 따로 적는다.

**먼저 code에서 확인한다**

- `arrived_cum` 이 queue가 가득 차 거절된 도착까지 세는지. 복제한 frame (`n_copies`) 을 하나씩 세는지.
- View마다 한 번에 넣는 수 (`n_copies`) 와 source 간격이 어떻게 정해지는지.
- Background LLM은 closed loop다. 도착 비를 내지 않고 생성 횟수와 간격만 따로 적는다.

**계산**

- 도착 비 = `arrived_cum` 의 증가량 / (설정 rate × 구간 길이). Vision view마다 낸다.
- 구간은 `[T]` event로 나눈다. Stable, burst (첫 후보 적용 전), 후보마다, 확정 뒤 hold, revert 뒤.
- Counter는 1 s 행에만 있다. 구간 안에 완전히 들어온 행만 쓴다.
- 구간마다 양자화 폭 q = `n_copies` / (설정 rate × 구간 길이) 를 함께 적는다.
- "부하 증가 뒤 전체" 구간도 낸다. `rate_change` 부터 run 끝까지다. 설정 도착 수는 구간별 rate로 더한다.

**판정 (미리 정한 기준)**

| 기준 | 내용 | 판정 |
|---|---|---|
| L1. Method 사이 | 같은 scenario, 같은 view에서 "부하 증가 뒤 전체" 도착 비의 run 사이 (최대 − 최소) | 0.05 이하이면 "같음" |
| L2. 설정 대비 | 도착 비 | 0.95 이상이면 "설정대로", 아니면 "미달" |
| L3. 배치 사이 | 한 run 안에서 같은 view, 같은 rate의 구간들 사이 도착 비의 (최대 − 최소). 각 구간의 q를 더해 허용한다 | 0.05 + q 이하이면 "배치와 무관" |

- L1의 묶음: Q3 조건 (R02, R04, R06, R10, R14), Q4 (R07, R09, R11), Q1.3 GPU (R12, R13), C3 NPU (R16, R17). R08과 R15는 혼자라서 L1을 내지 않는다.
- Static (R12) 은 burst만 있다. 같은 rate 구간끼리 비교한다.
- 전체 판정은 셋 중 하나다. "부하 같음 (L1과 L3 모두 통과) / 부하 다름 / 확인 못 함".
- L2의 "미달"은 전체 판정을 바꾸지 않는다. 사실로 보고한다.
- **"부하 다름"이면 고치지 않는다.** 어느 method, 어느 배치, 어느 view에서 얼마나 다른지 적고 E5까지 마친 뒤 보고한다.

**7월과 12월의 비교 (참고)**

- 7월 run에는 도착 counter가 없다. `served + drop` 으로만 도착 수를 추정할 수 있다.
- Q3 BoundGuard의 7/29 5 run과 12월의 켠 run 3개를 같은 식 (`served + drop`) 으로 구간별로 비교한다. 12월은 `arrived_cum` 값도 나란히 적는다.
- 계산할 수 없는 값은 "확인 못 함"으로 적는다. 판정은 붙이지 않는다.

### E2. `xfer_lost` 는 miss에 한 번만 들어가는가 (`04_pilot3/xfer_once_check.md`)

- R07을 `[ACCT_FINAL]` 의 값으로 다시 계산한다. `miss = (late + qfull + policy + xfer_lost) / arrived`. 항마다 값을 적고 보고의 0.7330과 대조한다.
- `xfer_lost` 로 센 frame이 `done`, `late`, `qfull`, `policy` 어디에도 다시 들어가지 않는지 code에서 확인한다.
- 켠 run 14개 모두에서 `transitions.csv` 의 `xfer_lost` 합이 `acct_final` 의 값과 같은지 확인한다.
- 이 합 검사를 4단계의 집계에 넣는다.

### E3. 7월 Q5의 stable 배치와 시각 (`04_pilot3/q5_0729_check.md`)

- 7/29 Q5 run 20개의 실행 log와 `schedule_snapshot.yaml` 에서 stable 구간의 실제 배치를 모델별로 적는다. Log의 load 줄과 snapshot이 같은지 대조한다.
- Run마다 세 시각을 따로 적는다. 첫 위반, 부하 증가, controller 활성화. 7월 기록은 1 s 해상도다.
- R08 (12월) 의 같은 세 시각을 나란히 적는다.

### E4. Code 수정과 집계 추가

**F8. Revert가 LLM도 되돌린다 (`FSRR_REVERT_BG_SYNC`, 기본값 꺼짐)**

배경은 `offline_report.md` 1-6이다. `_revert_to_best` 는 `update_combination` 을 직접 부르고 `bg.sync` 를 부르지 않는다. 그래서 revert 뒤에 LLM이 마지막 후보의 장치에 남는다.

- Switch가 켜져 있으면 revert 때 복귀 목표 배치로 `bg.sync` 를 부른다. 후보 전환 (`_run_next`) 과 같은 호출, 같은 순서로 한다. `bg.sync` 가 끝난 뒤에 vision을 hot-swap하고, 그 뒤에 hold timer를 건다.
- 목표의 LLM 장치가 현재와 같으면 `bg.sync` 는 할 일이 없다. 그때는 지금의 동작과 같다.
- 기록: `revert_start`, `bg_sync_start`, `bg_sync_ready` (부모와 child), `bg_first_token`, `revert_done`, `placement_check`.
- `revert_done` 은 vision의 hot-swap과 LLM 준비가 모두 끝난 시각이다. E3에는 LLM 이동 시간이 들어간다. LLM 이동 시간을 따로도 낸다.
- 고치는 곳은 `boundguard.py` 다. Switch를 끄면 `12b77b4` 와 같다.
- 4단계의 모든 run에서 이 switch를 켠다.

**F9. Feeder 설정의 기록 (`FSRR_PHASE_TS`)**

- Rate가 정해지거나 바뀔 때마다 view별로 한 줄을 찍는다. 설정 rate, `n_copies`, source 간격.
- 값을 읽어 찍기만 한다.

**집계 (`jsa_rerun/06_results/`)**

| 파일 | 내용 |
|---|---|
| `export_load.py` → `load.csv` | Run, view, model, 구간, 장치, 설정 rate, 도착 증가량, 구간 길이, 도착 비, q, `n_copies` |
| `per_run.csv` (더함) | `load_ratio_post`, `acct_row_exceed_n`, `t_first_violation`, `t_rate_change`, `t_controller_active`, `t_commit`, `t_recover` |
| 전수 측정 요약 (더함) | 5절 4.2의 "함께 낼 표" |

### E5. 진단 run (pilot 3차, `jsa_rerun/04_pilot3/`)

모든 run은 `FSRR_PHASE_TS=1`, `FSRR_ACCT_CUM=1`, `HF_HUB_OFFLINE=1` 이다.

**진단용 schedule.** `05_campaign/schedules/` 의 Q3 BoundGuard schedule (12월에 새로 만든 것) 에서 cand_5만 바꾼 것이다. 바꾼 cand_5는 모든 vision과 LLM이 CPU인 배치다. 이 파일은 `04_pilot3/schedules/` 에만 두고 본실험에 쓰지 않는다. 만든 뒤 후보 다섯 개의 배치를 표로 적는다.

- 의도: cand_2–4는 LLM이 GPU에 있고 기각된다. 바꾼 cand_5는 LLM이 CPU에 있고 기각된다. 그러면 LLM 이동이 필요한 revert가 생긴다.

| 번호 | Run | `FSRR_REVERT_BG_SYNC` | 확인할 것 |
|---|---|---|---|
| T1 | Q3 BoundGuard, 진단용 schedule | 켬 | LLM 이동이 필요한 revert. 고친 경로 |
| T2 | T1과 같은 schedule | 끔 | 고치기 전의 동작. 판정기가 불일치를 잡는지 |
| T3 | Q4 BoundGuard | 켬 | LLM이 없는 revert가 pilot 2차의 R07과 같은지 |
| T4 | Q6 A | 켬 | LLM이 있는 scenario의 변형 A |
| T5 | Q3 BoundGuard, `05_campaign/schedules/` 의 schedule | 켬 | 확정 경로가 그대로인지 |

**통과해야 하는 것**

1. T1: 경로가 revert다. `revert_llm_move_needed` 가 "예"다. `revert_start` 와 `revert_done` 사이에 `bg.sync` 의 부모와 child 기록이 있다. Child의 `outcome=loaded` 와 목표 장치에서의 `bg_first_token` 이 있다. Revert 직후와 run 끝의 `placement_check` 가 vision과 LLM 모두 "일치"다.
2. T2: 경로가 revert다. `revert_llm_move_needed` 가 "예"다. `revert_placement` 가 LLM에서 "불일치"다.
   - "일치"로 나오면 code를 읽은 결과와 다르다. 멈추고 보고한다.
3. T3: 경로가 revert다. Revert 구간에 `bg.sync` 기록이 없다. `revert_placement` 가 "일치"다.
4. T5: 결정 순서가 7/29 q3 BoundGuard와 같다.
5. T1–T5: 완료 판정 (5절 4.7) 이 "유효"다. `acct_final` 이 있고 run 끝의 계정 차이가 허용치 이내다. `load FAILED` 가 없다. 허용치는 pilot 1의 `analyze_pilot.py` 값을 그대로 쓴다.
6. T1, T3: 3.4의 구간 합과 (끝점 − 첫 위반 시각) 의 차이가 0.01 s 이하다 (집계 code 점검).
7. Switch를 모두 끈 CPU smoke test가 `12b77b4` 와 같다.

- T1이나 T2에서 revert가 나지 않으면 (최선 배치가 현재 배치인 경우) "재현 안 됨"으로 적고 한 번만 다시 돌린다. 그래도 안 나면 보고한다.
- 의도하지 않은 재시작으로 "실행 실패"가 나오면 한 번 다시 돌린다. 실패한 directory는 남긴다.
- 계측 code나 F8의 잘못이면 한 번 고쳐서 해당 run을 다시 돌려도 된다. 무엇을 고쳤는지 적는다. 두 번째에도 실패하면 멈춘다.

**반드시 보고하는 것**

- T1의 revert 구간. `bg.sync` 의 길이, vision hot-swap의 길이, E3.
- T1과 T2의 run 끝 배치 (vision과 LLM) 와 마지막 `v_score`.
- T4가 간 경로. Revert였으면 `revert_placement` 와 `revert_llm_move_needed`.
- T1–T5의 도착 비 (`load.csv`). E1과 같은 기준으로 적는다.

### E6. 읽기 전용 확인 (장비 없음)

Code를 고치지 않는다. Run을 돌리지 않는다. E6-1은 E4의 commit 전에 한다. E6-2와 E6-3은 E1–E5와 같은 때에 해도 된다. E5를 막지 않는다.

**E6-1. 평가 기준 문서의 저장**

- 미선님이 함께 준 `BoundGuard_새predictor_평가기준_20261208.md` 를 `jsa_rerun/07_predictor_v2/` 에 그대로 저장한다. 내용을 고치지 않는다.
- 파일의 sha256과 저장한 시각을 `PRECAMPAIGN_REPORT.md` 에 적는다.
- 이 파일이 git의 tracked 파일이 되면 E4의 commit에 함께 넣는다. Pilot 3차와 campaign이 같은 commit으로 돌아야 하기 때문이다.
- 이 문서의 내용을 실행하지 않는다. 새 predictor의 수집, 학습, ranking은 하지 않는다.

**E6-2. 수집 경로와 도착 counter의 연결 (`04_pilot3/collect_link_check.md`)**

물음: 7월의 학습 data 수집을, 도착 counter를 켠 채로 다시 할 수 있는가. 무엇을 고쳐야 하는가.

- 7월 수집의 경로를 적는다. Repo B의 runner (`scripts/collect_run.py`), 실행 진입점, commit, 환경 변수, schedule 파일.
- Repo A (`jsa_impl`) 에 같은 진입점이 있는지 확인한다. 그 경로에서 `FSRR_ACCT_CUM` 의 counter와 `[ACCT_FINAL]` 이 기록되는지 code로 확인한다.
- 수집 때의 runtime code (repo B의 수집 commit) 와 repo A `12b77b4` 의 차이를 파일 단위로 적는다. Feeder code (classification feeder, video feeder) 가 같은지는 따로 적는다.
- 수집 창 하나에서 4.2의 판정에 필요한 기록 (1 s 행의 `v_score_noreset`, `arrived_cum`, `done_cum`) 이 나올 수 있는지 적는다.
- 고쳐야 할 것이 있으면 파일 목록으로 적는다. 규칙 4번의 허용 파일 밖이면 그렇게 표시한다. 고치지는 않는다.
- 판정은 셋 중 하나다. "연결 가능 (수정 없음) / 수정 필요 (목록) / 확인 못 함".
- Repo B는 읽기만 한다. Checkout, worktree, stash를 하지 않는다. `git show` 나 `git archive` 로 scratch에 풀어 읽는 것은 된다.

**E6-3. 7월 trace에서 판정을 복원할 수 있는가 (`04_pilot3/trace_verdict_check.md`)**

물음: 7월 수집 trace (`/home/msyu/trace_backup/full_collection_540_traces.tar.zst`) 로 4.2의 run 판정을 창마다 다시 계산할 수 있는가.

- 판정의 요소마다 따로 답한다.

| 요소 | 내용 |
|---|---|
| 평가용 V | Reset이 없는 window로 계산한 1 s 행의 V |
| 멈춘 view | 직전 3 s의 도착 수와 완료 수 |
| 기록 충분성 | 마지막 10 s의 행 수와 공백 |
| 무손실 표시 | Queue-full drop과 그 밖의 유실 수 |

- 답은 요소마다 "복원 가능 / 일부만 (조건을 적는다) / 불가"다. 근거는 trace의 field와 code의 식이다.
- 계산이 실제로 도는지는 창 3개로만 확인한다. 값은 창별로 적는다.
- 앞의 세 요소 가운데 하나라도 "불가"나 "일부만"이면 7월 창의 판정은 "판정 불가"다. 약한 판정을 새로 만들지 않는다.
- **비율을 내지 않는다.** 만족인 창의 비율, predictor의 1순위가 위반한 비율을 7월 trace로 계산하지 않는다. 모든 요소가 "복원 가능"이어도 여기서 멈추고 보고한다.
- Archive는 읽기만 한다. Scratch에 풀고, 끝나면 지운다.

### 멈춤

`04_pilot3/PRECAMPAIGN_REPORT.md` 를 쓴다.

1. E1의 전체 판정과 표 (L1, L2, L3, 7월과 12월).
2. E2, E3의 결과.
3. E6의 결과. 평가 기준 문서의 sha256, 수집 경로 연결의 판정, 7월 trace의 요소별 답.
4. 고친 파일과 commit.
5. Pilot 3차의 통과 판정표.
6. 반드시 보고하는 것.
7. 새로 확인된 사실.
8. 4단계의 run 수와 예상 시간.
9. 정해 주셔야 할 것.

그리고 멈춘다.

## 5. 4단계: 재실행 campaign (승인 뒤)

**시작 조건**

- 미선님의 승인 문장이 있다.
- E1의 전체 판정이 "부하 같음"이다. 그렇지 않으면 그에 대한 미선님의 결정이 있다.
- Pilot 3차의 통과 조건이 모두 통과다. 그렇지 않으면 그에 대한 미선님의 결정이 있다.

**환경과 switch**

- 모든 run: `HF_HUB_OFFLINE=1`, `FSRR_PHASE_TS=1`, `FSRR_ACCT_CUM=1`, `FSRR_REVERT_BG_SYNC=1`.
- `FSRR_SHED=1` 은 4.4의 켠 run에만 준다.
- Ranking과 schedule은 `01_rankings_gkf/out/` 과 `05_campaign/schedules/` 의 것을 그대로 쓴다.

### 4.1 주 실험 (155 run)

| Scenario | Method (각 5회) | Run |
|---|---|---|
| Q1.3 GPU, Q1.3 NPU | Static, Stop-restart, Adaptive, BoundGuard | 20, 20 |
| Q3, Q5 | Static, Stop-restart, Adaptive, BoundGuard | 20, 20 |
| Q6, §4b, Q4 | BoundGuard, A, B, C, Adaptive | 25, 25, 25 |

### 4.2 Oracle

**전수 측정 (320 run)**

- 조건은 다섯이다. Q1.3 GPU (8개 배치), Q1.3 NPU (8), Q3 (16), Q5 (16), Q4 (16). 합이 64개고 각 5회다. §4b와 Q6는 따로 재지 않는다.
- 경로는 Adaptive와 같다. Mode 1, trigger 없음, stable 15 s, burst 10 s, `cand_1` 75 s, `--stop-after cand_1`. `cand_1` 에 그 배치를 넣는다. Rate, buffer, background, 초기 배치, burst 배치는 그 scenario의 주 실험과 같다.

**Run의 판정 (셋 중 하나)**

판정 구간은 관측이 끝나기 전 마지막 10 s다. `metrics.csv` 의 행으로 판정한다.

| 판정 | 조건 |
|---|---|
| 판정 불가 | 마지막 10 s에 행이 8개 미만이다. 또는 행 사이 공백이 2 s를 넘는다. 또는 필요한 열이 없다 |
| 미충족 | 기록은 충분하다. 그런데 어떤 행에서 `v_score_noreset > ε` 다. 또는 어떤 행의 직전 3 s 동안 어떤 foreground view에 도착은 있는데 완료가 없다 |
| 만족 | 기록이 충분하고 위 두 경우가 없다 |

- 직전 3 s의 도착과 완료는 `arrived_cum` 과 `done_cum` 의 차분으로 센다. 그 3 s 동안 도착이 없는 view는 멈춘 것으로 보지 않는다.
- "무손실"은 따로 표시한다. 마지막 10 s 동안 `qfull_cum`, `policy_cum`, `xfer_lost_cum` 이 늘지 않으면 무손실이다. 만족 판정에는 쓰지 않는다.
- 판정 불가인 run은 한 번 다시 돌린다. 다시 판정 불가면 그대로 둔다.

**배치의 판정 (5회의 요약)**

| 요약 | 조건 |
|---|---|
| 만족 | 5회 모두 만족이다 |
| 경계 | 판정 불가인 run이 없고, 만족이 1–4회다 |
| 실패 | 판정 불가인 run이 없고, 만족이 0회다 |
| 판정 불가 | 판정 불가인 run이 남아 있다 |

- 표에는 횟수를 그대로 적는다 (`1/5`, `4/5` 처럼). 요약 이름만 적지 않는다.
- 정답 후보는 "만족"인 배치뿐이다. "경계"와 "판정 불가"는 정답 후보에서 뺀다.
- 배치마다 만족, 미충족, 판정 불가의 횟수와 무손실 횟수를 표로 낸다.
- 이 판정은 평가용 V (`v_score_noreset`) 로 한다. Controller가 후보를 확정하는 기준 (controller의 V, 기울기, saturation) 과는 다른 지표다.

**정답 배치 (규칙으로만 정한다)**

1. 만족인 배치만 후보다.
2. 후보가 여럿이면 foreground 완료 처리량의 5회 평균이 가장 큰 것을 고른다. 처리량은 `cand_1` 구간의 vision `done_cum` 증가분을 구간 길이로 나눈 값이다.
3. 최댓값과의 차이가 1% 안인 배치는 같다고 본다. 같으면 조건 B ranking의 순위가 높은 것을 고른다.
4. 만족인 배치가 없으면 "oracle 없음"이다. 그 조건에서는 아래 비교 run을 돌리지 않는다. 이때 "경계인 배치가 있음"과 "모든 배치가 실패"를 나눠 적는다.
5. 정답 배치가 무손실인지도 함께 적는다.

**비교 run (조건마다 새로 5회씩)**

- Oracle-direct: Adaptive 경로에 정답 배치를 `cand_1` 로 준다.
- Oracle-first: BoundGuard 경로에 정답 배치를 1순위로 준다. `cand_2..5` 는 조건 B ranking에서 정답 배치를 뺀 상위 4개다. 검증은 그대로 한다.
- 대상은 Q1.3 GPU, Q1.3 NPU, Q3, Q5다. 40 run이다. Q4에 정답 배치가 있으면 10 run을 더한다.
- Schedule은 3.6의 규칙으로 만들고 `check_schedules.py` 를 통과시킨다.
- 전수 측정의 run을 비교 run으로 다시 쓰지 않는다.

**전수 측정에서 함께 낼 표**

- 조건마다 만족, 경계, 실패, 판정 불가인 배치의 수와 목록.
- 조건 B ranking의 1–5위 배치마다 판정별 횟수 (`만족 수/5`) 와 요약.
- **1순위의 판정.** 만족인 배치가 있는 조건에서 센다. 셋으로 나눈다.

| 이름 | 조건 |
|---|---|
| 1순위 만족 | 1순위 배치의 요약이 만족이다. 정답 배치와 달라도 실패로 세지 않는다 |
| 1순위 경계 | 요약이 경계다. 성공에도 실패에도 넣지 않는다 |
| 1순위 추천 실패 | 요약이 실패다 |

- 1순위 배치가 판정 불가인 조건은 따로 적는다.
- 만족인 배치 가운데 조건 B ranking의 최고 순위. 6위 이하 (6위 포함) 면 "예산 밖"으로 표시한다.
- 실측 점수 (S = y1 + β·y3 − α·y2) 로 최선인 배치의 ranking 순위.
- 배치별 도착 비. 같은 조건 안에서, 같은 view의 (최대 − 최소).
- 해석은 붙이지 않는다. 조건이 다섯 개뿐이므로 비율로 일반화하지 않는다. "다섯 조건 중 n개"로 적는다.

### 4.3 비교 대상

**고정 기본 배치 (추가 run 없음)**

- Q3와 Q5에서 all-CPU 배치로 바꾸고 유지하는 방식이다. 전수 측정의 all-CPU 배치 run 5개가 같은 실행이다. 그 run을 쓴다.

**순위 없는 탐색 (10 run)**

- BoundGuard 경로를 그대로 쓴다. 후보 순서만 무작위다. 초기 배치와 burst 배치는 주 실험과 같다.
- 2^N개 배치를 무작위로 섞어 앞의 5개를 `cand_1..5` 로 쓴다. 실행 중인 배치가 뽑히면 BoundGuard와 같은 규칙으로 건너뛴다.
- Seed는 rep r에 `20261207 + r` 이다. 순서를 schedule header에 적는다.
- Q3와 Q5에서 각 5회다.
- Offline으로 다음 값도 낸다. 만족인 배치가 K개일 때, 무작위 5개 안에 만족인 배치가 하나 이상 들어갈 확률 `1 − C(2^N − K, 5) / C(2^N, 5)`.

### 4.4 Shedding 사례 (10 run)

- 조건은 C3 NPU 0.70 하나다. BoundGuard 검증 경로로 돌린다. On 5회, off 5회다.
- Run마다 낼 값: 발동 여부, 기준 값 (Q, μ̂, λ̂, D), 예정 판정 시각, 실제 판정 시각, 첫 policy drop 시각, 위반 지속시간, miss rate, policy drop 수, queue-full drop 수, 종료 시 미완료 수.
- 한 번도 발동하지 않으면 그것이 결과다.

### 4.5 N_cand 민감도 (10 run)

- Q3, `gkf_*` + 조건 A ranking, BoundGuard. 예산 5로 5회, 예산 7로 5회다. 초기 배치와 burst 배치는 주 실험과 같다.
- 예산 7의 duration은 `cand_1..6` 20 s, `cand_7` 45 s다.
- 예산마다 무슨 일이 생겼는지만 기록한다. 확정한 후보, 끝난 경로, 시각.

### 4.6 실행 순서, `run_id`, 시간

| 묶음 | 내용 | Run | 예상 시간 |
|---|---|---|---|
| 1 | 주 실험 | 155 | 4.67 h |
| 2 | 전수 측정 | 320 | 9.33 h |
| 3 | 순위 없는 탐색, shedding, N_cand 민감도 | 30 | 0.92 h |
| 3 | Oracle-direct, Oracle-first | 40 (+10) | 1.44 h (+0.35 h) |
| 합 | | 545 (+10) | 16.35 h (+0.35 h) |

- 다시 돌리는 run은 이 시간에 들어 있지 않다.
- `campaign_plan.json` 의 `run_id` 를 쓴다. Oracle 비교 run은 정답 배치가 정해진 뒤 계획에 더하고 중복을 다시 확인한다.
- Run이 끝날 때마다 `campaign_state.jsonl` 에 `run_id`, 시도 번호, 완료 판정을 한 줄로 더한다.
- 다시 시작하면 완료 판정이 "유효"인 `run_id` 와 "미완료"로 확정된 `run_id` 만 건너뛴다. `(scenario, method, rep)` 로 건너뛰지 않는다.
- 묶음 2가 끝나면 정답 배치를 규칙대로 정하고 묶음 3을 이어서 한다. 승인을 다시 받지 않는다.
- 묶음을 시작할 때마다 장비 (GPU, `/dev/aries0`) 를 확인한다. 실패하면 멈춘다.

### 4.7 완료 판정

종료 코드로 정하지 않는다. 시도마다 셋 중 하나로 판정한다.

| 판정 | 조건 | 처리 |
|---|---|---|
| 유효 | 그 run이 실제로 간 경로의 예정 관측 종료 시각까지 `metrics.csv` 행이 있다 (마지막 행 시각 ≥ 예정 끝 − 2 s). 그 경로의 필수 event와 `acct_final` 이 모두 있다. `run_manifest.json` 과 `run_env.json` 이 있다. 아래 추가 규칙에 걸리지 않는다 | 그대로 쓴다. 복구하지 못한 run도 유효다 |
| 계측 실패 | 예정된 끝까지 실행했지만 반드시 나와야 할 기록이 빠졌다 | 같은 `run_id` 로 다시 돌린다 |
| 실행 실패 | 예정된 끝 전에 process가 끝났다. 또는 아래 추가 규칙의 실행 실패다 | 같은 `run_id` 로 다시 돌린다 |

**추가 규칙**

| 경우 | 판정 |
|---|---|
| Log에 `load FAILED` 가 있다. 또는 child의 `outcome=loaded` 가 LLM 시작 수보다 적다 | 실행 실패. 같은 scenario에서 연속 2번이면 campaign을 멈추고 보고한다 |
| `n_exec_start` (log의 `Starting execution with duration` 줄 수) 가 예정 횟수와 다르다 | 실행 실패 (의도하지 않은 재시작) |
| `acct_final` 줄이 없다. 또는 run 끝의 계정 차이가 허용치를 넘는다. 또는 전환별 `xfer_lost` 합이 `acct_final` 과 다르다 | 계측 실패 |

- 예정 횟수: mode 1과 Static은 1이다. Stop-restart는 배치가 바뀌는 전환 수 + 1이다 (Q1.3은 3, Q3과 Q5는 1).
- 이 규칙은 모든 method에 똑같이 쓴다. 결과 값 (V, 복구 여부, miss) 은 판정에 쓰지 않는다.
- 위반이 나지 않은 run도 유효다. 위반을 얻으려고 다시 돌리지 않는다.
- 행 단위의 계정 초과는 실패가 아니다. 횟수 (`acct_row_exceed_n`) 만 적는다.
- 첫 후보에서 확정해 뒤 후보를 실행하지 않은 것은 정상이다. 확정도 revert도 없이 후보를 다 쓴 경로도 그 경로의 기록이 있으면 유효다.
- 종료 코드는 기록한다. 비정상 종료면 마지막 필수 기록의 앞인지 뒤인지 적는다. 뒤면 유효로 두고 표시한다.
- 실패한 directory는 지우지 않는다. `FAILED.md` 를 남긴다.

**재시도**

- 한 `run_id` 의 시도는 3회까지다. 이 상한은 바꾸지 않는다.
- 3회 모두 실패하면 그 `run_id` 를 "미완료"로 적고 다음 run으로 간다. Campaign을 멈추지 않는다.
- 유효 run 수를 채우려고 새 `run_id` 를 만들지 않는다. Cell의 n은 유효 run 수 그대로다.
- 미완료 `run_id` 가 20개에 닿으면 campaign을 멈추고 보고한다.

**Revert로 끝난 run**

- `revert_placement` (일치 / 불일치 / 확인 불가) 와 `revert_llm_move_needed` (예 / 아니오 / 확인 불가) 를 적는다.
- F8을 켰는데도 "불일치"나 "확인 불가"가 나온 시도는 그대로 보고한다. 유효성은 위 규칙대로 판정한다. 그 cell을 "보류"로 표시한다. 다른 cell은 계속 돌린다.

## 6. 5단계: 집계와 보고 (`jsa_rerun/06_results/`)

### 통계 규칙

- 복구 여부: 복구한 run 수 / 유효 run 수 와 양측 95% Wilson 신뢰구간.
- 시간 (지속시간, 탐색, 안정화): 유효한 run이 모두 복구했을 때만 평균, 표준편차 (n−1), 95% 신뢰구간 (t 분포, 자유도 n−1) 을 낸다.
- 복구하지 못한 run은 관측 종료 시각에서 중도절단으로 표시한다. 그 시각을 복구 시간으로 넣지 않는다. 이때는 복구한 run의 값과 개수를 따로 적는다.
- 유효 run이 5개보다 적은 cell은 n을 적고 표시한다. n이 3보다 작으면 통계를 내지 않고 run별 값만 적는다.
- Cell의 통계는 두 가지로 낸다. 유효한 run 전체, 그리고 첫 시도가 유효했던 run만. 두 값이 다른 cell은 둘 다 보고한다.

### 시각과 복구

- Run마다 다섯 시각을 따로 낸다. 첫 위반, 부하 증가, controller 활성화, 확정, 복구.
- 평가용 V는 `v_score_noreset` 이다. Controller가 결정에 쓴 V는 복구 판정에 쓰지 않는다.
- 복구 시각 (`t_recover`) 은 `v_score_noreset` 이 ε 이하로 내려가 run 끝까지 유지되는 첫 시각이다. `v_score` 기준 값도 나란히 낸다.
- 확정했지만 관측 창 안에 복구하지 못한 run은 "확정, 미복구"로 적는다.
- Persistence는 두 기준으로 낸다. 첫 위반부터, 그리고 부하 증가부터.
- `v_score_noreset` 과 `v_score` 의 비교는 reset 직후 첫 tick이 3 s 창에서 빠진 뒤부터 한다.

### Miss rate

- 식은 `(late + qfull + policy + xfer_lost) / arrived` 다. `[ACCT_FINAL]` 의 값으로 계산한다.
- 구간은 run 전체다. 최초 warm-up 구간도 들어간다. 분자와 분모에 같은 구간을 쓴다.
- 종료 시 미완료 요청 (`arrived − done − qfull − policy − xfer_lost`) 은 따로 적는다. 분자에 넣지 않는다.
- Queue-full drop, policy drop, 전환 중 유실은 나눠서도 보고한다.

### 부하

- 모든 run에서 `load.csv` 를 낸다.
- Cell 표에 view별 도착 비 (부하 증가 뒤 전체) 의 평균을 함께 낸다.
- 조건마다 E1의 L1을 method 사이에 적용한다. 0.05를 넘는 조건은 "부하 다름"으로 표시한다. Run을 빼지 않는다.

### Q1.5의 7월 값

- Stop-restart β_B=0.5의 22.93%와 22.42%는 "7월 기록에서 reset으로 누락된 drop을 보정해 재계산한 miss rate"라고 적는다.
- "하한"이라는 말은 복원한 drop 수에만 쓴다. Miss rate에는 쓰지 않는다.
- 한계를 함께 적는다.
  - Drop은 1 s 간격으로만 남아 있다. Reset 직전의 증가분은 빠질 수 있다.
  - 종료 시 미완료 요청은 7월 기록에 없다. 도착 수는 `served + 복원한 drop` 으로 계산했다.
  - 미완료 요청이 없다는 한계는 Q1.5의 모든 cell에 해당한다.
- Pilot 2차의 R15는 새 계측의 검산이다. 7월 값을 확정한 것이 아니다.

### 설정값과 관측값

- 설정값은 실행 전에 정해진 것이다. T_v, N_cand, 후보당 시간 (20 s, 마지막 45 s).
- 관측값은 이번 run에서 잰 것이다. 전환 시간 δ는 종류별 (vision hot-swap, LLM 이동, revert) 로 개수, 최솟값, 중앙값, 관측된 최댓값을 낸다.
- 후보마다 설정된 시간과 실제 경과 시간을 나란히 낸다. 후보당 20 s는 "설정된 후보 시간"이라고만 적는다.

### Held-out 순위 분석 (`gkf_*`, 장비 없음)

물음: 학습에서 빠진 group에서, `gkf_*` 의 예측 1순위가 label 기준 1순위와 얼마나 같은가.

- 입력은 이미 있는 `_oof.csv` 와 `groupkfold_{gpu,npu}_metrics.json` 이다. 새로 학습하지 않는다. 쓴 파일의 위치와 sha256을 적는다.
- Group은 CV group `(models, rate_factor)` 다 (platform마다 45개). 배치는 `devices` 로 구분한다.
- `_oof.csv` 의 행을 학습 표의 행 (`combination`, `models`, `rate_factor`, `devices`) 과 맞춘다. 맞출 수 없으면 계산하지 않고 "확인 못 함"으로 보고한다.
- 점수는 ranking을 만든 code의 식과 정규화를 그대로 쓴다. 새로 정하지 않는다. 예측 점수는 held-out 예측값으로, label 점수는 label로 계산한다.
- 같은 배치가 한 group에 여러 행이면 그 사실을 적는다. 배치별 평균으로 합친 뒤 계산한다.

Group마다 낼 값:

| 값 | 정의 |
|---|---|
| 서로 다른 배치 수 | Group 안의 서로 다른 `devices` 수 |
| 1순위 일치 | 예측 점수 1위 배치가 label 점수 1위 배치와 같은가. Label 1위가 동점이면 그중 하나와 같으면 일치다 |
| 점수 차 | (label 1위 배치의 label 점수) − (예측 1위 배치의 label 점수). Group의 label 점수 범위 (최대 − 최소) 로 나눈 값도 낸다. 범위가 0이면 "해당 없음"이다 |
| Top-5 포함 | Label 1위 배치가 예측 순위 5위 안에 있는가. 서로 다른 배치가 5개를 넘는 group에서만 낸다 |

- 집계: 1순위 일치율, 점수 차의 중앙값과 최댓값, top-5 포함률. 비율마다 분자와 분모를 적는다.
- 나눠서도 낸다. Platform별, 서로 다른 배치 수별, `rate_factor` 별, model set별. Model set은 불일치가 한 번이라도 있는 set의 수를 함께 적는다.
- `metrics.json` 의 target별 오차 지표를 그대로 옮겨 적는다.

표현 규칙:

- "기존 label 기준"이라고 적는다. Label에는 `predictor_data_check.md` 의 부하 미달이 들어 있다.
- "평가한 조건 (group) 에서의 비율"이라고 적는다. Group 90개는 두 platform의 합이다. 같은 model set이 여러 rate로 들어 있다.
- Held-out의 단위는 `(models, rate_factor)` 다. 같은 model set의 다른 rate는 학습에 들어 있다. 이 점을 표 아래에 적는다.
- 이 분석에는 SLO 판정이 없다. "순위 오차"라고 적는다. "배치 추천 실패"라는 말은 쓰지 않는다.
- 오차가 작다, 크다는 판정을 붙이지 않는다.
- 계산 규칙과 동점 규칙은 계산 전에 script (`oof_rank.py`) 머리말에 적는다.

### 낼 파일

| 파일 | 내용 |
|---|---|
| `per_run.csv` | 시도마다 한 줄 (실패한 시도도). `run_id`, `attempt`, `first_attempt_valid`, 완료 판정, 끝난 경로, 끝점 E1–E3, L, k, 시각 다섯 개, 복구 여부, 복구 시각 (두 기준), peak V, terminal V, 누적 counter의 마지막 값, miss rate, 미완료 수, `xfer_lost`, `pre_service_s` 의 합, `load_ratio_post`, `acct_row_exceed_n`, `n_exec_start`, `llm_final_device`, `revert_placement`, `revert_llm_move_needed`, shedding 시각 셋, 종료 코드 |
| `transitions.csv` | 전환마다 한 줄. 종류, δ, 검증 시간, 판정, 설정된 시간과 실제 경과 시간, `xfer_lost`, `pre_service_s`, `validate_window_s`, `first_done_s`, controller의 V와 같은 시각의 `v_score`, 기울기, saturation 판정 |
| `load.csv` | 4절 E4의 표 |
| `cells.csv` | Cell마다 한 줄. 통계값 (두 가지), n, 첫 시도 수, 첫 시도 실패 수 (이유별), 전체 시도 수, 미완료 수, 그 값을 만든 `run_id` 목록 |
| `oracle.md` | 배치별 판정 횟수 (`만족 수/5`) 와 요약, 무손실 횟수, 정답 배치, 규칙의 각 단계에서 남은 후보, 4.2의 "함께 낼 표" |
| `oof_rank.csv`, `oof_rank.md` | Held-out 순위 분석. Group마다 한 줄, 그리고 집계표 |
| `paper_values.md` | 원고의 표와 그림마다 새 값, 기존 값, 근거 cell, 측정 시기. Q4는 method마다 terminal V와 peak V를 둘 다 낸다 |

- `cells.csv` 의 값은 `per_run.csv` 에서 다시 계산해 대조한다. 다른 값이 있으면 적는다.
- 7월에 잰 값 (재사용하는 Q1.5, Q1.1, C3) 과 12월에 잰 값을 한 통계로 합치지 않는다. 표마다 측정 시기를 적는다.
- Q3, Q5의 Stop-restart cell에는 "in-place (재시작 없음)"라고 표시한다.
- "관측한 최선의 배치로 복귀했다"는 서술은 `revert_placement` 가 "일치"인 run에만 쓴다.
- 원고와의 대조와 수정은 chat에서 한다.

### 마지막 보고 (`jsa_rerun/REPORT_v3.md`)

1. 묶음별 run 수, 유효 수, 미완료 수, 다시 돌린 `run_id` 와 이유.
2. Method와 scenario별 첫 시도 실패율 표.
3. 주 실험의 cell별 결과표.
4. Oracle 결과와 정답 배치. 조건별 1순위의 판정 (만족, 경계, 추천 실패).
5. 비교 대상, shedding, N_cand 민감도의 결과.
6. 부하의 표 (조건별 L1, 전수 측정의 배치별 도착 비).
7. Held-out 순위 분석 (`gkf_*`, 기존 label 기준).
8. 7/29 결과와 달라진 cell의 목록. 해석은 붙이지 않는다. 달라진 조건도 적는다. `xfer_lost` 를 센다. F8로 LLM이 있는 revert의 동작이 달라졌다. LLM load 시간이 다르다.
9. 설정값과 관측값의 표.
10. **원고에 밝힐 사실.** 해석은 붙이지 않는다.
    - 학습 data의 부하 미달 (`predictor_data_check.md` 의 수치와 그 뜻의 범위).
    - 실험의 실제 도착 rate와 묶음 도착 (`n_copies`).
    - F8로 바뀐 동작.
    - Controller의 V와 평가용 V의 정의 차이.
    - 검증이 서비스 시작보다 먼저 시작한 양 (`pre_service_s`).
11. 확인하지 못한 항목과 이유.
12. 고친 파일과 commit 목록. `ubuntu_gpu_fsrr` 와 규칙 5번의 파일을 건드리지 않았다는 확인.

## 7. 이 지시문에서 하지 않는 것

- 원고 수정과 그림 다시 그리기.
- Predictor의 재학습과 교체, ranking과 본실험 schedule의 재생성.
- 새 predictor의 수집, 학습, ranking, 추가 run. 평가 기준 문서의 수정.
- 7월 trace로 SLO 만족 비율이나 predictor의 실패율을 내는 일.
- `model_registry.py` 수정, 다른 revision 사용, model 새로 받기.
- Feeder의 수정. 부하 미달과 묶음 도착은 고치지 않는다.
- F8 밖의 실행 동작 변경. 기존 timer, hot-swap의 유실, 검증 시작 시점, `bg_entry.py` 의 ready 파일 동작을 고치지 않는다.
- `bg.sync` 자체의 동작 변경.
- Q1.5, Q1.1, C3의 재실행. Q1.5의 7월 값을 새 run으로 확정하는 일.
- 유효 run 수를 채우기 위한 추가 run.
- 7월 값과 12월 값의 합산.
- 진단용 schedule을 본실험에 쓰는 일.
- Section II 동기 실험.
- Bound의 상수나 형태를 정하는 일.
- 1절의 결정을 바꾸는 일.

## 8. 이 문서와 이전 지시문의 관계

| 이전 판 | 이 문서에서의 위치 |
|---|---|
| v3.1 0절, 1절 | 1절, 2절 |
| v3.1 2–4절 (offline, 구현, pilot 1차) | 끝났다. 0절에 결과의 위치만 적었다. 정의는 3절에 남겼다 |
| v3.1 5절, 6절 (campaign, 집계) | 5절, 6절 |
| v3.4 2절, 2A절, 4절 (A, A2, pilot 2차) | 끝났다. 0절 |
| v3.4 3절 (F1–F7) | 구현됐다. 정의는 3절 |
| v3.5 2–5절 (E1–E5) | 4절 |
| v3.5 6절 (4단계에서 바뀌는 곳) | 5절, 6절에 합쳤다 |

## 9. 합치면서 정리한 곳

- **복구 시각에 쓰는 V.** v3.1은 `v_score_noreset` 으로 계산하고 `v_score` 기준 값을 나란히 내라고 했다. v3.5는 "평가용 `v_score`"라고만 썼다. 이 문서는 v3.1대로 `v_score_noreset` 을 평가용 V로 쓰고 `v_score` 기준 값을 나란히 낸다. Controller의 V를 쓰지 않는다는 점은 같다.
- **통계의 n.** v3.1은 cell마다 n=5를 전제로 했다. 재시도 규칙 때문에 유효 run이 5보다 적은 cell이 생길 수 있다. 그래서 자유도를 n−1로 쓰고, n이 3보다 작으면 통계를 내지 않는다고 적었다.
- **재개 규칙.** "미완료"로 확정된 `run_id` 도 건너뛴다고 적었다.

## 10. v4.0에서 바뀐 곳

| 곳 | 바뀐 것 |
|---|---|
| 머리말, 1절 | 새 predictor는 별도 지시문으로 한다고 적었다. 배치의 SLO 판정이 평가용 V 기준임을 적었다 |
| 4절 E6 | 새로 더했다. 평가 기준 문서의 저장, 수집 경로와 도착 counter의 연결 확인, 7월 trace의 판정 복원 확인. 모두 읽기 전용이다 |
| 4절 멈춤 | 보고에 E6의 결과를 더했다 |
| 5절 4.2 | 배치의 요약을 넷 (만족, 경계, 실패, 판정 불가) 으로 나눴다. 횟수를 그대로 적는다. 1순위의 판정을 셋으로 센다. "예산 밖"은 6위 이하 (6위 포함) 다 |
| 6절 | Held-out 순위 분석을 더했다 (`_oof.csv`, 장비 없음). 낼 파일과 마지막 보고에 항목을 더했다 |
| 7절 | 하지 않는 것 두 줄을 더했다 |

그 밖의 내용은 v4.0과 같다. 실행 순서, switch, 완료 판정, 재시도, run 수 (545 (+10) run, 16.35 h (+0.35 h)) 는 바뀌지 않았다.
