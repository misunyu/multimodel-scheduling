# BoundGuard JSA 재실험: Claude Code 지시문 v4.3 통합본 (2026-12-08)

**이 문서 하나만 읽는다.** v4.2를 대체한다. v4.1도 쓰지 않는다. E1–E6은 끝났으므로 남은 일만 적었다. 바뀐 곳은 8절에 있다.

함께 받는 파일이 하나 있다. `BoundGuard_새predictor_평가기준_20261208_v3.md` 다. 실행 지시가 아니다. S1에서 그대로 저장만 한다.

| 단계 | 내용 | 장비 측정 |
|---|---|---|
| S1 | Code 수정 F10 (LLM 호출 기록), 평가 기준 문서 v3 저장 | 없음 |
| S2 | Switch를 끈 smoke test 3회 | 있음 (CPU만, 약 2분) |
| S3 | 읽기 전용 확인 (commit, wrapper의 종료 여유, `oracle_summary.py` 검산) | 없음 |
| S4 | 새 schedule 10개와 계획 갱신, 공통 구간의 길이 | 없음 |
| S5 | 재확인 run 5개 (pilot 4차) | 있음 |
| 보고 | `PRESTART_REPORT.md` | |
| 4단계 | 재실행 campaign (515–565 run) | S단계가 모두 통과하면 바로 시작 |
| 5단계 | 집계와 보고 | 4단계 뒤 |

**S단계의 통과 조건이 모두 통과하면 보고를 쓰고 4단계를 바로 시작한다. 하나라도 실패하면 보고를 쓰고 멈춘다.**

## 0. 지금까지 끝난 것

| 한 일 | 결과 | 있는 곳 (`jsa_rerun/` 아래) |
|---|---|---|
| 기존 실험 확인, ranking 재계산 | | `00_checks/`, `01_rankings_gkf/`, `02_plans/`, `REPORT.md` |
| Offline 확인, 계측 구현, schedule과 계획 | Schedule 515개 확인 통과. 계획 505개, 중복 0 | `03_offline/`, `05_campaign/` |
| Pilot 1차, 2차 | 2차 통과 9/11 | `04_pilot/`, `04_pilot2/` |
| NPU LLM load, predictor 학습 data 점검 | Load 통과. 학습 data는 결함 있음 (부하 미달) | `04_pilot2/llm_load_check.md`, `03_predictor_check/` |
| E1 실제 부하 | 부하 같음. 설정대로 들어갔다 (0.9995–1.0348) | `04_pilot3/load_check.md` |
| E2 `xfer_lost` | 재계산 일치. 14 run의 합 일치 | `04_pilot3/xfer_once_check.md` |
| E3 7월 Q5 | Stable 배치 일치. 첫 위반은 stable 구간 안이다 | `04_pilot3/q5_0729_check.md` |
| E4 code 수정 | F8, F9, 유실 기록 보완. Commit `60e0adf` | |
| E5 pilot 3차 | 항목 1–6 통과. 항목 7은 1줄 다름 (`backlog_slope` 의 부호) | `04_pilot3/PRECAMPAIGN_REPORT.md` |
| E6 읽기 전용 확인 | 평가 기준 문서 v1 저장. 수집 경로는 "수정 필요". 7월 trace는 "판정 불가" | `04_pilot3/collect_link_check.md`, `trace_verdict_check.md` |

- 이 산출물들은 지우거나 고치지 않는다.
- 실행 경로와 경로별 필수 event의 표는 `offline_report.md` 1-6에 있다. 완료 판정은 그 표를 쓴다.
- `PRECAMPAIGN_REPORT.md` 9절의 네 가지는 1절에 결정으로 적었다.
- 위 표의 E1–E6은 v4.1의 단계 이름이다. 3.4의 끝점 E1–E3과는 다른 것이다. 아래에서 E1, E2, E3은 끝점만 가리킨다.

## 1. 전제가 되는 결정

아래는 정해진 것이다. 구현 중에 바꾸지 않는다. 다르게 해야 할 이유가 보이면 멈추고 보고한다.

| 항목 | 결정 |
|---|---|
| Ranking | `gkf_*` + 조건 B (failure 구간에 schedule이 설정한 rate). `jsa_rerun/01_rankings_gkf/out/` 의 것을 그대로 쓴다 |
| Predictor | `gkf_*` 를 고정해 쓴다. 재학습하지 않고 바꾸지 않는다. 학습 data의 결함은 원고에 밝힌다 |
| 새 predictor | 이 지시문의 범위가 아니다. 수집, 학습, ranking, 추가 run은 campaign 뒤의 별도 지시문으로 한다. 여기서는 평가 기준 문서 v3를 저장만 한다 (S1) |
| 고정 값 | n=5, N_cand=5, α=0.3, β=1.0, ε=1, T_v=3 s, T=3 s |
| 주 실험 | 7/29와 같은 155 cell을 최종 code로 전부 다시 돌린다. Shedding은 off다 |
| NPU LLM | `HF_HUB_OFFLINE=1` 로 cache의 `W8` snapshot (`f53e1b5a…`) 을 쓴다. `model_registry.py` 는 고치지 않는다 |
| `bg.sync` | 동작을 고치지 않는다. 시각 기록으로 길이만 잰다. Revert에서 부르게 하는 것 (F8) 만 더한다 |
| Bound의 k, L | k는 실제로 적용하고 검증한 후보만 센다. L은 첫 위반부터, 건너뛰지 않은 첫 후보가 서비스를 시작할 때까지다 |
| 측정과 주장 | 이 지시문은 시간을 재기만 한다. 상한을 주장하지 않는다. 설정값과 관측값을 나눠 적는다 |
| Miss rate | (늦게 완료 + queue-full drop + policy drop + 전환 중 유실) / 전체 도착. 구간은 run 전체다 (6절). 공통 구간의 값도 낸다 (3.9) |
| 복구 시각 | 평가용 V로 판정한다. Controller의 확정 시각과 따로 낸다 (6절) |
| 배치의 SLO 판정 | 전수 측정의 판정은 평가용 V (`v_score_noreset`) 로 한다. Controller가 후보를 확정하는 기준과는 다른 지표다 (5절 4.2) |
| F8 | 켠다. 원고가 적은 복귀 동작이 이것이다. 결과가 7월보다 나쁘게 나와도 그대로 보고한다 |
| Revert run의 예정 끝 | `revert_start + hold_s` 의 정의를 그대로 둔다. 실제 끝과 관측 길이를 열로 더한다 |
| Smoke test의 1줄 차이 | "같음"으로 고쳐 적지 않는다. "1줄 다름 (측정값의 부호)"로 남긴다. 진행 여부는 최종 commit의 3회가 기준 log와 같은 결정을 내렸는지로 정한다 (S2) |
| LLM 처리량 | 호출마다 기록한다 (F10). 학습 정의의 y3와 완료 token/s를 따로 낸다 (3.10) |
| 공통 구간 | 모든 method를 같은 사건에서 시작하는 같은 길이의 구간으로도 비교한다 (3.9). Foreground의 값과 LLM의 값을 함께 낸다 |
| 실제 부하 | 모든 run에서 view별 도착 비를 낸다. 판정은 `feeder_cfg` 기준의 설정 도착 수로 한다 (3.8). Feeder는 고치지 않는다 |
| Oracle 기준 | 5절 4.2에 적었다. 전수 측정은 64개 배치 × 5회다 |
| 비교 대상 | 순위 없는 탐색 (무작위로 뽑은 5개) 을 Q3, Q5에 넣는다. 같은 후보 집합에서 순서만 섞은 run도 Q3, Q5에 넣는다. 고정 기본 배치 (all-CPU) 는 전수 측정의 해당 run을 쓴다 |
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
2. Code 수정은 branch `jsa_impl` 에서만 한다. 새 commit은 `60e0adf` 위에 쌓는다. 기존 commit을 고쳐 쓰지 않는다. `git push` 는 하지 않는다. `ubuntu_gpu_fsrr` (`12b77b4`) 는 건드리지 않는다.
3. Tracked 파일에 commit되지 않은 수정이 있으면 측정 run을 시작하지 않는다. Run manifest의 `repo_commit` 이 실행한 code를 가리켜야 한다.
4. 고쳐도 되는 기존 파일은 다음뿐이다. `boundguard.py`, `adaptive_deploy.py`, `unified_viewer.py`, `view_handlers.py`, `runtime/background_llm.py`, `runtime/bg_entry.py`, `scripts/run_scenario.py`. 이 안에서 할 수 없는 기록은 만들지 않고 "확인 못 함"으로 보고한다.
5. 고치지도 지우지도 않는 것: `xgboost_model/artifacts/`, `rankings/`, `schedules/`, `runs/`, `docs/`, `fig/`, `paper/`, `manuscript/`, `model_registry.py`, 저장소 최상위 `predictions.csv`, 기존 `results/performance_*.json`, `jsa_rerun/01_rankings_gkf/out/`, `jsa_rerun/05_campaign/schedules/`. 실행기가 `results/` 에 새 파일을 쓰는 것은 괜찮다.
6. 새 script와 산출물은 `jsa_rerun/` 아래에만 둔다. S단계의 산출물은 `jsa_rerun/04_pilot4/` 에 둔다. Run tag는 `jsa1p4` 로 시작한다. Campaign의 tag는 `jsa1` 로 시작한다.
7. Hugging Face cache의 파일을 고치거나 지우지 않는다. Model을 새로 받지 않는다. `HF_HUB_OFFLINE` 은 wrapper가 그 run의 환경에만 준다.

**동작**

8. 새 동작은 모두 환경 변수 switch 뒤에 둔다. 기본값은 꺼짐이다. Switch를 모두 끄면 동작과 출력 형식이 `12b77b4` 와 같아야 한다.
9. 실행 동작을 바꾸는 수정은 F8 하나뿐이다. F8은 `60e0adf` 에 들어 있다. 이번에 더하는 F10은 기록만 한다.
10. Queue에 들어가는 frame의 자료 구조를 바꾸지 않는다. Feeder의 동작을 바꾸지 않는다.
11. Predictor를 다시 학습하지 않는다. Ranking과 본실험 schedule을 다시 만들지 않는다. 원고를 고치지 않는다. 그림을 다시 그리지 않는다.

**판정과 보고**

12. 판정 기준은 계산하기 전에 script 머리말에 적는다 (S단계는 `analyze_pilot4.py`). 결과를 보고 조건, 기준, 허용치, seed를 바꾸지 않는다. 통과시키려고 실행 동작, 통과 규칙, 구간 정의를 바꾸지 않는다.
13. 숫자는 파일이나 명령 출력에서 읽은 값만 쓴다. 확인하지 못한 것은 "확인 못 함"이라고 쓰고 이유를 적는다.
14. 논문에 불리한 결과도 그대로 적는다. 판정에는 해석을 붙이지 않는다. 표와 정해진 판정 값만 적는다.
15. "상한", "보장"이라는 말을 보고에 쓰지 않는다. 대표 상수를 정하지 않는다.
16. 보고는 한국어로 쓰고 기술 용어는 영어로 둔다. 문장은 짧게 쓴다.

## 3. 이미 구현된 계측의 정의 (참조)

집계와 판정이 이 정의를 쓴다. 새로 구현하는 것은 S1의 F10뿐이다.

### 3.1 Switch

| Switch | 내용 |
|---|---|
| `FSRR_PHASE_TS=1` | 구간별 시각 기록 (`[T]` 줄) |
| `FSRR_ACCT_CUM=1` | Run 단위 누적 counter와 `v_score_noreset` |
| `FSRR_SHED=1` | Queue shedding |
| `FSRR_REVERT_BG_SYNC=1` | Revert가 LLM도 되돌린다 (F8) |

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
| `feeder_cfg` | Feeder의 rate가 정해지거나 바뀔 때. View별 설정 rate, interval, source 간격, `n_copies` (F9) |
| `xfer_lost` (`where=restart_outq`) | Stop-restart가 버린 output queue 결과의 수. View 정지의 유실은 `apply_done kind=stop` 의 `lost=` 에 있다 |
| `bg_gen` | LLM의 `generate()` 호출 하나. 시작, 끝, 출력 token 수, decode 속도 (F10, 이번에 구현) |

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

### 3.7 F8과 F9 (구현됨, `60e0adf`)

- **F8** (`FSRR_REVERT_BG_SYNC=1`). Revert 때 복귀 목표로 `bg.sync` 를 부른 뒤 vision을 hot-swap하고, 그 뒤에 hold timer를 건다. `revert_done` 은 실행된 hot-swap이 모두 끝난 뒤 찍힌다. 4단계의 모든 run에서 켠다.
- 그래서 LLM이 이동하는 revert run은 예정 끝 (`revert_start + hold_s`) 보다 `bg.sync` 의 길이만큼 늦게 끝난다. Pilot 3차에서 10.6 s와 13.4 s였다. 예정 끝의 정의는 바꾸지 않는다.
- CPU의 LLM child를 멈추면 진행 중인 `generate()` 가 끝날 때까지 기다린다 (약 10.5 s). 이 동작은 고치지 않는다.
- **F9.** Feeder의 rate가 정해지거나 바뀔 때 `feeder_cfg` 줄을 찍는다. 같은 값이 두 번 찍힐 수 있다.

### 3.8 부하 (도착 비) 의 정의 (`06_results/export_load.py`)

- 도착 비 = `arrived_cum` 의 증가량 / 설정 도착 수. Vision view마다 낸다.
- 구간은 `[T]` event로 나눈다. Stable, burst, 후보마다, 확정 뒤 hold, revert 뒤, 그리고 "부하 증가 뒤 전체"다. 구간 안에 완전히 들어온 1 s 행만 쓴다.
- 양자화 폭 q = `n_copies` / (설정 rate × 구간 길이).
- 설정 도착 수는 두 가지로 낸다.

| 이름 | 정의 |
|---|---|
| Schedule 기준 | 구간별 schedule의 rate로 더한다. Stop-restart의 재시작 공백은 rate 0으로 둔다. 12월의 실제 부하 대조 (`load_check.md`) 가 쓴 정의다 |
| `feeder_cfg` 기준 | Feeder에 실제로 설정된 rate (`feeder_cfg`) 로 더한다. 같은 값이 연달아 찍힌 줄은 하나로 본다. 재시작 공백에도 feeder가 돌면 그 rate로 센다 |

- 판정에는 `feeder_cfg` 기준을 쓴다. Schedule 기준의 값도 함께 적는다. Pilot 2차의 R15에서 schedule 기준이 1.034로 나온 까닭이 재시작 공백의 rate 0이었다.

| 기준 | 내용 | 판정 |
|---|---|---|
| L1. Method 사이 | 같은 scenario, 같은 view에서 "부하 증가 뒤 전체" 도착 비의 run 사이 (최대 − 최소) | 0.05 이하이면 "같음" |
| L2. 설정 대비 | 도착 비 | 0.95 이상이면 "설정대로" |
| L3. 배치 사이 | 한 run 안에서 같은 view, 같은 rate의 구간들 사이 (최대 − 최소) | 0.05 + (두 구간의 q의 합) 이하이면 "배치와 무관" |

- Background LLM은 closed loop다. 도착 비를 내지 않는다.

### 3.9 공통 구간 (`05_campaign/common_window.json`)

Method와 끝나는 경로마다 run의 길이가 다르다. 그래서 같은 사건에서 시작하는 같은 길이의 구간으로도 비교한다.

- 시작 t0: burst rate가 처음 들어간 `rate_change` 의 시각.
- 길이 W: schedule의 duration과 고정 상수 (T_v, hold의 길이 등) 만으로 계산한다. 실행 중에 정해지는 시각 (확정 시각, `revert_start`) 은 쓰지 않는다.
  - Method와 끝나는 경로마다, 가장 이르게 끝날 수 있는 경우의 (관측 종료 − t0) 를 식으로 적는다. 전환 시간은 0으로 둔다.
  - 그 가운데 가장 작은 값이 W다. 식과 대입한 값을 `common_window.json` 에 적는다. S4에서 정하고 campaign 중에 바꾸지 않는다.
- 구간 안의 값은 구간에 완전히 들어온 1 s 행과 `[T]` event로 계산한다.

| 값 | 정의 |
|---|---|
| Foreground miss rate | 구간 안의 (late + qfull + policy + xfer_lost) 증가량 / arrived 증가량. Vision view의 합 |
| 위반 시간 | `v_score_noreset > ε` 인 시간 (s). 행의 값이 다음 행까지 이어진다고 보고 실제 시각으로 더한다 |
| 위반 적분 | max(0, `v_score_noreset` − ε) 를 같은 방식으로 시간에 대해 더한 값 |
| LLM 완료 token/s | 구간 안에 끝난 `bg_gen` 호출의 `n_out` 합 / W. LLM이 없는 scenario는 "해당 없음" |
| 구간 안의 판정 | 아래 표의 넷 가운데 하나. 구간 안의 행만으로 정한다 |
| 지속시간 | "복구"인 run은 `t_recover_common − t0`. 그 밖에는 값을 넣지 않는다 |

`t_recover_common` 은 t0부터 t0 + W까지의 행만 보고 정한다. 그 시각 뒤로 t0 + W까지 `v_score_noreset ≤ ε` 가 이어지는 첫 시각이다. Run 전체로 정하는 `t_recover` (6절) 와는 다른 값이다. 구간 뒤에 일어난 일은 이 판정에 쓰지 않는다.

| 구간 안의 판정 | 조건 |
|---|---|
| 관측 부족 | 행이 t0 + W − 2 s까지 닿지 않는다. 또는 구간의 마지막 10 s에 행이 8개 미만이거나 2 s 넘는 공백이 있다 |
| 위반 미발생 | 관측이 충분하고, 구간 안에 `v_score_noreset > ε` 인 행이 없다 |
| 복구 | 관측이 충분하고, 위반이 있었고, `t_recover_common` 이 t0 + W − 10 s 이전이다. 곧 구간의 마지막 10 s 동안 ε 이하가 이어졌다 |
| 미복구 (W에서 중도절단) | 관측이 충분하고, 위반이 있었고, 위의 "복구"가 아니다 |

- 행이 2 s 넘게 비는 곳 (예: `bg.sync` 동안) 의 길이를 run마다 적는다.
- 원고의 누적 위반 지표와 위 두 값의 정의가 같은지 확인해 적는다. 다르면 원고의 정의로도 낸다.
- Revert 뒤의 안정화 시간 (`t_recover − revert_done`) 은 따로 낸다. 공통 구간 밖에서 복구한 run도 여기에는 적는다.
- Run 전체 기준의 값 (6절) 은 그대로 낸다. 두 기준을 한 표에 섞지 않는다.

### 3.10 LLM 처리량의 두 지표 (F10의 `bg_gen` 으로 계산)

| 지표 | 정의 | 쓰는 곳 |
|---|---|---|
| y3 (학습 정의) | 호출마다 `decode_tps` = (출력 token 수 − 1) / decode 시간. 구간 안 호출의 평균. 7월 학습 data는 생성 view별 평균을 모든 생성 view에 대해 더했다. 실험에는 background LLM이 하나다 | 실측 점수 S |
| 완료 token/s | 구간 안에 끝난 호출의 `n_out` 합 / 구간 길이 | LLM이 실제로 받은 서비스의 양 |

- 두 값은 다르다. 앞의 값은 prefill과 호출 사이의 대기를 뺀다. 뒤의 값은 모두 넣는다.
- 첫 호출 길이 (`bg_first_token`) 는 어느 쪽도 대신하지 못한다.
- LLM이 이동 중이거나 멈춘 시간은 완료 token/s에 0으로 들어간다.
- Decode 시간이 없는 child는 y3를 호출별 `n_out` / 호출 길이의 평균으로 계산하고 "정의 다름 (prefill 포함)"이라고 적는다. 완료 token/s는 decode 시간이 없어도 계산한다.

## 4. S단계: 시작 전 점검

산출물은 `jsa_rerun/04_pilot4/` 에 둔다. 통과 규칙은 run 전에 `analyze_pilot4.py` 머리말에 적는다.

### S1. Code 수정 F10과 문서 저장

**F10. LLM 호출 기록 (`FSRR_PHASE_TS`, 기록만)**

- 고치는 곳은 `runtime/bg_entry.py` 다. 부모가 child의 줄을 옮겨 적는 데 필요하면 `runtime/background_llm.py` 도 된다.
- Child가 `generate()` 호출 하나가 끝날 때마다 `[T] bg_gen` 한 줄을 찍는다.

| Field | 내용 |
|---|---|
| 시작, 끝 | 그 호출의 시작과 끝 (monotonic과 epoch) |
| `n_out` | 출력 token 수 |
| `decode_tps` | (출력 token 수 − 1) / decode 시간. 7월 수집 code가 `tokens_per_s` 로 남긴 값과 같은 정의여야 한다. `runtime/llm_engine.py` 는 두 저장소에서 같은 file이다 |
| `t_decode_s` | Decode 시간. Engine이 주면 적는다 |
| `device`, `model` | 그 child의 장치와 model |
| `seq` | 그 child 안에서의 호출 순번. 1부터 센다 |

- Child가 멈출 때 `[T] bg_gen_end` 한 줄을 찍는다. 그 child가 끝낸 호출 수 (`n_calls`) 와 출력 token 수의 합이다. Child가 갑자기 끝나면 이 줄이 없을 수 있다.
- Engine이 decode 시간을 주지 않으면 `decode_tps` 와 `t_decode_s` 를 비워 두고 "확인 못 함"으로 보고한다. 다른 식으로 값을 만들어 넣지 않는다.
- `generate()` 의 인자, 호출 순서, 호출 사이의 대기를 바꾸지 않는다. `bg_first_token` 은 그대로 둔다.
- Switch를 끄면 `12b77b4` 와 같다.
- Commit은 `jsa_impl` 의 `60e0adf` 위에 하나 쌓는다. 이 commit이 campaign의 code다.

**평가 기준 문서 v3의 저장**

- `BoundGuard_새predictor_평가기준_20261208_v3.md` 를 `jsa_rerun/07_predictor_v2/` 에 그대로 저장한다. v1은 지우지 않는다.
- sha256과 저장 시각을 `PRESTART_REPORT.md` 에 적는다. 내용은 실행하지 않는다.

### S2. Switch를 끈 smoke test 3회

Pilot 3차의 항목 7은 "1줄 다름 (`backlog_slope` 의 부호)"으로 남긴다. 그 기록은 고쳐 적지 않는다. 그 1회는 이전 commit (`60e0adf`) 의 것이므로 아래 판정에 섞지 않는다.

- S1의 commit에서, pilot 1–3과 같은 명령으로 3회 돌린다. 세 결과를 따로 적는다.
- 이 test의 목적은 switch를 끈 code가 `12b77b4` 와 같은 결정을 내리는지 보는 것이다. 측정값이 같은지를 보는 것이 아니다.

각 회가 통과하려면 다음이 모두 맞아야 한다.

| 번호 | 기준 |
|---|---|
| 1 | 숫자와 그 앞의 부호를 가린 log의 줄 수와 줄의 순서가 `12b77b4` 의 기준 log와 같다 |
| 2 | 후보마다의 결정이 기준 log와 같다. 건너뜀, 검증의 결과 (확정 또는 기각), 끝난 경로 |
| 3 | `metrics.csv` 의 header가 같다 |
| 4 | `[T]`, `ACCT`, `feeder_cfg`, `bg_gen` 줄이 하나도 없다 |

- `backlog_slope` 는 가리기 전의 값을 적는다. Code가 결정에 쓰는 임계값도 함께 적는다. 기준 log, pilot 3의 1회, 이번 3회를 나란히 놓는다.
- 부호가 달라도 임계값의 같은 쪽에 있고 결정이 같으면 통과다.
- 한 회라도 통과하지 못하면 멈추고 보고한다.

### S3. 읽기 전용 확인

1. **Pilot 3차의 commit.** T1–T5의 `run_manifest.json` 에서 `repo_commit` 이 `60e0adf` 인지 적는다. Tracked 파일에 commit되지 않은 수정이 있었는지도 적는다. 기록이 없으면 "확인 못 함"이다.
2. **Wrapper의 종료 여유.** Wrapper가 run을 어떻게 끝내는지 code로 확인한다. Process가 스스로 끝나기를 기다리는가, 정한 시각에 끝내는가.
   - 정한 시각에 끝낸다면, revert 경로에서 예정 끝 뒤의 여유가 30 s 이상인지 적는다. Pilot 3차에서 실제 끝은 예정 끝보다 10.6 s, 13.4 s 늦었다.
   - 30 s보다 작으면 wrapper의 여유만 늘린다. Runtime은 고치지 않는다. 바꾼 값을 적는다.
3. **`oracle_summary.py` 검산.**
   - Run 판정: S5의 P5 (S5 뒤에 한다) 와 pilot 2차의 R13에 돌린다. 마지막 10 s의 행으로 손으로 계산한 판정과 같은지 적는다.
   - 배치 요약과 정답 배치 규칙: 손으로 만든 입력으로 확인한다. 5/5, 1–4/5, 0/5, 판정 불가가 섞인 경우. 처리량 차이가 1% 안인 동점. 만족인 배치가 없는 경우.

### S4. 새 schedule과 계획, 공통 구간

**같은 후보, 다른 순서 (schedule 10개)**

- Q3와 Q5의 BoundGuard 주 실험 schedule에서 `cand_1..5` 의 **순서만** 섞는다. 후보의 집합, stable 블록, burst 블록, duration (앞의 넷 20 s, 마지막 45 s) 은 그대로다.
- Rep r의 순서는 seed `20261208 + r` 의 무작위 순열이다. 예측 순서와 같게 나오면 seed에 1000을 더해 다시 뽑는다. 순열을 schedule header에 적는다.
- `check_schedules.py` 로 확인한다. Stable과 burst 블록이 주 실험과 같다. 후보의 집합이 같다. 순서가 다르다.
- `campaign_plan.json` 에 `run_id` 10개를 더한다 (묶음 3). 기존 505개는 바꾸지 않는다. 중복 0과 묶음별 개수를 다시 확인한다.

**공통 구간의 길이 (`05_campaign/common_window.json`)**

- 정의는 3.9다. Scenario마다 W를 schedule과 1-6의 표에서 계산한다. Run 결과를 보지 않는다.
- Scenario, method와 경로별 예정 길이, W를 표로 적는다.

### S5. 재확인 run 5개 (pilot 4차)

S1의 commit으로 돌린다. Switch는 `FSRR_PHASE_TS=1`, `FSRR_ACCT_CUM=1`, `FSRR_REVERT_BG_SYNC=1`, `HF_HUB_OFFLINE=1` 이다. Tag는 `jsa1p4` 다. Campaign의 run으로 세지 않는다.

| 번호 | Run | 확인할 것 |
|---|---|---|
| P1 | Q3 BoundGuard, pilot 3차의 진단용 schedule (`04_pilot3/schedules/` 의 것, T1과 같다) | LLM 이동이 있는 revert. GPU LLM의 `bg_gen` |
| P2 | Q3 BoundGuard, 주 실험 schedule (T5와 같다) | 확정 경로가 그대로인지 |
| P3 | Q5 BoundGuard, 주 실험 schedule | NPU LLM의 `bg_gen`. 손 검산 |
| P4 | Q1.3 GPU Stop-restart, 주 실험 schedule | 실제 재시작. 새 유실 기록 (`restart_outq`) 과 합 검사 |
| P5 | Q3 조건의 전수 측정 run 하나 (all-CPU 배치, 계획의 schedule) | Adaptive 경로. `oracle_summary.py` 의 run 판정 |

**통과해야 하는 것**

1. P1: 경로가 revert다. `revert_llm_move_needed` 가 "예"다. Revert 구간에 `bg.sync` 의 부모와 child 기록, child의 `outcome=loaded`, 목표 장치의 `bg_first_token` 이 있다. `placement_check` 가 revert 직후와 run 끝에서 모두 "일치"다.
2. P2: 결정 순서가 7/29 q3 BoundGuard와 같다.
3. P1–P5: 완료 판정 (5절 4.7) 이 "유효"다. `acct_final` 이 있고 run 끝의 계정 차이가 허용치 이내다 (허용치는 pilot 1의 `analyze_pilot.py` 값 그대로). 전환별 `xfer_lost` 합이 `acct_final` 과 같다. `load FAILED` 가 없다.
4. P1, P2, P3, P5: LLM child가 도는 동안 `bg_gen` 줄이 호출마다 있다. 그 child의 첫 `bg_gen` 의 시작과 끝이 `bg_first_token` 과 같다 (차이 0.01 s 이하). 순번이 1부터 빠짐없이 이어진다. `bg_gen_end` 가 있는 child는 `n_calls` 가 `bg_gen` 줄 수와 같다. `bg_gen_end` 가 없는 child가 있으면 어느 child인지와 까닭을 적는다.
5. P3: NPU의 `bg_gen` 세 줄을 골라 손으로 검산한다. 호출 길이 = 끝 − 시작. `t_decode_s` 가 있으면 (`n_out` − 1) / `t_decode_s` 가 `decode_tps` 와 같다 (상대 차이 1% 이하). 없으면 이 부분은 "확인 못 함"으로 적고 통과 조건에서 뺀다.
6. P4: `n_exec_start` 가 3이다. 재시작에서 생긴 유실이 전환에 붙고 합 검사가 통과한다.
7. P5: `oracle_summary.py` 의 run 판정이 손 계산과 같다 (S3의 3번).
8. S2의 3회가 모두 통과다.

- 의도하지 않은 재시작으로 "실행 실패"가 나오면 한 번 다시 돌린다. 실패한 directory는 남긴다.
- 계측 code의 잘못이면 한 번 고쳐서 해당 run을 다시 돌려도 된다. 무엇을 고쳤는지 적는다. Commit이 바뀌면 P1–P5와 S2를 모두 다시 한다. 두 번째에도 실패하면 멈춘다.
- 통과시키려고 실행 동작, 통과 규칙, 허용치를 바꾸지 않는다.

### 보고와 시작 (`04_pilot4/PRESTART_REPORT.md`)

1. S1의 commit과 바꾼 파일. 평가 기준 문서 v3의 sha256.
2. S2의 3회 각각의 결과. `backlog_slope` 의 원값과 결정 임계값.
3. S3의 세 가지.
4. S4의 schedule 10개 (순열의 표), 계획의 개수, 공통 구간의 표.
5. Pilot 4차의 통과 판정표.
6. `bg_gen` 으로 낸 값. P1, P2, P3, P5에서 장치별 호출 수, 호출 길이의 중앙값, 완료 token/s, `decode_tps`.
7. 새로 확인된 사실.

- 통과 조건이 모두 통과면 보고를 쓴 뒤 4단계를 시작한다. 승인을 다시 받지 않는다.
- 하나라도 실패면 보고를 쓰고 멈춘다. "정해 주셔야 할 것"을 적는다.

## 5. 4단계: 재실행 campaign (S단계 통과 뒤)

**시작 조건**

- 이 지시문 (v4.3) 을 받은 것이 4단계의 승인이다.
- S단계의 통과 조건이 모두 통과다. 하나라도 실패하면 시작하지 않는다. `PRESTART_REPORT.md` 를 쓰고 멈춘다.

**환경과 switch**

- 모든 run: `HF_HUB_OFFLINE=1`, `FSRR_PHASE_TS=1`, `FSRR_ACCT_CUM=1`, `FSRR_REVERT_BG_SYNC=1`.
- `FSRR_SHED=1` 은 4.4의 켠 run에만 준다.
- Ranking과 schedule은 `01_rankings_gkf/out/` 과 `05_campaign/schedules/` 의 것을 그대로 쓴다. S4의 schedule 10개만 새로 더한다.
- Code는 S1의 commit이다. `campaign_plan.json` 의 기존 항목은 고치지 않고, 시작 명령에 `--add-env FSRR_REVERT_BG_SYNC=1` 을 준다.
- 시작할 때 untracked인 실행 script와 집계 script (`05_campaign/`, `06_results/`) 의 sha256을 `campaign_code_sha256.txt` 에 적는다. Campaign 중에 실행 script를 고치지 않는다. 집계 script를 고치면 `changes_after_start.md` 에 적는다.
- 첫 run이 끝나면 `run_env.json` 에서 switch 넷 (`HF_HUB_OFFLINE`, `FSRR_PHASE_TS`, `FSRR_ACCT_CUM`, `FSRR_REVERT_BG_SYNC`) 과 commit을 확인한다. 다르면 멈춘다. 묶음이 바뀔 때마다 첫 run에서 다시 확인한다.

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
- 판정 불가인 run은 한 번 다시 돌린다 (판정 재시도). 다시 판정 불가면 그대로 둔다. 기록과 재개의 규칙은 4.6에 있다.
- 판정 불가의 이유를 적는다 (행 수 부족, 공백, 열 없음). 마지막 행부터 `acct_final` 까지 vision view의 도착 증가와 완료 증가도 적는다. 판정은 바꾸지 않는다. 행은 view의 fps 합이 0인 tick에는 쓰이지 않으므로, 멈춘 배치가 판정 불가로 나올 수 있기 때문이다.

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
4. 만족인 배치가 없으면 "oracle 없음"이다. 그 조건에서는 아래 비교 run을 돌리지 않는다. 까닭을 셋으로 나눠 적는다. "모든 배치가 실패", "경계인 배치가 있음", "정답 미정" (판정 불가인 배치가 남아 있어서 만족인 배치가 있는지 모른다).
5. 정답 배치가 무손실인지도 함께 적는다.

**비교 run (조건마다 새로 5회씩)**

- Oracle-direct: Adaptive 경로에 정답 배치를 `cand_1` 로 준다.
- Oracle-first: BoundGuard 경로에 정답 배치를 1순위로 준다. `cand_2..5` 는 조건 B ranking에서 정답 배치를 뺀 상위 4개다. 검증은 그대로 한다.
- 대상은 Q1.3 GPU, Q1.3 NPU, Q3, Q5, Q4 가운데 정답 배치가 있는 조건이다. 조건마다 10 run이다 (direct 5, first 5).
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
- **실측 점수 S 1위의 판정.** 조건마다 예측 1위의 요약 옆에, 실측 점수 S가 가장 큰 배치와 그 요약을 적는다 (계산은 6절). 동점이면 공동 1위를 모두 적는다. 만족인 배치가 있는 조건에서 네 경우를 센다.

| | 실측 S 1위가 만족 | 실측 S 1위가 만족이 아님 |
|---|---|---|
| 예측 1위가 만족 | | |
| 예측 1위가 만족이 아님 | | |

- "만족이 아님"은 경계, 실패, 판정 불가를 나눠 적는다. 해석은 붙이지 않는다. 이 표의 정의는 전수 측정의 결과를 보기 전에 정한 것이다.
- 만족인 배치 가운데 조건 B ranking의 최고 순위. 6위 이하 (6위 포함) 면 "예산 밖"으로 표시한다.
- 실측 점수 (S = y1 + β·y3 − α·y2) 로 최선인 배치의 ranking 순위. 계산은 6절의 "실측 점수 S"를 따른다.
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

**같은 후보, 다른 순서 (10 run)**

- 물음: 후보의 집합이 같을 때, 예측기가 정한 순서에 값이 있는가.
- BoundGuard 경로를 그대로 쓴다. 후보의 집합 (주 실험의 `cand_1..5`), 검증 창, 예산, 복귀 규칙은 주 실험과 같다. 순서만 섞는다. Schedule은 S4에서 만든 것이다.
- Q3와 Q5에서 각 5회다.
- 위의 "순위 없는 탐색"과는 다르다. 그쪽은 후보의 집합이 다르다. 두 결과를 합치지 않는다.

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
| 3 | 순위 없는 탐색, 같은 후보 다른 순서, shedding, N_cand 민감도 | 40 | 약 1.3 h |
| 3 | Oracle-direct, Oracle-first | 정답 배치가 있는 조건마다 10 (0–50) | 조건마다 약 0.36 h |
| 합 | | 고정 515 + 조건마다 10 (515–565) | 약 15.3–17.1 h |

- 다시 돌리는 run은 이 시간에 들어 있지 않다.
- `campaign_plan.json` 의 `run_id` 를 쓴다 (S4에서 10개를 더한 515개). Oracle 비교 run은 정답 배치가 정해진 뒤 계획에 더하고 중복을 다시 확인한다.
- Run이 끝날 때마다 `campaign_state.jsonl` 에 한 줄을 더한다. `run_id`, 시도 번호, 완료 판정 (유효, 계측 실패, 실행 실패) 을 적는다. 전수 측정 run은 SLO 판정 (만족, 미충족, 판정 불가) 과 판정 재시도의 상태 (필요 없음, 대기, 끝남) 도 따로 적는다. 완료 판정과 SLO 판정은 다른 필드다.
- 판정 재시도는 한 번이다. 실행 실패의 상한 3회와 따로 센다. 그 한 번이 "유효"가 아니면 다시 하지 않고 원래 시도의 판정 불가를 둔다. 재시도가 "유효"고 판정이 나오면 그 rep의 판정은 재시도의 값이다.
- 다시 시작하면 다음 `run_id` 만 건너뛴다. 완료 판정이 "유효"거나 "미완료"로 확정됐고, 판정 재시도가 "대기"가 아닌 것. `(scenario, method, rep)` 로 건너뛰지 않는다. 판정 재시도가 "대기"인 run은 재개할 때 다시 돌린다.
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
| `bg_first_token` 이 있는 child에 순번 1의 `bg_gen` 이 없다. 또는 한 child의 `bg_gen` 순번에 빠진 번호가 있다. 또는 `bg_gen_end` 의 `n_calls` 가 그 child의 `bg_gen` 줄 수와 다르다 | 계측 실패 |

- LLM 기록은 child마다 다음을 표시한다. "호출 0회" (load는 됐지만 끝난 호출이 없다). "종료 요약 없음" (`bg_gen_end` 가 없다. 실패가 아니다. 순번만 확인한다). "decode 시간 없음" (`decode_tps` 가 비어 있다. 완료 token/s는 계산한다).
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

**종류별 첫 run 관문**

- Run의 종류마다, campaign에서 처음 나오는 run의 첫 시도가 "계측 실패"면 재시도하지 않는다. Campaign을 멈추고 보고한다. 같은 원인이 그 종류의 모든 run에 있을 수 있기 때문이다.
- 종류는 다음과 같다. 주 실험의 Static, Stop-restart (재시작 있음, Q1.3), Stop-restart (in-place, Q3와 Q5), Adaptive, BoundGuard, 변형 A, B, C. 전수 측정. Oracle-direct. Oracle-first. 순위 없는 탐색. 같은 후보 다른 순서. Shedding 켬. Shedding 끔. N_cand 7.
- "실행 실패" (의도하지 않은 재시작, load 실패, 일찍 끝남) 는 관문에 넣지 않는다. 재시도 규칙을 따른다.
- 그 종류의 첫 run이 "유효"로 끝나면 그 종류의 관문은 끝난다.

**Revert로 끝난 run**

- `revert_placement` (일치 / 불일치 / 확인 불가) 와 `revert_llm_move_needed` (예 / 아니오 / 확인 불가) 를 적는다.
- 예정 끝은 `revert_start + hold_s` 그대로다. 실제 마지막 행은 그보다 늦을 수 있다 (3.7). 실제 끝과 관측 길이를 적는다.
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
- 첫 위반이 부하 증가보다 앞선 run은 표시한다 (`fv_before_rate_change`). Cell마다 그 수를 적는다. 부하 증가 뒤의 첫 위반 시각도 따로 낸다.

### 공통 구간 지표

- 3.9의 값을 모든 run에서 낸다. Scenario마다 method를 한 표에 놓는다. Foreground miss rate, 위반 시간, 위반 적분, LLM 완료 token/s, 구간 안의 판정별 run 수 (복구, 미복구, 위반 미발생, 관측 부족).
- 구간 안의 판정은 `t_recover_common` 으로 한다. Run 전체의 `t_recover` 를 여기에 쓰지 않는다.
- 미복구 run은 W에서 중도절단으로 둔다. 지속시간의 통계는 이 절의 통계 규칙을 따른다.
- Run 전체 기준의 표와 따로 둔다.

### Miss rate

- 식은 `(late + qfull + policy + xfer_lost) / arrived` 다. `[ACCT_FINAL]` 의 값으로 계산한다.
- 구간은 run 전체다. 최초 warm-up 구간도 들어간다. 분자와 분모에 같은 구간을 쓴다.
- 종료 시 미완료 요청 (`arrived − done − qfull − policy − xfer_lost`) 은 따로 적는다. 분자에 넣지 않는다.
- Queue-full drop, policy drop, 전환 중 유실은 나눠서도 보고한다.

### 부하

- 모든 run에서 `load.csv` 를 낸다. 설정 도착 수의 두 정의 (3.8) 를 모두 적는다.
- Cell 표에 view별 도착 비 (부하 증가 뒤 전체, `feeder_cfg` 기준) 의 평균을 함께 낸다.
- 조건마다 L1을 method 사이에 적용한다 (`feeder_cfg` 기준). 0.05를 넘는 조건은 "부하 다름"으로 표시한다. Run을 빼지 않는다. Schedule 기준으로만 0.05를 넘는 조건은 따로 적는다.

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
- LLM 이동은 방향별 (어느 장치에서 어느 장치로) 로 나눈다. CPU에서 나오는 이동은 진행 중인 `generate()` 를 기다린다 (3.7).
- 후보마다 설정된 시간과 실제 경과 시간을 나란히 낸다. 후보당 20 s는 "설정된 후보 시간"이라고만 적는다.

### LLM 처리량

- Run마다 두 지표 (3.10) 를 낸다. 장치별로, 그리고 run 전체로 낸다. 호출 수와 호출 길이의 중앙값도 낸다.
- Cell 표에 LLM 완료 token/s (공통 구간) 의 평균을 foreground의 값과 나란히 적는다.
- `llm_final_device` 와 장치별로 머문 시간을 적는다.

### 실측 점수 S (전수 측정)

4.2의 "실측 점수로 최선인 배치의 ranking 순위"에 쓴다.

- Ranking을 만든 code의 식, 유효성 처리, 정규화를 그대로 쓴다. 정규화 group은 그 조건의 배치들이다.
- y1, y2, y3를 실측값에서 계산한다. 각각 학습 때의 정의와 같은지 표로 적는다.

| 항 | 실측에서의 계산 | 확인할 것 |
|---|---|---|
| y1 | `cand_1` 구간의 vision `done_cum` 증가 / 구간 길이의 합 | 학습 정의 (완료 수 / 경과 시간) 와 같은가 |
| y2 | View마다 (offered − on_time) / offered의 평균. offered = max(round(infps × 구간), 완료 수), on_time = 완료 − `late`. 구간 안에서 센 수를 쓴다 | `late` 의 deadline이 학습 때 (`1000/infps × 3`) 와 같은가. 완료 수가 `round(infps × 구간)` 보다 큰 view의 수 (구간 전에 쌓인 요청이 구간 안에서 끝난 경우) |
| y3 | 3.10의 y3 (학습 정의) | `decode_tps` 가 없으면 3.10의 대체 계산을 쓰고 "정의 다름"이라고 적는다 |

- 정의가 다른 항이 있으면 그 사실을 적고 값을 낸다. 맞출 수 없는 항이 있으면 그 조건의 실측 S는 "확인 못 함"이다.
- LLM이 없는 조건 (Q1.3, Q4) 의 y3는 ranking code의 처리대로 한다.
- 배치마다 y1, y2, y3의 5회 평균을 낸 뒤 조건 안에서 정규화해 S를 계산한다. 값이 없는 rep는 빼고, 쓴 rep의 수를 적는다.
- 실측 S 1위는 S가 가장 큰 배치다. S의 차이가 그 조건의 S 범위 (최대 − 최소) 의 1% 이하인 배치는 공동 1위로 본다. 4.2의 "실측 점수 S 1위의 판정"에 쓴다.

### 같은 후보, 다른 순서의 분석

물음: 후보의 집합이 같을 때, 예측기가 정한 순서가 순위 정보를 쓰지 않은 순서보다 나은가.

- **Offline (전수 측정 표로).** Q3와 Q5에서 top-5 가운데 "만족"인 배치의 위치를 적는다. 예측 순서에서 첫 만족 배치의 위치와, 무작위 순열에서의 기대 위치 (정확한 값) 를 나란히 낸다. 건너뛰는 후보 (현재 배치와 같은 것) 는 위치에서 뺀다.
- **Run.** 예측 순서 (주 실험의 BoundGuard 5 run) 와 섞은 순서 (5 run) 를 같은 표에 낸다. 끝난 경로, 확정한 후보, 평가한 후보 수 k, E1–E3, 복구 여부, 공통 구간 지표.
- 섞은 순서는 run마다 순열이 다르다. Run별 값을 모두 적는다. 평균은 "순위 정보를 쓰지 않을 때의 기대"로 읽는다.
- 예측 순서가 불리하게 나와도 그대로 적는다. 해석은 붙이지 않는다.

### `gkf_*` 의 학습 범위 (장비 없음)

- 다섯 조건마다 표로 낸다. Model set이 학습 data에 있는가. Model별 설정 rate가 학습 data에서 그 model이 가진 rate의 범위 (최소–최대) 안인가.
- 학습 표는 A2 점검에서 쓴 것이다 (`analysis_common.load_dataset()`, repo B는 읽기만). 해석은 붙이지 않는다.

### Controller가 켜지는 시각 (장비 없음)

- 실험에서 `controller_active` 가 찍히는 시각이 무엇으로 정해지는지 code로 확인해 적는다. Schedule의 구간 길이인가, V의 관측인가.
- Run마다 (`controller_active` − `rate_change`) 와 (`controller_active` − 첫 위반) 을 낸다.
- 판정은 붙이지 않는다. 원고의 검출 지연 서술을 고칠 때 쓴다.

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
| `per_run.csv` | 시도마다 한 줄 (실패한 시도도). `run_id`, `attempt`, `first_attempt_valid`, 완료 판정, 끝난 경로, 끝점 E1–E3, L, k, 시각 다섯 개, 복구 여부, 복구 시각 (두 기준), peak V, terminal V, 누적 counter의 마지막 값, miss rate, 미완료 수, `xfer_lost`, `pre_service_s` 의 합, `load_ratio_post`, `acct_row_exceed_n`, `n_exec_start`, `llm_final_device`, `revert_placement`, `revert_llm_move_needed`, shedding 시각 셋, 종료 코드, 예정 끝과 실제 끝, 관측 길이, revert의 `bg.sync` 길이, `fv_before_rate_change`, 공통 구간 지표 (3.9), 구간 안의 판정과 `t_recover_common`, LLM의 두 지표와 호출 수 (3.10), LLM 기록의 표시 (호출 0회, 종료 요약 없음, decode 시간 없음), 전수 측정 run의 SLO 판정과 판정 불가의 이유 |
| `transitions.csv` | 전환마다 한 줄. 종류, δ, 검증 시간, 판정, 설정된 시간과 실제 경과 시간, `xfer_lost`, `pre_service_s`, `validate_window_s`, `first_done_s`, controller의 V와 같은 시각의 `v_score`, 기울기, saturation 판정, LLM 이동의 출발 장치와 도착 장치, `bg.sync` 의 길이 |
| `load.csv` | Run, view, model, 구간, 장치, 설정 rate와 설정 도착 수 (두 정의), 도착 증가량, 구간 길이, 도착 비 (두 정의), q, `n_copies` |
| `cells.csv` | Cell마다 한 줄. 통계값 (두 가지), n, 첫 시도 수, 첫 시도 실패 수 (이유별), 전체 시도 수, 미완료 수, 끝난 경로별 run 수, 공통 구간 지표의 통계, 그 값을 만든 `run_id` 목록 |
| `oracle.md` | 배치별 판정 횟수 (`만족 수/5`) 와 요약, 무손실 횟수, 정답 배치, 규칙의 각 단계에서 남은 후보, 4.2의 "함께 낼 표" |
| `oof_rank.csv`, `oof_rank.md` | Held-out 순위 분석. Group마다 한 줄, 그리고 집계표 |
| `llm_calls.csv` | `bg_gen` 호출마다 한 줄. Run, 장치, 시작, 끝, `n_out`, `decode_tps` |
| `order_shuffle.md` | 같은 후보, 다른 순서의 분석 (offline 값과 run의 표) |
| `train_range.md` | `gkf_*` 의 학습 범위 확인. Controller가 켜지는 시각의 확인 |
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
5. 비교 대상 (순위 없는 탐색, 같은 후보 다른 순서, 고정 기본 배치), shedding, N_cand 민감도의 결과.
6. 부하의 표 (조건별 L1, 전수 측정의 배치별 도착 비).
7. Held-out 순위 분석 (`gkf_*`, 기존 label 기준).
8. 7/29 결과와 달라진 cell의 목록. 해석은 붙이지 않는다. 달라진 조건도 적는다. `xfer_lost` 를 센다. F8로 LLM이 있는 revert의 동작이 달라졌다. LLM load 시간이 다르다.
9. 설정값과 관측값의 표. LLM 이동은 방향별로 낸다.
10. 공통 구간 지표의 표. Foreground와 LLM의 값을 나란히 놓는다.
11. `gkf_*` 의 학습 범위와 controller가 켜지는 시각의 확인.
12. **원고에 밝힐 사실.** 해석은 붙이지 않는다.
    - 학습 data의 부하 미달 (`predictor_data_check.md` 의 수치와 그 뜻의 범위).
    - 실험의 실제 도착 rate와 묶음 도착 (`n_copies`).
    - F8로 바뀐 동작.
    - Controller의 V와 평가용 V의 정의 차이.
    - 검증이 서비스 시작보다 먼저 시작한 양 (`pre_service_s`).
    - 학습 data를 모은 runtime (repo B) 과 실험 runtime (repo A) 의 차이 (`collect_link_check.md` 3절).
    - 전환 중 유실 수의 분포 (전환 종류별). Hot-swap에서 한 frame이 `done` 과 `xfer_lost` 에 함께 들어갈 수 있는 경쟁 구간 (`xfer_once_check.md`).
    - CPU의 LLM child를 멈출 때의 대기와 `bg.sync` 의 길이 (방향별).
    - 장치별 LLM 처리량 (두 지표).
    - Controller가 켜지는 시각이 무엇으로 정해지는가.
    - 첫 위반이 부하 증가보다 앞선 run의 수.
13. 확인하지 못한 항목과 이유.
14. 고친 파일과 commit 목록. `ubuntu_gpu_fsrr` 와 규칙 5번의 파일을 건드리지 않았다는 확인.

## 7. 이 지시문에서 하지 않는 것

- 원고 수정과 그림 다시 그리기.
- Predictor의 재학습과 교체, ranking과 본실험 schedule의 재생성.
- 새 predictor의 수집, 학습, ranking, 추가 run. 평가 기준 문서의 수정.
- 7월 trace로 SLO 만족 비율이나 predictor의 실패율을 내는 일.
- 요청 ID를 넣기 위한 frame 구조의 변경.
- Smoke test의 판정을 "같음"으로 고쳐 적는 일.
- F8을 끄고 돌리는 일. 결과가 나쁘게 나와도 켠 채로 둔다.
- 예정 끝의 정의와 공통 구간의 길이를 campaign 중에 바꾸는 일.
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

## 8. 바뀐 곳

### v4.1에서 바뀐 곳 (v4.2에 넣은 것)

| 곳 | 바뀐 것 |
|---|---|
| 머리말, 0절 | E1–E6을 끝난 일로 옮겼다. 남은 일만 적었다 |
| 1절 | `PRECAMPAIGN_REPORT.md` 9절의 결정을 넣었다. Smoke test의 1줄 차이, revert run의 예정 끝, F8, LLM 처리량, 공통 구간, 같은 후보 다른 순서 |
| 3절 | `feeder_cfg`, `xfer_lost` (`restart_outq`), `bg_gen` event를 더했다. 3.7 (F8, F9), 3.8 (부하의 정의, `feeder_cfg` 기준), 3.9 (공통 구간), 3.10 (LLM 처리량의 두 지표) 을 새로 적었다 |
| 4절 | E단계를 빼고 S단계를 넣었다. F10, smoke test 3회, 읽기 전용 확인, 새 schedule 10개, 재확인 run 5개 |
| 5절 | 시작 조건을 "S단계 통과"로 바꿨다. 첫 run의 switch 확인, 실행 script의 sha256 기록, 종류별 첫 run 관문을 더했다. 묶음 3에 "같은 후보, 다른 순서" 10 run을 더했다 |
| 6절 | 공통 구간 지표, LLM 처리량, 실측 점수 S의 계산, 같은 후보 다른 순서의 분석, `gkf_*` 의 학습 범위, controller가 켜지는 시각을 더했다. 부하의 판정을 `feeder_cfg` 기준으로 바꿨다. "원고에 밝힐 사실"을 늘렸다 |
| 7절 | 하지 않는 것 네 줄을 더했다 |

바뀌지 않은 것: ranking과 predictor (`gkf_*`), 고정 값, 주 실험 155 run, 전수 측정 320 run과 판정 규칙, Oracle 비교 run, 완료 판정의 세 값, 재시도의 상한, 통계 규칙.

### v4.2에서 바뀐 곳 (이번 v4.3)

| 곳 | 바뀐 것 |
|---|---|
| 3.9 | W를 schedule과 고정 상수만으로 계산한다. 구간 안의 복구는 `t_recover_common` 으로 판정한다 (구간 안의 행만 본다). 판정을 넷으로 나눴다. "복구"는 마지막 10 s 동안 이어져야 한다 |
| S1 (F10), 4.7 | `bg_gen` 에 순번을 넣고 child가 멈출 때 `bg_gen_end` 를 찍는다. 본실험의 완료 판정에 `bg_gen` 누락을 넣었다. 호출 0회, 종료 요약 없음, decode 시간 없음을 따로 표시한다 |
| S2 | 이전 commit의 1회를 섞지 않는다. 최종 commit의 3회를 "같은 결정을 내렸는가"로 판정한다. `backlog_slope` 는 원값과 임계값을 적는다 |
| 4.2, 4.6 | 완료 판정과 SLO 판정을 다른 필드로 저장한다. 판정 재시도의 상태를 저장하고 재개할 때 되살린다. "oracle 없음"의 까닭에 "정답 미정"을 더했다 |
| 4.2, 6절 | "실측 점수 S 1위의 판정"을 예측 1위의 판정 옆에 둔다. 실측 S의 계산 (배치 평균, 동점 규칙, y2의 구간 경계, decode 시간이 없을 때의 y3) 을 적었다 |
| 머리말, 4.6 | Run 수는 고정 515에 정답 배치가 있는 조건마다 10이다 (515–565). 약 15.3–17.1 h다 |
