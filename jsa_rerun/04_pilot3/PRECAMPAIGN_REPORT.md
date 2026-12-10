# PRECAMPAIGN_REPORT (지시문 v4.1, E1–E6)

작성 2026-12-08. E1–E6을 마치고 멈췄다. 4단계는 시작하지 않았다.

| 단계 | 결과 | 자세한 파일 |
|---|---|---|
| E1 실제 부하 | **부하 같음** | `load_check.md` |
| E2 `xfer_lost` 한 번만 | R07 재계산 일치, 14 run 합 일치 | `xfer_once_check.md` |
| E3 7월 Q5 | stable 배치 일치 (비교 가능한 15 run + R08). Controller 활성 시각은 7월 확인 못 함 | `q5_0729_check.md` |
| E4 code 수정 | F8, F9, 기록 보완. Commit `60e0adf` | 4절 |
| E5 pilot 3차 | 항목 1–6 통과. 항목 7은 1줄 차이 (값의 부호) | 5절 |
| E6-1 평가 기준 문서 | 저장함 | 3절 |
| E6-2 수집 경로 연결 | **수정 필요 (목록)** | `collect_link_check.md` |
| E6-3 7월 trace 판정 | **판정 불가** | `trace_verdict_check.md` |

E3, E6-2, E6-3은 subagent가 읽기 전용으로 했다. 핵심 주장 일부를 직접 다시 확인했다 (E6-2의 runner 경로, 진입점, 환경 변수, repo B `git status` 전후 동일).

## 1. E1. 실제 부하

판정 기준은 계산 전에 `check_load.py` 머리말에 적었다.

| 기준 | 결과 |
|---|---|
| L1 method 사이 (0.05 이하) | 4묶음 13 view 모두 "같음". 최대 차이 0.0024 (Q1.3 GPU view3) |
| L2 설정 대비 (0.95 이상) | 14 run 모두 "설정대로". 부하 증가 뒤 전체 도착 비 0.9995–1.0348 |
| L3 배치 사이 (0.05 + q 이하) | 비교한 모든 view에서 "배치와 무관". 최대 차이 0.0333 (R17 view2, 허용치 0.0561) |

- R15의 1.034–1.035는 정의 때문이다. 미리 정한 정의가 Stop-restart의 재시작 공백 (`restart_start` → 다음 `rate_change`) 에서 설정 rate를 0으로 둔다. 실제로는 그 공백에도 도착이 늘었다 (3 s에 123 = 41 × 3). 정의는 바꾸지 않았다.
- Code 확인:
  - `arrived_cum` 은 copy마다 `put` 전에 센다. Queue-full로 거절된 것도 들어간다.
  - 묶음 크기 `n_copies` 는 `int((now − last_ts) / interval)` 이다.
  - Video feeder는 source frame 하나 (29.97 fps) 마다 한 묶음을 넣는다. Image feeder는 0.005 s loop마다 넣는다.
- 7월과 12월 (Q3 BoundGuard, served + drop 식):
  - 7월 5 run: 0.9987–1.0149. 12월 R02, R04, R06: 1.0014–1.0261.
  - 12월의 `arrived_cum` 기준은 0.9923–0.9972다.
  - 구간별 7월 값은 확인 못 함. 7월 1 s 행에 view별 완료 수가 없다.
- Background LLM의 생성 횟수와 간격은 확인 못 함. `generate()` 호출마다의 기록이 없다. 첫 호출 길이만 있다 (GPU 670–713 ms, CPU 10,576–10,800 ms, NPU 3,097 ms).

## 2. E2, E3

**E2.**
- R07을 `[ACCT_FINAL]` 로 다시 계산했다: (10,095 + 8,552 + 0 + 30) / 25,481 = 0.732978. 보고값 0.7330과 "일치".
- 켠 run 14개 모두 전환별 `xfer_lost` 합이 `acct_final` 과 같았다 (view별로도 같다).
- Code를 읽은 결과, `xfer_lost` 로 센 frame은 다른 counter에 다시 들어가지 않는다. 예외는 하나다. Hot-swap 때 옛 output queue의 길이를 재고 비우는 사이에 handler가 하나를 꺼내면 `done` 과 `xfer_lost` 에 둘 다 들어갈 수 있다. 실제로 일어났는지는 확인 못 함 (frame 단위 기록 없음).
- 합 검사를 `06_results/judge.py` 에 넣었다. 다르면 "계측 실패"다.

**E3.**
- 7/29 Q5 20 run을 봤다.
  - Stop-restart, Adaptive, BoundGuard 15 run은 snapshot과 log가 "일치"한다. 모두 NPU다 (yolo11s, resnet50, mobilenet_v2, llama1b).
  - Static 5 run은 stable 구간이 없어 확인 못 함.
- 첫 위반은 모든 run에서 첫 행 (+0 s) 이다. Static을 뺀 run에서는 stable 구간 안이다.
- 부하 증가 (첫 burst 행) 는 +9 s 또는 +10 s다.
- 7월의 controller 활성 시각은 확인 못 함. Log 줄에 시각이 없다.
- R08: 첫 위반 +0.000 s (stable 구간), `rate_change` +9.311 s, `controller_active` +19.306 s. Stable 배치는 7월과 같다.

## 3. E6

**E6-1.**
- 평가 기준 문서를 `jsa_rerun/07_predictor_v2/BoundGuard_새predictor_평가기준_20261208.md` 에 저장했다. 원본과 `cmp` 결과가 같다.
- sha256 `1764b8e09107efb075f01f7a3290b5a6e1fa41bace2f503ce1519cf67f10c6e0`. 저장 시각 2026-12-08T06:28:02Z.
- `jsa_rerun/` 는 untracked라서 commit에 들어가지 않았다. 내용은 실행하지 않았다.

**E6-2. 수정 필요 (목록).**
- 7월 runner는 repo B `xgboost_model/full_collection_540/scripts/collect_run.py` 다. 지시문의 `scripts/collect_run.py` 에는 없다.
- Runner는 `schedule_executor_main.py --schedule_name … --duration 180` 을 부른다. Stdout은 버리고, 결과 파일이 생기면 SIGKILL로 끝낸다.
- 수집 commit은 기록이 없다. `PRE_COLLECTION_FINAL.md:4` 는 `33676fe` 라고 적었다. Runtime 파일은 `69dffc4` 까지 같다.
- Repo A에는 같은 진입점이 `boundguard.py` 로 있다. 그러나 이 경로에서는 다음 셋이 걸린다.
  - `--metrics-csv` 를 주지 않으면 1 s 행이 없다.
  - `--schedule_name` 경로는 스스로 끝나지 않는다. SIGKILL로 끝내면 `[ACCT_FINAL]` 이 나오지 않는다.
  - Metrics 열은 view1–4뿐이다. Platform마다 540조합 중 348개는 view5 이상에 vision model이 있다.
- Feeder code가 repo B와 다르다 (VideoFeeder 119줄, ResnetImageFeeder 92줄 차이).
- 고칠 파일의 일부는 허용 범위 밖이다. Repo B runner, `model_processors.py`, `utils.py`, `timing_utils.py`, `model_registry.py` 가 그렇다.

**E6-3. 7월 창의 판정은 "판정 불가".**

| 요소 | 답 |
|---|---|
| 평가용 V | 일부만 (tick 시각 가정 필요, `slo_ms` 없음, 시각 기준이 worker 쪽) |
| 멈춘 view | 일부만 (거절·미완료 request의 기록 없음) |
| 기록 충분성 | 불가 (1 s 행이 없다) |
| 무손실 표시 | 불가 (drop field 없음) |

- 창 3개로 계산이 도는지만 확인했다. 비율은 내지 않았다.

## 4. 고친 파일과 commit

**`jsa_impl`.**
- 새 commit은 `60e0adf` 이고 `23c2e31` 위에 있다. Push는 하지 않았다.
- 바꾼 파일: `boundguard.py`, `view_handlers.py`, `adaptive_deploy.py`, `unified_viewer.py`. +84/−7줄.

| 수정 | 내용 | Switch |
|---|---|---|
| F8 | `_revert_to_best` 가 revert 목표로 `bg.sync` 를 부른 뒤 vision hot-swap을 한다 (`_run_next` 와 같은 호출, 같은 순서). 그 뒤에 hold timer를 건다. `revert_done` 은 실행된 hot-swap이 모두 끝난 뒤 찍는다. 그다음 `placement_check at=revert` 다 | `FSRR_REVERT_BG_SYNC` |
| F9 | Feeder rate가 정해지거나 바뀔 때마다 view별 `[T] feeder_cfg` 한 줄을 찍는다 (rate, interval, source 간격, `n_copies`) | `FSRR_PHASE_TS` |
| 기록 보완 | Stop-restart가 버린 output queue 결과 `[T] xfer_lost … where=restart_outq`. View 정지의 `apply_done kind=stop` 에 `lost=`. Hot-swap watcher의 시작·종료 수 (F8이 씀) | `FSRR_PHASE_TS`, `FSRR_ACCT_CUM` |

- 기록 보완은 E2의 합 검사 때문에 넣었다. 이 기록이 없으면 Q1.3 Stop-restart에서 생기는 유실이 어느 전환에도 붙지 않는다. 그러면 판정기가 그 run을 "계측 실패"로 잘못 볼 수 있다. 실행 동작은 바꾸지 않았다.
- F9의 image feeder는 loop 간격 0.005 s를 class 상수로 옮겨 읽는다. 값은 같다.

**`jsa_rerun/` (untracked).**
- `06_results/export_load.py` (새로 씀): `load.csv`.
- `06_results/export_phase_times.py`, 고친 것:
  - 다섯 시각, `load_ratio_post`, `acct_row_exceed_n` 를 더했다.
  - Revert의 LLM 이동 시간과 vision 시간을 따로 낸다.
  - Restart, fresh, stop 경로의 유실을 전환에 붙인다.
  - Run 끝의 LLM 정지를 `run_end` 로 따로 분류한다.
- `06_results/judge.py`: 전환별 `xfer_lost` 합 규칙.
- `06_results/oracle_summary.py` (새로 씀): 5절 4.2의 run 판정, 배치 요약, 정답 배치 규칙, 함께 낼 표.
  - "실측 점수 최선 배치의 ranking 순위"는 아직 계산하지 않는다 (미계산). Ranking code의 정규화를 써야 해서 5단계에서 한다.
- `05_campaign/run_campaign_jsa.py`:
  - pilot 3 계획 (`plan3`) 을 더했다.
  - `run --add-env KEY=VAL` 을 더했다. State 줄에 실제 `FSRR_*` 환경을 남긴다.
  - `campaign_plan.json` 은 고치지 않았다. 다시 만든 계획과 같다 (505개, 중복 0).

**지키지 못한 것 없음.**
- `ubuntu_gpu_fsrr` = `12b77b4` 그대로다.
- 규칙 5번의 경로는 `12b77b4..HEAD` diff가 비어 있다. `model_registry.py` 와 `predictions.csv` 가 이 경로에 포함되고, `predictions.csv` sha256은 `5c90bb2d…` 그대로다.
- Repo B는 바뀌지 않았다 (`git status` 전후 같음).
- `results/` 에 `performance_20261208_*.json` 이 33개 있다. Pilot 2까지 26개, 이번 smoke test와 pilot 3이 7개다. 실행기가 쓴 새 파일이라 허용된다.

## 5. Pilot 3차 통과 판정

통과 규칙은 run 전에 `analyze_pilot3.py` 머리말에 적었다. Run은 모두 첫 시도에 "유효"였다. 다시 돌린 run은 없다.

| 항목 | 내용 | 결과 |
|---|---|---|
| 1 | T1: revert, LLM 이동 필요 "예", revert 구간 안에 `bg.sync` 부모·child 기록, child `outcome=loaded`, 목표 장치 (GPU) 의 `bg_first_token`, `placement_check` revert·끝 모두 match | 통과 |
| 2 | T2 (F8 끔): revert, 이동 필요 "예", `revert_placement` 불일치 (`llama1b:gpu>cpu`) | 통과 |
| 3 | T3: revert, revert 구간에 `bg.sync` 없음, 일치 | 통과 |
| 4 | T5 결정 순서 = 7/29 q3 BoundGuard (cand_1 skip, cand_2–4 기각, cand_5 확정) | 통과 |
| 5 | T1–T5 완료 판정 "유효" (run 끝 계정 차이 0–2) | 통과 |
| 6 | T1, T3: 구간 합 − (끝점 − 첫 위반) = 0.000 s | 통과 |
| 7 | Switch를 모두 끈 CPU smoke test가 `12b77b4` 와 같다 | **1줄 다름**: 숫자를 가린 log 71줄 중 1줄에서 `backlog_slope` 값의 부호 (`-`) 만 다르다. 줄 수·순서·`metrics.csv` header는 같다. `[T]`, `ACCT`, `feeder_cfg` 줄은 0개 (`smoke_compare.txt`) |

- 항목 7은 pilot 1·2와 같은 비교 방식 (숫자만 가림) 의 결과다. 판정은 정해 주셔야 한다 (9절).
- Run을 시작한 뒤 분석 code를 두 번 고쳤다. 통과 규칙과 허용치는 바꾸지 않았다 (`changes_after_start.md`).
  1. 항목 1의 code가 revert 뒤 "첫" `bg_first_token` 을 집었다. 그것은 멈추는 중인 CPU child의 기록이었다. 머리말의 규칙 ("목표 장치의 `bg_first_token`") 대로 고쳤다.
  2. Run 끝의 LLM 정지가 전환 표에서 revert로 분류됐다. `run_end` 로 따로 분류하게 고쳤다.

## 6. 반드시 보고하는 것

**T1 revert 구간 (F8 켬).**
- `bg.sync` 11.403 s. 그 안에서 CPU child 정지에 7.893 s, GPU child 시작에 3.509 s가 걸렸다.
- Vision hot-swap 0.224 s (view1, view2).
- E3 38.038 s (끝점 대조 차이 0.000 s). L 8.651 s.
- 목표 장치 GPU의 첫 token은 `revert_start` 뒤 11.931 s에 나왔다.

**T1과 T2의 run 끝.**

| run | vision 배치 (목표>실제) | LLM | 마지막 `v_score` | E3 |
|---|---|---|---|---|
| T1 (F8 켬) | view1 gpu>gpu, view2 gpu>gpu, view3 cpu>cpu | gpu>gpu (일치) | 3.533929 | 38.038 s |
| T2 (F8 끔) | 같음 | gpu>**cpu** (불일치) | 0.005822 | 26.538 s |

**T4 (Q6 A, F8 켬).**
- 경로는 revert (cand_4). `revert_placement` 일치, `revert_llm_move_needed` 예.
- `bg.sync` 14.206 s, E3 27.904 s.
- Pilot 2차의 R10 (같은 조건) 은 revert 없이 현재 배치를 유지했다 (`exhausted_hold_current`).

**T3 (Q4).** Revert 목표 cand_3, vision 1.358 s, E3 25.170 s. Pilot 2차의 R07도 cand_3으로 갔다 (E3 24.060 s).

**도착 비 (부하 증가 뒤 전체, E1과 같은 정의).**

| run | view1 | view2 | view3 | view4 |
|---|---|---|---|---|
| T1 | 1.0 | 1.0 | 0.9998 | |
| T2 | 1.0 | 1.0 | 1.0 | |
| T3 | 0.9998 | 0.9998 | 0.9998 | 1.0 |
| T4 | 0.9996 | 1.0 | 1.0 | |
| T5 | 1.0002 | 1.0 | 1.0 | |

- 모두 "설정대로" (0.95 이상) 다. 구간별 값은 `load_pilot3.csv` 에 있다.

## 7. 새로 확인된 사실

1. CPU LLM child를 멈추면 진행 중인 `generate()` (약 10.5 s) 가 끝날 때까지 기다린다.
   - 그래서 LLM이 CPU에서 나오는 revert의 `bg.sync` 가 길다: T1 11.4 s, T4 14.2 s.
   - 이 동작은 고치지 않았다 (`bg.sync` 불변).
2. F8은 hold timer를 `bg.sync` 가 끝난 뒤에 건다 (지시문 순서). 그래서 LLM이 이동하는 revert run은 관측이 `bg.sync` 길이만큼 길어진다.
   - 마지막 행이 예정 끝 (`revert_start + hold_s`) 보다 T1에서 10.6 s, T4에서 13.4 s 뒤다.
   - 완료 판정은 "예정 끝 − 2 s 이상"이라 영향이 없다.
3. Stop-restart의 재시작 공백에도 feeder는 도착을 계속 센다 (R15). E1의 정의는 그 공백의 설정 rate를 0으로 둔다.
4. F9 줄은 rate가 바뀔 때 view마다 두 번 찍힌다. `update_intervals` 가 두 곳에서 불린다. 값은 같다.
5. 같은 조건의 Q6 A가 pilot 2차에서는 현재 배치를 유지했고, pilot 3차에서는 revert했다.
6. 7월 Q5 run에는 controller 활성의 시각 기록이 없다 (E3).
7. 7월 수집 runner의 위치가 지시문과 다르다 (E6-2).

## 8. 4단계의 run 수와 예상 시간

바뀌지 않았다. 545 (+10) run, 16.35 h (+0.35 h). 다시 돌리는 run은 들어 있지 않다.
- LLM 이동이 있는 revert run은 7절 2번 때문에 run마다 10–15 s 길어진다. 그런 run의 수는 확인 못 함 (경로는 run마다 다르다).
- 시작 명령은 `campaign_plan.json` 을 고치지 않고 `run … --add-env FSRR_REVERT_BG_SYNC=1` 로 switch를 준다 (5절 "모든 run에서 켠다"). `HF_HUB_OFFLINE=1` 은 wrapper가 기본으로 준다.

## 9. 정해 주셔야 할 것

1. 항목 7: smoke test의 1줄 차이 (측정값 `backlog_slope` 의 부호) 를 "같음"으로 볼지.
2. 7절 2번: LLM 이동이 있는 revert run의 관측 길이가 `bg.sync` 만큼 길어진다. 예정 끝의 정의 (`revert_start + hold_s`) 를 그대로 둘지.
3. 4단계를 시작할지. 시작하면 위 `--add-env FSRR_REVERT_BG_SYNC=1` 로 돌린다.
4. 새 predictor (별도 지시문): E6-2 "수정 필요" (허용 밖 파일 포함) 와 E6-3 "판정 불가" 를 반영할지.

## 파일

- `04_pilot3/`:
  - E1: `load_check.md`, `check_load.py`, `load_check.json`, `load_pilot2.csv`
  - E2: `xfer_once_check.md`, `xfer_once_check.py`, `xfer_once_check.json`
  - E3: `q5_0729_check.md`, `q5_0729_check.py`, `q5_0729_check.json`
  - E6: `collect_link_check.md`, `scratch_e62/`, `trace_verdict_check.md`, `trace_verdict_check.py`, `e6_1_saved.txt`
  - Pilot 3: `pilot3_plan.json`, `pilot3_state.jsonl`, `pilot3_driver.log`, `runs/` (5개), `schedules/diag_q3_misprediction_cand5cpu.yaml` (sha256 `e0f3a47c…`; cand_5만 all-CPU), `analyze_pilot3.py`, `pilot3_analysis.json`, `load_pilot3.csv`
  - 그 밖: `smoke_compare.txt`, `smoke_off_log.txt`, `changes_after_start.md`, `instruction_v4.1.md`
- `07_predictor_v2/BoundGuard_새predictor_평가기준_20261208.md`
