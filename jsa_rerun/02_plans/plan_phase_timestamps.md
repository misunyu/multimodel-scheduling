# (b) 구간별 시각 기록 계획

작성 2026-12-07. 계획서다. Code는 고치지 않았다. 줄 번호는 HEAD `12b77b4` 기준이다.

## 1. 지금 기록의 한계 (`00_checks/bound_numbers.md` 5절)

- `executor.log` 의 줄에는 timestamp가 없다. `boundguard.py` 는 timestamp 없이 `print(...)` 만 쓴다.
- 부모 process의 stdout이 file로 block-buffered 된다. `run_scenario.py:201-203` 에는 `-u` 나 `PYTHONUNBUFFERED` 가 없다. 반면 `bg_entry.py` child는 `flush=True` 로 찍는다. 그래서 부모와 child 줄의 순서가 실제 시간 순서와 다르다 (예: Q3 r0 log `:228-249`).
- 시각은 `metrics.csv` (1 s timer, 초 단위) 에만 있다.
- `bg.sync` (`boundguard.py:343-350`, `runtime/background_llm.py:93-104`) 가 Qt main thread를 막는다. 그 7–8 s 동안 `metrics.csv` 행이 없다.

## 2. 기존 log로 복원하지 못한 시각

| 사건 | 지금 상태 | 기록할 위치 |
|---|---|---|
| 첫 위반 (V>ε) | 사건 기록 없음. `metrics.csv` 의 첫 `v_score>ε` 행 (1 s 해상도) | `unified_viewer.py:1929` 근처 metrics loop. 처음 `_v_t > eps` 가 될 때 `[T] first_violation` 을 찍는다 |
| 부하 주입 | `metrics.csv` 의 첫 burst 행. 실제 rate 변경 (`adaptive_deploy.py:250-256` `update_intervals`) 은 log가 없다 | `adaptive_deploy.py:256` 직후 |
| Controller 활성화 | 명시적 사건 없음 | `_maybe_start_qos_trigger` 진입 (`boundguard.py:936`) |
| 첫 후보 서비스 시작 | 시각 없음. `entered_at` (`:973`) 은 출력되지 않는다 | `:973` 에서 `entered_at` 을 찍는다 |
| 후보별 적용 시작 | `Starting schedule: cand_k` (`:322`) 는 시각이 없다. `_swap_t0` (`adaptive_deploy.py:269`) 는 출력되지 않는다 | `boundguard.py:322`, `adaptive_deploy.py:204`/`:269` |
| 후보별 적용 완료 | 상대 시간만 있다: `hot-swap complete (delta=…ms)` (`adaptive_deploy.py:335`). LLM은 부모 쪽 ready 줄이 없다 | `adaptive_deploy.py:335`. `background_llm.py:98` (ready 감지 직후) 에 부모 쪽 줄을 추가한다 |
| 후보별 검증 종료 | `QoS-validate … elapsed=` (`boundguard.py:1095-1101`) 는 상대 시간이다 | `:1095` |
| 확정 | `committing.` (`:1133`/`:1137`), `commit-and-stay` (`:867`/`:871`). 시각이 없다 | `_commit_and_stay` 진입 (`:823`). `_revert_to_best` (`:874-934`) 도 같은 방식으로 찍는다 |
| V(t) ≤ ε 도달 | 사건 기록 없음. Offline으로 strict t_r 을 구한다 (`recompute_from_run.py:66-70`) | 온라인 기록은 "처음 ≤ε" 만 찍을 수 있다. "그 뒤로 계속 ≤ε" 판정은 offline으로 한다 |

## 3. 기록 형식

- 한 줄 형식은 `[T] <epoch_s with ms> <event> key=value …` 로 한다.
  - 예: `[T] 1785305853.412 apply_start combo=cand_3 view=view2 from=gpu to=cpu`.
- 시각은 `time.time()` (epoch) 으로 찍는다. `metrics.csv` 의 시각과 같은 시계다.
- 모든 `[T]` 줄은 `flush=True` 로 찍는다. 그러면 buffer 문제와 상관없이 시각으로 정렬할 수 있다.
- Switch는 환경 변수 `FSRR_PHASE_TS=1` 로 둔다. 기본값은 꺼짐이다. 꺼져 있으면 출력이 전과 같다.
- 사건은 순서와 상관없이 epoch 값으로 다시 정렬한다. 그래서 child process 줄과 섞여도 된다.

## 4. Offline export script 계획

새 script `jsa_rerun/…/export_phase_times.py` 를 쓴다. 입력은 run directory다. 출력은 run마다 한 줄인 CSV 하나와 전환별 CSV 하나다.

**run별 CSV 열**

| 열 | 계산 |
|---|---|
| `t_first_violation` | `[T] first_violation`. 없으면 `metrics.csv` 로 대체하고 `source=csv` 로 표시한다 |
| `t_load_injection` | `[T] rate_change combo=combination_burst` |
| `t_controller_active` | `[T] controller_active` |
| `t_first_service` | 건너뛰지 않은 첫 후보의 `[T] validate_start` (`entered_at`) |
| `t_commit` | `[T] commit` |
| `t_stable` | offline strict t_r (`metrics.csv`) |
| `L` | `t_first_service − t_first_violation` |
| `L_pre_activation` | `max(0, t_load_injection − t_first_violation)` |
| `k` | 확정 후보 번호. 건너뛴 후보를 셀지 여부도 열로 따로 둔다 (`k_traversed`, `k_evaluated`) |
| `T_v_measured` | 후보별 `validate_end − validate_start` 의 평균과 최댓값 |

**전환별 CSV 열**: run, 후보, view 또는 bg 모델, `apply_start`, `apply_done`, `δ = apply_done − apply_start`, `validate_start`, `validate_end`, 판정 (skip / saturated / V>ε / commit / revert).

**Bound 항목별 계산**: 다음 세 값을 run마다 따로 낸다.
- `L + Σ_i (T_v,i + δ_i)`: 전환별 합.
- `L + k·(T_v + max δ)`: 지금의 `compute_bound.py` 방식.
- `T + N_cand·(T_v + δ)`: 원고 형태.

어느 것을 원고에 쓸지는 정하지 않는다.

## 5. 고칠 파일 목록 (구현할 때)

| 파일 | 함수 / 줄 | 내용 |
|---|---|---|
| `boundguard.py` | `_run_next` `:322`, `_maybe_start_qos_trigger` `:936`/`:973`, `check_validate` `:1095`/`:1124-1155`, `_commit_and_stay` `:823`, `_revert_to_best` `:874` | `[T]` 줄 |
| `adaptive_deploy.py` | `execute` `:204`, `:250-256`, `:269`, `:294`, `:335` | `[T]` 줄 |
| `runtime/background_llm.py` | `sync` `:92`, `:98` 뒤 | 부모 쪽 start/ready `[T]` 줄 |
| `unified_viewer.py` | metrics loop `:1885-1971` | `first_violation` 와 `first_below_eps` |
| `scripts/run_scenario.py` | `:183-203` | `FSRR_PHASE_TS` 를 `env_knobs` 에 기록한다 |

## 6. 실행 시간

- 새 측정은 따로 필요 없다. 재실행 campaign에 그대로 들어간다.
- 구현 확인용으로 Q3 BoundGuard 1 run과 Q5 BoundGuard 1 run을 돌린다. 약 5 분이다 (7/29 평균 101.9 s, 152.7 s).

## 7. 위험

- `print` 를 추가하면 Qt main thread에서 시간이 조금 더 든다. 줄 수는 후보마다 10줄 이하라 작다. 그래도 off/on 비교로 확인한다.
- `bg.sync` 가 main thread를 막는 문제는 이 계획으로 고쳐지지 않는다. `[T]` 줄로 그 길이를 잴 수 있게 될 뿐이다. 막힘 자체를 없애면 실행 동작과 δ가 바뀐다. 그것은 별도 결정이다.
- Stdout을 unbuffered로 바꾸면 (`-u`) 기존 log와 줄 순서가 달라진다. `[T]` 줄만 `flush=True` 로 찍는 방식은 이 위험이 작다.

## 8. 미선님이 정할 것

1. `k` 에 건너뛴 후보 (이미 실행 중인 배치) 를 셀지.
2. 원고 bound 식에 쓸 δ: 전환별 실측값의 합인지, 최댓값인지, 대표값 (1 s / 2.9 s) 인지.
3. `bg.sync` 의 main thread 막힘을 고칠지. 고치면 실행 동작이 바뀐다.
4. L의 정의: "첫 후보 label" (지금 `compute_bound.py`) 인지, "건너뛰지 않은 첫 후보의 서비스 시작" (지시문) 인지.
