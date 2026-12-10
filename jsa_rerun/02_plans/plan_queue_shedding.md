# (a) Queue 삭제 정책 구현 계획

작성 2026-12-07. 계획서다. Code는 고치지 않았다.
설계 (class별 규칙, 발동 기준, 평가 방식, 집계 방식) 는 지시문 그대로 둔다. 여기서는 구현 방법만 적는다.
줄 번호는 현재 HEAD (`12b77b4`) 기준이다.

## 1. 지금 queue가 만들어지는 곳과 frame이 버려지는 곳

### Queue 생성

| 위치 | 내용 |
|---|---|
| `unified_viewer.py:19-29` `_frame_buffer()` | `FSRR_FRAME_BUFFER` (기본 2, 최소 1) 를 돌려준다 |
| `adaptive_deploy.py:26` | 같은 함수의 사본. 두 값이 같아야 한다 (docstring) |
| `unified_viewer.py:635-658` | `video_frame_queue`, `view1..4_frame_queue = Queue(maxsize=_fb)`. 한 번 만들고 phase가 바뀌어도 유지한다 (`:626-632` 주석) |
| `unified_viewer.py:697` | headless queue |
| `unified_viewer.py:641/647/653/659` | output queue, `maxsize=1` |
| `adaptive_deploy.py:278-279`, `:368-369`, `:422-424` | hot-swap 때 새 frame queue (`Queue(maxsize=_frame_buffer())`) 와 output queue |

- Queue는 `queue.Queue` 다 (`unified_viewer.py:32`). Thread 사이에서 공유된다. 그래서 feeder thread가 `get_nowait()` 로 지울 수 있다.

### Frame이 버려지는 곳

| 위치 | 방식 | 지금 세는 counter |
|---|---|---|
| `view_handlers.py:431-442` `VideoFeeder.feed_queues` | `put_nowait` 가 `queue.Full` 이면 새 frame을 버린다 | `drop_counts[view]` |
| `view_handlers.py:589-600` `ResnetImageFeeder` | 같은 방식 | `drop_counts[view]` |
| `model_processors.py:57-60` `video_reader_process` | 원본 frame을 조용히 넘긴다 | 없음 |
| `adaptive_deploy.py:504-534` `_transfer(old_q, new_q)` | hot-swap 때 새 queue가 차면 남은 frame을 잃는다 | log 줄 (`:322` "moved=N dropped=M") 에만 남는다 |
| `adaptive_deploy.py:321` `_drain(old_output_q)` | 처리된 결과를 최대 1개 버린다 | 없음 |

- `drop_counts` 는 `view_handlers.py:326`, `:475` 에서 초기화된다.
- `reset_counters()` (`:376-382`, `:533-538`) 가 측정 시작 5 s 뒤 (`unified_viewer.py:1437`, `_begin_measurement_window` `:1509-1535`) 에 `drop_counts` 를 0으로 만든다.
- `enqueue_counts` (`:330`, `:476`) 는 이때 0이 되지 않는다.

## 2. Queue가 가득 찼을 때의 동작과 `[ACCT]` 식

### 지금 동작

- **새 frame을 enqueue 전에 거절한다.** Queue 안에 있는 frame을 밀어내지 않는다 (`view_handlers.py:431-442`).
- 그래서 queue 안에서는 오래된 frame이 먼저 처리된다. 지금 vision stream은 latest-value 방식이 아니다.

### 지금의 `[ACCT]` 식

- `boundguard.py:747-767` `_dump_accounting()` 은 `FSRR_ACCT` 가 있을 때만 출력한다.
- 출력하는 값은 `balance = enqueued − (completed + dropped + residual)` 이다. 각 항은 다음과 같다.
  - `enqueued` = `enqueue_counts`. 성공한 `put_nowait` 만 센다.
  - `completed` = handler `infer_count`. 측정 시작 때 0으로 초기화된다.
  - `dropped` = `drop_counts`. `put_nowait` 에 실패한 frame만 센다.
  - `residual` = `qsize()`.
- 사실 (code에서 읽은 것):
  - `enqueued` 와 `dropped` 는 서로 겹치지 않는 집합이다. 거절된 frame은 enqueue되지 않았다.
  - 그래서 이 식은 `dropped = 0` 일 때만 0이 된다.
  - 또 `enqueued` 는 warm-up 때 초기화되지 않고 `completed`, `dropped` 는 초기화된다.
  - `runs/` 에는 `[ACCT]` 줄이 하나도 없다. 실측으로 확인하지는 못했다.

### 정책 drop을 넣을 때의 식 (이중 집계 방지)

정책 drop은 **이미 enqueue된** frame을 queue에서 빼는 것이다. 그래서 queue-full drop과 집합이 다르다.

```
arrived            = enqueued + qfull_rejected                (feeder가 만든 frame)
enqueued (구간 Δ)   = completed + policy_dropped + transfer_lost + residual_end − residual_start + in_flight
```

- `policy_dropped` 는 새 counter `policy_drop_counts[view][reason]` 로 센다. 기존 `drop_counts` 에 더하지 않는다.
- `[ACCT]` 를 고칠 때는 새 줄을 하나 더 찍는 방식으로 한다. 예: `[ACCT2] … arrived= enqueued= qfull= policy= completed= residual= balance=`. 기존 `[ACCT]` 줄은 그대로 둔다.
- 모든 값은 같은 시점에서 잰 차분으로 계산한다. `enqueue_counts` 가 초기화되지 않기 때문이다.
- 원고 miss rate `(N_late + N_drop) / N_arrived` 의 대응은 다음과 같다.
  - `N_drop` = `qfull_rejected + policy_dropped`.
  - `N_arrived` = `arrived`.
  - 보고는 둘을 나눠서 한다.
  - 지금 `scripts/analyze_q15.py:33-60` 은 `arrived = served + drop` 이다. 이 식은 residual, transfer_lost, warm-up frame을 빠뜨린다. 새 집계 script는 `jsa_rerun/` 에 따로 쓴다.

## 3. `Q(t_c)`, `μ̂`, `λ̂` 를 얻는 곳

모두 `check_validate` (`boundguard.py:1033-1157`) 안에서 200 ms 간격으로 sampling된다 (`:970`, `:1162-1165`).

| 값 | 지금 얻을 수 있는가 | 위치 | 추가할 것 |
|---|---|---|---|
| `Q(t_c)` 합계 | 예 | `_current_backlog()` (`:687-705`), `bl_samples` (`:979`, `:1043-1045`) | 없음 |
| `Q(t_c)` view별 | 부분적 | `viewN_frame_queue.qsize()` 로 읽을 수 있다. 저장은 안 된다 | `check_validate` 에서 view별 qsize를 sample에 넣는다 |
| `μ̂` | 부분적 | `_total_infer_count()` (`:769-789`) 합계. `svc_rate` 는 T_v의 마지막 1/3 구간만 쓴다 (`:1085-1091`) | view별 `infer_count` sample을 `drop_samples` 옆 (`:1046`) 에 넣는다. 검증 구간 전체로 `μ̂ = Δcompleted / Δt` 를 계산한다 |
| `λ̂` | 아니오 | 재료만 있다: `_current_enqueues()` (`:728-745`), `_current_drops()` (`:707-726`) | `_current_enqueues()` 도 sampling한다. `λ̂_v = Δ(enqueued_v + qfull_v) / Δt` 로 계산한다 |

- 이 sample들은 `_maybe_start_qos_trigger` 의 closure 지역 변수다. Commit 뒤에도 쓰려면 `self._cand_obs[combo]` 에 넣어야 한다 (`:1092` 근처).
- Hot-swap 중에는 queue 객체가 바뀐다 (`adaptive_deploy.py:325-328`). Feeder counter는 view 이름 key로 유지된다 (`view_handlers.py:362-368`). 그래서 counter 차분은 쓸 수 있다.
- `qsize()` 는 바뀐 queue를 따라가야 한다. Viewer 속성 `viewN_frame_queue` 를 매번 다시 읽어야 한다.

## 4. Deadline 요청 class가 있는가

- **없다.**
- Deadline 개념은 view 단위 SLO 하나뿐이다. `_deadline_ms` (`view_handlers.py:45-53`) 는 `slo_ms` 가 있으면 그 값을, 없으면 `1000/infps` 를 쓴다. 이 값은 `perframe.csv` 의 `late` 표시에만 쓰인다.
- LLaMA-1B와 Qwen2-VL은 queue를 거치지 않는다.
  - `worker_target` 이 None을 돌려준다 (`model_processors.py:479-512`).
  - 이 모델들은 `runtime/background_llm.BackgroundManager` 의 subprocess `runtime/bg_entry.py` 에서 돈다. 이 subprocess는 `engine.infer` 를 쉬지 않고 반복한다 (`:80-84`).
  - Request 객체도, pacing도, deadline도 없다. Schedule의 `infps: 2` 는 읽히지 않는다.
- 그래서 지금 harness에서 "must-complete 요청" 이라는 class는 지울 대상이 없다. 구현할 것도 없다.
- "deadline 요청" class도 workload가 없다. 규칙은 구현해 두되 이번 실험에서는 대상이 0건이다.

## 5. 검증 단계 saturation guard와의 충돌

- Guard는 `boundguard.py:1073-1082` 에서 계산되고 `:1121-1130` 에서 먼저 적용된다.
  - 입력은 T_v 마지막 1/3 구간의 view별 `drop_counts` 차분이다.
  - 하나라도 0보다 크면 후보를 넘긴다.
- Commit은 `_commit_and_stay` (`:823-872`) 다. 여기서 `_qos_advance_fired=True` 가 되고 poll이 멈춘다 (`:841-842`). Commit 뒤에는 guard가 다시 돌지 않는다.
- 설계상 shedding은 commit 뒤에만 발동한다. 그래서 **guard와 시간상 겹치지 않는다.**
- 다만 다음 두 경우에는 충돌한다. 둘 다 피하도록 구현한다.
  1. 정책 drop을 `drop_counts` 에 더하는 경우. 그러면 guard 입력이 오염된다. → 별도 counter를 쓴다.
  2. 문서상 회복 판정 규칙 "마지막 10 s 동안 `metrics.csv drop_count` 증가 0" (`docs/lambda_redetermination_report.md:72-79`). 이 규칙을 구현한 script는 없다. 정책 drop을 `drop_count` 열에 넣으면 이 규칙이 깨진다. → `metrics.csv` 에 `policy_drop_count` 열을 새로 만든다. 기존 열은 그대로 둔다.
- `_revert_to_best` (`:874-934`) 로 끝난 run은 commit이 아니다. 이 경우 shedding을 발동할지 정해야 한다 (6절).

## 6. 구현 위치

| 할 일 | 파일 / 함수 / 줄 |
|---|---|
| Switch | 환경 변수 `FSRR_SHED=1`. 기본값은 꺼짐. `run_scenario.py` 의 `env_knobs` 기록 (`:183` 근처) 에 추가한다 |
| `t_c` 시점의 값 저장 | `_commit_and_stay` 끝 (`boundguard.py:858-872`). `Q(t_c)`, `μ̂`, `λ̂` 를 `_cand_obs[combo]` 에서 읽는다 |
| `D` 와 판정 시각 | `D = Q(t_c)/(μ̂ − λ̂)`. `μ̂ − λ̂ ≤ 0` 이면 `[SHED] criterion undefined` 를 찍고 발동하지 않는다. 그렇지 않으면 `QTimer.singleShot((D + T)·1000, self._shed_check)` 를 건다 |
| 발동 판정 | 새 method `_shed_check`. `_current_vscore()` 가 ε보다 크면, 그때 SLO를 넘는 view를 고른다 (view별 ℓ_i/L_SLO > 1). 고른 feeder에 shedding mode를 켠다 |
| Latest-value 삭제 | `VideoFeeder.feed_queues` (`view_handlers.py:431`), `ResnetImageFeeder` (`:589`). Shedding mode인 view는 put 직전에 `get_nowait()` 를 반복해 queue를 비운다. 지운 수를 `policy_drop_counts[view]["stale"]` 에 더한다 |
| Deadline 요청 삭제 | 해당 workload가 없다. 함수만 두고 호출 대상은 0이다 |
| Must-complete | 삭제하지 않는다 (bg 모델은 queue가 없다) |
| 기록 | `metrics.csv` 에 `policy_drop_count` 열을 추가한다 (`unified_viewer.py:1931-1971`). `aggregate.json` 에 view별 `policy_dropped` 를 추가한다 (`:2040-2089`). 새 `[ACCT2]` 줄을 넣는다 |
| 집계 | 새 script `jsa_rerun/…/analyze_shedding.py`. 지속시간, miss rate, policy drop 수를 class별·이유별로 낸다 |

- Off일 때 기존 동작과 같아야 한다. 다음으로 확인한다.
  - Off에서는 feeder 분기와 timer가 실행되지 않는다. Code로 확인한다.
  - 기존 Q3 BoundGuard schedule을 off로 1회 실행한다. `executor.log` 의 사건 순서와 `metrics.csv` 열 (새 열 제외) 이 7/29 run과 같은 형식인지 본다.
- Latest-value 삭제 방식은 정해야 할 것이 있다. 위 방식은 "가장 새 frame 1개만 남긴다" 이다. Queue를 비우고 새 frame을 넣는다.

## 7. 발동 사례 조건 (하나)

제안은 **C3 NPU λ=0.70·μ\* (60 fps/view, B=8000, vision-3, CPU–NPU)** 다.

| 근거 | 값 | 출처 |
|---|---|---|
| 큰 buffer | `FSRR_FRAME_BUFFER=8000` | `runs/20260730T024839Z_c3npu_070_r0/run_manifest.json` |
| 같은 offered load에서 복구 배치가 있다 | 3/3 run이 V≤ε 에 도달했다 (search 16 s, drain 28–30 s) | `runs/*_c3npu_070_r{0,1,2}` 를 `recompute_from_run.compute` 로 계산 |
| 양의 여유 처리량 `μ* − λ > 0` | 실측 drain 기울기 −37.75 fps, Q≈987, T_stable 26.1 s | `docs/c3_revalidation_report.md:185,252` |

- 기존 C3 run은 Adaptive 경로 (mode 1, trigger 없음) 였다. BoundGuard 검증 (validate trigger) 으로 돈 적은 없다.
- 그래서 이 조건에서 BoundGuard가 cand_1을 확정하는지는 기존 run으로 알 수 없다. 큰 backlog가 있으면 V(t) 기준이 아니라 기울기 기준 (`:1136`, slope < −0.5) 으로 확정될 수 있다.
- 다른 후보와 제외 이유:
  - Q1.5 β_B=1.5 (GPU B=754 / NPU B=568): 확정 뒤 5–8 s 안에 V≤ε 에 도달했다 (위 계산). 발동 기준 시각과 겹친다.
  - C3 GPU 0.70 (B=8000): 35 s 창 안에 V≤ε 에 도달하지 못했다 (0/3). T_stable 53.3 s 는 외삽값이다 (`c3_revalidation_report.md:249`).
  - Q4 (B=300): 복구 배치가 없다.
- 이 조건에서 발동하지 않아도 그것이 결과다. 조건을 바꾸지 않는다.

## 8. 실행 시간

- 기존 C3 NPU 0.70 run의 `wallclock_s` 는 56.8–57.0 s 다.
- On 5 + Off 5 = 10 run → 약 10 분. BoundGuard 검증이 더해져도 schedule 길이는 같다 (stable 3 + burst 18 + cand_1 35 s).
- Off 회귀 확인 1 run (Q3 schedule, 약 100 s).
- 합계 약 15 분 (장비 준비 시간 제외).

## 9. 위험

- `qsize()` 와 `get_nowait()` 는 worker thread와 경쟁한다. 지운 수는 정확하지만, 지운 직후의 queue 길이는 순간값이다.
- Shedding 중 hot-swap이 일어나면 queue 객체가 바뀐다. Commit 뒤에는 hot-swap이 없다 (`_commit_and_stay` docstring). 그래서 이 경우는 생기지 않는다.
- `D + T` 가 남은 창보다 길면 판정이 창 밖에 떨어진다. 그때는 "판정 시각이 창 밖" 으로 기록한다.
- `bg.sync` 가 main thread를 막는 동안 (`00_checks/bound_numbers.md` 5절: 7–8 s) QTimer가 늦게 울린다. 판정 시각에 그 지연을 함께 기록한다.

## 10. 미선님이 정할 것

1. 발동 사례 조건: C3 NPU 0.70 으로 할지.
2. `_revert_to_best` 로 끝난 run (commit이 아님) 에도 발동 기준을 적용할지.
3. Latest-value 삭제를 "queue 전체를 비우고 새 frame 1개" 로 할지.
4. "SLO를 넘는 view" 를 무엇으로 판정할지: 판정 시점의 순간 ℓ_i/L_SLO 인지, T 창 평균인지.
5. `[ACCT]` 식의 현재 형태 (`dropped` 를 빼는 것) 를 그대로 둘지, `[ACCT2]` 만 새로 쓸지.
