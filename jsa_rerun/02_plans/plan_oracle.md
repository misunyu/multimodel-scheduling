# (c) Oracle baseline 계획

작성 2026-12-07. 계획서다. Code는 고치지 않았다.

## 1. "최선" 의 기준 (지시문대로 미리 정한 것)

1. 후보는 부하 변화 뒤의 offered load에서 foreground QoS를 만족하는 배치뿐이다. 만족이란 실측에서 `V(t) ≤ ε` 로 유지되는 것이다.
2. 만족하는 배치가 여럿이면 실측값으로 계산한 `S = y1 + β·y3 − α·y2` (α=0.3, β=1.0) 가 가장 큰 것을 고른다.
3. 만족하는 배치가 없으면 "oracle 없음" 으로 기록한다.

## 2. 실측 S를 지금 계산할 수 있는가

**지금의 run 산출물로는 계산할 수 없다.**

| 항 | 학습 때 정의 | 기존 run에서 | 이유 |
|---|---|---|---|
| y1 | vision `throughput_fps` 합 (`deploy_selector_xgb_suite.py:320-321`) | 원값은 가능하다 | `metrics.csv` 의 `viewN_fps` |
| y2 | 창 단위 `deadline_miss_rate`. offered − on-time, deadline = 3×period (mobilint `unified_viewer.py:1549-1589`, `model_registry.py:27`) | 불가능하다 | late 수가 없다. `perframe.csv` 는 q15 run에만 있다. 7/29 155 run에는 없다 |
| y3 | LLM/VLM `tokens_per_s` 합. 생성 모델이 가속기에 있을 때만 유효 (`:322-328`) | 불가능하다 | `runtime/bg_entry.py:82` 가 `engine.infer` 의 `tokens_per_s` 를 버린다 |
| 정규화 | (model set, workload, rate) 묶음 안에서 y1·y3은 F/Fmax, y2는 min-max (`_normalize_targets`, `:425-476`) | – | 묶음 안의 **모든** 배치 (2^N) 를 같은 부하에서 재야 한다 |

### 대안

- (i) 실측 S를 계산할 수 있게 한다.
  - 모든 배치를 `--perframe` 으로 잰다.
  - `bg_entry.py` 가 tokens/s를 기록하게 한다.
  - y2의 deadline 규약을 정한다 (학습: 3×period, 실험: uniform 15 ms).
  - 그 다음 2^N 묶음 안에서 정규화한다.
- (ii) 기준 2를 `V(t) ≤ ε` 를 만족하는 배치 중 "y1 원값 최대" 로 바꾼다. 이것은 설계 변경이라 미선님이 정할 일이다.
- 어느 쪽이든 기준 1 (`V(t) ≤ ε` 유지) 은 `metrics.csv` 만으로 판정할 수 있다.

## 3. Scenario별 배치 개수와 전수 측정 시간

배치 개수는 `enumerate_placements` (`rankings/generate_rankings.py:92-109`) 기준 2^N 이다.

| scenario | working set | N | 배치 수 |
|---|---|---|---|
| Q1.3 GPU (= §4b 와 같은 조건) | yolo11s, resnet50, mobilenet_v2 | 3 | 8 |
| Q1.3 NPU | 같음 | 3 | 8 |
| Q3 (= Q6 과 같은 조건) | 위 + llama1b | 4 | 16 |
| Q5 | 위 + llama1b (NPU) | 4 | 16 |
| Q4 | yolo11x, yolo11l, yolo11m, resnet50 | 4 | 16 |

- §4b와 Q1.3 GPU는 schedule 본문이 같고 ranking도 같다. Q6과 Q3도 schedule 본문이 같다.

**전수 측정 시간 추정.**
- 가정: 배치 하나를 고정해 약 100 s 돌린다. 시간은 7/29 Static 평균으로 잡았다 (Q1.3 101.0 s, Q3 107.4 s, Q5 107.9 s). Q4는 Static이 없어 B/Adaptive 평균 약 101 s 로 잡았다.
- rep 1회에 64 배치, 6676 s (약 1.85 h) 가 든다.
- rep 5회면 약 9.3 h 다.
- §4b와 Q6을 따로 재면 88 배치, rep 1회 2.56 h, rep 5회 12.8 h 다.

**측정 방법.**
- `run_scenario.py --select-combo NAME` → `boundguard --schedule_name` (`boundguard.py:100-107`) 으로 한 combo만 고정해 돌릴 수 있다 (mode 3).
- 다만 이 방법은 stable → burst 전환 없이 t=0부터 그 배치로 시작한다.
- 또 schedule에 있는 combo만 고를 수 있다. 지금 schedule에는 cand_1..5만 있다. 순위 6–16 배치는 어떤 schedule에도 없다.
- 그래서 전수용 schedule (2^N combo) 을 새로 만들어야 한다. 생성기는 `jsa_rerun/` 에 새로 쓴다. 기존 `generate_schedules.py` 는 고치지 않는다.
- "부하 변화 뒤" 조건을 맞추는 방법은 두 가지다. 어느 쪽을 쓸지 정해야 한다.
  - (a) t=0부터 burst rate로 고정한다.
  - (b) stable(all-accelerator) → 그 배치 순서로 돈다.

## 4. 540행 학습 data로 대신할 수 있는 부분

**없다.** 모델 조합과 부하 조건이 일치하는 경우가 없다.

| scenario | 일치 | 이유 |
|---|---|---|
| Q3, Q5 {yolo11s, resnet50, mobilenet_v2, llama1b} | 아니오 | 이 model set이 학습 data에 없다 (S3에는 mobilenet_v2가 없고 S5에는 qwen2_vl이 더 있다) |
| Q4 {yolo11x, yolo11l, yolo11m, resnet50} | 아니오 | 이 set이 없다 (상위 집합 S8, S10만 있다) |
| Q1.3, §4b {yolo11s, resnet50, mobilenet_v2} | set은 있다 (S2). 부하는 아니오 | S2의 rate는 model별 44.9 / 157.3 / 814.3 × {1,2,3} 이고 deadline은 3×period 다. 실험은 view당 45 fps, 15 ms 다 |

출처: mobilint `xgboost_model/full_collection_540/README.md`, `schedules/collection/collect_cpu_{gpu,npu}.yaml`, `01_rankings_gkf/coverage_check.txt`.

## 5. 두 변형

### Oracle-direct (탐지 직후 정답 배치, 검증 없음)

- 기존 Adaptive 경로를 쓴다: mode 1, durations stable 15 / burst 10 / cand_1 75, `--stop-after cand_1`, trigger 없음 (`scripts/run_campaign.py:39-44`). 이 경로는 cand_1으로 hot-swap하고 그대로 유지한다.
- Schedule의 `cand_1` 자리에 정답 배치를 넣으면 이 경로가 그 배치를 적용하고 유지한다. 실행기는 YAML key 순서만 읽는다 (`boundguard.py:179-186`).
- **가능하다.** 필요한 것은 정답 배치를 cand_1에 넣은 schedule 파일이다. 새 생성기로 만든다.
- 주의: 이 경로에서는 cand_1이 burst 10 s dwell 뒤에 적용된다. "탐지 직후" 가 아니라 "burst dwell이 끝난 직후" 다. 다른 방식과 같은 lead를 갖는다.

### Oracle-first (정답 배치를 1순위로, 검증은 그대로)

- BoundGuard 경로 (mode 1, `cand_1..5=validate`) 를 그대로 쓴다. Schedule만 바꾼다.
- `cand_1` 에 정답 배치를 넣는다. `cand_2..5` 를 무엇으로 채울지 정해야 한다.
  - 기존 ranking 순서에서 정답 배치를 뺀 상위 4개가 한 방법이다.
  - 정답 배치가 검증을 통과하면 나머지는 쓰이지 않는다.
- 정답 배치가 burst 배치와 같을 수는 없다. Burst 배치는 위반 중이기 때문이다.

### 세 방식 공통 기록

- (b) 계획의 `[T]` 줄로 다음 세 시각을 따로 남긴다.
  1. 배치 적용 완료.
  2. 검증 종료와 확정. Oracle-direct는 검증이 없어 해당 없음이다.
  3. `V(t)` 안정화 (strict t_r).
- 세 방식의 전체 복구 시간 차이는 종합 성능 차이로만 보고한다. "검증 비용", "탐색 비용" 이라는 이름을 붙이지 않는다.

## 6. 실행 시간

| 단계 | 내용 | 시간 |
|---|---|---|
| 정답 배치 결정 | 64 배치 × rep r | r=1: 약 1.85 h; r=5: 약 9.3 h |
| Oracle-direct | 5 scenario × 5 rep × 약 105 s (7/29 Adaptive 평균 100.9–108.4 s) | 약 44 분 |
| Oracle-first | 5 scenario × 5 rep × 약 153 s (7/29 BoundGuard가 cand_1에서 확정한 경우의 평균 153.5–153.6 s) | 약 64 분 |

- "oracle 없음" 인 scenario는 두 변형을 돌리지 않는다. Q4가 그럴 가능성이 있지만 측정 전에는 정하지 않는다.

## 7. 위험

- 전수 측정은 배치마다 한 번의 고정 실행이다. Hot-swap으로 들어간 경우와 backlog 상태가 다르다.
- 기준 1의 "유지" 를 판정할 구간 (예: 마지막 X s) 을 정하지 않으면 판정이 흔들린다.
- y2와 y3을 측정하려면 `bg_entry.py` 와 `perframe` 이 필요하다. `perframe` 기록이 부하에 영향을 주는지 확인되지 않았다.

## 8. 미선님이 정할 것

1. 실측 S를 쓸지 (대안 i), 기준 2를 바꿀지 (대안 ii).
2. y2 deadline 규약: 학습 (3×period) 인지 실험 (15 ms) 인지.
3. 정답 배치 결정을 몇 rep로 할지. 판정 구간 X를 얼마로 할지.
4. 전수 측정에서 배치를 t=0부터 고정할지, stable → 배치 순서로 돌릴지.
5. Oracle-first의 cand_2..5 를 무엇으로 채울지.
