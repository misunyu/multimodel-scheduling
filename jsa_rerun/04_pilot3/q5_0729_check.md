# E3 — 7/29 Q5 run 점검: stable placement, 세 시점 (READ-ONLY)

- 스크립트: `jsa_rerun/04_pilot3/q5_0729_check.py`. 출력: `jsa_rerun/04_pilot3/q5_0729_check.json`.
- 읽은 파일: `runs/20260729T*_q5_*/{schedule_snapshot.yaml, executor.log, metrics.csv, run_manifest.json}`, R08 run dir 의 같은 파일.
- 장치 실행 없음. 다른 파일 수정 없음. git 은 `git status` 만 사용.
- ε = 1.0. first violation = `v_score` > 1.0 인 첫 metrics 행.
- log 행 번호 = `grep -n` 기준 (`\r` 을 줄바꿈으로 보지 않음).

## 1. run 목록

- `runs/20260729T*_q5_*` glob: 20개.
- `common.main_runs()` 의 tag `q5` (stamp 20260729): 20개. glob 결과와 같은 목록.
- method 별 r0–r4: Static 5, Stop-restart 5, Adaptive 5, BoundGuard 5.
- `INVALID.md` 있는 dir: 없음.

## 2. stable placement (`combination_stable`)

출처:
- (a) `schedule_snapshot.yaml` 의 `combination_stable` 블록.
- (b) `executor.log` 의 `[Executor] Starting schedule: combination_stable` 행 ~ `[Executor] Starting schedule: combination_burst` 행 사이의 `[UnifiedViewer] Starting viewN with <model> on <DEV>` 행, `[bg-llm] start <model> on <dev> (pid N)` 행.
- 보조: `[bg-llm <model>/<dev>] loaded` 행. July log 는 stderr 블록 (앞) 과 stdout 블록 (뒤) 이 섞이지 않고 따로 있다. 그래서 행 순서로는 burst 전후를 정할 수 없다. 대신 바로 앞 glog 행 `model_impl.cc ... Model constructed (...Llama...)` 의 thread id 가 stable 의 `[bg-llm] start` pid 와 같은지로 연결했다.

| run | (a) snapshot | (b) log | log 근거 행 | bg `loaded` (행, ms, pid 연결) | 판정 |
|---|---|---|---|---|---|
| Static r0–r4 | `combination_stable` 블록 없음 | `Starting schedule: combination_stable` 행 없음 (첫 schedule = `combination_burst`, 55행) | — | — | 확인 못 함 (stable phase 없음. manifest `combo_durations` = `['combination_burst=100']`) |
| Stop-restart r0 | yolo11s→npu, resnet50→npu, mobilenet_v2→npu, llama1b(bg)→npu | 동일 | 57 stable, 58 bg start npu, 91–93 views NPU, 96 burst | 5행, 3955 ms, 일치 | 일치 |
| Stop-restart r1 | 동일 | 동일 | 69, 70, 103–105, 117 | 5행, 3795 ms, 일치 | 일치 |
| Stop-restart r2 | 동일 | 동일 | 56, 57, 90–92, 95 | 5행, 3557 ms, 일치 | 일치 |
| Stop-restart r3 | 동일 | 동일 | 56, 57, 90–92, 95 | 5행, 3582 ms, 일치 | 일치 |
| Stop-restart r4 | 동일 | 동일 | 56, 57, 90–92, 95 | 5행, 3683 ms, 일치 | 일치 |
| Adaptive r0 | 동일 | 동일 | 62, 63, 96–98, 101 | 5행, 3940 ms, 일치 | 일치 |
| Adaptive r1 | 동일 | 동일 | 63, 64, 97–99, 102 | 5행, 3572 ms, 일치 | 일치 |
| Adaptive r2 | 동일 | 동일 | 62, 63, 96–98, 101 | 5행, 3731 ms, 일치 | 일치 |
| Adaptive r3 | 동일 | 동일 | 62, 63, 96–98, 101 | 5행, 3543 ms, 일치 | 일치 |
| Adaptive r4 | 동일 | 동일 | 62, 63, 96–98, 101 | 5행, 6284 ms, 일치 | 일치 |
| BoundGuard r0 | 동일 | 동일 | 55, 56, 89–91, 94 | 5행, 4755 ms, 일치 | 일치 |
| BoundGuard r1 | 동일 | 동일 | 55, 56, 89–91, 94 | 5행, 3534 ms, 일치 | 일치 |
| BoundGuard r2 | 동일 | 동일 | 55, 56, 89–91, 94 | 5행, 3522 ms, 일치 | 일치 |
| BoundGuard r3 | 동일 | 동일 | 55, 56, 89–91, 94 | 5행, 3593 ms, 일치 | 일치 |
| BoundGuard r4 | 동일 | 동일 | 55, 56, 89–91, 94 | 5행, 3519 ms, 일치 | 일치 |
| **R08** (Dec, pilot 2) | yolo11s→npu, resnet50→npu, mobilenet_v2→npu, llama1b(bg)→npu | 동일 | 3 stable, 14 bg start npu (pid 328126), 52–54 views NPU, 73 burst | 11행, 1363 ms, glog 8행 tid 328126 일치 | 일치 |

- "동일" = 바로 위 행과 같은 내용 (모든 model → npu).
- 불일치 run: 없음. 확인 못 함: Static 5개.
- 참고: BoundGuard July log 의 stderr 블록에는 두 번째 `loaded` 행이 있다 (34행, `llama1b/cpu`). 이것은 stable 의 pid 와 연결되지 않는다. stdout 의 `[bg-llm] start llama1b on cpu` 는 116행 (`cand_2` 이후) 이다.
- 참고: R08 의 `[T] placement_check` 는 1개뿐이다 (159행, `at=end combo=cand_2 result=match ... bg=llama1b:cpu>cpu`). stable phase 의 placement_check 는 없다.

## 3. 세 시점

정의:
- first violation: `v_score` > 1.0 인 첫 metrics 행.
- load increase: `combination` = `combination_burst` 인 첫 metrics 행. July 기록은 1 s 해상도다. 이 행이 rate change 의 가장 이른 기록이다 (그 이전 시점은 1 s 안에서 알 수 없음).
- controller activation: July log 의 `[Executor] QoS-*` 행. July log 에는 timestamp 가 없다 (`[T]` 행 없음). 그래서 시각은 "확인 못 함". 참고로 해당 combo label 이 metrics 에 처음 나오는 행과 그 직전 행을 적는다. 이것은 log 행 시각이 아니다.
- 상대 시각 = 그 run 의 첫 metrics 행 기준 (초).

### 3.1 July (1 s 해상도) + R08

| run | 첫 metrics 행 | first violation (시각, 상대, v_score, label) | load increase (시각, 상대) | controller activation | 순서 |
|---|---|---|---|---|---|
| Static r0 | 14:38:25 (label burst) | 14:38:25, +0, 12.098648, burst | 14:38:25, +0 (첫 행이 이미 burst. 이전 행 없음) | 해당 log 행 없음 (`QoS-*` 0행, `combo_triggers` = []) | FV = LI (같은 행) |
| Static r1 | 14:40:12 | 14:40:12, +0, 13.378134, burst | 14:40:12, +0 (위와 같음) | 해당 행 없음 | FV = LI |
| Static r2 | 14:42:00 | 14:42:00, +0, 13.052290, burst | 14:42:00, +0 | 해당 행 없음 | FV = LI |
| Static r3 | 14:43:47 | 14:43:47, +0, 14.793273, burst | 14:43:47, +0 | 해당 행 없음 | FV = LI |
| Static r4 | 14:45:35 | 14:45:35, +0, 30.249684, burst | 14:45:35, +0 | 해당 행 없음 | FV = LI |
| Stop-restart r0 | 14:47:25 | 14:47:25, +0, 6.717029, stable | 14:47:35, +10 | 해당 행 없음 (`QoS-*` 0행, `combo_triggers` = []) | FV < LI |
| Stop-restart r1 | 14:49:15 | 14:49:15, +0, 13.437992, stable | 14:49:25, +10 | 해당 행 없음 | FV < LI |
| Stop-restart r2 | 14:51:02 | 14:51:02, +0, 6.815767, stable | 14:51:12, +10 | 해당 행 없음 | FV < LI |
| Stop-restart r3 | 14:52:51 | 14:52:51, +0, 12.672388, stable | 14:53:01, +10 | 해당 행 없음 | FV < LI |
| Stop-restart r4 | 14:54:38 | 14:54:38, +0, 12.798687, stable | 14:54:48, +10 | 해당 행 없음 | FV < LI |
| Adaptive r0 | 14:56:26 | 14:56:26, +0, 6.551321, stable | 14:56:36, +10 | 해당 행 없음 (`QoS-*` 0행, `combo_triggers` = []) | FV < LI |
| Adaptive r1 | 14:58:15 | 14:58:15, +0, 6.359953, stable | 14:58:25, +10 | 해당 행 없음 | FV < LI |
| Adaptive r2 | 15:00:04 | 15:00:04, +0, 12.690425, stable | 15:00:14, +10 | 해당 행 없음 | FV < LI |
| Adaptive r3 | 15:01:51 | 15:01:51, +0, 12.073317, stable | 15:02:01, +10 | 해당 행 없음 | FV < LI |
| Adaptive r4 | 15:03:41 | 15:03:41, +0, 12.756251, stable | 15:03:50, +9 | 해당 행 없음 | FV < LI |
| BoundGuard r0 | 15:05:29 | 15:05:29, +0, 13.559182, stable | 15:05:38, +9 | 확인 못 함 (timestamp 없음). 113행 advance(cand_1), 125행 active(cand_2). label: cand_1 첫 행 15:05:48 +19 (직전 15:05:47 +18 burst); cand_2 첫 행 15:05:56 +27 (직전 15:05:48 +19 cand_1) | FV < LI. CA: log 행 순서상 burst 행(94) 뒤 |
| BoundGuard r1 | 15:08:02 | 15:08:02, +0, 12.186108, stable | 15:08:11, +9 | 확인 못 함. 113/125행. label: cand_1 첫 행 15:08:21 +19 (직전 15:08:20 +18); cand_2 첫 행 15:08:29 +27 (직전 15:08:21 +19) | FV < LI. CA: burst 행(94) 뒤 |
| BoundGuard r2 | 15:10:34 | 15:10:34, +0, 6.208083, stable | 15:10:44, +10 | 확인 못 함. 113/125행. label: cand_1 행 0개; cand_2 첫 행 15:11:01 +27 (직전 15:10:53 +19 burst) | FV < LI. CA: burst 행(94) 뒤 |
| BoundGuard r3 | 15:13:07 | 15:13:07, +0, 6.632037, stable | 15:13:17, +10 | 확인 못 함. 113/125행. label: cand_1 행 0개; cand_2 첫 행 15:13:34 +27 (직전 15:13:26 +19 burst) | FV < LI. CA: burst 행(94) 뒤 |
| BoundGuard r4 | 15:15:39 | 15:15:39, +0, 13.590919, stable | 15:15:49, +10 | 확인 못 함. 113/125행. label: cand_1 첫 행 15:15:59 +20 (직전 15:15:58 +19); cand_2 첫 행 15:16:07 +28 (직전 15:15:59 +20) | FV < LI. CA: burst 행(94) 뒤 |
| **R08** `[T]` | 12:04:26 (epoch 1796699066.853) | `first_violation` 1796699066.853, +0.000, v=6.5233 (v_noreset=12.9190), stable (69행) | `rate_change combo=combination_burst` 1796699076.164, +9.311 (81행) | `controller_active combo=cand_1 policy=validate` 1796699086.159, +19.306 (107행) | FV < LI < CA |
| **R08** metrics 기준 (July 와 같은 정의) | 12:04:26 | 12:04:26, +0.000, 6.523335, stable | 첫 burst 행 12:04:36 (epoch 1796699076.853), +10.000 | (위 `[T]` 참조) | FV < LI |

- 약어: FV = first violation, LI = load increase, CA = controller activation.
- 모든 July run 에서 first violation 은 첫 metrics 행이다 (+0).
- July BoundGuard 의 `QoS-*` 행 (5개 run 공통 행 번호):
  - 113: `[Executor] QoS-triggered advance: combo=cand_1 placement identical to the current (violating) placement; no transition to validate, auto-advancing`
  - 125: `[Executor] QoS-trigger active: combo=cand_2 policy=validate eps=1.0 T_v=3.0s`
  - 126: `QoS-validate combo=cand_2 ...`, 127: `QoS-trigger: combo=cand_2 validated ...`
- R08 은 `controller_active` 를 cand_1 에서 남긴다 (107행). 바로 뒤 `[T] skip combo=cand_1 reason=identical_placement` (108행), 109행 `QoS-triggered advance: combo=cand_1 ...`. 142행 `QoS-trigger active: combo=cand_2` 에 대응하는 `[T]` 는 141행 `validate_start combo=cand_2 T_v=3.0` (1796699091.600, +24.747).
- Stop-restart 의 phase 전환 행은 `[Executor] Mode 0: same placement ...; applying infps in-place (no restart)` 이다. Adaptive 는 `[AdaptiveDeploy] ... keeping worker` 이다. 둘 다 `QoS-*` 행은 아니다.

### 3.2 R08 apply 이벤트 (`[T]`, scope=combo)

| 행 | event | combo | epoch | 상대 (s) |
|---|---|---|---|---|
| 4 | apply_start | combination_stable | 1796699057.424 | −9.429 |
| 58 | apply_done | combination_stable | 1796699060.973 | −5.880 |
| 74 | apply_start | combination_burst | 1796699076.159 | +9.306 |
| 87 | apply_done | combination_burst | 1796699076.164 | +9.311 |
| 93 | apply_start | cand_1 | 1796699086.153 | +19.300 |
| 106 | apply_done | cand_1 | 1796699086.159 | +19.306 |
| 111 | apply_start | cand_2 | 1796699086.461 | +19.608 |
| 140 | apply_done | cand_2 | 1796699091.600 | +24.747 |
| 159 | placement_check (at=end, cand_2, result=match) | cand_2 | 1796699196.853 | +130.000 |

- R08 metrics label 구간: combination_stable 10행 (12:04:26~), combination_burst 10행 (12:04:36~), cand_2 105행 (12:04:51~, epoch 1796699091.602). cand_1 label 행은 없다.

## 4. 확인 못 함 목록

- Static r0–r4 stable placement: snapshot 과 log 모두에 stable phase 가 없다.
- Static r0–r4 load increase: 첫 행부터 burst 다. 같은 run 안에서 rate change 기록은 없다.
- July controller activation 시각 (BoundGuard r0–r4): log 행에 timestamp 가 없다. metrics label 경계만 참고로 적었다.
- July Static / Stop-restart / Adaptive controller activation: `QoS-*` 행이 없다.
