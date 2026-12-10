# E6-3. 7월 trace에서 run 판정을 복원할 수 있는가

작성 2026-12-08. 읽기 전용 점검이다.
- Archive: `/home/msyu/trace_backup/full_collection_540_traces.tar.zst`. sha256 `55ad703e0ccb8b1957d72577e546a956618222511aa06223578399b7081a06a4`, 1,084,578,541 B. 점검 전후 sha256이 같다.
- Archive 목록: 1,141줄 (directory 1 + file 1,140: `gpu_combination_*` 540, `npu_combination_*` 540, `gpu_anchor_*` 30, `npu_anchor_*` 30). 모두 `traces/*.jsonl` 이다. `metrics.csv` 나 다른 형식의 file은 없다.
- 푼 file: `gpu_combination_162`, `gpu_combination_401`, `npu_combination_388` 3개뿐이다. `scratch_e63/` 에 풀었고 끝난 뒤 지웠다.
- Script: `04_pilot3/trace_verdict_check.py` (출력은 stdout JSON, file을 쓰지 않는다).
- 두 repo의 tracked file은 바꾸지 않았다. Repo B는 `git show` 로만 읽었다.

## 1. 근거 자료

### 7월 trace의 field
- 3개 file의 `kind`: `inference` 와 `model_load` 뿐이다 (162: 25,214 / 3, 401: 21,430 / 8, 388: 9,107 / 8).
- `inference` 의 key: `device, inference_time_ms, kind, model, n_boxes, n_out, pipeline, postprocess_time_ms, preprocess_time_ms, run_id, t_wall, timestamp, tokens_per_s, view, wait_to_preprocess_ms`.
- Drop, queue-full, 도착, 1 s 행에 해당하는 key는 없다 (script의 `drop_fields_in_trace` = 3창 모두 빈 목록).

### 7월 code (repo B, runtime은 `69dffc4` 기준. 03 점검에서 수집 중 runtime 변경 없음)
- `timing_utils.log_inference`: 완료한 request 1건마다 1줄을 쓴다. `t_wall = time.time()` (worker 쪽, 기록 시점).
- `model_processors.run_detection_process`: `wait_ms = time.time() − enq_ts` (dequeue 시점), `infer_ms = t_post − t_inf`. Trace 기록 뒤 `output_queue.put_nowait(...)`. `queue.Full` 이면 `pass` (센 값 없음). Classification worker도 같다 (434행).
- `view_handlers.VideoFeeder`: queue-full이면 `drop_counts[view] += 1`. 이 값은 memory에만 있다. Warm-up에 0으로 reset된다. 창 합계로 `performance_*.json` 에만 들어간다.
- `view_handlers.ResnetImageFeeder`: queue-full이면 `pass`. 세지 않는다.
- `unified_viewer.py`, `view_handlers.py`, `schedule_executor_main.py` (`69dffc4`, `c3d9a43`): `metrics_csv`, `v_score` 문자열이 없다. 1 s 행을 쓰는 code가 없다.
- `scripts/collect_run.py` (`332a1a5`, HEAD와 같음): env는 `RECORD_TIME=1, RESULT_TIME_FILE=<trace>, WARMUP_SECONDS=20, DISABLE_VISUALIZATION=1` 등이다. Metrics CSV 경로를 주지 않는다. Run마다 `results/performance_*.json` 을 지운다 (58–59행).
- 수집 결과 jsonl (`collect_gpu_results.jsonl`) 의 model별 값은 `(device, fps, 완료 수)` 뿐이다. Drop 수가 없다.
- 7월 schedule (`collect_cpu_{gpu,npu}.yaml`) 에 `slo_ms` 가 없다 (`grep -c slo_ms` = 0, 0). 7월 deadline은 `1000/infps × DEADLINE_FACTOR(3.0)` 이다 (`model_registry.py`).

### 새 판정의 식 (repo A `jsa_impl` `23c2e31`)
- e2e = `infer_time + wait_ms` (`view_handlers.py` 422, 486행). `infer_ms = t_post − t_inf`, `wait_ms = time.time() − enq_ts` (`model_processors.py` 299, 317행). 7월 trace의 `inference_time_ms + wait_to_preprocess_ms` 와 정의가 같다.
- e2e의 시각: display thread가 결과를 꺼낸 때의 `time.monotonic()` (`record_latency`, 306행). 7월 trace의 시각은 worker의 `time.time()` 이다. 그 사이 (output queue 통과) 는 기록이 없다.
- ℓ_i = 마지막 Δ = 0.2 s 완료의 e2e 평균 (`_ELL_DELTA`). L_SLO = `slo_ms`, 없으면 `1000/infps`. v = 값이 있는 view의 `max(0, ℓ/L − 1)` 평균. V = 마지막 T = 3 s tick의 v 평균 (`_V_T_WINDOW = 3.0`). `v_score_noreset` 은 같은 식에 reset 없는 `ACCT.lat` 을 쓴다.
- Metrics 행의 view 열은 `view1`–`view4` 뿐이다 (`unified_viewer.py` 2088–2091행). 7월 창에는 view가 5–8개인 창이 있다 (예: `gpu_combination_401` 은 view1–view8).
- `arrived_cum` 은 feeder가 만든 frame 수다. Queue에 들어간 것과 거절된 것을 모두 센다 (instruction 3.3).

## 2. 요소별 답

| 요소 | 답 | 근거 |
|---|---|---|
| 평가용 V | **일부만** | 조건 3개. (1) 1 s tick이 기록되지 않았다. Tick 시각을 가정해야 한다. (2) `slo_ms` 가 7월 schedule에 없다. L_SLO를 code fallback `1000/infps` 로 둬야 한다. (3) e2e의 시각이 worker `t_wall` 이다. 새 code의 시각 (display dequeue) 과의 차이는 기록이 없다. e2e 값 자체 (`inference_time_ms + wait_to_preprocess_ms`) 와 reset 없음은 맞는다. Trace는 reset되지 않는다 |
| 멈춘 view | **일부만** | 완료 수는 `t_wall` 로 센다. 도착 수는 완료한 request만 `t_wall − (pre+inf+post+wait)/1000` 로 복원된다. Queue-full로 거절된 frame, 끝까지 완료되지 않은 frame은 기록이 없다. 조건: "완료 > 0" 인 tick과 "복원 도착 > 0, 완료 = 0" 인 tick만 정해진다. "복원 도착 = 0, 완료 = 0" 인 tick은 정할 수 없다. Trace는 R + 200.354 ~ 201.067 s에 끝난다 (3창). 관측 끝 직전 도착이 뒤에 완료된 기록은 1 s 안팎만 있다 |
| 기록 충분성 | **불가** | 7월 run은 1 s 행 (`metrics.csv`) 을 쓰지 않았다. 쓰는 code도 없다. Archive에도 없다. 판정에 필요한 열 (`v_score_noreset`, `arrived_cum`, `done_cum`, `qfull_cum`, `policy_cum`, `xfer_lost_cum`) 이 없다. Trace의 event 간격은 행의 공백과 같은 것이 아니다 (값은 3절에 참고로 적는다) |
| 무손실 표시 | **불가** | Trace에 drop field가 없다. Video feeder의 `drop_counts` 는 창 합계로 `performance_*.json` 에만 들어갔고 그 file은 지워졌다. 시각별 값은 없다. Classification feeder와 output queue의 queue-full은 세지 않았다. `policy_cum`, `xfer_lost_cum` 에 해당하는 counter는 7월 code에 없다 |

**7월 창의 판정: 판정 불가.** 앞의 세 요소 중 "평가용 V" 와 "멈춘 view" 가 일부만, "기록 충분성" 이 불가다.

## 3. 창 3개의 계산 (`trace_verdict_check.py`)

공통 가정
- 관측 끝 t_end = R + 200 s. R = `run_id` (초 단위) + 0.5 s. ±0.5 s 불확실하다 (03 점검과 같은 규칙).
- 마지막 10 s = [t_end − 10, t_end]. Tick은 t_end − 9, …, t_end (1 s 간격, phase 0) 로 가정했다. V의 T창을 위해 t_end − 13부터 계산했다.
- Foreground = vision view (llama1b, qwen2_vl 제외). L_SLO = 1000/infps.
- 1 s 행의 수는 세 창 모두 0이다. 아래 "event" 는 trace의 완료 기록이다. 행이 아니다.
- V 값에 ε를 대어 판정하지 않았다.

### 3.1 gpu_combination_162 (run_id `20260718_181602`)
- Foreground: view2 resnet50 cpu 157.332, view3 yolo11s gpu 44.928. 생성 view: view1 llama1b gpu.
- 1 s 행: 0. 마지막 10 s의 event 1,264개, event 간 최대 간격 0.029 s. View별 event / 최대 간격: view2 851 / 0.033 s, view3 412 / 0.080 s.
- Drop 증가분: 기록 없음.

| t − t_end (s) | −9 | −8 | −7 | −6 | −5 | −4 | −3 | −2 | −1 | 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 복원 V | 10.3361 | 8.9636 | 8.5554 | 8.5379 | 8.7761 | 9.4449 | 9.7637 | 9.7177 | 8.2213 | 6.3695 |
| view2 도착/완료 (직전 3 s) | 251/252 | 252/251 | 261/262 | 269/268 | 260/260 | 234/232 | 228/228 | 232/232 | 253/259 | 269/275 |
| view3 도착/완료 | 125/125 | 125/126 | 125/125 | 123/123 | 124/124 | 123/123 | 124/123 | 122/122 | 123/123 | 123/123 |

- Tick phase를 0.25 / 0.5 / 0.75 s 옮긴 V 범위: 6.6695–10.7712 / 8.4063–11.2029 / 7.7525–9.6557 (phase 0: 6.3695–10.3361).
- "복원 도착 = 0, 완료 = 0" tick: 없음.

### 3.2 gpu_combination_401 (run_id `20260717_093351`)
- Foreground: view3 mobilenet_v2 cpu 1628.664, view4 resnet50 gpu 314.664, view5 yolo11s gpu 89.856, view6 yolo11m cpu 36.212, view7 yolo11l cpu 27.936, view8 yolo11x cpu 14.13. 생성 view: view1 llama1b gpu, view2 qwen2_vl gpu.
- View가 8개다. 새 code의 metrics 행은 view1–view4 열만 있다.
- 1 s 행: 0. 마지막 10 s의 event 998개, 최대 간격 0.048 s. View별: view3 304 / 0.084, view4 459 / 0.187, view5 209 / 0.082, view6 9 / 1.199, view7 7 / 1.55, view8 5 / 2.492 s.
- Drop 증가분: 기록 없음.

| t − t_end (s) | −9 | −8 | −7 | −6 | −5 | −4 | −3 | −2 | −1 | 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 복원 V | 194.273 | 177.7054 | 182.9231 | 199.5878 | 193.1082 | 210.0759 | 192.2189 | 178.0015 | 190.7631 | 169.4754 |
| view3 도착/완료 | 93/91 | 92/93 | 92/92 | 91/91 | 89/88 | 86/87 | 89/89 | 93/94 | 94/93 | 93/93 |
| view4 | 150/150 | 148/148 | 144/144 | 138/137 | 131/131 | 135/133 | 135/133 | 146/140 | 143/139 | 139/134 |
| view5 | 63/62 | 61/61 | 60/59 | 60/60 | 61/62 | 62/62 | 63/63 | 66/65 | 66/66 | 63/66 |
| view6 | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/2 | 0/2 | 0/2 | 0/3 |
| view7 | 0/2 | 0/2 | 0/2 | 0/2 | 0/3 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| view8 | 0/1 | 0/1 | 0/2 | 0/1 | 0/2 | 0/1 | 0/1 | 0/1 | 0/1 | 0/2 |

- Phase 0.25 / 0.5 / 0.75 s의 V 범위: 215.6246–251.1645 / 203.6921–244.7748 / 198.4376–245.3678 (phase 0: 169.4754–210.0759).
- "복원 도착 = 0, 완료 = 0" tick: 없음.

### 3.3 npu_combination_388 (run_id `20260716_000807`)
- Foreground: view3 mobilenet_v2 cpu 1221.498, view4 resnet50 cpu 235.998, view5 yolo11s cpu 67.392, view6 yolo11m npu 27.159, view7 yolo11l cpu 20.952, view8 yolo11x cpu 10.598. 생성 view: view1 llama1b npu, view2 qwen2_vl npu.
- 1 s 행: 0. 마지막 10 s의 event 369개, 최대 간격 0.096 s. View별: view3 187 / 0.121, view4 37 / 0.356, view5 14 / 0.842, view6 119 / 0.367, view7 5 / 2.227, view8 4 / 3.505 s.
- Drop 증가분: 기록 없음.

| t − t_end (s) | −9 | −8 | −7 | −6 | −5 | −4 | −3 | −2 | −1 | 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 복원 V | 566.3924 | 516.6607 | 508.9072 | 539.4837 | 450.6319 | 511.121 | 526.1779 | 510.4146 | 485.5394 | 450.9947 |
| view3 도착/완료 | 55/54 | 53/53 | 55/54 | 57/58 | 56/56 | 53/53 | 50/50 | 53/52 | 58/59 | 59/63 |
| view4 | 9/9 | 9/9 | 10/10 | 10/10 | 11/11 | 10/10 | 10/11 | 11/11 | 8/12 | 5/13 |
| view5 | 4/4 | 4/4 | 4/4 | 3/4 | 1/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/5 |
| view6 | 47/46 | 37/37 | 31/31 | 32/35 | 37/37 | 38/38 | 37/34 | 32/32 | 33/34 | 36/40 |
| view7 | 0/1 | 0/2 | 0/2 | 0/2 | 0/1 | 0/1 | 0/1 | 0/2 | 0/1 | 0/2 |
| view8 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | **0/0** | 0/1 | 0/1 | 0/2 |

- Phase 0.25 / 0.5 / 0.75 s의 V 범위: 394.5293–477.0708 / 377.5097–502.8699 / 448.3888–498.9529 (phase 0: 450.6319–566.3924).
- "복원 도착 = 0, 완료 = 0" tick: t_end − 3 s의 view8 (yolo11x cpu). 이 tick은 멈춘 view 여부를 정할 수 없다.

## 4. 확인 못 함
- Worker `t_wall` 과 display dequeue 시각의 차이. 7월에 display 쪽 시각 기록이 없다.
- Queue-full로 거절된 frame 수와 그 시각. 7월 classification feeder와 output queue는 세지 않았다. Video feeder의 창 합계 file은 지워졌다.
- 관측 끝의 정확한 시각. `run_id` 가 초 단위로 잘려 ±0.5 s 불확실하다.
- 7월 view의 `slo_ms`. 7월 schedule에 없다.

비율은 계산하지 않았다. 다른 창은 풀지 않았다.
