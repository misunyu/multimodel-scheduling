# A2. gkf_* 학습 data 점검

작성 2026-12-08. 읽기 전용 점검이다. Data, label, model은 바꾸지 않았다.
mobilint 저장소 (이하 repo B) 에는 아무것도 쓰지 않았다. 점검 전후 `git status` 가 같다.

산출물 (모두 `jsa_rerun/03_predictor_check/`)
- `trace_scan.py` → `trace_scan.json`: 창 1,080개의 frame 단위 trace 요약.
- `audit_analysis.py` → `audit_results.json`: P0–P5 수치.
- `p6_compare.py` → `p6_results.json`: P6 비교.
- `llm_checkpoint_sha256.txt`: LLM checkpoint sha256.
- `scratch/b_69dffc4/`: 수집 당시 runtime code (`git archive 69dffc4`).
- `scratch/b_475a208/`: P6 재학습용 code와 입력 사본, 재학습 결과. 이 model은 비교에만 썼다.
- `scratch/refit_run.log`, `scratch/trace_listing.txt`.

---

## 결과 요약

### 판정표

| 항목 | 결함 유형 | 판정 | 근거 (절) |
|---|---|---|---|
| P1 | E1 이름이 다른 model이 같은 file | **구분됨** | 7개 ONNX, 7개 mxq, LLM checkpoint sha256이 모두 다르다. Trace의 load model = schedule model (5,904 view 전부). |
| P2 y1 | E2 latency 역수 | **일치** (재계산). 정의는 완료 수/창 | 30창 재계산 상대오차 최대 0.77%. |
| P2 y2 | E3 일부 instance만 셈 | **일치** (재계산). 정의는 모든 view의 평균 | 30창 재계산 절대오차 최대 0.00045. |
| P2 y3 | (E2 형태) | **일치** (재계산). 단 정의 주의 2건 (아래) | y3_valid 21창 상대오차 최대 0.049%. |
| P3 | E5 부하가 들어가지 않음 | **일부 미달 (목록)** | 580창 (gpu 324, npu 256) 에 feeder가 설정 rate를 못 넣은 view가 있다. 경합이 생긴 창은 있다. |
| P4 | E4 창이 짧음 | **일치** | 암시 창 길이와 180 s의 차이 최대 0.34 s (0.19%). |
| P5 | 출처/순서 | **수정 뒤에 수집함** (6개 수정 전부) | 수집 07-15 21:03 – 07-18 18:50. 학습 07-29. |
| P6 | 재현 | **같음** | 재학습 model file이 byte 단위로 같다. 점수 차 0, 순위 변화 0. |

### 전체 판정: **결함 있음**

결함이 걸리는 곳
1. **E5 (feeder 부족)**. 대상 label은 y1, y2. Feature `view.infps` 와 실제 도착 rate도 다르다.
   - 창 수: 580 / 1,080 (gpu 324 / 540, npu 256 / 540). Working set별 수는 P3 표에 있다. 15개 set 모두에 걸린다.
   - View 수: 1,038 (resnet50 315, mobilenet_v2 259, yolo11x 109, yolo11m 144, yolo11l 127, yolo11s 80, yolo11n 4).
   - mobilenet_v2는 설정 rate 814–2,443 req/s, 받은 rate는 최대 143 req/s다 (비 ≤ 0.176). resnet50은 설정 157–629 req/s, 최대 160 req/s다.
   - y2의 offered는 `infps × 창 길이` 이다. 그래서 도착하지 않은 request도 miss로 센다.
2. **y3 정의 (주의)**. 결함 표의 E1–E5와 정확히 같지는 않다. 사실만 적는다.
   - y3는 "창 안에서 완료한 token 수 / 창 길이" 가 아니다. 생성 1회의 decode 속도 `(n_out−1)/decode 시간` 을 view별로 평균하고 생성 view들에 대해 더한 값이다.
   - y3_valid 창 156개 (gpu 78, npu 78) 의 y3에 CPU에 놓인 llama1b의 token 속도가 섞여 있다. 비중 중앙값 3.7%, 최대 29.7%. Set: S5 24, base1–5 각 18, S8 18, S6 12, S7 12.

확인 못 함
- Feeder가 실제로 offered한 수 (drop 포함). Trace에는 처리된 request만 남는다. Queue가 밀린 view는 offered를 모른다.
- 수집 당시 working tree의 미commit 변경 여부. Runtime file은 07-14 23:57 (33676fe) 이후 commit이 없고, trace 수치는 그 code와 맞는다.
- BGR/RGB 수정의 data 상 효과. Timing에는 드러나지 않는다 (P5).

---

## P0. 자료 목록

### 학습 표
`train_groupkfold.py` 는 file 하나를 읽지 않는다. `analysis_common.load_dataset()` 이 아래 입력으로 표를 메모리에서 만든다.

| 입력 (repo B) | sha256 | bytes | mtime |
|---|---|---|---|
| `full_collection_540/cpu_gpu/performance_gpu_full540.json` | `813c9152…7e6a9d` | 666,231 | 2026-07-20 14:38:34 |
| `full_collection_540/cpu_npu/performance_npu_full540.json` | `0fbf775a…3e83d8` | 665,394 | 2026-07-20 14:38:34 |
| `schedules/collection/collect_cpu_gpu.yaml` (infps) | `db65e8ee…a92d57` | 280,752 | 2026-07-15 16:22:59 |
| `schedules/collection/collect_cpu_npu.yaml` (infps) | `bd6c9c2f…5001d6d` | 280,752 | 2026-07-15 16:22:59 |
| `performance_data/sample_profiling_data/sample_profiling_data.json` (static) | `7fec0eea…ba1d1b` | 4,335 | 2026-07-14 16:40:16 |
| `artifacts/deploy_cpu_gpu_features.json` (feature 순서) | `79e34d26…c5584` | 1,122 | 2026-07-18 18:54:56 |

- 행 수: platform마다 540. 열: feature 37 + target 3 (`y1_total_throughput_fps`, `y2_deadline_miss_rate`, `y3_total_tokens_per_s`) + meta 11 (`timestamp, combination, schedule_file, workload, rate_factor, models, devices, y3_valid, accel_set, has_gen, platform`).
- Feature 37개 목록은 `audit_results.json` 의 `P0.training_table` 에 있다.
- 위 file 6개는 repo B `paper.lock` 에 있고 `sha256sum -c paper.lock` 이 18개 전부 OK다.
- 전체 sha256은 `audit_results.json` 의 `P0.inputs` 에 있다.

### 창별 원자료
| 자료 | 위치 | 개수 | 내용 |
|---|---|---|---|
| 수집 요약 jsonl | `full_collection_540/cpu_{gpu,npu}/collect_*_results.jsonl` | 540 + 540 행 | 창별 y1/y2/y3, model별 (device, fps, 완료 수), window=180 |
| anchor jsonl | `collect_*_anchor.jsonl` | 30 + 30 행 | anchor 재측정 |
| **frame 단위 trace** | `/home/msyu/trace_backup/full_collection_540_traces.tar.zst` (sha256 `55ad703e…81a06a4`, 1,084,578,541 B) | 1,140 file (combination 540+540, anchor 30+30) | 추론 1건마다 t_wall, 전처리/추론/후처리 ms, queue 대기 ms, LLM token/s |
| 결과 file (`results/performance_*.json`, view별 miss 수) | 없음 | 0 | `collect_run.py` 가 run마다 지웠다 |
| 수집 진행 log | 없음 | 0 | stdout만 썼고 scratchpad는 없어졌다 (`REPRODUCE.md` §6) |

Trace는 `analysis/TRACE_BACKUP.md` 에 기록된 backup이다. 세션 scratchpad에 풀어서 읽고 (9.7 GB) 끝난 뒤 지웠다. 다시 만들려면 archive를 풀고 `trace_scan.py <traces dir>` 를 돌린다.

### 수집 code와 절차
- 수집 runner `scripts/collect_run.py`, 변환 `scripts/jsonl_to_windows.py`. 둘 다 2026-07-20 `332a1a5` 에서 처음 commit됐다 (scratchpad 사본).
- 절차 (`collect_run.py`, `PRE_COLLECTION_FINAL.md`, `FULL_COLLECTION_*_REPORT.md`):
  - 조합마다 process를 새로 띄운다. `schedule_executor_main.py --duration 180`, env `WARMUP_SECONDS=20`, `DISABLE_VISUALIZATION=1`, `RECORD_TIME=1`.
  - Set group 안에서 순서를 섞는다 (`random.seed(20260715)`). 20 run마다 anchor (전부-가속기 S3) 를 잰다.
  - 문서상 날짜: NPU 2026-07-15 ~ 07-17, GPU 2026-07-17 ~ 07-18. `PRE_COLLECTION_FINAL.md` 는 2026-07-15, code `33676fe` 기준.
- Trace의 run 시작 시각: NPU 2026-07-15 21:03:51 ~ 07-17 06:20:12, GPU 2026-07-17 09:33:51 ~ 07-18 18:50:44.

### model file 날짜
| family | 위치 | mtime | git |
|---|---|---|---|
| gkf_cpu_{gpu,npu}_* (full, fold, features, coverage) | repo B `xgboost_model/artifacts/` | 2026-07-29 18:29:36 – 18:30:03 | `475a208` 2026-07-29 18:31:17 |
| deploy_cpu_{gpu,npu}_* | repo A `xgboost_model/artifacts/{cpu_gpu,cpu_npu}/` | 2026-07-21 13:10:45 | `f02331b` 2026-07-20 18:06:18 |
| deploy (원본) | repo B | npu `c3d9a43` 2026-07-17, gpu `7234994` 2026-07-20 | repo B `140908b` (2026-10-12) 가 y1–y3와 coverage를 지웠다. features.json만 남았다 |

---

## P1. 모델 구분 (E1)

### 1. 수집 당시 code의 file 선택
- Code는 `scratch/b_69dffc4/` (runtime file은 07-14 `33676fe` 이후 수집 끝까지 변경 없음).
- CPU/GPU vision: `utils.resolve_onnx_path(name)` → `models/onnx/{name}.onnx`. `_canonical_name` 은 registry에 있는 이름을 그대로 둔다 (`33b6141` 수정).
- NPU vision: `build_vision_npu` → registry의 `mxq` 경로 `models/mobilint/{name}.mxq` 를 `local_path` 로 넘긴다.
- LLM/VLM: CPU와 GPU는 `gpu_hf`, NPU는 `npu_hf` 의 HF checkpoint를 쓴다 (`HF_HUB_OFFLINE=1`).

| model | CPU / GPU file | sha256 | NPU file | sha256 |
|---|---|---|---|---|
| yolo11n | onnx/yolo11n.onnx | `66b83b33b14886c38524eb68bddd9cffbda202570ff3fdd1517bbf7ce0eba32a` | mobilint/yolo11n.mxq | `707729723e6016d374dc03db75ad4fa76a48d978e479299095a7d1415600ed37` |
| yolo11s | onnx/yolo11s.onnx | `0ade08985464bc91946def918399dbd6ca61a6b7a4bd960b3a53187c85bc9723` | mobilint/yolo11s.mxq | `b2441f9da7ec7dd65100b9cd36475834f605f37b7c341f6d5ee5963aacb77cd8` |
| yolo11m | onnx/yolo11m.onnx | `5ff84f2c6aca5051639737c7c4a223a9a7d5d5f5cecf02078460940df8beb7be` | mobilint/yolo11m.mxq | `c6c50bb7160bb42343fa870f5b18c79faadb46f0aa4c678fd17e102fb4b466e6` |
| yolo11l | onnx/yolo11l.onnx | `1b3aefebdab562e6324c3470706311444d30af98448019493f9f8b1a87b1c33a` | mobilint/yolo11l.mxq | `4f3f1cf3e083bf682787b98e0b23e239677c56321b865850193d8032b8ab5abd` |
| yolo11x | onnx/yolo11x.onnx | `eddb2dce1e6920d62c50daa4d0902e30141802d6adc30326d1666e212fc46f49` | mobilint/yolo11x.mxq | `c8250b5137caca7ff2119183b8c5ae2e3c9df6e0fca857f1d7e65f244c1fc6aa` |
| resnet50 | onnx/resnet50.onnx | `1efe4c10e2fe07b437c09785e54e8b4bf963d0b4afc53dbe5cebbf6ba7f11b5e` | mobilint/resnet50.mxq | `3e303c8074ebbc0560eaab18c42d6a79a3d295deeb26529d808398dca4af92e0` |
| mobilenet_v2 | onnx/mobilenet_v2.onnx | `3032bd5d182050b0aaf7a6112a80ddff233048420b7bb8b93f1c81169262bf40` | mobilint/mobilenet_v2.mxq | `be9d4466bb7d032da27cce5c53657279a271cb38e136364ed5e7f48a57c5d83c` |
| llama1b | unsloth/Llama-3.2-1B-Instruct `model.safetensors` | `1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f` | mobilint/Llama-3.2-1B-Instruct (W8) `.mxq` | `5ab7a33957950dbd7bbaae05070ced50346bf4a16d2854f4c3fd7a33f1b279d2` |
| qwen2_vl | Qwen/Qwen2-VL-2B-Instruct shard 1 / 2 | `994ac2b0…cf47e1b9` / `92540d83…5ad7b833` | mobilint/Qwen2-VL-2B-Instruct text / vision `.mxq` | `92e1fcc9650646ad79e1c831f71dfd640555f31cbd8eeea25d403e530f974da5` / `85849f5681dc6c6487b9022d146e7fc1fe671b321af9f88e6fc5bd3dc1b04d2a` |

(ONNX/mxq는 `repo B models/`, LLM은 `~/.cache/huggingface/hub`. 전체 값은 `llm_checkpoint_sha256.txt`.)

- 이름이 다른 model이 같은 file을 쓰는 경우: **없다**. 14개 vision file의 sha256이 모두 다르다.
- 같은 이름이 device에 따라 같은 file을 쓰는 경우: llama1b CPU와 GPU (같은 safetensors), vision의 CPU와 GPU (같은 onnx). 이것은 E1이 아니다.
- qwen2_vl은 registry 제약으로 CPU에 놓인 창이 없다.
- 위 file의 mtime은 2026-07-08 ~ 07-14로 수집 시작 (07-15 21:03) 보다 앞이다. 수집 당시 file과 같은지는 hash 기록이 없어 **확인 못 함**.
- Trace 대조: 5,904개 view 모두 `model_load` 기록의 model이 schedule model과 같다. Device도 전부 같다.

### 2. 학습 표의 static feature (`sample_profiling_data.json`, 단위 ms)
| model | cpu_infer | gpu_infer | npu_infer | cpu_load | gpu_load | npu_load |
|---|---|---|---|---|---|---|
| yolo11n | 11.734 | 2.459 | 2.917 | 18.713 | 20.289 | 98.361 |
| yolo11s | 22.258 | 3.928 | 3.825 | 60.469 | 29.537 | 110.386 |
| yolo11m | 55.23 | 5.575 | 6.012 | 106.244 | 49.162 | 112.775 |
| yolo11l | 71.591 | 7.867 | 7.735 | 117.049 | 57.523 | 117.944 |
| yolo11x | 141.534 | 11.204 | 14.142 | 295.199 | 109.209 | 134.089 |
| resnet50 | 6.356 | 1.711 | 1.516 | 179.893 | 281.213 | 171.89 |
| mobilenet_v2 | 1.228 | 0.778 | 1.102 | 15.052 | 12.891 | 89.825 |
| llama1b (prefill) | 154.739 | 9.5 | 81.192 | 824.146 | 1033.189 | 1449.563 |
| qwen2_vl (prefill) | 12302.185 | 99.806 | 613.778 | 665.418 | 832.011 | 1674.867 |

- yolo11 n/s/m/l/x 값은 6개 열 모두 5개가 서로 다르다.
- 학습 표에서 (model, device) 마다 쓰인 static_infer 값은 각 1개다 (`audit_results.json` `P1.static_used_in_table`).
- 이 profile의 `git_commit` 필드는 `521e1d5` 이다. yolo 경로 수정 `33b6141` 은 3분 뒤 (16:43:45) commit됐다. 그 commit 설명은 이 profile이 수정된 경로로 다시 잰 값이라고 적는다. 값도 크기 순서로 다르다.

### 3. Trace의 model별 추론 시간 (창별 median의 median, ms)
| platform | device | yolo11n | yolo11s | yolo11m | yolo11l | yolo11x | resnet50 | mobilenet_v2 |
|---|---|---|---|---|---|---|---|---|
| gpu | cpu | 190.72 | 372.29 | 1017.46 | 1650.25 | 2867.39 | 116.59 | 17.42 |
| gpu | gpu | 11.43 | 11.13 | 19.12 | 23.94 | 32.30 | 2.07 | 1.23 |
| npu | cpu | 180.96 | 373.83 | 1013.07 | 1637.43 | 2770.91 | 115.44 | 16.97 |
| npu | npu | 5.48 | 6.01 | 9.33 | 11.51 | 18.73 | 3.14 | 3.19 |

- 경합 아래의 값이다. 모든 칸이 서로 다르다. gpu의 yolo11n (11.43) 과 yolo11s (11.13) 는 크기 순서가 뒤집혀 있다. 값 차이는 0.30 ms다.

**판정: 구분됨.**

---

## P2. Label 정의 (E2, E3)

### 식 (수집 code `scratch/b_69dffc4`, 학습 code repo B HEAD = 07-29 학습 때와 같은 file)
- **view throughput**: `avg_fps = infer_count / (마지막 완료 시각 − 창 시작)` (`view_handlers.update_stats`). 완료 수 기반이다. latency 역수가 아니다. 역수 식은 `33676fe` 에서 바뀌었다.
- **y1 (학습)**: vision view들의 `throughput_fps` 합 (`featurize_window`). LLM/VLM의 생성/s는 뺀다. 그래서 jsonl `y1` 과 학습 y1의 차이가 0–0.86이다 (LLM/VLM fps 몫).
- **y2**: view마다 `offered = max(round(infps × 실측 창), 완료 수)`, `on_time = 완료 − 지연 완료` (지연 = e2e latency > `1000/infps × 3`), `miss = offered − on_time`. 창 값은 **모든 scheduled view** 의 miss rate 평균, 상한 1. Feeder의 drop counter는 쓰지 않는다. 그래서 drop counter가 없는 classification feeder도 같은 식으로 센다.
- **y3**: 생성 1회마다 `tokens_per_s = (n_out − 1) / decode 초` (prefill 제외). View별로 생성 평균을 내고 모든 생성 view에 대해 더한다 (`unified_viewer` `total_tokens_per_s`). CPU에 놓인 생성 view도 더한다. 창 안 완료 token 수 / 창 길이가 아니다.
- **y3가 생성 model이 없는 창**: runtime 값이 0이다. 학습은 `y3_valid` (LLM/VLM이 가속기에 있음) 가 거짓인 168행/platform을 y3 학습에서 뺀다. 이 168행은 표에서 모두 0이다.
- **y3_valid인 창**: `jsonl_to_windows.py` 가 창 합계 y3를 가속기 생성 view 하나에 붙인다. 학습 표 y3 = jsonl y3 (y3_valid 행 차이 0).
- **정규화** (학습 시): group `(models, workload, rate)`. y1, y3는 group 최대로 나눈다. y2는 group 안 min-max.

### 재계산 (trace 기반)
- 표본: platform × working set 30층에서 1개씩, `RandomState(20261208)`.
- 창 경계: `run_id` (초 단위로 자름) + 0.5 s + 20 s 부터 180 s. `run_id` 절단 때문에 ±0.5 s 불확실하다. 0.25 s 간격으로 옮긴 값도 같이 계산했다.
- 일치 기준 (미리 정함): y1 상대오차 ≤ 1%, y2 절대오차 ≤ 0.005, y3 상대오차 ≤ 1% (y3_valid 행).

| label | 30창 오차 최대 (기준 경계) | 30창 오차 최대 (가장 가까운 경계) | 1,080창 최대 (기준 / 가까운 경계) |
|---|---|---|---|
| y1 상대 | 0.0077 | 0.0020 | 0.0084 / 0.0049 |
| y2 절대 | 0.00045 | 0.00017 | 0.0111 / 0.0051 |
| y3 상대 (valid 21 / 744창) | 0.00049 | 0.00049 | 0.0591 / 0.0231 |

- 창별 값은 `audit_results.json` `P2.sample` 에 있다. 예: gpu combination_162 (S3, 1×) 표 y1/y2/y3 = 127.86 / 0.3993 / 51.30, 재계산 127.85 / 0.3994 / 51.30.
- 표 y2와 jsonl y2의 차이 0, 표 y1과 jsonl vision fps 합의 차이 0.
- 1,080창 전체의 y2와 y3 최대 오차는 1% 기준을 넘는 창이 있다. 판정은 지정된 30창으로 했다.

### y3 정의에 관한 관찰
- y3_valid 창 744개 중 156개 (gpu 78, npu 78) 는 CPU llama1b가 창 안에서 생성을 1회 이상 마쳤다. 그 속도가 y3에 들어 있다. y3 중 비중: 중앙값 3.69%, p95 21.4%, 최대 29.7%.
- y3는 생성당 decode 속도의 평균이다. 생성 횟수가 줄어도 값이 그대로일 수 있다. 이 점이 결함인지는 판정하지 않는다.

**판정: y1 일치, y2 일치, y3 일치.** (정의 관찰 2건은 위와 같다.)

---

## P3. 부하가 실제로 들어갔는가 (E5)

### 방법
- 도착 시각 = 완료 시각 − (전처리+추론+후처리) − queue 대기. Trace에서 처리된 request만 복원된다. Queue가 가득 차 버린 request는 기록이 없다.
- 그래서 view를 셋으로 나눴다.
  - `arrived`: 도착/설정 ≥ 0.95.
  - `feeder 부족`: 비 < 0.95 이고 queue 대기 중앙값이 평균 도착 간격보다 짧다. Queue가 보통 비어 있었다는 뜻이다. 이때 받은 수 ≈ offered다.
  - `consumer 밀림`: 비 < 0.95 이고 queue가 밀렸다. 실제 offered는 **확인 못 함**.
  - LLM/VLM은 closed loop다 (생성이 끝난 뒤 `1/infps` 를 기다린다). 따로 뺐다 (각 platform 732 view).

### 결과
| platform | arrived | feeder 부족 | consumer 밀림 | gen closed loop |
|---|---|---|---|---|
| gpu | 51 | 606 | 1,563 | 732 |
| npu | 38 | 432 | 1,750 | 732 |

- 창 단위 (vision view의 받은 수 합 / 설정 rate × 180 s): 1,080창 전부 0.95 미만이다. 중앙값 0.091, 최대 0.720. 이 값에는 consumer 밀림 view가 섞여 있다.
- **feeder 부족 view가 1개 이상인 창: 580** (gpu 324, npu 256). 목록은 `audit_results.json` `P3.views_short_consumer_idle.list` (view 1,038개, 창과 model, 비, 대기 포함).

| set | base1 | base2 | base3 | base4 | base5 | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | S10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 전체 창/platform | 24 | 24 | 24 | 24 | 24 | 12 | 24 | 24 | 12 | 48 | 48 | 60 | 72 | 48 | 72 |
| gpu 해당 창 | 9 | 10 | 13 | 12 | 10 | 3 | 19 | 11 | 5 | 33 | 31 | 42 | 47 | 31 | 48 |
| npu 해당 창 | 10 | 10 | 11 | 9 | 9 | 6 | 18 | 10 | 6 | 26 | 18 | 19 | 27 | 31 | 46 |

- Classification view의 받은 rate (모든 창 중 최대 / 설정):

| model | rate factor | 설정 req/s | gpu 최대 비 | npu 최대 비 |
|---|---|---|---|---|
| mobilenet_v2 | 1 / 1.5 / 2 / 3 | 814.3 / 1221.5 / 1628.7 / 2443.0 | 0.174 / 0.111 / 0.084 / 0.055 | 0.176 / 0.108 / 0.085 / 0.056 |
| resnet50 | 1 / 1.5 / 2 / 3 / 4 | 157.3 / 236.0 / 314.7 / 472.0 / 629.3 | 0.757 / 0.572 / 0.507 / 0.337 / 0.238 | 0.758 / 0.561 / 0.508 / 0.339 / 0.254 |

  - 받은 rate의 최댓값은 두 model 모두 약 143–160 req/s에 멈춘다. Classification feeder (`ResnetImageFeeder`) 는 request마다 `cv2.imread` 를 하고 매 loop 5 ms를 잔다 (code 사실).
  - 가속기에 놓인 resnet50의 queue 대기 중앙값은 gpu 6.9 ms, npu 6.4 ms (1×) 다. Worker가 놀면서 request를 기다렸다.
- 가속기 yolo view 1×의 도착 비 중앙값: gpu yolo11s 0.879, l 0.917, m 0.909, x 0.946. Video feeder는 2 ms tick마다 `now − last ≥ interval` 을 보고 `last = now` 로 둔다 (code 사실).
- 결과적으로 y2 offered에는 도착하지 않은 request가 들어간다. 예: mobilenet_v2 view의 miss rate는 배치와 무관하게 0.82 이상이다 (도착 비 ≤ 0.176).

### y2 > 0
| platform | 창 | y2 > 0 | y2 ≥ 0.95 | 최소 | 최대 |
|---|---|---|---|---|---|
| gpu | 540 | 540 | 183 | 0.1522 | 1.0 |
| npu | 540 | 540 | 245 | 0.2872 | 1.0 |

### 전부-가속기 배치
- 기준 = min(설정 infps, 1000 / static 추론 ms). Static은 단독 forward 시간이다.
- gpu: 45창, vision view 147. 기준의 0.95 미만 120 view, 45창 전부. Queue가 밀린 view 37 (20창).
- npu: 45창, vision view 147. 0.95 미만 131 view, 45창 전부. Queue가 밀린 view 52 (28창).
- 0.95 미만에는 feeder 부족이 섞여 있다. Queue가 밀린 view는 가속기 쪽 처리가 도착을 못 따라간 경우다.
- **경합이 생긴 창은 있다** (CPU view의 밀림 다수, 전부-가속기 창 중 gpu 20, npu 28).

**판정: 일부 미달 (목록: 580창).**

---

## P4. 측정 창의 길이 (E4)

### Warm-up 방식 (code)
- Executor가 `duration 180 + WARMUP 20 = 200 s` 를 돌린다.
- 20 s 시점 QTimer가 handler 통계와 feeder counter를 0으로 만든다. 창 시작 시각을 찍는다.
- 200 s 시점 `stop_execution` 이 창 끝을 고정한다. y2는 이 실측 창을 쓴다.
- 저장되는 `window_sec` 는 설정값 (200 − 20 = 180) 이다. 실측값은 저장되지 않는다. jsonl의 window 값은 1,080개 모두 180.0이다.

### 대조
- 암시 창 = 완료 수 / fps (창별 완료 수가 가장 많은 vision view). fps가 소수 둘째 자리로 반올림돼 있다.
  - |암시 창 − 180|: 최대 0.339 s, p99 0.158 s, 중앙값 0.020 s. 부호 범위 −0.076 ~ +0.339 s.
  - 5% (9 s) 를 넘는 창: 0.
- Trace: 첫 기록 = run 시작 + 0.34 ~ 2.11 s. 마지막 기록 = run 시작 + 199.35 ~ 207.93 s.
- Trace의 [시작+20.5, 시작+200.5] 완료 수 / jsonl 완료 수 (완료 ≥ 500인 3,407 view): −0.99% ~ +1.29%, 중앙값 −0.07%.
- View 단위: vision view는 모두 암시 창 ≥ 171 s다. 171 s 미만은 llama1b view 10개 (CPU 9, NPU 1) 뿐이다. llama1b fps는 학습 y1에 들어가지 않는다.

**판정: 일치.**

---

## P5. 출처와 순서

### 수정 commit (repo B)
| 수정 | commit | 날짜 | 수집보다 뒤인가 | 수집 data에서 본 것 |
|---|---|---|---|---|
| YOLO 모델 경로 (`_canonical_name`) | `33b6141` | 2026-07-14 16:43 | 수집이 뒤 | trace 추론 시간이 크기마다 다르다 (P1.3) |
| BGR→RGB (NPU 입력) | `521e1d5` | 2026-07-14 16:27 | 수집이 뒤 | timing에 안 드러남. **data로는 확인 못 함** |
| NPU detection 후처리 통일 | `a3b13ea` | 2026-07-14 23:45 | 수집이 뒤 | npu yolo 후처리 중앙값 18.7 ms (창별 중앙값의 중앙값, 최대 51.2). 수정 전 243 ms |
| throughput 식 (완료 수/창), warm-up 20 s | `33676fe` | 2026-07-14 23:57 | 수집이 뒤 | P2, P4 재계산이 맞다 |
| y3 점수에서 생성 없는 set 제외 / y3 조합별 mask | `33676fe` / `f9fbaf8` | 07-14 23:57 / 07-15 16:25 | 수집이 뒤 / 학습 쪽 (07-29 학습에 반영) | 표의 y3_valid 372행/platform |
| 정규화 group에 `models` 추가 / y2 min-max | `69dffc4` / `d1daa69` | 07-15 20:55 / 07-20 17:09 | 학습 쪽. 07-29 학습에 반영 | normalization group 45/platform |

- Repo A에는 이 6개에 해당하는 수집/학습 수정이 없다 (repo A는 model을 쓰기만 한다).

### 수집 기간과 code
- NPU 540창: 2026-07-15 21:03:51 ~ 2026-07-17 06:20:12 (run 시작 시각).
- GPU 540창: 2026-07-17 09:33:51 ~ 2026-07-18 18:50:44.
- Runtime file (`unified_viewer.py, view_handlers.py, model_processors.py, model_registry.py, utils.py, runtime/`) 의 마지막 commit은 수집 전 `33676fe` 이고 수집 중 commit이 없다. 수집 시작 때 HEAD는 `69dffc4`, GPU 수집 때 HEAD는 `c3d9a43` 이다 (둘 다 runtime 변경 없음).
- Working tree의 미commit 상태는 **확인 못 함**.

### 학습 표
| 항목 | gpu | npu |
|---|---|---|
| 읽는 file | `performance_gpu_full540.json` | `performance_npu_full540.json` |
| 행 | 540 | 540 |
| CV group `(models, rate_factor)` | 45 | 45 |
| group 크기 분포 (행수: group수) | 4:6, 8:21, 16:9, 20:3, 24:6 | 같음 |
| 정규화 group `(models, workload, rate)` | 45 | 45 |
| working set | 15 | 15 |
| 중복 combination 이름 | 0 | 0 |
| 중복 feature 행 | 0 | 0 |
| rate_factor 행 수 (1/1.5/2/3/4) | 176/84/180/96/4 | 같음 |
| rate feature 9개 중 0인 행 | 0 (9개 모두) | 0 |
| `views.sum.view.infps` 범위 | 164.75 ~ 3359.76 | 같음 |
| y3_valid 행 | 372 | 372 |
| coverage file = 표에서 계산한 값 | 같음 (6개 key 전부) | 같음 |

- 540창의 jsonl, windows, trace는 combination 이름이 1:1로 맞는다. Trace 누락 0.
- Trace 577개에는 측정 run 뒤 1초 안팎의 두 번째 run_id 기록이 붙어 있다 (25,700 event). 다음 run이 시작된 뒤 `collect_run.py` 가 죽인 것으로 보인다. 측정에는 첫 run_id만 썼다.

**판정: 수정 뒤에 수집함.** (BGR/RGB 효과의 data 확인과 working tree 상태는 확인 못 함.)

---

## P6. 재현

### 방법
- `git archive 475a208` (gkf를 만든 commit) 로 `train_groupkfold.py`, `analysis_common.py`, suite, registry, 입력 data를 `scratch/b_475a208/` 에 풀었다.
- 입력 file은 repo B 현재 file과 byte가 같다. `analysis_common.py` 는 `ROOT` 한 줄만 scratch로 바꿨다 (diff 1줄).
- `main()` 을 그대로 돌렸다. Hyperparameter와 seed는 script 값 (grid 4개, seed 42, 300 round). `OMP_NUM_THREADS=4` 로 thread만 제한했다.
- provenance의 git_commit은 scratch가 repo A 안에 있어 repo A HEAD가 찍혔다. 비교에는 영향 없다.

### 결과
- 재학습 file 28개 (full 6, fold 18, features 2, coverage 2) 의 sha256이 repo B gkf file과 **모두 같다**.
- `groupkfold_{gpu,npu}_metrics.json` (provenance 제외) 과 `_oof.csv` 도 같다.
- 학습 행 1,080개: y1/y2/y3/점수 차 최대 0.0. Group 90개 중 순위 변화 0.
- Ranking 입력 88개 (`01_rankings_gkf/out/`): 점수 차 최대 0.0. 순위가 달라진 ranking 0.
  - gkf ranking 44개는 다시 계산한 gkf 점수가 저장값과 같다 (44/44).
  - `predictions.csv` hash는 실행 전후 같다.
- xgboost version: model file 기록 `[3, 2, 0]` (12개 전부), 현재 runtime `3.2.0` (repo A `.venv`).

**판정: 같음.**

재학습 model은 이 비교 밖에서 쓰지 않았다. Ranking과 schedule은 다시 만들지 않았다.
