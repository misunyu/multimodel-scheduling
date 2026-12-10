# 1단계: 장비 없이 하는 확인 (v3.1)

작성 2026-12-07. GPU, NPU 측정은 하지 않았다. Code도 고치지 않았다.
줄 번호는 HEAD `12b77b4` 기준이다.
"7/29 rerun" 은 `docs/main_rerun_report.md` 의 155 run이다 (`common.main_runs()`, 7/28–29, `INVALID.md` 제외).

| 항목 | Script | 원자료 |
|---|---|---|
| 1-1 | `check_1_1.py` | `check_1_1.json` |
| 1-2 | `check_1_2.py` | `check_1_2.json`, `rankings_1_2/` |
| 1-3 | `check_1_3.py` | `check_1_3.json` |
| 1-4 | `check_1_4.py`, `check_1_4b.py` | `check_1_4.json`, `check_1_4b.json` |
| 1-5 | 이 문서 5절의 명령 | `runs/*/executor.log` |
| 1-6, 1-7 | `check_1_6_7.py` | `check_1_6_7.json` |
| 1-8 | `check_1_8.py` | `check_1_8.json` |

## 1-1. 조건 중복

**Schedule 본문** (`#` 줄을 뺀 YAML) 을 diff로 대조했다.

| A | B | 본문 |
|---|---|---|
| `q4b_control_cpu-gpu` | `q13_persistence_gpu_cpu-gpu` | 같다 |
| `q4b_control_cpu-gpu_failure_only` | `q13_persistence_gpu_cpu-gpu_failure_only` | 같다 |
| `q4b_control_cpu-gpu_reapply_top1` | `q13_persistence_gpu_cpu-gpu_reapply_top1` | 같다 |
| `q6_ablation_cpu-gpu` | `q3_misprediction_cpu-gpu` | 같다 |
| `q6_ablation_cpu-gpu_failure_only` | `q3_misprediction_cpu-gpu_failure_only` | 같다 |
| `q6_ablation_cpu-gpu_reapply_top1` | `q3_misprediction_cpu-gpu_reapply_top1` | 같다 |

- Header만 다르다. §4b와 Q1.3 GPU는 header의 ranking 파일 이름과 sha256이 다르다. Q6와 Q3는 scenario 이름만 다르다.
- 155 run 모두 `schedule_snapshot.yaml` 본문이 `schedule_source` 파일 본문과 같다.
- **Run 설정** (mode, duration, trigger, stop_after, background, `FSRR_*`) 도 대조했다. 두 쌍 모두 공통 method (Adaptive, BoundGuard) 에서 같다.
- **새 ranking** (`gkf_*` + 조건 B, β=1.0) 에서도 §4b와 Q1.3 GPU는 전체 순위가 같다 (8개 배치 전부).

**서로 다른 조건의 목록**

| 조건 | 같은 조건의 다른 이름 |
|---|---|
| Q1.3 GPU | §4b |
| Q1.3 NPU | – |
| Q3 | Q6 |
| Q5 | – |
| Q4 | – |

- 다섯 개다. 계획서와 같다.
- 같은 조건이라도 돌린 method 묶음은 다르다. Q1.3, Q3는 Static, Stop-restart, Adaptive, BoundGuard다. §4b, Q6는 BoundGuard, A, B, C, Adaptive다.

## 1-2. 재사용하려는 run의 ranking

- Ranking은 `gkf_*` 로 run의 failure 구간 rate (각 run `schedule_snapshot.yaml` 의 `combination_burst` infps) 에서 다시 계산했다.
- 계산은 `01_rankings_gkf/regen_rankings_gkf.run_one` 을 그대로 썼다. `predictions.csv` 쓰기를 막는 guard도 같다. 실행 전후 sha256이 같다 (`_predictions_csv_unchanged: true`).
- `gkf_*` 파일은 `multimodel-scheduling-mobilint/xgboost_model/artifacts/gkf_cpu_{gpu,npu}` 에서 읽기만 했다.
- C3는 7/29가 아니라 7/30 run이다. Q1.1도 7/30이다.

| 묶음 | run 수 | 날짜 | 7/29 schedule ranking | 실제로 적용한 cand_1 | gkf rate (view당) | gkf 1위 | 판정 | 적용 배치 = gkf 1위 |
|---|---|---|---|---|---|---|---|---|
| q15gpu | 44 | 20260729 | `rankings/ranking_Q1_3_persist_v3_cpu-gpu.json` | mobilenet_v2@gpu, resnet50@gpu, yolo11s@gpu | mobilenet_v2 41, resnet50 41, yolo11s 41 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu | 1위 동일 | 예 |
| q15npu | 44 | 20260729 | `rankings/ranking_Q1_3_persist_v3_cpu-npu.json` | mobilenet_v2@npu, resnet50@npu, yolo11s@npu | mobilenet_v2 31, resnet50 31, yolo11s 31 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu | 1위 동일 | 예 |
| q11gpu | 9 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-gpu.json` | 적용 없음 | – | – | ranking 미사용 | – |
| q11npu | 9 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-npu.json` | 적용 없음 | – | – | ranking 미사용 | – |
| c3gpu_070 | 3 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-gpu.json` | mobilenet_v2@gpu, resnet50@gpu, yolo11s@gpu | mobilenet_v2 85, resnet50 85, yolo11s 85 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu | 1위 동일 | 예 |
| c3gpu_090 | 3 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-gpu.json` | mobilenet_v2@gpu, resnet50@gpu, yolo11s@gpu | mobilenet_v2 109, resnet50 109, yolo11s 109 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu | 1위 동일 | 예 |
| c3gpu_095 | 3 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-gpu.json` | mobilenet_v2@gpu, resnet50@gpu, yolo11s@gpu | mobilenet_v2 115, resnet50 115, yolo11s 115 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu | 1위 동일 | 예 |
| c3mustar_gpu | 1 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-gpu.json` | 적용 없음 | – | – | ranking 미사용 | – |
| c3mudrain_gpu | 1 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-gpu.json` | mobilenet_v2@gpu, resnet50@gpu, yolo11s@gpu | mobilenet_v2 20, resnet50 20, yolo11s 20 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu | 1위 동일 | 예 |
| c3npu_070 | 3 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-npu.json` | mobilenet_v2@npu, resnet50@npu, yolo11s@npu | mobilenet_v2 60, resnet50 60, yolo11s 60 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu | 1위 동일 | 예 |
| c3npu_090 | 3 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-npu.json` | mobilenet_v2@npu, resnet50@npu, yolo11s@npu | mobilenet_v2 77, resnet50 77, yolo11s 77 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu | 1위 동일 | 예 |
| c3npu_095 | 3 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-npu.json` | mobilenet_v2@npu, resnet50@npu, yolo11s@npu | mobilenet_v2 82, resnet50 82, yolo11s 82 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu | 1위 동일 | 예 |
| c3mustar_npu | 1 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-npu.json` | 적용 없음 | – | – | ranking 미사용 | – |
| c3mudrain_npu | 1 | 20260730 | `rankings/ranking_Q1_3_persist_v3_cpu-npu.json` | mobilenet_v2@npu, resnet50@npu, yolo11s@npu | mobilenet_v2 20, resnet50 20, yolo11s 20 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu | 1위 동일 | 예 |

- Q1.1 (`q11*`) 은 모든 run의 `applied_sequence` 가 `['combination_stable']` 뿐이다. 후보를 적용하지 않았다. 그래서 "ranking 미사용" 이다.
- `c3mustar_*` 도 stable만 돌았다. "ranking 미사용" 이다.
- `runs/20260730T023338Z_c3mudrain_npu_r0` 은 `run_manifest.json` 이 없어 뺐다.
- 판정이 "1위 변경" 인 묶음은 없다.

## 1-3. Q1.5의 drop과 miss 확정

- 88개 run을 다시 집계했다 (GPU 44, NPU 44).
- **88개 run의 모든 `perframe.csv` 행에서 `deadline_ms` 가 `15.00` 이다.**
- `late` 는 `perframe.csv` 의 `late` 열 (실행 중 판정) 을 더했다.
  - `e2e_ms > 15.0` 으로 다시 세면 2개 run에서 1씩 적다 (`…094631Z_q15gpu_Stop-restart_b0.5_r1` 1137 대 1136, `…100941Z_q15gpu_Stop-restart_b1.5_r0` 1424 대 1423).
  - `e2e_ms` 열이 소수 둘째 자리로 반올림되어 15.00으로 적힌 행이다. 그래서 `late` 열을 썼다.
- 두 방식은 다음과 같다.
  - 마지막 행: `metrics.csv` 마지막 행의 `drop_count`. `scripts/analyze_q15.py:42` 와 같다.
  - Reset 포함: `drop_count` 가 떨어지기 직전 값을 모두 더하고 마지막 행 값을 더한다.
- `arrived = served + drop`, `miss = (late + drop) / arrived` 다.

**Cell별 평균 (24개 cell)**

| Platform | Method | β_B | n | served | late (15 ms) | drop 마지막 행 | drop reset 포함 | miss 마지막 행 | miss reset 포함 | 두 방식 같음 |
|---|---|---|---|---|---|---|---|---|---|---|
| GPU | Static | 0.5 | 5 | 2871.8 | 1084.8 | 1979.0 | 1979.0 | 0.6316 | 0.6316 | 예 |
| GPU | Stop-restart | 0.5 | 5 | 5735.6 | 1122.4 | 0.0 | 250.2 | 0.1957 | 0.2293 | 아니오 |
| GPU | Adaptive | 0.5 | 5 | 5382.0 | 951.4 | 90.8 | 90.8 | 0.1905 | 0.1905 | 예 |
| GPU | BoundGuard | 0.5 | 5 | 5478.6 | 947.6 | 86.8 | 86.8 | 0.1859 | 0.1859 | 예 |
| GPU | Static | 1.0 | 3 | 2871.0 | 1084.3 | 1457.0 | 1457.0 | 0.5872 | 0.5872 | 예 |
| GPU | Stop-restart | 1.0 | 3 | 5991.7 | 1456.3 | 0.0 | 0.0 | 0.2431 | 0.2431 | 예 |
| GPU | Adaptive | 1.0 | 3 | 5452.3 | 1075.7 | 0.0 | 0.0 | 0.1973 | 0.1973 | 예 |
| GPU | BoundGuard | 1.0 | 3 | 5570.7 | 1066.7 | 0.0 | 0.0 | 0.1915 | 0.1915 | 예 |
| GPU | Static | 1.5 | 3 | 2868.0 | 1082.0 | 957.7 | 957.7 | 0.5332 | 0.5332 | 예 |
| GPU | Stop-restart | 1.5 | 3 | 5982.7 | 1443.3 | 0.0 | 0.0 | 0.2412 | 0.2412 | 예 |
| GPU | Adaptive | 1.5 | 3 | 5448.7 | 1063.0 | 0.0 | 0.0 | 0.1951 | 0.1951 | 예 |
| GPU | BoundGuard | 1.5 | 3 | 5574.3 | 1059.3 | 0.0 | 0.0 | 0.1900 | 0.1900 | 예 |
| NPU | Static | 0.5 | 5 | 2442.2 | 1081.2 | 1250.2 | 1250.2 | 0.6314 | 0.6314 | 예 |
| NPU | Stop-restart | 0.5 | 5 | 4447.8 | 887.8 | 0.0 | 141.0 | 0.1996 | 0.2242 | 아니오 |
| NPU | Adaptive | 0.5 | 5 | 4110.6 | 715.6 | 47.4 | 47.4 | 0.1835 | 0.1835 | 예 |
| NPU | BoundGuard | 0.5 | 5 | 4182.2 | 736.2 | 53.0 | 53.0 | 0.1863 | 0.1863 | 예 |
| NPU | Static | 1.0 | 3 | 2432.3 | 1080.0 | 846.3 | 846.3 | 0.5875 | 0.5875 | 예 |
| NPU | Stop-restart | 1.0 | 3 | 4574.3 | 1068.7 | 0.0 | 0.0 | 0.2336 | 0.2336 | 예 |
| NPU | Adaptive | 1.0 | 3 | 4158.3 | 786.7 | 0.0 | 0.0 | 0.1892 | 0.1892 | 예 |
| NPU | BoundGuard | 1.0 | 3 | 4224.3 | 801.0 | 0.0 | 0.0 | 0.1897 | 0.1897 | 예 |
| NPU | Static | 1.5 | 3 | 2430.7 | 1080.7 | 510.7 | 510.7 | 0.5410 | 0.5410 | 예 |
| NPU | Stop-restart | 1.5 | 3 | 4602.7 | 1098.3 | 0.0 | 0.0 | 0.2386 | 0.2386 | 예 |
| NPU | Adaptive | 1.5 | 3 | 4161.7 | 807.3 | 0.0 | 0.0 | 0.1940 | 0.1940 | 예 |
| NPU | BoundGuard | 1.5 | 3 | 4220.0 | 796.0 | 0.0 | 0.0 | 0.1886 | 0.1886 | 예 |

**잠정값과 대조**: β_B=0.5 Stop-restart 두 cell이 chat 잠정값과 같다.

| Cell | 마지막 행 drop | Reset 포함 drop | Miss (마지막 행) | Miss (reset 포함) |
|---|---|---|---|---|
| GPU Stop-restart, 이번 집계 | 0.0 | 250.2 | 0.1957 | 0.2293 |
| GPU Stop-restart, 잠정값 | 0 | 250.2 | 0.1957 | 0.2293 |
| NPU Stop-restart, 이번 집계 | 0.0 | 141.0 | 0.1996 | 0.2242 |
| NPU Stop-restart, 잠정값 | 0 | 141.0 | 0.1996 | 0.2242 |

- 나머지 22개 cell은 두 방식의 값이 같다. 잠정값의 서술과 같다.
  - 이 22개 cell에서는 `drop_count` 가 떨어진 행이 하나도 없다.

**β_B=0.5 Stop-restart의 run별 값**

| Run | served | late | drop 마지막 행 | drop reset 포함 | arrived (마지막 행) | arrived (reset 포함) | miss 마지막 행 | miss reset 포함 | `aggregate.json` drop (stable / burst / cand_1) | drop_count가 떨어진 행 |
|---|---|---|---|---|---|---|---|---|---|---|
| `20260729T094539Z_q15gpu_Stop-restart_b0.5_r0` | 5723 | 1184 | 0 | 238 | 5723 | 5961 | 0.2069 | 0.2386 | 0 / 126 / 0 | 18:45:59 238→0 |
| `20260729T094631Z_q15gpu_Stop-restart_b0.5_r1` | 5738 | 1137 | 0 | 263 | 5738 | 6001 | 0.1982 | 0.2333 | 0 / 147 / 0 | 18:46:51 263→0 |
| `20260729T094723Z_q15gpu_Stop-restart_b0.5_r2` | 5741 | 1084 | 0 | 269 | 5741 | 6010 | 0.1888 | 0.2251 | 0 / 147 / 0 | 18:47:43 269→0 |
| `20260729T094815Z_q15gpu_Stop-restart_b0.5_r3` | 5742 | 1103 | 0 | 239 | 5742 | 5981 | 0.1921 | 0.2244 | 0 / 121 / 0 | 18:48:35 239→0 |
| `20260729T094907Z_q15gpu_Stop-restart_b0.5_r4` | 5734 | 1104 | 0 | 242 | 5734 | 5976 | 0.1925 | 0.2252 | 0 / 119 / 0 | 18:49:27 242→0 |
| `20260729T153643Z_q15npu_Stop-restart_b0.5_r0` | 4456 | 895 | 0 | 142 | 4456 | 4598 | 0.2009 | 0.2255 | 0 / 87 / 0 | 00:37:03 142→0 |
| `20260729T153735Z_q15npu_Stop-restart_b0.5_r1` | 4459 | 892 | 0 | 155 | 4459 | 4614 | 0.2000 | 0.2269 | 0 / 98 / 0 | 00:37:55 155→0 |
| `20260729T153827Z_q15npu_Stop-restart_b0.5_r2` | 4409 | 868 | 0 | 120 | 4409 | 4529 | 0.1969 | 0.2181 | 0 / 75 / 0 | 00:38:46 120→0 |
| `20260729T153918Z_q15npu_Stop-restart_b0.5_r3` | 4458 | 893 | 0 | 141 | 4458 | 4599 | 0.2003 | 0.2248 | 0 / 88 / 0 | 00:39:38 141→0 |
| `20260729T154010Z_q15npu_Stop-restart_b0.5_r4` | 4457 | 891 | 0 | 147 | 4457 | 4604 | 0.1999 | 0.2255 | 0 / 96 / 0 | 00:40:30 147→0 |

- Reset 포함 drop은 run별로 GPU 238–269, NPU 120–155 다.
- `aggregate.json` 의 phase별 drop은 `stop_execution` 때 (phase 끝) 의 값이다.
  - Burst phase 값 (GPU 119–147, NPU 75–98) 은 reset 포함 값보다 작다.
  - Burst를 멈춘 뒤 cand_1 재시작 구간에도 feeder가 계속 돌며 drop이 늘었다. 그 뒤 cand_1 시작 5 s 뒤 reset이 지웠다.
  - 그래서 phase별 aggregate를 더해도 전체 drop이 되지 않는다.

**기존 기록의 한계**

- Drop은 `metrics.csv` 에 1 s 간격으로만 있다. Reset 직전 마지막 행과 reset 사이의 증가분은 기록에 없다. 그래서 reset 포함 값은 하한이다.
- 한 run에 reset이 세 번 있다 (1-4). 그중 앞의 두 번 (stable 시작 +5 s, burst 시작 +5 s) 은 `drop_count` 가 떨어진 행으로 보이지 않는다. 그 시점 직전의 drop이 0이었는지는 기록으로 확인 못 함.
- 종료 시 queue에 남은 요청과 처리 중이던 요청은 기존 기록에 없다. Arrived는 served + drop으로만 계산된다.
- Warm-up 5 s 동안의 frame은 `perframe.csv` 에는 있지만 drop은 그 구간이 reset으로 지워진다. 분자와 분모의 구간이 같지 않다.

## 1-4. Warm-up reset의 영향

### 1. `_begin_measurement_window` 가 불리는 경로

- 호출하는 곳은 한 곳이다. `unified_viewer.py:1437` `start_execution` 안의 `QTimer.singleShot(5000, self._begin_measurement_window)`.
- 이 timer는 취소되지 않는다. `start_execution` 을 부를 때마다 하나씩 걸린다.
- `start_execution` 을 부르는 곳:
  - `boundguard.py:513` `_run_next`. Viewer가 없거나, mode 1/2가 아니거나, viewer가 멈춘 상태일 때 부른다.
  - `unified_viewer.py:1365`, `:1375` 자기 자신 재시도 (정지 중이거나 이미 실행 중일 때). 재시도 전의 호출은 timer를 걸지 않고 돌아간다.
- 지우는 것:
  - Handler: `reset_stats()` (`view_handlers.py:152-164`). `total_infer_time`, `infer_count`, `avg_*`, `total_wait_ms`, `wait_count`, `_lat_win` 을 비운다.
  - Feeder: `reset_counters()` (`:376-382`, `:533-538`). `drop_counts` 만 0으로 만든다. `enqueue_counts` 는 그대로다.
  - `measurement_start_ts` 를 새로 정한다. `metrics.csv` 의 `drop_rate_fps` 분모다.
- Mode 0 재시작은 handler 객체를 새로 만든다 (`unified_viewer.py:1418-1422`, `initialize_view_handlers`). 그래서 `infer_count` 와 `_lat_win` 은 재시작 때에도 0에서 다시 시작한다. Feeder는 재사용된다.

**Method별 횟수 (log의 `Starting execution with duration` 줄 수)**

| Scenario | Method | 횟수: run 수 |
|---|---|---|
| q13gpuV2 | Adaptive | 1회: 5 |
| q13gpuV2 | BoundGuard | 1회: 5 |
| q13gpuV2 | Static | 1회: 5 |
| q13gpuV2 | Stop-restart | 3회: 5 |
| q13npuV2 | Adaptive | 1회: 5 |
| q13npuV2 | BoundGuard | 1회: 5 |
| q13npuV2 | Static | 1회: 5 |
| q13npuV2 | Stop-restart | 3회: 5 |
| q15gpu_b0.5 | Adaptive | 1회: 5 |
| q15gpu_b0.5 | BoundGuard | 1회: 5 |
| q15gpu_b0.5 | Static | 1회: 5 |
| q15gpu_b0.5 | Stop-restart | 3회: 5 |
| q15gpu_b1.0 | Adaptive | 1회: 3 |
| q15gpu_b1.0 | BoundGuard | 1회: 3 |
| q15gpu_b1.0 | Static | 1회: 3 |
| q15gpu_b1.0 | Stop-restart | 3회: 3 |
| q15gpu_b1.5 | Adaptive | 1회: 3 |
| q15gpu_b1.5 | BoundGuard | 1회: 3 |
| q15gpu_b1.5 | Static | 1회: 3 |
| q15gpu_b1.5 | Stop-restart | 3회: 3 |
| q15npu_b0.5 | Adaptive | 1회: 5 |
| q15npu_b0.5 | BoundGuard | 1회: 5 |
| q15npu_b0.5 | Static | 1회: 5 |
| q15npu_b0.5 | Stop-restart | 3회: 5 |
| q15npu_b1.0 | Adaptive | 1회: 3 |
| q15npu_b1.0 | BoundGuard | 1회: 3 |
| q15npu_b1.0 | Static | 1회: 3 |
| q15npu_b1.0 | Stop-restart | 3회: 3 |
| q15npu_b1.5 | Adaptive | 1회: 3 |
| q15npu_b1.5 | BoundGuard | 1회: 3 |
| q15npu_b1.5 | Static | 1회: 3 |
| q15npu_b1.5 | Stop-restart | 3회: 3 |
| q3 | Adaptive | 1회: 4, 2회: 1 |
| q3 | BoundGuard | 1회: 5 |
| q3 | Static | 1회: 5 |
| q3 | Stop-restart | 1회: 5 |
| q4 | A | 1회: 5 |
| q4 | Adaptive | 1회: 5 |
| q4 | B | 1회: 5 |
| q4 | BoundGuard | 1회: 5 |
| q4 | C | 1회: 5 |
| q4b | A | 1회: 5 |
| q4b | Adaptive | 1회: 5 |
| q4b | B | 1회: 5 |
| q4b | BoundGuard | 1회: 5 |
| q4b | C | 1회: 5 |
| q5 | Adaptive | 1회: 5 |
| q5 | BoundGuard | 1회: 5 |
| q5 | Static | 1회: 5 |
| q5 | Stop-restart | 1회: 4, 2회: 1 |
| q6 | A | 1회: 5 |
| q6 | Adaptive | 1회: 5 |
| q6 | B | 1회: 5 |
| q6 | BoundGuard | 1회: 5 |
| q6 | C | 1회: 5 |

- Mode 1 (Adaptive, BoundGuard, A, B, C) 와 Static: run 하나에 1번이다. Stable (Static은 burst) 시작 5 s 뒤다.
- Stop-restart: Q1.3과 Q1.5는 3번이다 (stable, burst, cand_1). Q3, Q5는 1번이다.
  - Q3, Q5에서는 burst와 cand_1의 배치가 stable과 같다 (1-8). 그래서 mode 0이 재시작하지 않고 rate만 바꾼다 (`boundguard.py:383-406`). 이 두 scenario의 Stop-restart는 정지와 재시작을 한 번도 하지 않았다.
- 예외 2 run:
  - `20260729T013148Z_q3_Adaptive_r2`: stable 끝에서 `timed_shutdown` (16 s) 이 `_after_stop` (15 s) 보다 먼저 실행됐다 (log `:297`). 그래서 viewer가 멈췄고 burst에서 `start_execution` 이 한 번 더 불렸다. Mode 1 run인데 정지와 재시작이 한 번 있었다. 원인은 확인 못 함 (main thread가 그 시각에 무엇을 했는지 기록이 없다).
  - `20260729T054903Z_q5_Stop-restart_r1`: 같은 현상이다 (log `:109`, `:153`).

### 2. 제어 판단이 지워진 값을 읽는가

| 읽는 값 | 읽는 곳 | Reset과 겹치는가 |
|---|---|---|
| 검증 구간의 view별 `drop_counts` 차분 (saturation guard) | `boundguard.py:1046`, `:1073-1082` | 검증은 cand_* 에서만 돈다 |
| `_total_infer_count()` 차분 (`svc_rate`, `_cand_obs`) | `:1047-1049`, `:1085-1094`, v-above `:1003-1006` | 같다 |
| `_lat_win` → `_collect_vscore` (V) | `:1059`, `:996` | 같다 |

- 참고 (code 사실): 제어가 읽는 V (`reactive_deploy._collect_vscore`, `reactive_deploy.py:91-128`) 는 L_SLO로 `1000/infps` 를 쓰고, 최근 `window_T` 번 호출의 평균이다. `metrics.csv` 의 `v_score` 는 `slo_ms` (15 ms) 와 최근 3 s tick 평균을 쓴다. 두 값은 정의가 다르다.
- Trigger가 있는 method는 모두 mode 1이다 (`scripts/run_campaign.py:49-54`). Mode 1에서 reset은 stable 시작 5 s 뒤 1번이다. Stable은 15 s다.
  - 155 run 중 trigger가 있는 65 run (BoundGuard 35, A 15, C 15) 모두 `metrics.csv` 첫 행 (= 첫 reset 직후) 의 label이 `combination_stable` 이다. 첫 후보는 그보다 10 s 이상 뒤에 시작한다.
  - 그래서 7/29 run에서는 reset이 검증 구간에 들어간 경우가 없다.
- 예외 run `q3_Adaptive_r2` 는 trigger가 없다. 제어 판단이 없다.
- Code로 볼 때 겹칠 수 있는 경우: stable이 5 s보다 짧은 schedule이다. Q1.5 BoundGuard (stable 1 s, burst 8 s) 는 reset이 burst 안 (시작 5 s 뒤) 에 온다. 검증은 9 s 뒤 시작한다. 겹치지 않는다. C3 (stable 3 s, burst 18 s) 도 같다.
- Stop-restart (mode 0) 에는 검증이 없다. Reset이 제어 판단을 바꾸지 않는다. 다만 `metrics.csv` 의 `drop_count`, `v_score`, `drop_rate_fps` 를 바꾼다 (3, 4절).

### 3. Stop-restart run의 reset 행

- `drop_count` 가 떨어진 행만 reset으로 확인된다. Drop이 0이던 시점의 reset은 기록으로 보이지 않는다.
- Strict t_r은 `scripts/recompute_from_run.compute` 로 계산했다. 원고 수치를 만든 정의다.

| Run | reset 횟수 | drop_count가 떨어진 행 (시각, drop 직전→이 행, V 직전→이 행→다음 행) | metrics 기준 strict t_r | persist (s) | reset 없이 계산한 t_r (첫 행 기준 s, phase 범위) | persist (s) |
|---|---|---|---|---|---|---|
| `20260728T103732Z_q13gpuV2_Stop-restart_r0` | 3 | 19:37:55 437→14, V 14.04→14.06→14.09; 19:38:07 561→0, V 0.00→0.00→0.00 | 19:38:05 | 15.0 | – | – |
| `20260728T103919Z_q13gpuV2_Stop-restart_r1` | 3 | 19:39:42 436→15, V 13.66→13.77→13.75; 19:39:54 559→0, V 0.00→0.00→0.00 | 19:39:52 | 15.0 | – | – |
| `20260728T104106Z_q13gpuV2_Stop-restart_r2` | 3 | 19:41:29 437→14, V 13.77→13.78→13.90; 19:41:41 559→0, V 0.00→0.00→0.00 | 19:41:40 | 16.0 | – | – |
| `20260728T104253Z_q13gpuV2_Stop-restart_r3` | 3 | 19:43:16 404→14, V 13.89→13.81→13.75; 19:43:28 558→0, V 0.00→0.00→0.00 | 19:43:26 | 15.0 | – | – |
| `20260728T104440Z_q13gpuV2_Stop-restart_r4` | 3 | 19:45:03 405→16, V 13.82→13.72→13.65; 19:45:15 561→0, V 0.00→0.00→0.00 | 19:45:13 | 15.0 | – | – |
| `20260728T111528Z_q13npuV2_Stop-restart_r0` | 3 | 20:15:51 474→46, V 14.06→14.13→13.85; 20:16:02 463→0, V 0.00→0.00→0.00 | 20:16:00 | 14.0 | – | – |
| `20260728T111714Z_q13npuV2_Stop-restart_r1` | 3 | 20:17:37 410→14, V 13.82→13.76→13.72; 20:17:49 459→0, V 0.00→0.00→0.00 | 20:17:46 | 14.0 | – | – |
| `20260728T111901Z_q13npuV2_Stop-restart_r2` | 3 | 20:19:24 436→12, V 13.76→13.83→13.85; 20:19:36 458→0, V 0.00→0.00→0.00 | 20:19:33 | 14.0 | – | – |
| `20260728T112048Z_q13npuV2_Stop-restart_r3` | 3 | 20:21:11 440→12, V 14.07→14.14→14.03; 20:21:23 458→0, V 0.00→0.00→0.00 | 20:21:20 | 14.0 | – | – |
| `20260728T112235Z_q13npuV2_Stop-restart_r4` | 3 | 20:22:58 437→10, V 13.79→13.75→13.73; 20:23:10 455→0, V 0.00→0.00→0.00 | 20:23:06 | 13.0 | – | – |
| `20260729T011917Z_q3_Stop-restart_r0` | 1 | 없음 | 중도절단 | censored(> 83s) | – | – |
| `20260729T012103Z_q3_Stop-restart_r1` | 1 | 없음 | 중도절단 | censored(> 82s) | – | – |
| `20260729T012249Z_q3_Stop-restart_r2` | 1 | 없음 | 중도절단 | censored(> 82s) | – | – |
| `20260729T012437Z_q3_Stop-restart_r3` | 1 | 없음 | 중도절단 | censored(> 82s) | – | – |
| `20260729T012624Z_q3_Stop-restart_r4` | 1 | 없음 | 중도절단 | censored(> 82s) | – | – |
| `20260729T054713Z_q5_Stop-restart_r0` | 1 | 없음 | 중도절단 | censored(> 93s) | – | – |
| `20260729T054903Z_q5_Stop-restart_r1` | 2 | 14:49:30 664→55, V 27.78→27.63→26.67 | 중도절단 | censored(> 94s) | – | – |
| `20260729T055051Z_q5_Stop-restart_r2` | 1 | 없음 | 중도절단 | censored(> 93s) | – | – |
| `20260729T055240Z_q5_Stop-restart_r3` | 1 | 없음 | 중도절단 | censored(> 94s) | – | – |
| `20260729T055427Z_q5_Stop-restart_r4` | 1 | 없음 | 중도절단 | censored(> 94s) | – | – |
| `20260729T094539Z_q15gpu_Stop-restart_b0.5_r0` | 3 | 18:45:59 238→0, V 70.84→3.27→2.45 | 첫 행 +16 s | 16.0 | 16 | 16 |
| `20260729T094631Z_q15gpu_Stop-restart_b0.5_r1` | 3 | 18:46:51 263→0, V 78.61→28.42→0.00 | 첫 행 +15 s | 15.0 | 16–17 | 16–17 |
| `20260729T094723Z_q15gpu_Stop-restart_b0.5_r2` | 3 | 18:47:43 269→0, V 54.00→0.70→0.00 | 첫 행 +14 s | 14.0 | 15–16 | 15–16 |
| `20260729T094815Z_q15gpu_Stop-restart_b0.5_r3` | 3 | 18:48:35 239→0, V 12.03→0.00→0.00 | 첫 행 +14 s | 14.0 | 15–16 | 15–16 |
| `20260729T094907Z_q15gpu_Stop-restart_b0.5_r4` | 3 | 18:49:27 242→0, V 13.37→10.03→0.00 | 첫 행 +15 s | 15.0 | 15–16 | 15–16 |
| `20260729T100008Z_q15gpu_Stop-restart_b1.0_r0` | 3 | 없음 | 첫 행 +17 s | 17.0 | 17–18 | 17–18 |
| `20260729T100100Z_q15gpu_Stop-restart_b1.0_r1` | 3 | 없음 | 첫 행 +16 s | 16.0 | 17–18 | 17–18 |
| `20260729T100152Z_q15gpu_Stop-restart_b1.0_r2` | 3 | 없음 | 첫 행 +18 s | 18.0 | 18–19 | 18–19 |
| `20260729T100941Z_q15gpu_Stop-restart_b1.5_r0` | 3 | 없음 | 첫 행 +17 s | 17.0 | 17–18 | 17–18 |
| `20260729T101033Z_q15gpu_Stop-restart_b1.5_r1` | 3 | 없음 | 첫 행 +17 s | 17.0 | 17–18 | 17–18 |
| `20260729T101125Z_q15gpu_Stop-restart_b1.5_r2` | 3 | 없음 | 첫 행 +18 s | 18.0 | 18 | 18 |
| `20260729T153643Z_q15npu_Stop-restart_b0.5_r0` | 3 | 00:37:03 142→0, V 5.12→0.00→0.00 | 첫 행 +14 s | 14.0 | 15–16 | 15–16 |
| `20260729T153735Z_q15npu_Stop-restart_b0.5_r1` | 3 | 00:37:55 155→0, V 46.46→0.00→0.00 | 첫 행 +14 s | 14.0 | 15–16 | 15–16 |
| `20260729T153827Z_q15npu_Stop-restart_b0.5_r2` | 3 | 00:38:46 120→0, V 64.09→0.00→0.00 | 첫 행 +13 s | 13.0 | 14–15 | 14–15 |
| `20260729T153918Z_q15npu_Stop-restart_b0.5_r3` | 3 | 00:39:38 141→0, V 45.63→0.00→0.00 | 첫 행 +14 s | 14.0 | 15–16 | 15–16 |
| `20260729T154010Z_q15npu_Stop-restart_b0.5_r4` | 3 | 00:40:30 147→0, V 6.11→0.00→0.00 | 첫 행 +14 s | 14.0 | 15–16 | 15–16 |
| `20260729T155109Z_q15npu_Stop-restart_b1.0_r0` | 3 | 없음 | 첫 행 +15 s | 15.0 | 15–16 | 15–16 |
| `20260729T155200Z_q15npu_Stop-restart_b1.0_r1` | 3 | 없음 | 첫 행 +17 s | 17.0 | 17 | 17 |
| `20260729T155252Z_q15npu_Stop-restart_b1.0_r2` | 3 | 없음 | 첫 행 +16 s | 16.0 | 17–18 | 17–18 |
| `20260729T160041Z_q15npu_Stop-restart_b1.5_r0` | 3 | 없음 | 첫 행 +16 s | 16.0 | 17–18 | 17–18 |
| `20260729T160133Z_q15npu_Stop-restart_b1.5_r1` | 3 | 없음 | 첫 행 +16 s | 16.0 | 17 | 17 |
| `20260729T160225Z_q15npu_Stop-restart_b1.5_r2` | 3 | 없음 | 첫 행 +16 s | 16.0 | 17–18 | 17–18 |

- Q1.3 GPU/NPU의 첫 번째 reset 행은 strict t_r보다 8–11 s 앞이다. 두 번째 reset 행은 strict t_r 뒤다 (GPU 1–2 s 뒤, NPU 2–4 s 뒤).
- Q1.3 GPU/NPU의 첫 번째 reset 행에서는 `v_score` 가 거의 변하지 않는다 (예: 14.04→14.06).
- Q1.5 β_B=0.5의 reset 행에서는 `v_score` 가 크게 떨어진 run이 있다 (예: GPU r0 70.84→3.27, r2 54.00→0.70, NPU r2 64.09→0.00).

### 4. Q1.5 Stop-restart: reset 없이 다시 계산한 V(t)

- `perframe.csv` 의 frame (시각, view, e2e) 으로 V(t) 를 다시 계산했다. 식은 `unified_viewer.py:1885-1927` 을 그대로 옮겼다.
  - ℓ_i(t): [t−0.2, t] 에 끝난 frame의 e2e 평균 (`_ELL_DELTA` 0.2 s).
  - v(t): frame이 있는 view만 평균한다. `max(0, ℓ_i / 15 − 1)`.
  - V(t): 최근 3 s tick의 v 평균 (`_V_T_WINDOW` 3 s).
- Tick의 소수 초는 기록에 없다 (`metrics.csv` 는 초 단위). 그래서 0.0–0.9 s 10개 phase로 계산하고 범위를 적었다 (위 표의 오른쪽 두 열).
- 결과:
  - 22 run 모두, reset 없이 계산한 t_r이 `metrics.csv` 기준 t_r보다 늦거나 같다. 차이는 phase에 따라 0–2 s다.
  - 모든 phase에서 차이가 0인 run은 3개다 (GPU β_B=0.5 r0, GPU β_B=1.5 r2, NPU β_B=1.0 r1).
  - Reset 행이 보이지 않는 β_B=1.0, 1.5 12 run에서도 차이가 있는 run이 있다. 이 run들의 reset은 drop이 0이라 행으로 보이지 않을 뿐 일어났다 (위 표의 reset 횟수 3).
- 계산 방식 확인 (`check_1_4b.py`): reset 행 4 s 뒤부터 run 끝까지, 다시 계산한 V와 `metrics.csv` 의 `v_score` 를 비교했다.
  - 10 run 중 9 run은 모든 phase에서 차이가 0이다. GPU r0은 최대 0.0148이다.
  - 이 구간은 V가 대부분 0이다. 그래서 이 비교는 V가 큰 구간의 계산이 맞는지는 보여 주지 못한다.

### 5. Stop-restart run에서 나온 원고 숫자

| 원고 위치 | 내용 | 근거 run |
|---|---|---|
| Fig. `fig:q13-persistence` (`main.tex:615`) | Q1.3 persistence, 복구 여부 | `q13{gpu,npu}V2_Stop-restart` |
| Fig. `fig:q13-cumulative` (`:622`) | Q1.3 누적 위반 | 같음 |
| 본문 `:628` | Q1.3에서 Stop-restart와 다른 method의 차이 서술 | 같음 |
| 본문 `:586` | "Stop-and-restart … halts every view … for 1.5–2.2 s" | 확인 못 함 (이 문장의 근거 run을 이번에 찾지 않았다) |
| 표 `tab:b2` (`:660`, 행 `:666`, `:671`) Stop-restart 행 | p99, p999, Miss, drop:late (GPU 10.1/10.8 s, 20%, 0:100; NPU 9.5/10.4 s, 20%, 0:100) | `q15{gpu,npu}_Stop-restart_b0.5` |
| Fig. `fig:b2` (`:682`) | β_B별 p99와 drop | `q15*_Stop-restart_b{0.5,1.0,1.5}` |
| 본문 `:689` | "10.1 s … 26% … 0:100" | `q15gpu_Stop-restart_b0.5` |
| Fig. `fig:misprediction` (`:723`), 본문 `:713` | Q3 궤적, "V(t)≈3.7–4.1" | `q3_Stop-restart` |
| Fig. `fig:npu_violation` (`:766`), 본문 `:776` | Q5 궤적, "V(t)≈27" | `q5_Stop-restart` |

- `tab:b2` 의 drop:late "0:100" 은 마지막 행 방식 (drop 0) 과 맞는다. Reset 포함 방식이면 drop이 0이 아니다 (1-3).

## 1-5. 종료 코드 −6

- 155 run 중 16 run이 `executor_rc = −6` 이다.
- 16 run 모두 log의 순서가 같다.
  1. `[Executor] All combinations executed.`
  2. `[Executor] Wrote results with best deployment: …` (결과 파일을 썼다는 줄)
  3. `[Main] QApplication loop exited.`
  4. `terminate called without an active exception` (마지막 줄)
- `metrics.csv` 행은 `_run_active` 일 때만 쓰인다 (`unified_viewer.py:1865`). `All combinations executed` 앞의 `stop_execution` 이 `_run_active` 를 끈다. 그래서 마지막 행은 1번 앞이다.
- **판정: 16 run 모두 비정상 종료가 마지막 필수 기록의 뒤다.**

| Run | log 줄 수 | 결과 기록 줄 | loop 종료 줄 | terminate 줄 |
|---|---|---|---|---|
| `20260728T103048Z_q13gpuV2_Static_r1` | 29 | 26 | 28 | 29 |
| `20260728T103732Z_q13gpuV2_Stop-restart_r0` | 137 | 134 | 136 | 137 |
| `20260728T111025Z_q13npuV2_Static_r2` | 29 | 26 | 28 | 29 |
| `20260728T111206Z_q13npuV2_Static_r3` | 29 | 26 | 28 | 29 |
| `20260729T011020Z_q3_Static_r0` | 272 | 266 | 271 | 272 |
| `20260729T011729Z_q3_Static_r4` | 273 | 267 | 272 | 273 |
| `20260729T012103Z_q3_Stop-restart_r1` | 309 | 305 | 308 | 309 |
| `20260729T013337Z_q3_Adaptive_r3` | 328 | 324 | 327 | 328 |
| `20260729T013710Z_q3_BoundGuard_r0` | 285 | 281 | 284 | 285 |
| `20260729T050046Z_q6_BoundGuard_r3` | 286 | 282 | 285 | 286 |
| `20260729T054148Z_q5_Static_r2` | 86 | 82 | 85 | 86 |
| `20260729T065656Z_q4b_C_r4` | 97 | 94 | 96 | 97 |
| `20260729T070255Z_q4b_Adaptive_r2` | 94 | 91 | 93 | 94 |
| `20260729T071114Z_q4_BoundGuard_r1` | 183 | 180 | 182 | 183 |
| `20260729T072140Z_q4_A_r4` | 185 | 182 | 184 | 185 |
| `20260729T073824Z_q4_Adaptive_r0` | 78 | 75 | 77 | 78 |

## 1-6. 실행 경로와 필수 기록의 표

### Trigger 종류 (`scripts/run_campaign.py:25-55`)

| Trigger | Method | Mode | 특징 |
|---|---|---|---|
| 없음 | Static | 3 | `combination_burst` 하나만 (`_failure_only.yaml`). 배치를 바꾸지 않는다 |
| 없음 | Stop-restart | 0 | stable→burst→cand_1 (`--stop-after cand_1`). 배치가 바뀌면 정지 후 재시작, 같으면 rate만 바꾼다 (`boundguard.py:383-406`) |
| 없음 | Adaptive, B | 1 | stable→burst→cand_1. Hot-swap |
| `validate` | BoundGuard | 1 | cand_1..5 검증. 같은 배치면 건너뛴다 (`boundguard.py:956-966`) |
| `v-above` | A | 1 | V>ε 이면 즉시 다음 후보. 검증 없음 |
| `validate` + `FSRR_NO_AUTOADVANCE` | C | 1 | 건너뛰기 없음. `_reapply_top1.yaml` (cand_1..5가 모두 1위 배치) |

### 끝나는 경로 (code)

| 경로 | 생기는 곳 | 끝나는 방식 |
|---|---|---|
| 고정 길이 | trigger 없음 | 마지막 combo의 duration timer → `_after_stop` → `is_last` → `stop_execution` |
| 확정 | `validate` 에서 saturation 없음 + (V≤ε 또는 기울기 < −0.5) (`:1121-1141`) | `_commit_and_stay` (`:823-872`): hold = cap(k) − int(T_v) + Σ cap(건너뛴 후보) |
| Revert | 마지막 후보가 기각되고 관측된 최고 배치 ≠ 현재 (`:874-934`) | 최고 배치로 hot-swap 후 hold = cap(현재) − int(T_v) |
| 소진 후 현재 유지 | 마지막 후보가 기각되고 최고 배치 = 현재 (`:899-903`), 또는 관측값이 없음 (`:890-894`) | `_commit_and_stay(현재)` 로 hold |
| 소진, 결정 없음 | `v-above` 에서 마지막 후보가 cap 동안 V≤ε (advance가 한 번도 안 울림) | 마지막 후보의 duration timer → 끝 |

- 위 넷째 경로 ("소진 후 현재 유지") 는 log에 `committing` 이 아니라 `exhausted -> revert to best` + `best placement == current` 가 찍힌다. 이번 지시문의 "후보를 다 쓰고도 확정도 revert도 없는 경우" 는 다섯째 경로다.
- `validate` 에는 다섯째 경로가 없다. 마지막 후보의 `check_validate` 가 T_v 뒤에 반드시 확정이나 `_revert_to_best` 를 부른다.
- **Code 사실**: `_revert_to_best` 는 `update_combination` 을 직접 부른다. `_run_next` 를 거치지 않는다. 그래서 revert 때는 `bg.sync` 가 불리지 않는다. Background LLM은 마지막 후보의 배치에 남는다. 7/29 run 중 revert로 끝난 run (Q4, Q6 A, §4b A) 에는 Q6 A만 LLM이 있다.

### Method × 경로별 필수 event와 예정 관측 종료 시각

Event 이름은 2단계 I1에서 찍을 `[T]` event다. 4단계 4.7은 이 표를 쓴다.

**모든 run 공통**: `warmup_reset` 1개 이상, `rate_change combo=combination_burst` 1개.
첫 위반이 있었던 run (`metrics.csv` 에 `v_score > ε` 행이 있다) 은 `first_violation` 1개.

| Method | 경로 | 추가로 반드시 나와야 하는 event | 예정 관측 종료 시각 |
|---|---|---|---|
| Static | 고정 길이 | `apply_start`/`apply_done` (combo, `combination_burst`) | `apply_start(burst)` + `timer_s` |
| Stop-restart | 고정 길이 | combo마다 `apply_start`/`apply_done`. 배치가 바뀌는 전환마다 `restart_start`/`restart_done` | `apply_start(cand_1)` + `timer_s` |
| Adaptive, B | 고정 길이 | combo마다 `apply_start`/`apply_done`. 배치가 바뀐 view마다 view 단위 `apply_start`/`apply_done` | 같음 |
| BoundGuard | 확정 | `controller_active`. 후보마다 `skip` 또는 (`apply_start`, `apply_done`, `validate_start`, `validate_end`). 마지막에 `commit` | `commit` + `hold_s` |
| BoundGuard | revert | 위와 같고, 마지막에 `revert_start`, `revert_done` | `revert_start` + `hold_s` |
| BoundGuard | 소진 후 현재 유지 | 위와 같고, 마지막에 `commit reason=hold_current` | `commit` + `hold_s` |
| A | revert | `controller_active`. 후보마다 `apply_start`/`apply_done` 와 (`advance` 또는 `cand_timeout`). 마지막에 `revert_start`/`revert_done` | `revert_start` + `hold_s` |
| A | 소진 후 현재 유지 | 위와 같고, 마지막에 `commit reason=hold_current` | `commit` + `hold_s` |
| A | 소진, 결정 없음 | 위와 같고, 마지막 후보의 `cand_timeout` 과 `exhausted` | `exhausted` 시각 |
| C | 확정 / 소진 후 현재 유지 | BoundGuard와 같다. 단 `skip` 은 없다 | `commit` + `hold_s` |

- `timer_s`, `hold_s` 는 실행기가 실제로 건 timer 값을 event에 붙여 낸다 (I1). 아래 규칙을 code에서 읽었다.
  - Mode 1, 3: `timer_s = cap` (`boundguard.py:592-593`: `(run_duration − 1)`, `run_duration = cap + 1`, `:494-503`).
  - Mode 0, 다음 전환이 배치를 바꾸거나 마지막 combo: `timer_s = cap + 2` (`:594-595`: `run_duration·1000 + 1000`).
  - Mode 0, 다음 전환이 같은 배치: `timer_s = cap` (`:592-593`). Rate만 바꾸는 in-place combo는 `:401` 의 `cap`.
  - Mode 3의 둘째 combo부터: `:371` 의 `cap`.
  - 확정: `hold_s = max(1, cap(k) − int(T_v) + Σ cap(건너뛴 후보))` (`:845-851`).
  - Revert: `hold_s = max(1, cap(현재) − int(T_v))` (`:908-909`).
- 검증이 없는 method (Static, Stop-restart, Adaptive, B, A) 에는 `validate_*` 를 요구하지 않는다.
- Background LLM이 있는 scenario (Q3, Q5, Q6) 는 LLM 배치가 바뀌는 `_run_next` 마다 `bg_sync_start`, `bg_sync_ready` 를 요구한다.
- 마지막 `metrics.csv` 행은 `stop_execution` 앞에 쓰인다. 행 시각은 초 단위로 잘린다. 1 s tick이다. 그래서 4.7의 "예정 끝까지 행이 있다" 는 **마지막 행 시각 ≥ 예정 끝 − 2 s** 로 본다. 이 허용치는 아래 7/29 대조의 잔차 범위에서 정했다.

### 7/29 run의 경로와 종료 시각 규칙 대조

- 7/29 run에는 event 시각이 없다. 그래서 기준 시각을 `metrics.csv` 의 label이 처음 바뀐 행으로 대신했다 (1 s 해상도).
  - 고정 길이: 마지막 combo label의 첫 행 + cap. Static은 (마지막 행 − 첫 행) 을 cap − 5 s (warm-up) 와 비교했다.
  - 확정: 확정 후보 label의 첫 행 + T_v + hold.
  - Revert: 마지막 label (revert한 배치) 의 첫 행 + hold.
  - 소진 후 현재 유지: 마지막 후보 label의 첫 행 + cap.
- 잔차 = 마지막 행 시각 − 예정 끝.

| Scenario | Method | 끝난 경로 | run 수 | 확정 / revert 후보 | 잔차 (s) | wallclock_s | metrics 행 수 | 최대 행 간격 (s) |
|---|---|---|---|---|---|---|---|---|
| q13gpuV2 | Adaptive | fixed | 5 | – | -2 ~ -2 | 102.1–103.0 | 95–95 | 1 |
| q13gpuV2 | BoundGuard | commit | 5 | cand_1 | -1 ~ -1 | 153.0–154.0 | 146–147 | 1 |
| q13gpuV2 | Static | fixed | 5 | – | -2 ~ -2 | 100.9–101.1 | 94–94 | 1 |
| q13gpuV2 | Stop-restart | fixed | 5 | – | -1 ~ -1 | 106.9–107.1 | 95–95 | 3 |
| q13npuV2 | Adaptive | fixed | 5 | – | -2 ~ -2 | 102.9–103.0 | 95–95 | 1 |
| q13npuV2 | BoundGuard | commit | 5 | cand_1 | -1 ~ -1 | 153.0–154.0 | 146–146 | 1 |
| q13npuV2 | Static | fixed | 5 | – | -2 ~ -1 | 100.8–101.2 | 94–95 | 1 |
| q13npuV2 | Stop-restart | fixed | 5 | – | -1 ~ +0 | 106.3–107.1 | 96–97 | 3 |
| q3 | Adaptive | fixed | 5 | – | -2 ~ -1 | 106.1–109.1 | 94–95 | 2 |
| q3 | BoundGuard | commit | 5 | cand_5 | -2 ~ +0 | 101.3–102.4 | 76–77 | 8 |
| q3 | Static | fixed | 5 | – | -2 ~ -1 | 106.9–107.9 | 94–95 | 1 |
| q3 | Stop-restart | fixed | 5 | – | -2 ~ -1 | 106.0–107.2 | 94–94 | 1 |
| q4 | A | revert | 5 | revert→cand_2, revert→cand_3 | -1 ~ -1 | 72.8–73.0 | 65–66 | 2 |
| q4 | Adaptive | fixed | 5 | – | -2 ~ -2 | 100.9–101.1 | 94–94 | 1 |
| q4 | B | fixed | 5 | – | -2 ~ -2 | 100.9–101.7 | 94–94 | 1 |
| q4 | BoundGuard | revert | 5 | revert→cand_2 | -2 ~ -1 | 83.1–83.9 | 76–77 | 1 |
| q4 | C | exhausted_hold_current | 5 | – | -1 ~ -1 | 84.9–85.1 | 78–78 | 1 |
| q4b | A | exhausted_hold_current | 2 | – | -4 ~ -4 | 72.9–93.1 | 66–86 | 1 |
| q4b | A | revert | 3 | revert→cand_2, revert→cand_4 | -2 ~ -1 | 73.0–76.9 | 65–69 | 1 |
| q4b | Adaptive | fixed | 5 | – | -2 ~ -2 | 102.1–103.0 | 95–96 | 1 |
| q4b | B | fixed | 5 | – | -2 ~ -2 | 102.1–103.0 | 95–95 | 1 |
| q4b | BoundGuard | commit | 5 | cand_1 | -1 ~ -1 | 152.7–154.0 | 146–147 | 1 |
| q4b | C | commit | 5 | cand_1 | -1 ~ -1 | 153.0–154.0 | 146–146 | 1 |
| q5 | Adaptive | fixed | 5 | – | -2 ~ -1 | 106.7–109.6 | 94–95 | 1 |
| q5 | BoundGuard | commit | 5 | cand_2 | -2 ~ +0 | 152.0–153.8 | 125–126 | 8 |
| q5 | Static | fixed | 5 | – | -2 ~ -1 | 107.2–110.2 | 94–95 | 1 |
| q5 | Stop-restart | fixed | 5 | – | -2 ~ -1 | 107.1–110.4 | 94–95 | 1 |
| q6 | A | revert | 5 | revert→cand_4 | -1 ~ +0 | 89.2–91.3 | 65–67 | 8 |
| q6 | Adaptive | fixed | 5 | – | -1 ~ -1 | 106.8–107.1 | 95–95 | 1 |
| q6 | B | fixed | 5 | – | -2 ~ -2 | 106.9–107.2 | 94–94 | 1 |
| q6 | BoundGuard | commit | 5 | cand_5 | -1 ~ +0 | 99.5–101.5 | 76–77 | 7 |
| q6 | C | exhausted_hold_current | 5 | – | -1 ~ -1 | 89.9–91.1 | 78–79 | 1 |

- 경로 이름: `fixed` = 고정 길이, `commit` = 확정, `revert` = revert, `exhausted_hold_current` = 소진 후 현재 유지.
- 155 run이 다섯 경로 중 넷으로 나뉜다. "소진, 결정 없음" 경로로 끝난 run은 없다.
- 잔차는 −2 ~ 0 s다. 예외는 §4b A의 "소진 후 현재 유지" 2 run (−4 s) 이다.
  - 이 경로에서 결정 시각은 V>ε 가 처음 울린 때다. T_v 뒤가 아니다. 7/29 대조는 기준을 "label 첫 행 + cap" 으로 잡아서 결정 시각과의 차이 (약 3 s) 가 잔차에 들어갔다.
  - 새 run에서는 `commit` event 시각을 기준으로 쓰므로 이 차이가 없다.
- `wallclock_s` 와 행 수는 경로별로 좁은 범위에 있다 (위 표). Q3, Q5, Q6 BoundGuard의 최대 행 간격 7–8 s는 `bg.sync` 구간이다 (`00_checks/bound_numbers.md` 5절).

## 1-7. Code가 강제하는 시간 제한

| 제한 | 값 | 집행하는 것 | Thread |
|---|---|---|---|
| 검증 길이 T_v | 3 s (`--qos-trigger-tv`) | `check_validate` 의 `elapsed < qos_tv` 비교 (`:1047`). 200 ms 간격 poll timer (`boundguard.py:971`, `:1163-1166`) | Qt main |
| 후보당 시간 | cand_1..4 20 s, cand_5 45 s (`run_campaign.py:48`) | `_duration_timer` (`:597-600`) | Qt main |
| 확정 뒤 hold | 위 식 | `_duration_timer` (`:862-865`) | Qt main |
| Revert 뒤 hold | 위 식 | `_duration_timer` (`:929-932`) | Qt main |
| Combo 사이 간격 | 300 ms | `QTimer.singleShot(300, _run_next)` (`:1215`) | Qt main |
| Warm-up | 5 s | `QTimer.singleShot(5000, …)` (`unified_viewer.py:1437`) | Qt main |
| Viewer 자동 정지 | `run_duration` | `QTimer.singleShot(duration·1000, timed_shutdown)` (`:1442`). Mode 1에서는 `_after_stop` 이 `cancel_timed_shutdown` 으로 취소한다 | Qt main (정지 작업 자체는 별도 thread, `:1465-1486`) |
| Metrics 행 | 1 s | `cpu_timer` (`unified_viewer.py:340-342`) | Qt main |
| 고정 관측 창 | `FSRR_HARD_WINDOW_S` (`boundguard.py:333-341`) | `QTimer.singleShot` | Qt main. 7/29 run에는 설정되지 않았다 (manifest `env_knobs`) |
| Hot-swap 준비 대기 | 제한 없음 | `ready_event.wait()` (`adaptive_deploy.py:293`) | watcher thread |
| 이전 worker 종료 대기 | 3 s | `join(timeout=3.0)` (`adaptive_deploy.py:313`, `unified_viewer.py:1592`) | watcher thread / `stop_execution` 을 부른 thread |
| LLM 정지 대기 | 15 s + kill 5 s | `proc.wait(timeout=15)` (`runtime/background_llm.py:113-116`) | Qt main (`bg.sync`) |
| LLM 준비 대기 | 240 s | `while time.time() < deadline` + `sleep(0.5)` (`:93-100`) | Qt main (`bg.sync`) |
| 전체 run | `duration·6 + 300` s | `subprocess.call(timeout=…)` (`scripts/run_scenario.py:320`) | 바깥 process |

**`bg.sync` 동안 timer가 늦게 울리는가 (code 판단)**

- `bg.sync` 는 `_run_next` 안에서 동기로 돈다 (`boundguard.py:343-350`). `_run_next` 자체가 Qt main thread의 timer callback이다. 그래서 `bg.sync` 동안 event loop가 멈춘다.
- 그 동안 만기가 된 timer는 `bg.sync` 가 끝난 뒤에 울린다. Qt는 늦은 timer를 건너뛰지 않고 늦게 실행한다.
- `bg.sync` 시점에 걸려 있는 timer와 영향:
  - `cpu_timer` (metrics 1 s): 늦게 울린다. 그래서 `metrics.csv` 에 7–8 s 공백이 생긴다.
  - 새 후보의 `_duration_timer` 와 poll timer: 아직 걸리지 않았다. `bg.sync` 다음 줄들에서 건다 (`:597-600`, `:604`). 그래서 후보 시간과 T_v는 `bg.sync` 가 끝난 뒤부터 센다. `bg.sync` 시간은 후보 시간에 들어가지 않고 그 앞에 더해진다.
  - 이전 후보의 timer: `_qos_advance` 가 이미 멈췄다 (`:807-821`).
- 위 예외 2 run (`q3_Adaptive_r2`, `q5_Stop-restart_r1`) 에서 `timed_shutdown` 과 `_after_stop` 의 순서가 바뀌었다. 두 timer가 1 s 차이로 걸려 있었는데 둘 다 늦게 울린 것과 맞는다. 그 시각에 main thread가 무엇을 했는지는 확인 못 함. Stable→burst 전환에는 `bg.sync` 가 할 일이 없다 (배치가 같다).

**7/29 run의 후보별 실제 경과 시간** (`metrics.csv` label 기준, 1 s 해상도)

- 경과 = 그 label의 첫 행부터 다음 label의 첫 행까지다. 마지막 label (hold 구간) 은 넣지 않았다.
- 행이 하나도 없는 짧은 후보 (A에서 흔하다) 는 셀 수 없다. "label이 보인 run 수" 에 적었다.

| Scenario/Method | 후보 | label이 보인 run 수 | 경과 최소 / 중앙 / 최대 (s) | 설정된 후보 시간 (s) |
|---|---|---|---|---|
| q3/BoundGuard | cand_1 | 4 | 1 / 1.0 / 1 | 20 |
| q3/BoundGuard | cand_2 | 5 | 3 / 3.0 / 4 | 20 |
| q3/BoundGuard | cand_3 | 5 | 3 / 4.0 / 4 | 20 |
| q3/BoundGuard | cand_4 | 5 | 9 / 10.0 / 11 | 20 |
| q6/BoundGuard | cand_1 | 3 | 1 / 1.0 / 1 | 20 |
| q6/BoundGuard | cand_2 | 5 | 3 / 3.0 / 4 | 20 |
| q6/BoundGuard | cand_3 | 5 | 3 / 4.0 / 4 | 20 |
| q6/BoundGuard | cand_4 | 5 | 9 / 9.0 / 10 | 20 |
| q6/A | cand_1 | 2 | 1 / 1.0 / 1 | 20 |
| q6/A | cand_2 | 3 | 1 / 1.0 / 1 | 20 |
| q6/A | cand_3 | 5 | 1 / 7.0 / 8 | 20 |
| q6/A | cand_4 | 2 | 6 / 6.5 / 7 | 20 |
| q6/A | cand_5 | 5 | 1 / 1.0 / 2 | 45 |
| q6/C | cand_1 | 5 | 3 / 3.0 / 4 | 20 |
| q6/C | cand_2 | 5 | 3 / 4.0 / 4 | 20 |
| q6/C | cand_3 | 5 | 3 / 3.0 / 4 | 20 |
| q6/C | cand_4 | 5 | 3 / 3.0 / 3 | 20 |
| q5/BoundGuard | cand_1 | 3 | 8 / 8.0 / 8 | 20 |
| q4b/A | cand_2 | 5 | 1 / 1.0 / 21 | 20 |
| q4b/A | cand_3 | 5 | 1 / 1.0 / 2 | 20 |
| q4b/A | cand_4 | 2 | 1 / 1.0 / 1 | 20 |
| q4b/A | cand_5 | 2 | 1 / 1.0 / 1 | 45 |
| q4/BoundGuard | cand_1 | 1 | 1 / 1.0 / 1 | 20 |
| q4/BoundGuard | cand_2 | 5 | 3 / 4.0 / 4 | 20 |
| q4/BoundGuard | cand_3 | 5 | 4 / 4.0 / 4 | 20 |
| q4/BoundGuard | cand_4 | 5 | 3 / 3.0 / 4 | 20 |
| q4/BoundGuard | cand_5 | 5 | 3 / 4.0 / 4 | 45 |
| q4/A | cand_1 | 1 | 1 / 1.0 / 1 | 20 |
| q4/A | cand_2 | 5 | 0 / 0.0 / 1 | 20 |
| q4/A | cand_3 | 5 | 1 / 1.0 / 1 | 20 |
| q4/A | cand_4 | 4 | 1 / 1.0 / 1 | 20 |
| q4/A | cand_5 | 1 | 1 / 1.0 / 1 | 45 |
| q4/C | cand_1 | 5 | 3 / 3.0 / 3 | 20 |
| q4/C | cand_2 | 5 | 4 / 4.0 / 4 | 20 |
| q4/C | cand_3 | 5 | 3 / 3.0 / 3 | 20 |
| q4/C | cand_4 | 5 | 3 / 3.0 / 3 | 20 |

- `validate` 후보 (BoundGuard, C) 의 경과는 3–4 s다. 설정된 후보 시간 20 s보다 짧다. 검증이 T_v 뒤 바로 결정하기 때문이다.
- 다음 후보로 LLM을 옮기는 후보는 경과가 길다. Q3/Q6 BoundGuard cand_4는 9–11 s, Q5 BoundGuard cand_1은 8 s다. 다음 후보의 `bg.sync` 가 이 label 구간에 들어간다 (label은 `update_combination` 때 바뀐다. `bg.sync` 는 그 앞이다).
- §4b A의 cand_2 21 s 1 run (`20260729T063256Z_q4b_A_r1`): V>ε 가 울리지 않아 후보 시간 20 s가 다 되어 넘어갔다.
- `cand_timeout` 이 늦게 울린 양: 7/29 run에는 timer 시각 기록이 없다. 확인 못 함. I1의 `cand_timeout` event가 설정 시각과 실제 시각을 함께 낸다.

## 1-8. 생성기의 failure 배치

`scripts/generate_schedules.py:34-50` `FAILURE`, `:233-236`.

| Scenario | Failure 방식 |
|---|---|
| q3_misprediction, q6_ablation, q5_misprediction, q4_infeasible | `top1` (ranking 1위 = burst) |
| q4b_control, q13_persistence_gpu/npu, q15_buffer_gpu/npu, q11_steady_gpu/npu, c3_* | `allcpu` |

**7/29 schedule의 stable과 burst 배치** (`schedule_snapshot.yaml`)

| Schedule | `combination_stable` | `combination_burst` | burst infps (view) | cand_1 = burst |
|---|---|---|---|---|
| `q13_persistence_gpu_cpu-gpu` | 모두 GPU | 모두 CPU | 45 | 아니오 |
| `q13_persistence_npu_cpu-npu` | 모두 NPU | 모두 CPU | 45 | 아니오 |
| `q4b_control_cpu-gpu` | 모두 GPU | 모두 CPU | 45 | 아니오 |
| `q3_misprediction_cpu-gpu`, `q6_ablation_cpu-gpu` | 모두 GPU (llama1b 포함) | 모두 GPU (llama1b 포함) | 80 (llama1b 2) | 예 |
| `q5_misprediction_cpu-npu` | 모두 NPU (llama1b 포함) | 모두 NPU (llama1b 포함) | 80 (llama1b 2) | 예 |
| `q4_infeasible_cpu-gpu` | 모두 GPU | 모두 GPU | 90 | 예 |

- Stable과 burst의 차이: Q1.3, §4b는 배치와 rate (25→45) 가 바뀐다. Q3, Q5, Q6, Q4는 rate만 바뀐다 (25→80, 25→90).
- 새 ranking (`gkf_*` + 조건 B, β=1.0) 의 1위도 Q3, Q5, Q4에서 위 burst 배치와 같다 (`01_rankings_gkf/out/ranking_*__gkf_B_b1.0.json`). 그래서 새 주 실험의 burst 배치는 7/29와 같다. I5에서 다시 대조한다.
