# E6-2. 수집 경로와 도착 counter의 연결

작성 2026-12-08. 읽기 전용 확인이다. Code를 고치지 않았다. Run을 돌리지 않았다.
Repo B (`multimodel-scheduling-mobilint`) 에는 아무것도 쓰지 않았다. `git -C <repoB> status --short` 가 점검 전후 같다 (`scratch_e62/statusB_before.txt`, `statusB_after.txt`).
Code는 `git archive` 로 scratch에 풀어 읽었다 (B `69dffc4`, A `12b77b4`, A `23c2e31`). 다 읽은 뒤 지웠다. Feeder 발췌만 `scratch_e62/feeders/` 에 남겼다.

표기
- `A:` = repo A 현재 tree. HEAD `23c2e31` 이고 인용한 파일은 HEAD와 byte가 같다 (`cmp`).
- `A12b:` = repo A `12b77b4`. `B@69dffc4:` = repo B의 그 commit.
- `collect_run.py` = repo B `xgboost_model/full_collection_540/scripts/collect_run.py` (HEAD `140908b`).

## 판정: **수정 필요 (목록)**

목록은 5절에 있다. Counter 기록에 필요한 runner 변경은 repo B 파일이라 허용 범위 밖이다. Runtime 쪽 변경은 허용 파일 안이다. 단, 7월과 같은 조건을 만들려면 허용 밖 파일과 규칙 10 (feeder 동작 불변) 에 걸리는 차이가 있다.

---

## 1. 7월 수집 경로

### Runner
- 경로: repo B `xgboost_model/full_collection_540/scripts/collect_run.py`. 지시문의 `scripts/collect_run.py` 위치에는 없다 (`git ls-files | grep collect_run` 결과 1개).
- 처음 commit: `332a1a5` (2026-07-20 14:39:29). 수집이 끝난 뒤다. 수집 때 쓴 runner가 이 사본과 같은지는 **확인 못 함** (수집 log 없음, `REPRODUCE.md:142`).
- 사용법: `collect_run.py <npu|gpu> <schedule.yaml> <set ids> [duration]` (`collect_run.py:8`). duration 기본 180 (`:25`). 실제 argv (set group 순서) 는 **확인 못 함** (stdout만 썼다, `REPRODUCE.md:142`).
- 조합마다 process를 새로 띄운다 (`:68-71`). 순서는 `random.seed(20260715)` 로 섞는다 (`:32-33`). 20 run마다 anchor (`:99-100`).

### 진입점
- `python schedule_executor_main.py --schedule <yaml> --schedule_name <combo> --duration <d>` (`collect_run.py:68-69`). `cwd=ROOT` = repo B (`:14`, `:70`).
- stdout, stderr = `DEVNULL` (`:71`).
- 끝내는 방법: `results/performance_*.json` 이 비어 있지 않으면 2 s 뒤 `os.killpg(..., SIGKILL)` (`:76-81`). 상한은 `duration + 20 + 120` s (`:72`).
- 결과: 마지막 `performance_*.json` 의 `total.{total_throughput_fps, deadline_miss_rate, total_tokens_per_s}`, `window_sec`, `models` 를 jsonl에 쓴다 (`:117-125`).

### 환경 변수 (`collect_run.py:63-67`)
`os.environ.copy()` 위에 다음을 더한다.

| 변수 | 값 |
|---|---|
| `QT_QPA_PLATFORM` | `offscreen` |
| `RECORD_TIME` | `1` |
| `RESULT_TIME_FILE` | run별 trace 경로 |
| `RUN_ID` | `<accel>_<tag>` |
| `DISABLE_VISUALIZATION` | `1` |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | `1` |
| `WARMUP_SECONDS` | `20` |
| `PYTHON_BIN` (선택) | interpreter (`:52`) |

- 출력 dir `SC` 는 당시 session scratchpad로 고정돼 있다 (`:15-18`). 그 dir은 지금 없다 (`ls` 결과 "No such file or directory").

### 수집 commit
- 수집 산출물에는 commit 기록이 없다. `REPRODUCE.md:142` "수집 산출물 자체에는 시스템 메타데이터가 없다".
- 문서 기록: `PRE_COLLECTION_FINAL.md:4` "코드: `33676fe` (지표 정의 수정) 기준".
- `git diff --stat 33676fe 69dffc4 -- '*.py'`: `xgboost_model/deploy_selector_xgb_suite.py`, `xgboost_model/gen_collection_schedules.py` 만 바뀌었다. `git diff --stat 69dffc4 c3d9a43 -- '*.py'`: 변경 없음. 따라서 runtime `.py` 는 `33676fe` = `69dffc4` = `c3d9a43` 이다.
- 수집 기간 (trace run 시작 시각, `03_predictor_check/predictor_data_check.md` P5): NPU 07-15 21:03:51 – 07-17 06:20:12, GPU 07-17 09:33:51 – 07-18 18:50:44. 그 시각의 HEAD: `69dffc4` (07-15 20:55:08), 이어서 `c3d9a43` (07-17 06:30:49). 다음 commit `7234994` 는 07-20이다.
- 이 점검의 비교 기준은 `69dffc4` 다. Working tree의 미commit 변경은 **확인 못 함** (A2 보고와 같다).

### Schedule 파일
| 파일 (repo B) | sha256 | 조합 |
|---|---|---|
| `xgboost_model/schedules/collection/collect_cpu_gpu.yaml` (+ `.meta.json`) | `db65e8ee…a92d57` | 540 |
| `xgboost_model/schedules/collection/collect_cpu_npu.yaml` (+ `.meta.json`) | `bd6c9c2f…5001d6d` | 540 |

- `526bdbc` (07-15 16:22:59) 에 commit됐다. `69dffc4` 사본과 repo B HEAD 사본의 sha256이 같다.
- 조합당 model 수 2–8. 분포 (platform마다 같다): 2:12, 3:60, 4:120, 5:96, 6:48, 7:132, 8:72.
- `display` 값은 `view1`–`view8` 이다. `view5` 이상을 쓰는 조합 348 / 540. 그 자리의 vision entry 876개.
- `llama1b`, `qwen2_vl` 도 view 자리에 있다. view1–4에 생성 model이 있는 조합 384 / 540.
- Repo A에도 같은 이름의 파일이 없다 (`git ls-tree 23c2e31` 에 `collect_cpu*` 없음).

---

## 2. Repo A의 진입점과 counter 기록

### 진입점
- `schedule_executor_main.py` 는 repo A에 **없다**. A `fa0447f` 에서 `boundguard.py` 로 이름이 바뀌었다 (`git show --stat fa0447f`).
- `boundguard.py` 는 같은 세 인자를 받는다. `--schedule` (`A:boundguard.py:1842`), `--duration` (`:1844`), `--schedule_name` (`:1846`).
- `--schedule_name` 이 있으면 executor-only 경로로 간다 (`:1972-2030`). 7월 runner가 탄 경로와 같은 분기다 (`B@69dffc4:schedule_executor_main.py:383-398`).
- 내용은 많이 다르다. `diff B@69dffc4:schedule_executor_main.py A12b:boundguard.py` 1,495줄. 길이 451줄 대 1,710줄.

### Switch를 읽는 곳
- `A:view_handlers.py:50` `_ACCT_CUM = os.environ.get("FSRR_ACCT_CUM", "0") == "1"`. `:52` `_ACCT_ON = _ACCT_CUM or _SHED`. Import 시점에 읽는다.
- `A:boundguard.py:23`, `A:unified_viewer.py:52` 가 이 값을 import한다.
- `collect_run.py:63` 은 부모 환경을 복사한다. 그래서 runner를 띄운 shell에 `FSRR_ACCT_CUM=1` 이 있으면 child에 전해진다. Runner code에는 이 변수가 없다.

### Counter가 늘어나는 곳
- `arrived`, `qfull`: feeder. `A:view_handlers.py:631`, `:640` (VideoFeeder), `:797`, `:806` (ResnetImageFeeder).
- `done`, `late`: `_acct_complete` (`:190-195`). 호출은 `ViewHandler.record_latency` 하나뿐이다 (`:306-312`). 이것은 `YoloViewHandler`, `ResNetViewHandler` 의 display loop에서만 불린다 (`:422`, `:486`).

### `metrics.csv` 행
- 1 s `QTimer` 가 `update_runtime_metrics` 를 부른다 (`A:unified_viewer.py:354-356`). CSV 부분은 `:1940-2118` 이다.
- 쓰는 조건 (`:1943-1945`): `metrics_csv_path` 가 있고, `_run_active` 이고, `measurement_start_ts > 0`.
- `metrics_csv_path` 는 `--metrics-csv` 로만 정해진다 (`A:boundguard.py:1860`, `:1984`, `:491-494`).
- `FSRR_ACCT_CUM=1` 일 때 header에 `epoch_s, mono_s, v_score_noreset` 와 view마다 `arrived_cum, done_cum, late_cum, qfull_cum, policy_cum, xfer_lost_cum, qlen, retired_pending, acct_gap` 를 붙인다 (`:2085-2093`). 값은 `:2104-2115`.
- 대상 view는 `view1`–`view4` 뿐이다 (`:2089`, `:2107`). `v_score`, `v_score_noreset` 도 `sched` (view1–4 중 model이 있는 것) 만 쓴다 (`:1961`, `:2015`).
- View 네 개의 fps 합이 0이면 그 행을 쓰지 않는다 (`:1956`, `:2075`).

### `[ACCT_FINAL]`
- 정의: `A:boundguard.py:986-1030`. View loop는 `view1`–`view4` 뿐이다 (`:1015`).
- `--schedule_name` 경로: `app.exec_()` (`:2020`) 가 끝난 뒤 `_ACCT_ON` 이면 `executor._acct_final()` (`:2025-2029`).
- 그런데 이 경로는 같은 조합을 반복한다 (`:322-326`). 상한은 3,600 s다 (`:152-153`). 상한에 닿으면 `stop()` 만 부르고 `app.quit` 를 부르지 않는다 (`:306-319`, `:167-174`).
- 이 경로에서 `app.quit` 에 닿는 길은 SIGTERM/SIGINT handler 하나다 (`:1943-1969`, 설치 `:2004-2010`).
- `collect_run.py` 는 SIGKILL을 보낸다 (`:81`). Handler가 돌지 않는다. 그래서 `[ACCT_FINAL]` 은 찍히지 않는다. 찍혀도 stdout이 `DEVNULL` 이라 남지 않는다 (`:71`).
- 종료 snapshot (`_end_of_run` → `ACCT.freeze`) 은 첫 주기 끝의 `stop_execution` 에서 찍힌다. 조합이 하나라서 `_restart_expected` 가 서지 않기 때문이다 (`A:boundguard.py:645-648`, hook `:480-483`, `A:unified_viewer.py:1610-1613`). Code를 읽은 결과다. 실행으로는 **확인 못 함**.

### 결론 (2절)
- 7월 runner를 그대로 repo A에 쓰면 counter switch는 환경으로 전해질 수 있다. 그러나 `metrics.csv` 는 생기지 않는다 (`--metrics-csv` 없음). `[ACCT_FINAL]` 도 남지 않는다 (SIGKILL, `DEVNULL`).
- 그 전에 runner가 repo B의 `schedule_executor_main.py` 를 repo B를 cwd로 실행한다 (`collect_run.py:14`, `:68-70`). Repo A code는 돌지 않는다.

참고 (repo A의 기존 wrapper): `A:scripts/run_scenario.py` 는 `boundguard.py` 에 `--metrics-csv` 를 주고 stdout을 `executor.log` 로 받는다 (`:165-169`, `:208-209`). `--select-combo` 를 주면 `--auto_start_all` 과 `--schedule_name` 을 함께 넘긴다 (`:169`, `:177`). 이때 `boundguard.py:1972` 의 `--schedule_name` 분기가 먼저다. 이 wrapper는 `FSRR_RATE_REPLICATE=1` 을 켠다 (`:183`). 7월 runner에는 이 변수가 없다.

---

## 3. Runtime code 차이 (B `69dffc4` ↔ A `12b77b4`)

범위: 최상위 `.py`, `.ui`, `.sh` 와 `runtime/*.py`. `scripts/`, `xgboost_model/`, 문서, 결과는 뺐다.

### 양쪽에 있고 내용이 다른 파일 (diff `<`/`>` 줄 수)
| 파일 | 줄 수 |
|---|---|
| `unified_viewer.py` | 2,355 |
| `view_handlers.py` | 647 |
| `model_processors.py` | 541 |
| `utils.py` | 211 |
| `input_rate_dialog.ui` | 119 |
| `run_tests_schedules.sh` | 122 |
| `schedule_generator_display.ui` | 87 |
| `timing_utils.py` | 58 |
| `model_registry.py` | 53 |
| `schedule_generator_main.py` | 48 |
| `schedule_executor_display.ui` | 16 |
| `schedule_generator_main.sh` | 8 |

### 양쪽이 같은 파일
`image_processing.py`, `info_window.ui`, `entrypoint.sh`, `train_data_rate.py`, `yolo_model_trans.py`, `runtime/__init__.py`, `runtime/llm_engine.py`, `runtime/mobilint_vision.py`.

### B에만 있는 파일
`schedule_executor_main.py`, `schedule_executor_main.sh`, `best_deploy_finder_executor.py`, `best_deploy_finder_executor.ui`, `demo_render.py`, `evaluate_model.py`, `generate_concurrency_schedules.py`, `generate_schedules.py`, `profile_models.py`, `run_collection.py`, `run_concurrency_study.py`, `run_platform_study.sh`, `runtime_env.sh`.

### A에만 있는 파일
`boundguard.py`, `boundguard.sh`, `adaptive_deploy.py`, `deploy_recovery_main.py`, `deploy_recovery_main.ui`, `deploy_predictor_logic.py`, `deploy_predictor_logic_legacy.py`, `reactive_deploy.py`, `restart_rollback_deploy.py`, `gui_utils.py`, `schedule_generator_app.py`, `schedule_generator_logic.py`, `runtime/background_llm.py`, `runtime/bg_entry.py`, `measure_inference_time.py`, `generate_real_dynamic_adaptation.py`, `fix_prediction_summary.py`, `eval_resnet50_imagenet.py`, `eval_resnet50_imagenet_partition.py`, `eval_resnet50_imagenet_partition.sh`, `eval_yolov3_coco.py`, `eval_yolov3_coco.sh`.

(`schedule_executor_main.py` ↔ `boundguard.py`, `best_deploy_finder_executor.*` ↔ `deploy_recovery_main.*` 는 A의 이름 변경 짝이다.)

### 수집 경로에 걸리는 차이 (code 사실)
| 항목 | B `69dffc4` | A `12b77b4` / `23c2e31` |
|---|---|---|
| Warm-up | `WARMUP_SECONDS` env, 기본 20 (`unified_viewer.py:90`). 실행 = duration + 20 (`schedule_executor_main.py:179-184`) | 5 s 고정 (`A:unified_viewer.py:1440-1442`, `:1490-1492`). 실행 = duration + 1 (`A:boundguard.py:526-535`). `WARMUP_SECONDS` 를 읽는 곳 없음 |
| `DISABLE_VISUALIZATION` | 읽는다 (`unified_viewer.py:419`) | 읽는 곳 없음 (`grep -rl` 0건) |
| `RESULT_TIME_FILE` | env로 바꿀 수 있다 (`utils.py:20`, `timing_utils.py:13`) | `"result_pre_post_time.json"` 고정 (`A:utils.py:18`, `A:timing_utils.py:11`) |
| View 수 | `MAX_VIEWS = 8` (`unified_viewer.py:91`, `:380`). 5번째부터 headless view로 통계에 들어간다 (`:81-84`) | `view1`–`view4` 만 view다. 그 밖의 label은 `headless_<key>` 로 돈다 (`A:unified_viewer.py:490-508`) |
| 생성 model (llama1b, qwen2_vl) | view로 돈다 (`LLMViewHandler`, `unified_viewer.py:700`) | vision worker로 띄우지 않는다 (`A:unified_viewer.py:909-919`). `--background` 일 때만 별도 process (`A:boundguard.py:1887-1896`) |
| View throughput | 완료 수 / 경과 (`view_handlers.py:208`) | `1000 / avg_infer_time` (`A:view_handlers.py:366`) |
| `performance_*.json` `total` | `deadline_miss_rate`, `total_tokens_per_s` 포함 (`unified_viewer.py:1345-1350`) | 두 key 없음 (`A:unified_viewer.py:2217-2220`) |
| Video reader | `Process`, frame을 줄인다 (`_downscale`) | `Thread`, 줄이지 않는다 (`A:unified_viewer.py:710-712`) |
| 누적 counter | 없음 (`metrics_csv`, `FSRR_ACCT`, `arrived_cum` grep 0건) | `23c2e31` 에 있음 |

### Feeder code
발췌: `scratch_e62/feeders/` (AST로 class/function 단위로 잘랐다).

| 대상 | B `69dffc4` 위치 | B ↔ A `12b77b4` | A `12b77b4` ↔ A `23c2e31` |
|---|---|---|---|
| `view_handlers.VideoFeeder` (video feeder) | `view_handlers.py:445-554` | **다름** (119줄) | 8줄. `shed_views`, `ACCT.add(arrived/qfull)`, `_shed_drain` 만 더했다 |
| `view_handlers.ResnetImageFeeder` (classification feeder) | `view_handlers.py:556-654` | **다름** (92줄) | 8줄. 위와 같은 종류 |
| `model_processors.video_reader_process` | `model_processors.py:107-127` | **다름** (43줄) | 같음 (0줄) |

내용 차이 (diff에서 읽은 것)
- `VideoFeeder.feed_queues`: B는 video queue를 비워 마지막 frame을 쓰고 tick이 0.002 s다. A는 tick마다 `video_queue.get(timeout=1)` 로 frame 하나를 기다린다. Tick은 `max(0.001, 1/(source_fps*2))` 다. A에는 `FSRR_RATE_REPLICATE` 분기가 있다. B는 `offered_counts`, A는 `enqueue_counts` 를 센다. A에는 `update_intervals`, `swap_view_queue`, `_queue_lock` 이 있다.
- `ResnetImageFeeder.feed_queues`: B는 queue가 가득 차면 `last_ts` 를 바꾸지 않는다 (다음 loop에서 다시 넣는다). A는 시도할 때 `last_ts` 를 바꾸고 `drop_counts` 를 센다. B는 image 목록을 정렬하고 A는 정렬하지 않는다. A에는 `FSRR_RATE_REPLICATE` 분기, `update_intervals`, `swap_view_queue`, `reset_counters` 가 있다.
- `video_reader_process`: B는 `_downscale(frame)` 을 넣는다. A는 원본 frame을 넣는다.

**Feeder는 같지 않다.** 세 대상 모두 B ↔ A `12b77b4` diff가 비어 있지 않다.

---

## 4. 수집 창 하나에서 판정용 1 s 행이 나오는가

필요한 것: 1 s 행의 `v_score_noreset`, `arrived_cum`, `done_cum` (4.2).

- 7월 runner와 B code 그대로: **나오지 않는다.** B code에는 `metrics.csv` 와 누적 counter가 없다 (3절 마지막 행).
- A `boundguard.py --schedule_name ... --metrics-csv <path>` 와 `FSRR_ACCT_CUM=1` 이면: 열은 생긴다. 행은 1 s timer로 쓴다. 근거는 2절. 단 조건이 있다.
  1. 열은 `view1`–`view4` 만 있다. 수집 schedule에서 `view5` 이상에 vision model이 있는 조합이 platform마다 348 / 540이다. 그 model은 A에서 headless로 돈다. `arrived` 는 feeder가 센다. `done` 은 세지 않는다 (handler가 없다). CSV 열과 `v_score_noreset` 에도 들어가지 않는다.
  2. view1–4에 있는 생성 model (384 / 540 조합) 은 view worker로 돌지 않는다. 그 slot은 행에 값이 없다.
  3. 행은 5 s warm-up 뒤부터다 (`measurement_start_ts`). View fps 합이 0인 tick은 건너뛴다.
  4. 4.2의 "마지막 10 s 행 8개 이상, 공백 2 s 이하" 가 실제로 지켜지는지는 run을 하지 않아 **확인 못 함**.
- 결론: 조합의 모든 foreground view에 대한 1 s 기록은 A code 그대로는 view 4개 이하 조합에서만 나온다. 나머지 조합은 runtime 수정이 필요하다.

---

## 5. 고쳐야 할 것 (고치지 않았다)

허용 파일 (규칙 4): `boundguard.py`, `adaptive_deploy.py`, `unified_viewer.py`, `view_handlers.py`, `runtime/background_llm.py`, `runtime/bg_entry.py`, `scripts/run_scenario.py`.

### 5a. Counter 기록을 위해
| 파일 | 이유 (근거) | 허용 |
|---|---|---|
| repo B `xgboost_model/full_collection_540/scripts/collect_run.py` | 없는 진입점 `schedule_executor_main.py` (`:68`). cwd/ROOT가 repo B (`:14`, `:70`). `--metrics-csv` 없음 (`:68-69`). SIGKILL (`:81`). stdout `DEVNULL` (`:71`). 없는 출력 dir (`:15-18`). A의 JSON에 없는 key를 읽는다 (`:104-105`, `:119-121`) | **허용 밖** (repo B, 읽기 전용. 규칙 1) |
| `unified_viewer.py` | CSV 열과 `v_score`/`v_score_noreset` 가 view1–4만 다룬다 (`:1961`, `:2015`, `:2089`, `:2107`). Headless 출력 drainer는 완료를 세지 않는다 | 허용 |
| `view_handlers.py` | `done`/`late` 는 `record_latency` 에서만 센다 (`:306-312`) | 허용 |
| `boundguard.py` | `_end_of_run`, `_acct_final` 이 view1–4만 돈다 (`:978`, `:1015`). `--schedule_name` 경로는 스스로 `app.quit` 하지 않는다 (`:306-326`) | 허용 |

Runner를 고칠 수 없으니 새 runner가 있어야 한다. 규칙 6은 새 script를 `jsa_rerun/` 아래에 두게 한다. 이것은 기존 파일 수정이 아니다.

### 5b. 7월과 같은 조건을 위해 (3절의 차이)
| 파일 | 차이 | 허용 |
|---|---|---|
| `unified_viewer.py` | warm-up 5 s 고정, `DISABLE_VISUALIZATION` 없음, view 최대 4, 생성 model을 view로 돌리지 않음, JSON에 y2/y3 key 없음, video reader `Thread` | 허용 |
| `boundguard.py` | 실행 = duration + 1 (B는 + 20) | 허용 |
| `view_handlers.py` | throughput 식 (`1000/avg_infer_time`). Feeder 두 개가 B와 다르다 | 파일은 허용. **Feeder 동작 변경은 규칙 10에 걸린다** |
| `runtime/background_llm.py` | 생성 model이 view가 아니라 background process로만 돈다 | 허용 |
| `model_processors.py` | `video_reader_process` (downscale), worker 함수 구성 (diff 541줄) | **허용 밖** |
| `utils.py`, `timing_utils.py` | `RESULT_TIME_FILE` 을 env로 바꿀 수 없다 (run별 trace 경로) | **허용 밖** |
| `model_registry.py` | 내용이 다르다 (53줄). 수집 schedule의 9개 이름은 양쪽에서 모두 풀린다 | **허용 밖** (규칙 5, 수정 금지) |
| 수집 schedule `collect_cpu_{gpu,npu}.yaml` | repo A에 없다 | repo B 파일. 읽기만 한다 |

---

## 6. 판정

**수정 필요 (목록)** — 5a, 5b.

확인 못 함
- 수집 때 working tree의 미commit 변경. 수집 때 runner가 `332a1a5` 사본과 같은지. 실제 argv.
- SIGTERM 경로로 `[ACCT_FINAL]` 이 실제로 찍히는지. 4.2의 행 수와 공백 조건이 실제로 지켜지는지. 둘 다 run이 필요하다.
