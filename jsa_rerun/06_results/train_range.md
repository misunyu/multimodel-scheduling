# `gkf_*` 의 학습 범위, controller가 켜지는 시각 (장비 없음)

Script: `jsa_rerun/06_results/train_range.py`. 규칙은 script 머리말에 있다. 해석은 붙이지 않는다.

## 1. 학습 범위

| 조건 | 학습 표 | Model set (schedule) | 학습 data에 있음 | 범위 밖 (model, 구간, rate) 수 | Schedule 수 (bundle 1) |
|---|---|---|---|---|---|
| Q1.3 GPU | gpu | `mobilenet_v2,resnet50,yolo11s` | 있음 | 7 | 2 |
| Q1.3 NPU | npu | `mobilenet_v2,resnet50,yolo11s` | 있음 | 7 | 2 |
| Q3 | gpu | `llama1b,mobilenet_v2,resnet50,yolo11s` | 없음 | 10 | 2 |
| Q5 | npu | `llama1b,mobilenet_v2,resnet50,yolo11s` | 없음 | 10 | 2 |
| Q4 | gpu | `resnet50,yolo11l,yolo11m,yolo11x` | 없음 | 10 | 2 |

- Q1.3 GPU: bundle 1 method = Adaptive, BoundGuard, Static, Stop-restart. 같은 구간에 같은 model이 두 번 나오는 곳 없음.
- Q1.3 NPU: bundle 1 method = Adaptive, BoundGuard, Static, Stop-restart. 같은 구간에 같은 model이 두 번 나오는 곳 없음.
- Q3: bundle 1 method = Adaptive, BoundGuard, Static, Stop-restart. 같은 구간에 같은 model이 두 번 나오는 곳 없음.
- Q5: bundle 1 method = Adaptive, BoundGuard, Static, Stop-restart. 같은 구간에 같은 model이 두 번 나오는 곳 없음.
- Q4: bundle 1 method = A, Adaptive, B, BoundGuard, C. 같은 구간에 같은 model이 두 번 나오는 곳 없음.

### Model별 설정 rate와 학습 rate의 범위

| 조건 | model | 구간 | 설정 rate (`infps`) | 학습 최소 | 학습 최대 | 범위 안 |
|---|---|---|---|---|---|---|
| Q1.3 GPU | mobilenet_v2 | combination_stable | 25 | 814.332 | 2442.996 | 아니오 |
| Q1.3 GPU | mobilenet_v2 | combination_burst | 45 | 814.332 | 2442.996 | 아니오 |
| Q1.3 GPU | mobilenet_v2 | cand_* | 45 | 814.332 | 2442.996 | 아니오 |
| Q1.3 GPU | resnet50 | combination_stable | 25 | 157.332 | 629.328 | 아니오 |
| Q1.3 GPU | resnet50 | combination_burst | 45 | 157.332 | 629.328 | 아니오 |
| Q1.3 GPU | resnet50 | cand_* | 45 | 157.332 | 629.328 | 아니오 |
| Q1.3 GPU | yolo11s | combination_stable | 25 | 44.928 | 179.712 | 아니오 |
| Q1.3 GPU | yolo11s | combination_burst | 45 | 44.928 | 179.712 | 예 |
| Q1.3 GPU | yolo11s | cand_* | 45 | 44.928 | 179.712 | 예 |
| Q1.3 NPU | mobilenet_v2 | combination_stable | 25 | 814.332 | 2442.996 | 아니오 |
| Q1.3 NPU | mobilenet_v2 | combination_burst | 45 | 814.332 | 2442.996 | 아니오 |
| Q1.3 NPU | mobilenet_v2 | cand_* | 45 | 814.332 | 2442.996 | 아니오 |
| Q1.3 NPU | resnet50 | combination_stable | 25 | 157.332 | 629.328 | 아니오 |
| Q1.3 NPU | resnet50 | combination_burst | 45 | 157.332 | 629.328 | 아니오 |
| Q1.3 NPU | resnet50 | cand_* | 45 | 157.332 | 629.328 | 아니오 |
| Q1.3 NPU | yolo11s | combination_stable | 25 | 44.928 | 179.712 | 아니오 |
| Q1.3 NPU | yolo11s | combination_burst | 45 | 44.928 | 179.712 | 예 |
| Q1.3 NPU | yolo11s | cand_* | 45 | 44.928 | 179.712 | 예 |
| Q3 | llama1b | combination_stable | 2 | 0.138 | 0.414 | 아니오 |
| Q3 | llama1b | combination_burst | 2 | 0.138 | 0.414 | 아니오 |
| Q3 | llama1b | cand_* | 2 | 0.138 | 0.414 | 아니오 |
| Q3 | mobilenet_v2 | combination_stable | 25 | 814.332 | 2442.996 | 아니오 |
| Q3 | mobilenet_v2 | combination_burst | 80 | 814.332 | 2442.996 | 아니오 |
| Q3 | mobilenet_v2 | cand_* | 80 | 814.332 | 2442.996 | 아니오 |
| Q3 | resnet50 | combination_stable | 25 | 157.332 | 629.328 | 아니오 |
| Q3 | resnet50 | combination_burst | 80 | 157.332 | 629.328 | 아니오 |
| Q3 | resnet50 | cand_* | 80 | 157.332 | 629.328 | 아니오 |
| Q3 | yolo11s | combination_stable | 25 | 44.928 | 179.712 | 아니오 |
| Q3 | yolo11s | combination_burst | 80 | 44.928 | 179.712 | 예 |
| Q3 | yolo11s | cand_* | 80 | 44.928 | 179.712 | 예 |
| Q5 | llama1b | combination_stable | 2 | 0.138 | 0.414 | 아니오 |
| Q5 | llama1b | combination_burst | 2 | 0.138 | 0.414 | 아니오 |
| Q5 | llama1b | cand_* | 2 | 0.138 | 0.414 | 아니오 |
| Q5 | mobilenet_v2 | combination_stable | 25 | 814.332 | 2442.996 | 아니오 |
| Q5 | mobilenet_v2 | combination_burst | 80 | 814.332 | 2442.996 | 아니오 |
| Q5 | mobilenet_v2 | cand_* | 80 | 814.332 | 2442.996 | 아니오 |
| Q5 | resnet50 | combination_stable | 25 | 157.332 | 629.328 | 아니오 |
| Q5 | resnet50 | combination_burst | 80 | 157.332 | 629.328 | 아니오 |
| Q5 | resnet50 | cand_* | 80 | 157.332 | 629.328 | 아니오 |
| Q5 | yolo11s | combination_stable | 25 | 44.928 | 179.712 | 아니오 |
| Q5 | yolo11s | combination_burst | 80 | 44.928 | 179.712 | 예 |
| Q5 | yolo11s | cand_* | 80 | 44.928 | 179.712 | 예 |
| Q4 | resnet50 | combination_stable | 25 | 157.332 | 629.328 | 아니오 |
| Q4 | resnet50 | combination_burst | 90 | 157.332 | 629.328 | 아니오 |
| Q4 | resnet50 | cand_* | 90 | 157.332 | 629.328 | 아니오 |
| Q4 | yolo11l | combination_stable | 25 | 13.968 | 41.904 | 예 |
| Q4 | yolo11l | combination_burst | 90 | 13.968 | 41.904 | 아니오 |
| Q4 | yolo11l | cand_* | 90 | 13.968 | 41.904 | 아니오 |
| Q4 | yolo11m | combination_stable | 25 | 18.106 | 54.318 | 예 |
| Q4 | yolo11m | combination_burst | 90 | 18.106 | 54.318 | 아니오 |
| Q4 | yolo11m | cand_* | 90 | 18.106 | 54.318 | 아니오 |
| Q4 | yolo11x | combination_stable | 25 | 7.065 | 21.195 | 아니오 |
| Q4 | yolo11x | combination_burst | 90 | 7.065 | 21.195 | 아니오 |
| Q4 | yolo11x | cand_* | 90 | 7.065 | 21.195 | 아니오 |

### 학습 표의 model별 rate 값 (장치 합침)

| 학습 표 | model | 서로 다른 rate 값 |
|---|---|---|
| gpu | llama1b | 0.138, 0.207, 0.276, 0.414 |
| gpu | mobilenet_v2 | 814.332, 1221.498, 1628.664, 2442.996 |
| gpu | resnet50 | 157.332, 235.998, 314.664, 471.996, 629.328 |
| gpu | yolo11l | 13.968, 20.952, 27.936, 41.904 |
| gpu | yolo11m | 18.106, 27.159, 36.212, 54.318 |
| gpu | yolo11s | 44.928, 67.392, 89.856, 134.784, 179.712 |
| gpu | yolo11x | 7.065, 10.598, 14.13, 21.195 |
| npu | llama1b | 0.138, 0.207, 0.276, 0.414 |
| npu | mobilenet_v2 | 814.332, 1221.498, 1628.664, 2442.996 |
| npu | resnet50 | 157.332, 235.998, 314.664, 471.996, 629.328 |
| npu | yolo11s | 44.928, 67.392, 89.856, 134.784, 179.712 |

- 학습 표 행 수: gpu 540, npu 540. 학습 표의 model set 수: gpu 15, npu 15.
- `infps` 는 schedule과 학습 수집 schedule (`collect_cpu_{gpu,npu}.yaml`) 의 같은 이름의 필드다. 생성 model (llama1b) 도 같은 필드를 비교했다.

## 2. Controller가 켜지는 시각

작업 저장소 HEAD `457136d1674ecbe56e649978545d58dd4f52f325`.

| 파일 | sha256 (작업 트리) | HEAD의 파일과 같음 |
|---|---|---|
| `boundguard.py` | `fb265160ea161edada9a237e31c61a8f356eb56d510edf6d8cc25609b521f189` | 예 |
| `adaptive_deploy.py` | `5d30b2f98258bd6af03a0a613418c83176ba471bd96106289081a07f0f052a30` | 예 |
| `unified_viewer.py` | `4af77ec751d43f3dc78b01f755ae41859be44557ee67f6f21ac41a8180707668` | 예 |

`controller_active` 문자열이 있는 행 (세 파일 전체): `boundguard.py:1349`, `boundguard.py:1350`, `boundguard.py:1351`.

**(a) Event를 찍는 곳.** `_maybe_start_qos_trigger(combo)` 안이다. 그 combo에 trigger policy가 없으면 바로 돌아간다. 있으면 run에서 처음 한 번만 찍는다. 이 행들은 V를 읽기 전에 있다 (V를 읽는 poll은 같은 함수의 뒤쪽에서 만든다).

`boundguard.py:1343-1351`

```python
    def _maybe_start_qos_trigger(self, combo):
        self._qos_advance_fired = False
        self._stop_qos_poll()
        policy = self.combo_triggers.get(combo)
        if not policy:
            return
        if _PHASE_TS and not getattr(self, '_t_controller_active', False):
            self._t_controller_active = True
            _tlog("controller_active", combo=combo, policy=policy)
```

**(b) Trigger policy의 출처.** `combo_triggers` 는 명령행 `--combo-trigger COMBO=POLICY` 로만 채운다.

`boundguard.py:1945-1956`

```python
    combo_triggers: dict = {}
    for spec in (args.combo_trigger or []):
        if "=" not in spec:
            print(f"[Main] WARNING: ignoring malformed --combo-trigger '{spec}'")
            continue
        name, _, pol = spec.partition("=")
        pol = pol.strip()
        if pol not in ("v-above", "validate"):
            print(f"[Main] WARNING: unknown --combo-trigger policy '{pol}' "
                  f"for combo '{name}'; must be one of: v-above, validate")
            continue
        combo_triggers[name.strip()] = pol
```

`campaign_plan.json` (bundle 1) 의 trigger와 구간 길이:

| scenario | method | triggers | durations |
|---|---|---|---|
| q13gpu | Adaptive | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q13gpu | BoundGuard | cand_1=validate, cand_2=validate, cand_3=validate, cand_4=validate, cand_5=validate | combination_stable=15, combination_burst=10, cand_1=20, cand_2=20, cand_3=20, cand_4=20, cand_5=45 |
| q13gpu | Static | (없음) | combination_burst=100 |
| q13gpu | Stop-restart | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q13npu | Adaptive | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q13npu | BoundGuard | cand_1=validate, cand_2=validate, cand_3=validate, cand_4=validate, cand_5=validate | combination_stable=15, combination_burst=10, cand_1=20, cand_2=20, cand_3=20, cand_4=20, cand_5=45 |
| q13npu | Static | (없음) | combination_burst=100 |
| q13npu | Stop-restart | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q3 | Adaptive | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q3 | BoundGuard | cand_1=validate, cand_2=validate, cand_3=validate, cand_4=validate, cand_5=validate | combination_stable=15, combination_burst=10, cand_1=20, cand_2=20, cand_3=20, cand_4=20, cand_5=45 |
| q3 | Static | (없음) | combination_burst=100 |
| q3 | Stop-restart | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q4 | A | cand_1=v-above, cand_2=v-above, cand_3=v-above, cand_4=v-above, cand_5=v-above | combination_stable=15, combination_burst=10, cand_1=20, cand_2=20, cand_3=20, cand_4=20, cand_5=45 |
| q4 | Adaptive | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q4 | B | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q4 | BoundGuard | cand_1=validate, cand_2=validate, cand_3=validate, cand_4=validate, cand_5=validate | combination_stable=15, combination_burst=10, cand_1=20, cand_2=20, cand_3=20, cand_4=20, cand_5=45 |
| q4 | C | cand_1=validate, cand_2=validate, cand_3=validate, cand_4=validate, cand_5=validate | combination_stable=15, combination_burst=10, cand_1=20, cand_2=20, cand_3=20, cand_4=20, cand_5=45 |
| q5 | Adaptive | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |
| q5 | BoundGuard | cand_1=validate, cand_2=validate, cand_3=validate, cand_4=validate, cand_5=validate | combination_stable=15, combination_burst=10, cand_1=20, cand_2=20, cand_3=20, cand_4=20, cand_5=45 |
| q5 | Static | (없음) | combination_burst=100 |
| q5 | Stop-restart | (없음) | combination_stable=15, combination_burst=10, cand_1=75 |

- `combination_stable` 과 `combination_burst` 에 trigger가 있는 run은 위 표에 없다. Trigger가 없는 method (표에서 "(없음)") 의 run에서는 이 event가 찍히지 않는다 (위 (a) 의 `if not policy: return`).

**(c) Trigger가 없는 구간이 끝나는 방법.** 구간 길이 (`combo_durations`, 명령행 `--combo-duration`) 로 timer를 건다. 이 timer가 `_after_stop` 을 부르고, `_after_stop` 이 다음 combo로 넘어간다.

`boundguard.py:529-539`

```python
        # Apply 1-second warmup: run for duration+1, but measurement starts after 1s inside viewer
        measured_duration = int(self.combo_durations.get(combo, self.default_duration))
        if measured_duration < 1:
            measured_duration = 1
        # If capped, ensure we don't exceed remaining time (include 1s warm-up)
        if getattr(self, '_end_time', None) is not None:
            remaining = max(0, int(self._end_time - time.time()))
            # Reserve 1 second for warm-up; run for at least 1 second if remaining is small
            run_duration = max(1, min(measured_duration + 1, remaining))
        else:
            run_duration = measured_duration + 1
```

`boundguard.py:628-641`

```python
        if adaptive or reactive or static or self._next_transition_is_inplace():
            # Fire 1 second before timed_shutdown (which fires at run_duration*1000)
            after_ms = max(1000, (run_duration - 1) * 1000)
        else:
            after_ms = (run_duration * 1000) + 1000

        self._duration_timer = QTimer(self._viewer if self._viewer else None)
        self._duration_timer.setSingleShot(True)
        if _PHASE_TS:
            self._duration_timer.timeout.connect(
                self._cap_timeout_handler(combo, time.monotonic(), after_ms / 1000.0))
        else:
            self._duration_timer.timeout.connect(self._after_stop)
        self._duration_timer.start(after_ms)
```

`boundguard.py:1655-1656`

```python
        self._index += 1
        QTimer.singleShot(300, self._run_next)
```

`_run_next` 가 다음 combo (cand_1) 를 적용한 뒤 같은 호출 안에서 (a) 를 부른다:

`boundguard.py:652-655`

```python

        # QoS-driven advancement: optionally replace/complement the timer above
        # with a V(t) poll that shortens the phase when a violation is detected.
        self._maybe_start_qos_trigger(combo)
```

(mode 3 static 경로는 `boundguard.py:401`, mode 0 in-place 경로는 `boundguard.py:433` 에서 같은 함수를 부른다.)

**(d) V로 구간을 줄이는 경로.** `_qos_advance` 는 trigger가 걸린 combo 안에서만 불린다 (`_maybe_start_qos_trigger` 가 만든 poll). 주석의 설명:

`boundguard.py:91-95`

```python
        # QoS-driven advancement: {combo_name: "v-above" | "validate"}.
        #   v-above  : advance as soon as V(t) > epsilon (or combo_durations cap)
        #   validate : wait T_v seconds after entering combo, then check V(t);
        #              if > epsilon advance, otherwise stay (up to combo_durations cap)
        self.combo_triggers = dict(combo_triggers or {})
```

**(e) `rate_change` 를 찍는 곳 (참고).**

`adaptive_deploy.py:280-282`

```python
        if _PHASE_TS:
            _tlog("rate_change", combo=combo_key, path="hot_swap",
                  rates=",".join(f"{vn}:{(v.model_settings.get(vn) or {}).get('infps')}"
```

`unified_viewer.py:1018-1019`

```python
        _tlog("rate_change", combo=getattr(self, 'current_combination', ''), path="start",
              rates=self._rates_str())
```

`unified_viewer.py:1345-1346`

```python
        _tlog("rate_change", combo=getattr(self, 'current_combination', ''), path="in_place",
              rates=self._rates_str())
```

**정리 (code에서 읽은 것만).**

- `controller_active` 는 trigger policy가 있는 첫 combo에 들어갈 때 찍힌다. 이번 campaign의 bundle 1에서 trigger가 있는 combo는 `cand_1`–`cand_5` 뿐이다.
- `cand_1` 로 넘어가는 시각은 앞 구간 (`combination_stable`, `combination_burst`) 의 timer로 정해진다. Timer의 설정값은 위 표의 durations다. 그 뒤 `_after_stop` 의 300 ms `singleShot` 과 `cand_1` 적용이 있다.
- `cand_1` 로 넘어가는 조건 (timer, `_after_stop`, `_index` 진행) 에 V가 들어가지 않는다. 즉 schedule의 구간 길이로 정해진다.
- `_run_next` 는 이 경로에서 V를 읽기는 한다 (아래 행). 읽은 값은 rollback 기준값 (`prev_vscore`, `_prev_stable_vscore`) 으로 넘기거나 저장할 뿐, timer와 combo 진행에는 쓰이지 않는다. Validate/v-above의 V 판정은 event가 찍힌 뒤 시작하는 poll에서 한다.
  - `boundguard.py:453`: `prev_vscore = _live_vscore(self._viewer)`
  - `boundguard.py:564`: `prev_vscore_for_mgr = _live_vscore(self._viewer)`
  - `boundguard.py:592`: `self._prev_stable_vscore = _collect_vscore(self._viewer)`

### Run별 값

Run별 값: per_run.csv 의 controller_active − rate_change, controller_active − 첫 위반 열. 여기서는 계산하지 않았다.

## 입력 파일

| 구분 | 경로 | sha256 |
|---|---|---|
| campaign_plan.json | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/campaign_plan.json` | `c33a7fee2ef1b17b344441064e36d35897a3fa7e8f45011f26ba23400713f3a2` |
| scratch xgboost_model/full_collection_540/scripts/analysis_common.py | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/03_predictor_check/scratch/b_475a208/xgboost_model/full_collection_540/scripts/analysis_common.py` | `5a7f4feea2e951916af908b97731a3fde7313adc08d0e126796d8f5f072ca023` |
| scratch xgboost_model/full_collection_540/cpu_gpu/performance_gpu_full540.json | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/03_predictor_check/scratch/b_475a208/xgboost_model/full_collection_540/cpu_gpu/performance_gpu_full540.json` | `813c915250bc924308223211770639e1ffc89b78665cfbb7c916acd837ed6a9d` |
| scratch xgboost_model/full_collection_540/cpu_npu/performance_npu_full540.json | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/03_predictor_check/scratch/b_475a208/xgboost_model/full_collection_540/cpu_npu/performance_npu_full540.json` | `0fbf775ae5b59cf8a4b778115226334922a158e2db4a1179780e7480073e83d8` |
| scratch xgboost_model/schedules/collection/collect_cpu_gpu.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/03_predictor_check/scratch/b_475a208/xgboost_model/schedules/collection/collect_cpu_gpu.yaml` | `db65e8ee56f1708a14957879336e9bf57b19ec762357e73e64871244d4a92d57` |
| scratch xgboost_model/schedules/collection/collect_cpu_npu.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/03_predictor_check/scratch/b_475a208/xgboost_model/schedules/collection/collect_cpu_npu.yaml` | `bd6c9c2f72a4e7699ca716424db4fbb5ccd1fc07d5b7d3678430b8aed5001d6d` |
| scratch xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/03_predictor_check/scratch/b_475a208/xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json` | `7fec0eea36e9eb98700b87e908475e908d8b5dd23f602459fb56e85da8ba1d1b` |
| jsa_rerun/05_campaign/schedules/q13_persistence_gpu_cpu-gpu.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q13_persistence_gpu_cpu-gpu.yaml` | `548584d71b5a54a3abf1b6f4a1ce2d167e490bc233107f7fbea46e95848b7e88` |
| jsa_rerun/05_campaign/schedules/q13_persistence_gpu_cpu-gpu_failure_only.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q13_persistence_gpu_cpu-gpu_failure_only.yaml` | `7dbdb5dcca7ea4efbb7edae6c8284255286673bd29173309cfdff7bc1384c861` |
| jsa_rerun/05_campaign/schedules/q13_persistence_npu_cpu-npu.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q13_persistence_npu_cpu-npu.yaml` | `7aa228b1460f5657c798f023fbac73081980f01ce017f785939823eb168b151e` |
| jsa_rerun/05_campaign/schedules/q13_persistence_npu_cpu-npu_failure_only.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q13_persistence_npu_cpu-npu_failure_only.yaml` | `0b0e556d1d08b46ac42d5fb5155392ba4df2c827b59a44950f6efa9a965a726f` |
| jsa_rerun/05_campaign/schedules/q3_misprediction_cpu-gpu.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q3_misprediction_cpu-gpu.yaml` | `35ce7076a98423b2fe610b2dfb81f1e2efc361990f377776b72db7b9b34134b8` |
| jsa_rerun/05_campaign/schedules/q3_misprediction_cpu-gpu_failure_only.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q3_misprediction_cpu-gpu_failure_only.yaml` | `a66e065919559e13dc36ae9b735ae1408643dae80451f4331ecc0b09b0b5ca3a` |
| jsa_rerun/05_campaign/schedules/q5_misprediction_cpu-npu.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q5_misprediction_cpu-npu.yaml` | `6eb4e63ac2a16ca9ede1e600972cc13588141b5aa24d383a9cf004a43b666e36` |
| jsa_rerun/05_campaign/schedules/q5_misprediction_cpu-npu_failure_only.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q5_misprediction_cpu-npu_failure_only.yaml` | `d226812349c40658a852579630ea13b6ffc7f317f174503e3f6a13a3aa6fe9e9` |
| jsa_rerun/05_campaign/schedules/q4_infeasible_cpu-gpu.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q4_infeasible_cpu-gpu.yaml` | `a17cd767c43385b150f841601235395b7289298a27cc4d14dafb01071fd6d55d` |
| jsa_rerun/05_campaign/schedules/q4_infeasible_cpu-gpu_reapply_top1.yaml | `/home/msyu/PycharmProjects/fsrr-multimodel-scheduling/jsa_rerun/05_campaign/schedules/q4_infeasible_cpu-gpu_reapply_top1.yaml` | `fdc7d4609331f642e99b77b58d145367420bd7fd0e4fa95375b753a3948fd4e5` |
