1. **학습 data의 부하 미달** (`03_predictor_check/predictor_data_check.md`, 7월 수집 data).
   - Feeder가 설정 rate를 못 넣은 view가 있는 창: 580 / 1,080 (gpu 324 / 540, npu 256 / 540). 15개 set 모두에 걸린다. View 수는 1,038이다.
   - mobilenet_v2의 설정 rate는 814–2,443 req/s, 받은 rate는 최대 143 req/s다 (비 ≤ 0.176). resnet50은 설정 157–629 req/s, 받은 rate는 최대 160 req/s다.
   - 걸리는 label은 y1, y2다. y2의 offered는 `infps × 창 길이` 라서, 도착하지 않은 request도 miss로 센다. Feature `view.infps` 도 실제 도착 rate와 다르다.
2. **실험의 실제 도착 rate와 묶음 도착 (`n_copies`, 12월).** 부하 증가 뒤 전체 구간의 도착 비 (`feeder_cfg` 기준) 는 모든 유효 run, 모든 view에서 0.9994–1.0035다. Video feeder는 한 번에 `n_copies` 개를 넣는다. 45 fps에서 2, 60과 80 fps에서 3, 90 fps에서 4다. Image feeder는 1이다. Scenario와 view별 표:

{{ARRIVAL}}

3. **F8로 바뀐 동작.** Revert가 LLM도 복귀 목표로 되돌린다 (`bg.sync` 를 부른 뒤 vision hot-swap). Revert로 끝난 유효 run은 28개다. 그중 LLM 이동이 필요했던 run은 10개다. 그 `bg.sync` 길이는 4.025–14.148 s (중앙값 9.631 s) 다. 그래서 실제 마지막 행이 예정 끝 (`revert_start + hold_s`) 보다 최대 13.916 s 늦다. 예정 끝의 정의는 바꾸지 않았다. `revert_placement` 는 28개 모두 "일치" 다.
4. **Controller의 V와 평가용 V.** Controller는 `v_score` 와 검증 창의 값을 쓴다. `v_score` 는 reset (`_begin_measurement_window`) 으로 latency window가 비워진다. 평가용 V는 `v_score_noreset` 이다. Reset으로 비워지지 않는 window로 같은 식을 계산한다.
   - 유효 run 553개에서, run 전체의 복구 시각 (`t_recover`) 과 peak V는 두 V가 모두 같았다.
   - 검증 결정 때 controller가 쓴 V (`validate_end` 의 V, `advance` 의 V) 와, 시각이 가장 가까운 1 s 행의 `v_score_noreset` 을 대조했다. 후보 295개 가운데 ε의 같은 쪽인 것은 256개다. Controller V > ε 이고 평가용 V ≤ ε 인 것은 3개, 그 반대는 36개다. 두 값은 같은 시각의 값이 아니다 (가장 가까운 행).
5. **검증이 서비스 시작보다 먼저 시작한 양 (`pre_service_s`).**

{{PRESVC}}

6. **학습 data를 모은 runtime (repo B `69dffc4`) 과 실험 runtime (repo A `12b77b4`) 의 차이** (`04_pilot3/collect_link_check.md` 3절). 양쪽에 있고 내용이 다른 파일의 diff 줄 수: `unified_viewer.py` 2,355, `view_handlers.py` 647, `model_processors.py` 541, `utils.py` 211, `input_rate_dialog.ui` 119, `run_tests_schedules.sh` 122, `schedule_generator_display.ui` 87, `timing_utils.py` 58. 전체 목록은 그 문서에 있다.
7. **전환 중 유실 수의 분포 (전환 종류별, 유효 run, 12월).**

{{XFER}}

   - Hot-swap에서 한 frame이 `done` 과 `xfer_lost` 에 함께 들어갈 수 있는 경쟁 구간이 하나 있다. 옛 output queue를 재고 비우는 사이에, handler가 옛 queue에서 하나를 이미 꺼내던 중인 경우다 (`04_pilot3/xfer_once_check.md` 2절). 일어났는지는 frame 단위 기록이 없어 확인 못 함이다.
8. **CPU의 LLM child를 멈출 때의 대기와 `bg.sync` 의 길이 (방향별).** CPU child의 정지 (apply_start → apply_done) 는 149번이다. 0.765–9.904 s, 중앙값 7.538 s다. GPU child는 중앙값 0.717 s, NPU child는 2.542 s다. CPU에서 나오는 이동 (`bg.sync`) 은 cpu → gpu 7.788–11.323 s, cpu → npu 7.837–11.344 s다. Revert의 cpu → gpu 이동은 13.486–14.148 s다. 전체 표는 9절에 있다.
9. **장치별 LLM 처리량 (두 지표).** 9절의 "LLM 처리량" 표다. y3는 `decode_tps` 가 비어 있어 "정의 다름 (prefill 포함)" 으로 계산했다. 호출 평균 y3: cpu 6.18, gpu 176.83, npu 20.36 token/s. 장치에 머문 시간 기준 완료 token/s의 run별 중앙값: cpu 5.97, gpu 175.74, npu 20.43 token/s.
10. **Controller가 켜지는 시각은 무엇으로 정해지는가.** Schedule의 구간 길이 (stable 15 s, burst 10 s 의 timer) 로 정해진다 (11절). `controller_active − rate_change` 의 cell별 중앙값: 묶음 1은 10.00–10.92 s다. 묶음 3은 같은 후보 다른 순서 10.03–10.06 s, 순위 없는 탐색 10.22–10.24 s, N_cand 10.00 s, Oracle-first Q1.3 10.90–10.92 s, Oracle-first Q3 13.88 s, Oracle-first Q5 15.81 s, C3 21.91–21.97 s다. Run별 값은 11절 표와 `per_run.csv` 에 있다.
11. **첫 위반이 부하 증가보다 앞선 run의 수.**

{{FVB}}
