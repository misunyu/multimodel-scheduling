### 확인하지 못한 항목

| 항목 | 까닭 |
|---|---|
| 학습 정의 그대로의 y3 (`decode_tps`) | 모든 `bg_gen` 호출에서 `decode_tps` 가 비어 있다. `LLMEngine.infer()` 가 decode 시간을 주지 않는다. 3.10의 대체 계산 (`n_out / 호출 길이`, prefill 포함) 을 쓰고 "정의 다름" 으로 적었다. 완료 token/s는 영향이 없다 |
| 학습 정의 그대로의 실측 점수 S | y2의 deadline이 다르다 (실험 `slo_ms` 15 ms, 학습 `1000/infps × 3`). Frame 단위 기록이 없어 학습의 deadline으로 `late` 를 다시 셀 수 없다. y3도 정의가 다르다. 정의가 다른 항으로 계산한 값만 냈다 (4절, `oracle.md`) |
| Held-out 분석의 `devices` 기준 배치 구분 | `devices` 는 창에서 쓴 장치의 집합이라 배치를 구분하지 못한다. `accel_set` 으로 구분했다 (7절) |
| Hot-swap 경쟁 구간에서 한 frame이 `done` 과 `xfer_lost` 에 함께 들어갔는지 | Frame 단위 기록이 없다 |
| 공통 구간 판정이 "관측 부족" 인 run 2개 (`B3-q5-random-seed20261208-r1`, `B3-q5-random-seed20261211-r4`) | 구간의 마지막 10 s에 `bg.sync` 동안의 행 공백 (11.4–11.5 s) 이 있다. 규칙대로 "관측 부족" 으로 두었다 |
| Stop-restart의 재시작 시 attach 경로 (손실이 0이 아닌 경우) | 이번 campaign의 Stop-restart run에서 재시작 때 잃은 frame은 1건 (view2, 1개) 뿐이다 |

### 지시문과 다르게 된 곳

1. **종류별 첫 run 관문의 종류 분류 (`run_campaign_jsa.py` `kind_of`).** 주 실험의 `run_id` 에 모두 `shedoff` 가 들어 있다. 그래서 묶음 1의 170 시도가 모두 "Shedding 끔" 으로 분류됐다. 관문은 묶음 1의 첫 run (`B1-q13gpu-Static-…-r0`) 에서만 확인됐다. Method별 (Static, Stop-restart 둘, Adaptive, BoundGuard, 변형 A, B, C) 로는 따로 확인되지 않았다.
   - 뒤에서 지시문의 종류대로 다시 나눠 대조했다. 종류마다 처음 나온 run의 첫 시도는 모두 "유효" 였다. Adaptive만 첫 시도가 "실행 실패" 였고, 이것은 관문에 넣지 않는 판정이다. 그 run의 두 번째 시도는 유효였다. 따라서 바른 분류였어도 관문에 걸린 종류는 없다.
   - Campaign 중에는 실행 script를 고치지 않는다는 규칙에 따라 고치지 않았다.
2. **LLM 완료 token/s의 장치별 값.** 첫 집계에서 분자와 분모의 구간이 달랐다. 고쳐서 다시 냈다 (`changes_after_start.md` 2번).
3. **`export_load.py` 에 `feeder_cfg` 기준을 더한 것은 campaign이 끝난 뒤다** (`changes_after_start.md` 1번). 기존 열은 바꾸지 않았다.
4. **`campaign_plan.json` 의 sha256이 시작 때와 다르다.** 묶음 2 뒤 oracle 비교 run 40개를 규칙대로 덧붙였기 때문이다 (4.6). 앞의 505개는 `campaign_plan_v41_505.json` 과 같다. 515개 뒤에 붙은 40개는 모두 묶음 3의 oracle run이다. 다른 실행 script의 sha256은 `campaign_code_sha256.txt` 와 같다.

### 수로만 적는 것 (실패가 아니다)

- 행 단위 계정 초과 (`acct_row_exceed_n` > 0) 인 유효 run: 41개. Run별 횟수는 `per_run.csv`.
- L3 ("배치와 무관") 을 넘은 run: 10개 (6절). Run을 빼지 않았다.
