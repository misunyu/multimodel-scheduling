# changes_after_start (v4.3 stage 4)

집계 script를 campaign 시작 뒤에 고치면 여기에 적는다. 실행 script는 고치지 않는다.


## 1. `06_results/export_load.py` (2026-12-09T03:15Z, campaign 끝난 뒤)

- 무엇: 3.8의 `feeder_cfg` 기준 설정 도착 수를 더했다. 열 `set_rate_cfg`, `expected_cfg`, `ratio_cfg`, `q_cfg`, `n_copies_cfg`.
- 기존 열 (schedule 기준) 은 바꾸지 않았다.
- 정의는 script 머리말의 "v4.3 3.8 addition" 에 값을 계산하기 전에 적었다.
- 시작 때 sha256 `6a58fc4f…`, 바꾼 뒤 sha256 `345e65e7a34bb1a76e8f7428682680dc42c965c5b8b0a8f8b2cc549992365616`.
- 이 script는 campaign 중 실행 script가 쓰지 않는다 (집계 전용).

## 2. `06_results/aggregate_v43.py` (2026-12-09, 첫 실행 뒤 수정)

- 무엇: LLM 완료 token/s의 장치별 값의 분자를 고쳤다. 이제 그 장치에 머문 구간 안에 끝난 호출의 `n_out` 만 센다.
- 까닭: 첫 실행에서 CPU의 run별 값 최댓값이 279.48 token/s로 나왔다. 분자는 그 장치의 모든 호출이었고, 분모는 run 구간 [첫 행, 마지막 행] 으로 자른 머문 시간이었다. Run 끝의 정지에서 끝난 호출이 분자에만 들어갔다. 분자와 분모의 구간을 맞춘 것이고, 정의 (3.10) 는 바꾸지 않았다.
- Run 전체의 완료 token/s, 공통 구간의 LLM token/s, y3는 바뀌지 않는다.
- 머리말에 "Correction" 으로 적었다.

## 3. `06_results/aggregate_v43.py` (2026-12-09, 추가)

- 무엇: shedding run의 `[SHED]` 로그 줄에서 기준 값 (Q, μ̂, λ̂, D, T) 과 판정 때의 V, 발동 여부를 읽는 열을 더했다. 예정 판정 시각을 epoch으로 바꿔 적는다.
- 까닭: 4.4가 요구하는 기준 값이 `[T]` 줄에는 없고 `[SHED]` 줄에만 있다. 기존 열과 정의는 바꾸지 않았다.
