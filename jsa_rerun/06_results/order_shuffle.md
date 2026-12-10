# 같은 후보, 다른 순서

- 규칙: `order_shuffle.py` 머리말. 측정 시기 2026-12. 해석은 붙이지 않는다.
- 섞은 순서는 run마다 순열이 다르다. 평균은 "순위 정보를 쓰지 않을 때의 기대"로 읽는다.
- "순위 없는 탐색" (후보 집합이 다름) 의 결과와 합치지 않는다.

## q3

- 부하 증가 때의 배치 (combination_burst): gggg.
- 주 실험 후보 (예측 순서): 1. gggg (실패, 건너뜀), 2. ggcg (실패), 3. gcgg (실패), 4. cggg (실패), 5. gggc (만족).
- 예측 순서에서 첫 만족 배치의 위치 (건너뛴 후보 제외): 4.
- 무작위 순열 120개에서의 기대 위치 (정확한 값): 2.8000.
- 위치별 순열 수: 1: 30, 2: 24, 3: 24, 4: 24, 5: 18.

| run | 순서 | 경로 | 확정 / 복귀 배치 | k | E1 (s) | E2 (s) | E3 (s) | 복구 | 지속시간 (첫 위반부터, s) | 공통 구간 판정 | miss (공통) | 위반 시간 (공통, s) | 위반 적분 (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 예측 r0 | gggg ggcg gcgg cggg gggc | commit | cand_5 = gggc (만족) | 4 | 23.39 | 26.397 |  | 복구 | 27.497 | 복구 | 0.23148 | 27.497 | 431.956 | 59.0 |
| 예측 r1 | gggg ggcg gcgg cggg gggc | commit | cand_5 = gggc (만족) | 4 | 21.765 | 24.9 |  | 복구 | 25.518 | 복구 | 0.23507 | 25.517 | 366.042 | 57.0 |
| 예측 r2 | gggg ggcg gcgg cggg gggc | commit | cand_5 = gggc (만족) | 4 | 21.786 | 24.899 |  | 복구 | 25.972 | 복구 | 0.22618 | 25.972 | 330.805 | 58.0 |
| 예측 r3 | gggg ggcg gcgg cggg gggc | commit | cand_5 = gggc (만족) | 4 | 22.808 | 25.9 |  | 복구 | 27.501 | 복구 | 0.2293 | 27.501 | 385.029 | 58.0 |
| 예측 r4 | gggg ggcg gcgg cggg gggc | commit | cand_5 = gggc (만족) | 4 | 22.543 | 25.699 |  | 복구 | 26.5 | 복구 | 0.22923 | 25.534 | 276.224 | 58.0 |
| 섞음 r0 | cggg gggg gcgg ggcg gggc | commit | cand_5 = gggc (만족) | 5 | 26.513 | 29.6 |  | 복구 | 26.504 | 복구 | 0.24085 | 26.504 | 257.376 | 65.0 |
| 섞음 r1 | gggg cggg ggcg gggc gcgg | commit | cand_4 = gggc (만족) | 3 | 19.667 | 22.8 |  | 복구 | 19.67 | 복구 | 0.19263 | 19.67 | 155.29 | 48.0 |
| 섞음 r2 | gggg cggg ggcg gcgg gggc | commit | cand_5 = gggc (만족) | 4 | 23.803 | 26.899 |  | 복구 | 27.95 | 복구 | 0.25491 | 27.949 | 287.578 | 57.0 |
| 섞음 r3 | gcgg gggc gggg ggcg cggg | commit | cand_2 = gggc (만족) | 2 | 15.324 | 18.299 |  | 복구 | 18.415 | 복구 | 0.21013 | 18.414 | 143.655 | 38.0 |
| 섞음 r4 | cggg gggg ggcg gggc gcgg | commit | cand_4 = gggc (만족) | 4 | 22.611 | 25.799 |  | 복구 | 23.563 | 복구 | 0.19904 | 23.563 | 180.745 | 53.0 |

- 예측 순서 5 run: 복구 5/5; 평균 {"k_evaluated": 4.0, "miss_common": 0.2303, "viol_time_common": 26.4042, "viol_integral_common": 358.0112, "llm_tps_common": 58.0, "miss_rate": 0.2096}.
- 섞은 순서 5 run (순위 정보를 쓰지 않을 때의 기대): 복구 5/5; 평균 {"k_evaluated": 3.6, "miss_common": 0.2195, "viol_time_common": 23.22, "viol_integral_common": 204.9288, "llm_tps_common": 52.2, "miss_rate": 0.1899}.

## q5

- 부하 증가 때의 배치 (combination_burst): nnnn.
- 주 실험 후보 (예측 순서): 1. nnnn (실패, 건너뜀), 2. nnnc (만족), 3. ncnn (실패), 4. nncn (실패), 5. cnnn (실패).
- 예측 순서에서 첫 만족 배치의 위치 (건너뛴 후보 제외): 1.
- 무작위 순열 120개에서의 기대 위치 (정확한 값): 2.8000.
- 위치별 순열 수: 1: 30, 2: 24, 3: 24, 4: 24, 5: 18.

| run | 순서 | 경로 | 확정 / 복귀 배치 | k | E1 (s) | E2 (s) | E3 (s) | 복구 | 지속시간 (첫 위반부터, s) | 공통 구간 판정 | miss (공통) | 위반 시간 (공통, s) | 위반 적분 (공통) | LLM token/s (공통) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 예측 r0 | nnnn nnnc ncnn nncn cnnn | revert | cand_2 = nnnc (만족) | 4 |  |  | 56.218 | 복구 | 61.0 | 복구 | 0.4961 | 36.306 | 1086.144 | 12.0 |
| 예측 r1 | nnnn nnnc ncnn nncn cnnn | commit | cand_2 = nnnc (만족) | 1 | 25.198 | 28.3 |  | 복구 | 25.21 | 복구 | 0.35666 | 16.21 | 402.272 | 9.0 |
| 예측 r2 | nnnn nnnc ncnn nncn cnnn | commit | cand_2 = nnnc (만족) | 1 | 24.796 | 27.9 |  | 복구 | 24.81 | 복구 | 0.34045 | 15.81 | 386.582 | 9.0 |
| 예측 r3 | nnnn nnnc ncnn nncn cnnn | commit | cand_2 = nnnc (만족) | 1 | 25.372 | 28.499 |  | 복구 | 25.385 | 복구 | 0.34897 | 16.387 | 406.795 | 9.0 |
| 예측 r4 | nnnn nnnc ncnn nncn cnnn | commit | cand_2 = nnnc (만족) | 1 | 24.498 | 27.599 |  | 복구 | 24.508 | 복구 | 0.32669 | 14.508 | 367.306 | 8.0 |
| 섞음 r0 | nncn nnnn ncnn nnnc cnnn | commit | cand_4 = nnnc (만족) | 4 | 35.65 | 38.7 |  | 복구 | 39.502 | 복구 | 0.48087 | 30.5 | 765.376 | 11.0 |
| 섞음 r1 | nnnn nncn nnnc cnnn ncnn | commit | cand_3 = nnnc (만족) | 2 | 28.167 | 31.3 |  | 복구 | 28.169 | 복구 | 0.38596 | 19.169 | 441.993 | 10.0 |
| 섞음 r2 | nnnn nncn nnnc ncnn cnnn | commit | cand_3 = nnnc (만족) | 2 | 28.063 | 31.199 |  | 복구 | 28.058 | 복구 | 0.3578 | 18.054 | 405.177 | 9.0 |
| 섞음 r3 | ncnn cnnn nnnn nnnc nncn | commit | cand_4 = nnnc (만족) | 4 | 34.435 | 37.539 |  | 복구 | 34.476 | 복구 | 0.46873 | 25.476 | 796.709 | 11.0 |
| 섞음 r4 | nncn nnnn nnnc cnnn ncnn | commit | cand_3 = nnnc (만족) | 3 | 31.481 | 34.6 |  | 복구 | 31.497 | 복구 | 0.41085 | 21.497 | 585.463 | 10.0 |

- 예측 순서 5 run: 복구 5/5; 평균 {"k_evaluated": 1.6, "miss_common": 0.3738, "viol_time_common": 19.8442, "viol_integral_common": 529.8198, "llm_tps_common": 9.4, "miss_rate": 0.3132}.
- 섞은 순서 5 run (순위 정보를 쓰지 않을 때의 기대): 복구 5/5; 평균 {"k_evaluated": 3.0, "miss_common": 0.4208, "viol_time_common": 22.9392, "viol_integral_common": 598.9436, "llm_tps_common": 10.2, "miss_rate": 0.3625}.

