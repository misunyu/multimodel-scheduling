# N7 추가 run의 값 (평가 기준 v7 10절)

- 같은 W (05_campaign/common_window.json). 전경은 miss_common과 viol_time_common, 배경은 llm_tps_common이다.
- Campaign 값은 참고다. 시기가 다르다 (campaign 2026-12-08, N7 2026-12-10). 한 통계로 합치지 않는다.

## Run별 값

| run | 시도 | 판정 | 경로 | 확정 후보 | k | E1 | E2 | E3 | 복구 | 복구 시각 (t_rate_change 기준 s) | 공통 구간 판정 | dur_common | miss (전경) | 위반 시간 s (전경) | LLM 완료 token/s (배경) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B7-q13gpu-rc_arr-BoundGuard-r0 | 1 | 유효 | commit | ggc | 1 | 10.458 | 13.6 |  | 복구 | 14.46 | 복구 | 14.46 | 0.1338 | 14.001 | 해당 없음 |
| B7-q13gpu-rc_arr-BoundGuard-r1 | 1 | 유효 | commit | ggc | 1 | 9.989 | 13.099 |  | 복구 | 13.954 | 복구 | 13.954 | 0.14043 | 12.999 | 해당 없음 |
| B7-q13gpu-rc_arr-BoundGuard-r2 | 1 | 유효 | commit | ggc | 1 | 10.874 | 14.036 |  | 복구 | 14.946 | 복구 | 14.946 | 0.12095 | 14.93 | 해당 없음 |
| B7-q13gpu-rc_arr-BoundGuard-r3 | 1 | 유효 | commit | ggc | 1 | 9.99 | 13.1 |  | 복구 | 13.978 | 복구 | 13.978 | 0.12302 | 13.0 | 해당 없음 |
| B7-q13gpu-rc_arr-BoundGuard-r4 | 1 | 유효 | commit | ggc | 1 | 9.96 | 12.899 |  | 복구 | 14.951 | 복구 | 14.951 | 0.12858 | 14.001 | 해당 없음 |
| B7-q13npu-rc_arr-BoundGuard-r0 | 1 | 유효 | commit | nnn | 1 | 10.134 | 13.098 |  | 복구 | 14.949 | 복구 | 14.949 | 0.13346 | 13.999 | 해당 없음 |
| B7-q13npu-rc_arr-BoundGuard-r1 | 1 | 유효 | commit | nnn | 1 | 10.934 | 14.033 |  | 복구 | 14.937 | 복구 | 14.937 | 0.13352 | 14.93 | 해당 없음 |
| B7-q13npu-rc_arr-BoundGuard-r2 | 1 | 유효 | commit | nnn | 1 | 11.071 | 14.043 |  | 복구 | 14.946 | 복구 | 14.946 | 0.1274 | 14.941 | 해당 없음 |
| B7-q13npu-rc_arr-BoundGuard-r3 | 1 | 유효 | commit | nnn | 1 | 11.074 | 14.04 |  | 복구 | 14.945 | 복구 | 14.945 | 0.13838 | 14.94 | 해당 없음 |
| B7-q13npu-rc_arr-BoundGuard-r4 | 1 | 유효 | commit | nnn | 1 | 11.895 | 14.041 |  | 복구 | 14.943 | 복구 | 14.943 | 0.12972 | 14.939 | 해당 없음 |
| B7-q3-rc_arr-BoundGuard-r0 | 1 | 실행 실패 | commit | ggcc | 2 | 15.973 | 19.098 |  | 복구 | 16.126 | 복구 | 16.126 | 0.1645 | 15.988 | 36.0 |
| B7-q3-rc_arr-BoundGuard-r0 | 2 | 유효 | commit | ggcc | 2 | 15.423 | 18.597 |  | 복구 | 17.133 | 복구 | 17.133 | 0.16438 | 15.436 | 38.0 |
| B7-q3-rc_arr-BoundGuard-r1 | 1 | 유효 | commit | ggcc | 2 | 13.631 | 16.799 |  | 복구 | 17.339 | 복구 | 17.339 | 0.16713 | 13.645 | 39.0 |
| B7-q3-rc_arr-BoundGuard-r2 | 1 | 유효 | commit | ggcc | 2 | 16.28 | 19.4 |  | 복구 | 17.974 | 복구 | 17.974 | 0.16946 | 16.29 | 39.0 |
| B7-q3-rc_arr-BoundGuard-r3 | 1 | 유효 | commit | ggcc | 2 | 15.077 | 18.099 |  | 복구 | 17.283 | 복구 | 17.283 | 0.16402 | 15.089 | 38.0 |
| B7-q3-rc_arr-BoundGuard-r4 | 1 | 유효 | commit | ggcc | 2 | 15.182 | 18.3 |  | 복구 | 17.38 | 복구 | 17.38 | 0.16091 | 15.19 | 39.0 |
| B7-q5-rc_arr-BoundGuard-r0 | 1 | 유효 | commit | nnnc | 1 | 25.345 | 28.4 |  | 복구 | 16.048 | 복구 | 16.048 | 0.3356 | 15.354 | 8.0 |
| B7-q5-rc_arr-BoundGuard-r1 | 1 | 유효 | commit | nnnc | 1 | 25.386 | 28.589 |  | 복구 | 16.111 | 복구 | 16.111 | 0.33453 | 15.418 | 8.0 |
| B7-q5-rc_arr-BoundGuard-r2 | 1 | 유효 | commit | nnnc | 1 | 22.477 | 25.5 |  | 복구 | 15.692 | 복구 | 15.692 | 0.31183 | 15.498 | 8.0 |
| B7-q5-rc_arr-BoundGuard-r3 | 1 | 유효 | commit | nnnc | 1 | 24.434 | 27.599 |  | 복구 | 15.13 | 복구 | 15.13 | 0.33478 | 14.441 | 8.0 |
| B7-q5-rc_arr-BoundGuard-r4 | 1 | 유효 | commit | nnnc | 1 | 25.958 | 29.1 |  | 복구 | 16.158 | 복구 | 16.158 | 0.34008 | 15.968 | 8.0 |
| B7-q4-rc_arr-BoundGuard-r0 | 1 | 유효 | revert |  | 5 |  |  | 28.897 | 미복구 |  | 미복구 (W에서 중도절단) |  | 0.72163 | 51.307 | 해당 없음 |
| B7-q4-rc_arr-BoundGuard-r1 | 1 | 유효 | revert |  | 5 |  |  | 28.411 | 미복구 |  | 미복구 (W에서 중도절단) |  | 0.71764 | 50.806 | 해당 없음 |
| B7-q4-rc_arr-BoundGuard-r2 | 1 | 유효 | revert |  | 5 |  |  | 28.467 | 미복구 |  | 미복구 (W에서 중도절단) |  | 0.71984 | 50.805 | 해당 없음 |
| B7-q4-rc_arr-BoundGuard-r3 | 1 | 유효 | revert |  | 5 |  |  | 28.343 | 미복구 |  | 미복구 (W에서 중도절단) |  | 0.72604 | 50.81 | 해당 없음 |
| B7-q4-rc_arr-BoundGuard-r4 | 1 | 유효 | revert |  | 5 |  |  | 27.479 | 미복구 |  | 미복구 (W에서 중도절단) |  | 0.71722 | 50.805 | 해당 없음 |

## 조건별 (N7 유효 run, 참고: campaign)

| 조건 | 묶음 | n | 경로 | 공통 구간 판정 | miss (전경) 평균 | 위반 시간 s (전경) 평균 | LLM token/s (배경) 평균 |
|---|---|---|---|---|---|---|---|
| q13gpu | N7 BoundGuard (rc_arr) | 5 | {'commit': 5} | {'복구': 5} | 0.1294 (n=5) | 13.7862 (n=5) |  |
| q13gpu | campaign Static (참고) | 5 | {'fixed': 5} | {'미복구 (W에서 중도절단)': 5} | 0.6698 (n=5) | 58.2508 (n=5) |  |
| q13gpu | campaign Adaptive (참고) | 5 | {'fixed': 5} | {'복구': 5} | 0.1299 (n=5) | 14.764 (n=5) |  |
| q13gpu | campaign BoundGuard (참고) | 5 | {'commit': 5} | {'복구': 5} | 0.1303 (n=5) | 14.37 (n=5) |  |
| q13npu | N7 BoundGuard (rc_arr) | 5 | {'commit': 5} | {'복구': 5} | 0.1325 (n=5) | 14.7498 (n=5) |  |
| q13npu | campaign Static (참고) | 5 | {'fixed': 5} | {'미복구 (W에서 중도절단)': 5} | 0.6691 (n=5) | 58.1622 (n=5) |  |
| q13npu | campaign Adaptive (참고) | 5 | {'fixed': 5} | {'복구': 5} | 0.1313 (n=5) | 13.9784 (n=5) |  |
| q13npu | campaign BoundGuard (참고) | 5 | {'commit': 5} | {'복구': 5} | 0.1383 (n=5) | 14.7758 (n=5) |  |
| q3 | N7 BoundGuard (rc_arr) | 5 | {'commit': 5} | {'복구': 5} | 0.1652 (n=5) | 15.13 (n=5) | 38.6 (n=5) |
| q3 | campaign Static (참고) | 5 | {'fixed': 5} | {'미복구 (W에서 중도절단)': 5} | 0.3416 (n=5) | 58.3346 (n=5) | 158.8 (n=5) |
| q3 | campaign Adaptive (참고) | 5 | {'fixed': 5} | {'미복구 (W에서 중도절단)': 5} | 0.3387 (n=5) | 61.3066 (n=5) | 158.6 (n=5) |
| q3 | campaign BoundGuard (참고) | 5 | {'commit': 5} | {'복구': 5} | 0.2303 (n=5) | 26.4042 (n=5) | 58.0 (n=5) |
| q5 | N7 BoundGuard (rc_arr) | 5 | {'commit': 5} | {'복구': 5} | 0.3314 (n=5) | 15.3358 (n=5) | 8.0 (n=5) |
| q5 | campaign Static (참고) | 5 | {'fixed': 5} | {'미복구 (W에서 중도절단)': 5} | 1.0 (n=5) | 57.982 (n=5) | 20.4 (n=5) |
| q5 | campaign Adaptive (참고) | 5 | {'fixed': 5} | {'미복구 (W에서 중도절단)': 5} | 0.9999 (n=5) | 63.706 (n=5) | 20.8 (n=5) |
| q5 | campaign BoundGuard (참고) | 5 | {'revert': 1, 'commit': 4} | {'복구': 5} | 0.3738 (n=5) | 19.8442 (n=5) | 9.4 (n=5) |
| q4 | N7 BoundGuard (rc_arr) | 5 | {'revert': 5} | {'미복구 (W에서 중도절단)': 5} | 0.7205 (n=5) | 50.9066 (n=5) |  |
| q4 | campaign Static (참고) | | | campaign에 없음 | | | |
| q4 | campaign Adaptive (참고) | 5 | {'fixed': 5} | {'미복구 (W에서 중도절단)': 5} | 0.708 (n=5) | 50.8102 (n=5) |  |
| q4 | campaign BoundGuard (참고) | 5 | {'revert': 5} | {'미복구 (W에서 중도절단)': 5} | 0.749 (n=5) | 51.2042 (n=5) |  |
