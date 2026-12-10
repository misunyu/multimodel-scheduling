# N1 설계 (수집 지시문 v5 5절)

- 만든 때: 2026-12-09T05:46:46+00:00. 만든 script: `design_n1.py`. 검사: `check_design.py` → `design/check_design.json` (run 1,325개, 오류 0).
- `design.json` 의 sha256은 `design.sha256` 에 있다. 이 파일은 고치지 않는다. Pilot 규칙으로 바뀌는 것은 `design_v2.json` 에 새로 쓴다.
- 규칙의 값은 `design.json` 의 `rules` 에 있다. Seed: set 20261209, 순서 20261209, 표본 group 20261211.

## Buffer (사용자 결정)

- 지시문 3.1의 규칙이 동률이라 정해지지 않았다. 수집 전에 사용자가 정했다 (2026-12-09). E-group은 그 조건의 값 (E_Q1.3 2, E_Q3·E_Q5 12, E_Q4 300), N-group은 12. 까닭과 자세한 내용은 `n0_check.md` 4절.
- Buffer는 feature 37개에 없다. Buffer 2인 E-group (E_Q1.3) 은 SLO 판정 옆에 무손실 여부를 함께 낸다.

## E-group

| workload | platform | model (view 순서) | f | rate (fps/view) | buffer | LLM |
|---|---|---|---|---|---|---|
| E_Q1.3 | gpu | yolo11s, resnet50, mobilenet_v2 | 0.75 | 33.75 | 2 | - |
| E_Q1.3 | gpu | yolo11s, resnet50, mobilenet_v2 | 1.25 | 56.25 | 2 | - |
| E_Q1.3 | npu | yolo11s, resnet50, mobilenet_v2 | 0.75 | 33.75 | 2 | - |
| E_Q1.3 | npu | yolo11s, resnet50, mobilenet_v2 | 1.25 | 56.25 | 2 | - |
| E_Q3 | gpu | yolo11s, resnet50, mobilenet_v2 | 0.75 | 60.0 | 12 | llama1b |
| E_Q3 | gpu | yolo11s, resnet50, mobilenet_v2 | 1.25 | 100.0 | 12 | llama1b |
| E_Q5 | npu | yolo11s, resnet50, mobilenet_v2 | 0.75 | 60.0 | 12 | llama1b |
| E_Q5 | npu | yolo11s, resnet50, mobilenet_v2 | 1.25 | 100.0 | 12 | llama1b |
| E_Q4 | gpu | yolo11x, yolo11l, yolo11m, resnet50 | 0.75 | 67.5 | 300 | - |
| E_Q4 | gpu | yolo11x, yolo11l, yolo11m, resnet50 | 1.25 | 112.5 | 300 | - |

## N-group (두 platform 공통, buffer 12, f = 0.25 / 0.5 / 1.0 → 20 / 40 / 80 fps)

- r_ref = 80.0. 다시 뽑은 횟수 2.

| workload | vision (view 순서) | LLM | 배치 수 |
|---|---|---|---|
| N01 | yolo11m, resnet50, mobilenet_v2 | llama1b | 16 |
| N02 | yolo11m, yolo11l, yolo11x | llama1b | 16 |
| N03 | yolo11x, resnet50, mobilenet_v2 | llama1b | 16 |
| N04 | yolo11n, yolo11m, mobilenet_v2 | llama1b | 16 |
| N05 | yolo11s, yolo11m, mobilenet_v2 | llama1b | 16 |
| N06 | yolo11s, yolo11l, resnet50 | - | 8 |
| N07 | yolo11n, resnet50, mobilenet_v2 | - | 8 |
| N08 | yolo11m, yolo11x, resnet50 | - | 8 |
| N09 | yolo11m, yolo11l, mobilenet_v2 | - | 8 |
| N10 | yolo11s, yolo11m, yolo11l, mobilenet_v2 | - | 16 |
| N11 | yolo11s, yolo11l, resnet50, mobilenet_v2 | - | 16 |
| N12 | yolo11n, yolo11x, resnet50, mobilenet_v2 | - | 16 |
| N13 | yolo11n, yolo11s | llama1b | 8 |
| N14 | yolo11m, yolo11l | llama1b | 8 |

## Run 수

- 평가 group: NPU 46, GPU 48 (합 94).
- 수집 run: NPU 576, GPU 608 (합 1184). 그 가운데 E-group 128.
- Anchor run (N01, f = 1.0, 전부-가속기): NPU 25, GPU 26. Block 시작, 수집 25 run마다, block 끝.
- 순서: NPU block 다음 GPU block. Block 안은 `random.Random(20261209)` 로 섞었다.
- Pilot: 100 s 60개, 60 s 30개.

## 예상 소요시간 (2절 8번. 시도 수 = run_id × 1.07, 시도당 113 s (LLM) / 103 s, 60 s는 40 s를 뺀다)

| 단계 | run_id 수 | 예상 |
|---|---|---|
| N2 pilot | 90 | 2.54 h |
| N3 (100 s) | 1235 | 39.86 h |
| N3 (60 s) | 1235 | 25.18 h |

## 미리 뽑은 group 30개 (3.5, 바꾸지 않는다)

- NPU: N09 f=1.0, N02 f=1.0, N01 f=1.0, N05 f=1.0, N13 f=1.0, N08 f=0.25, N08 f=0.5, N02 f=0.5, N04 f=0.25, N08 f=1.0, N12 f=0.25, N14 f=1.0, N11 f=0.5, N06 f=1.0, N14 f=0.5
- GPU: N09 f=0.25, N02 f=0.25, N01 f=0.25, N05 f=0.25, N13 f=1.0, N07 f=0.5, N12 f=0.5, N07 f=1.0, N01 f=1.0, N03 f=0.5, N08 f=0.25, N11 f=1.0, N14 f=1.0, N11 f=0.25, N06 f=0.25

## Pilot 목록

| 순서 | run_id | 역할 | 길이 |
|---|---|---|---|
| 0 | `jsa2p_npu_anchor_1` | anchor | 100 s |
| 1 | `jsa2p_npu_N01_f1.0_cccn_L100` | pilot | 100 s |
| 2 | `jsa2p_npu_N01_f1.0_nnnn_L060` | pilot60 | 60 s |
| 3 | `jsa2p_npu_N10_f1.0_nnnn_L060` | range | 60 s |
| 4 | `jsa2p_npu_N01_f0.25_cccc_L100` | pilot | 100 s |
| 5 | `jsa2p_npu_N01_f0.5_cccn_L100` | pilot | 100 s |
| 6 | `jsa2p_npu_N10_f1.0_nnnn_L100` | range | 100 s |
| 7 | `jsa2p_npu_N01_f0.5_nnnn_L100` | pilot | 100 s |
| 8 | `jsa2p_npu_N01_f1.0_cccc_L100` | pilot | 100 s |
| 9 | `jsa2p_npu_E_Q5_f1.25_nnnn_L100` | range | 100 s |
| 10 | `jsa2p_npu_N01_f0.5_cccn_L060` | pilot60 | 60 s |
| 11 | `jsa2p_npu_N01_f0.25_nnnc_L100` | pilot | 100 s |
| 12 | `jsa2p_npu_N01_f0.5_nnnc_L100` | pilot | 100 s |
| 13 | `jsa2p_npu_N06_f0.25_ccn_L100` | pilot | 100 s |
| 14 | `jsa2p_npu_N01_f0.25_cccn_L100` | pilot | 100 s |
| 15 | `jsa2p_npu_N06_f0.25_ccc_L100` | pilot | 100 s |
| 16 | `jsa2p_npu_E_Q5_f1.25_nnnn_L060` | range | 60 s |
| 17 | `jsa2p_npu_N01_f0.5_nnnn_L060` | pilot60 | 60 s |
| 18 | `jsa2p_npu_N01_f0.5_cccc_L060` | pilot60 | 60 s |
| 19 | `jsa2p_npu_N06_f1.0_ccc_L060` | pilot60 | 60 s |
| 20 | `jsa2p_npu_N10_f1.0_cccc_L060` | range | 60 s |
| 21 | `jsa2p_npu_N06_f0.5_nnn_L060` | pilot60 | 60 s |
| 22 | `jsa2p_npu_anchor_2` | anchor | 100 s |
| 23 | `jsa2p_npu_N01_f1.0_cccn_L060` | pilot60 | 60 s |
| 24 | `jsa2p_npu_N06_f1.0_ccc_L100` | pilot | 100 s |
| 25 | `jsa2p_npu_N06_f1.0_ccn_L100` | pilot | 100 s |
| 26 | `jsa2p_npu_N06_f0.5_nnn_L100` | pilot | 100 s |
| 27 | `jsa2p_npu_N10_f1.0_cccc_L100` | range | 100 s |
| 28 | `jsa2p_npu_N01_f1.0_cccc_L060` | pilot60 | 60 s |
| 29 | `jsa2p_npu_N01_f0.5_cccc_L100` | pilot | 100 s |
| 30 | `jsa2p_npu_N06_f0.25_nnn_L100` | pilot | 100 s |
| 31 | `jsa2p_npu_N06_f0.25_nnc_L100` | pilot | 100 s |
| 32 | `jsa2p_npu_N01_f0.5_nnnc_L060` | pilot60 | 60 s |
| 33 | `jsa2p_npu_N06_f0.5_ccn_L100` | pilot | 100 s |
| 34 | `jsa2p_npu_N06_f1.0_nnn_L060` | pilot60 | 60 s |
| 35 | `jsa2p_npu_N06_f0.5_ccc_L100` | pilot | 100 s |
| 36 | `jsa2p_npu_N06_f0.5_nnc_L100` | pilot | 100 s |
| 37 | `jsa2p_npu_N01_f0.25_nnnn_L100` | pilot | 100 s |
| 38 | `jsa2p_npu_N06_f1.0_nnn_L100` | pilot | 100 s |
| 39 | `jsa2p_npu_N01_f1.0_nnnn_L100` | pilot | 100 s |
| 40 | `jsa2p_npu_N01_f1.0_nnnc_L060` | pilot60 | 60 s |
| 41 | `jsa2p_npu_N06_f0.5_ccc_L060` | pilot60 | 60 s |
| 42 | `jsa2p_npu_N06_f1.0_nnc_L100` | pilot | 100 s |
| 43 | `jsa2p_npu_N01_f1.0_nnnc_L100` | pilot | 100 s |
| 44 | `jsa2p_npu_anchor_3` | anchor | 100 s |
| 45 | `jsa2p_gpu_anchor_1` | anchor | 100 s |
| 46 | `jsa2p_gpu_N01_f1.0_cccg_L100` | pilot | 100 s |
| 47 | `jsa2p_gpu_N01_f1.0_gggg_L060` | pilot60 | 60 s |
| 48 | `jsa2p_gpu_N10_f1.0_gggg_L060` | range | 60 s |
| 49 | `jsa2p_gpu_N01_f0.25_cccc_L100` | pilot | 100 s |
| 50 | `jsa2p_gpu_N01_f0.5_cccg_L100` | pilot | 100 s |
| 51 | `jsa2p_gpu_N10_f1.0_gggg_L100` | range | 100 s |
| 52 | `jsa2p_gpu_N01_f0.5_gggg_L100` | pilot | 100 s |
| 53 | `jsa2p_gpu_N01_f1.0_cccc_L100` | pilot | 100 s |
| 54 | `jsa2p_gpu_E_Q4_f1.25_gggg_L100` | range | 100 s |
| 55 | `jsa2p_gpu_N01_f0.5_cccg_L060` | pilot60 | 60 s |
| 56 | `jsa2p_gpu_N01_f0.25_gggc_L100` | pilot | 100 s |
| 57 | `jsa2p_gpu_N01_f0.5_gggc_L100` | pilot | 100 s |
| 58 | `jsa2p_gpu_N06_f0.25_ccg_L100` | pilot | 100 s |
| 59 | `jsa2p_gpu_N01_f0.25_cccg_L100` | pilot | 100 s |
| 60 | `jsa2p_gpu_N06_f0.25_ccc_L100` | pilot | 100 s |
| 61 | `jsa2p_gpu_E_Q4_f1.25_gggg_L060` | range | 60 s |
| 62 | `jsa2p_gpu_N01_f0.5_gggg_L060` | pilot60 | 60 s |
| 63 | `jsa2p_gpu_N01_f0.5_cccc_L060` | pilot60 | 60 s |
| 64 | `jsa2p_gpu_N06_f1.0_ccc_L060` | pilot60 | 60 s |
| 65 | `jsa2p_gpu_N10_f1.0_cccc_L060` | range | 60 s |
| 66 | `jsa2p_gpu_N06_f0.5_ggg_L060` | pilot60 | 60 s |
| 67 | `jsa2p_gpu_anchor_2` | anchor | 100 s |
| 68 | `jsa2p_gpu_N01_f1.0_cccg_L060` | pilot60 | 60 s |
| 69 | `jsa2p_gpu_N06_f1.0_ccc_L100` | pilot | 100 s |
| 70 | `jsa2p_gpu_N06_f1.0_ccg_L100` | pilot | 100 s |
| 71 | `jsa2p_gpu_N06_f0.5_ggg_L100` | pilot | 100 s |
| 72 | `jsa2p_gpu_N10_f1.0_cccc_L100` | range | 100 s |
| 73 | `jsa2p_gpu_N01_f1.0_cccc_L060` | pilot60 | 60 s |
| 74 | `jsa2p_gpu_N01_f0.5_cccc_L100` | pilot | 100 s |
| 75 | `jsa2p_gpu_N06_f0.25_ggg_L100` | pilot | 100 s |
| 76 | `jsa2p_gpu_N06_f0.25_ggc_L100` | pilot | 100 s |
| 77 | `jsa2p_gpu_N01_f0.5_gggc_L060` | pilot60 | 60 s |
| 78 | `jsa2p_gpu_N06_f0.5_ccg_L100` | pilot | 100 s |
| 79 | `jsa2p_gpu_N06_f1.0_ggg_L060` | pilot60 | 60 s |
| 80 | `jsa2p_gpu_N06_f0.5_ccc_L100` | pilot | 100 s |
| 81 | `jsa2p_gpu_N06_f0.5_ggc_L100` | pilot | 100 s |
| 82 | `jsa2p_gpu_N01_f0.25_gggg_L100` | pilot | 100 s |
| 83 | `jsa2p_gpu_N06_f1.0_ggg_L100` | pilot | 100 s |
| 84 | `jsa2p_gpu_N01_f1.0_gggg_L100` | pilot | 100 s |
| 85 | `jsa2p_gpu_N01_f1.0_gggc_L060` | pilot60 | 60 s |
| 86 | `jsa2p_gpu_N06_f0.5_ccc_L060` | pilot60 | 60 s |
| 87 | `jsa2p_gpu_N06_f1.0_ggc_L100` | pilot | 100 s |
| 88 | `jsa2p_gpu_N01_f1.0_gggc_L100` | pilot | 100 s |
| 89 | `jsa2p_gpu_anchor_3` | anchor | 100 s |
