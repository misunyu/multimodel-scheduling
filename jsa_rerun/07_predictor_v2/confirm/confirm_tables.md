# N6 재확인 run의 표 (평가 기준 v7 9절)

두 표를 따로 둔다. 합치지 않는다. 해석은 붙이지 않는다. 첫 판정은 재수집 (N3) 의 1회다.

## 9.1 최초 실패 사례

- 대상 group G = 1. 재확인된 group F = 0. 범위별 수: 전체 1위 1.

| group | 범위 | 역할 | 배치 | 첫 판정 | 새 4회 만족 | 합계 만족 | 새 4회 판정 | 분류 |
|---|---|---|---|---|---|---|---|---|
| gpu|N14|0.5 | 전체 1위 | pred_rank1 | ggc | 미충족 | 4/4 | 4/5 | 만족 만족 만족 만족 | 재확인되지 않음 |
| gpu|N14|0.5 | 전체 1위 | alternative | ggg | 만족 | 3/4 | 4/5 | 만족 만족 만족 미충족 | 재확인되지 않음 |

## 9.2 미리 뽑은 group 30개의 1순위

- 판정이 갈린 group R = 0 (30개 중). 분류별 수: 5회 모두 만족이 아님 13, 5회 모두 만족 17.

| group | 1순위 | 첫 판정 | 새 4회 만족 | 합계 만족 | 분류 |
|---|---|---|---|---|---|
| npu|N09|1.0 | nnn | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N02|1.0 | nncc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N01|1.0 | nnnc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N05|1.0 | nnnc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N13|1.0 | nnc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N08|0.25 | nnn | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| npu|N08|0.5 | nnn | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| npu|N02|0.5 | nnnc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N04|0.25 | nnnc | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| npu|N08|1.0 | ncn | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N12|0.25 | nnnc | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| npu|N14|1.0 | nnc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N11|0.5 | nnnc | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| npu|N06|1.0 | nnn | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| npu|N14|0.5 | nnc | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N09|0.25 | ggc | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N02|0.25 | gggc | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N01|0.25 | gggc | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N05|0.25 | ggcg | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N13|1.0 | ggc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| gpu|N07|0.5 | ggg | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N12|0.5 | gggg | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N07|1.0 | ggg | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N01|1.0 | ggcc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| gpu|N03|0.5 | gggc | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N08|0.25 | ggg | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N11|1.0 | gggg | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| gpu|N14|1.0 | ggc | 미충족 | 0/4 | 0/5 | 5회 모두 만족이 아님 |
| gpu|N11|0.25 | gggg | 만족 | 4/4 | 5/5 | 5회 모두 만족 |
| gpu|N06|0.25 | ggg | 만족 | 4/4 | 5/5 | 5회 모두 만족 |

## 재시도와 anchor

- 완료 run 136개. 시도 147번. 유효가 아닌 시도 11번.

  - jsa2c_npu_anchor_1 시도 1: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))
  - jsa2_npu_N09_f1.0_nnn_r3 시도 1: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))
  - jsa2_npu_N11_f0.5_nnnc_r5 시도 1: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))
  - jsa2c_npu_anchor_4 시도 1: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))
  - jsa2_gpu_N11_f1.0_gggg_r4 시도 1: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))
  - jsa2_gpu_N07_f0.5_ggg_r2 시도 1: 실행 실패 (n_exec_start 6, n_exec_start 6 != planned 1 (unintended restart))
  - jsa2_gpu_N09_f0.25_ggc_r2 시도 1: 실행 실패 (n_exec_start 6, n_exec_start 6 != planned 1 (unintended restart))
  - jsa2c_gpu_anchor_3 시도 1: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))
  - jsa2_gpu_N11_f1.0_gggg_r3 시도 1: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))
  - jsa2_gpu_N01_f1.0_ggcc_r4 시도 1: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))
  - jsa2_gpu_N01_f1.0_ggcc_r4 시도 2: 실행 실패 (n_exec_start 2, n_exec_start 2 != planned 1 (unintended restart))

| anchor | platform | y1 | base | 차이 | 5 % 넘음 |
|---|---|---|---|---|---|
| jsa2c_npu_anchor_1 | npu | 94.833 | 94.47619047619048 | +0.0038 | False |
| jsa2c_npu_anchor_2 | npu | 91.881 | 94.47619047619048 | -0.0275 | False |
| jsa2c_npu_anchor_3 | npu | 94.595 | 94.47619047619048 | +0.0013 | False |
| jsa2c_npu_anchor_4 | npu | 97.095 | 94.47619047619048 | +0.0277 | False |
| jsa2c_gpu_anchor_1 | gpu | 224.476 | 224.16666666666669 | +0.0014 | False |
| jsa2c_gpu_anchor_2 | gpu | 224.238 | 224.16666666666669 | +0.0003 | False |
| jsa2c_gpu_anchor_3 | gpu | 224.214 | 224.16666666666669 | +0.0002 | False |
| jsa2c_gpu_anchor_4 | gpu | 224.548 | 224.16666666666669 | +0.0017 | False |

## 걸린 시간

- 예상 2.63 h, 예상 끝 2026-12-10T10:51+00:00 UTC.
- 실제 2026-12-10T08:13:44+00:00 부터 2026-12-10T10:54:26+00:00 까지 2.68 h.
