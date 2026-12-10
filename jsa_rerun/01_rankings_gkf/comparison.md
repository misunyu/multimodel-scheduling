# 2.4 비교: `deploy_*` 대 `gkf_*` (offline ranking)

작성 2026-12-07. 이 파일은 `render_comparison.py` 가 `comparison.json` 과 `coverage_check.txt` 에서 만들었다.
계산은 `regen_rankings_gkf.py` (ranking) 와 `compare.py` (대조) 가 했다. α=0.3 이다.

- 조건 A: `rankings/generate_rankings.py` 의 representative rate 그대로다.
- 조건 B: 7/29 rerun failure 구간 (`combination_burst`) 의 offered rate다. 각 run의 `schedule_snapshot.yaml` 에서 읽었다.
  - Vision은 view별 infps다. llama1b는 `GEN_FPS`=2 다.
  - 7/29 rerun에 schedule이 없는 6개 scenario (Q1_3_steady, Q2_4b_load, Q3_mispred_1gen/2gen, Q5_npu_1gen, Q6_ablation_1gen) 는 조건 B를 계산할 수 없다.
  - Q4는 조건 A와 B의 rate가 같다 (모두 90). 그래서 두 조건의 결과도 같다.
  - `B_q15` 는 보조 조건이다. Q1.5 buffer sweep이 같은 ranking을 burst 41 (GPU) / 31 (NPU) 로 쓴다 (`scripts/generate_schedules.py:85-86`).
- `deploy_*` 는 rate feature split이 0개다. 그래서 조건 A와 B의 순위가 6개 scenario 모두에서 같다 (`comparison.json` 의 `deploy_full_order`).
- "7/29 복구 배치" 는 7/29 BoundGuard run이 `commit-and-stay: committed` 로 확정한 배치다. rep마다 같았다.

## 판정 (β=1.0)

| scenario / platform | 7/29 실험 | 조건 | Top-5 변화 | 7/29 복구 배치 (deploy 순위 → gkf 순위) |
|---|---|---|---|---|
| Q3Q6_paper_v3/cpu-gpu | Q3, Q6 | A | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu llama1b@cpu: 5 → 7 |
| Q3Q6_paper_v3/cpu-gpu | Q3, Q6 | B | 동일 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu llama1b@cpu: 5 → 5 |
| Q5_paper_v3/cpu-npu | Q5 | A | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu llama1b@cpu: 2 → 3 |
| Q5_paper_v3/cpu-npu | Q5 | B | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu llama1b@cpu: 2 → 2 |
| Q1_3_steady/cpu-gpu | – | A | 동일 | 7/29 run 없음 |
| Q1_3_steady/cpu-npu | – | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q2_4b_load/cpu-gpu | – | A | 동일 | 7/29 run 없음 |
| Q2_4b_load/cpu-npu | – | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q3_mispred_1gen/cpu-gpu | – | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q3_mispred_2gen/cpu-gpu | – | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q5_npu_1gen/cpu-npu | – | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q6_ablation_1gen/cpu-gpu | – | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q4_heavy4/cpu-gpu | Q4 | A | 같은 5개의 순서 변경 | 과거 복구 없음 |
| Q4_heavy4/cpu-gpu | Q4 | B | 같은 5개의 순서 변경 | 과거 복구 없음 |
| Q4b_control_v3/cpu-gpu | §4b | A | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q4b_control_v3/cpu-gpu | §4b | B | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q1_3_persist_v3/cpu-gpu | Q1.3 GPU (Q1.5 GPU는 B_q15) | A | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q1_3_persist_v3/cpu-gpu | Q1.3 GPU (Q1.5 GPU는 B_q15) | B | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q1_3_persist_v3/cpu-gpu | Q1.3 GPU (Q1.5 GPU는 B_q15) | B_q15 | 같은 5개의 순서 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q1_3_persist_v3/cpu-npu | Q1.3 NPU (Q1.5 NPU는 B_q15) | A | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu: 1 → 1 |
| Q1_3_persist_v3/cpu-npu | Q1.3 NPU (Q1.5 NPU는 B_q15) | B | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu: 1 → 1 |
| Q1_3_persist_v3/cpu-npu | Q1.3 NPU (Q1.5 NPU는 B_q15) | B_q15 | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu: 1 → 1 |

- "7/29 run 없음": 이 scenario를 쓴 7/29 rerun이 없다. 7/29 복구 배치가 정의되지 않는다.
- Q4의 "과거 복구 없음": 5 rep 모두 확정 없이 `reverted to best placement 'cand_2'` 로 끝났다.

## 참고: β=0.5

| scenario / platform | 조건 | Top-5 변화 | 7/29 복구 배치 (deploy 순위 → gkf 순위) |
|---|---|---|---|
| Q3Q6_paper_v3/cpu-gpu | A | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu llama1b@cpu: 5 → 6 |
| Q3Q6_paper_v3/cpu-gpu | B | 같은 5개의 순서 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu llama1b@cpu: 5 → 4 |
| Q5_paper_v3/cpu-npu | A | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu llama1b@cpu: 2 → 3 |
| Q5_paper_v3/cpu-npu | B | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu llama1b@cpu: 2 → 2 |
| Q1_3_steady/cpu-gpu | A | 동일 | 7/29 run 없음 |
| Q1_3_steady/cpu-npu | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q2_4b_load/cpu-gpu | A | 동일 | 7/29 run 없음 |
| Q2_4b_load/cpu-npu | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q3_mispred_1gen/cpu-gpu | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q3_mispred_2gen/cpu-gpu | A | 구성원 변경 | 7/29 run 없음 |
| Q5_npu_1gen/cpu-npu | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q6_ablation_1gen/cpu-gpu | A | 같은 5개의 순서 변경 | 7/29 run 없음 |
| Q4_heavy4/cpu-gpu | A | 같은 5개의 순서 변경 | 과거 복구 없음 |
| Q4_heavy4/cpu-gpu | B | 같은 5개의 순서 변경 | 과거 복구 없음 |
| Q4b_control_v3/cpu-gpu | A | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q4b_control_v3/cpu-gpu | B | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q1_3_persist_v3/cpu-gpu | A | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q1_3_persist_v3/cpu-gpu | B | 구성원 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q1_3_persist_v3/cpu-gpu | B_q15 | 같은 5개의 순서 변경 | yolo11s@gpu resnet50@gpu mobilenet_v2@gpu: 1 → 1 |
| Q1_3_persist_v3/cpu-npu | A | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu: 1 → 1 |
| Q1_3_persist_v3/cpu-npu | B | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu: 1 → 1 |
| Q1_3_persist_v3/cpu-npu | B_q15 | 같은 5개의 순서 변경 | yolo11s@npu resnet50@npu mobilenet_v2@npu: 1 → 1 |

## Scenario별 top-5 (β=1.0)

"실측" 열은 기존 run (7/28–7/31 전체) 에서 같은 platform, 같은 model set, 같은 vision burst rate로 그 배치가 쓰인 기록이다.
- "검증 V_postswap": `executor.log` 의 `QoS-validate … V_postswap=` 값이다.
- "창 끝 V (94 s)": 그 배치가 94 s 창의 마지막 행에 걸려 있던 run의 마지막 `v_score` 다 (`aggregate_v33_campaign.py` 와 같은 창).
- buffer (`FSRR_FRAME_BUFFER`) 가 다르면 따로 적었다. `INVALID.md` run은 뺐다.
- llama1b의 rate는 일치 조건에 넣지 않았다. 실행기는 llama1b의 `infps` 를 읽지 않는다 (`runtime/bg_entry.py`).

### Q3Q6_paper_v3/cpu-gpu

Working set: yolo11s, resnet50, mobilenet_v2, llama1b.
7/29 BoundGuard 결과 (10 run): commit=cand_5 revert=None → yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@cpu.

**조건 A** — rate {'yolo11s': 80, 'resnet50': 80, 'mobilenet_v2': 80, 'llama1b': 80}. 판정: 구성원 변경.

Coverage: set_in_training=False | yolo11s=80:in[44.928-179.712] resnet50=80:OUT[157.332-629.328] mobilenet_v2=80:OUT[814.332-2443] llama1b=80:OUT[0.138-0.414]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.959447) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.970712) | 1 | 창 끝 V (94 s), buf 12: n=31, 0.3249–3.672 (memA, q3_Adaptive, q3_Static, q3_Stop-restart, q6_Adaptive, q6_B, q6_C)<br>검증 V_postswap, buf 12: n=25, 3.386–4.631 (q6_C) |
| 2 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu (1.249596) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu (1.282974) | 2 | 창 끝 V (94 s), buf 12: n=6, 0–0.1389 (memA)<br>검증 V_postswap, buf 12: n=22, 3.61–4.978 (memBG, q3_BoundGuard, q3_boundguard, q6_BoundGuard) |
| 3 | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu (1.157113) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu (1.185361) | 3 | 검증 V_postswap, buf 12: n=22, 20.193–24.505 (memBG, q3_BoundGuard, q3_boundguard, q6_BoundGuard) |
| 4 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.075849) | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.042839) | 4 | 창 끝 V (94 s), buf 12: n=6, 51.475–52.0411 (memA, q6_A)<br>검증 V_postswap, buf 12: n=22, 59.249–77.276 (memBG, q3_BoundGuard, q3_boundguard, q6_BoundGuard) |
| 5 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@cpu (0.936672) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@cpu, llama1b@gpu (0.888745) | 7 | 실측 없음 |

**조건 B** — rate {'yolo11s': 80, 'resnet50': 80, 'mobilenet_v2': 80, 'llama1b': 2}. 판정: 동일.

Coverage: set_in_training=False | yolo11s=80:in[44.928-179.712] resnet50=80:OUT[157.332-629.328] mobilenet_v2=80:OUT[814.332-2443] llama1b=2:OUT[0.138-0.414]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.959447) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.97926) | 1 | 창 끝 V (94 s), buf 12: n=31, 0.3249–3.672 (memA, q3_Adaptive, q3_Static, q3_Stop-restart, q6_Adaptive, q6_B, q6_C)<br>검증 V_postswap, buf 12: n=25, 3.386–4.631 (q6_C) |
| 2 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu (1.249596) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu (1.372857) | 2 | 창 끝 V (94 s), buf 12: n=6, 0–0.1389 (memA)<br>검증 V_postswap, buf 12: n=22, 3.61–4.978 (memBG, q3_BoundGuard, q3_boundguard, q6_BoundGuard) |
| 3 | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu (1.157113) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu (1.279709) | 3 | 검증 V_postswap, buf 12: n=22, 20.193–24.505 (memBG, q3_BoundGuard, q3_boundguard, q6_BoundGuard) |
| 4 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.075849) | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.12798) | 4 | 창 끝 V (94 s), buf 12: n=6, 51.475–52.0411 (memA, q6_A)<br>검증 V_postswap, buf 12: n=22, 59.249–77.276 (memBG, q3_BoundGuard, q3_boundguard, q6_BoundGuard) |
| 5 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@cpu (0.936672) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@cpu (1.088444) | 5 | 창 끝 V (94 s), buf 12: n=22, 0–0.5087 (memBG, q3_BoundGuard, q3_boundguard, q6_BoundGuard)<br>검증 V_postswap, buf 12: n=22, 0–0.092 (memBG, q3_BoundGuard, q3_boundguard, q6_BoundGuard) |

### Q5_paper_v3/cpu-npu

Working set: yolo11s, resnet50, mobilenet_v2, llama1b.
7/29 BoundGuard 결과 (5 run): commit=cand_2 revert=None → yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@cpu.

**조건 A** — rate {'yolo11s': 80, 'resnet50': 80, 'mobilenet_v2': 80, 'llama1b': 80}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11s=80:in[44.928-179.712] resnet50=80:OUT[157.332-629.328] mobilenet_v2=80:OUT[814.332-2443] llama1b=80:OUT[0.138-0.414]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.806176) | yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.717029) | 1 | 창 끝 V (94 s), buf 12: n=16, 25.8147–29.2131 (npumemA, q5_Adaptive, q5_Static, q5_Stop-restart) |
| 2 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@cpu (1.606255) | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu, llama1b@npu (1.525142) | 3 | 창 끝 V (94 s), buf 12: n=1, 31.9801–31.9801 (npumemA) |
| 3 | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu, llama1b@npu (1.588939) | yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@cpu (1.515084) | 2 | 창 끝 V (94 s), buf 12: n=8, 0–0.0333 (npumemBG, q5_BoundGuard)<br>검증 V_postswap, buf 12: n=8, 0.05–0.129 (npumemBG, q5_BoundGuard) |
| 4 | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.547131) | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu, llama1b@npu (1.459073) | 5 | 창 끝 V (94 s), buf 12: n=1, 18.9307–18.9307 (npumemA) |
| 5 | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu, llama1b@npu (1.524303) | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.457861) | 4 | 실측 없음 |

**조건 B** — rate {'yolo11s': 80, 'resnet50': 80, 'mobilenet_v2': 80, 'llama1b': 2}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11s=80:in[44.928-179.712] resnet50=80:OUT[157.332-629.328] mobilenet_v2=80:OUT[814.332-2443] llama1b=2:OUT[0.138-0.414]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.806176) | yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.890326) | 1 | 창 끝 V (94 s), buf 12: n=16, 25.8147–29.2131 (npumemA, q5_Adaptive, q5_Static, q5_Stop-restart) |
| 2 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@cpu (1.606255) | yolo11s@npu, resnet50@npu, mobilenet_v2@npu, llama1b@cpu (1.781226) | 2 | 창 끝 V (94 s), buf 12: n=8, 0–0.0333 (npumemBG, q5_BoundGuard)<br>검증 V_postswap, buf 12: n=8, 0.05–0.129 (npumemBG, q5_BoundGuard) |
| 3 | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu, llama1b@npu (1.588939) | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu, llama1b@npu (1.746605) | 3 | 창 끝 V (94 s), buf 12: n=1, 31.9801–31.9801 (npumemA) |
| 4 | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.547131) | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu, llama1b@npu (1.704055) | 5 | 창 끝 V (94 s), buf 12: n=1, 18.9307–18.9307 (npumemA) |
| 5 | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu, llama1b@npu (1.524303) | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.578782) | 4 | 실측 없음 |

### Q1_3_steady/cpu-gpu

Working set: yolo11s, yolo11m, resnet50, mobilenet_v2.

**조건 A** — rate {'yolo11s': 30, 'yolo11m': 20, 'resnet50': 60, 'mobilenet_v2': 90}. 판정: 동일.

Coverage: set_in_training=False | yolo11s=30:OUT[44.928-179.712] yolo11m=20:in[18.106-54.318] resnet50=60:OUT[157.332-629.328] mobilenet_v2=90:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu (0.985465) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu (0.988568) | 1 | 실측 없음 |
| 2 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu (0.671224) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu (0.877677) | 2 | 실측 없음 |
| 3 | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu (0.572269) | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu (0.7844) | 3 | 실측 없음 |
| 4 | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu (0.502392) | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu (0.774499) | 4 | 실측 없음 |
| 5 | yolo11s@gpu, yolo11m@cpu, resnet50@gpu, mobilenet_v2@gpu (0.496648) | yolo11s@gpu, yolo11m@cpu, resnet50@gpu, mobilenet_v2@gpu (0.718249) | 5 | 실측 없음 |

### Q1_3_steady/cpu-npu

Working set: yolo11s, yolo11m, resnet50, mobilenet_v2.

**조건 A** — rate {'yolo11s': 30, 'yolo11m': 20, 'resnet50': 60, 'mobilenet_v2': 90}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11s=30:OUT[44.928-179.712] yolo11m=20:in[18.106-54.318] resnet50=60:OUT[157.332-629.328] mobilenet_v2=90:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu (0.92888) | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu (0.949191) | 1 | 실측 없음 |
| 2 | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@cpu (0.517701) | yolo11s@npu, yolo11m@npu, resnet50@cpu, mobilenet_v2@npu (0.719697) | 4 | 실측 없음 |
| 3 | yolo11s@npu, yolo11m@cpu, resnet50@npu, mobilenet_v2@npu (0.489933) | yolo11s@npu, yolo11m@cpu, resnet50@npu, mobilenet_v2@npu (0.7061) | 3 | 실측 없음 |
| 4 | yolo11s@npu, yolo11m@npu, resnet50@cpu, mobilenet_v2@npu (0.446254) | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@cpu (0.701862) | 2 | 실측 없음 |
| 5 | yolo11s@cpu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu (0.399416) | yolo11s@cpu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu (0.618671) | 5 | 실측 없음 |

### Q2_4b_load/cpu-gpu

Working set: yolo11s, yolo11m, resnet50, mobilenet_v2.

**조건 A** — rate {'yolo11s': 30, 'yolo11m': 20, 'resnet50': 60, 'mobilenet_v2': 90}. 판정: 동일.

Coverage: set_in_training=False | yolo11s=30:OUT[44.928-179.712] yolo11m=20:in[18.106-54.318] resnet50=60:OUT[157.332-629.328] mobilenet_v2=90:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu (0.985465) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu (0.988568) | 1 | 실측 없음 |
| 2 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu (0.671224) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu (0.877677) | 2 | 실측 없음 |
| 3 | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu (0.572269) | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu (0.7844) | 3 | 실측 없음 |
| 4 | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu (0.502392) | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu (0.774499) | 4 | 실측 없음 |
| 5 | yolo11s@gpu, yolo11m@cpu, resnet50@gpu, mobilenet_v2@gpu (0.496648) | yolo11s@gpu, yolo11m@cpu, resnet50@gpu, mobilenet_v2@gpu (0.718249) | 5 | 실측 없음 |

### Q2_4b_load/cpu-npu

Working set: yolo11s, yolo11m, resnet50, mobilenet_v2.

**조건 A** — rate {'yolo11s': 30, 'yolo11m': 20, 'resnet50': 60, 'mobilenet_v2': 90}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11s=30:OUT[44.928-179.712] yolo11m=20:in[18.106-54.318] resnet50=60:OUT[157.332-629.328] mobilenet_v2=90:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu (0.92888) | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu (0.949191) | 1 | 실측 없음 |
| 2 | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@cpu (0.517701) | yolo11s@npu, yolo11m@npu, resnet50@cpu, mobilenet_v2@npu (0.719697) | 4 | 실측 없음 |
| 3 | yolo11s@npu, yolo11m@cpu, resnet50@npu, mobilenet_v2@npu (0.489933) | yolo11s@npu, yolo11m@cpu, resnet50@npu, mobilenet_v2@npu (0.7061) | 3 | 실측 없음 |
| 4 | yolo11s@npu, yolo11m@npu, resnet50@cpu, mobilenet_v2@npu (0.446254) | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@cpu (0.701862) | 2 | 실측 없음 |
| 5 | yolo11s@cpu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu (0.399416) | yolo11s@cpu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu (0.618671) | 5 | 실측 없음 |

### Q3_mispred_1gen/cpu-gpu

Working set: yolo11s, yolo11m, resnet50, mobilenet_v2, llama1b.

**조건 A** — rate {'yolo11s': 30, 'yolo11m': 20, 'resnet50': 60, 'mobilenet_v2': 90, 'llama1b': 2}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11s=30:OUT[44.928-179.712] yolo11m=20:in[18.106-54.318] resnet50=60:OUT[157.332-629.328] mobilenet_v2=90:OUT[814.332-2443] llama1b=2:OUT[0.138-0.414]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.479533) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.509934) | 1 | 실측 없음 |
| 2 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu (1.112089) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu (1.290675) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.015833) | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu (1.251424) | 5 | 실측 없음 |
| 4 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@cpu (1.006438) | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.221991) | 3 | 실측 없음 |
| 5 | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu (1.001692) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@cpu (1.200342) | 4 | 실측 없음 |

### Q3_mispred_2gen/cpu-gpu

Working set: yolo11s, yolo11m, resnet50, mobilenet_v2, llama1b, qwen2_vl.

**조건 A** — rate {'yolo11s': 30, 'yolo11m': 20, 'resnet50': 60, 'mobilenet_v2': 90, 'llama1b': 2, 'qwen2_vl': 1}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=True | yolo11s=30:OUT[44.928-179.712] yolo11m=20:in[18.106-54.318] resnet50=60:OUT[157.332-629.328] mobilenet_v2=90:OUT[814.332-2443] llama1b=2:OUT[0.138-0.414] qwen2_vl=1:OUT[0.217-0.651]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu, qwen2_vl@gpu (1.994305) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu, qwen2_vl@gpu (1.979623) | 1 | 실측 없음 |
| 2 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu, qwen2_vl@gpu (1.512803) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu, qwen2_vl@gpu (1.640706) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu, qwen2_vl@gpu (1.372085) | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu, qwen2_vl@gpu (1.54723) | 4 | 실측 없음 |
| 4 | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu, qwen2_vl@gpu (1.369292) | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu, qwen2_vl@gpu (1.522372) | 3 | 실측 없음 |
| 5 | yolo11s@gpu, yolo11m@cpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu, qwen2_vl@gpu (1.339158) | yolo11s@gpu, yolo11m@cpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu, qwen2_vl@gpu (1.36697) | 5 | 실측 없음 |

### Q5_npu_1gen/cpu-npu

Working set: yolo11s, yolo11m, resnet50, mobilenet_v2, llama1b.

**조건 A** — rate {'yolo11s': 30, 'yolo11m': 20, 'resnet50': 60, 'mobilenet_v2': 90, 'llama1b': 2}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11s=30:OUT[44.928-179.712] yolo11m=20:in[18.106-54.318] resnet50=60:OUT[157.332-629.328] mobilenet_v2=90:OUT[814.332-2443] llama1b=2:OUT[0.138-0.414]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.847658) | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.899985) | 1 | 실측 없음 |
| 2 | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu, llama1b@cpu (1.581759) | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu, llama1b@cpu (1.762855) | 2 | 실측 없음 |
| 3 | yolo11s@npu, yolo11m@npu, resnet50@cpu, mobilenet_v2@npu, llama1b@npu (1.563138) | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@cpu, llama1b@npu (1.730725) | 4 | 실측 없음 |
| 4 | yolo11s@npu, yolo11m@npu, resnet50@npu, mobilenet_v2@cpu, llama1b@npu (1.548276) | yolo11s@cpu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.706809) | 5 | 실측 없음 |
| 5 | yolo11s@cpu, yolo11m@npu, resnet50@npu, mobilenet_v2@npu, llama1b@npu (1.535677) | yolo11s@npu, yolo11m@npu, resnet50@cpu, mobilenet_v2@npu, llama1b@npu (1.703777) | 3 | 실측 없음 |

### Q6_ablation_1gen/cpu-gpu

Working set: yolo11s, yolo11m, resnet50, mobilenet_v2, llama1b.

**조건 A** — rate {'yolo11s': 30, 'yolo11m': 20, 'resnet50': 60, 'mobilenet_v2': 90, 'llama1b': 2}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11s=30:OUT[44.928-179.712] yolo11m=20:in[18.106-54.318] resnet50=60:OUT[157.332-629.328] mobilenet_v2=90:OUT[814.332-2443] llama1b=2:OUT[0.138-0.414]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.479533) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.509934) | 1 | 실측 없음 |
| 2 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu (1.112089) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@cpu, llama1b@gpu (1.290675) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.015833) | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu (1.251424) | 5 | 실측 없음 |
| 4 | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@cpu (1.006438) | yolo11s@cpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@gpu (1.221991) | 3 | 실측 없음 |
| 5 | yolo11s@gpu, yolo11m@gpu, resnet50@cpu, mobilenet_v2@gpu, llama1b@gpu (1.001692) | yolo11s@gpu, yolo11m@gpu, resnet50@gpu, mobilenet_v2@gpu, llama1b@cpu (1.200342) | 4 | 실측 없음 |

### Q4_heavy4/cpu-gpu

Working set: yolo11x, yolo11l, yolo11m, resnet50.
7/29 BoundGuard 결과 (5 run): commit=None revert=cand_2 → 없음.

**조건 A** — rate {'yolo11x': 90, 'yolo11l': 90, 'yolo11m': 90, 'resnet50': 90}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11x=90:OUT[7.065-21.195] yolo11l=90:OUT[13.968-41.904] yolo11m=90:OUT[18.106-54.318] resnet50=90:OUT[157.332-629.328]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11x@gpu, yolo11l@gpu, yolo11m@gpu, resnet50@gpu (0.992473) | yolo11x@gpu, yolo11l@gpu, yolo11m@gpu, resnet50@gpu (0.915289) | 1 | 창 끝 V (94 s), buf 300: n=15, 287.91–325.473 (q4_Adaptive, q4_B, q4_C)<br>검증 V_postswap, buf 300: n=25, 375.001–409.367 (q4_C) |
| 2 | yolo11x@cpu, yolo11l@gpu, yolo11m@gpu, resnet50@gpu (0.64389) | yolo11x@gpu, yolo11l@gpu, yolo11m@gpu, resnet50@cpu (0.555659) | 5 | 검증 V_postswap, buf 300: n=5, 524.266–534.843 (q4_BoundGuard) |
| 3 | yolo11x@gpu, yolo11l@gpu, yolo11m@cpu, resnet50@gpu (0.637383) | yolo11x@gpu, yolo11l@cpu, yolo11m@gpu, resnet50@gpu (0.502898) | 4 | 검증 V_postswap, buf 300: n=5, 435.493–477.721 (q4_BoundGuard) |
| 4 | yolo11x@gpu, yolo11l@cpu, yolo11m@gpu, resnet50@gpu (0.63499) | yolo11x@gpu, yolo11l@gpu, yolo11m@cpu, resnet50@gpu (0.501055) | 3 | 창 끝 V (94 s), buf 300: n=3, 249.124–250.149 (q4_A)<br>검증 V_postswap, buf 300: n=5, 473.521–485.642 (q4_BoundGuard) |
| 5 | yolo11x@gpu, yolo11l@gpu, yolo11m@gpu, resnet50@cpu (0.547592) | yolo11x@cpu, yolo11l@gpu, yolo11m@gpu, resnet50@gpu (0.465438) | 2 | 창 끝 V (94 s), buf 300: n=7, 188.676–562.491 (q4_A, q4_BoundGuard)<br>검증 V_postswap, buf 300: n=5, 406.65–421.47 (q4_BoundGuard) |

**조건 B** — rate {'yolo11x': 90, 'yolo11l': 90, 'yolo11m': 90, 'resnet50': 90}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=False | yolo11x=90:OUT[7.065-21.195] yolo11l=90:OUT[13.968-41.904] yolo11m=90:OUT[18.106-54.318] resnet50=90:OUT[157.332-629.328]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11x@gpu, yolo11l@gpu, yolo11m@gpu, resnet50@gpu (0.992473) | yolo11x@gpu, yolo11l@gpu, yolo11m@gpu, resnet50@gpu (0.915289) | 1 | 창 끝 V (94 s), buf 300: n=15, 287.91–325.473 (q4_Adaptive, q4_B, q4_C)<br>검증 V_postswap, buf 300: n=25, 375.001–409.367 (q4_C) |
| 2 | yolo11x@cpu, yolo11l@gpu, yolo11m@gpu, resnet50@gpu (0.64389) | yolo11x@gpu, yolo11l@gpu, yolo11m@gpu, resnet50@cpu (0.555659) | 5 | 검증 V_postswap, buf 300: n=5, 524.266–534.843 (q4_BoundGuard) |
| 3 | yolo11x@gpu, yolo11l@gpu, yolo11m@cpu, resnet50@gpu (0.637383) | yolo11x@gpu, yolo11l@cpu, yolo11m@gpu, resnet50@gpu (0.502898) | 4 | 검증 V_postswap, buf 300: n=5, 435.493–477.721 (q4_BoundGuard) |
| 4 | yolo11x@gpu, yolo11l@cpu, yolo11m@gpu, resnet50@gpu (0.63499) | yolo11x@gpu, yolo11l@gpu, yolo11m@cpu, resnet50@gpu (0.501055) | 3 | 창 끝 V (94 s), buf 300: n=3, 249.124–250.149 (q4_A)<br>검증 V_postswap, buf 300: n=5, 473.521–485.642 (q4_BoundGuard) |
| 5 | yolo11x@gpu, yolo11l@gpu, yolo11m@gpu, resnet50@cpu (0.547592) | yolo11x@cpu, yolo11l@gpu, yolo11m@gpu, resnet50@gpu (0.465438) | 2 | 창 끝 V (94 s), buf 300: n=7, 188.676–562.491 (q4_A, q4_BoundGuard)<br>검증 V_postswap, buf 300: n=5, 406.65–421.47 (q4_BoundGuard) |

### Q4b_control_v3/cpu-gpu

Working set: yolo11s, resnet50, mobilenet_v2.
7/29 BoundGuard 결과 (5 run): commit=cand_1 revert=None → yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu.

**조건 A** — rate {'yolo11s': 80, 'resnet50': 80, 'mobilenet_v2': 80}. 판정: 구성원 변경.

Coverage: set_in_training=True | yolo11s=80:in[44.928-179.712] resnet50=80:OUT[157.332-629.328] mobilenet_v2=80:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.997054) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.999219) | 1 | 실측 없음 |
| 2 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.612388) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.837689) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.404899) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.73824) | 4 | 실측 없음 |
| 4 | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.396977) | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.504324) | 3 | 실측 없음 |
| 5 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@cpu (0.183999) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@cpu (0.37274) | 6 | 실측 없음 |

**조건 B** — rate {'yolo11s': 45, 'resnet50': 45, 'mobilenet_v2': 45}. 판정: 구성원 변경.

Coverage: set_in_training=True | yolo11s=45:in[44.928-179.712] resnet50=45:OUT[157.332-629.328] mobilenet_v2=45:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.997054) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.991447) | 1 | 창 끝 V (94 s), buf 2: n=35, 0–0 (q13gpuV2_Adaptive, q13gpuV2_BoundGuard, q13gpuV2_Stop-restart, q4b_Adaptive, q4b_B, q4b_BoundGuard, q4b_C)<br>검증 V_postswap, buf 2: n=15, 0–0 (q13gpuV2_BoundGuard, q4b_BoundGuard, q4b_C) |
| 2 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.612388) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.864721) | 2 | 창 끝 V (94 s), buf 2: n=2, 0–0 (q4b_A) |
| 3 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.404899) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.77638) | 4 | 창 끝 V (94 s), buf 2: n=1, 3.0019–3.0019 (q4b_A) |
| 4 | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.396977) | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.706712) | 3 | 실측 없음 |
| 5 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@cpu (0.183999) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@cpu (0.437804) | 6 | 실측 없음 |

### Q1_3_persist_v3/cpu-gpu

Working set: yolo11s, resnet50, mobilenet_v2.
7/29 BoundGuard 결과 (5 run): commit=cand_1 revert=None → yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu.

**조건 A** — rate {'yolo11s': 80, 'resnet50': 80, 'mobilenet_v2': 80}. 판정: 구성원 변경.

Coverage: set_in_training=True | yolo11s=80:in[44.928-179.712] resnet50=80:OUT[157.332-629.328] mobilenet_v2=80:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.997054) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.999219) | 1 | 실측 없음 |
| 2 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.612388) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.837689) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.404899) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.73824) | 4 | 실측 없음 |
| 4 | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.396977) | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.504324) | 3 | 실측 없음 |
| 5 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@cpu (0.183999) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@cpu (0.37274) | 6 | 실측 없음 |

**조건 B** — rate {'yolo11s': 45, 'resnet50': 45, 'mobilenet_v2': 45}. 판정: 구성원 변경.

Coverage: set_in_training=True | yolo11s=45:in[44.928-179.712] resnet50=45:OUT[157.332-629.328] mobilenet_v2=45:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.997054) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.991447) | 1 | 창 끝 V (94 s), buf 2: n=35, 0–0 (q13gpuV2_Adaptive, q13gpuV2_BoundGuard, q13gpuV2_Stop-restart, q4b_Adaptive, q4b_B, q4b_BoundGuard, q4b_C)<br>검증 V_postswap, buf 2: n=15, 0–0 (q13gpuV2_BoundGuard, q4b_BoundGuard, q4b_C) |
| 2 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.612388) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.864721) | 2 | 창 끝 V (94 s), buf 2: n=2, 0–0 (q4b_A) |
| 3 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.404899) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.77638) | 4 | 창 끝 V (94 s), buf 2: n=1, 3.0019–3.0019 (q4b_A) |
| 4 | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.396977) | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.706712) | 3 | 실측 없음 |
| 5 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@cpu (0.183999) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@cpu (0.437804) | 6 | 실측 없음 |

**조건 B_q15** — rate {'yolo11s': 41, 'resnet50': 41, 'mobilenet_v2': 41}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=True | yolo11s=41:OUT[44.928-179.712] resnet50=41:OUT[157.332-629.328] mobilenet_v2=41:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.997054) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@gpu (0.991447) | 1 | 창 끝 V (94 s), buf 251: n=1, 0–0 (q15probeGPU_BoundGuard_b0.5)<br>창 끝 V (94 s), buf 252: n=15, 0–0 (q15gpu_Adaptive_b0.5, q15gpu_BoundGuard_b0.5, q15gpu_Stop-restart_b0.5)<br>창 끝 V (94 s), buf 503: n=9, 0–0 (q15gpu_Adaptive_b1.0, q15gpu_BoundGuard_b1.0, q15gpu_Stop-restart_b1.0)<br>창 끝 V (94 s), buf 754: n=9, 0–0 (q15gpu_Adaptive_b1.5, q15gpu_BoundGuard_b1.5, q15gpu_Stop-restart_b1.5)<br>검증 V_postswap, buf 251: n=1, 46.444–46.444 (q15probeGPU_BoundGuard_b0.5)<br>검증 V_postswap, buf 252: n=5, 3.276–21.215 (q15gpu_BoundGuard_b0.5)<br>검증 V_postswap, buf 503: n=3, 26.255–51.427 (q15gpu_BoundGuard_b1.0)<br>검증 V_postswap, buf 754: n=3, 26.845–50.051 (q15gpu_BoundGuard_b1.5) |
| 2 | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.612388) | yolo11s@gpu, resnet50@gpu, mobilenet_v2@cpu (0.865118) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.404899) | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.782041) | 4 | 실측 없음 |
| 4 | yolo11s@gpu, resnet50@cpu, mobilenet_v2@gpu (0.396977) | yolo11s@cpu, resnet50@gpu, mobilenet_v2@gpu (0.755994) | 3 | 실측 없음 |
| 5 | yolo11s@cpu, resnet50@gpu, mobilenet_v2@cpu (0.183999) | yolo11s@cpu, resnet50@gpu, mobilenet_v2@cpu (0.439279) | 5 | 실측 없음 |

### Q1_3_persist_v3/cpu-npu

Working set: yolo11s, resnet50, mobilenet_v2.
7/29 BoundGuard 결과 (5 run): commit=cand_1 revert=None → yolo11s@npu, resnet50@npu, mobilenet_v2@npu.

**조건 A** — rate {'yolo11s': 80, 'resnet50': 80, 'mobilenet_v2': 80}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=True | yolo11s=80:in[44.928-179.712] resnet50=80:OUT[157.332-629.328] mobilenet_v2=80:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu (0.999618) | yolo11s@npu, resnet50@npu, mobilenet_v2@npu (1.0) | 1 | 실측 없음 |
| 2 | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu (0.523505) | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu (0.767988) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu (0.412561) | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu (0.693462) | 4 | 실측 없음 |
| 4 | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu (0.318681) | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu (0.511223) | 3 | 실측 없음 |
| 5 | yolo11s@cpu, resnet50@npu, mobilenet_v2@cpu (0.221161) | yolo11s@cpu, resnet50@npu, mobilenet_v2@cpu (0.42017) | 5 | 실측 없음 |

**조건 B** — rate {'yolo11s': 45, 'resnet50': 45, 'mobilenet_v2': 45}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=True | yolo11s=45:in[44.928-179.712] resnet50=45:OUT[157.332-629.328] mobilenet_v2=45:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu (0.999618) | yolo11s@npu, resnet50@npu, mobilenet_v2@npu (0.991995) | 1 | 창 끝 V (94 s), buf 2: n=15, 0–0 (q13npuV2_Adaptive, q13npuV2_BoundGuard, q13npuV2_Stop-restart)<br>검증 V_postswap, buf 2: n=5, 0–0 (q13npuV2_BoundGuard) |
| 2 | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu (0.523505) | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu (0.776025) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu (0.412561) | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu (0.735523) | 4 | 실측 없음 |
| 4 | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu (0.318681) | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu (0.686458) | 3 | 실측 없음 |
| 5 | yolo11s@cpu, resnet50@npu, mobilenet_v2@cpu (0.221161) | yolo11s@cpu, resnet50@npu, mobilenet_v2@cpu (0.474392) | 5 | 실측 없음 |

**조건 B_q15** — rate {'yolo11s': 31, 'resnet50': 31, 'mobilenet_v2': 31}. 판정: 같은 5개의 순서 변경.

Coverage: set_in_training=True | yolo11s=31:OUT[44.928-179.712] resnet50=31:OUT[157.332-629.328] mobilenet_v2=31:OUT[814.332-2443]

| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |
|---|---|---|---|---|
| 1 | yolo11s@npu, resnet50@npu, mobilenet_v2@npu (0.999618) | yolo11s@npu, resnet50@npu, mobilenet_v2@npu (0.991065) | 1 | 창 끝 V (94 s), buf 190: n=15, 0–0 (q15npu_Adaptive_b0.5, q15npu_BoundGuard_b0.5, q15npu_Stop-restart_b0.5)<br>창 끝 V (94 s), buf 379: n=9, 0–0 (q15npu_Adaptive_b1.0, q15npu_BoundGuard_b1.0, q15npu_Stop-restart_b1.0)<br>창 끝 V (94 s), buf 568: n=9, 0–0 (q15npu_Adaptive_b1.5, q15npu_BoundGuard_b1.5, q15npu_Stop-restart_b1.5)<br>검증 V_postswap, buf 190: n=5, 0–19.698 (q15npu_BoundGuard_b0.5)<br>검증 V_postswap, buf 379: n=3, 2.02–8.46 (q15npu_BoundGuard_b1.0)<br>검증 V_postswap, buf 568: n=3, 6.8–8.857 (q15npu_BoundGuard_b1.5) |
| 2 | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu (0.523505) | yolo11s@npu, resnet50@npu, mobilenet_v2@cpu (0.775315) | 2 | 실측 없음 |
| 3 | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu (0.412561) | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu (0.751615) | 4 | 실측 없음 |
| 4 | yolo11s@npu, resnet50@cpu, mobilenet_v2@npu (0.318681) | yolo11s@cpu, resnet50@npu, mobilenet_v2@npu (0.713023) | 3 | 실측 없음 |
| 5 | yolo11s@cpu, resnet50@npu, mobilenet_v2@cpu (0.221161) | yolo11s@cpu, resnet50@npu, mobilenet_v2@cpu (0.479481) | 5 | 실측 없음 |

## 판정하지 않은 것

- 새 top-5 안에 다른 feasible 배치가 있는지는 offline ranking으로 판정할 수 없다. 판정하지 않았다.
- 실측 열은 기존 run의 기록을 옮긴 것이다. 조건 (buffer, 실행 모드, 창) 이 run마다 다르다.
