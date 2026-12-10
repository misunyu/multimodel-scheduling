# JSA 재실험 준비 v2: 최종 보고

작성 2026-12-07. 저장소 `fsrr-multimodel-scheduling` (branch `ubuntu_gpu_fsrr`, HEAD `12b77b4`).
GPU·NPU 측정은 하지 않았다. Predictor를 다시 학습하지 않았다. 기존 파일은 하나도 고치지 않았다. git add/commit/push 하지 않았다.

## 1. 단계별 결과 요약

**1단계 (`00_checks/report.md`, `bound_numbers.md`)**
- 현재 CPU는 Intel Core Ultra 9 285K 다. 원고는 i7-13700K 로 쓴다. 7/29 당시 CPU는 manifest에 없어 확인하지 못했다.
- `tab:b2` run (7/29, commit `3efaa8c`) 은 frame-buffer 수정과 backlog-preserve 수정 (`6d36194`) 뒤에 실행되었다. "single hot-swap" 의 1을 낸 집계는 없다.
- Q4 본문의 "146" 과 "75–78" 은 확정표 key와 맞지 않는다. 증발한 07-24 run (per-model SLO) 의 값이다. Fig. 10 caption의 "ends below the baselines" 는 data와 맞지 않는다.
- `check_paper.py` 는 OK다. 대조한 값은 6개고, 335개 숫자는 대조되지 않았다. 원고의 "±" 는 모두 pstdev (ddof=0) 다.
- Fig. 2와 Fig. 7에 내부 메모 문자열이 들어 있다 (`plot_bounded_v11.py:69,97,104`, `plot_c3_v11.py:179`).

**2단계 (`01_rankings_gkf/`)**
- 7/29 ranking은 세 단계 모두 재현되었다. 점수 차는 0.0 이다.
- `deploy_*` 는 rate feature split이 0개다. 학습 경로에서 rate 열이 540/540 행 모두 0이었다. `gkf_*` 는 split의 37–48% 가 rate feature에 있다.
- Feature 목록 37개는 같았다. 그래서 2단계를 계속했다.
- `gkf_*` 로 바꾸면 Q3 조건 A에서 7/29 복구 배치가 5위 → 7위로 간다. 조건 B에서는 5위 그대로다.
- 모든 scenario에서 일부 모델의 rate가 학습 범위 밖이다. Q3/Q5/Q4 working set은 학습 data에 없다.

**3단계 (`02_plans/`)**
- 계획서 5개를 썼다. 구현은 하지 않았다.
- 발동 사례로 C3 NPU 0.70 (B=8000) 을 제안했다. 지금 harness에는 deadline 요청 class가 없고, LLM은 queue를 쓰지 않는다.
- 실측 S는 지금 run 산출물로 계산할 수 없다. y2와 y3이 기록되지 않는다.
- 주 실험 205 run과 추가 실험의 총 시간은 약 8.5–8.9 h 다 (Oracle 정답 결정 1 rep 기준).

## 2. 1단계 14번: 58.0±4.3 s 재현과 네 숫자의 출처

- **58.0±4.3 s 는 재현되었다.**
  - `scripts/compute_bound.py` 를 Q3 BoundGuard 5 run의 `metrics.csv` 에 다시 돌렸다.
  - bound는 59, 65, 54, 59, 53 s 다. 평균 58.0, pstdev 4.29 (stdev는 4.80).
  - Run별 값: L = 9, 10, 9, 9, 8 s; k = 5; T_v = 3 (상수); δ = 7, 8, 6, 7, 6 s.
- δ는 기각 후보의 `(label 간격 − T_v)` 중 **최댓값** 이다 (`compute_bound.py:48-54`). 이 값을 k=5개 후보 전부에 곱한다.
  - Q3의 최댓값 간격은 매 run cand_4→cand_5 (9–11 s) 다.
  - 이 간격에는 LLM을 CPU로 옮기는 동안 `bg.sync` 가 Qt main thread를 막아 생긴 `metrics.csv` 7–8 s 공백이 들어 있다.
  - k=5에는 이미 실행 중이라 약 1 s 만에 건너뛴 cand_1도 들어간다.
  - 역산값 9.8 s/후보는 T_v + δ = 3 + 6.8 과 같다.
- 네 숫자의 출처:

| 숫자 | 출처 |
|---|---|
| 58.0±4.3 s | `compute_bound.py` run별 값의 평균과 pstdev. 확정표 `q3_bound` |
| 23 s | `T+N_cand(T_v+δ)` = 3+5·4. Fig. 11 생성 script (`fig/sim_d2.py`) 는 저장소와 git 이력에 없다 |
| 24–26 s | 7/29 이전 문서 (`docs/c2_integrity_report_v6.md:75,89`; 옛 `q3_bound`=26 s). 계산 code는 없다. **본문 어디에도 인용되지 않는다** (caption `main.tex:753` 에만 있다) |
| 33 s | Eq. (11) 의 직접 대입 `3+5·(3+1)+10`. T_stable≈10 s 의 출처는 미상이다 |

- Q3·Q5 run별 시각은 `00_checks/bound_numbers.md` 5절에 있다. 적용 완료, 검증 종료, 확정 결정 시각은 log에 절대 시각이 없어 복원하지 못했다.

## 3. 2.0 재현: scenario별로 처음 달라진 단계

| ranking | 처음 달라진 단계 |
|---|---|
| Q3Q6_paper_v3 / cpu-gpu (Q3, Q6) | 없음 |
| Q5_paper_v3 / cpu-npu (Q5) | 없음 |
| Q4_heavy4 / cpu-gpu (Q4) | 없음 |
| Q4b_control_v3 / cpu-gpu (§4b) | 없음 |
| Q1_3_persist_v3 / cpu-gpu, cpu-npu (Q1.3) | 없음 |
| 나머지 6개 (7/29 미사용) | 없음 (1단계만 해당) |

- 이미 실행 중인 배치를 건너뛴 경우: Q3, Q6, Q5, Q4 BoundGuard 모두 5/5 에서 cand_1을 건너뛰었다. 불일치로 세지 않았다.
- 모델 sha256과 155 run의 `ranking_sha256` 은 모두 기록과 같다.

## 4. 2.4 판정 (β=1.0)

| scenario | 조건 | Top-5 변화 | 7/29 복구 배치 (기존 순위 → 새 순위) |
|---|---|---|---|
| Q3, Q6 (Q3Q6_paper_v3 / cpu-gpu) | A | 구성원 변경 | 5 → 7 |
| 〃 | B | 동일 | 5 → 5 |
| Q5 (Q5_paper_v3 / cpu-npu) | A | 같은 5개의 순서 변경 | 2 → 3 |
| 〃 | B | 같은 5개의 순서 변경 | 2 → 2 |
| Q4 (Q4_heavy4 / cpu-gpu) | A = B | 같은 5개의 순서 변경 | 과거 복구 없음 |
| §4b (Q4b_control_v3 / cpu-gpu) | A | 구성원 변경 | 1 → 1 |
| 〃 | B | 구성원 변경 | 1 → 1 |
| Q1.3 GPU (Q1_3_persist_v3 / cpu-gpu) | A | 구성원 변경 | 1 → 1 |
| 〃 | B | 구성원 변경 | 1 → 1 |
| Q1.3 NPU (Q1_3_persist_v3 / cpu-npu) | A | 같은 5개의 순서 변경 | 1 → 1 |
| 〃 | B | 같은 5개의 순서 변경 | 1 → 1 |
| Q1_3_steady / cpu-gpu, Q2_4b_load / cpu-gpu | A | 동일 | 7/29 run 없음 |
| Q1_3_steady / cpu-npu, Q2_4b_load / cpu-npu, Q3_mispred_1gen, Q3_mispred_2gen, Q5_npu_1gen, Q6_ablation_1gen | A | 같은 5개의 순서 변경 | 7/29 run 없음 |

- 복구 배치는 rep마다 같았다.
  - Q3/Q6: 10 run 모두 llama1b@cpu, vision은 GPU.
  - Q5: 5 run 모두 llama1b@cpu, vision은 NPU.
  - §4b와 Q1.3: 모두 가속기.
- β=0.5 참고값, B_q15 보조 조건, 새 top-5 배치별 기존 실측 기록, coverage는 `01_rankings_gkf/comparison.md` 에 있다.

## 5. 확인하지 못한 항목과 이유

| 항목 | 이유 |
|---|---|
| 7/29 run 당시의 CPU model | Manifest에 장비 정보가 없다 |
| Q1.5 "single hot-swap" 의 근거 수치 | 1을 낸 집계가 저장소에 없다. 문서들도 "미상" 이다 |
| "146", "75–78" 의 run | `q4_bsf_out` 이 증발했다 |
| 옛 motivation 그림이 쓴 CSV | 24개 중 어느 것인지 기록이 없다 |
| v26 이전 (07-22) four-vision 진단 run | `runs/` 에 없다 |
| 23 s, 24–26 s 의 생성 code | `fig/sim_d2.py` 가 저장소와 git 이력에 없다 |
| 후보별 적용 완료, 검증 종료, 확정 결정의 절대 시각 | `executor.log` 에 timestamp가 없다. `metrics.csv` 는 1 s 해상도이고 LLM 이동 중 7–8 s 비어 있다 |
| `deploy_*` 학습 당시 feature 행렬 자체 | 저장되어 있지 않다. 같은 학습 경로를 다시 실행해 rate 열이 0임을 확인했다 |
| `[ACCT]` 식의 실측 동작 | `runs/` 에 `[ACCT]` 줄이 없다 (`FSRR_ACCT` 를 켠 run이 없다) |
| 실측 S (oracle 기준 2) | 기존 run에 y2 (late 수) 와 y3 (tokens/s) 기록이 없다 |
| 새 top-5 안의 다른 feasible 배치 | offline ranking으로 판정할 수 없다 (지시대로 판정하지 않음) |

## 6. 미선님이 정해야 할 항목

**원고 관련 (chat session)**
1. 장비 표기 (i7-13700K 대 현재 Ultra 9 285K).
2. Q4의 "146 / 75–78" 문장과 Fig. 10 caption "ends below the baselines".
3. Fig. 11 caption의 "24–26 s" (본문 인용처가 없음) 와 Eq. (11) 의 33 s.
4. Fig. 2, 7의 내부 메모 문자열. Fig. 8 footnote의 8.13 ms 와 `tab:b2` caption의 15 ms 의 차이.
5. Q3 문단의 "rejects the top-ranked candidate" (log에서는 건너뜀).
6. "±" 의 ddof를 원고에 밝힐지. 재실행에서 ddof=1로 바꿀지.

**재실행 관련**
7. 재실행 ranking: `deploy_*` 인지 `gkf_*` 인지. `gkf_*` 라면 rate 조건 A인지 B인지. Q3 복구 배치의 순위가 이 선택에 따라 5위 또는 7위다.
8. Bound 식의 k와 δ 정의: 건너뛴 후보를 셀지, δ를 최댓값·합·대표값 중 무엇으로 할지, L의 정의.
9. `bg.sync` 의 main thread 막힘을 고칠지. 고치면 실행 동작이 바뀐다.
10. Shedding 발동 사례 조건 (제안: C3 NPU 0.70). Revert로 끝난 run에 적용할지. Latest-value 삭제 방식. "SLO를 넘는 view" 판정 방식.
11. Oracle: 실측 S를 위해 y2·y3 기록을 추가할지, 기준 2를 바꿀지. y2 deadline 규약. 정답 결정 rep 수. 전수 측정 방식. Oracle-first의 cand_2..5.
12. N_cand=7 민감도를 넣을지.
13. Q1.5, Q1.1, C3를 재실행에 넣을지.
14. Section II 동기 실험을 다시 잴지.

## 7. 새로 만든 파일과 기존 파일 확인

모두 `jsa_rerun/` 아래에 있다. Untracked 상태다.

```
jsa_rerun/REPORT.md
jsa_rerun/00_checks/report.md              1단계 1–13
jsa_rerun/00_checks/bound_numbers.md       1단계 14
jsa_rerun/00_checks/bound_check.py         14번 재계산 script (compute_bound.py import)
jsa_rerun/00_checks/bound_check.json       14번 결과
jsa_rerun/01_rankings_gkf/reproduce_0729.md / .json   2.0
jsa_rerun/01_rankings_gkf/models_check.md             2.1
jsa_rerun/01_rankings_gkf/check_models.py / .json     2.1 script와 결과
jsa_rerun/01_rankings_gkf/regen_rankings_gkf.py       2.2 (generate_rankings.py import, BUNDLE만 교체)
jsa_rerun/01_rankings_gkf/compare.py                  2.0, 2.4 대조
jsa_rerun/01_rankings_gkf/render_comparison.py        comparison.md 생성
jsa_rerun/01_rankings_gkf/comparison.md / .json       2.4
jsa_rerun/01_rankings_gkf/coverage_check.txt          학습 범위 대조
jsa_rerun/01_rankings_gkf/out/index.json + ranking_*.json (88개)   재계산 ranking
jsa_rerun/02_plans/plan_queue_shedding.md
jsa_rerun/02_plans/plan_phase_timestamps.md
jsa_rerun/02_plans/plan_oracle.md
jsa_rerun/02_plans/plan_rerun_campaign.md
jsa_rerun/02_plans/plan_motivation.md
```

부수 효과를 막은 방법:
- `DeployPredictor.predict_best_combination` 은 저장소 최상위 `predictions.csv` (tracked) 를 덮어쓴다. `regen_rankings_gkf.py` 는 이 쓰기를 막았다. 실행 전후 sha256 (`5c90bb2d…`) 이 같음을 확인했다.
- Python 실행은 `PYTHONDONTWRITEBYTECODE=1` 로 했다.
- mobilint 저장소는 읽기만 했다. 그 저장소의 기존 수정 파일 (`model_schedules.yaml`, `predictions.csv` 등) 은 수정 시각이 2026-08-26, 2026-10-12 다. 이번 작업 전 것이다.

`git status` (작업 끝):

```
On branch ubuntu_gpu_fsrr
Your branch is up to date with 'origin/ubuntu_gpu_fsrr'.

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	jsa_rerun/
	"\353\260\260\354\271\230\352\262\200\354\246\235_\353\252\205\354\204\270\354\204\234_20260930.docx"

nothing added to commit but untracked files present (use "git add" to track)
```

`git diff --stat` 출력은 비어 있다. Tracked 파일 변경은 0개다. `.docx` 는 작업 전부터 untracked였다.
