# 1단계: 읽기 전용 확인 (항목 1–13)

작성 2026-12-07. 기존 파일은 고치지 않았다. 숫자는 파일과 명령 출력에서 읽었다.
14번은 `bound_numbers.md` 에 따로 있다.

이 문서에서 "7/29 rerun" 은 `docs/main_rerun_report.md` 의 155 run을 말한다.
그중 Q1.3 (`q13gpuV2`, `q13npuV2`) 40 run은 실제로는 2026-07-28 10:29–11:45 UTC 에 돌았다 (commit `b95c2611`).
나머지 115 run은 2026-07-29 에 commit `1f578f40` 에서 돌았다.

---

## 1. 저장소 상태

- Branch: `ubuntu_gpu_fsrr` (`origin/ubuntu_gpu_fsrr` 와 같음).
- 수정되었지만 commit되지 않은 파일: 없음.
- Untracked 파일: `배치검증_명세서_20260930.docx` 한 개 (작업 전부터 있었다). 작업 뒤에는 `jsa_rerun/` 이 더해진다.

`git log -15 --date=iso`:

```
12b77b4 2026-11-24 15:23:02 +0900 results: add performance logs from 2026-07-29 runs
fa0447f 2026-11-24 15:23:02 +0900 Rename entry points: schedule_executor_main -> boundguard, best_deploy_finder_executor -> deploy_recovery_main
56a4884 2026-07-31 15:23:22 +0900 check_transition_structure: account for the v39 emitter and worklist in the pre-flight grep
80d4ebe 2026-07-31 15:22:47 +0900 docs: record the commit hash in the v39 report
22e887e 2026-07-31 15:22:32 +0900 v39: NPU transition peaks, YOLO11x sustained rate, churn at n=8
5986a13 2026-07-31 14:07:15 +0900 check_transition_structure: account for v38's own apparatus in the pre-flight grep
5aa1b81 2026-07-31 14:06:33 +0900 docs: record the commit hash in the v38 re-measurement report
573b4ac 2026-07-31 14:06:23 +0900 hot-swap resource cost: re-measure at 10 Hz on the confirmed workload (ISSRE R4)
ebc0003 2026-07-31 13:27:53 +0900 docs: record the commit hash in the v37 registration report
4ba4d66 2026-07-31 13:27:45 +0900 confirmed table: register the values the paper cites, 63 of them
01c4a30 2026-07-31 10:40:58 +0900 docs: record the commit hash in the v36 paper-distribution report
03e8832 2026-07-31 10:40:49 +0900 paper: distribution copy, hash lock, and a paper-to-confirmed-table checker
8b4ecb7 2026-07-30 16:48:17 +0900 docs: record commit hashes in the v35 C3 report
c380d7b 2026-07-30 16:47:53 +0900 v35: C3 fluid-model revalidation — accumulation reproduces, drain does not
45687e5 2026-07-30 16:47:13 +0900 runs: store run artefacts verbatim so manifest hashes verify after a clone
```

## 2. 장비

| 항목 | 현재 값 | 출처 |
|---|---|---|
| CPU | **Intel(R) Core(TM) Ultra 9 285K**, 24 CPU, thread/core 1 | `lscpu` |
| GPU | NVIDIA GeForce RTX 5090, 32607 MiB, driver 580.159.03 | `nvidia-smi` |
| Memory | 62 GiB | `free -h` |
| NPU | PCI `85:00.0 Communication controller: Mobilint, Inc. Aries (rev 02)`, `/dev/aries0` | `lspci`, `ls /dev/aries*` |

- 원고 (`paper/main.tex:422`, `:426`) 는 CPU를 "Intel Core i7-13700K" 로 쓴다. **현재 장비와 다르다.**
- 7/29 run의 `run_manifest.json` 에는 CPU 정보가 없다. 7/29 당시 장비가 같았는지는 **확인 못 함**.
- 참고: mobilint 저장소 `REPRODUCE.md:138` 과 `PRE_COLLECTION_FINAL.md:115` 는 540창 학습 data 수집 host를 "Intel Core Ultra 9 285K" 로 적는다.
- fsrr `docs/` 에는 CPU model을 적은 문서가 없다 (`grep` 결과 0건).

## 3. `scripts/generate_schedules.py` 가 schedule을 쓰는 방식

- 후보 순서는 ranking 파일의 `ranking` 배열 순서에서 온다 (`:207` `R = art["ranking"]`, `:237-238` `cand_{i+1} = R[i]`).
- 그 배열은 `rankings/generate_rankings.py:130` 에서 `pred_score` 내림차순으로 정렬된 것이다.
- 배치는 각 항목의 `placement` 필드에서 읽는다 (`placement_of`, `:173-174`).
- `N_CAND = 5` 는 상수다 (`:123`).
- 입력 인자는 `--scenario` 하나뿐이다 (`:275`). 출력 경로는 `schedules/` 로 고정되어 있다 (`:22`, `:241`). 같은 이름의 파일을 덮어쓴다.
- Scenario마다 파일 3개를 쓴다.
  - `{sc}_{plat}.yaml`: stable, burst, cand_1..5.
  - `_failure_only.yaml`: Static용. burst만 있다.
  - `_reapply_top1.yaml`: 변형 C용. cand_1..5가 모두 rank-1 배치다.
- Burst 배치는 `FAILURE` 표 (`:34-50`) 에 따라 정한다. 값은 둘 중 하나다.
  - `allcpu`: 모든 모델이 CPU.
  - `top1`: ranking rank 1. 기본값이다.
- 실행기는 YAML key 순서대로 후보를 적용한다 (`boundguard.py:179-186` `_load_combinations`).

## 4. Ranking 파일

모든 파일이 α=0.3, β=1.0 이다. 생성일은 모두 2026-07-28 이다.
Model sha256은 모든 파일에서 현재 `xgboost_model/artifacts/` 의 파일과 같다.
- cpu_gpu: y1 `98471eab13d2…`, y2 `2c2ec55ad089…`, y3 `32a3055b2f0f…`, features `79e34d26dbfe…`, coverage `9204ec68312f…`.
- cpu_npu: y1 `953d477ade89…`, y2 `02fcab1a63ae…`, y3 `b62d27c974a6…`, features `79e34d26dbfe…`, coverage `1dd4af4fb129…`.

| 파일 | bundle_prefix | 후보 수 | rates_representative |
|---|---|---|---|
| Q3Q6_paper_v3_cpu-gpu | cpu_gpu/deploy_cpu_gpu | 16 | yolo11s 80, resnet50 80, mobilenet_v2 80, llama1b 80 |
| Q5_paper_v3_cpu-npu | cpu_npu/deploy_cpu_npu | 16 | 위와 같음 |
| Q1_3_steady_cpu-gpu / -npu | deploy_cpu_gpu / deploy_cpu_npu | 16 | yolo11s 30, yolo11m 20, resnet50 60, mobilenet_v2 90 |
| Q2_4b_load_cpu-gpu / -npu | 〃 | 16 | 위와 같음 |
| Q3_mispred_1gen_cpu-gpu | deploy_cpu_gpu | 32 | 위 + llama1b 2 |
| Q3_mispred_2gen_cpu-gpu | deploy_cpu_gpu | 64 | 위 + llama1b 2, qwen2_vl 1 |
| Q5_npu_1gen_cpu-npu | deploy_cpu_npu | 32 | 위 + llama1b 2 |
| Q6_ablation_1gen_cpu-gpu | deploy_cpu_gpu | 32 | 위 + llama1b 2 |
| Q4_heavy4_cpu-gpu | deploy_cpu_gpu | 16 | yolo11x/l/m 90, resnet50 90 |
| Q4b_control_v3_cpu-gpu | deploy_cpu_gpu | 8 | yolo11s/resnet50/mobilenet_v2 80 |
| Q1_3_persist_v3_cpu-gpu / -npu | deploy_cpu_gpu / deploy_cpu_npu | 8 | 위와 같음 |

7/29 rerun이 쓴 ranking 파일은 manifest의 `ranking_file` 에서 읽었다. 모든 manifest의 `ranking_sha256` 이 현재 파일의 sha256과 같다.

| Scenario | ranking 파일 | run 수 |
|---|---|---|
| Q1.3 GPU | `ranking_Q1_3_persist_v3_cpu-gpu.json` | 20 |
| Q1.3 NPU | `ranking_Q1_3_persist_v3_cpu-npu.json` | 20 |
| Q3, Q6 | `ranking_Q3Q6_paper_v3_cpu-gpu.json` | 20 + 25 |
| Q5 | `ranking_Q5_paper_v3_cpu-npu.json` | 20 |
| §4b | `ranking_Q4b_control_v3_cpu-gpu.json` | 25 |
| Q4 | `ranking_Q4_heavy4_cpu-gpu.json` | 25 |

`rankings/stale_beta0.5/` 의 파일은 7/29 rerun에 쓰이지 않았다.

## 5. 원고 `tab:b2` 와 Q1.5 "single hot-swap"

- `tab:b2` (`main.tex:657-676`) 근처에는 `%!cv` 주석이 없다.
- 값은 `fig/confirmed_values.json` 의 `q15_{gpu,npu}_{static,stoprestart,adaptive,boundguard}_b0.5_{p99,p999,miss,drop,late}` 와 같다.
  - 예: `q15_gpu_static_b0.5_p99` = 33656, `q15_gpu_boundguard_b0.5_miss` = 0.1859.
- 근거 run:
  - GPU: `runs/20260729T094154Z_q15gpu_*` – `runs/20260729T101613Z_q15gpu_*`.
  - NPU: `runs/20260729T153258Z_q15npu_*` – `runs/20260729T160712Z_q15npu_*`.
- 이 run의 manifest `repo_commit` 은 모두 `3efaa8c5` (2026-07-29 17:52:47 +0900) 다. run은 commit `e07b382` (2026-07-30, v34) 로 저장소에 들어갔다.
- Frame-buffer 수정과 backlog-preserve 수정은 모두 commit `6d36194` (2026-07-27 14:00 +0900) 에 처음 들어왔다.
  - `git merge-base --is-ancestor 6d36194 3efaa8c` 는 참이다.
  - `3efaa8c:adaptive_deploy.py` 에 두 수정이 다 있다: `_frame_buffer()` (L26), `Queue(maxsize=_frame_buffer())` (L278/368/422), `_transfer` (L504).
  - Run log에도 두 수정이 보인다. 예: `runs/20260729T095354Z_q15gpu_BoundGuard_b0.5_r0/executor.log:55` "backlog preserved across hot-swap (moved=252 dropped=0)".
  - **판정: `tab:b2` run은 두 수정 뒤에 실행되었다.**
- `docs/b2_buffer_sweep_report.md`, `docs/b2_slo_rerun_report.md` 는 2026-07-24 의 옛 B2 run을 다룬다. 그 run은 `runs/` 에 없다.
- Q1.5 "single hot-swap" (`main.tex:691`): **1이라는 값을 낸 집계는 저장소에 없다.**
  - `docs/transition_unit.md:42-48`, `docs/report_q_mapping.md:123` 도 출처를 "미상" 으로 적는다.
  - Run에서 확인되는 사실은 다음과 같다. q15 BoundGuard 22개 run 전부 다음과 같다.
    - `applied_sequence` = [stable, burst, cand_1].
    - `stop_after` = cand_1.
    - log에 "commit-and-stay: committed 'cand_1'" 이 있다.
  - Manifest의 `hotswaps_per_view` 는 BoundGuard와 Adaptive 모두 6이다. 이 값은 log의 "hot-swap complete" 줄 수다 (전환 2번 × view 3개). 1이 아니다.

## 6. "four vision applications" 변형 (`main.tex:463`)

- 근거 run은 `runs/` 에 있다.
  - v26 λ sweep: `runs/20260728T06*_lam{90..600}_{top1,recovery}`. Commit `88305e2` (2026-07-28). 보고서는 `docs/lambda_search_report.md`.
  - Snapshot의 모델은 yolo11s, yolo11m, resnet50, mobilenet_v2, llama1b 이다.
  - `docs/lambda_search_report.md:5-9` 는 이 sweep이 background LLM 없이 돌았으므로 무효라고 적는다.
- Background LLM을 켠 재측정은 λ=200 한 점뿐이다. placement마다 n=1 이다 (`docs/schedule_generation_report.md:20-29`).
  - `runs/20260728T065244Z_lam200_top1`: maxV 3.3652, lastV 3.2349.
  - `runs/20260728T065317Z_lam200_recovery`: maxV 5.1956, lastV 4.6008.
  - 두 manifest에는 `repo_commit` 필드가 없다.
- 그보다 앞선 07-22 진단 run은 `runs/` 에 없다 (**확인 못 함**).
- `docs/v39_conditions.md:35-50` 은 vision-4 비교값 5.2/3.4를 낸 λ를 저장소에서 찾을 수 없다고 적는다.
- 이 항목은 Q4 heavy-4 (`WS_HEAVY4`) 와 다른 working set이다.

## 7. Q4 수치

출처는 `fig/confirmed_values.json` 이다. 모든 key가 n=5, window 94 s 다.
`source` 는 "runs/ (v33 q4, 25 runs)" 다. 값은 `scripts/emit_v33_confirmed.py:58-64` 에 직접 적혀 있다.

| key | 값 ± sd |
|---|---|
| `q4_bg_lastV` | 362.5 ± 112.2 |
| `q4_bg_maxV` | 480.3 ± 46.4 |
| `q4_a_lastV` / `q4_a_maxV` | 352.1 ± 130.5 / 670.8 ± 148.4 |
| `q4_b_lastV` / `q4_b_maxV` | 294.2 ± 2.8 / 298.2 ± 3.0 |
| `q4_c_lastV` / `q4_c_maxV` | 292.6 ± 3.7 / 298.7 ± 3.2 |
| `q4_adaptive_lastV` / `q4_adaptive_maxV` | 315.1 ± 10.7 / 322.8 ± 10.9 |

원고의 숫자를 key와 대조한 결과다.

| 원고 (`main.tex`) | key |
|---|---|
| "362±112" (L742, L744) | `q4_bg_lastV` |
| "293–315" (L742) | `q4_c_lastV` 292.6 – `q4_adaptive_lastV` 315.1 |
| "480±46" (L742) | `q4_bg_maxV` |
| "298–323" (L742) | `q4_b_maxV` 298.2 – `q4_adaptive_maxV` 322.8 |
| "146" (L744) | **맞는 key 없음.** `docs/best_so_far_report.md:62-71` (2026-07-24) 의 BoundGuard maxV 146.1 |
| "75–78" (L744) | **맞는 key 없음.** 같은 보고서의 Static/Stop-restart/Adaptive maxV 74.9 / 77.8 / 77.8 |

- "146" 과 "75–78" 의 run (`q4_bsf_out`) 은 증발한 것으로 기록되어 있다 (`docs/confirmed_table_completion_report.md:242`).
  - 그 run은 per-model L_SLO (yolo11x 70, 11l 52, 11m 44, resnet50 12 ms) 를 썼다.
  - 7/29 run은 uniform 15 ms 다.
  - `docs/hotswap_resource_remeasure_report.md:354` 도 L744가 옛 값을 유지한다고 이미 적었다.
- Fig. 10 caption (`main.tex:733`) 과 본문 중 어느 쪽이 data와 맞는지:
  - Data에서 BoundGuard lastV 362.5 가 다섯 변형 중 가장 높다 (A 352.1, Adaptive 315.1, B 294.2, C 292.6).
  - **판정: data와 맞는 것은 본문 (L742) 이다. Caption의 "ends below the baselines" 는 data와 맞지 않는다.**
  - Fig. 10 (`fig/plot_bounded_v11.py:134-173`) 은 변형마다 `_r0` run 하나만 그린다. r0의 마지막 V는 BG 363.2, A 249.1, B 290.7, C 292.8, Adaptive 295.4 다.

## 8. `python scripts/check_paper.py`

종료 코드 0. 출력:

```
paper.lock:      OK (main.tex + 13/13 figures)
tracked values:  6 checked, 0 mismatch
untracked:       335 numerals (335 on 74 lines without %!cv, 0 on 0 annotated lines that no id explains)
figures:         13 referenced, 13 present

[OK] PAPER MATCHES CONFIRMED TABLE (0 mismatches).
```

참고: 검사기가 대조한 값은 6개다. 335개 숫자는 `%!cv` 주석이 없어 대조되지 않았다.

## 9. 원고 Section II (motivation)

- 현재 Section II ("Problem Context", `main.tex:92-276`) 에는 그림이 없다. 첫 그림은 Section III의 `architecture.pdf` (L280) 다.
- Section II의 숫자는 L233의 "5%" 하나다. 이 값은 Section IV c3 (0.95 μ*) 를 가리킨다.
- 예전 motivation 그림은 `qos_score_validation.pdf` 였다. v35에서 원고에서 빠졌다 (`docs/report_q_mapping.md:18`, `confirmed_values.json` `_meta.removed_figures`).
  - Script: `scripts/qos_recovery_validation.py`.
  - Data: `backup/results_pre_mla100_20260720_185647/results/qos_recovery_*.csv` (2026-04-09/10, 24개). 그림에 쓴 파일이 어느 것인지는 **확인 못 함**.
  - Schedule: `tests/stale_phantom/qos_recovery_schedule.yaml`.
  - Model set: mnasnet, squeezenet1.0-12, resnet50, resnext50 (`docs/q1_workload_attribution.md:53-95`).
- `main.tex:936` (Threats) 은 아직 "The motivating measurement of Section~\ref{problem_context}" 를 언급한다.

## 10. `gkf_*` 모델

위치는 mobilint 저장소다. fsrr에는 없다.

| 파일 | sha256 |
|---|---|
| `xgboost_model/artifacts/gkf_cpu_gpu_y1.json` | `2d9fbade0bd35a7bf301a484579bc2ddc08c426077d84fdd8ab3391e65218762` |
| `gkf_cpu_gpu_y2.json` | `8780d3cdfbe291dbfab4c16eea262d754c05aadf1dcc21d977b74f9901db2238` |
| `gkf_cpu_gpu_y3.json` | `4e6e19b28edeef1e3ca8fd17ee5bebc13fc18d7d1ea6cc0004d64ee66894a146` |
| `gkf_cpu_npu_y1.json` | `ae12ce1efe8d51b5c4bb208d1833d35f8926018dd930acd771befd5bf8cb2009` |
| `gkf_cpu_npu_y2.json` | `b1818ec79712a1f0280b9d5dedd9c19353aa0f553ea5c3c7ca17c3943dab74e0` |
| `gkf_cpu_npu_y3.json` | `5bdc016a8ace9e33d091bac6a861e2c854289202d0cab6c61ab769ced45310cc` |
| `gkf_cpu_{gpu,npu}_features.json` | `79e34d26…` (deploy_* features 와 같음) |
| `gkf_cpu_gpu_coverage.json` / `gkf_cpu_npu_coverage.json` | `9204ec68…` / `1dd4af4f…` (deploy_* coverage 와 같음) |

- **Full-fit 모델이다. Fold 모델이 아니다.**
  - `xgboost_model/full_collection_540/scripts/train_groupkfold.py:78-82` 가 `Xv[valid]` 전체로 학습해 `gkf_cpu_{platform}_{tag}.json` 으로 저장한다.
  - Fold 모델은 `_fold{f}.json` 이라는 다른 이름으로 저장된다 (`:74-75`).
  - Docstring `:15-16` 도 "full-data, for P3/P4/P6 reuse" 라고 적는다.
- Fold 사본이 `runs/20260810_150000_repro/out/` 에도 있다. full-fit 파일은 그 폴더에 없다.

## 11. 그림 안의 내부 메모 문자열

Fig 번호는 `main.tex` 의 figure 환경 순서다.

| Fig | 파일 | script와 줄 | 문자열 |
|---|---|---|---|
| 2 | `bounded_recovery_analysis.pdf` | `fig/plot_bounded_v11.py:69` | x tick "§4b\nCPU–GPU" |
| 2 | 〃 | `fig/plot_bounded_v11.py:97` | legend "published form: $T$ substituted for lead" |
| 2 | 〃 | `fig/plot_bounded_v11.py:104` | title "...; dotted = published form, which the $k{=}1$ cases exceed" |
| 7 | `c3_fluid_validation.pdf` | `fig/plot_c3_v11.py:176-182` (문자열은 L179) | footnote "measurements (source_kind hardware)" |
| 8 | `b2_buffer_sweep.pdf` | `fig/plot_b2_v11.py` | 세 문자열 모두 없음 |

- L19, L67 (`plot_bounded_v11.py`) 은 docstring과 주석이라 그림에 들어가지 않는다.
- Fig. 8에는 다른 문제가 있다. Footnote (`plot_b2_v11.py:122-126`) 가 "the published 8.13 ms was the $1000/\lambda$ fallback" 이라고 쓴다. 그러나 `tab:b2` caption은 deadline을 15 ms 라고 쓴다.

## 12. Scenario × method run 수 (7/29 rerun)

모든 cell이 n=5 다. 합계 155. `INVALID.md` 가 있는 run은 이 155에 없다.

| Scenario | BoundGuard | Adaptive | Stop-restart | Static | A | B | C |
|---|---|---|---|---|---|---|---|
| Q1.3 GPU (`q13gpuV2`) | 5 | 5 | 5 | 5 | – | – | – |
| Q1.3 NPU (`q13npuV2`) | 5 | 5 | 5 | 5 | – | – | – |
| Q3 (`q3`) | 5 | 5 | 5 | 5 | – | – | – |
| Q6 (`q6`) | 5 | 5 | – | – | 5 | 5 | 5 |
| Q5 (`q5`) | 5 | 5 | 5 | 5 | – | – | – |
| §4b (`q4b`) | 5 | 5 | – | – | 5 | 5 | 5 |
| Q4 (`q4`) | 5 | 5 | – | – | 5 | 5 | 5 |

- `executor_rc` 는 139 run이 0이고 16 run이 −6 이다. −6인 run의 log는 Qt 종료 때 "terminate called without an active exception" 으로 끝난다.
- 무효 표시 run (`INVALID.md`) 은 24개다: `q13gpu_*` 20, `q13npu_Static` 4 (commit `c847c08`).
- 7/28 pilot `runs/20260728T*_q3_boundguard_r0` 1개는 155에 들어가지 않는다.
- **λ 표기 오류:** `docs/main_rerun_report.md:74` 는 Q5를 "λ 25/45" 로 쓴다. 실제 schedule snapshot과 manifest는 25/80 이다. `docs/v39_conditions.md:16-24` 도 이를 오기로 기록했다.

## 13. "±" 의 뜻

종류마다 확인한 결과, **모두 모집단 표준편차 (`ddof=0`) 다.** 표준오차나 신뢰구간을 쓴 곳은 찾지 못했다.

| 수치 종류 | 계산 위치 |
|---|---|
| lastV, maxV, cumV, hot-swap 수 (Q1.3, Q3, Q4, Q5, Q6, §4b) | `scripts/aggregate_v33_campaign.py:79` `st.pstdev` |
| lead, search, δ, bound (예: 58.0±4.3) | 집계 script 없음. `compute_bound.py` 의 run별 값으로 다시 계산하면 pstdev와 맞다 (bound 4.29, lead 0.63, search 1.02). stdev면 4.80, 0.71, 1.14 다 (`bound_numbers.md`) |
| Q1.5 (`tab:b2`) | `scripts/analyze_q15.py:68` pstdev |
| Q1.1 overhead | `scripts/analyze_q11.py:61` pstdev; `scripts/runtime_overhead_analysis.py:201` `np.std` (ddof=0) |
| Detection sensitivity | `scripts/detection_sensitivity_v34.py:130` pstdev |
| C3 fluid | `scripts/emit_c3_confirmed.py:32,107,138`, `scripts/analyze_c3.py:193,240` pstdev |
| Hot-swap memory | `scripts/emit_hotswap_confirmed.py:89`, `scripts/analyze_hotswap_mem.py:213,226` pstdev |
| v39 (YOLO11x 61.5±5.3 등) | `scripts/emit_v39_confirmed.py:99,124` pstdev |

- 그림의 error bar는 `confirmed_values` 의 `sd` 필드를 그린다 (`plot_b2_v11.py:80`, `plot_q13_v11.py:90,117` 등).
- 원고는 "mean and standard deviation" (`main.tex:580`) 이라고만 쓰고 ddof는 밝히지 않는다.
- Q3 persist 30.4±0.5 는 pstdev 0.49, stdev 0.55 라서 반올림으로는 어느 쪽인지 구분되지 않는다.
