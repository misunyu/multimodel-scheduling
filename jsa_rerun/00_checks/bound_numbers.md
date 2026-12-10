# 1단계 14번: Bound 숫자 네 가지의 출처와 재현

작성 2026-12-07. 재계산 script는 `jsa_rerun/00_checks/bound_check.py` 다. 이 script는 `scripts/compute_bound.py` 를 고치지 않고 import한다. 결과는 `bound_check.json` 에 있다.

## 요약

| 숫자 | 원고 위치 | 출처 | 재현 |
|---|---|---|---|
| 58.0±4.3 s | Q3 문단 (`main.tex:715`) | `scripts/compute_bound.py` 의 run별 값 5개를 평균하고 pstdev를 낸 값. 입력은 `runs/*_q3_BoundGuard_r{0..4}/metrics.csv` | **재현됨.** 평균 58.0, pstdev 4.29 |
| 23 s | Fig. 11 (`d2_budget_rank.pdf`) | `T + N_cand(T_v+δ)` = 3 + 5·(3+1). `docs/figure_fix_report_v14.md:23` 이 `d2_budget_bound_q3`=23 으로 적는다 | 식으로는 23이 나온다. 그림을 만든 script는 저장소에 없다 (**확인 못 함**) |
| 24–26 s | Fig. 11 caption (`main.tex:753`) | `docs/c2_integrity_report_v6.md:75,89`, `docs/PENDING_DECISIONS.md:277,414`. 옛 확정표의 `q3_bound` = 26 s (δ=LLM 2.9 s) (`docs/q1_workload_attribution.md:19`, `docs/gate_f_fig3_attribution.md:20`) | 계산 code를 찾지 못했다. **본문에는 인용되지 않는다** |
| 33 s | Eq. (11) (`main.tex:551-555`) | 원고에 숫자를 직접 대입한 식. `3 + 5·(3+1) + 10` | 산술로는 33이다. T_stable≈10 s의 출처는 미상이다 (`docs/gate_f_fig3_attribution.md:106`) |

## 1. 58.0±4.3 s 를 만든 script와 입력

- Run별 값: `scripts/compute_bound.py` 의 `bound_for_run(run_dir, form="q35")`.
- 입력: 각 run의 `metrics.csv` 하나뿐이다 (`compute_bound.py:38-39`, `recompute_from_run.load_metrics`).
- 확정표: `fig/confirmed_values.json` 의 `q3_bound` 는 value 58.0, `source` "runs/20260729T013710Z_q3_BoundGuard_r0" 이다.
- 5개 run을 평균하고 sd를 내는 script는 찾지 못했다. 값은 `scripts/emit_v33_confirmed.py` 에 직접 적혀 있다.

## 2. Q3 run별 L, k, T_v, δ

T_v는 측정값이 아니라 상수 3.0 s 다 (`compute_bound.py:32`).
모든 시각은 `metrics.csv` 의 1초 해상도 label 변화에서 읽었다.

| run | L (s) | k | T_v (s) | δ (s) | 후보 간 간격 (s) | bound (s) | search (s) |
|---|---|---|---|---|---|---|---|
| `20260729T013710Z_q3_BoundGuard_r0` | 9.0 | 5 | 3.0 | 7.0 | 1, 3, 4, 10 | 59.0 | 27.0 |
| `20260729T013852Z_q3_BoundGuard_r1` | 10.0 | 5 | 3.0 | 8.0 | 4, 3, 11 (cand_1 행 없음) | 65.0 | 28.0 |
| `20260729T014034Z_q3_BoundGuard_r2` | 9.0 | 5 | 3.0 | 6.0 | 1, 3, 4, 9 | 54.0 | 26.0 |
| `20260729T014215Z_q3_BoundGuard_r3` | 9.0 | 5 | 3.0 | 7.0 | 1, 3, 4, 10 | 59.0 | 27.0 |
| `20260729T014358Z_q3_BoundGuard_r4` | 8.0 | 5 | 3.0 | 6.0 | 1, 3, 4, 9 | 53.0 | 25.0 |

δ는 code에서 이렇게 집계된다 (`compute_bound.py:48-54`).

```python
deltas = [max(0.0, (times[i + 1] - times[i]).total_seconds() - T_V)
          for i in range(len(times) - 1)]
...
rejected = deltas[:k - 1] if form != "q4" else deltas
delta = max(rejected) if rejected else 0.0
```

- `times` 는 `metrics.csv` 에서 label이 `cand_*` 로 바뀐 시각이다.
- δ는 기각된 후보들의 `(간격 − T_v)` 중 **최댓값** 이다. 합이나 평균이 아니다. 0 아래는 0으로 자른다.
- Bound는 `L + k·(T_v + δ)` 다 (`:79-80`). 같은 최댓값 δ를 k개 후보 전부에 곱한다.
- k는 V(t)≤ε 시점에 걸려 있던 label의 번호다 (`recompute_from_run.py:94-101`). Q3에서는 cand_5 → k=5 다.
- L은 첫 위반 (`v_score > 1`) 부터 첫 `cand_*` label 행까지다 (`:66-73`). 그 첫 행은 이미 실행 중이라 건너뛴 cand_1이다.

## 3. 재계산

| 값 | n | 평균 | pstdev (ddof=0) | stdev (ddof=1) |
|---|---|---|---|---|
| bound | 5 | **58.0** | **4.29** | 4.80 |
| L | 5 | 9.0 | 0.63 | 0.71 |
| δ | 5 | 6.8 | 0.75 | 0.84 |
| search | 5 | 26.6 | 1.02 | 1.14 |
| 원고 형태 `T + k(T_v+δ)` | 5 | 52.0 | 3.74 | 4.18 |

- **58.0±4.3 s 는 같은 run과 같은 code로 다시 나온다.** "±" 는 pstdev다.
- 다른 scenario에서 같은 계산을 한 결과다 (`bound_check.json`).

| scenario | k | L | δ | bound | search |
|---|---|---|---|---|---|
| Q6 BoundGuard | 5 | 9.0±0.0 | 6.4±0.49 | 56.0±2.45 | 26.0±0.0 |
| Q5 BoundGuard | 2 | 22.4±3.77 | 3.0±2.45 | 34.4±1.2 | 27.2±0.4 |
| Q4 BoundGuard (form q4) | 5–6 | 9.8±0.4 | 1.0±0.0 | 30.8±0.4 | 정의 없음 |
| Q1.3 GPU / NPU | 1 | 10.8±0.4 | 0.0 | 13.8±0.4 | 10.8±0.4 |
| §4b | 1 | 10.2±0.4 | 0.0 | 13.2±0.4 | 10.2±0.4 |

## 4. 23 s, 24–26 s, 33 s 의 근거

- **23 s**
  - 식 `T + N_cand(T_v+δ)` 에 δ=1 s 를 넣으면 3 + 5·4 = 23 이다.
  - `docs/figure_fix_report_v14.md:23` 은 그림 평면의 값을 `d2_budget_bound_q3`=23 으로 적는다. 그러나 현재 `fig/confirmed_values.json` 에는 `d2_budget` key가 없다 (`grep` 0건).
  - `docs/d2_simulation_report.md:66,82` 는 생성 script를 `fig/sim_d2.py`, `fig/sim_d2_sweep.py` 로 적는다. 두 파일은 저장소에 없다. git 이력에도 없다.
- **24–26 s**
  - Caption (`main.tex:753`) 은 "the Q3 bound quoted above is 24–26 s" 라고 쓴다.
  - **본문에서 이 값을 인용한 곳은 없다.** 본문 Q3 문단 (`main.tex:715`) 이 현재 인용하는 bound는 58.0±4.3 s 다.
  - 이 범위는 7/29 rerun 이전 문서에 있다: `docs/c2_integrity_report_v6.md:75,89` ("paper 상한(24–26s)"), `docs/PENDING_DECISIONS.md:277,414`.
  - 옛 확정표는 `q3_bound` = 26 s (`T+k(T_v+δ)`, δ=LLM 2.9 s), `q4_bound` = 24 s 였다 (`docs/q1_workload_attribution.md:19,24,48`).
  - 24와 26을 낸 계산 code는 찾지 못했다 (**확인 못 함**).
- **33 s**
  - 원고가 숫자를 직접 대입한 식이다 (`main.tex:551-555`): T=3, T_v=3, N_cand=5, δ≈1, T_stable≈10.
  - 이 값을 만든 code는 없다.
  - `docs/gate_f_fig3_attribution.md:98-106` 은 같은 식에 δ=2.9 를 넣으면 42.5 s 라고 적는다. T_stable≈10 s 의 출처는 "미상" 으로 적는다.
- **δ≈2.9 s** (원고 `main.tex:715`, `:753`, `:776`)
  - 출처 문서는 `docs/c2_integrity_report.md:54` ("llama1b CPU 워커 신규 적재 ~2.9s") 와 `docs/hotswap_resource_report.md:47` 이다.
  - 7/29 log에서 llama1b CPU 적재 시간은 run마다 이렇다 (`[bg-llm llama1b/cpu] loaded (… ms)`).
    - Q3: 3938, 4043, 3469, 4575, 3173 ms.
    - Q5: 2769, 2876, 2858, 2776, 2848 ms.
  - 7/29 Q3 log의 vision hot-swap 값 (`hot-swap complete (delta=…ms)`) 은 36–1083 ms 다.

## 5. Q3, Q5 run별 시각 복원

### 기록의 한계

- `executor.log` 의 줄에는 timestamp가 없다. 사건의 순서만 알 수 있다.
- 시각은 `metrics.csv` (1 s timer, 초 단위) 에서만 읽을 수 있다.
- `metrics.csv` 의 `combination` label은 적용이 **시작될 때** 바뀐다 (`adaptive_deploy.py:227`).
- LLM을 옮기는 후보에서 `metrics.csv` 행이 7–8 s 비어 있다.
  - `boundguard.py:343-350` 이 `self._bg.sync(...)` 를 Qt main thread에서 부른다.
  - `runtime/background_llm.py:93-104` 는 새 child가 load될 때까지 0.5 s 간격으로 기다린다.
  - 그동안 1 s metrics timer가 돌지 않는다.

| 시각 | 기록 여부 |
|---|---|
| 첫 위반 | 기록 없음. `metrics.csv` 의 첫 `v_score > 1` 행 |
| 부하 주입 | `metrics.csv` 의 첫 `combination_burst` 행 |
| Controller 활성화 | 명시적 사건 없음. 대용값으로 첫 `cand_*` 행을 쓴다 |
| 첫 후보 서비스 시작 | 건너뛰지 않은 첫 `cand_*` 행 (적용 시작 시각) |
| 후보별 적용 시작 | `cand_k` 행 |
| 후보별 적용 완료 | **확인 못 함.** Log에 상대 시간 (`hot-swap complete (delta=…ms)`) 만 있다. 절대 시각이 없다 |
| 후보별 검증 종료 | **확인 못 함.** `QoS-validate … elapsed=3.xs` 는 `entered_at` 기준 상대 시간이다. `entered_at` 은 출력되지 않는다 |
| 확정 | **확인 못 함.** 결정 줄 (`committing.`) 에 시각이 없다. 적용 시작 시각만 있다 |
| V(t) ≤ ε 도달 | 그 뒤로 계속 ≤ 1 인 첫 행 (strict t_r) |

### Q3 BoundGuard (CPU–GPU)

모든 시각은 2026-07-29 UTC 다. "–" 는 해당 행이 없다는 뜻이다.

| run | 첫 위반 | 부하 주입 | cand_1 (건너뜀) | cand_2 | cand_3 | cand_4 | cand_5 (확정 후보) | 행 공백 | V≤ε |
|---|---|---|---|---|---|---|---|---|---|
| r0 | 10:37:33 | 10:37:32 | 10:37:42 | 10:37:43 | 10:37:46 | 10:37:50 | 10:38:00 | 10:37:52 뒤 8 s | 10:38:03 |
| r1 | 10:39:14 | 10:39:14 | – | 10:39:24 | 10:39:28 | 10:39:31 | 10:39:42 | 10:39:34 뒤 8 s | 10:39:45 |
| r2 | 10:40:57 | 10:40:56 | 10:41:06 | 10:41:07 | 10:41:10 | 10:41:14 | 10:41:23 | 10:41:16 뒤 7 s | 10:41:27 |
| r3 | 10:42:38 | 10:42:37 | 10:42:47 | 10:42:48 | 10:42:51 | 10:42:55 | 10:43:05 | 10:42:57 뒤 8 s | 10:43:09 |
| r4 | 10:44:22 | 10:44:20 | 10:44:30 | 10:44:31 | 10:44:34 | 10:44:38 | 10:44:47 | 10:44:40 뒤 7 s | 10:44:52 |

- Log 순서상 cand_1은 "placement identical to the current (violating) placement … auto-advancing" 으로 건너뛰었다 (5 run 모두).
- cand_2, cand_3, cand_4는 "saturated … advancing" 으로 기각되었다. cand_5는 "validated (V(t)=… <= eps=1.0); committing." 이다.

### Q5 BoundGuard (CPU–NPU)

모든 시각은 2026-07-29 UTC 다.

| run | 첫 위반 | 부하 주입 | cand_1 (건너뜀) | cand_2 (확정 후보) | 행 공백 | V≤ε |
|---|---|---|---|---|---|---|
| r0 | 15:05:29 | 15:05:38 | 15:05:48 | 15:05:56 | 15:05:48 뒤 8 s | 15:05:56 |
| r1 | 15:08:02 | 15:08:11 | 15:08:21 | 15:08:29 | 15:08:21 뒤 8 s | 15:08:29 |
| r2 | 15:10:34 | 15:10:44 | – | 15:11:01 | 15:10:53 뒤 8 s | 15:11:01 |
| r3 | 15:13:07 | 15:13:17 | – | 15:13:34 | 15:13:26 뒤 8 s | 15:13:34 |
| r4 | 15:15:39 | 15:15:49 | 15:15:59 | 15:16:07 | 15:15:59 뒤 8 s | 15:16:07 |

- 5 run 모두 첫 위반이 부하 주입보다 9–10 s 앞선다. 첫 위반은 `combination_stable` 행에서 일어난다.
- r2와 r3에는 `cand_1` 행이 없다. 그래서 `compute_bound.py` 가 L을 cand_2 행까지 잰다 (27 s). 이때 δ는 0이 된다.

## 6. T와 L

| 기호 | 뜻 | 값 |
|---|---|---|
| T | 설정된 monitoring window | 3 s (`boundguard.py:1470` `--qos-window-t 3`, `unified_viewer.py:16` `FSRR_V_WINDOW=3.0`) |
| L | 첫 위반부터 첫 후보 label 행까지 (`compute_bound.py` 정의) | Q3 9.0±0.63 s, Q5 22.4±3.77 s |

- 원고의 L (GPU 9.0 s, NPU 22.4 s; `main.tex:558`, `:776`) 은 위 계산과 같다.
- Q5의 L 중 부하 주입 전 구간 (`lead_pre_activation_s`) 은 run별로 9, 9, 10, 10, 10 s 다.
- `compute_bound.py` 의 L은 첫 후보 행까지다. 그 후보는 건너뛴 cand_1이다. 지시문의 L 정의 ("첫 후보가 서비스될 때까지") 로 재면 값이 다르다. 실제 서비스된 첫 후보 (cand_2) 까지는 다음과 같다.
  - Q3: 10, 10, 10, 10, 9 s.
  - Q5: 27, 27, 27, 27, 28 s.
- 참고: CLAUDE.md는 T=5 s 로 적는다. Code의 기본값은 3 s 다.

## 7. 단서 두 값과 code에서 찾은 이유

- 58.0 s 에서 역산한 후보당 값 (58.0 − 9.0)/5 = 9.8 s 는 `T_v + δ` = 3.0 + 6.8 과 같다.
- 9.8 s 가 되는 이유는 code에 있다.
  1. δ는 기각된 후보 간격의 **최댓값** 에서 T_v를 뺀 값이다 (`compute_bound.py:48-54`).
  2. Q3에서 최댓값 간격은 매 run cand_4 → cand_5 (9–11 s) 다. 이 간격에는 `metrics.csv` 의 7–8 s 행 공백이 들어 있다. 그 공백은 cand_5가 llama1b를 CPU로 옮길 때 `bg.sync` 가 main thread를 막아서 생긴다.
  3. Bound는 이 최댓값을 k=5개 후보 모두에 곱한다 (`:79-80`). 이 5개에는 약 1 s 만에 건너뛴 cand_1도 들어간다.
  4. `T_v` 는 측정값이 아닌 상수 3.0 이다.
- 실측 탐색에서 구한 후보당 값 (26.6 − 9.0)/5 ≈ 3.5 s 는 실제 간격의 평균과 같은 크기다. r0의 간격 합은 1+3+4+10 = 18 s 다.
- 원고의 δ (vision 약 1 s, LLM 이동 약 2.9 s) 는 `compute_bound.py` 의 δ와 다른 양이다.
  - 원고의 δ는 전환 하나의 비용이다.
  - `compute_bound.py` 의 δ는 label 간격에서 T_v를 뺀 값이다. 여기에는 판정 시각, 1 s 해상도, LLM 적재 중 metrics 공백이 섞인다.
- 위 두 값은 단서로만 적는다.
