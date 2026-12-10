# (d) 재실행 campaign 계획

작성 2026-12-07. 계획서다. Code는 고치지 않았다.
n=5, N_cand=5, α=0.3, β=1.0 이다.

## 1. Scenario × method × rep

주 실험은 7/29 rerun과 같은 cell에 Oracle 두 변형을 더한다. Shedding은 off (기본값) 다.

| Scenario | BoundGuard | Adaptive | Stop-restart | Static | A | B | C | Oracle-direct | Oracle-first | 합 |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1.3 GPU | 5 | 5 | 5 | 5 | – | – | – | 5 | 5 | 30 |
| Q1.3 NPU | 5 | 5 | 5 | 5 | – | – | – | 5 | 5 | 30 |
| Q3 | 5 | 5 | 5 | 5 | – | – | – | 5 | 5 | 30 |
| Q6 | 5 | 5 | – | – | 5 | 5 | 5 | – | – | 25 |
| Q5 | 5 | 5 | 5 | 5 | – | – | – | 5 | 5 | 30 |
| §4b | 5 | 5 | – | – | 5 | 5 | 5 | 5 | 5 | 35 |
| Q4 (heavy-4) | 5 | 5 | – | – | 5 | 5 | 5 | oracle 있으면 5 | oracle 있으면 5 | 25 (+10) |
| **합** | | | | | | | | | | **205 (+10)** |

- Q4는 그대로 넣는다. "four vision applications" 변형의 재측정은 넣지 않는다.
- Q6은 Q3과 조건이 같다. 그래서 Oracle은 Q3에서만 돌린다.
- Oracle 열은 `plan_oracle.md` 의 정답 배치 결정이 끝난 뒤 돌린다. "oracle 없음" 인 scenario에서는 돌리지 않는다.

**추가 실험 (주 실험과 섞지 않는다)**

| 실험 | 내용 | run 수 |
|---|---|---|
| Shedding 발동 사례 | C3 NPU 0.70 (B=8000) 에서 BoundGuard shedding on 5, off 5 (`plan_queue_shedding.md` 7절) | 10 |
| Oracle 정답 결정 | 64 배치 × r | 64·r |
| N_cand=7 민감도 (넣을지는 미선님이 정한다) | BoundGuard × {Q3, Q5, Q4} × 5. 2.4에서 Q3 gkf 조건 A의 복구 배치가 7위였다 | 15 |

## 2. 총 시간 추정 (7/29 실측 기준)

7/29 per-run `wallclock_s` 평균이다. 출처는 각 run의 `run_manifest.json` 이다.

| 항목 | 계산 | 시간 |
|---|---|---|
| 7/29와 같은 155 cell | 7/29 155 run의 `wallclock_s` 합 | 4.67 h |
| Oracle-direct 25–30 run | × 약 105 s | 0.7–0.9 h |
| Oracle-first 25–30 run | × 약 153 s | 1.1–1.3 h |
| Oracle 정답 결정 | 64 × r × 약 104 s | r=1: 1.85 h, r=5: 9.3 h |
| Shedding 사례 | 10 × 약 57 s | 0.16 h |
| N_cand=7 (선택) | 15 × 최대 190 s (15 + 10 + 6·20 + 45) | 최대 0.8 h |
| **합 (r=1, N_cand=7 제외)** | 4.67 + 0.7–0.9 + 1.1–1.3 + 1.85 + 0.16 | **약 8.5–8.9 h** |
| **합 (r=5, N_cand=7 제외)** | 4.67 + 0.7–0.9 + 1.1–1.3 + 9.3 + 0.16 | **약 15.9–16.3 h** |

- 7/29 rerun에서 run 사이 간격은 중앙값 0 s, 평균 1.2 s 였다. 그래서 위 합에 간격은 거의 더해지지 않는다.
- 7/29에는 블록 사이에 사람이 쉬어 간 시간이 있었다 (13.4 h, 3.2 h). 위 추정에는 넣지 않았다.

## 3. 새 ranking으로 schedule을 다시 만드는 방법

- `scripts/generate_schedules.py` 는 출력 경로가 `schedules/` 로 고정되어 있다 (`:22`). Ranking 경로도 `SCENARIOS` (`:52-122`) 에 고정되어 있다. 그래서 그대로 실행하면 기존 schedule을 덮어쓴다.
- 새 생성기 `jsa_rerun/03_campaign/gen_schedules_jsa.py` 를 쓴다.
  - `generate_schedules` 를 module로 import한다.
  - Module 변수 `OUT_DIR` 와 `SCENARIOS` 의 ranking 경로만 메모리 안에서 바꾼다.
  - Ranking 입력은 `jsa_rerun/01_rankings_gkf/out/ranking_*__{model}_{cond}_b1.0.json` 이다.
  - 출력은 `jsa_rerun/03_campaign/schedules/` 다.
- `generate()` 는 header에 ranking 경로와 sha256을 적는다 (`:209-227`). 새 경로가 그대로 기록된다.
- Oracle 변형용 schedule (cand_1 = 정답 배치) 도 같은 생성기에서 만든다.

## 4. 출력 경로와 tag

- `scripts/run_scenario.py` 는 `RUNS = <repo>/runs` 가 고정이다 (`:28`). 다른 출력 root를 받는 flag가 없다.
- `scripts/run_campaign.py` 는 `run_scenario.py` 를 subprocess로 부른다. 그래서 module 변수를 바꾸는 방식이 통하지 않는다.
- 계획은 다음과 같다.
  - `jsa_rerun/03_campaign/run_scenario_jsa.py` 를 쓴다. `run_scenario` 를 import하고 `RUNS` 를 `jsa_rerun/03_campaign/runs/` 로 바꾼 뒤 `main()` 을 부른다.
  - `jsa_rerun/03_campaign/run_campaign_jsa.py` 를 쓴다. `run_campaign.py` 의 loop를 옮기되 위 wrapper를 부른다.
- Tag prefix는 `jsa1` 로 시작하고 **밑줄 없이** 붙인다. 예: `jsa1q3`, `jsa1q13gpu`, `jsa1q4`.
  - 이유: `scripts/aggregate_v33_campaign.py` 는 `runs/*_{tag}_{var}_r*` 로 glob한다. `jsa1_q3` 같은 이름은 `*_q3_BoundGuard_r*` 에 걸린다.
  - 출력 root를 분리하므로 이 위험은 이중으로 막힌다.
- 기존 `schedules/` 와 `runs/` 는 덮어쓰지 않는다.

## 5. 무인 실행과 이어서 실행하기

지금 상태는 다음과 같다.
- `run_campaign.py:72-105` 는 return code를 보지 않는다. 이미 끝난 run을 건너뛰지 않는다. rep는 항상 0부터 시작한다.
- `run_scenario.py:216-217` 의 timeout (`duration*6+300`) 이 나면 예외가 나고 manifest가 남지 않는다.

`run_campaign_jsa.py` 에 넣을 것은 다음과 같다.
1. 계획 표 (scenario, method, rep) 를 `campaign_plan.json` 으로 먼저 쓴다.
2. 각 run이 끝나면 `campaign_state.jsonl` 에 결과 (run_dir, rc, manifest 존재 여부) 를 한 줄 추가한다.
3. 다시 시작하면 manifest가 있고 rc ∈ {0, −6} 인 (scenario, method, rep) 는 건너뛴다.
   - rc −6 은 7/29에도 16 run에서 났다. Qt 종료 때의 abort라 data는 정상이었다.
4. Manifest가 없는 run은 같은 rep 번호로 다시 돈다. 실패한 directory는 지우지 않고 `FAILED.md` 를 남긴다.
5. 장비 확인 (GPU, `/dev/aries0`) 을 scenario 블록마다 먼저 한다. 실패하면 멈춘다.

## 6. 통계 보고 규칙 (미리 정한다)

- 복구 여부: "복구 run 수 / 5" 와 양측 95% Wilson 신뢰구간 (z=1.96).
  - 5/5 → [0.566, 1.000].
  - 0/5 → [0.000, 0.434].
- 시간 (지속시간, 탐색, 안정화): run 단위 값으로 집계한다.
  - 5 run이 모두 복구했을 때만 평균, 표준편차, 95% 신뢰구간을 낸다.
  - 신뢰구간은 t 분포, 자유도 4, t=2.776 이다. 식은 평균 ± 2.776·s/√5 다.
  - 표준편차는 표본 표준편차 (ddof=1) 다. 지금 원고의 "±" 는 ddof=0 이다 (`00_checks/report.md` 13번). 어느 쪽을 쓸지는 미선님이 정한다.
- 미복구 run은 관측 종료 시각에서 중도절단으로 표시한다. 그 시각을 복구 시간으로 넣지 않는다.
  - 이때는 복구한 run의 값과 개수를 따로 적는다.

## 7. 위험

- 장비가 원고와 다르다 (Ultra 9 285K, 원고는 i7-13700K; `00_checks/report.md` 2번). 7/29 당시 장비는 확인하지 못했다.
- `gkf_*` 로 ranking을 바꾸면 후보 순서가 달라진다.
  - Q3 조건 A에서는 7/29 복구 배치가 7위로 밀린다. N_cand=5 로는 닿지 않는다.
  - 조건 B에서는 5위다 (`01_rankings_gkf/comparison.md`).
  - 어느 rate 조건으로 ranking을 만드느냐에 따라 Q3 결과가 갈릴 수 있다.
- 모든 scenario에서 rate가 학습 범위 밖이다 (`coverage_check.txt`). 예: resnet50, mobilenet_v2 rate가 학습 최솟값보다 낮다. Q3/Q5/Q4의 working set은 학습 data에 없다.
- `bg.sync` 의 main thread 막힘은 그대로다 (`plan_phase_timestamps.md`).

## 8. 미선님이 정할 것

1. 재실행 ranking: `deploy_*` (7/29와 같음) 인지 `gkf_*` 인지.
2. `gkf_*` 라면 rate 조건: A (representative) 인지 B (failure 구간 offered rate) 인지.
3. N_cand=7 민감도를 넣을지.
4. Oracle 정답 결정의 rep 수.
5. 표준편차를 ddof=1로 바꿀지.
6. Q1.5 (`tab:b2`) 와 Q1.1, C3를 이번 campaign에 넣을지. 지시문 표에는 없다.
