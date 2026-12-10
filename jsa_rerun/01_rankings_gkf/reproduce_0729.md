# 2.0 7/29 ranking 재현

작성 2026-12-07. 계산은 `regen_rankings_gkf.py` 와 `compare.py` 로 했다. 결과 data는 `reproduce_0729.json` 이다.

## 방법

1. **1단계**: 기존 ranking 파일에 적힌 설정으로 다시 계산했다. 설정은 `deploy_*` 모델, `rates_representative`, α=0.3, β=1.0 이다. 결과는 `out/ranking_*__deploy_A_b1.0.json` 이다. 이것을 `rankings/ranking_*.json` 과 대조했다. 대조 항목은 순서와 네 값 (`pred_norm_throughput`, `pred_deadline_miss_rate`, `pred_norm_tokens`, `pred_score`) 이다.
2. **2단계**: 기존 ranking의 상위 5개를 각 run의 `schedule_snapshot.yaml` 과 대조했다.
   - 일반 schedule은 `cand_1..cand_5` 의 배치를 대조했다.
   - `_failure_only` (Static) 는 burst 하나만 있는지 봤다.
   - `_reapply_top1` (변형 C) 은 cand_1..5가 모두 rank 1인지 봤다.
   - Burst 배치가 rank 1인지 (`top1`) 또는 모두 CPU인지 (`allcpu`) 도 봤다.
3. **3단계**: `executor.log` 의 `[Executor] Starting schedule: X` 순서가 snapshot key 순서의 앞부분과 같은지 대조했다.

## 결과

| scenario / platform | 1단계 | 2단계 | 3단계 | 처음 달라진 단계 | 비고 |
|---|---|---|---|---|---|
| Q3Q6_paper_v3 / cpu-gpu | 일치 (순서, 네 값 모두 같음) | 일치 (q3 20 run, q6 25 run) | 일치 | 없음 | 이미 실행 중인 배치를 건너뜀 (아래) |
| Q5_paper_v3 / cpu-npu | 일치 | 일치 (20 run) | 일치 | 없음 | 이미 실행 중인 배치를 건너뜀 |
| Q4_heavy4 / cpu-gpu | 일치 | 일치 (25 run) | 일치 | 없음 | 이미 실행 중인 배치를 건너뜀 |
| Q4b_control_v3 / cpu-gpu | 일치 | 일치 (25 run) | 일치 | 없음 | burst = allcpu |
| Q1_3_persist_v3 / cpu-gpu | 일치 | 일치 (20 run) | 일치 | 없음 | burst = allcpu |
| Q1_3_persist_v3 / cpu-npu | 일치 | 일치 (20 run) | 일치 | 없음 | burst = allcpu |
| Q1_3_steady, Q2_4b_load (gpu, npu), Q3_mispred_1gen, Q3_mispred_2gen, Q5_npu_1gen, Q6_ablation_1gen | 일치 | 해당 없음 | 해당 없음 | 없음 | 7/29 rerun에서 쓰이지 않았다 |

- 1단계의 점수 최대 차이는 모든 파일에서 0.0 이다.
- 모델 파일 sha256은 7/29 ranking 기록 (`bundle_sha256`) 과 같다.
- Run manifest의 `ranking_sha256` 도 155 run 모두 현재 ranking 파일과 같다.
- 3단계의 `Starting schedule` 순서는 155 run 모두 snapshot key 순서의 앞부분과 같다. 순서가 중간에 끝나는 이유는 정해진 동작이며 불일치가 아니다.
  - Adaptive, Stop-restart, B는 `stop_after` = cand_1 이다.
  - BoundGuard, C는 commit 뒤 나머지를 건너뛴다.
  - A와 Q4 BoundGuard는 `reverted to best placement` 로 끝난다.

## 이미 실행 중인 배치를 건너뛴 경우 (불일치 아님)

`executor.log` 의 "QoS-triggered advance: combo=cand_1 placement identical to the current (violating) placement; no transition to validate, auto-advancing" 줄로 확인했다.

| scenario | method | run 수 | 건너뛴 후보 |
|---|---|---|---|
| Q3 | BoundGuard | 5/5 | cand_1 |
| Q6 | BoundGuard | 5/5 | cand_1 |
| Q5 | BoundGuard | 5/5 | cand_1 |
| Q4 | BoundGuard | 5/5 | cand_1 |

- 이 scenario들은 burst 배치가 ranking rank 1 이다 (`FAILURE` = `top1`). 그래서 cand_1이 burst와 같은 배치다.
- 원고 Q5 (`main.tex:776`) 는 이 건너뜀을 적는다. Q3 (`main.tex:715`) 는 "It rejects the top-ranked candidate and the next three" 라고 쓴다. Log에서 cand_1은 기각이 아니라 건너뜀이다.
- 같은 schedule의 A, B, C, Adaptive, Stop-restart log에는 이 건너뜀 줄이 없다.

## "7/29 결과와 직접 연결할 수 없음" 표시

- 해당 scenario 없음. 7/29 rerun에 쓰인 6개 ranking은 세 단계 모두 일치했다.
- 7/29 rerun에 쓰이지 않은 6개 ranking은 1단계만 확인했다. 연결할 7/29 결과가 없다.

## 함께 적는 사실

- `rankings/generate_rankings.py` 의 representative rate (조건 A) 는 실제 실행 rate와 다르다.
  - Q3Q6/Q5 ranking은 llama1b를 infps 80 으로 넣었다. 실행에서 llama1b는 2 req/s 로 적혀 있다. 실행기는 이 값을 읽지 않는다.
  - Q4b, Q1_3_persist ranking은 vision 80 으로 넣었다. 실행은 45 다.
- 현재 `deploy_*` 모델은 rate feature split이 0이다. 그래서 이 rate 차이는 `deploy_*` 순위를 바꾸지 않는다 (`models_check.md`).
