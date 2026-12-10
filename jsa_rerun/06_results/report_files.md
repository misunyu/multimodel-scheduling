### Commit (`jsa_impl`, `12b77b4` 위에 새 commit만, push 없음)

| commit | 내용 |
|---|---|
| `bae4117` | JSA I1–I3: phase timestamps, run-level accounting, latest-value shedding |
| `bb46836` | JSA I1: carry run_s on the combo apply_done event |
| `23c2e31` | JSA v3.4 F1–F3, F7 |
| `60e0adf` | JSA v4.1 F8, F9 (revert moves the LLM back; feeder config records) |
| `457136d` | JSA v4.3 F10 (per-call `bg_gen`, `bg_gen_end`). 4단계의 모든 run이 이 commit이다 |

- `12b77b4` 와 `457136d` 사이에 바뀐 파일은 여섯 개다. `adaptive_deploy.py`, `boundguard.py`, `runtime/background_llm.py`, `runtime/bg_entry.py`, `unified_viewer.py`, `view_handlers.py`. 모두 규칙 5번이 허용한 파일이다. `scripts/run_scenario.py` 는 바뀌지 않았다.
- Tracked 파일에 commit되지 않은 변경이 없다 (`git status`).

### 건드리지 않은 것의 확인 (2026-12-09)

- `ubuntu_gpu_fsrr` 는 `12b77b4f…` 그대로다.
- `xgboost_model/artifacts/`, `rankings/`, `schedules/`, `runs/`, `docs/`, `fig/`, `paper/`, `manuscript/`, `model_registry.py`: tracked 변경 없음. 위 경로에 새 untracked 파일도 없다 (`rankings/__pycache__/` 는 ignore 대상이다).
- 최상위 `predictions.csv`: sha256 `5c90bb2d89550f35…`. 이전 점검 때와 같다.
- 기존 `results/performance_*.json` (tracked) 은 바뀌지 않았다. 실험 중에 새 `results/performance_2026120*.json` 이 untracked로 생겼다 (runtime이 쓰는 파일).
- `jsa_rerun/01_rankings_gkf/out/`, `jsa_rerun/05_campaign/schedules/`: campaign 시작 (2026-12-08 09:15 UTC) 뒤에 바뀐 파일이 없다.
- `/home/msyu/PycharmProjects/multimodel-scheduling-mobilint` (repo B) 는 읽기만 했다.
- HF cache는 건드리지 않았다. `HF_HUB_OFFLINE` 은 wrapper만 준다.
- 원고와 그림은 고치지 않았다. 원고와의 대조와 수정은 chat에서 한다.

### 5단계에서 새로 만든 파일 (`jsa_rerun/06_results/`)

- Script: `aggregate_v43.py`, `oracle_final.py`, `order_shuffle.py`, `report_tables.py`, `oof_rank.py`, `train_range.py`, `paper_values.py`, `make_report_v3.py`.
- 결과: `per_run.csv`, `transitions.csv`, `load.csv`, `llm_calls.csv`, `cells.csv`, `cells_check.txt`, `load_checks.json`, `aggregate_meta.json`, `oracle.md`, `oracle_final.json`, `order_shuffle.md`, `oof_rank.csv`, `oof_rank.md`, `train_range.md`, `paper_values.md`, `report_tables.md`.
- 고친 집계 script: `export_load.py` (`changes_after_start.md` 1번). `oracle_summary.py`, `export_phase_times.py`, `judge.py` 는 고치지 않았다.
