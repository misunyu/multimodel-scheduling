# 실행 실패

run_id jsa2c_gpu_anchor_3 attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/confirm/runs/20261210T102820Z_jsa2cgpuanchor3_r0",
 "path": "fixed",
 "planned_end_epoch": 1796898565.164,
 "process_end_epoch": 1796898567.0,
 "executor_rc": 0,
 "wallclock_s": 66.6,
 "process_end_minus_planned_s": 1.8359999656677246,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 2 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 2,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "3277971": {
   "device": "gpu",
   "n_bg_gen": 135,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 55,
 "gap_with_done": 1
}
