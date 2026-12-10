# 실행 실패

run_id jsa2_npu_N03_f0.5_ccnn attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/runs/runs/20261209T112525Z_jsa2npu_N03_f0.5_ccnn_r0",
 "path": "fixed",
 "planned_end_epoch": 1796815591.157,
 "process_end_epoch": 1796815595.0,
 "executor_rc": 0,
 "wallclock_s": 69.2,
 "process_end_minus_planned_s": 3.8429999351501465,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 2 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 2,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "1934372": {
   "device": "npu",
   "n_bg_gen": 20,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 53,
 "gap_with_done": 1
}
