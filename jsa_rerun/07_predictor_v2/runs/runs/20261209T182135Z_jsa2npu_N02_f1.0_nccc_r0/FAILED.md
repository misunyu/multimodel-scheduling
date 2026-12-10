# 실행 실패

run_id jsa2_npu_N02_f1.0_nccc attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/runs/runs/20261209T182135Z_jsa2npu_N02_f1.0_nccc_r0",
 "path": "fixed",
 "planned_end_epoch": 1796840560.163,
 "process_end_epoch": 1796840569.0,
 "executor_rc": 0,
 "wallclock_s": 73.0,
 "process_end_minus_planned_s": 8.836999893188477,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 3 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 3,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "2335104": {
   "device": "cpu",
   "n_bg_gen": 2,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 52,
 "gap_with_done": 0
}
