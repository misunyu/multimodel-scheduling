# 실행 실패

run_id jsa2_npu_N05_f1.0_ccnn attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/runs/runs/20261209T085332Z_jsa2npu_N05_f1.0_ccnn_r0",
 "path": "fixed",
 "planned_end_epoch": 1796806477.155,
 "process_end_epoch": 1796806479.0,
 "executor_rc": 0,
 "wallclock_s": 66.2,
 "process_end_minus_planned_s": 1.8450000286102295,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 2 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 2,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "1787277": {
   "device": "npu",
   "n_bg_gen": 19,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 54,
 "gap_with_done": 0
}
