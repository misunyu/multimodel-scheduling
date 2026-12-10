# 실행 실패

run_id jsa2_npu_anchorbase_2 attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/runs/runs/20261209T081400Z_jsa2npuanchorbase2_r0",
 "path": "fixed",
 "planned_end_epoch": 1796804105.156,
 "process_end_epoch": 1796804109.0,
 "executor_rc": 0,
 "wallclock_s": 67.5,
 "process_end_minus_planned_s": 3.8440001010894775,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 2 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 2,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "1748684": {
   "device": "npu",
   "n_bg_gen": 20,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 54,
 "gap_with_done": 0
}
