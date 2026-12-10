# 실행 실패

run_id jsa2_npu_N01_f0.5_cccn attempt 2

{
 "run_dir": "jsa_rerun/07_predictor_v2/runs/runs/20261209T165408Z_jsa2npu_N01_f0.5_cccn_r0",
 "path": "fixed",
 "planned_end_epoch": 1796835314.156,
 "process_end_epoch": 1796835317.0,
 "executor_rc": 0,
 "wallclock_s": 67.9,
 "process_end_minus_planned_s": 2.8440001010894775,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 2 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 2,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "2250267": {
   "device": "npu",
   "n_bg_gen": 19,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 56,
 "gap_with_done": 0
}
