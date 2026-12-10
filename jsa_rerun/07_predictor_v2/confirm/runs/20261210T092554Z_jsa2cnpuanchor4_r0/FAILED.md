# 실행 실패

run_id jsa2c_npu_anchor_4 attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/confirm/runs/20261210T092554Z_jsa2cnpuanchor4_r0",
 "path": "fixed",
 "planned_end_epoch": 1796894819.156,
 "process_end_epoch": 1796894823.0,
 "executor_rc": 0,
 "wallclock_s": 67.4,
 "process_end_minus_planned_s": 3.8440001010894775,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 2 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 2,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "3216935": {
   "device": "npu",
   "n_bg_gen": 20,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 55,
 "gap_with_done": 0
}
