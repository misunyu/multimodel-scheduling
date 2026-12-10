# 실행 실패

run_id jsa2_npu_N02_f0.25_nccn attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/runs/runs/20261209T180603Z_jsa2npu_N02_f0.25_nccn_r0",
 "path": "fixed",
 "planned_end_epoch": 1796839628.158,
 "process_end_epoch": 1796839634.0,
 "executor_rc": 0,
 "wallclock_s": 69.8,
 "process_end_minus_planned_s": 5.8420000076293945,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 4 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 4,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "2319824": {
   "device": "npu",
   "n_bg_gen": 20,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 52,
 "gap_with_done": 1
}
