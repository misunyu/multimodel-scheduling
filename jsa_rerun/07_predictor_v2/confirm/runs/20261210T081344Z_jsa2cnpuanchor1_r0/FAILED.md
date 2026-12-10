# 실행 실패

run_id jsa2c_npu_anchor_1 attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/confirm/runs/20261210T081344Z_jsa2cnpuanchor1_r0",
 "path": "fixed",
 "planned_end_epoch": 1796890489.157,
 "process_end_epoch": 1796890493.0,
 "executor_rc": 0,
 "wallclock_s": 67.9,
 "process_end_minus_planned_s": 3.8429999351501465,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 2 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 2,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "3145150": {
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
