# 실행 실패

run_id jsa2_npu_N01_f0.25_nncn attempt 1

{
 "run_dir": "jsa_rerun/07_predictor_v2/runs/runs/20261209T181605Z_jsa2npu_N01_f0.25_nncn_r0",
 "path": "fixed",
 "planned_end_epoch": 1796840230.156,
 "process_end_epoch": 1796840235.0,
 "executor_rc": 0,
 "wallclock_s": 68.4,
 "process_end_minus_planned_s": 4.8440001010894775,
 "missing": [],
 "v4_reasons": [
  "n_exec_start 2 != planned 1 (unintended restart)"
 ],
 "n_exec_start": 2,
 "load_failed": false,
 "llm_reasons": [],
 "llm_flags": {
  "2329759": {
   "device": "npu",
   "n_bg_gen": 21,
   "flags": [
    "decode 시간 없음"
   ]
  }
 },
 "verdict": "실행 실패",
 "n_rows": 55,
 "gap_with_done": 0
}
