#!/usr/bin/env python3
"""v4.3 4.2: Oracle-direct / Oracle-first schedules for one condition, written after bundle 2
fixed the oracle placement by rule (oracle_summary.py). Files go to schedules_v43/ (the
existing schedules/ directory is not touched). Same construction as
gen_schedules_jsa.gen_oracle_schedules: main stable + burst blocks copied verbatim;
Oracle-direct cand_1 = oracle; Oracle-first cand_1 = oracle, cand_2..5 = condition-B ranking
minus the oracle, top 4.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_argv = sys.argv
sys.argv = sys.argv[:1]
import gen_schedules_jsa as G  # noqa: E402
import gen_shuffle_v43 as GS  # noqa: E402
sys.argv = _argv

SHORT = {"q13gpu": "q13_persistence_gpu", "q13npu": "q13_persistence_npu", "q3": "q3_misprediction",
         "q5": "q5_misprediction", "q4": "q4_infeasible"}


def gen(short, oracle_tag):
    sc = SHORT[short]
    ws, gens, art = G.ws_info(sc)
    pls = [G.pl_of(e) for e in art["ranking"]]
    oracle = next(p for p in pls if G.tag_of(p, ws) == oracle_tag)
    rank = next(e["rank"] for e in art["ranking"] if G.pl_of(e) == oracle) if "rank" in art["ranking"][0] else None
    rest = [p for p in pls if p != oracle][:4]
    os.makedirs(GS.OUT, exist_ok=True)
    a = GS._write(sc, f"oracle_direct_{sc}.yaml", [oracle], ws,
                  [f"# ORACLE-DIRECT: cand_1 = oracle placement {oracle_tag} (rule 4.2; condition-B rank {rank})."],
                  G.OUT)
    b = GS._write(sc, f"oracle_first_{sc}.yaml", [oracle] + rest, ws,
                  [f"# ORACLE-FIRST: cand_1 = oracle {oracle_tag}; cand_2..5 = condition-B ranking minus oracle, "
                   f"top 4: {' '.join(G.tag_of(p, ws) for p in rest)}."], G.OUT)
    return os.path.relpath(a, G.PROJECT), os.path.relpath(b, G.PROJECT)
