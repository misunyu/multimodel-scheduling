#!/usr/bin/env python3
"""Structure-F schedules (instruction v5 3.2) through the campaign's own emitter.

scripts/generate_schedules.py is imported as a module (as 05_campaign/gen_schedules_jsa.py
does); only its emit_combo() is called. It writes one block per combo with a uniform
rate over the vision views, slo_ms = SLO_UNIFORM_MS (15) and the generative entries as
bg<i> with GEN_FPS (2). Nothing in scripts/ or schedules/ is written.

Structure F: combination_stable, combination_burst and cand_1 all carry the TARGET
placement at the TARGET rate. Block lengths are run arguments (--combo-duration), not
schedule content.
"""
import importlib.util, os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
_spec = importlib.util.spec_from_file_location("gs", os.path.join(PROJECT, "scripts", "generate_schedules.py"))
gs = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(gs)
BLOCKS = ("combination_stable", "combination_burst", "cand_1")


def emit_block(name, placement, ws, rates, gens, slo_ms):
    """One combo block. rates: {vision model: fps}; must be uniform (emit_combo takes one lam)."""
    vals = {rates[m] for m in ws if m not in gens}
    assert len(vals) == 1, f"non-uniform rate {rates}"
    assert slo_ms == gs.SLO_UNIFORM_MS, slo_ms
    return gs.emit_combo(name, placement, ws, vals.pop(), gens)


def emit_schedule(header, placement, ws, rate, gens):
    body = []
    for b in BLOCKS:
        body += emit_block(b, placement, ws, {m: rate for m in ws if m not in gens}, gens, 15) + [""]
    return "\n".join(header + [""] + body)
