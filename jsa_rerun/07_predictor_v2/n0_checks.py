#!/usr/bin/env python3
"""N0 (instruction v5 section 4): read-only checks that need numbers from files.

Writes design/conditions.json (item 4) and n0_values.json (items 5, 6, 7, 11, 13, 14).
Nothing outside jsa_rerun/07_predictor_v2/ is written. No equipment is used.

  item 4  : five conditions from the campaign plan and the main schedules.
  item 5  : slo_ms of every vision view in the five conditions' schedules (main + exhaustive).
  item 6  : exhaustive runs whose cand_1 equals the burst placement: rows in cand_1, skip /
            apply_* events (records only; no SLO verdict and no measured value is used).
  item 7  : gen_schedules_v2.emit_schedule rebuilds every block of one exhaustive schedule
            (exh_q3_misprediction_gggc.yaml) from (placement, rate) and must equal it.
  item 11 : warmup_reset present in every valid exhaustive run; ACCT_FINAL json keys.
  item 14 : campaign LLM child starts on CPU (apply_start -> apply_done, scope=bg, to=cpu).
"""
import json, os, statistics as st, sys
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
CAMP = os.path.join(PROJECT, "jsa_rerun", "05_campaign")
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
sys.path.insert(0, CAMP)
sys.path.insert(0, HERE)
import export_phase_times as ept
import gen_schedules_v2 as G

COND = {  # condition -> campaign scenario short name
    "Q1.3 GPU": "q13gpu", "Q1.3 NPU": "q13npu", "Q3": "q3", "Q5": "q5", "Q4": "q4"}


def main():
    plan = json.load(open(os.path.join(CAMP, "campaign_plan.json")))["runs"]
    state = [json.loads(l) for l in open(os.path.join(CAMP, "campaign_state.jsonl"))]
    valid = {x["run_id"]: x for x in state if x["verdict"] == "유효"}
    out, conds = {}, {}
    # item 4
    for name, s in COND.items():
        main_r = next(r for r in plan if r["bundle"] == 1 and r["scenario"] == s and r["method"] == "BoundGuard")
        exh = [r for r in plan if r["bundle"] == 2 and r["scenario"] == s and r["rep"] == 0]
        cfg = yaml.safe_load(open(os.path.join(PROJECT, main_r["schedule"])))
        vis = [e for k, e in cfg["combination_burst"].items() if k.startswith("m")]
        bg = [e for k, e in cfg["combination_burst"].items() if k.startswith("bg")]
        st_rates = [e["infps"] for k, e in cfg["combination_stable"].items() if k.startswith("m")]
        conds[name] = {
            "scenario": s, "schedule": main_r["schedule"],
            "platform": "cpu-gpu" if any(e["execution"] == "gpu" for e in cfg["combination_stable"].values())
            else "cpu-npu",
            "views": [{"view": e["display"], "model": e["model"], "rate_B": e["infps"], "slo_ms": e.get("slo_ms")}
                      for e in vis],
            "background": [{"model": e["model"], "infps": e["infps"]} for e in bg],
            "background_flag": main_r["background"],
            "stable_rate": sorted(set(st_rates)), "buffer": main_r["buffer"],
            "n_placements": len(exh),
            "exh_runs": {r["placement_tag"]: r["run_id"].rsplit("-r", 1)[0] for r in exh},
        }
    os.makedirs(os.path.join(HERE, "design"), exist_ok=True)
    json.dump(conds, open(os.path.join(HERE, "design", "conditions.json"), "w"), indent=1)
    rates = sorted(v["rate_B"] for c in conds.values() for v in c["views"])
    out["item4_rateB_all_views"] = rates
    out["item4_r_ref_median"] = st.median(rates)
    # item 5
    slo = {}
    for name, s in COND.items():
        files = {r["schedule"] for r in plan if r["scenario"] == s and r["bundle"] in (1, 2)}
        vals = set()
        for f in files:
            cfg = yaml.safe_load(open(os.path.join(PROJECT, f)))
            for blk in cfg.values():
                if isinstance(blk, dict):
                    for k, e in blk.items():
                        if k.startswith("m"):
                            vals.add(e.get("slo_ms"))
        slo[name] = {"n_files": len(files), "slo_ms_values": sorted(vals, key=str)}
    out["item5_slo"] = slo
    # item 6
    i6 = {}
    for r in plan:
        if r["bundle"] == 2 and r.get("no_transition"):
            v = valid.get(r["run_id"])
            if not v:
                i6[r["run_id"]] = "유효 시도 없음"
                continue
            rd = os.path.join(PROJECT, v["run_dir"])
            ev = ept.parse_T(os.path.join(rd, "executor.log"))
            rows = ept.load_metrics(rd)
            c1 = [e for e in ev if e.get("combo") == "cand_1"]
            i6[r["run_id"]] = {"path": v.get("path"), "rows_cand_1": sum(1 for x in rows if x["combination"] == "cand_1"),
                               "skip": sum(1 for e in ev if e["ev"] == "skip"),
                               "cand_1_events": sorted({e["ev"] + (":" + e["scope"] if e.get("scope") else "") for e in c1}),
                               "view_apply_start": sum(1 for e in c1 if e["ev"] == "apply_start" and e.get("scope") == "view")}
    out["item6_no_transition_runs"] = i6
    # item 7
    ref = os.path.join(CAMP, "schedules", "exh_q3_misprediction_gggc.yaml")
    cfg = yaml.safe_load(open(ref))
    ws = ["yolo11s", "resnet50", "mobilenet_v2", "llama1b"]
    blocks = {}
    for blk in ("combination_stable", "combination_burst", "cand_1"):
        pl = {e["model"]: e["execution"] for e in cfg[blk].values()}
        rate = next(e["infps"] for k, e in cfg[blk].items() if k.startswith("m"))
        blocks[blk] = G.emit_block(blk, pl, ws, {m: rate for m in ws if m != "llama1b"}, ["llama1b"], 15)
    rebuilt = yaml.safe_load("\n".join(sum(([*b, ""] for b in blocks.values()), [])))
    out["item7_regen_equal"] = rebuilt == {k: cfg[k] for k in blocks}
    out["item7_ref"] = os.path.relpath(ref, PROJECT)
    # item 11
    n = w = 0
    keys = None
    for r in plan:
        if r["bundle"] == 2 and r["run_id"] in valid:
            rd = os.path.join(PROJECT, valid[r["run_id"]]["run_dir"])
            lines = open(os.path.join(rd, "executor.log"), errors="replace").read().splitlines()
            n += 1
            w += any(" warmup_reset " in l for l in lines)
            if keys is None:
                af = next(l for l in lines if l.startswith("[ACCT_FINAL] {") or l.startswith("[ACCT_FINAL] 1"))
                j = json.loads(af.split(" ", 3)[3])
                keys = {"top": sorted(j), "view": sorted(j["views"]["view1"])}
    out["item11"] = {"b2_valid": n, "with_warmup_reset": w, "acct_final_keys": keys}
    # item 14
    dur = []
    for x in valid.values():
        rd = os.path.join(PROJECT, x["run_dir"])
        ev = ept.parse_T(os.path.join(rd, "executor.log"))
        s0 = None
        for e in ev:
            if e["ev"] == "apply_start" and e.get("scope") == "bg" and e.get("action") == "start":
                s0 = e
            elif (e["ev"] == "apply_done" and e.get("scope") == "bg" and e.get("action") == "start"
                  and s0 is not None and e.get("to") == "cpu"):
                dur.append((e["mono"] - s0["mono"], e.get("outcome")))
                s0 = None
    out["item14_cpu_start"] = {"n": len(dur), "outcomes": sorted({o for _, o in dur}),
                               "s_min": min(d for d, _ in dur) if dur else None,
                               "s_median": st.median(d for d, _ in dur) if dur else None,
                               "s_max": max(d for d, _ in dur) if dur else None}
    json.dump(out, open(os.path.join(HERE, "n0_values.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "item6_no_transition_runs"}, ensure_ascii=False, indent=1))
    print(json.dumps(out["item6_no_transition_runs"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
