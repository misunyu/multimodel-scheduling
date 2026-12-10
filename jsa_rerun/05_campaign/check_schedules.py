#!/usr/bin/env python3
"""JSA I5 schedule check. For every run in campaign_plan.json (and pilot_plan.json) the
schedule and run arguments are compared with the same scenario's MAIN experiment:
initial placement (combination_stable), burst placement, per-model offered rate
(stable, burst, and every cand_*), slo_ms, the time before the first transition can
happen (stable + burst durations), buffer and background. Any difference -> FAIL and
the run must not be executed.

Also writes the two tables I5 asks for: main burst vs 7/29 burst (1-8), and main
candidates vs 7/29 candidates, per scenario.
"""
import json, os, sys, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import run_campaign_jsa as rcj

OLD = {"q13gpu": "schedules/q13_persistence_gpu_cpu-gpu.yaml", "q13npu": "schedules/q13_persistence_npu_cpu-npu.yaml",
       "q3": "schedules/q3_misprediction_cpu-gpu.yaml", "q6": "schedules/q6_ablation_cpu-gpu.yaml",
       "q5": "schedules/q5_misprediction_cpu-npu.yaml", "q4b": "schedules/q4b_control_cpu-gpu.yaml",
       "q4": "schedules/q4_infeasible_cpu-gpu.yaml"}


def load(p):
    return yaml.safe_load(open(os.path.join(PROJECT, p)))


def pl(cfg, c):
    return {e["model"]: e["execution"] for e in (cfg.get(c) or {}).values() if isinstance(e, dict)}


def rates(cfg, c):
    return {e["model"]: (e.get("infps"), e.get("slo_ms")) for e in (cfg.get(c) or {}).values() if isinstance(e, dict)}


def dur_of(r, c):
    for d in r["durations"]:
        k, v = d.split("=")
        if k == c:
            return int(v)
    return None


def check_run(r, main_cfg, main_run):
    errs = []
    cfg = load(r["schedule"])
    if "combination_stable" in cfg:
        if pl(cfg, "combination_stable") != pl(main_cfg, "combination_stable"):
            errs.append("stable placement")
        if rates(cfg, "combination_stable") != rates(main_cfg, "combination_stable"):
            errs.append("stable rate/slo")
    elif r["method"] != "Static":
        errs.append("no combination_stable")
    if pl(cfg, "combination_burst") != pl(main_cfg, "combination_burst"):
        errs.append("burst placement")
    if rates(cfg, "combination_burst") != rates(main_cfg, "combination_burst"):
        errs.append("burst rate/slo")
    br = rates(main_cfg, "combination_burst")
    for c in cfg:
        if c.startswith("cand_") and rates(cfg, c) != br:
            errs.append(f"{c} rate/slo")
        if c.startswith("cand_") and set(pl(cfg, c)) != set(br):
            errs.append(f"{c} working set")
    for c in ("combination_stable", "combination_burst"):
        if r["method"] != "Static" and dur_of(r, c) != dur_of(main_run, c):
            errs.append(f"duration {c}")
    if r["buffer"] != main_run["buffer"]:
        errs.append("buffer")
    if r["background"] != main_run["background"]:
        errs.append("background")
    return errs


def main():
    plan = json.load(open(os.path.join(HERE, "campaign_plan.json")))["runs"]
    pilot = json.load(open(os.path.join(PROJECT, "jsa_rerun", "04_pilot", "pilot_plan.json")))["runs"]
    mains = {}
    for r in plan:
        if r["bundle"] == 1 and r["method"] == "BoundGuard" and r["rep"] == 0:
            mains[r["scenario"]] = r
    res, fails = [], []
    for r in plan + pilot:
        s = r["scenario"]
        if s not in mains:          # C3 / Q1.5: existing schedules, not part of the main experiment
            res.append({"run_id": r["run_id"], "status": "n/a (no main schedule for this scenario)",
                        "schedule": r["schedule"]})
            continue
        main_run = mains[s]
        errs = check_run(r, load(main_run["schedule"]), main_run)
        res.append({"run_id": r["run_id"], "schedule": r["schedule"], "status": "PASS" if not errs else "FAIL",
                    "errors": errs})
        if errs:
            fails.append((r["run_id"], errs))
    # 7/29 comparison tables
    cmp = {}
    for s, old in OLD.items():
        o, n = load(old), load(mains[s]["schedule"])
        cmp[s] = {"old": old, "new": mains[s]["schedule"],
                  "burst_same": pl(o, "combination_burst") == pl(n, "combination_burst"),
                  "stable_same": pl(o, "combination_stable") == pl(n, "combination_stable"),
                  "burst_rates_same": rates(o, "combination_burst") == rates(n, "combination_burst"),
                  "cands_old": [pl(o, f"cand_{i}") for i in range(1, 6)],
                  "cands_new": [pl(n, f"cand_{i}") for i in range(1, 6)]}
    out = {"n_checked": len(res), "n_fail": len(fails), "fails": fails, "runs": res, "vs_0729": cmp}
    json.dump(out, open(os.path.join(HERE, "check_schedules.json"), "w"), indent=1)
    print(f"checked {len(res)} runs, FAIL {len(fails)}")
    for s, c in cmp.items():
        print(s, "burst_same", c["burst_same"], "stable_same", c["stable_same"], "burst_rates_same", c["burst_rates_same"])
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
