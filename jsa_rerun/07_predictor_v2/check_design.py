#!/usr/bin/env python3
"""N1 step 5: check every schedule and run of design/design.json (instruction v5 5절 5).

For every run (collection, anchor, pilot) and both schedule lengths:
  1. the three blocks (combination_stable, combination_burst, cand_1) exist, and carry the
     same placement and the same rate; the placement equals the run's placement and the
     rate equals the group's rate on every vision view;
  2. run length: --combo-duration equals the 3.2 table for the run's length, stop_after
     cand_1, mode 1, no trigger;
  3. buffer = the condition's buffer for E-groups and 12 for N-groups; background flag and
     bg1 entry iff the set has llama1b (infps 2); slo_ms 15 on every vision view;
  4. no schedule has a condition's (model set, rate vector);
  5. run_ids are unique; every group has 2^n placements; the 060 and 100 schedules of a
     placement differ only in the header line "run length".
Exit 1 when any check fails.
"""
import json, os, sys
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
LEN = {100: ["combination_stable=15", "combination_burst=10", "cand_1=75"],
       60: ["combination_stable=15", "combination_burst=10", "cand_1=35"]}


def main():
    d = json.load(open(os.path.join(HERE, "design", "design.json")))
    conds = json.load(open(os.path.join(HERE, "design", "conditions.json")))
    cond_sig = {(tuple(v["model"] for v in c["views"]) + (("llama1b",) if c["background"] else ()),
                 tuple(v["rate_B"] for v in c["views"])) for c in conds.values()}
    cbuf = {"E_Q1.3": 2, "E_Q3": 12, "E_Q5": 12, "E_Q4": 300}
    errs, n_checked = [], 0
    runs = d["collection"] + d["pilot"]
    ids = [r["run_id"] for r in runs]
    if len(ids) != len(set(ids)):
        errs.append("duplicate run_id")
    for g in d["groups"]:
        if len(g["placements"]) != 2 ** len(g["ws"]) or len(set(g["placements"])) != len(g["placements"]):
            errs.append(f"group {g['platform']} {g['workload']} {g['f']}: placements {len(g['placements'])}")
    for r in runs:
        e = []
        cfg = yaml.safe_load(open(os.path.join(PROJECT, r["schedule"])))
        blocks = ["combination_stable", "combination_burst", "cand_1"]
        if [k for k in cfg] != blocks:
            e.append(f"blocks {list(cfg)}")
        sigs = set()
        for b in blocks:
            blk = cfg.get(b) or {}
            pl = {x["model"]: x["execution"] for x in blk.values()}
            vis = [x for k, x in blk.items() if k.startswith("m")]
            bg = [x for k, x in blk.items() if k.startswith("bg")]
            if pl != r["placement"]:
                e.append(f"{b} placement {pl}")
            if any(float(x["infps"]) != float(r["rate"]) for x in vis):
                e.append(f"{b} rate")
            if any(x.get("slo_ms") != 15 for x in vis):
                e.append(f"{b} slo")
            if [x["model"] for x in vis] != r["vision"]:
                e.append(f"{b} view order")
            if r["has_llm"] != bool(bg) or any(x["model"] != "llama1b" or x["infps"] != 2 for x in bg):
                e.append(f"{b} background entry")
            sigs.add(json.dumps([pl, [x["infps"] for x in vis]], sort_keys=True))
            sig = (tuple(x["model"] for x in vis) + tuple(x["model"] for x in bg), tuple(x["infps"] for x in vis))
            if sig in cond_sig:
                e.append(f"{b} equals a condition (model set, rate vector)")
        if len(sigs) != 1:
            e.append("blocks differ")
        if r["durations"] != LEN[r["length_s"]] or r["stop_after"] != "cand_1" or r["mode"] != 1 or r["triggers"]:
            e.append("run args")
        want_buf = cbuf[r["workload"]] if r["workload"].startswith("E_") else 12
        if r["buffer"] != want_buf:
            e.append(f"buffer {r['buffer']} != {want_buf}")
        if r["background"] != r["has_llm"]:
            e.append("background flag")
        if not r["schedule"].split("/")[-2].endswith(f"{r['length_s']:03d}"):
            e.append("schedule dir vs length")
        other = r["schedule"].replace("schedules_100", "schedules_TMP").replace("schedules_060", "schedules_100") \
            .replace("schedules_TMP", "schedules_060")
        a = open(os.path.join(PROJECT, r["schedule"])).read().splitlines()
        b_ = open(os.path.join(PROJECT, other)).read().splitlines()
        diff = [i for i, (x, y) in enumerate(zip(a, b_)) if x != y]
        if len(a) != len(b_) or len(diff) != 1 or not a[diff[0]].startswith("# run length"):
            e.append("100/060 schedules differ beyond the run-length line")
        if e:
            errs.append(f"{r['run_id']}: {e}")
        n_checked += 1
    res = {"runs_checked": n_checked, "groups": len(d["groups"]), "errors": errs}
    json.dump(res, open(os.path.join(HERE, "design", "check_design.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"runs_checked": n_checked, "groups": len(d["groups"]), "n_errors": len(errs),
                      "first_errors": errs[:5]}, ensure_ascii=False))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
