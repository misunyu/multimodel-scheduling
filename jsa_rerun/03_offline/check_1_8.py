"""1-8 generator failure placement and the 7/29 stable/burst placements."""
import json, os, sys, yaml, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
P = common.PROJECT
spec = importlib.util.spec_from_file_location("gs", os.path.join(P, "scripts", "generate_schedules.py"))
gs = importlib.util.module_from_spec(spec); spec.loader.exec_module(gs)   # import only, main() not run

def placement(cfg, combo):
    c = cfg.get(combo) or {}
    return {e["model"]: e["execution"] for e in c.values() if isinstance(e, dict)}

def rates(cfg, combo):
    c = cfg.get(combo) or {}
    return {e["model"]: e.get("infps") for e in c.values() if isinstance(e, dict)}

OUT = {"failure_mode": {sc: gs.FAILURE.get(sc, "top1") for sc in gs.SCENARIOS},
       "n_cand": gs.N_CAND, "schedules_0729": {}}
seen = {}
for r in common.main_runs():
    m = common.manifest(r["dir"])
    seen.setdefault(m["schedule_source"], r["dir"])
for src, d in sorted(seen.items()):
    cfg = yaml.safe_load(open(os.path.join(d, "schedule_snapshot.yaml")))
    ent = {"combos": list(cfg)}
    for c in ("combination_stable", "combination_burst"):
        if c in cfg:
            ent[c] = {"placement": placement(cfg, c), "infps": rates(cfg, c)}
    ent["cands"] = {c: placement(cfg, c) for c in cfg if c.startswith("cand_")}
    if "combination_burst" in cfg and "cand_1" in cfg:
        ent["cand_1_equals_burst"] = placement(cfg, "cand_1") == placement(cfg, "combination_burst")
    OUT["schedules_0729"][src] = ent
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_1_8.json"), "w"), indent=1)
print(json.dumps(OUT["failure_mode"]))
for s, e in OUT["schedules_0729"].items():
    print(s, "| stable", e.get("combination_stable", {}).get("placement"), "| burst",
          e.get("combination_burst", {}).get("placement"), e.get("combination_burst", {}).get("infps"),
          "| c1=burst", e.get("cand_1_equals_burst"))
