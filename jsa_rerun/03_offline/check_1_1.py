"""1-1 condition duplicates: schedule body diff, run-setting diff, gkf_B top-5 diff."""
import collections, difflib, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

P = common.PROJECT
OUT = {}

def body(p):
    return [l for l in open(p).read().splitlines() if not l.startswith("#")]

pairs = [("q4b_control_cpu-gpu", "q13_persistence_gpu_cpu-gpu"),
         ("q4b_control_cpu-gpu_failure_only", "q13_persistence_gpu_cpu-gpu_failure_only"),
         ("q4b_control_cpu-gpu_reapply_top1", "q13_persistence_gpu_cpu-gpu_reapply_top1"),
         ("q6_ablation_cpu-gpu", "q3_misprediction_cpu-gpu"),
         ("q6_ablation_cpu-gpu_failure_only", "q3_misprediction_cpu-gpu_failure_only"),
         ("q6_ablation_cpu-gpu_reapply_top1", "q3_misprediction_cpu-gpu_reapply_top1")]
OUT["schedule_body"] = []
for a, b in pairs:
    pa, pb = (os.path.join(P, "schedules", x + ".yaml") for x in (a, b))
    if not (os.path.isfile(pa) and os.path.isfile(pb)):
        OUT["schedule_body"].append({"a": a, "b": b, "result": "file missing"})
        continue
    d = list(difflib.unified_diff(body(pa), body(pb), lineterm=""))
    OUT["schedule_body"].append({"a": a, "b": b, "body_identical": not d, "diff": d[:40]})

# snapshot == schedule_source file (body) for every 7/29 run
snap_mismatch = []
for r in common.main_runs():
    m = common.manifest(r["dir"])
    src = os.path.join(P, m["schedule_source"])
    if body(src) != body(os.path.join(r["dir"], "schedule_snapshot.yaml")):
        snap_mismatch.append(r["name"])
OUT["snapshot_body_mismatch"] = snap_mismatch

# run settings per (tag, method), excluding schedule/ranking
keys = ["adaptive_mode", "combo_durations", "combo_triggers", "stop_after", "select_combo",
        "background_enabled", "env_knobs", "lambda_header", "active_background_header"]
sett = collections.defaultdict(set)
for r in common.main_runs():
    m = common.manifest(r["dir"])
    sett[(r["tag"], r["method"])].add(json.dumps({k: m.get(k) for k in keys}, sort_keys=True))
OUT["settings_unique_per_cell"] = {f"{t}/{me}": len(v) for (t, me), v in sett.items()}
cmp = []
for ta, tb in [("q4b", "q13gpuV2"), ("q6", "q3")]:
    for me in common.METHODS:
        if (ta, me) in sett and (tb, me) in sett:
            cmp.append({"a": f"{ta}/{me}", "b": f"{tb}/{me}",
                        "settings_identical": sett[(ta, me)] == sett[(tb, me)],
                        "a_settings": sorted(sett[(ta, me)]), "b_settings": sorted(sett[(tb, me)])})
OUT["settings_compare"] = cmp

# new rankings (gkf_* + condition B, beta 1.0): Q4b vs Q1_3_persist GPU
rk = os.path.join(P, "jsa_rerun", "01_rankings_gkf", "out")
def top(name, n=None):
    a = json.load(open(os.path.join(rk, name)))
    R = a["ranking"] if n is None else a["ranking"][:n]
    return [tuple(sorted((v["model"], v["device"]) for v in e["placement"].values())) for e in R]
OUT["gkfB_top5_q4b_vs_q13gpu_identical"] = (
    top("ranking_Q4b_control_v3_cpu-gpu__gkf_B_b1.0.json", 5)
    == top("ranking_Q1_3_persist_v3_cpu-gpu__gkf_B_b1.0.json", 5))
OUT["gkfB_full_q4b_vs_q13gpu_identical"] = (
    top("ranking_Q4b_control_v3_cpu-gpu__gkf_B_b1.0.json")
    == top("ranking_Q1_3_persist_v3_cpu-gpu__gkf_B_b1.0.json"))
OUT["gkfB_top5"] = {n: top(f"ranking_{n}__gkf_B_b1.0.json", 5)
                    for n in ["Q4b_control_v3_cpu-gpu", "Q1_3_persist_v3_cpu-gpu"]}
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_1_1.json"), "w"),
          indent=1)
for k, v in OUT.items():
    if k in ("settings_compare",):
        for c in v:
            print(c["a"], c["b"], c["settings_identical"])
            if not c["settings_identical"]:
                print("   A", c["a_settings"]); print("   B", c["b_settings"])
    else:
        print(k, json.dumps(v)[:600])
