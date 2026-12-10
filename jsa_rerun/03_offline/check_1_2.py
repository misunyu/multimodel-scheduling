"""1-2 rankings of the runs to be reused (Q1.5, Q1.1, C3) recomputed with gkf_* at the
scenario's failure-phase rate. Uses 01_rankings_gkf/regen_rankings_gkf.run_one (same
predictions.csv write guard). Outputs only under jsa_rerun/03_offline/."""
import glob, hashlib, json, os, re, sys, yaml
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "01_rankings_gkf"))
import common
import regen_rankings_gkf as rg   # installs the predictions.csv to_csv guard on import

P = common.PROJECT
OUTD = os.path.join(HERE, "rankings_1_2")
os.makedirs(OUTD, exist_ok=True)

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def pl_of(entry):
    return {v["model"]: v["device"] for v in entry["placement"].values()}

def snap_pl(d, combo):
    cfg = yaml.safe_load(open(os.path.join(d, "schedule_snapshot.yaml")))
    c = cfg.get(combo) or {}
    return {e["model"]: e["execution"] for e in c.values() if isinstance(e, dict)}, \
           {e["model"]: e.get("infps") for e in c.values() if isinstance(e, dict)}

h0 = sha(os.path.join(P, "predictions.csv"))
groups = {   # family -> (run glob, ranking scenario, platform)
    "q15gpu": ("*_q15gpu_*_b*_r*", "Q1_3_persist_v3", "cpu-gpu"),
    "q15npu": ("*_q15npu_*_b*_r*", "Q1_3_persist_v3", "cpu-npu"),
    "q11gpu": ("*_q11gpu_*_r*", "Q1_3_persist_v3", "cpu-gpu"),
    "q11npu": ("*_q11npu_*_r*", "Q1_3_persist_v3", "cpu-npu"),
}
for plat, pre in (("gpu", "cpu-gpu"), ("npu", "cpu-npu")):
    for frac in ("070", "090", "095"):
        groups[f"c3{plat}_{frac}"] = (f"*_c3{plat}_{frac}_r*", "Q1_3_persist_v3", pre)
    groups[f"c3mustar_{plat}"] = (f"*_c3mustar_{plat}_r*", "Q1_3_persist_v3", pre)
    groups[f"c3mudrain_{plat}"] = (f"*_c3mudrain_{plat}_r*", "Q1_3_persist_v3", pre)

OUT = {}
for fam, (g, scen, plat) in groups.items():
    ds = sorted(glob.glob(os.path.join(common.RUNS, g)))
    ds = [d for d in ds if "probe" not in os.path.basename(d)]
    no_manifest = [os.path.basename(d) for d in ds if not os.path.isfile(os.path.join(d, "run_manifest.json"))]
    invalid = [os.path.basename(d) for d in ds if os.path.isfile(os.path.join(d, "INVALID.md"))]
    ds = [d for d in ds if os.path.basename(d) not in no_manifest]
    if not ds:
        OUT[fam] = {"runs": 0}
        continue
    applied = set(); burst_rates = set(); cand1 = set(); rk = set(); dates = set()
    for d in ds:
        m = common.manifest(d)
        applied.add(tuple(m["transitions"].get("applied_sequence") or []))
        rk.add(m.get("ranking_file"))
        dates.add(os.path.basename(d)[:8])
        pb, rb = snap_pl(d, "combination_burst")
        burst_rates.add(json.dumps(rb, sort_keys=True))
        if "cand_1" in (m["transitions"].get("applied_sequence") or []):
            c1, _ = snap_pl(d, "cand_1")
            cand1.add(json.dumps(c1, sort_keys=True))
    ent = {"runs": len(ds), "excluded_no_manifest": no_manifest, "invalid_md": invalid, "dates": sorted(dates), "ranking_file": sorted(x for x in rk if x),
           "applied_sequences": sorted(list(a) for a in applied),
           "burst_rates": [json.loads(x) for x in burst_rates],
           "applied_cand_1_placement": [json.loads(x) for x in cand1]}
    if not cand1:
        ent["verdict"] = "ranking 미사용"
        ent["why"] = "어떤 run도 cand_* 를 적용하지 않았다 (applied_sequence)"
    else:
        if len(burst_rates) != 1:
            ent["verdict"] = "확인 못 함"; ent["why"] = "burst rate가 run마다 다르다"
        else:
            rates = json.loads(next(iter(burst_rates)))
            out = {}
            for kind in ("gkf", "deploy"):
                art = rg.run_one(scen, plat, kind, f"B_{fam}", 1.0, rates)
                name = f"ranking_{scen}_{plat}__{kind}_B_{fam}_b1.0.json"
                json.dump(art, open(os.path.join(OUTD, name), "w"), indent=2)
                out[kind] = {"file": name, "top1": pl_of(art["ranking"][0]),
                             "top5": [pl_of(e) for e in art["ranking"][:5]]}
            used = json.load(open(os.path.join(P, ent["ranking_file"][0])))
            ent["used_ranking_top1"] = pl_of(used["ranking"][0])
            ent["gkf_rate"] = rates
            ent["gkf_top1"] = out["gkf"]["top1"]
            ent["gkf_top5"] = out["gkf"]["top5"]
            ent["deploy_top1_at_rate"] = out["deploy"]["top1"]
            ent["verdict"] = "1위 동일" if out["gkf"]["top1"] == ent["used_ranking_top1"] else "1위 변경"
            ent["applied_equals_gkf_top1"] = [json.loads(x) == out["gkf"]["top1"] for x in cand1]
    OUT[fam] = ent
    print(fam, ent.get("verdict"), ent.get("runs"), ent.get("gkf_rate"), ent.get("gkf_top1"))
h1 = sha(os.path.join(P, "predictions.csv"))
OUT["_predictions_csv_unchanged"] = h0 == h1
json.dump(OUT, open(os.path.join(HERE, "check_1_2.json"), "w"), indent=1)
print("predictions.csv unchanged:", h0 == h1)
