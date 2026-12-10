#!/usr/bin/env python3
"""JSA rerun 2.0 (7/29 reproduction) and 2.4 (deploy vs gkf comparison).

Reads: rankings/*.json, jsa_rerun/01_rankings_gkf/out/*.json, runs/*/{run_manifest.json,
schedule_snapshot.yaml, executor.log, metrics.csv}. Writes only into this directory:
reproduce_0729.json, comparison.json (the .md reports are written by hand from these).
"""
import csv, datetime, glob, json, os, re, sys
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
FSRR = HERE.parents[1]
OUT = HERE / "out"
TS = "%Y-%m-%d %H:%M:%S"
WINDOW_S = 94.0   # same fixed window as scripts/aggregate_v33_campaign.py
EPS = 1.0

# ranking scenario/platform -> 7/29 main-rerun tag prefixes (docs/main_rerun_report.md;
# scripts/aggregate_v33_campaign.py SCENARIOS)
MAIN = {
    ("Q3Q6_paper_v3", "cpu-gpu"): ["q3", "q6"],
    ("Q5_paper_v3", "cpu-npu"): ["q5"],
    ("Q4_heavy4", "cpu-gpu"): ["q4"],
    ("Q4b_control_v3", "cpu-gpu"): ["q4b"],
    ("Q1_3_persist_v3", "cpu-gpu"): ["q13gpuV2"],
    ("Q1_3_persist_v3", "cpu-npu"): ["q13npuV2"],
}
ALL_RANKED = [
    ("Q3Q6_paper_v3", "cpu-gpu"), ("Q5_paper_v3", "cpu-npu"), ("Q1_3_steady", "cpu-gpu"),
    ("Q1_3_steady", "cpu-npu"), ("Q2_4b_load", "cpu-gpu"), ("Q2_4b_load", "cpu-npu"),
    ("Q3_mispred_1gen", "cpu-gpu"), ("Q3_mispred_2gen", "cpu-gpu"), ("Q5_npu_1gen", "cpu-npu"),
    ("Q6_ablation_1gen", "cpu-gpu"), ("Q4_heavy4", "cpu-gpu"), ("Q4b_control_v3", "cpu-gpu"),
    ("Q1_3_persist_v3", "cpu-gpu"), ("Q1_3_persist_v3", "cpu-npu"),
]


def norm_dev(d):
    return str(d).lower()


def pkey_from_ranking(entry):
    return tuple(sorted((v["model"], norm_dev(v["device"])) for v in entry["placement"].values()))


def pkey_from_combo(blob):
    return tuple(sorted((v["model"], norm_dev(v["execution"])) for v in blob.values()
                        if isinstance(v, dict) and "model" in v))


def pstr(pk, ws_order):
    d = dict(pk)
    return " ".join(f"{m}@{d[m]}" for m in ws_order)


def load_ranking(path):
    a = json.load(open(path))
    return a, [pkey_from_ranking(e) for e in a["ranking"]], [e["pred_score"] for e in a["ranking"]]


def tag_parts(tag):
    pre, _, meth = tag.partition("_")
    return pre, meth


def runs_for(prefixes):
    out = []
    for d in sorted(glob.glob(str(FSRR / "runs" / "*"))):
        m = os.path.join(d, "run_manifest.json")
        if not os.path.isfile(m):
            continue
        j = json.load(open(m))
        tag = j.get("tag") or ""
        pre, meth = tag_parts(tag)
        if pre in prefixes and not os.path.exists(os.path.join(d, "INVALID.md")):
            out.append((d, j, pre, meth))
    return out


def read_metrics(d):
    rows = []
    p = os.path.join(d, "metrics.csv")
    if not os.path.isfile(p):
        return rows
    for r in csv.DictReader(open(p)):
        try:
            rows.append((datetime.datetime.strptime(r["timestamp"], TS), float(r["v_score"]), r["combination"]))
        except Exception:
            pass
    return rows


def parse_log(d):
    started, events = [], []
    p = os.path.join(d, "executor.log")
    if not os.path.isfile(p):
        return started, events
    for ln in open(p, errors="replace"):
        m = re.search(r"\[Executor\] Starting schedule: (\S+)", ln)
        if m:
            started.append(m.group(1)); continue
        m = re.search(r"QoS-validate combo=(\S+) elapsed=([\d.]+)s V_postswap=([\d.]+)", ln)
        if m:
            events.append({"type": "validate", "combo": m.group(1), "V_postswap": float(m.group(3))}); continue
        m = re.search(r"QoS-triggered advance: combo=(\S+) placement identical", ln)
        if m:
            events.append({"type": "skip_identical", "combo": m.group(1)}); continue
        m = re.search(r"QoS-triggered advance: saturated: .*in combo=(\S+)", ln)
        if m:
            events.append({"type": "reject_saturated", "combo": m.group(1)}); continue
        m = re.search(r"QoS-triggered advance: no-dwell: .*combo=(\S+)", ln)
        if m:
            events.append({"type": "advance_nodwell", "combo": m.group(1).rstrip(";,)")}); continue
        m = re.search(r"QoS-trigger: combo=(\S+) validated", ln)
        if m:
            events.append({"type": "validated", "combo": m.group(1)}); continue
        m = re.search(r"commit-and-stay: committed '(\S+)'", ln)
        if m:
            events.append({"type": "commit", "combo": m.group(1)}); continue
        m = re.search(r"reverted to best placement '(\S+)'", ln)
        if m:
            events.append({"type": "revert_best", "combo": m.group(1)}); continue
    return started, events


def snapshot(d):
    p = os.path.join(d, "schedule_snapshot.yaml")
    return yaml.safe_load(open(p)) if os.path.isfile(p) else None


# ---------------- 2.0 ----------------
def stage1(sc, pl):
    old, op, osc = load_ranking(FSRR / "rankings" / f"ranking_{sc}_{pl}.json")
    new, np_, nsc = load_ranking(OUT / f"ranking_{sc}_{pl}__deploy_A_b1.0.json")
    same_order = op == np_
    max_abs = max(abs(a - b) for a, b in zip(osc, nsc)) if same_order else None
    first_diff = next((i + 1 for i, (a, b) in enumerate(zip(op, np_)) if a != b), None)
    # also compare full per-entry predicted targets
    fields = ("pred_norm_throughput", "pred_deadline_miss_rate", "pred_norm_tokens", "pred_score")
    exact = same_order and all(all(e1[f] == e2[f] for f in fields)
                               for e1, e2 in zip(old["ranking"], new["ranking"]))
    return {"same_order": same_order, "first_diff_rank": first_diff,
            "max_abs_score_diff": max_abs, "all_fields_exact": exact,
            "old_sha_recorded": old["_provenance"]["predictor_source"]["bundle_sha256"],
            "new_sha": new["_provenance"]["predictor_source"]["bundle_sha256"],
            "rates_recorded": old["_provenance"]["workload"]["rates_representative"],
            "alpha_beta_recorded": (old["_provenance"]["targets"]["alpha"], old["_provenance"]["targets"]["beta"])}


def stage2_3(sc, pl, prefixes):
    _, op, _ = load_ranking(FSRR / "rankings" / f"ranking_{sc}_{pl}.json")
    top5 = op[:5]
    res = []
    for d, j, pre, meth in runs_for(prefixes):
        snap = snapshot(d)
        if snap is None:
            res.append({"run": os.path.basename(d), "error": "no schedule_snapshot"}); continue
        keys = list(snap.keys())
        cands = [k for k in keys if k.startswith("cand_")]
        cand_p = [pkey_from_combo(snap[k]) for k in cands]
        src = j.get("schedule_source", "")
        if src.endswith("_failure_only.yaml"):
            s2 = {"kind": "failure_only", "ok": keys == ["combination_burst"]}
        elif src.endswith("_reapply_top1.yaml"):
            s2 = {"kind": "reapply_top1", "ok": cand_p == [top5[0]] * 5}
        else:
            s2 = {"kind": "ranked", "ok": cand_p == top5,
                  "first_mismatch": next((i + 1 for i, (a, b) in enumerate(zip(cand_p, top5)) if a != b), None)}
        if "combination_burst" in snap:
            bp = pkey_from_combo(snap["combination_burst"])
            s2["burst_is_top1"] = bp == top5[0]
            s2["burst_is_allcpu"] = all(dv == "cpu" for _, dv in bp)
        started, ev = parse_log(d)
        prefix_ok = started == keys[:len(started)]
        s3 = {"started": started, "is_prefix_of_snapshot_order": prefix_ok,
              "skipped_identical": [e["combo"] for e in ev if e["type"] == "skip_identical"],
              "commit": next((e["combo"] for e in ev if e["type"] == "commit"), None),
              "revert_best": next((e["combo"] for e in ev if e["type"] == "revert_best"), None),
              "stop_after": j.get("stop_after"),
              "ranking_sha256_manifest": j.get("ranking_sha256")}
        res.append({"run": os.path.basename(d), "method": meth, "prefix": pre,
                    "schedule_source": src, "stage2": s2, "stage3": s3,
                    "repo_commit": (j.get("repo_commit") or "")[:8]})
    return res


# ---------------- measured placements ----------------
def run_signature(snap):
    """(accel, frozenset(models), vision burst rate) of a run's schedule, from cand_1 or burst."""
    blob = snap.get("cand_1") or snap.get("combination_burst")
    if blob is None:
        return None
    models = frozenset(v["model"] for v in blob.values() if isinstance(v, dict) and "model" in v)
    accel = None
    st = snap.get("combination_stable") or blob
    for v in list(st.values()) + list(blob.values()):
        if isinstance(v, dict) and norm_dev(v.get("execution")) in ("gpu", "npu"):
            accel = norm_dev(v["execution"]); break
    rates = sorted({v.get("infps") for v in blob.values()
                    if isinstance(v, dict) and v.get("model") not in ("llama1b", "qwen2_vl")})
    return accel, models, tuple(rates)


def measured_index():
    """placement-key -> list of observations across ALL runs (7/28-7/31) with a snapshot."""
    idx = defaultdict(list)
    for d in sorted(glob.glob(str(FSRR / "runs" / "*"))):
        snap = snapshot(d)
        if not snap:
            continue
        sig = run_signature(snap)
        if not sig:
            continue
        mpath = os.path.join(d, "run_manifest.json")
        j = json.load(open(mpath)) if os.path.isfile(mpath) else {}
        buf = (j.get("env_knobs") or {}).get("FSRR_FRAME_BUFFER")
        invalid = os.path.exists(os.path.join(d, "INVALID.md"))
        tag = j.get("tag") or ""
        _, ev = parse_log(d)
        for e in ev:
            if e["type"] == "validate" and e["combo"] in snap:
                idx[(sig, pkey_from_combo(snap[e["combo"]]))].append({
                    "run": os.path.basename(d), "tag": tag, "buffer": buf, "invalid": invalid,
                    "kind": "validate_V_postswap", "V": e["V_postswap"], "combo": e["combo"]})
        rows = read_metrics(d)
        if rows:
            t0 = rows[0][0]
            win = [r for r in rows if (r[0] - t0).total_seconds() < WINDOW_S]
            last = win[-1]
            if last[2] in snap:
                # time the final label had been in effect inside the window
                since = next((r[0] for r in reversed(win) if r[2] != last[2]), t0)
                idx[(sig, pkey_from_combo(snap[last[2]]))].append({
                    "run": os.path.basename(d), "tag": tag, "buffer": buf, "invalid": invalid,
                    "kind": "held_lastV_94s", "V": round(last[1], 4), "combo": last[2],
                    "held_s": (last[0] - since).total_seconds()})
    return idx


def main():
    repro = {}
    for sc, pl in ALL_RANKED:
        r = {"stage1": stage1(sc, pl)}
        if (sc, pl) in MAIN:
            r["runs"] = stage2_3(sc, pl, MAIN[(sc, pl)])
        else:
            r["runs"] = None
        repro[f"{sc}/{pl}"] = r
    json.dump(repro, open(HERE / "reproduce_0729.json", "w"), indent=2, default=str)

    idx = measured_index()
    comp = {}
    for sc, pl in ALL_RANKED:
        dep = json.load(open(OUT / f"ranking_{sc}_{pl}__deploy_A_b1.0.json"))
        ws_order = dep["_provenance"]["workload"]["working_set"]
        entry = {"working_set": ws_order, "conditions": {}}
        conds = ["A"] + [c for c in ("B", "B_q15") if (OUT / f"ranking_{sc}_{pl}__deploy_{c}_b1.0.json").exists()]
        # 7/29 recovery placements (BoundGuard commits) per rep
        rec = None
        if (sc, pl) in MAIN:
            rec = []
            for d, j, pre, meth in runs_for(MAIN[(sc, pl)]):
                if meth != "BoundGuard":
                    continue
                snap = snapshot(d); _, ev = parse_log(d)
                c = next((e["combo"] for e in ev if e["type"] == "commit"), None)
                rv = next((e["combo"] for e in ev if e["type"] == "revert_best"), None)
                rec.append({"run": os.path.basename(d), "prefix": pre, "commit": c, "revert_best": rv,
                            "placement": pstr(pkey_from_combo(snap[c]), ws_order) if c else None,
                            "pkey": pkey_from_combo(snap[c]) if c else None})
        entry["recovery_0729"] = [{k: v for k, v in x.items() if k != "pkey"} for x in rec] if rec is not None else None
        sig_rate = {"A": None}
        for c in conds:
            for beta in (1.0, 0.5):
                d_, dp, dsc = load_ranking(OUT / f"ranking_{sc}_{pl}__deploy_{c}_b{beta}.json")
                g_, gp, gsc = load_ranking(OUT / f"ranking_{sc}_{pl}__gkf_{c}_b{beta}.json")
                dt, gt = dp[:5], gp[:5]
                change = "동일" if dt == gt else ("같은 5개의 순서 변경" if set(dt) == set(gt) else "구성원 변경")
                rec_col = None
                if rec is not None:
                    pk = {x["pkey"] for x in rec if x["pkey"]}
                    if not pk:
                        rec_col = "과거 복구 없음"
                    else:
                        rec_col = "; ".join(f"{pstr(p, ws_order)}: {dp.index(p)+1} → {gp.index(p)+1}" for p in sorted(pk))
                rates_used = g_["_jsa_rerun"]["rates_used"]
                vis_rates = tuple(sorted({v for m, v in rates_used.items() if m not in ("llama1b", "qwen2_vl")}))
                models = frozenset(ws_order)
                meas = []
                for p in gt:
                    obs = idx.get(((pl.split("-")[1], models, vis_rates), p), [])
                    meas.append({"placement": pstr(p, ws_order), "gkf_rank": gp.index(p) + 1,
                                 "deploy_rank": dp.index(p) + 1, "gkf_score": gsc[gp.index(p)],
                                 "n_obs": len(obs), "obs": obs})
                entry["conditions"][f"{c}_b{beta}"] = {
                    "rates": rates_used,
                    "deploy_top5": [{"placement": pstr(p, ws_order), "score": s} for p, s in zip(dt, dsc)],
                    "gkf_top5": [{"placement": pstr(p, ws_order), "score": s} for p, s in zip(gt, gsc)],
                    "top5_change": change, "recovery_rank_change": rec_col,
                    "gkf_top5_measured": meas,
                    "deploy_full_order": [pstr(p, ws_order) for p in dp],
                    "gkf_full_order": [pstr(p, ws_order) for p in gp],
                }
        comp[f"{sc}/{pl}"] = entry
    json.dump(comp, open(HERE / "comparison.json", "w"), indent=2, ensure_ascii=False, default=str)
    for k, v in comp.items():
        for c, x in v["conditions"].items():
            print(f"{k:32s} {c:10s} {x['top5_change']:14s} | {x['recovery_rank_change']}")


if __name__ == "__main__":
    main()
