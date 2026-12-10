#!/usr/bin/env python3
"""N6 confirm runs (instruction v5 10절, criteria v7 9절). Written before any confirm run.

List: confirm/targets.json["placements"] (eval_n5.py; fixed once written). Each placement
is run 4 more times: the design_v2 entry of its base run_id copied with run_id
<base>_r2.._r5 and tag "jsa2c" + <base tag without "jsa2"> + "_r<k>". Structure, length,
schedule, env, completion verdict, attempts: as N3 (run_collect_v2, list "confirm", out
confirm/runs/, state confirm/confirm_state.jsonl).
Order: NPU block then GPU block; inside a block random.Random(20261210).shuffle of the runs.
Anchors (design_n1 rule): block start, after every 25 runs, block end; the N3 anchor entry
(N01, f = 1.0, all-accelerator, 60 s) with run_id jsa2c_<pl>_anchor_<k>. The anchor set, f,
placement and length equal N3's, so the base is N3's (design_v2 anchor base = median of
N3's three base anchors, read from tables/anchors.csv); no new base anchors.
Stop rules: the N3 rules S1-S5 (collect_n3.py) on this list.
usage: confirm_n6.py --plan  (writes confirm/plan.json, prints count and estimate)
       confirm_n6.py --run
"""
import argparse, copy, csv, datetime, json, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
P = lambda *a: os.path.join(HERE, *a)
SEED = 20261210
ANCHOR_EVERY = 25


def build():
    d2 = json.load(open(P("design", "design_v2.json")))
    by_id = {r["run_id"]: r for r in d2["collection"]}
    tg = json.load(open(P("confirm", "targets.json")))
    base = {}
    for a in csv.DictReader(open(P("tables", "anchors.csv"))):
        base[a["platform"]] = float(a["base"])
    plan = []
    for pl in ("npu", "gpu"):
        rs = []
        for p in tg["placements"]:
            b = by_id[p["base_run_id"]]
            if b["platform"] != pl:
                continue
            for k in range(2, 6):
                r = copy.deepcopy(b)
                r.update({"run_id": f"{b['run_id']}_r{k}", "tag": "jsa2c" + b["tag"][len("jsa2"):] + f"_r{k}",
                          "confirm_of": b["run_id"], "confirm_sets": p["sets"], "rep": k})
                rs.append(r)
        random.Random(SEED).shuffle(rs)
        tpl = next(r for r in d2["collection"] if r["kind"] == "anchor" and r["platform"] == pl and not r.get("anchor_base"))
        n = [0]

        def anchor():
            n[0] += 1
            a = copy.deepcopy(tpl)
            a.update({"run_id": f"jsa2c_{pl}_anchor_{n[0]}", "tag": f"jsa2c{pl}anchor{n[0]}", "anchor_base": False})
            return a
        if not rs:
            continue
        plan.append(anchor())
        for i, r in enumerate(rs, 1):
            plan.append(r)
            if i % ANCHOR_EVERY == 0:
                plan.append(anchor())
        if plan[-1]["kind"] != "anchor":
            plan.append(anchor())
    for i, r in enumerate(plan):
        r["order"] = i
    return plan, base


def estimate(plan):
    a = json.load(open(P("pilot", "pilot_analysis.json")))["R7_wall_mean_s"]
    nl = sum(1 for r in plan if r["has_llm"])
    s = (nl * a["60s_llm"] + (len(plan) - nl) * a["60s_nollm"]) * 1.07
    t0 = datetime.datetime.now(datetime.timezone.utc)
    return {"runs": len(plan), "confirm_runs": sum(1 for r in plan if r["kind"] != "anchor"),
            "anchors": sum(1 for r in plan if r["kind"] == "anchor"), "llm": nl,
            "rule": "pilot 60 s mean wall (LLM / no LLM) x 1.07 x runs", "estimate_s": round(s),
            "estimate_h": round(s / 3600, 2), "written_utc": t0.isoformat(timespec="seconds"),
            "expected_end_utc": (t0 + datetime.timedelta(seconds=s)).isoformat(timespec="minutes")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    plan, base = build()
    if a.plan:
        e = estimate(plan)
        json.dump({"base": base, "estimate": e, "runs": plan}, open(P("confirm", "plan.json"), "w"), indent=1,
                  ensure_ascii=False)
        print(json.dumps(e, ensure_ascii=False))
        return 0
    import labels_v2 as LB
    import run_collect_v2 as RC
    d2 = json.load(open(P("design", "design_v2.json")))
    W = d2["window"]
    first = {}
    for r in plan:
        first.setdefault(r["kind"], r["run_id"])
    ids = {r["run_id"] for r in plan}

    def hook(r, rd):
        lab = LB.compute(rd, r, W["o"], W["E_60"])
        return {"slo_verdict": lab["slo"]["verdict"], "stop_confirmed": lab["slo"].get("stop_confirmed"),
                "lossless": lab["slo"].get("lossless"),
                "label_state": {"y1": lab["y1_state"], "y2_cfg": lab["y2_cfg_state"], "y2_arr": lab["y2_arr_state"]},
                "y1": lab["y1"], "y2_arr": lab["y2_arr"], "y3": lab["y3"], "y3_valid": lab["y3_valid"],
                "llm_done_tps": lab["llm_done_tps"], "load_short": lab["load_short"]}

    def after(r, line, state):
        lines = [x for x in state if "run_id" in x]
        if line["run_id"] == first.get(r["kind"]) and line["attempt"] == 1 and line["verdict"] == "계측 실패":
            return f"S1 first run of kind {r['kind']} first attempt 계측 실패"
        streak = []
        for x in reversed(lines):
            if not x.get("load_failed"):
                break
            streak.append(x["run_id"])
        if len(streak) >= 5 and len(set(streak[:5])) == 5:
            return f"S2 load failure on 5 consecutive attempts over run_ids {streak[:5]}"
        inc = {x["run_id"] for x in lines if x.get("run_status") == "미완료"}
        if len(inc) >= 0.04 * len(ids):
            return f"S3 미완료 {len(inc)} >= 4 % of {len(ids)}"
        fin = [x for x in lines if x.get("run_status") == "완료"]
        short = [x for x in fin if "측정 부족" in (x.get("label_state") or {}).values()]
        if len(fin) >= 100 and len(short) >= 0.05 * len(fin):
            return f"S4 측정 부족 {len(short)} >= 5 % of {len(fin)}"
        if r["kind"] == "anchor" and line.get("run_status") == "완료":
            b = base[r["platform"]]
            done = [x for x in lines if x.get("run_id", "").startswith(f"jsa2c_{r['platform']}_anchor_")
                    and x.get("run_status") == "완료"]
            flags = [abs(x["y1"] - b) / b > 0.05 if x.get("y1") is not None else True for x in done]
            if len(flags) >= 2 and flags[-1] and flags[-2]:
                return f"S5 two consecutive anchors 이탈 ({r['platform']}, base {b})"
        return None
    return RC.run_list("confirm", plan, None, hook=hook, after=after)


if __name__ == "__main__":
    sys.exit(main())
