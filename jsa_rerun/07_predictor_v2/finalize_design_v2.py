#!/usr/bin/env python3
"""design.json + pilot rules -> design/design_v2.json (instruction v5 5절 8, 6절 rules).
Written before the pilot finished; it applies only the 6절 rules, read from
pilot/pilot_analysis.json:
  * window: o (R4), E_100 and E_60 (R3);
  * run length: 60 s iff pilot_analysis["sixty"]["use_60"], else 100 s, for every run;
  * rate levels (R1): f = 0.25 미달 -> its N-group runs are dropped; f = 1.0 미달 needs the
    extra f = 0.75 pilot runs first (this script refuses until they exist);
  * anchors are re-inserted with the design_n1 rule (block start, every 25 collection runs,
    block end) over the remaining collection runs, whose relative order is kept;
  * anchor base (7절): the pilot anchors match (N01, f = 1.0, all-accelerator, 100 s) only
    when the length stays 100 s and f = 1.0 stays -> base = median y1 of the three pilot
    anchors of the platform (labels with the final o, E_100); otherwise three base anchors
    are put at each block start (anchor_base = true) and the base is their median;
  * sample groups that lost their level are listed as dropped (not replaced).
Every change is listed in design_v2.json["changes"].
"""
import copy, json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import labels_v2 as LB
from design_n1 import ANCHOR_EVERY, PLATFORMS


def main():
    d = json.load(open(os.path.join(HERE, "design", "design.json")))
    pa = json.load(open(os.path.join(HERE, "pilot", "pilot_analysis.json")))
    if not pa["all_pass"]:
        raise SystemExit("pilot did not pass: no design_v2")
    under = [float(f) for f in pa["R1"]["미달"]]
    if 1.0 in under:
        raise SystemExit("f = 1.0 미달: run the f = 0.75 pilot runs first (6절 R1)")
    length = 60 if pa["sixty"]["use_60"] else 100
    o, E100, E60 = pa["R4"]["o"], pa["R3"]["E_100"], pa["R3"]["E_60"]
    changes = [f"window o = {o}, E_100 = {E100}, E_60 = {E60}", f"run length {length} s"]
    drop_f = [0.25] if 0.25 in under else []
    if drop_f:
        changes.append("f = 0.25 미달: N-group f = 0.25 runs dropped")
    coll = [copy.deepcopy(r) for r in d["collection"] if r["kind"] != "anchor"
            and not (r["family"] == "N" and r["f"] in drop_f)]
    for r in coll:
        if length == 60:
            r["length_s"] = 60
            r["durations"] = ["combination_stable=15", "combination_burst=10", "cand_1=35"]
            r["schedule"] = r["schedule"].replace("schedules_100", "schedules_060")
    anc_tpl = next(r for r in d["collection"] if r["kind"] == "anchor")
    same_anchor = (length == 100)
    base = {}
    if same_anchor:
        runs = {r["run_id"]: r for r in d["pilot"]}
        state = [json.loads(l) for l in open(os.path.join(HERE, "pilot", "pilot_state.jsonl")) if '"run_id"' in l]
        for pl in PLATFORMS:
            ys = []
            for x in state:
                r = runs.get(x["run_id"])
                if r and r["kind"] == "anchor" and r["platform"] == pl and x.get("run_status") == "완료":
                    ys.append(LB.compute(os.path.join(PROJECT, x["run_dir"]), r, o, E100)["y1"])
            base[pl] = {"value": st.median(ys), "from": "pilot anchors (3)", "y1": ys}
    else:
        changes.append("anchor base: three base anchors at each block start (pilot anchors differ in length)")
    order = []
    for pl in PLATFORMS:
        rs = [r for r in coll if r["platform"] == pl]
        k = 0
        g = {"vision": anc_tpl["vision"], "ws": anc_tpl["ws"]}

        def anchor(is_base=False):
            nonlocal k
            k += 1
            a = copy.deepcopy(next(r for r in d["collection"] if r["kind"] == "anchor" and r["platform"] == pl))
            a.update({"run_id": f"jsa2_{pl}_anchor{'base' if is_base else ''}_{k}",
                      "tag": f"jsa2{pl}anchor{'base' if is_base else ''}{k}", "anchor_k": k, "anchor_base": is_base})
            if length == 60:
                a["length_s"] = 60
                a["durations"] = ["combination_stable=15", "combination_burst=10", "cand_1=35"]
                a["schedule"] = a["schedule"].replace("schedules_100", "schedules_060")
            return a
        if not same_anchor:
            for _ in range(3):
                order.append(anchor(True))
            base[pl] = {"value": None, "from": "median of the three base anchors at the block start"}
        order.append(anchor())
        for i, r in enumerate(rs, 1):
            order.append(r)
            if i % ANCHOR_EVERY == 0:
                order.append(anchor())
        if order[-1]["kind"] != "anchor":
            order.append(anchor())
    for i, r in enumerate(order):
        r["order"] = i
    sample = {}
    dropped_sample = []
    for pl, gl in d["sample_groups"].items():
        keep = [g for g in gl if not (g.split("|")[1].startswith("N") and float(g.split("|")[2]) in drop_f)]
        dropped_sample += [g for g in gl if g not in keep]
        sample[pl] = keep
    if dropped_sample:
        changes.append(f"sample groups dropped with their level: {dropped_sample}")
    d2 = {k: v for k, v in d.items() if k not in ("collection", "pilot")}
    d2.update({"from": "design.json + pilot/pilot_analysis.json (6절 rules)", "changes": changes,
               "window": {"o": o, "E_100": E100, "E_60": E60}, "length_s": length, "dropped_levels": drop_f,
               "anchor_base": base, "sample_groups": sample, "sample_groups_dropped": dropped_sample,
               "collection": order,
               "counts_v2": {"collection_runs": sum(1 for r in order if r["kind"] != "anchor"),
                             "anchor_runs": sum(1 for r in order if r["kind"] == "anchor"),
                             "llm_runs": sum(1 for r in order if r["has_llm"])}})
    json.dump(d2, open(os.path.join(HERE, "design", "design_v2.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"changes": changes, "counts_v2": d2["counts_v2"], "anchor_base": base}, ensure_ascii=False,
                     indent=1))


if __name__ == "__main__":
    main()
