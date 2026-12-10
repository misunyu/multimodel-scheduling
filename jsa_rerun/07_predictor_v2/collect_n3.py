#!/usr/bin/env python3
"""N3 recollection driver (instruction v5 7절). Written before the pilot finished.

Runs design/design_v2.json["collection"] in order through run_collect_v2.run_list (tag
jsa2, out runs/runs/, state runs/collect_state.jsonl; resume skips finished run_ids).
Per finished run the hook adds: SLO verdict + stop confirmation, label states, y1 (o and E
of design_v2.json["window"] for the run's length), so the state line carries 7절's fields.

Stop rules (checked after every attempt):
  S1 the first run (in list order) of each kind ("수집 (LLM 있음)", "수집 (LLM 없음)",
     "anchor"): its first attempt is 계측 실패.
  S2 model load failure on 5 consecutive attempts that span 5 different run_ids.
  S3 미완료 run_ids >= 4 % of the list's run_ids (배치 불가 not counted).
  S4 after >= 100 finished runs: runs with a 측정 부족 label (y1, y2_cfg or y2_arr) >= 5 %
     of finished runs.
  S5 two consecutive anchors of one platform are 이탈: |y1 - base| / base > 0.05, base =
     design_v2.json["anchor_base"][platform]["value"] when given (pilot anchors with the same
     set, f, placement and length), else the median of the block's first three anchors
     (design_v2 then puts three base anchors at the block start; they are not judged).
A single 이탈 is only marked; anchor_flag is set in N4 on the runs between the anchors
around it.
"""
import json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import labels_v2 as LB
import run_collect_v2 as RC

D2 = json.load(open(os.path.join(HERE, "design", "design_v2.json")))
RUNS = D2["collection"]
N_IDS = len(RUNS)
FIRST_OF_KIND = {}
for _r in RUNS:
    FIRST_OF_KIND.setdefault(_r["kind"], _r["run_id"])


def window(r):
    w = D2["window"]
    return w["o"], (w["E_100"] if r["length_s"] == 100 else w["E_60"])


def hook(r, rd):
    o, E = window(r)
    lab = LB.compute(rd, r, o, E)
    return {"slo_verdict": lab["slo"]["verdict"], "stop_confirmed": lab["slo"].get("stop_confirmed"),
            "lossless": lab["slo"].get("lossless"),
            "label_state": {"y1": lab["y1_state"], "y2_cfg": lab["y2_cfg_state"], "y2_arr": lab["y2_arr_state"]},
            "y1": lab["y1"], "y3_valid": lab["y3_valid"], "llm_calls": lab["llm_calls"],
            "load_short": lab["load_short"]}


def anchor_base(pl, state):
    b = (D2.get("anchor_base") or {}).get(pl) or {}
    if b.get("value") is not None:
        return b["value"]
    base_ids = [r["run_id"] for r in RUNS if r["platform"] == pl and r.get("anchor_base")]
    ys = [x["y1"] for x in state if x.get("run_id") in base_ids and x.get("run_status") == "완료"]
    return st.median(ys) if len(ys) == 3 else None


def after(r, line, state):
    lines = [x for x in state if "run_id" in x]
    # S1
    if line["run_id"] == FIRST_OF_KIND.get(r["kind"]) and line["attempt"] == 1 and line["verdict"] == "계측 실패":
        return f"S1 first run of kind {r['kind']} first attempt 계측 실패"
    # S2
    streak = []
    for x in reversed(lines):
        if not x.get("load_failed"):
            break
        streak.append(x["run_id"])
    if len(streak) >= 5 and len(set(streak[:5])) == 5:
        return f"S2 load failure on 5 consecutive attempts over run_ids {streak[:5]}"
    # S3
    inc = {x["run_id"] for x in lines if x.get("run_status") == "미완료"}
    if len(inc) >= 0.04 * N_IDS:
        return f"S3 미완료 {len(inc)} >= 4 % of {N_IDS}"
    # S4
    fin = [x for x in lines if x.get("run_status") == "완료"]
    short = [x for x in fin if "측정 부족" in (x.get("label_state") or {}).values()]
    if len(fin) >= 100 and len(short) >= 0.05 * len(fin):
        return f"S4 측정 부족 {len(short)} >= 5 % of {len(fin)}"
    # S5
    if r["kind"] == "anchor" and line.get("run_status") == "완료" and not r.get("anchor_base"):
        base = anchor_base(r["platform"], lines)
        ids = [q["run_id"] for q in RUNS if q["platform"] == r["platform"] and q["kind"] == "anchor"
               and not q.get("anchor_base")]
        done = [x for x in lines if x.get("run_id") in ids and x.get("run_status") == "완료"]
        if base:
            flags = [abs(x["y1"] - base) / base > 0.05 if x.get("y1") is not None else True for x in done]
            line["anchor_deviation"] = flags[-1] if flags else None
            if len(flags) >= 2 and flags[-1] and flags[-2]:
                return f"S5 two consecutive anchors 이탈 ({r['platform']}, base {base})"
    return None


def main():
    return RC.run_list("collection", RUNS, None, hook=hook, after=after)


if __name__ == "__main__":
    sys.exit(main())
