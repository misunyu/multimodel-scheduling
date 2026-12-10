#!/usr/bin/env python3
"""N4 label table (instruction v5 8절) -> tables/labels.csv, tables/anchors.csv,
tables/labels_full.json. Written before N3 finished.

One row per collection run_id of design/design_v2.json (anchors go to anchors.csv). A run_id
without a valid attempt (배치 불가, 미완료) keeps its row with empty labels. Labels from
labels_v2.compute() with design_v2 window (o, E of the run length).

anchor_flag: per platform, an anchor whose y1 is more than 5 % off the base (collect_n3
rule S5) is 이탈; every collection run between the anchor before it and the anchor after it
(in list order) gets anchor_flag = 1. gap_with_done from the state line of the valid attempt.
"""
import csv, json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import labels_v2 as LB

COLS = ["run_id", "platform", "workload", "family", "f", "placement_code", "accel_set", "has_llm", "rate",
        "buffer", "completion", "attempts", "win_start", "win_end", "W", "n_rows_window", "last_row_to_planned_end_s",
        "y1", "y1_state", "y2_cfg", "y2_cfg_state", "y2_arr", "y2_arr_state", "y3", "y3_valid", "y3_measured",
        "llm_done_tps", "llm_calls", "decode_tps_n", "llm_device", "slo_verdict", "why", "stop_confirmed",
        "lossless", "lossless_window", "load_short", "arr_ratio_min", "n_done_gt_arrived", "gap_with_done",
        "anchor_flag", "slo_equals_deadline", "views_json"]


def main():
    d2 = json.load(open(os.path.join(HERE, "design", "design_v2.json")))
    w = d2["window"]
    state = [json.loads(l) for l in open(os.path.join(HERE, "runs", "collect_state.jsonl")) if '"run_id"' in l]
    att = {}
    for x in state:
        att.setdefault(x["run_id"], []).append(x)
    out, anchors, full = [], [], {}
    for r in d2["collection"]:
        h = att.get(r["run_id"], [])
        status = next((x["run_status"] for x in h if x.get("run_status")), "미실행")
        row = {"run_id": r["run_id"], "platform": r["platform"], "workload": r["workload"],
               "family": r.get("family"), "f": r["f"], "placement_code": r["placement_code"],
               "accel_set": ",".join(sorted(m for m, dv in r["placement"].items() if dv != "cpu")),
               "has_llm": r["has_llm"], "rate": r["rate"], "buffer": r["buffer"], "completion": status,
               "attempts": len(h)}
        if status == "완료":
            v = next(x for x in h if x.get("run_status") == "완료")
            E = w["E_100"] if r["length_s"] == 100 else w["E_60"]
            lab = LB.compute(os.path.join(PROJECT, v["run_dir"]), r, w["o"], E)
            # last row -> planned end
            import export_phase_times as ept
            rows = ept.load_metrics(os.path.join(PROJECT, v["run_dir"]))
            pe = v.get("planned_end_epoch")
            lab["last_row_to_planned_end_s"] = (pe - float(rows[-1]["epoch_s"])) if (rows and pe) else None
            full[r["run_id"]] = lab
            row.update({k: lab.get(k) for k in ("win_start", "win_end", "W", "n_rows_window", "last_row_to_planned_end_s",
                                                "y1", "y1_state", "y2_cfg", "y2_cfg_state", "y2_arr", "y2_arr_state", "y3",
                                                "y3_valid", "y3_measured", "llm_done_tps", "llm_calls", "decode_tps_n",
                                                "llm_device", "lossless_window", "load_short", "arr_ratio_min",
                                                "n_done_gt_arrived", "slo_equals_deadline")})
            row.update({"slo_verdict": lab["slo"]["verdict"], "why": lab["slo"].get("why"),
                        "stop_confirmed": lab["slo"].get("stop_confirmed"), "lossless": lab["slo"].get("lossless"),
                        "gap_with_done": v.get("gap_with_done"),
                        "views_json": json.dumps({k: {kk: vv.get(kk) for kk in
                                                      ("b_start", "b_end", "arr_window", "arr_judge", "queue_start",
                                                       "queue_end", "done_inc", "late_inc", "arrived_inc", "arr_ratio",
                                                       "slo_ms_v", "deadline_ms_late", "state_done", "state_arr")}
                                                  for k, vv in lab["views"].items()}, ensure_ascii=False)})
        (anchors if r["kind"] == "anchor" else out).append(dict(row, order=r["order"], anchor_base=r.get("anchor_base")))
    # anchor flags
    for pl in ("npu", "gpu"):
        A = [a for a in anchors if a["platform"] == pl]
        b = (d2.get("anchor_base") or {}).get(pl, {}).get("value")
        if b is None:
            ys = [a["y1"] for a in A if a.get("anchor_base") and a.get("y1") is not None]
            b = st.median(ys) if len(ys) == 3 else None
        for a in A:
            a["base"] = b
            a["deviation"] = (abs(a["y1"] - b) / b > 0.05) if (b and a.get("y1") is not None and not a.get("anchor_base")) else None
        judged = [a for a in A if not a.get("anchor_base")]
        for i, a in enumerate(judged):
            if a["deviation"]:
                lo = judged[i - 1]["order"] if i > 0 else -1
                hi = judged[i + 1]["order"] if i + 1 < len(judged) else 10 ** 9
                for row in out:
                    if row["platform"] == pl and lo < row["order"] < hi:
                        row["anchor_flag"] = 1
    for row in out:
        row.setdefault("anchor_flag", 0)
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    with open(os.path.join(HERE, "tables", "labels.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLS + ["order"], extrasaction="ignore")
        wr.writeheader()
        for row in out:
            wr.writerow(row)
    with open(os.path.join(HERE, "tables", "anchors.csv"), "w", newline="") as f:
        cols = ["run_id", "platform", "order", "anchor_base", "completion", "y1", "y2_cfg", "y2_arr", "y3", "base",
                "deviation", "slo_verdict"]
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for a in anchors:
            wr.writerow(a)
    json.dump(full, open(os.path.join(HERE, "tables", "labels_full.json"), "w"), default=str)
    print(json.dumps({"rows": len(out), "anchors": len(anchors),
                      "completion": {s: sum(1 for x in out if x["completion"] == s) for s in
                                     {x["completion"] for x in out}}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
