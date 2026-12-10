#!/usr/bin/env python3
"""N6 tables (instruction v5 10절, criteria v7 9.1 / 9.2). Reads only files; no runs.

Inputs: confirm/targets.json (targets, fixed before the runs), tables/labels.csv (first verdict =
N3's single run), confirm/confirm_state.jsonl (new 4 runs), confirm/plan.json (estimate, anchor base).
Counting (criteria 9.1 / 9.2): 만족 only counts as 만족; 정지 확인 counts as not 만족.
9.1 class: 추천 실패 (재확인) = pred rank-1 total 0/5 and alternative total 5/5;
점수 최대화의 한계 (SLO 판정의 재확인) = an S-first placement total 0/5 and alternative 5/5;
확인 불가 = a new run is 판정 불가 (정지 미확인), 배치 불가 or 미완료; else 재확인되지 않음.
9.2 class: 5/5 -> 5회 모두 만족, 0/5 -> 5회 모두 만족이 아님, 1-4 -> 갈림,
rank 1 배치 불가 / 미완료 -> 반복 불가.
Outputs: confirm/table_9_1.csv, confirm/table_9_2.csv, confirm/anchors_n6.csv,
confirm/confirm_tables.json, confirm/confirm_tables.md.
"""
import csv, datetime, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)
SAT = "만족"


def main():
    tg = json.load(open(P("confirm", "targets.json")))
    plan = json.load(open(P("confirm", "plan.json")))
    lab = {r["run_id"]: r for r in csv.DictReader(open(P("tables", "labels.csv")))}
    S = [json.loads(l) for l in open(P("confirm", "confirm_state.jsonl"))]
    att = [x for x in S if "run_id" in x]
    fin = {x["run_id"]: x for x in att if x.get("run_status")}

    def outcome(x):
        if x is None:
            return "없음"
        if x.get("run_status") == "미완료" or x.get("completion") == "미완료":
            return "미완료"
        v = x.get("slo_verdict")
        if v == "판정 불가":
            return "판정 불가 (정지 확인)" if str(x.get("stop_confirmed")) == "True" else "판정 불가 (정지 미확인)"
        return v

    pl_by = {(p["group"], p["placement_code"]): p for p in tg["placements"]}

    def counts(group, code):
        p = pl_by[(group, code)]
        first = outcome(lab.get(p["base_run_id"]))
        new = [outcome(fin.get(r)) for r in p["run_ids"]]
        n4 = sum(1 for o in new if o == SAT)
        return {"group": group, "placement_code": code, "base_run_id": p["base_run_id"], "first": first,
                "new": new, "new_sat_of_4": n4, "total_sat_of_5": n4 + (first == SAT),
                "unconfirmable": any(o in ("판정 불가 (정지 미확인)", "배치 불가", "미완료", "없음") for o in new)}

    # 9.1
    t91, rows91 = [], []
    for g in tg["9.1"]:
        flagged = [(role, code) for role, code in g["flagged"]]
        prs = [dict(counts(g["group"], code), role=role) for role, code in flagged]
        alt = dict(counts(g["group"], g["alternative"]), role="alternative")
        alt["alternative_rank"] = g.get("alternative_rank")
        if any(r["unconfirmable"] for r in prs + [alt]):
            cls = "확인 불가"
        elif any(r["role"] == "pred_rank1" and r["total_sat_of_5"] == 0 for r in prs) and alt["total_sat_of_5"] == 5:
            cls = "추천 실패 (재확인)"
        elif any(r["role"].startswith("S_first") and r["total_sat_of_5"] == 0 for r in prs) and alt["total_sat_of_5"] == 5:
            cls = "점수 최대화의 한계 (SLO 판정의 재확인)"
        else:
            cls = "재확인되지 않음"
        t91.append({"group": g["group"], "scope": g["scope"], "class": cls, "placements": prs + [alt]})
        for r in prs + [alt]:
            rows91.append([g["group"], g["scope"], r["role"], r["placement_code"], r["first"],
                           f"{r['new_sat_of_4']}/4", f"{r['total_sat_of_5']}/5", " ".join(r["new"]), cls])
    G = len(t91)
    F = sum(1 for t in t91 if t["class"] in ("추천 실패 (재확인)", "점수 최대화의 한계 (SLO 판정의 재확인)"))
    scope_count = {}
    for t in t91:
        scope_count[t["scope"]] = scope_count.get(t["scope"], 0) + 1
    with open(P("confirm", "table_9_1.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "scope", "role", "placement_code", "first", "new_sat_of_4", "total_sat_of_5",
                    "new_verdicts", "class"])
        w.writerows(rows91)

    # 9.2
    t92 = []
    for g in tg["9.2"]:
        if not g.get("repeatable", True):
            t92.append({"group": g["group"], "rank1": g["rank1"], "first": g["first_outcome"], "class": "반복 불가"})
            continue
        c = counts(g["group"], g["rank1"])
        n = c["total_sat_of_5"]
        if c["unconfirmable"] and any(o in ("배치 불가", "미완료", "없음") for o in c["new"]):
            cls = "반복 불가"
        else:
            cls = "5회 모두 만족" if n == 5 else "5회 모두 만족이 아님" if n == 0 else "갈림"
        t92.append({"group": g["group"], "rank1": g["rank1"], "first": c["first"], "new": c["new"],
                    "new_sat_of_4": c["new_sat_of_4"], "total_sat_of_5": n, "class": cls,
                    "also_in_9_1": "9.1" in pl_by[(g["group"], g["rank1"])]["sets"]})
    R = sum(1 for t in t92 if t["class"] == "갈림")
    cls92 = {}
    for t in t92:
        cls92[t["class"]] = cls92.get(t["class"], 0) + 1
    with open(P("confirm", "table_9_2.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "rank1", "first", "new_sat_of_4", "total_sat_of_5", "new_verdicts", "class"])
        for t in t92:
            w.writerow([t["group"], t["rank1"], t["first"], f"{t.get('new_sat_of_4', '')}/4",
                        f"{t.get('total_sat_of_5', '')}/5", " ".join(t.get("new", [])), t["class"]])

    # retries, anchors, time
    retries = [{"run_id": x["run_id"], "attempt": x["attempt"], "verdict": x["verdict"],
                "n_exec_start": x.get("n_exec_start"), "v4_reasons": x.get("v4_reasons")}
               for x in att if x["verdict"] != "유효"]
    base = plan["base"]
    anc = []
    for x in att:
        if x.get("kind") == "anchor" and x.get("run_status") == "완료":
            b = base[x["platform"]]
            dev = (x["y1"] - b) / b
            anc.append([x["run_id"], x["platform"], round(x["y1"], 3), b, round(dev, 4), abs(dev) > 0.05])
    with open(P("confirm", "anchors_n6.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "platform", "y1", "base", "deviation", "flag_over_5pct"])
        w.writerows(anc)
    t_start = min(x["started_utc"] for x in att)
    last = max(att, key=lambda x: x["started_utc"])
    t_end = (datetime.datetime.fromisoformat(last["started_utc"]) +
             datetime.timedelta(seconds=last["wall_s"])).isoformat(timespec="seconds")
    elapsed = (datetime.datetime.fromisoformat(t_end) - datetime.datetime.fromisoformat(t_start)).total_seconds()
    e = plan["estimate"]
    timing = {"estimate_h": e["estimate_h"], "expected_end_utc": e["expected_end_utc"], "first_start_utc": t_start,
              "last_end_utc": t_end, "elapsed_h": round(elapsed / 3600, 2)}
    out = {"9.1": {"G": G, "F": F, "scope_count": scope_count, "groups": t91},
           "9.2": {"n_groups": len(t92), "R": R, "class_count": cls92, "groups": t92},
           "runs_done": len(fin), "attempts": len(att), "retries": retries, "anchors": anc, "timing": timing}
    json.dump(out, open(P("confirm", "confirm_tables.json"), "w"), indent=1, ensure_ascii=False)

    md = ["# N6 재확인 run의 표 (평가 기준 v7 9절)", "",
          "두 표를 따로 둔다. 합치지 않는다. 해석은 붙이지 않는다. 첫 판정은 재수집 (N3) 의 1회다.", "",
          "## 9.1 최초 실패 사례", "",
          f"- 대상 group G = {G}. 재확인된 group F = {F}. 범위별 수: "
          + ", ".join(f"{k} {v}" for k, v in scope_count.items()) + ".", "",
          "| group | 범위 | 역할 | 배치 | 첫 판정 | 새 4회 만족 | 합계 만족 | 새 4회 판정 | 분류 |",
          "|---|---|---|---|---|---|---|---|---|"]
    md += ["| " + " | ".join(r) + " |" for r in rows91]
    md += ["", "## 9.2 미리 뽑은 group 30개의 1순위", "",
           f"- 판정이 갈린 group R = {R} (30개 중). 분류별 수: "
           + ", ".join(f"{k} {v}" for k, v in cls92.items()) + ".", "",
           "| group | 1순위 | 첫 판정 | 새 4회 만족 | 합계 만족 | 분류 |", "|---|---|---|---|---|---|"]
    for t in t92:
        md.append(f"| {t['group']} | {t['rank1']} | {t['first']} | {t.get('new_sat_of_4', '')}/4 | "
                  f"{t.get('total_sat_of_5', '')}/5 | {t['class']} |")
    md += ["", "## 재시도와 anchor", "",
           f"- 완료 run {len(fin)}개. 시도 {len(att)}번. 유효가 아닌 시도 {len(retries)}번.", ""]
    md += [f"  - {r['run_id']} 시도 {r['attempt']}: {r['verdict']} (n_exec_start {r['n_exec_start']}, "
           f"{'; '.join(r['v4_reasons'] or [])})" for r in retries]
    md += ["", "| anchor | platform | y1 | base | 차이 | 5 % 넘음 |", "|---|---|---|---|---|---|"]
    md += [f"| {a[0]} | {a[1]} | {a[2]} | {a[3]} | {a[4]:+.4f} | {a[5]} |" for a in anc]
    md += ["", "## 걸린 시간", "",
           f"- 예상 {timing['estimate_h']} h, 예상 끝 {timing['expected_end_utc']} UTC.",
           f"- 실제 {timing['first_start_utc']} 부터 {timing['last_end_utc']} 까지 {timing['elapsed_h']} h.", ""]
    open(P("confirm", "confirm_tables.md"), "w").write("\n".join(md))
    print(json.dumps({k: out[k] for k in ("runs_done", "attempts", "timing")}, ensure_ascii=False))
    print("9.1", G, F, scope_count, [t["class"] for t in t91])
    print("9.2 R", R, cls92)


if __name__ == "__main__":
    main()
