#!/usr/bin/env python3
"""v4.3 6절 "같은 후보, 다른 순서의 분석" -> order_shuffle.md.

Written before reading any shuffle-run value. Question: with the same candidate set, is the
predictor's order better than an order that uses no ranking information.

Offline (exhaustive table, oracle_final.json): for Q3 and Q5, the main-experiment candidates
cand_1..5 (schedule snapshot of the B1 BoundGuard runs) with each placement's summary.
Skip rule (boundguard.py): a candidate is skipped when it equals the placement just left; for
cand_1 that is combination_burst (the ranking top-1), later candidates are compared with the
previous candidate. Positions count only non-skipped candidates.
  predicted first-만족 position = position of the first 만족 placement in the predicted order.
  random expectation = exact mean over all 120 orders of the same 5 candidates of that
  position, with the same skip rule applied per order; orders with no 만족 candidate are
  counted separately (none possible when one of the five is 만족).
Runs: the 5 B1 BoundGuard runs (predicted order) and the 5 B3 shuffle runs, per run: order,
end path, committed / reverted-to placement, k_evaluated, E1-E3, recovery (run-wide
t_recover), common-window values (per_run.csv). Mean over the shuffled runs is printed as
"순위 정보를 쓰지 않을 때의 기대" (only for values every run has). No interpretation.

usage: order_shuffle.py
"""
import csv, itertools, json, os, statistics as st
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
JSA = os.path.dirname(HERE)
PROJECT = os.path.dirname(JSA)

DEV = {"gpu": "g", "npu": "n", "cpu": "c"}
ORDER = ("view1", "view2", "view3", "view4", "none")


def tag(block):
    items = [m for m in block.values() if isinstance(m, dict)]
    vis = sorted([m for m in items if m.get("display") not in (None, "none")], key=lambda m: m["display"])
    bg = [m for m in items if m.get("display") == "none"]
    return "".join(DEV.get(m["execution"], "?") for m in vis + bg)


def cand_tags(run_dir):
    snap = yaml.safe_load(open(os.path.join(PROJECT, run_dir, "schedule_snapshot.yaml")))
    return tag(snap["combination_burst"]), [tag(snap[f"cand_{i}"]) for i in range(1, 6) if f"cand_{i}" in snap]


def first_ok_pos(burst, order, ok):
    prev, pos = burst, 0
    for c in order:
        if c == prev:
            continue
        pos += 1
        prev = c
        if c in ok:
            return pos
    return None


def main():
    orc = json.load(open(os.path.join(HERE, "oracle_final.json")))["conditions"]
    per = [r for r in csv.DictReader(open(os.path.join(HERE, "per_run.csv"))) if r["verdict"] == "유효"]
    L = ["# 같은 후보, 다른 순서", "",
         "- 규칙: `order_shuffle.py` 머리말. 측정 시기 2026-12. 해석은 붙이지 않는다.",
         "- 섞은 순서는 run마다 순열이 다르다. 평균은 \"순위 정보를 쓰지 않을 때의 기대\"로 읽는다.",
         "- \"순위 없는 탐색\" (후보 집합이 다름) 의 결과와 합치지 않는다.", ""]
    for sc in ("q3", "q5"):
        summ = {p["placement"]: p["summary"] for p in orc[sc]["placements"]}
        ok = {k for k, v in summ.items() if v == "만족"}
        main_runs = sorted([r for r in per if r["cell"] == f"B1-{sc}-BoundGuard-condB-n5-shedoff"], key=lambda r: r["run_id"])
        shuf = sorted([r for r in per if r["cell"] == f"B3-{sc}-shuffle"], key=lambda r: r["run_id"])
        burst, pred = cand_tags(main_runs[0]["run_dir"])
        pp = first_ok_pos(burst, pred, ok)
        poss = [first_ok_pos(burst, list(o), ok) for o in itertools.permutations(pred)]
        got = [p for p in poss if p is not None]
        L.append(f"## {sc}\n")
        L.append(f"- 부하 증가 때의 배치 (combination_burst): {burst}.")
        L.append("- 주 실험 후보 (예측 순서): " + ", ".join(f"{i + 1}. {c} ({summ.get(c, '?')}"
                                                     + (", 건너뜀" if (i == 0 and c == burst) else "") + ")"
                                                     for i, c in enumerate(pred)) + ".")
        L.append(f"- 예측 순서에서 첫 만족 배치의 위치 (건너뛴 후보 제외): {pp if pp is not None else '없음'}.")
        L.append(f"- 무작위 순열 120개에서의 기대 위치 (정확한 값): {st.mean(got):.4f}"
                 + (f" (만족 후보가 없는 순열 {len(poss) - len(got)}개 제외)" if len(got) < len(poss) else "") + ".")
        L.append("- 위치별 순열 수: " + ", ".join(f"{k}: {got.count(k)}" for k in sorted(set(got))) + ".\n")
        L.append("| run | 순서 | 경로 | 확정 / 복귀 배치 | k | E1 (s) | E2 (s) | E3 (s) | 복구 | 지속시간 (첫 위반부터, s) "
                 "| 공통 구간 판정 | miss (공통) | 위반 시간 (공통, s) | 위반 적분 (공통) | LLM token/s (공통) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for lab, runs in (("예측", main_runs), ("섞음", shuf)):
            for r in runs:
                b_, order = cand_tags(r["run_dir"])
                tgt = r["committed"] or r["reverted_to"]
                tgt_tag = order[int(tgt.split("_")[1]) - 1] if tgt and tgt.startswith("cand_") else ""
                tgt_s = f"{tgt} = {tgt_tag} ({summ.get(tgt_tag, '?')})" if tgt else "-"
                L.append(f"| {lab} {r['run_id'].split('-')[-1]} | {' '.join(order)} | {r['path']} | {tgt_s} | "
                         f"{r['k_evaluated']} | {r['E1_s']} | {r['E2_s']} | {r['E3_s']} | {r['recovery']} | "
                         f"{r.get('persist_from_fv_s') or '-'} | {r['verdict_common']} | {r['miss_common']} | "
                         f"{r['viol_time_common']} | {r['viol_integral_common']} | {r['llm_tps_common']} |")
        L.append("")
        for lab, runs in (("예측 순서 5 run", main_runs), ("섞은 순서 5 run (순위 정보를 쓰지 않을 때의 기대)", shuf)):
            vals = {}
            for k in ("k_evaluated", "miss_common", "viol_time_common", "viol_integral_common", "llm_tps_common", "miss_rate"):
                xs = [float(r[k]) for r in runs if r.get(k) not in (None, "", "해당 없음")]
                vals[k] = (round(st.mean(xs), 4) if len(xs) == len(runs) else f"값 있는 run {len(xs)}/{len(runs)}")
            rec = sum(1 for r in runs if r["recovery"] == "복구")
            L.append(f"- {lab}: 복구 {rec}/{len(runs)}; 평균 {json.dumps(vals, ensure_ascii=False)}.")
        L.append("")
    open(os.path.join(HERE, "order_shuffle.md"), "w").write("\n".join(L) + "\n")
    print("order_shuffle.md written")


if __name__ == "__main__":
    main()
