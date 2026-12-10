#!/usr/bin/env python3
"""v4.1/v4.3 5절 4.2: exhaustive-measurement summary (bundle 2) -> oracle.md / oracle.json.

Written before any bundle-2 run. v4.3 additions (before any bundle-2 run): the reason of a
판정 불가 run is split (rows < 8 / gap > 2 s / column missing) and the vision arrival and
completion increases from the last row to [ACCT_FINAL] are listed (verdict unchanged);
"oracle 없음" lists every applicable reason of three: "모든 배치가 실패", "경계인 배치가 있음",
"정답 미정" (판정 불가 placements remain). Rules copied from the v4.1 instruction; nothing here is
chosen from results.

Run verdict (one per valid attempt; judgement interval = the last 10 s before the
observation ends = metrics rows with epoch_s in (t_last - 10, t_last], t_last = last row):
  판정 불가  fewer than 8 rows in the interval, or a gap between consecutive rows > 2 s, or a
             needed column (v_score_noreset, <view>_arrived_cum, <view>_done_cum) missing.
  미충족     records sufficient, and some row has v_score_noreset > eps (1.0), or for some row
             some foreground view had arrivals but no completions in the preceding 3 s
             (differences of arrived_cum / done_cum against the latest row with
             epoch_s <= t - 2.5, i.e. three 1 s ticks back). A view with no arrival in those
             3 s is not "stopped". Foreground views = views whose arrived_cum is > 0 in the run.
  만족       otherwise.
  무손실 (flag only): qfull_cum, policy_cum, xfer_lost_cum do not increase between the latest
  row with epoch_s <= t_last - 10 and the last row, for every foreground view.
  A 판정 불가 run is rerun once by the campaign; what remains is used as is.

Placement summary over its valid runs (5 planned): 만족 = all 만족; 경계 = no 판정 불가 and
1-4 만족; 실패 = no 판정 불가 and 0 만족; 판정 불가 = some 판정 불가 remains. Counts are
always printed as "만족 수/n".

Oracle (per condition): 1 only 만족 placements; 2 the largest mean foreground completion
throughput over the cand_1 interval (sum over vision views of done_cum increase from the
first row at/after cand_1's rate_change to the last row, divided by that time; mean over the
runs); 3 placements within 1 % of that maximum are equal -> the best condition-B ranking
rank among them; 4 no 만족 placement -> "oracle 없음", split into "경계 있음" / "모두 실패";
5 whether the oracle placement is 무손실 (all its runs 무손실).

Extra tables: per condition the number and list of 만족/경계/실패/판정 불가 placements;
condition-B ranks 1-5 with 만족 수/5 and summary; the rank-1 verdict (1순위 만족 / 1순위 경계 /
1순위 추천 실패; rank-1 판정 불가 listed separately; only for conditions with a 만족
placement); the best condition-B rank among 만족 placements (>= 6 -> "예산 밖"); per
placement the post_load arrival ratio and, per condition and view, its (max - min).
Not computed here (5단계): the ranking rank of the placement with the best measured score
S = y1 + beta*y3 - alpha*y2 (needs the ranking code's normalisation) -> "미계산".

Condition-B rank of a placement: the "# EXHAUSTIVE: cand_1 = placement X (condition-B gkf
rank N)" header line of its schedule.

usage: oracle_summary.py --plan campaign_plan.json --state campaign_state.jsonl --out DIR
"""
import argparse, csv, json, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import export_load as EL  # noqa: E402
from export_phase_times import parse_T  # noqa: E402

EPS = 1.0
VIEWS = ("view1", "view2", "view3", "view4")
RANK_RX = re.compile(r"condition-B gkf rank (\d+)")


def run_verdict(run_dir):
    p = os.path.join(run_dir, "metrics.csv")
    rows = list(csv.DictReader(open(p))) if os.path.isfile(p) else []
    if not rows or "epoch_s" not in rows[0] or "v_score_noreset" not in rows[0]:
        return {"verdict": "판정 불가", "why": "열 없음 (metrics/v_score_noreset)"}
    for r in rows:
        r["_t"] = float(r["epoch_s"])
    fg = [v for v in VIEWS if f"{v}_arrived_cum" in rows[0] and int(float(rows[-1][f"{v}_arrived_cum"])) > 0]
    need = [f"{v}_{k}" for v in fg for k in ("arrived_cum", "done_cum")]
    if not fg or any(c not in rows[0] for c in need):
        return {"verdict": "판정 불가", "why": "열 없음 (foreground columns)"}
    t_last = rows[-1]["_t"]
    win = [r for r in rows if t_last - 10.0 < r["_t"] <= t_last]
    gaps = [b["_t"] - a["_t"] for a, b in zip(win, win[1:])]
    out = {"n_rows": len(win), "max_gap_s": round(max(gaps), 3) if gaps else None}
    if len(win) < 8 or (gaps and max(gaps) > 2.0):
        why = [w for w, c in (("행 수 부족", len(win) < 8), ("공백", bool(gaps) and max(gaps) > 2.0)) if c]
        out.update(verdict="판정 불가", why=", ".join(why), after_last_row=_after_last_row(run_dir, rows, fg))
        return out
    over = [round(float(r["v_score_noreset"]), 4) for r in win if float(r["v_score_noreset"]) > EPS]
    stopped = []
    for r in win:
        ref = [x for x in rows if x["_t"] <= r["_t"] - 2.5]
        if not ref:
            out.update(verdict="판정 불가", why="no row 3 s before a window row")
            return out
        ref = ref[-1]
        for v in fg:
            da = int(float(r[f"{v}_arrived_cum"])) - int(float(ref[f"{v}_arrived_cum"]))
            dd = int(float(r[f"{v}_done_cum"])) - int(float(ref[f"{v}_done_cum"]))
            if da > 0 and dd == 0:
                stopped.append((r["epoch_s"], v))
    base = [x for x in rows if x["_t"] <= t_last - 10.0]
    base = base[-1] if base else rows[0]
    lossless = all(int(float(rows[-1].get(f"{v}_{k}", 0) or 0)) == int(float(base.get(f"{v}_{k}", 0) or 0))
                   for v in fg for k in ("qfull_cum", "policy_cum", "xfer_lost_cum"))
    out.update(verdict="미충족" if (over or stopped) else "만족", v_over=over[:5], stopped=stopped[:5],
               lossless=lossless)
    return out


def _after_last_row(run_dir, rows, fg):
    """Vision arrived / done increase from the last metrics row to [ACCT_FINAL] (4.2)."""
    try:
        from export_phase_times import analyze
        af = (analyze(run_dir).get("acct_final") or {}).get("views") or {}
    except Exception:
        return "확인 못 함"
    out = {}
    for v in fg:
        if v in af:
            out[v] = {"arrived": af[v]["arrived"] - int(float(rows[-1][f"{v}_arrived_cum"])),
                      "done": af[v]["done"] - int(float(rows[-1][f"{v}_done_cum"]))}
    return out


def throughput_cand1(run_dir):
    ev = parse_T(os.path.join(run_dir, "executor.log"))
    t0 = next((e["epoch"] for e in ev if e["ev"] == "rate_change" and e.get("combo") == "cand_1"), None)
    rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
    rs = [r for r in rows if t0 is not None and float(r["epoch_s"]) >= t0]
    if len(rs) < 2:
        return None
    a, b = rs[0], rs[-1]
    n = sum(int(float(b[f"{v}_done_cum"])) - int(float(a[f"{v}_done_cum"])) for v in VIEWS
            if f"{v}_done_cum" in a)
    return n / (float(b["epoch_s"]) - float(a["epoch_s"]))


def summarize(plan_path, state_path):
    plan = {r["run_id"]: r for r in json.load(open(plan_path))["runs"] if r["bundle"] == 2}
    state = [json.loads(l) for l in open(state_path)] if os.path.isfile(state_path) else []
    last = {}
    for s in state:
        if s["run_id"] in plan:
            last.setdefault(s["run_id"], []).append(s)
    places = {}
    for rid, r in plan.items():
        key = (r["scenario"], r["placement_tag"])
        P = places.setdefault(key, {"scenario": r["scenario"], "placement": r["placement_tag"],
                                    "schedule": r["schedule"], "runs": []})
        hist = last.get(rid, [])
        valid = [s for s in hist if s["verdict"] == "유효"]
        if not valid:
            P["runs"].append({"run_id": rid, "status": "미완료" if hist else "미실행"})
            continue
        d = os.path.join(PROJECT, valid[-1]["run_dir"])
        v = run_verdict(d)
        v.update(run_id=rid, status="유효", throughput=throughput_cand1(d))
        try:
            lr, _ = EL.analyze(d, rid)
            v["load_post"] = {x["view"]: x["ratio"] for x in lr if x["segment"] == "post_load"}
        except Exception:
            v["load_post"] = {}
        P["runs"].append(v)
    for P in places.values():
        head = open(os.path.join(PROJECT, P["schedule"])).read(3000)
        m = RANK_RX.search(head)
        P["rank_B"] = int(m.group(1)) if m else None
        vs = [x.get("verdict") for x in P["runs"] if x["status"] == "유효"]
        n_ok, n_un = vs.count("만족"), vs.count("판정 불가")
        P["n_valid"], P["n_ok"], P["n_undecidable"] = len(vs), n_ok, n_un
        P["n_lossless"] = sum(1 for x in P["runs"] if x.get("lossless"))
        if n_un or not vs:
            P["summary"] = "판정 불가"
        elif n_ok == len(vs):
            P["summary"] = "만족"
        elif n_ok > 0:
            P["summary"] = "경계"
        else:
            P["summary"] = "실패"
        tp = [x["throughput"] for x in P["runs"] if x.get("throughput") is not None]
        P["throughput_mean"] = st.mean(tp) if tp else None
    conds = {}
    for P in places.values():
        conds.setdefault(P["scenario"], []).append(P)
    res = {}
    for c, Ps in sorted(conds.items()):
        R = {"by_summary": {k: sorted(p["placement"] for p in Ps if p["summary"] == k)
                            for k in ("만족", "경계", "실패", "판정 불가")}}
        ok = [p for p in Ps if p["summary"] == "만족" and p["throughput_mean"] is not None]
        steps = {"1_satisfied": [p["placement"] for p in ok]}
        if ok:
            mx = max(p["throughput_mean"] for p in ok)
            tied = [p for p in ok if p["throughput_mean"] >= 0.99 * mx]
            steps["2_max_throughput"] = mx
            steps["3_within_1pct"] = [p["placement"] for p in tied]
            best = min(tied, key=lambda p: (p["rank_B"] if p["rank_B"] is not None else 10 ** 6))
            R["oracle"] = best["placement"]
            R["oracle_lossless"] = all(x.get("lossless") for x in best["runs"] if x["status"] == "유효")
        else:
            R["oracle"] = None
            kinds = []
            if R["by_summary"]["판정 불가"]:
                kinds.append("정답 미정")
            if R["by_summary"]["경계"]:
                kinds.append("경계인 배치가 있음")
            if not kinds and R["by_summary"]["실패"]:
                kinds.append("모든 배치가 실패")
            R["oracle_none_kind"] = ", ".join(kinds) or "확인 못 함 (유효 run 없음)"
        R["rule_steps"] = steps
        top = sorted([p for p in Ps if p["rank_B"] is not None], key=lambda p: p["rank_B"])
        R["rank_1_5"] = [{"rank": p["rank_B"], "placement": p["placement"], "ok": f"{p['n_ok']}/{p['n_valid']}",
                          "summary": p["summary"]} for p in top[:5]]
        if ok and top:
            s1 = top[0]["summary"]
            R["rank1_verdict"] = {"만족": "1순위 만족", "경계": "1순위 경계", "실패": "1순위 추천 실패",
                                  "판정 불가": "1순위 판정 불가"}[s1]
        else:
            R["rank1_verdict"] = None if not top else ("해당 없음 (만족 배치 없음)" if not ok else None)
        okr = [p["rank_B"] for p in Ps if p["summary"] == "만족" and p["rank_B"] is not None]
        R["best_rank_satisfied"] = min(okr) if okr else None
        R["best_rank_out_of_budget"] = (min(okr) >= 6) if okr else None
        R["best_measured_S_rank"] = "미계산 (5단계)"
        spread = {}
        for v in VIEWS:
            vals = [st.mean([x["load_post"][v] for x in p["runs"] if x.get("load_post", {}).get(v) is not None])
                    for p in Ps if any(x.get("load_post", {}).get(v) is not None for x in p["runs"])]
            if vals:
                spread[v] = round(max(vals) - min(vals), 4)
        R["load_spread_between_placements"] = spread
        R["placements"] = sorted(({k: p[k] for k in ("placement", "rank_B", "n_valid", "n_ok", "n_undecidable",
                                                      "n_lossless", "summary", "throughput_mean")}
                                  | {"verdicts": [x.get("verdict", x["status"]) for x in p["runs"]]}
                                  for p in Ps), key=lambda p: (p["rank_B"] or 10 ** 6))
        res[c] = R
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = summarize(a.plan, a.state)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "oracle.json"), "w"), indent=1, ensure_ascii=False, default=str)
    L = ["# Oracle (전수 측정) 요약\n", "규칙: `oracle_summary.py` 머리말 (v4.1 5절 4.2). 해석은 붙이지 않는다.\n"]
    for c, R in res.items():
        L.append(f"## {c}\n")
        L.append("| 배치 | 조건 B 순위 | 만족 수/n | 판정 불가 | 무손실 | 요약 | cand_1 처리량 평균 |\n|---|---|---|---|---|---|---|")
        for p in R["placements"]:
            L.append(f"| {p['placement']} | {p['rank_B']} | {p['n_ok']}/{p['n_valid']} | {p['n_undecidable']} | "
                     f"{p['n_lossless']} | {p['summary']} | {p['throughput_mean']} |")
        L.append(f"\n- 정답 배치: {R['oracle'] or ('oracle 없음 (' + R.get('oracle_none_kind', '') + ')')}"
                 + (f", 무손실 {R['oracle_lossless']}" if R['oracle'] else ""))
        L.append(f"- 규칙 단계: {json.dumps(R['rule_steps'], ensure_ascii=False)}")
        L.append(f"- 1순위의 판정: {R['rank1_verdict']}")
        L.append(f"- 만족 배치의 최고 순위: {R['best_rank_satisfied']}" + (" (예산 밖)" if R['best_rank_out_of_budget'] else ""))
        L.append(f"- 실측 점수 최선 배치의 순위: {R['best_measured_S_rank']}")
        L.append(f"- 배치 사이 도착 비 (최대 − 최소): {R['load_spread_between_placements']}\n")
    open(os.path.join(a.out, "oracle.md"), "w").write("\n".join(L) + "\n")
    print(f"{len(res)} conditions -> {a.out}")


if __name__ == "__main__":
    main()
