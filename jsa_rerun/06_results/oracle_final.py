#!/usr/bin/env python3
"""v4.3 stage 5: final exhaustive-measurement summary -> oracle.md / oracle_final.json.

Written after the campaign and before any measured-S value was computed. The run and
placement verdicts, the oracle rule and the extra tables come from oracle_summary.summarize
(rules in its docstring, unchanged). Added here (v4.3 4.2 and 6절 "실측 점수 S"):

Measured y1, y2, y3 per exhaustive run, over the cand_1 interval = metrics rows from the first
row at/after cand_1's rate_change to the last row (the interval oracle_summary uses for the
completion throughput); length = epoch difference of those two rows.
  y1 = sum over vision views of the done_cum increase / length (training: completions /
       elapsed time -> same form).
  y2 = mean over foreground vision views of (offered - on_time) / offered, offered =
       max(round(infps x length), done increase), on_time = done increase - late increase;
       infps = the view's rate in cand_1's rate_change. The number of views whose done
       increase exceeds round(infps x length) is listed. Deadline of `late`: the runtime uses
       slo_ms of the view when set, else 1000/infps (view_handlers._deadline_ms); training
       used 1000/infps x 3. The deadline in force is listed per condition; when it is not
       1000/infps x 3 the term is marked "정의 다름" and the value is still given.
  y3 = mean over bg_gen calls ending inside the interval of decode_tps; if decode_tps is
       empty, n_out / (total_ms / 1000) and "정의 다름 (prefill 포함)" (3.10). A run with no
       call ending inside the interval has no y3 and is left out of the y3 mean (count given).
Score (ranking code: rankings/generate_rankings.generate -> deploy_predictor_logic ->
deploy_selector_xgb_suite.score_combo; alpha = 0.3, beta = 1.0 canonical, as in
01_rankings_gkf/regen_rankings_gkf.py): S = y1 - alpha*y2 (+ beta*y3 only when the set has a
generative model). Normalisation as in training (_normalize_targets of
deploy_selector_xgb_suite, gkf training copy scratch/b_475a208): within the group (here: the
condition's placements) y1 and y3 -> F / Fmax (0 when Fmax <= 1e-9), y2 clipped to [0, 1] then
min-max (0 when the span <= 1e-9). Per placement the 5-run means of raw y1, y2, y3 are
normalised (runs without a value are left out; counts given).
Measured-S first = the largest S; placements whose S is within 1 % of the condition's S range
(max - min) of the largest are joint first. Its condition-B rank is listed.
2 x 2 table over conditions that have a 만족 placement: predicted first (condition-B rank 1)
만족 or not x measured-S first 만족 or not (joint firsts: counted 만족 if any of them is 만족,
the members listed); "만족이 아님" split into 경계 / 실패 / 판정 불가.
Arrival ratio between placements: from load.csv (aggregate_v43.py), segment post_load of the
valid runs, feeder_cfg basis (ratio_cfg): mean per placement and view, then per condition and
view (max - min). The schedule-basis value from oracle_summary is listed beside it.
Random-order exploration (4.3): P(at least one 만족 placement among 5 random) =
1 - C(2^N - K, 5) / C(2^N, 5), K = number of 만족 placements, 2^N = placements measured.

usage: oracle_final.py
"""
import csv, json, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
JSA = os.path.dirname(HERE)
PROJECT = os.path.dirname(JSA)
sys.path.insert(0, HERE)
import oracle_summary as OS  # noqa: E402
from export_phase_times import parse_T  # noqa: E402

ALPHA, BETA = 0.3, 1.0
CAMP = os.path.join(JSA, "05_campaign")
GEN = {"q3": True, "q5": True, "q13gpu": False, "q13npu": False, "q4": False}


def _rates(e):
    out = {}
    for tok in (e.get("rates") or "").split(","):
        if ":" in tok:
            v, r = tok.split(":", 1)
            out[v] = float(r)
    return out


def measured(run_dir):
    ev = parse_T(os.path.join(run_dir, "executor.log"))
    rc = next((e for e in ev if e["ev"] == "rate_change" and e.get("combo") == "cand_1"), None)
    rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
    if rc is None:
        return None
    rs = [r for r in rows if float(r["epoch_s"]) >= rc["epoch"]]
    if len(rs) < 2:
        return None
    a, b = rs[0], rs[-1]
    t_a, t_b = float(a["epoch_s"]), float(b["epoch_s"])
    L = t_b - t_a
    infps = _rates(rc)
    fg = [v for v in OS.VIEWS if f"{v}_arrived_cum" in b and int(float(b[f"{v}_arrived_cum"])) > 0]
    g = lambda r, v, k: int(float(r[f"{v}_{k}"]))
    done = {v: g(b, v, "done_cum") - g(a, v, "done_cum") for v in fg}
    late = {v: g(b, v, "late_cum") - g(a, v, "late_cum") for v in fg}
    y1 = sum(done.values()) / L
    y2s, n_over = [], 0
    for v in fg:
        exp = round(infps.get(v, 0.0) * L)
        if done[v] > exp:
            n_over += 1
        off = max(exp, done[v])
        on = done[v] - late[v]
        if off > 0:
            y2s.append((off - on) / off)
    y2 = st.mean(y2s) if y2s else None
    calls = [e for e in ev if e["ev"] == "bg_gen" and e.get("side") == "child"]
    ins = [c for c in calls if t_a <= float(c["end_epoch"]) <= t_b]
    nodec = all((c.get("decode_tps") or "") == "" for c in calls)
    y3v = []
    for c in ins:
        if not nodec and c.get("decode_tps"):
            y3v.append(float(c["decode_tps"]))
        elif nodec and float(c.get("total_ms") or 0) > 0:
            y3v.append(int(c["n_out"]) / (float(c["total_ms"]) / 1000.0))
    import yaml
    snap = yaml.safe_load(open(os.path.join(run_dir, "schedule_snapshot.yaml")))
    dl = {}
    for m in (snap.get("cand_1") or {}).values():
        if isinstance(m, dict) and m.get("display") in fg:
            dl[m["display"]] = (f"slo_ms {m['slo_ms']}" if m.get("slo_ms") is not None
                                else f"1000/infps = {round(1000.0 / infps.get(m['display'], 1), 3)} ms")
    return {"y1": y1, "y2": y2, "y3": (st.mean(y3v) if y3v else None), "y3_calls": len(ins),
            "y3_def": "정의 다름 (prefill 포함)" if nodec else "학습 정의", "n_over": n_over, "len_s": L,
            "deadline": dl, "infps": {v: infps.get(v) for v in fg}}


def normalise(P, gen):
    y1 = {k: v["y1"] for k, v in P.items() if v["y1"] is not None}
    y2 = {k: min(1.0, max(0.0, v["y2"])) for k, v in P.items() if v["y2"] is not None}
    y3 = {k: v["y3"] for k, v in P.items() if v["y3"] is not None}
    out = {}
    m1 = max(y1.values()) if y1 else 0.0
    m3 = max(y3.values()) if y3 else 0.0
    lo, hi = (min(y2.values()), max(y2.values())) if y2 else (0.0, 0.0)
    for k in P:
        n1 = (y1[k] / m1 if m1 > 1e-9 else 0.0) if k in y1 else None
        n2 = ((y2[k] - lo) / (hi - lo) if hi - lo > 1e-9 else 0.0) if k in y2 else None
        n3 = (y3[k] / m3 if m3 > 1e-9 else 0.0) if k in y3 else None
        if n1 is None or n2 is None or (gen and n3 is None):
            out[k] = {"n1": n1, "n2": n2, "n3": n3, "S": None}
            continue
        s = n1 - ALPHA * n2 + (BETA * n3 if gen else 0.0)
        out[k] = {"n1": n1, "n2": n2, "n3": n3, "S": s}
    return out


def main():
    plan_p = os.path.join(CAMP, "campaign_plan.json")
    state_p = os.path.join(CAMP, "campaign_state.jsonl")
    res = OS.summarize(plan_p, state_p)
    plan = {r["run_id"]: r for r in json.load(open(plan_p))["runs"] if r["bundle"] == 2}
    state = [json.loads(l) for l in open(state_p)]
    valid = {}
    for s in state:
        if s["run_id"] in plan and s["verdict"] == "유효":
            valid[s["run_id"]] = s
    per_pl = {}
    for rid, r in plan.items():
        if rid not in valid:
            continue
        m = measured(os.path.join(PROJECT, valid[rid]["run_dir"]))
        if m:
            per_pl.setdefault((r["scenario"], r["placement_tag"]), []).append(m)
    lcfg = {}
    for x in csv.DictReader(open(os.path.join(HERE, "load.csv"))):
        if x["segment"] == "post_load" and x["ratio_cfg"] not in ("", None) and x["run"] in valid \
                and int(x["attempt"]) == valid[x["run"]]["attempt"]:
            r = plan[x["run"]]
            lcfg.setdefault(r["scenario"], {}).setdefault(x["view"], {}).setdefault(r["placement_tag"], []).append(
                float(x["ratio_cfg"]))
    after2 = json.load(open(os.path.join(HERE, "oracle", "oracle_after_bundle2.json")))
    out = {}
    table = {"pred_ok": {"s_ok": [], "s_not": []}, "pred_not": {"s_ok": [], "s_not": []}}
    for c, R in res.items():
        P = {}
        for p in R["placements"]:
            ms = per_pl.get((c, p["placement"]), [])
            vals = lambda k: [m[k] for m in ms if m[k] is not None]
            P[p["placement"]] = {"y1": st.mean(vals("y1")) if vals("y1") else None,
                                 "y2": st.mean(vals("y2")) if vals("y2") else None,
                                 "y3": st.mean(vals("y3")) if vals("y3") else None,
                                 "n_y1": len(vals("y1")), "n_y2": len(vals("y2")), "n_y3": len(vals("y3")),
                                 "n_over_views": sum(m["n_over"] for m in ms),
                                 "y3_def": sorted({m["y3_def"] for m in ms}),
                                 "deadline": ms[0]["deadline"] if ms else None,
                                 "summary": p["summary"], "rank_B": p["rank_B"]}
        N = normalise(P, GEN[c])
        for k in P:
            P[k].update(N[k])
        sv = {k: v["S"] for k, v in P.items() if v["S"] is not None}
        if sv:
            mx, mn = max(sv.values()), min(sv.values())
            first = sorted([k for k, s in sv.items() if mx - s <= 0.01 * (mx - mn)], key=lambda k: P[k]["rank_B"] or 99)
        else:
            first = []
        R["measured_S"] = P
        R["measured_S_first"] = [{"placement": k, "S": round(P[k]["S"], 4), "summary": P[k]["summary"],
                                  "rank_B": P[k]["rank_B"]} for k in first]
        R["best_measured_S_rank"] = [P[k]["rank_B"] for k in first]
        R["deadline_in_force"] = sorted({json.dumps(P[k]["deadline"], sort_keys=True, ensure_ascii=False)
                                         for k in P if P[k]["deadline"]})
        R["y2_def"] = "정의 다름 (deadline이 학습의 1000/infps x 3 과 다름)"
        R["y3_def"] = (sorted({d for k in P for d in P[k]["y3_def"]}) if GEN[c] else "해당 없음 (vision-only, ranking code가 y3 항을 뺀다)")
        R["load_spread_cfg"] = {v: round(max(st.mean(x) for x in d.values()) - min(st.mean(x) for x in d.values()), 4)
                                for v, d in sorted((lcfg.get(c) or {}).items())}
        R["oracle_matches_after_bundle2"] = (R["oracle"] == (after2.get(c) or {}).get("oracle"))
        has_ok = bool(R["by_summary"]["만족"])
        if has_ok:
            top = next((p for p in R["placements"] if p["rank_B"] == 1), None)
            pred_ok = top is not None and top["summary"] == "만족"
            s_ok = any(P[k]["summary"] == "만족" for k in first)
            key = ("pred_ok" if pred_ok else "pred_not"), ("s_ok" if s_ok else "s_not")
            table[key[0]][key[1]].append(f"{c} (예측 1위 {top['placement'] if top else '?'}: {top['summary'] if top else '?'}; "
                                         f"실측 S 1위 {', '.join(k + ':' + P[k]['summary'] for k in first)})")
        K = len(R["by_summary"]["만족"])
        Np = len(R["placements"])
        R["random5_prob"] = (1 - math.comb(Np - K, 5) / math.comb(Np, 5)) if Np >= 5 else None
        R["random5_inputs"] = {"2^N": Np, "K": K}
        out[c] = R
    json.dump({"conditions": out, "table_2x2": table}, open(os.path.join(HERE, "oracle_final.json"), "w"),
              indent=1, ensure_ascii=False, default=str)
    # ---------------- oracle.md
    L = ["# Oracle (전수 측정) 결과", "",
         "- 규칙: `oracle_summary.py` 머리말 (v4.3 4.2). 실측 점수 S: `oracle_final.py` 머리말 (6절).",
         "- 측정 시기: 2026-12 (묶음 2, commit `457136d`). 해석은 붙이지 않는다.",
         "- 판정은 평가용 V (`v_score_noreset`) 로 한다. Controller가 확정에 쓰는 V와는 다른 지표다.", ""]
    for c, R in out.items():
        L.append(f"## {c}\n")
        L.append("| 배치 | 조건 B 순위 | 만족 수/n | 미충족 | 판정 불가 | 무손실 수 | 요약 | cand_1 처리량 평균 (fps) | y1 | y2 | y3 | S |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for p in R["placements"]:
            m = R["measured_S"][p["placement"]]
            f = lambda x, n=3: "" if x is None else f"{x:.{n}f}"
            L.append(f"| {p['placement']} | {p['rank_B']} | {p['n_ok']}/{p['n_valid']} | {p['n_valid'] - p['n_ok'] - p['n_undecidable']} | {p['n_undecidable']} | "
                     f"{p['n_lossless']}/{p['n_valid']} | {p['summary']} | {f(p['throughput_mean'], 2)} | "
                     f"{f(m['y1'], 2)} | {f(m['y2'], 4)} | {f(m['y3'], 2) if GEN[c] else '해당 없음'} | {f(m['S'], 4)} |")
        bs = R["by_summary"]
        L.append("")
        L.append("| 요약 | 배치 수 | 목록 |\n|---|---|---|")
        for k in ("만족", "경계", "실패", "판정 불가"):
            L.append(f"| {k} | {len(bs[k])} | {', '.join(bs[k]) or '-'} |")
        L.append("")
        if R["oracle"]:
            L.append(f"- **정답 배치: {R['oracle']}** (무손실: {'예' if R['oracle_lossless'] else '아니오'}).")
        else:
            L.append(f"- **oracle 없음** ({R['oracle_none_kind']}). 비교 run을 돌리지 않았다.")
        st_ = R["rule_steps"]
        L.append(f"- 규칙 1 (만족만): {', '.join(st_.get('1_satisfied', [])) or '없음'}.")
        if "2_max_throughput" in st_:
            L.append(f"- 규칙 2 (처리량 최대): {st_['2_max_throughput']:.2f} fps.")
            L.append(f"- 규칙 3 (1% 안): {', '.join(st_['3_within_1pct'])}. 그중 조건 B 순위가 가장 높은 것.")
        L.append(f"- 묶음 2 직후 (`oracle_after_bundle2.json`) 의 정답과 같은가: {'같음' if R['oracle_matches_after_bundle2'] else '다름'}.")
        L.append("- 조건 B 1–5위: " + "; ".join(f"{x['rank']}위 {x['placement']} {x['ok']} {x['summary']}" for x in R["rank_1_5"]) + ".")
        L.append(f"- 1순위의 판정: {R['rank1_verdict'] or '해당 없음 (만족 배치 없음)'}.")
        b = R["best_rank_satisfied"]
        L.append(f"- 만족 배치의 조건 B 최고 순위: {b if b is not None else '없음'}" + (" (예산 밖)" if R["best_rank_out_of_budget"] else "") + ".")
        L.append("- 실측 S 1위: " + (", ".join(f"{x['placement']} (S {x['S']}, {x['summary']}, 조건 B {x['rank_B']}위)"
                                          for x in R["measured_S_first"]) or "확인 못 함") + ".")
        L.append(f"- 실측 S의 정의: y1 학습 정의와 같은 꼴. y2 {R['y2_def']}; 쓴 deadline {', '.join(R['deadline_in_force'])}. "
                 f"y3 {R['y3_def']}.")
        L.append(f"- 무작위 5개 안에 만족 배치가 하나 이상 들어갈 확률: "
                 f"{'' if R['random5_prob'] is None else round(R['random5_prob'], 4)} (2^N = {R['random5_inputs']['2^N']}, K = {R['random5_inputs']['K']}).")
        L.append(f"- 배치 사이 도착 비 (post_load, view별 배치 평균의 최대 − 최소): feeder_cfg 기준 {R['load_spread_cfg']}; "
                 f"schedule 기준 {R['load_spread_between_placements']}.")
        L.append("")
    L.append("## 예측 1위와 실측 S 1위 (만족 배치가 있는 조건)\n")
    L.append("| | 실측 S 1위가 만족 | 실측 S 1위가 만족이 아님 |\n|---|---|---|")
    for a_, lab in (("pred_ok", "예측 1위가 만족"), ("pred_not", "예측 1위가 만족이 아님")):
        L.append(f"| {lab} | {len(table[a_]['s_ok'])} | {len(table[a_]['s_not'])} |")
    L.append("")
    for a_ in table:
        for b_ in table[a_]:
            for x in table[a_][b_]:
                L.append(f"- {x}")
    L.append("\n이 표의 정의는 전수 측정의 결과를 보기 전에 정한 것이다 (v4.3 4.2). 조건이 다섯 개뿐이므로 비율로 일반화하지 않는다.")
    open(os.path.join(HERE, "oracle.md"), "w").write("\n".join(L) + "\n")
    print("oracle.md written;", {c: R["oracle"] for c, R in out.items()})


if __name__ == "__main__":
    main()
