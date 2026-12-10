#!/usr/bin/env python3
"""v4.3 stage 5: numeric tables for REPORT_v3.md -> report_tables.md.

Written before reading the tables. Everything is read from per_run.csv, cells.csv,
transitions.csv, load.csv, load_checks.json, llm_calls.csv, oracle_final.json and the campaign
state; nothing is measured here.

Rules (fixed here):
  * All transition tables use valid attempts only.
  * Bundle counts: planned run_ids, run_ids with a 유효 attempt, 미완료, attempts; rerun
    run_ids = run_ids with more than one attempt, with the verdict and reasons of each failed
    attempt.
  * First-attempt failure rate per cell = first attempts not 유효 / first attempts.
  * Main table (bundle 1): per cell n, recovered k/n [Wilson], persistence from the first
    violation and from the load increase (mean ± sd [95 % CI] when all recovered, else the
    recovered values and "중도절단"), search, stabilisation, run-wide miss rate, paths.
  * 설정값/관측값: configured T_v 3 s, N_cand 5, candidate time 20 s (last 45 s). Observed
    delta per kind: vision_hot_swap (per-view apply), llm_move by direction (from -> to,
    bg.sync length; "none" = the first start), revert (revert_done - revert_start), restart.
    count, min, median, max. Candidate configured vs actual time: per configured value,
    count, min, median, max of the actual time (skipped candidates excluded).
  * Common-window table per scenario: cell means of miss_common, viol_time_common,
    viol_integral_common, llm_tps_common and the verdict counts.
  * LLM per device: over valid runs, per device the calls, mean y3 per call (definition label),
    and per-run per-device completed token/s (median, min, max over runs with residence > 0).
  * xfer_lost per transition kind: count of transitions, sum, max, number with > 0.
  * pre_service_s: over candidate rows with a validation window (transitions.csv, unique per
    run/attempt/phase): count, number > 0, median, max.
  * controller_active - rate_change and - first violation: per cell min / median / max.
  * fv_before_rate_change per cell.
  * Arrival: n_copies_cfg and set_rate_cfg per scenario and view in the post_load segment.
  * Shedding (4.4), N_cand (4.5), random exploration, fixed default (all-CPU exhaustive):
    per-run rows.

usage: report_tables.py
"""
import csv, json, os, statistics as st
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
JSA = os.path.dirname(HERE)
CAMP = os.path.join(JSA, "05_campaign")


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(x, n=3):
    return "" if x is None else f"{x:.{n}f}"


def mmm(xs, n=3):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return "0 | | | "
    return f"{len(xs)} | {fmt(xs[0], n)} | {fmt(st.median(xs), n)} | {fmt(xs[-1], n)}"


def short(cell):
    return cell.replace("-condB-n5-shedoff", "")


def main():
    P = list(csv.DictReader(open(os.path.join(HERE, "per_run.csv"))))
    V = [r for r in P if r["verdict"] == "유효"]
    C = {c["cell"]: c for c in csv.DictReader(open(os.path.join(HERE, "cells.csv")))}
    T = list(csv.DictReader(open(os.path.join(HERE, "transitions.csv"))))
    vk = {(r["run_id"], r["attempt"]) for r in V}
    T = [t for t in T if (t["run_id"], t["attempt"]) in vk]   # valid attempts only
    LD = list(csv.DictReader(open(os.path.join(HERE, "load.csv"))))
    LC = json.load(open(os.path.join(HERE, "load_checks.json")))
    CALLS = list(csv.DictReader(open(os.path.join(HERE, "llm_calls.csv"))))
    plan = json.load(open(os.path.join(CAMP, "campaign_plan.json")))["runs"]
    out = ["# report_tables (REPORT_v3.md 용 수치표)", "", "만든 script: `report_tables.py`. 측정 시기 2026-12. 해석은 붙이지 않는다.", ""]
    A = out.append
    # 1. bundles
    A("## 1. 묶음별 run 수\n")
    A("| 묶음 | 계획 run_id | 유효 | 미완료 | 시도 수 | 다시 돌린 run_id |\n|---|---|---|---|---|---|")
    byb = defaultdict(list)
    for r in P:
        byb[r["bundle"]].append(r)
    for b in sorted(byb):
        rs = byb[b]
        ids = {x["run_id"] for x in plan if str(x["bundle"]) == b}
        val = {r["run_id"] for r in rs if r["verdict"] == "유효"}
        att = Counter(r["run_id"] for r in rs)
        A(f"| {b} | {len(ids)} | {len(val)} | {len(ids - val)} | {len(rs)} | {sum(1 for k, v in att.items() if v > 1)} |")
    A("\n다시 돌린 run_id와 실패한 시도:\n")
    att = Counter(r["run_id"] for r in P)
    for r in P:
        if att[r["run_id"]] > 1 and r["verdict"] != "유효":
            A(f"- {r['run_id']} 시도 {r['attempt']}: {r['verdict']}; {', '.join(json.loads(r['reasons'])) or '(이유 없음)'}")
    # 2. first-attempt failure
    A("\n## 2. 첫 시도 실패율 (cell별)\n")
    A("| cell | 첫 시도 | 실패 | 실패율 | 이유별 |\n|---|---|---|---|---|")
    for cell, c in C.items():
        fa = json.loads(c["first_attempt_fail"])
        if c["bundle"] == "2":
            continue
        n = int(c["n_first_attempts"])
        k = sum(fa.values())
        A(f"| {short(cell)} | {n} | {k} | {k / n:.2f} | {json.dumps(fa, ensure_ascii=False) if fa else '-'} |")
    b2 = [c for c in C.values() if c["bundle"] == "2"]
    n2 = sum(int(c["n_first_attempts"]) for c in b2)
    k2 = Counter()
    for c in b2:
        k2.update(json.loads(c["first_attempt_fail"]))
    by_sc = defaultdict(lambda: [0, 0])
    for c in b2:
        by_sc[c["scenario"]][0] += int(c["n_first_attempts"])
        by_sc[c["scenario"]][1] += sum(json.loads(c["first_attempt_fail"]).values())
    A(f"| 전수 측정 전체 (64 cell) | {n2} | {sum(k2.values())} | {sum(k2.values()) / n2:.2f} | {json.dumps(dict(k2), ensure_ascii=False)} |")
    for sc, (n, k) in sorted(by_sc.items()):
        A(f"| 전수 측정 {sc} | {n} | {k} | {k / n:.2f} | |")
    # 3. main table
    A("\n## 3. 주 실험 cell별 결과 (run 전체 기준)\n")
    A("Stop-restart의 Q3, Q5 cell은 in-place (재시작 없음) 다. 시간 단위는 s다.\n")
    A("| cell | n | 복구 k/n [Wilson 95%] | 지속시간 (첫 위반부터) | 지속시간 (부하 증가부터) | 탐색 (E2/E3) | 안정화 | miss rate 평균 | 끝난 경로 | 첫 시도 유효만과 같은가 |")
    A("|---|---|---|---|---|---|---|---|---|---|")

    def tcol(c, k, pre="all_"):
        if c.get(f"{pre}{k}_mean"):
            return f"{c[f'{pre}{k}_mean']} ± {c[f'{pre}{k}_sd']} {c[f'{pre}{k}_ci95']}"
        if c.get(f"{pre}{k}_censored"):
            d = json.loads(c[f"{pre}{k}_censored"])
            return f"값 {d['값 있는 run']}개 {d['값']}, 나머지 중도절단/해당 없음" if d["값 있는 run"] else "중도절단/해당 없음"
        return c.get(f"{pre}note", "")
    for cell, c in C.items():
        if c["bundle"] != "1":
            continue
        sr = " (in-place)" if ("Stop-restart" in cell and ("-q3-" in cell or "-q5-" in cell)) else ""
        A(f"| {short(cell)}{sr} | {c['all_n']}{' (n<5)' if c['all_n_flag'] else ''} | {c['all_recovered']} {c['all_recovered_wilson95']} | "
          f"{tcol(c, 'persist_from_fv_s')} | {tcol(c, 'persist_from_rate_s')} | {tcol(c, 'search_s')} | {tcol(c, 'stab_s')} | "
          f"{c.get('all_miss_rate_mean', '')} | {c['paths']} | {'같음' if c['all_vs_first_same'] == 'True' else '다름 (아래)'} |")
    A("\n첫 시도가 유효였던 run만의 값이 다른 cell:\n")
    for cell, c in C.items():
        if c["bundle"] == "1" and c["all_vs_first_same"] != "True":
            A(f"- {short(cell)}: n {c['first_n']}, 복구 {c['first_recovered']} {c['first_recovered_wilson95']}, "
              f"지속시간 (첫 위반부터) {tcol(c, 'persist_from_fv_s', 'first_')}, miss rate {c.get('first_miss_rate_mean', '')}.")
    # 10. common window
    A("\n## 10. 공통 구간 지표 (cell 평균, 구간 안의 판정별 run 수)\n")
    cw = json.load(open(os.path.join(CAMP, "common_window.json")))["scenarios"]
    by_s = defaultdict(list)
    for cell, c in C.items():
        if c["bundle"] in ("1", "3"):
            by_s[c["scenario"]].append(c)
    for sc, cs in by_s.items():
        A(f"\n### {sc} (W = {cw[sc]['W_s']} s)\n")
        A("| cell | n | foreground miss | 위반 시간 (s) | 위반 적분 | LLM 완료 token/s | 판정별 run 수 | 지속시간 (t_recover_common − t0) |")
        A("|---|---|---|---|---|---|---|---|")
        for c in cs:
            A(f"| {short(c['cell'])} | {c['all_n']} | {c.get('all_miss_common_mean', '')} | {c.get('all_viol_time_common_mean', '')} | "
              f"{c.get('all_viol_integral_common_mean', '')} | {c.get('all_llm_tps_common_mean') or '해당 없음'} | "
              f"{c['all_common_verdicts']} | {tcol(c, 'dur_common')} |")
    gaps = [(r["run_id"], json.loads(r["gaps_common"])) for r in V if r.get("gaps_common") and json.loads(r["gaps_common"])]
    A(f"\n행이 2 s 넘게 빈 곳이 있는 run: {len(gaps)}개. 길이의 최댓값 {max((max(g) for _, g in gaps), default=None)} s. Run별 값은 per_run.csv `gaps_common`.")
    A("\n관측 부족인 run: " + (", ".join(r["run_id"] for r in V if r["verdict_common"] == "관측 부족") or "없음") + ".")
    # 9. config vs observed
    A("\n## 9. 설정값과 관측값\n")
    A("- 설정값: T_v 3 s, N_cand 5, 설정된 후보 시간 20 s (마지막 후보 45 s). N_cand 7 run은 cand_1..6 20 s, cand_7 45 s.\n")
    A("| 전환 종류 | 개수 | 최솟값 (s) | 중앙값 (s) | 관측된 최댓값 (s) |\n|---|---|---|---|---|")
    A(f"| vision hot-swap (view별 apply) | {mmm([f(t['delta_s']) for t in T if t['kind'] == 'vision_hot_swap'])} |")
    dirs = defaultdict(list)
    for t in T:
        if t["kind"] in ("llm_move", "llm_move_revert"):
            dirs[(t["kind"], t["llm_from"], t["llm_to"])].append(f(t["delta_s"]))
    for (k, a, b), xs in sorted(dirs.items()):
        A(f"| {'LLM 이동 (revert)' if k == 'llm_move_revert' else 'LLM 이동'} {a} → {b} (bg.sync) | {mmm(xs)} |")
    A(f"| LLM child 정지, CPU에서 (apply_start → apply_done) | {mmm([f(t['delta_s']) for t in T if t['kind'] in ('llm_stop', 'run_end') and t['scope'] == 'bg' and t['llm_from'] == 'cpu'])} |")
    A(f"| LLM child 정지, GPU에서 | {mmm([f(t['delta_s']) for t in T if t['kind'] in ('llm_stop', 'run_end') and t['scope'] == 'bg' and t['llm_from'] == 'gpu'])} |")
    A(f"| LLM child 정지, NPU에서 | {mmm([f(t['delta_s']) for t in T if t['kind'] in ('llm_stop', 'run_end') and t['scope'] == 'bg' and t['llm_from'] == 'npu'])} |")
    A(f"| revert (revert_start → revert_done) | {mmm([f(t['delta_s']) for t in T if t['kind'] == 'revert' and t['scope'] == 'run'])} |")
    A(f"| Stop-restart 정지 (유실 있는 view) | {mmm([f(t['delta_s']) for t in T if t['kind'] == 'restart'])} |")
    A("\n'none → 장치' 는 run 시작 때의 첫 load다. 'none → 장치' 가 아닌 이동은 이전 child의 정지를 포함한다.\n")
    A("후보 시간 (설정된 값과 실제 경과, 건너뛴 후보 제외, 다음 후보의 apply_start까지):\n")
    A("| 설정된 후보 시간 (s) | 개수 | 실제 최솟값 | 실제 중앙값 | 실제 최댓값 |\n|---|---|---|---|---|")
    seen, ct = set(), defaultdict(list)
    for t in T:
        key = (t["run_id"], t["attempt"], t["phase"])
        if t["cand_configured_s"] and key not in seen and t["phase"].startswith("cand_"):
            seen.add(key)
            ct[t["cand_configured_s"]].append(f(t["cand_actual_s"]))
    for k, xs in sorted(ct.items(), key=lambda kv: float(kv[0])):
        if any(x is not None for x in xs):
            A(f"| {k} | {mmm(xs)} |")
    A("\n실제 경과가 비어 있는 후보 (마지막 후보, 확정 뒤) 는 개수에서 빠진다.")
    # LLM per device
    A("\n## LLM 처리량 (장치별, 유효 run)\n")
    dev = defaultdict(lambda: {"calls": 0, "y3": [], "ms": []})
    nodec = all((c["decode_tps"] or "") == "" for c in CALLS)
    for c in CALLS:
        if (c["run_id"], c["attempt"]) not in vk:
            continue
        d = dev[c["device"]]
        d["calls"] += 1
        tm = f(c["total_ms"])
        d["ms"].append(tm)
        if nodec and tm:
            d["y3"].append(int(c["n_out"]) / (tm / 1000))
        elif not nodec and f(c["decode_tps"]) is not None:
            d["y3"].append(f(c["decode_tps"]))
    tps = defaultdict(list)
    for r in V:
        if r.get("llm_per_device"):
            for k, v in json.loads(r["llm_per_device"]).items():
                if v.get("tps") is not None:
                    tps[k].append(v["tps"])
    A(f"y3 정의: {'정의 다름 (prefill 포함): 호출별 n_out / 호출 길이. decode_tps가 모든 호출에서 비어 있다' if nodec else '학습 정의 (decode_tps)'}.\n")
    A("| 장치 | 호출 수 | y3 호출 평균 (token/s) | 호출 길이 중앙값 (ms) | 완료 token/s (run별, 장치에 머문 시간 기준): run 수 / 최솟값 / 중앙값 / 최댓값 |\n|---|---|---|---|---|")
    for k, d in sorted(dev.items()):
        A(f"| {k} | {d['calls']} | {fmt(st.mean(d['y3']), 2)} | {fmt(st.median([x for x in d['ms'] if x]), 0)} | {mmm(tps.get(k, []), 2).replace(' | ', ' / ')} |")
    # xfer_lost
    A("\n## 전환 중 유실 (xfer_lost) 의 분포 (유효 run)\n")
    A("| 전환 종류 | 전환 수 | 유실 합 | 유실 > 0 인 전환 수 | 최댓값 |\n|---|---|---|---|---|")
    xk = defaultdict(list)
    for t in T:
        if (t["run_id"], t["attempt"]) in vk and t["xfer_lost"] not in ("", None):
            xk[t["kind"]].append(int(float(t["xfer_lost"])))
    for k, xs in sorted(xk.items()):
        A(f"| {k} | {len(xs)} | {sum(xs)} | {sum(1 for x in xs if x > 0)} | {max(xs)} |")
    tot_x = sum(int(r["final_xfer_lost"]) for r in V if r.get("final_xfer_lost"))
    A(f"\n[ACCT_FINAL] 의 xfer_lost 합 (유효 run): {tot_x}.")
    # pre_service
    A("\n## 검증이 서비스 시작보다 먼저 시작한 양 (pre_service_s)\n")
    seen, ps = set(), []
    for t in T:
        key = (t["run_id"], t["attempt"], t["phase"])
        if (t["run_id"], t["attempt"]) in vk and t["pre_service_s"] not in ("", None) and key not in seen:
            seen.add(key)
            ps.append(f(t["pre_service_s"]))
    A(f"- 검증 창이 있는 후보 {len(ps)}개. > 0 인 것 {sum(1 for x in ps if x > 0)}개. 중앙값 {fmt(st.median(ps))} s, 최댓값 {fmt(max(ps))} s.")
    rs_ = [f(r["pre_service_s_sum"]) for r in V if r.get("pre_service_s_sum") not in ("", None)]
    A(f"- Run별 합 (`pre_service_s_sum`): run {len(rs_)}개, 최댓값 {fmt(max(rs_))} s.")
    # controller
    A("\n## Controller가 켜지는 시각 (run별 값의 cell 요약)\n")
    A("| cell | run 수 | controller_active − rate_change (s): 최솟값 / 중앙값 / 최댓값 | controller_active − 첫 위반 (s): 최솟값 / 중앙값 / 최댓값 |\n|---|---|---|---|")
    byc = defaultdict(list)
    for r in V:
        if r.get("t_controller_active"):
            byc[r["cell"]].append(r)
    for cell, rs in byc.items():
        a = [f(r["t_controller_active"]) - f(r["t_rate_change"]) for r in rs if r.get("t_rate_change")]
        b = [f(r["t_controller_active"]) - f(r["t_first_violation"]) for r in rs if r.get("t_first_violation")]
        A(f"| {short(cell)} | {len(rs)} | {mmm(a, 2).split(' | ', 1)[1].replace(' | ', ' / ')} | {mmm(b, 2).split(' | ', 1)[1].replace(' | ', ' / ')} |")
    A(f"\ncontroller_active가 없는 유효 run: {sum(1 for r in V if not r.get('t_controller_active'))}개 (trigger가 없는 method).")
    # fv before
    A("\n## 첫 위반이 부하 증가보다 앞선 run (fv_before_rate_change)\n")
    fvb = Counter(r["cell"] for r in V if r["fv_before_rate_change"] == "True")
    tot = Counter(r["cell"] for r in V)
    A(f"- 유효 run {len(V)}개 가운데 {sum(fvb.values())}개.")
    A("- Cell별 (bundle 1, 3): " + "; ".join(f"{short(c)} {fvb[c]}/{tot[c]}" for c in tot if fvb[c] and not c.startswith("B2")) + ".")
    b2f = sum(v for c, v in fvb.items() if c.startswith("B2"))
    A(f"- 전수 측정: {b2f}/{sum(v for c, v in tot.items() if c.startswith('B2'))}.")
    # arrival
    A("\n## 실험의 실제 도착 rate와 묶음 도착 (feeder_cfg, post_load 구간)\n")
    vr = {(r["run_id"], r["attempt"]): r["scenario"] for r in V}
    ar = defaultdict(lambda: defaultdict(list))
    for x in LD:
        k = (x["run"], x["attempt"])
        if k in vr and x["segment"] == "post_load" and x["n_copies_cfg"]:
            ar[vr[k]][x["view"]].append((f(x["set_rate_cfg"]), int(x["n_copies_cfg"]), f(x["ratio_cfg"])))
    A("| scenario | view | 설정 rate (feeder_cfg, 구간 평균) 최솟값–최댓값 | n_copies | 도착 비 (feeder_cfg) 최솟값–최댓값 |\n|---|---|---|---|---|")
    for sc, d in sorted(ar.items()):
        for v, xs in sorted(d.items()):
            A(f"| {sc} | {v} | {min(x[0] for x in xs)}–{max(x[0] for x in xs)} | {sorted(set(x[1] for x in xs))} | "
              f"{min(x[2] for x in xs)}–{max(x[2] for x in xs)} |")
    # 6 load
    A("\n## 6. 부하의 판정\n")
    A("L1 (묶음 1, 같은 scenario의 method 사이, view별 post_load 도착 비의 최대 − 최소):\n")
    A("| scenario | view | feeder_cfg 기준 | n | 판정 | schedule 기준 |\n|---|---|---|---|---|---|")
    for sc, d in LC["L1_cfg"].items():
        for v, x in d.items():
            A(f"| {sc} | {v} | {x['max_minus_min']} | {x['n']} | {x['판정']} | {LC['L1_schedule_basis'][sc][v]} |")
    A(f"\nL2 (도착 비 < 0.95 인 run, view, feeder_cfg 기준, post_load): {len(LC['L2_below_0.95'])}개.")
    A(f"\nL3 (한 run 안 같은 view, 같은 rate 구간 사이): 판정한 run {LC['L3_runs']}개, '배치와 무관' 이 아닌 run {len(LC['L3_fail'])}개.\n")
    for x in LC["L3_fail"]:
        A(f"- {x['run']} {x['view']} rate {x['rate']}: 차 {x['diff']} > 허용 {x['thr']} ({x['segs']})")
    # 5 comparisons
    A("\n## 5. 비교 대상, shedding, N_cand\n")

    def runrows(cell, cols):
        rs = sorted([r for r in V if r["cell"] == cell], key=lambda r: r["run_id"])
        A("| run | " + " | ".join(c[1] for c in cols) + " |\n|---|" + "---|" * len(cols))
        for r in rs:
            A(f"| {r['run_id'].split('-')[-1]} | " + " | ".join(str(r.get(c[0]) or "") for c in cols) + " |")
    base = [("path", "경로"), ("committed", "확정"), ("reverted_to", "복귀"), ("k_evaluated", "k"), ("E2_s", "E2"),
            ("E3_s", "E3"), ("recovery", "복구"), ("persist_from_fv_s", "지속시간 (첫 위반)"), ("miss_rate", "miss"),
            ("verdict_common", "공통 판정"), ("miss_common", "miss (공통)"), ("llm_tps_common", "LLM token/s (공통)")]
    for cell, lab in (("B3-q3-random", "순위 없는 탐색 Q3"), ("B3-q5-random", "순위 없는 탐색 Q5"),
                      ("B3-q3-BoundGuard-condA-n5", "N_cand 5 (Q3, 조건 A)"), ("B3-q3-BoundGuard-condA-n7", "N_cand 7 (Q3, 조건 A)"),
                      ("B3-q13gpu-oracle-direct", "Oracle-direct Q1.3 GPU"), ("B3-q13gpu-oracle-first", "Oracle-first Q1.3 GPU"),
                      ("B3-q13npu-oracle-direct", "Oracle-direct Q1.3 NPU"), ("B3-q13npu-oracle-first", "Oracle-first Q1.3 NPU"),
                      ("B3-q3-oracle-direct", "Oracle-direct Q3"), ("B3-q3-oracle-first", "Oracle-first Q3"),
                      ("B3-q5-oracle-direct", "Oracle-direct Q5"), ("B3-q5-oracle-first", "Oracle-first Q5")):
        A(f"\n### {lab} (`{cell}`)\n")
        runrows(cell, base)
    A("\n### 고정 기본 배치 (all-CPU, 전수 측정의 cccc run)\n")
    for sc in ("q3", "q5"):
        A(f"\n{sc}:\n")
        runrows(f"B2-{sc}-exh-cccc", [("slo_verdict", "SLO 판정"), ("recovery", "복구"), ("miss_rate", "miss"),
                                      ("verdict_common", "공통 판정"), ("miss_common", "miss (공통)"),
                                      ("llm_tps_common", "LLM token/s (공통)")])
    A("\n### Shedding (C3 NPU 0.70, BoundGuard)\n")
    sh = [("path", "경로"), ("shed_criterion", "기준"), ("shed_Q", "Q"), ("shed_mu", "μ̂"), ("shed_lam", "λ̂"),
          ("shed_D", "D (s)"), ("shed_activate", "발동"), ("shed_judge_V", "판정 때 V"), ("shed_planned_epoch", "예정 판정 시각"),
          ("shed_judge_epoch", "실제 판정 시각"), ("shed_first_drop_epoch", "첫 policy drop"), ("persist_from_fv_s", "위반 지속시간"),
          ("recovery", "복구"), ("miss_rate", "miss"), ("final_policy", "policy drop"), ("final_qfull", "queue-full drop"),
          ("final_incomplete", "종료 시 미완료")]
    for cell in ("B3-c3npu070-BoundGuard-shedon", "B3-c3npu070-BoundGuard-shedoff"):
        A(f"\n`{cell}`:\n")
        runrows(cell, sh)
    # revert
    A("\n## Revert로 끝난 run\n")
    rv = [r for r in V if r["path"] == "revert"]
    A(f"- {len(rv)}개. revert_placement: {dict(Counter(r['revert_placement'] for r in rv))}. "
      f"revert_llm_move_needed: {dict(Counter(r['revert_llm_move_needed'] for r in rv))}.")
    A(f"- LLM이 이동한 revert의 `bg.sync` 길이 (s): {mmm([f(r['revert_bg_sync_s']) for r in rv if r['revert_llm_move_needed'] == '예'])} (개수 | 최솟값 | 중앙값 | 최댓값).")
    A(f"- 예정 끝보다 실제 마지막 행이 늦은 양 (s): {mmm([f(r['last_minus_planned_s']) for r in rv])}.")
    A(f"- Revert 뒤 안정화 (t_recover − revert_done, s): {mmm([f(r['stab_after_revert_s']) for r in rv])}; 복구 못 한 revert run {sum(1 for r in rv if r['recovery'] != '복구')}개.")
    A(f"- 보류 cell: {'없음 (불일치나 확인 불가가 없다)' if all(r['revert_placement'] == '일치' for r in rv) else '있음'}.")
    # exit codes
    A(f"\n종료 코드: 모든 시도 {len(P)}개가 {dict(Counter(r['executor_rc'] for r in P))}.")
    A(f"\n행 단위 계정 초과 (`acct_row_exceed_n` > 0) 인 유효 run: {sum(1 for r in V if (f(r['acct_row_exceed_n']) or 0) > 0)}개.")
    open(os.path.join(HERE, "report_tables.md"), "w").write("\n".join(out) + "\n")
    print("report_tables.md", len(out), "lines")


if __name__ == "__main__":
    main()
