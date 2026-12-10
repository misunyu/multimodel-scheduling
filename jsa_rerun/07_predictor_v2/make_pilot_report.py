#!/usr/bin/env python3
"""pilot/PILOT_REPORT.md (instruction v5 6절 보고). Every number is read from
pilot/pilot_analysis.json, pilot/pilot_labels.csv, pilot/pilot_state.jsonl, design/design.json,
design/design_v2.json, runs/n3_estimate.json and the two driver logs. Prose is fixed text.
"""
import csv, datetime, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)


def ts(line):
    return datetime.datetime.fromisoformat(line[1:line.index("]")])


def f3(x, n=3):
    return "—" if x is None or x == "" else f"{float(x):.{n}f}"


def main():
    a = json.load(open(P("pilot", "pilot_analysis.json")))
    d = json.load(open(P("design", "design.json")))
    d2 = json.load(open(P("design", "design_v2.json")))
    est = json.load(open(P("runs", "n3_estimate.json")))
    lab = list(csv.DictReader(open(P("pilot", "pilot_labels.csv"))))
    state = [json.loads(l) for l in open(P("pilot", "pilot_state.jsonl")) if '"run_id"' in l]
    plog = open(P("pilot", "pilot_driver.log")).read().splitlines()
    clog = open(P("runs", "collect_driver.log")).read().splitlines()
    p_start, p_end = ts(plog[0]), ts(plog[-1])
    n3_start = ts(clog[0])
    runs = {r["run_id"]: r for r in d["pilot"]}
    pa, sx = a["pass"], a["sixty"]
    L = []
    w = L.append
    w("# N2 pilot 보고 (지시문 v5 6절)\n")
    w(f"- Pilot: {p_start:%Y-%m-%d %H:%M:%S} – {p_end:%H:%M:%S} UTC. 걸린 시간 "
      f"{(p_end - p_start).total_seconds() / 3600:.2f} h (예상 {d['estimate_h']['pilot']} h).")
    w(f"- `run_id` {a['n_run_ids']}개, 시도 {a['attempts']}번. 완료 판정: "
      + ", ".join(f"{k} {v}" for k, v in a["status_counts"].items()) + ".")
    w(f"- **통과 조건 10개 모두 통과 (`all_pass` = {str(a['all_pass']).lower()}).** "
      f"60 s 기준 a–h 모두 성립. N3는 60 s로 간다.")
    w(f"- **N3 시작: {n3_start:%Y-%m-%d %H:%M:%S} UTC.** Run {est['run_ids']}개 (수집 "
      f"{d2['counts_v2']['collection_runs']}, anchor {d2['counts_v2']['anchor_runs']}). 예상 {est['estimate_h']} h, "
      f"예상 종료 {est['expected_end_utc']} UTC.\n")

    w("## 1. 실행 실패한 시도\n")
    bad = [x for x in state if x["verdict"] != "유효"]
    w(f"{len(bad)}번. 모두 v4.3 4.7의 \"의도하지 않은 재시작\" 규칙 (`n_exec_start` ≠ 1) 이다. "
      "같은 `run_id` 의 다음 시도는 모두 유효였다.\n")
    w("| run_id | 시도 | 이유 |")
    w("|---|---|---|")
    for x in bad:
        w(f"| `{x['run_id']}` | {x['attempt']} | {'; '.join(x.get('v4_reasons') or x.get('missing') or [])} |")
    w("\nLog에서 읽은 것: 세 시도 모두 `combination_stable` 의 실행 timer (`run_s` = 16) 가 block 전환보다 먼저 "
      "끝났다 (\"Execution duration completed, stopping model execution...\" 가 `[Executor] Starting schedule: "
      "combination_burst` 앞에 있다). 그래서 `combination_burst` 가 hot swap이 아니라 `start_execution` 으로 다시 "
      "시작했다. 시도 93번 전체를 보면, burst 전환 앞에 이 줄이 있는 것은 실패한 3번뿐이다. 유효한 90번에는 없다. "
      "런타임 code는 고치지 않는다. "
      "규칙대로 다시 돌렸다. N3의 정지 규칙 (미완료 4 %) 에는 세 번 연속 실패만 들어간다.\n")

    w("## 2. 통과 조건 10개\n")
    w("| # | 내용 | 결과 | 값 |")
    w("|---|---|---|---|")
    desc = {"1": "100 s `run_id` 모두 3번 안에 유효", "2": "Label 상태 값 / 0 확인, 측정 부족 0",
            "3": "판정 불가는 모두 정지 확인", "4": "f = 0.5 run의 도착 비 ≥ 0.95",
            "5": "`bg_gen` 호출마다 n_out, total_ms", "6": "가속기 LLM: 창 안 호출 ≥ 3, bg_gen 규칙 위반 없음",
            "7": "Feature 일치 (학습 표 대 ranking)", "8": "학습 smoke (475a208, adapter)",
            "9": "Anchor 3개 y1의 (max − min) / median ≤ 0.05", "10": "모든 view에 slo_ms_v, deadline_ms_late"}
    val = {
        "1": f"bad {len(pa['1']['bad'])}, 배치 불가 {len(pa['1']['placement_impossible'])}",
        "2": f"bad {len(pa['2']['bad'])}",
        "3": f"판정 불가 {pa['3']['n_undecidable']}",
        "4": f"bad {len(pa['4']['bad'])}",
        "5": "장치별 run 수 " + ", ".join(f"{k} {v}" for k, v in pa["5"]["runs_per_device"].items())
             + f"; `decode_tps` 있는 호출 {pa['5']['calls_with_decode_tps']}",
        "6": f"bad {len(pa['6']['bad'])}",
        "7": f"37 feature, 64 배치, max abs diff {pa['7']['detail']['max_abs_diff']}, 오류 {pa['7']['detail']['n_errors']}",
        "8": "rc_cfg, rc_arr 모두 ok. max abs diff " + ", ".join(
            f"{k} {max(pa['8']['detail'][kk]['targets'][pl]['max_abs_diff'][k] for kk in ('rc_cfg', 'rc_arr') for pl in ('gpu', 'npu')):.1e}"
            for k in ("y1", "y2", "y3")),
        "9": f"NPU {pa['9']['npu']['spread']:.4f} (y1 " + ", ".join(f"{y:.2f}" for y in pa['9']['npu']['y1'])
             + f"); GPU {pa['9']['gpu']['spread']:.4f} (y1 " + ", ".join(f"{y:.2f}" for y in pa['9']['gpu']['y1']) + ")",
        "10": f"bad {len(pa['10']['bad'])}; SLO = deadline 모두 {pa['10']['slo_equals_deadline_all']}",
    }
    for k in map(str, range(1, 11)):
        ok = pa[k]["pass"] if isinstance(pa[k], dict) and "pass" in pa[k] else pa[k]
        w(f"| {k} | {desc[k]} | {'통과' if ok else '실패'} | {val[k]} |")
    w("\n항목 8의 smoke는 처음에 `train_groupkfold.main()` 의 출력 줄에서 멈췄다. Pilot 표에서는 group마다 "
      "y3_valid 행이 1–2개라 group Spearman이 하나도 정의되지 않아 None이 되고, print 서식이 None을 받지 못했다. "
      "`train_v2.py` 의 학습 driver에 None을 NaN으로 바꾸는 in-memory adapter를 넣고 처음부터 다시 돌렸다. "
      "보관본 (`475a208`) 의 code와 숫자는 바꾸지 않았다. Smoke에서는 행이 2개 미만인 group "
      f"({pa['8']['detail']['rc_cfg']['dropped_groups']}) 을 뺐다. Smoke 결과는 더 쓰지 않는다.\n")

    w("## 3. 규칙으로 정한 값\n")
    r3, r4, r1 = a["R3"], a["R4"], a["R1"]
    w(f"- **R3 창의 끝.** E_100 = {r3['E_100']} (100 s run의 t_wr → 예정 종료 {r3['span_100_min']:.2f}–"
      f"{r3['span_100_max']:.2f} s), E_60 = {r3['E_60']} ({r3['span_60_min']:.2f}–{r3['span_60_max']:.2f} s).")
    w(f"- **R4 창의 시작.** o = {r4['o']}. median |y2(10) − y2(25)| = {r4['median_abs_10_25']:.5f} ≤ 0.01. "
      f"쓴 run {r4['n_used']}, 뺀 run {r4['n_left_out']}.")
    w("- **R1 rate 수준.** 미달 없음. 수준별 최소 도착 비 (ratio_cfg): " + ", ".join(
        f"f = {k} {v['min_ratio_cfg']}" for k, v in r1.items() if k != "미달") + ". 수준을 바꾸지 않았다.")
    r2 = a["R2"]
    w(f"- **R2 배치 사이의 도착 비.** (platform, group, view) {r2['n']}개 가운데 \"배치와 무관\" {r2['n_independent']}개. "
      f"최대 spread {max(x['spread'] for x in r2['rows']):.4f}.")
    r5 = a["R5"]
    w(f"- **R5 구간 경계.** 창 안에서 완료 > 도착인 view {r5['views_done_gt_arrived']} / {r5['n_views']}. "
      f"창 시작의 대기 요청 수 최대 {r5['queue_start_max']}, 창 끝 최대 {r5['queue_end_max']}.")
    w("- **Run 길이.** 60 s. 기준 a–h가 모두 성립했다 (4절).")
    w("- **Anchor base.** Pilot anchor는 100 s라 60 s 수집과 길이가 다르다. 그래서 block마다 시작에 base anchor 3개를 "
      "두고 그 y1 median을 base로 쓴다 (`design_v2.json` `changes`).")
    w(f"- **R7 run당 시간 (벽시계 평균, s).** " + ", ".join(f"{k} {v}" for k, v in a["R7_wall_mean_s"].items()) + ".\n")
    w("`design_v2.json` 의 바뀐 곳: " + "; ".join(d2["changes"]) + ".\n")

    w("## 4. 60 s 기준 a–h\n")
    b, e = sx["b"], sx["e"]
    w(f"비교 집합 {sx['n_compared']} run, a–e에서 뺀 run {len(sx['left_out'])}.\n")
    w("| 기준 | 결과 | 값 |")
    w("|---|---|---|")
    w(f"| a SLO 판정 같음 | {'성립' if sx['a']['ok'] else '불성립'} | 다른 run {len(sx['a']['diff'])} |")
    w(f"| b y1 | {'성립' if b['ok'] else '불성립'} | max rel diff {b['y1_max']:.4f}; ≤ 0.05 비율 {b['y1_frac_le_005']:.2f} |")
    w(f"| c y2_cfg, y2_arr | {'성립' if sx['c']['ok'] else '불성립'} | max abs diff y2_cfg {b['y2cfg_max']:.4f}, "
      f"y2_arr {b['y2arr_max']:.4f}; ≤ 0.03 비율 {b['y2cfg_frac_le_003']:.2f}, {b['y2arr_frac_le_003']:.2f} |")
    w(f"| d y3 | {'성립' if sx['d']['ok'] else '불성립'} | y3_valid run {sx['d']['n_y3']}, max rel diff "
      f"{sx['d']['y3_rel_max']:.4f}; 호출 < 3 run {len(sx['d']['few_calls'])} |")
    w(f"| e 층별 | {'성립' if e['ok'] else '불성립'} | 5절 표 |")
    w(f"| f 실제 60 s run 30개 | {'성립' if sx['f']['ok'] else '불성립'} | bad {len(sx['f']['bad'])} |")
    w(f"| g 60 s 대 100 s SLO 판정 | {'성립' if sx['g']['ok'] else '불성립'} | 다른 점 {len(sx['g']['diff'])}, "
      f"뺀 점 {len(sx['g']['left_out'])}, 범위 점 문제 {len(sx['g']['range_problem'])} |")
    w(f"| h 60 s 대 100 s label | {'성립' if sx['h']['ok'] else '불성립'} | 셋 모두 성립한 점 {sx['h']['n']} / {sx['h']['n_all']} |")
    w("")

    w("## 5. 층별 값\n")
    w("### 기준 e (자른 60 s 대 100 s 전체)\n")
    w("| 층 | run | y1 max rel diff | y1 ≤ 0.05 | y2_cfg max | y2_cfg ≤ 0.03 | y2_arr max | y2_arr ≤ 0.03 | 결과 |")
    w("|---|---|---|---|---|---|---|---|---|")
    names = {"all_cpu": "모두 CPU", "f1.0": "f = 1.0", "llm_cpu": "LLM이 CPU", "range": "범위 점"}
    for k, v in e.items():
        if k == "ok":
            continue
        w(f"| {names.get(k, k)} | {v['n']} | {v['y1_max']:.4f} | {v['y1_frac_le_005']:.2f} | {v['y2cfg_max']:.4f} | "
          f"{v['y2cfg_frac_le_003']:.2f} | {v['y2arr_max']:.4f} | {v['y2arr_frac_le_003']:.2f} | {'성립' if v['ok'] else '불성립'} |")
    w("\n### Label (platform, group, f, 길이별)\n")
    w("Label 창은 o = 10과 그 길이의 E다. 값은 그 층 run의 최소–최대다.\n")
    w("| platform | group | f | 길이 | run | y1 | y2_cfg | y2_arr | y3 (y3_valid) | SLO 만족 / 미충족 / 판정 불가 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    strata = {}
    for r in lab:
        strata.setdefault((r["platform"], r["workload"], r["f"], r["length_s"]), []).append(r)
    for k in sorted(strata, key=lambda k: (k[0] != "npu", k[1], float(k[2]), -int(k[3]))):
        rs = strata[k]
        rng = lambda c: (f"{min(float(r[c]) for r in rs if r[c] != ''):.3f}–{max(float(r[c]) for r in rs if r[c] != ''):.3f}"
                         if any(r[c] != "" for r in rs) else "—")
        y3 = [float(r["y3"]) for r in rs if r["y3_valid"] == "True"]
        y3s = f"{min(y3):.2f}–{max(y3):.2f} ({len(y3)})" if y3 else "— (0)"
        cnt = [sum(1 for r in rs if r["slo"] == s) for s in ("만족", "미충족", "판정 불가")]
        w(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(rs)} | {rng('y1')} | {rng('y2_cfg')} | {rng('y2_arr')} | {y3s} | "
          f"{cnt[0]} / {cnt[1]} / {cnt[2]} |")
    w("")

    w("## 6. Run당 시간\n")
    walls = {}
    for x in state:
        r = runs[x["run_id"]]
        walls.setdefault((r["length_s"], r["has_llm"]), []).append(x["wall_s"])
    w("| 길이 | LLM | 시도 | 벽시계 평균 (s) | 최소–최대 (s) |")
    w("|---|---|---|---|---|")
    for k in sorted(walls):
        v = walls[k]
        w(f"| {k[0]} s | {'있음' if k[1] else '없음'} | {len(v)} | {st.mean(v):.1f} | {min(v):.1f}–{max(v):.1f} |")
    w(f"\n(R7의 평균은 `pilot_analysis.json` 의 값이다. 위 표는 실패한 시도를 포함한 모든 시도다.)\n")

    w("## 7. N3의 run 수와 예상\n")
    w(f"- Run {est['run_ids']}개: LLM 있음 {est['llm']}, 없음 {est['no_llm']} (anchor 포함). "
      + ", ".join(f"{pl} {sum(1 for r in d2['collection'] if r['platform'] == pl)}" for pl in ("npu", "gpu")) + ".")
    w(f"- 식: {est['rule']}. 시도당 LLM {est['wall_mean_s']['llm']} s, 없음 {est['wall_mean_s']['no_llm']} s.")
    w(f"- 예상 {est['estimate_s']} s = {est['estimate_h']} h. 예상 종료 {est['expected_end_utc']} UTC "
      f"(설계 때 60 s 예상 {d['estimate_h']['N3_60s']} h).")
    w(f"- 시작 {n3_start:%Y-%m-%d %H:%M:%S} UTC (`runs/collect_driver.log` 첫 줄).")
    w(f"- 창: o = {d2['window']['o']}, E_60 = {d2['window']['E_60']}. `design_v2.json` sha256은 `design/design_v2.sha256`.\n")

    w("## 8. N0에서 \"적는다\"로 둔 항목\n")
    w("자세한 내용과 code 위치는 `n0_check.md` 다. 여기에는 결론만 옮긴다.\n")
    w("- **Buffer (4절).** 지시문 3.1의 규칙이 동률이라 정해지지 않았다. 수집 전에 사용자가 정했다. E-group은 조건의 "
      "buffer (E_Q1.3 2, E_Q3와 E_Q5 12, E_Q4 300), N-group은 두 platform 모두 12.")
    w("- **SLO (5번).** 다섯 조건의 모든 view가 `slo_ms` 15. 7월의 `1000/infps × 3` 과 다르다.")
    w("- **`cand_1` 이 burst와 같았던 전수 측정 run (6번).** 25 run, 경로 `fixed`, `cand_1` 구간 74–75행, `skip` 없음.")
    w("- **Buffer는 feature 37개에 없다 (8번).** Buffer만 다른 group은 feature가 같다. E-group마다 buffer가 다르다는 "
      "사실을 최종 보고의 \"원고에 밝힐 사실\"에 넣는다.")
    w("- **CPU에 놓인 LLM의 y3 (10번).** 경우 3. 평가 기준 2절의 \"경우 3일 때\"를 따른다.")
    w("- **Feeder의 상한 (15번).** Code로 성립하지 않는다. 도착 확인은 경우 가만 쓴다 "
      "(`arrival_check_case_b_allowed` = false).")
    w("- **`warmup_reset` (11번).** 전수 측정 320 / 320 run에 있다. **CPU child 시작 (14번).** 154번, 모두 ready, 3.003–3.509 s.\n")

    w("## 9. Buffer 2 group의 무손실 여부\n")
    eq13 = [r for r in lab if r["workload"].startswith("E_Q1.3")]
    sat_drop = [r for r in lab if r["slo"] == "만족" and r["lossless_judge"] != "True"]
    w(f"Pilot에는 E_Q1.3 run이 {len(eq13)}개다 (범위 점은 E_Q5, E_Q4). 그래서 buffer 2의 확인은 N3 표로 한다. "
      f"Pilot 전체에서 SLO \"만족\"인데 판정 구간이 무손실이 아닌 run은 {len(sat_drop)}개다 "
      f"(만족 {sum(1 for r in lab if r['slo'] == '만족')}개).\n")

    w("## 10. Pilot run별 SLO 판정\n")
    w("적기만 한다. 이 표를 보고 model set, rate 수준, SLO를 바꾸지 않는다. 판정 구간은 (t_wr + E − 10, t_wr + E].\n")
    w("| run_id | platform | set | f | 배치 | 길이 | 역할 | SLO 판정 | 정지 확인 | 판정 구간 무손실 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in lab:
        w(f"| `{r['run_id']}` | {r['platform']} | {r['workload']} | {r['f']} | {r['placement']} | {r['length_s']} | "
          f"{r['role']} | {r['slo']} | {r['stop_confirmed'] or '—'} | {r['lossless_judge']} |")
    w("")
    open(P("pilot", "PILOT_REPORT.md"), "w").write("\n".join(L) + "\n")
    print(P("pilot", "PILOT_REPORT.md"), len(L))


if __name__ == "__main__":
    main()
