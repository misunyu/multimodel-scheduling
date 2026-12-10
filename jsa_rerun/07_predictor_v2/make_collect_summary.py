#!/usr/bin/env python3
"""runs/collect_summary.md (instruction v5 7절 "끝나면"). Numbers from runs/collect_state.jsonl,
runs/collect_driver.log, runs/n3_estimate.json, design/design_v2.json, tables/labels.csv,
tables/anchors.csv. Prose is fixed text.

Note: collect_n3.after() set line["anchor_deviation"] after the state line was written, so the
state file has no deviation field; the S5 check itself ran on the in-memory line. The table
below takes the deviation from tables/anchors.csv (export_labels.py, same 5 % rule and base).
"""
import collections, csv, datetime, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)


def ts(line):
    return datetime.datetime.fromisoformat(line[1:line.index("]")])


def main():
    d2 = json.load(open(P("design", "design_v2.json")))
    runs = {r["run_id"]: r for r in d2["collection"]}
    raw = [json.loads(l) for l in open(P("runs", "collect_state.jsonl"))]
    state = [x for x in raw if "run_id" in x]
    log = open(P("runs", "collect_driver.log")).read().splitlines()
    est = json.load(open(P("runs", "n3_estimate.json")))
    lab = list(csv.DictReader(open(P("tables", "labels.csv"))))
    anc = list(csv.DictReader(open(P("tables", "anchors.csv"))))
    t0, t1 = ts(log[0]), ts(log[-1])
    L = []
    w = L.append
    w("# N3 재수집 요약 (지시문 v5 7절)\n")
    w(f"- 시작 {t0:%Y-%m-%d %H:%M:%S} UTC, 끝 {t1:%Y-%m-%d %H:%M:%S} UTC. 걸린 시간 "
      f"{(t1 - t0).total_seconds() / 3600:.2f} h. 예상 {est['estimate_h']} h (끝 {est['expected_end_utc']} UTC).")
    w(f"- 마지막 줄: `{log[-1]}`. 정지 규칙 (S1–S5) 에 걸린 적 없음 (state에 `stop` 줄 "
      f"{sum(1 for x in raw if 'stop' in x)}개).")
    w(f"- 전체 시도 {len(state)}번, `run_id` {len({x['run_id'] for x in state})}개. 길이 {d2['length_s']} s. "
      f"창 o = {d2['window']['o']}, E_60 = {d2['window']['E_60']}.\n")

    w("## 1. Platform별 run 수\n")
    w("| platform | 종류 | run_id | 완료 | 미완료 | 배치 불가 | 시도 | 실행 실패 시도 |")
    w("|---|---|---|---|---|---|---|---|")
    fin = {x["run_id"]: x["run_status"] for x in state if x.get("run_status")}
    for pl in ("npu", "gpu"):
        for kind in ("수집 (LLM 있음)", "수집 (LLM 없음)", "anchor"):
            ids = [r for r, v in runs.items() if v["platform"] == pl and v["kind"] == kind]
            att = [x for x in state if x["run_id"] in set(ids)]
            c = collections.Counter(fin.get(i, "미실행") for i in ids)
            w(f"| {pl} | {kind} | {len(ids)} | {c['완료']} | {c['미완료']} | {c['배치 불가']} | {len(att)} | "
              f"{sum(1 for x in att if x['verdict'] != '유효')} |")
    w("\n배치 불가 목록: " + (", ".join(sorted(i for i, s in fin.items() if s == "배치 불가")) or "없음") + ".")
    w("미완료 목록: " + (", ".join(sorted(i for i, s in fin.items() if s == "미완료")) or "없음") + ".\n")

    w("## 2. 실행 실패한 시도\n")
    bad = [x for x in state if x["verdict"] != "유효"]
    reasons = collections.Counter(r for x in bad for r in (x.get("v4_reasons") or x.get("missing") or ["?"]))
    w(f"{len(bad)}번. 이유별:\n")
    for r, n in reasons.most_common():
        w(f"- {r}: {n}")
    per_id = collections.Counter(x["run_id"] for x in bad)
    w(f"\n실패가 있었던 `run_id` {len(per_id)}개 (실패 1번 {sum(1 for v in per_id.values() if v == 1)}개, "
      f"2번 {sum(1 for v in per_id.values() if v == 2)}개). 모두 3번 안에 유효였다.")
    pre = 0
    for x in bad:
        t = open(os.path.join(os.path.dirname(os.path.dirname(HERE)), x["run_dir"], "executor.log"),
                 errors="replace").read()
        i = t.find("Starting schedule: combination_burst")
        pre += ("Execution duration completed" in t[:i]) if i >= 0 else 0
    w(f"그 가운데 `combination_stable` 의 실행 timer 종료 줄이 burst 전환 앞에 있는 시도: {pre} / {len(bad)} "
      "(pilot 보고 1절과 같은 모양). 런타임 code는 고치지 않았다.\n")

    w("## 3. Label 상태 (완료 run, anchor 제외)\n")
    w("| label | 값 | 0 확인 | 측정 부족 |")
    w("|---|---|---|---|")
    for k in ("y1", "y2_cfg", "y2_arr"):
        c = collections.Counter(r[f"{k}_state"] for r in lab if r["completion"] == "완료")
        w(f"| {k} | {c['값']} | {c['0 확인']} | {c['측정 부족']} |")
    c3 = collections.Counter(r["y3_valid"] for r in lab if r["completion"] == "완료" and r["has_llm"] == "True")
    w(f"\ny3_valid (LLM 있는 run): True {c3['True']}, False {c3['False']}.")
    cs = collections.Counter(r["slo_verdict"] for r in lab)
    w("SLO 판정: " + ", ".join(f"{k} {v}" for k, v in cs.most_common()) + ".")
    w(f"`load_short` {sum(1 for r in lab if r['load_short'] == 'True')}개. `gap_with_done` > 0 "
      f"{sum(1 for r in lab if r['gap_with_done'] not in ('', '0'))}개. `anchor_flag` = 1 "
      f"{sum(1 for r in lab if r['anchor_flag'] == '1')}개.\n")

    w("## 4. Anchor\n")
    w("Base = block 시작의 base anchor 3개의 y1 median. 이탈 = |y1 − base| / base > 0.05.\n")
    when = {x["run_id"]: x["started_utc"] for x in state if x.get("run_status") == "완료"}
    w("| run_id | 시작 (UTC) | y1 | y2_cfg | y2_arr | y3 | base | 이탈 |")
    w("|---|---|---|---|---|---|---|---|")
    for a in anc:
        dev = "base" if a["anchor_base"] == "True" else ("이탈" if a["deviation"] == "True" else "아님")
        w(f"| `{a['run_id']}` | {when.get(a['run_id'], '')} | {float(a['y1']):.2f} | {float(a['y2_cfg']):.3f} | "
          f"{float(a['y2_arr']):.3f} | {float(a['y3']):.2f} | {float(a['base']):.2f} | {dev} |")
    w("\nState 파일의 `anchor_deviation` 은 비어 있다 (`collect_n3.py` 가 줄을 쓴 뒤에 값을 넣었다). S5 판정은 "
      "메모리의 값으로 했다. 위 표의 이탈은 `tables/anchors.csv` 의 값이다.\n")

    w("## 5. 장비 확인 기록\n")
    for x in raw:
        if "device_check" in x:
            w(f"- {x['at']} block {x['block']}: {x['device_check']} ({x['info']['nvidia-smi']}; /dev/aries0 "
              f"{x['info']['/dev/aries0']})")
    for l in log:
        if "switch/commit check" in l:
            w(f"- {l}")
    w("")
    open(P("runs", "collect_summary.md"), "w").write("\n".join(L) + "\n")
    print(P("runs", "collect_summary.md"), len(L))


if __name__ == "__main__":
    main()
