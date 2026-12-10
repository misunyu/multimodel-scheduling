#!/usr/bin/env python3
"""Fill REPORT_v3.tmpl.md -> ../REPORT_v3.md from the stage-5 outputs.

Tables are copied verbatim from report_tables.md, oracle_final.json, order_shuffle.md,
train_range.md and paper_values.md so no number is retyped by hand.

usage: make_report_v3.py
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
JSA = os.path.dirname(HERE)


def sections(path):
    """{header line: body} for '## ' headers."""
    out, cur, buf = {}, None, []
    for ln in open(path).read().splitlines():
        if ln.startswith("## "):
            if cur:
                out[cur] = "\n".join(buf).strip()
            cur, buf = ln[3:].strip(), []
        elif cur:
            buf.append(ln)
    if cur:
        out[cur] = "\n".join(buf).strip()
    return out


def demote(txt):
    return re.sub(r"^### ", "#### ", txt, flags=re.M)


def pick(secs, prefix):
    for k, v in secs.items():
        if k.startswith(prefix):
            return v
    return f"(확인 못 함: `{prefix}` 절을 찾지 못함)"


def main():
    t = open(os.path.join(HERE, "REPORT_v3.tmpl.md")).read()
    rt = sections(os.path.join(HERE, "report_tables.md"))
    rep = {
        "SEC1": pick(rt, "1. 묶음별"),
        "SEC2": pick(rt, "2. 첫 시도"),
        "SEC3": pick(rt, "3. 주 실험"),
        "SEC5": demote(pick(rt, "5. 비교")),
        "SEC6": pick(rt, "6. 부하"),
        "SEC9": pick(rt, "9. 설정값") + "\n\n### LLM 처리량 (장치별, 두 지표)\n\n" + pick(rt, "LLM 처리량")
                + "\n\n### Revert로 끝난 run (F8)\n\n" + pick(rt, "Revert로"),
        "SEC10": demote(pick(rt, "10. 공통")),
        "CTRL": pick(rt, "Controller가"),
    }
    o = json.load(open(os.path.join(HERE, "oracle_final.json")))
    C, T2 = o["conditions"], o["table_2x2"]
    rows, r1 = [], {"1순위 만족": 0, "1순위 경계": 0, "1순위 추천 실패": 0}
    names = {"q13gpu": "Q1.3 GPU", "q13npu": "Q1.3 NPU", "q3": "Q3", "q5": "Q5", "q4": "Q4"}
    for c in ("q13gpu", "q13npu", "q3", "q5", "q4"):
        R = C[c]
        ok = [p for p in R["placements"] if p["summary"] == "만족"]
        top = next(p for p in R["placements"] if p["rank_B"] == 1)
        if R["rank1_verdict"] in r1:
            r1[R["rank1_verdict"]] += 1
        sf = ", ".join(f"{x['placement']} ({x['summary']}, {x['rank_B']}위)" for x in R["measured_S_first"])
        rows.append(f"| {names[c]} | {', '.join(p['placement'] + ' ' + str(p['n_ok']) + '/' + str(p['n_valid']) for p in ok) or '없음'} | "
                    f"{R['oracle'] or 'oracle 없음 (' + R.get('oracle_none_kind', '') + ')'} | "
                    f"{('예' if R.get('oracle_lossless') else '아니오') if R['oracle'] else '-'} | "
                    f"{top['placement']} ({top['n_ok']}/{top['n_valid']}, {top['summary']}) | {R['rank1_verdict'] or '해당 없음 (만족 배치 없음)'} | "
                    f"{R['best_rank_satisfied'] if R['best_rank_satisfied'] is not None else '없음'}"
                    f"{' (예산 밖)' if R['best_rank_out_of_budget'] else ''} | {sf} |")
    rep["ORACLE_ROWS"] = "\n".join(rows)
    rep["R1_OK"], rep["R1_B"], rep["R1_F"] = (str(r1["1순위 만족"]), str(r1["1순위 경계"]), str(r1["1순위 추천 실패"]))
    rep["S_TABLE"] = (f"| 예측 1위가 만족 | {len(T2['pred_ok']['s_ok'])} | {len(T2['pred_ok']['s_not'])} |\n"
                      f"| 예측 1위가 만족이 아님 | {len(T2['pred_not']['s_ok'])} | {len(T2['pred_not']['s_not'])} |")
    rep["S_NOT"] = "; ".join(x for a in T2 for b in T2[a] for x in T2[a][b])
    rep["P_Q3"] = f"{C['q3']['random5_prob']:.4f}"
    rep["P_Q5"] = f"{C['q5']['random5_prob']:.4f}"
    osh = open(os.path.join(HERE, "order_shuffle.md")).read().splitlines()
    keep = [l for l in osh if l.startswith("## ") or l.startswith("- 부하 증가") or l.startswith("- 주 실험 후보")
            or l.startswith("- 예측 순서에서") or l.startswith("- 무작위 순열") or l.startswith("- 예측 순서 5 run")
            or l.startswith("- 섞은 순서 5 run")]
    rep["SHUFFLE"] = "\n".join(("#### " + l[3:]) if l.startswith("## ") else l for l in keep) + \
        "\n\n- Run별 값 (순서, 경로, 확정 배치, k, E1–E3, 공통 구간 지표) 은 `order_shuffle.md` 의 표에 있다. 섞은 순서의 평균은 \"순위 정보를 쓰지 않을 때의 기대\" 로 읽는다."
    tr = open(os.path.join(HERE, "train_range.md")).read()
    m = re.search(r"## 1\. 학습 범위\n(.*?)\n### ", tr, re.S)
    rep["TRAIN"] = (m.group(1).strip() if m else "(확인 못 함)") + \
        "\n\n- 범위 안인 것: yolo11s의 burst와 후보 rate (45, 80; 학습 44.928–179.712), Q4 yolo11l과 yolo11m의 stable rate 25. 나머지는 범위 밖이다. 예: mobilenet_v2 학습 814.332–2442.996, resnet50 157.332–629.328, llama1b 설정 2 (학습 0.138–0.414), Q4 burst 90. 전체 표는 `train_range.md`."
    pv_path = os.path.join(HERE, "paper_values.md")
    if os.path.isfile(pv_path):
        pv = sections(pv_path)
        rep["SEC8"] = demote(next((v for k, v in pv.items() if "달라진" in k), "(확인 못 함: paper_values.md 에 해당 절 없음)"))
        rep["CUMDEF"] = next((v for k, v in pv.items() if "누적 위반" in k or "3.9" in k), "(확인 못 함: paper_values.md 에 해당 절 없음)")
        if "\n" in rep["CUMDEF"]:
            rep["CUMDEF"] = "\n\n" + demote(rep["CUMDEF"])
    else:
        rep["SEC8"] = rep["CUMDEF"] = "(paper_values.md 없음)"
    rep["FACTS"] = open(os.path.join(HERE, "report_facts.md")).read().strip()
    rep["UNCONF"] = open(os.path.join(HERE, "report_unconfirmed.md")).read().strip()
    rep["SEC14"] = open(os.path.join(HERE, "report_files.md")).read().strip()
    for k, v in rep.items():
        t = t.replace("{{" + k + "}}", v)
    # placeholders inside the inserted report_facts.md
    ind = lambda s: "\n".join(("   " + l) if l else l for l in s.splitlines())
    second = {"ARRIVAL": ind(pick(rt, "실험의 실제 도착")), "PRESVC": ind(pick(rt, "검증이 서비스")),
              "XFER": ind(pick(rt, "전환 중 유실")), "FVB": ind(pick(rt, "첫 위반이 부하"))}
    for k, v in second.items():
        t = t.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[A-Z0-9_]+\}\}", t)
    open(os.path.join(JSA, "REPORT_v3.md"), "w").write(t)
    print("REPORT_v3.md written; unfilled:", left)


if __name__ == "__main__":
    main()
