#!/usr/bin/env python3
"""Render comparison.md from comparison.json + coverage_check.txt (no new computation)."""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
comp = json.load(open(HERE / "comparison.json"))
cov = {}
for ln in open(HERE / "coverage_check.txt"):
    key, _, rest = ln.partition(": ")
    cov[key.strip()] = rest.strip()

MAIN_NOTE = {
    "Q3Q6_paper_v3/cpu-gpu": "Q3, Q6", "Q5_paper_v3/cpu-npu": "Q5", "Q4_heavy4/cpu-gpu": "Q4",
    "Q4b_control_v3/cpu-gpu": "§4b", "Q1_3_persist_v3/cpu-gpu": "Q1.3 GPU (Q1.5 GPU는 B_q15)",
    "Q1_3_persist_v3/cpu-npu": "Q1.3 NPU (Q1.5 NPU는 B_q15)",
}


def short(p):
    # "yolo11s@gpu resnet50@cpu" -> "yolo11s@gpu, resnet50@cpu"
    return p.replace(" ", ", ")


def obs_summary(obs):
    g = defaultdict(list)
    for o in obs:
        if o["invalid"]:
            continue
        g[(o["kind"], o["buffer"])].append(o)
    if not g:
        return "실측 없음"
    parts = []
    for (kind, buf), os_ in sorted(g.items(), key=str):
        vs = [o["V"] for o in os_]
        tags = sorted({(o["tag"] or "untagged").split("_r")[0] for o in os_})
        k = "검증 V_postswap" if kind.startswith("validate") else "창 끝 V (94 s)"
        parts.append(f"{k}, buf {buf}: n={len(vs)}, {min(vs):g}–{max(vs):g} ({', '.join(tags)})")
    return "<br>".join(parts)


L = []
L.append("# 2.4 비교: `deploy_*` 대 `gkf_*` (offline ranking)")
L.append("")
L.append("작성 2026-12-07. 이 파일은 `render_comparison.py` 가 `comparison.json` 과 `coverage_check.txt` 에서 만들었다.")
L.append("계산은 `regen_rankings_gkf.py` (ranking) 와 `compare.py` (대조) 가 했다. α=0.3 이다.")
L.append("")
L.append("- 조건 A: `rankings/generate_rankings.py` 의 representative rate 그대로다.")
L.append("- 조건 B: 7/29 rerun failure 구간 (`combination_burst`) 의 offered rate다. 각 run의 `schedule_snapshot.yaml` 에서 읽었다.")
L.append("  - Vision은 view별 infps다. llama1b는 `GEN_FPS`=2 다.")
L.append("  - 7/29 rerun에 schedule이 없는 6개 scenario (Q1_3_steady, Q2_4b_load, Q3_mispred_1gen/2gen, Q5_npu_1gen, Q6_ablation_1gen) 는 조건 B를 계산할 수 없다.")
L.append("  - Q4는 조건 A와 B의 rate가 같다 (모두 90). 그래서 두 조건의 결과도 같다.")
L.append("  - `B_q15` 는 보조 조건이다. Q1.5 buffer sweep이 같은 ranking을 burst 41 (GPU) / 31 (NPU) 로 쓴다 (`scripts/generate_schedules.py:85-86`).")
L.append("- `deploy_*` 는 rate feature split이 0개다. 그래서 조건 A와 B의 순위가 6개 scenario 모두에서 같다 (`comparison.json` 의 `deploy_full_order`).")
L.append("- \"7/29 복구 배치\" 는 7/29 BoundGuard run이 `commit-and-stay: committed` 로 확정한 배치다. rep마다 같았다.")
L.append("")
L.append("## 판정 (β=1.0)")
L.append("")
L.append("| scenario / platform | 7/29 실험 | 조건 | Top-5 변화 | 7/29 복구 배치 (deploy 순위 → gkf 순위) |")
L.append("|---|---|---|---|---|")
for k, v in comp.items():
    for c, x in v["conditions"].items():
        if not c.endswith("b1.0"):
            continue
        rec = x["recovery_rank_change"]
        if rec is None:
            rec = "7/29 run 없음"
        L.append(f"| {k} | {MAIN_NOTE.get(k, '–')} | {c[:-5]} | {x['top5_change']} | {rec} |")
L.append("")
L.append("- \"7/29 run 없음\": 이 scenario를 쓴 7/29 rerun이 없다. 7/29 복구 배치가 정의되지 않는다.")
L.append("- Q4의 \"과거 복구 없음\": 5 rep 모두 확정 없이 `reverted to best placement 'cand_2'` 로 끝났다.")
L.append("")
L.append("## 참고: β=0.5")
L.append("")
L.append("| scenario / platform | 조건 | Top-5 변화 | 7/29 복구 배치 (deploy 순위 → gkf 순위) |")
L.append("|---|---|---|---|")
for k, v in comp.items():
    for c, x in v["conditions"].items():
        if not c.endswith("b0.5"):
            continue
        rec = x["recovery_rank_change"] or "7/29 run 없음"
        L.append(f"| {k} | {c[:-5]} | {x['top5_change']} | {rec} |")
L.append("")
L.append("## Scenario별 top-5 (β=1.0)")
L.append("")
L.append("\"실측\" 열은 기존 run (7/28–7/31 전체) 에서 같은 platform, 같은 model set, 같은 vision burst rate로 그 배치가 쓰인 기록이다.")
L.append("- \"검증 V_postswap\": `executor.log` 의 `QoS-validate … V_postswap=` 값이다.")
L.append("- \"창 끝 V (94 s)\": 그 배치가 94 s 창의 마지막 행에 걸려 있던 run의 마지막 `v_score` 다 (`aggregate_v33_campaign.py` 와 같은 창).")
L.append("- buffer (`FSRR_FRAME_BUFFER`) 가 다르면 따로 적었다. `INVALID.md` run은 뺐다.")
L.append("- llama1b의 rate는 일치 조건에 넣지 않았다. 실행기는 llama1b의 `infps` 를 읽지 않는다 (`runtime/bg_entry.py`).")
L.append("")
for k, v in comp.items():
    ws = v["working_set"]
    L.append(f"### {k}")
    L.append("")
    L.append(f"Working set: {', '.join(ws)}.")
    if v["recovery_0729"]:
        recs = sorted({(r['commit'], r['revert_best'], r['placement']) for r in v['recovery_0729']}, key=str)
        txt = "; ".join(f"commit={a} revert={b} → {short(p) if p else '없음'}" for a, b, p in recs)
        L.append(f"7/29 BoundGuard 결과 ({len(v['recovery_0729'])} run): {txt}.")
    L.append("")
    for c, x in v["conditions"].items():
        if not c.endswith("b1.0"):
            continue
        cc = c[:-5]
        L.append(f"**조건 {cc}** — rate {x['rates']}. 판정: {x['top5_change']}.")
        L.append("")
        L.append(f"Coverage: {cov.get(f'{k} {cc}', '확인 못 함')}")
        L.append("")
        L.append("| 순위 | deploy_* top-5 (score) | gkf_* top-5 (score) | gkf 배치의 deploy 순위 | gkf 배치의 실측 |")
        L.append("|---|---|---|---|---|")
        for i in range(5):
            d = x["deploy_top5"][i]; g = x["gkf_top5"][i]; m = x["gkf_top5_measured"][i]
            L.append(f"| {i+1} | {short(d['placement'])} ({d['score']}) | {short(g['placement'])} ({g['score']}) | "
                     f"{m['deploy_rank']} | {obs_summary(m['obs'])} |")
        L.append("")
L.append("## 판정하지 않은 것")
L.append("")
L.append("- 새 top-5 안에 다른 feasible 배치가 있는지는 offline ranking으로 판정할 수 없다. 판정하지 않았다.")
L.append("- 실측 열은 기존 run의 기록을 옮긴 것이다. 조건 (buffer, 실행 모드, 창) 이 run마다 다르다.")
open(HERE / "comparison.md", "w").write("\n".join(L) + "\n")
print("wrote comparison.md", len(L), "lines")
