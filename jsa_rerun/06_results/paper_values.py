#!/usr/bin/env python3
"""v4.3 stage 5: paper_values.md -- manuscript values next to the December values.

Written before any value below was computed. Rules are fixed here and not changed after
seeing results (instruction v4.3 section 2 rule 12).

Inputs (read only)
  paper/main.tex                        manuscript (values copied by hand into ROWS below,
                                        with the main.tex line number)
  fig/confirmed_values.json             July values that the figures plot (ids quoted)
  docs/main_rerun_report.md section 1   July per-cell tables (7/29 campaign, 155 runs)
  jsa_rerun/03_offline/offline_report.md  Q1.5 restored-drop values (1-3)
  jsa_rerun/06_results/cells.csv, per_run.csv, transitions.csv, oracle.md, order_shuffle.md
  jsa_rerun/05_campaign/runs/<dir>/metrics.csv, executor.log   (run_dir from per_run.csv)
Output: jsa_rerun/06_results/paper_values.md (this script writes it; nothing else).

Valid runs of a cell
  per_run.csv rows with verdict == 유효. Per run_id one valid attempt; when a judge retry is
  valid it replaces the earlier one (same rule as aggregate_v43.py). "first" subset: valid
  runs with first_attempt_valid == True. The count must equal cells.csv all_n / first_n;
  a mismatch is written into the output.

Statistics
  mean, sd with n-1 (statistics.stdev), n. n < 3: per-run values only, no statistics.
  Both subsets (all valid, first-attempt valid) are computed; the first subset is printed
  only when it differs from the all subset. July "±" is pstdev (ddof 0, REPORT.md section 1);
  the two are not merged and not recomputed.

Values taken directly from cells.csv (canonical December definitions, aggregate_v43.py
docstring): recovered k/n, persist_from_fv_s, persist_from_rate_s, search_s (E2 or E3),
stab_s, L_s, k_evaluated, peak/terminal V (v_score_noreset, run-wide), miss_rate,
viol_time_common, viol_integral_common, paths.

Values computed here (all from valid runs, per cell, then mean/sd/n):
  E1_s               per_run.csv E1_s (service start of the committed candidate minus first
                     violation; v4.3 3.4). Used for the manuscript "search" (first violation
                     -> admitted placement takes effect).
  ctrl_minus_fv_s    t_controller_active - t_first_violation (per_run.csv epochs).
  v_before_rate      v_score_noreset of the last metrics.csv row with epoch_s < t_rate_change.
  hotswaps           number of executor.log lines containing "hot-swap complete" (the July
                     definition, scripts/aggregate_v33_campaign.py one_run).
  validate verdicts  executor.log "[T] ... validate_end combo=<c> verdict=<v> ... svc=<x>":
                     count per verdict; per-candidate svc mean over runs.
  transition delta   transitions.csv rows of valid runs: kind vision_hot_swap (delta_s) and
                     kind llm_move with llm_from != none (delta_s = bg.sync length), per
                     direction; n, min, median, max.
  manuscript-definition cumulative violation (3.9 check), per run on metrics.csv:
    window = rows with epoch_s - e0 < 94, e0 = epoch_s of the first row (main.tex: "a window
      fixed at 94 s for every method"; scripts/aggregate_v33_campaign.py: window from the
      first sample). A run shorter than 94 s uses all its rows (same as the July code).
    dt of a window row = min(next row epoch_s, e0 + 94) - its epoch_s; the last row of the
      run has no next row and gets dt = 0.
    cumV_tw        = sum v_score * dt                       (caption: integral of V(t) dt)
    cumV_rowsum    = sum v_score over window rows           (July code: 1 s samples -> sum)
    excess_tw      = sum max(0, v_score - 1.0) * dt         (text: "time-integrated excess
                                                              above the threshold")
    cumV_tw_nr, excess_tw_nr = the same two on v_score_noreset.
    lastV94, maxV94 = v_score of the last window row, max v_score in the window (July
      definitions of terminal and peak V in the 7/29 tables).
  Ratios (only where the manuscript prints a ratio): ratio of the cell means named in the
  row, printed as min-max over the listed pairs. The July formula of 8.3x / 8.4x is not in
  the repository; the pairs used here are written in the row.

"Changed vs 7/29" rule (section 7/29): for each bundle-1 cell, the July row of
docs/main_rerun_report.md section 1 is compared field by field with the December value of the
same field: 회복 (k/n string), persist (cells.csv persist_from_fv_s mean, or 중도절단),
종단 V (lastV94), cumV (cumV_rowsum), hot-swap (hotswaps mean), 착지 (the July table fills it
only for recovered runs: here the combination of the last metrics.csv row of each recovered
run; "—" when no run recovered). A numeric field "differs" when the December mean, rounded to the number of
decimals printed in the July table, is not equal to the July mean. 회복 and 착지 differ when
the strings differ. No other threshold. A cell is listed when any field differs.

usage: .venv/bin/python3 jsa_rerun/06_results/paper_values.py
"""
import csv, json, os, re, statistics as st, collections

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "paper_values.md")
EPS = 1.0
WIN = 94.0

# ---------------------------------------------------------------- load
cells = {r["cell"]: r for r in csv.DictReader(open(os.path.join(HERE, "cells.csv")))}
per_run = list(csv.DictReader(open(os.path.join(HERE, "per_run.csv"))))
trans = list(csv.DictReader(open(os.path.join(HERE, "transitions.csv"))))
CV = {x["id"]: x for x in json.load(open(os.path.join(REPO, "fig/confirmed_values.json")))["values"]}


def valid_runs():
    by = collections.defaultdict(list)
    for r in per_run:
        if r["verdict"] == "유효":
            by[(r["cell"], r["run_id"])].append(r)
    out = collections.defaultdict(list)
    for (cell, _), rs in by.items():
        jr = [r for r in rs if r["is_judge_retry"] == "True"]
        out[cell].append((jr or rs)[-1])
    return out


VR = valid_runs()
CHECK = []
for c, r in cells.items():
    n_all = len(VR.get(c, []))
    n_first = sum(1 for x in VR.get(c, []) if x["first_attempt_valid"] == "True")
    if str(n_all) != r["all_n"] or str(n_first) != r["first_n"]:
        CHECK.append(f"{c}: valid {n_all}/{r['all_n']}, first {n_first}/{r['first_n']}")


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- per-run computations
def run_metrics(run):
    d = os.path.join(REPO, run["run_dir"])
    rows = []
    for r in csv.DictReader(open(os.path.join(d, "metrics.csv"))):
        e, v, vn = f(r.get("epoch_s")), f(r.get("v_score")), f(r.get("v_score_noreset"))
        if e is None or v is None:
            continue
        rows.append((e, v, vn, r.get("combination", "")))
    res = {}
    if rows:
        e0 = rows[0][0]
        idx = [i for i, x in enumerate(rows) if x[0] - e0 < WIN]
        tw = rs = ex = twn = exn = 0.0
        res["last_combo"] = rows[-1][3]
        for i in idx:
            e, v, vn, _ = rows[i]
            dt = (min(rows[i + 1][0], e0 + WIN) - e) if i + 1 < len(rows) else 0.0
            tw += v * dt
            rs += v
            ex += max(0.0, v - EPS) * dt
            if vn is not None:
                twn += vn * dt
                exn += max(0.0, vn - EPS) * dt
        res.update(cumV_tw=tw, cumV_rowsum=rs, excess_tw=ex, cumV_tw_nr=twn, excess_tw_nr=exn,
                   lastV94=rows[idx[-1]][1], maxV94=max(rows[i][1] for i in idx))
        trc = f(run["t_rate_change"])
        if trc is not None:
            before = [x for x in rows if x[0] < trc]
            if before and before[-1][2] is not None:
                res["v_before_rate"] = before[-1][2]
    log = os.path.join(d, "executor.log")
    hs, ver, svc = 0, collections.Counter(), {}
    if os.path.isfile(log):
        for ln in open(log, errors="replace"):
            if "hot-swap complete" in ln:
                hs += 1
            if " validate_end " in ln and ln.startswith("[T]"):
                m = re.search(r"combo=(\S+) verdict=(\S+)", ln)
                s = re.search(r" svc=([0-9.]+)", ln)
                if m:
                    ver[m.group(2)] += 1
                    if s:
                        svc[m.group(1)] = float(s.group(1))
    res.update(hotswaps=hs, verdicts=ver, svc=svc)
    a, b = f(run["t_controller_active"]), f(run["t_first_violation"])
    if a is not None and b is not None:
        res["ctrl_minus_fv_s"] = a - b
    if f(run["E1_s"]) is not None:
        res["E1_s"] = f(run["E1_s"])
    return res


RM = {}
for c, runs in VR.items():
    if not c.startswith("B1-"):
        continue
    for r in runs:
        RM[(r["run_id"], r["attempt"])] = run_metrics(r)


# ---------------------------------------------------------------- formatting
def fmt(x):
    if x is None:
        return "–"
    a = abs(x)
    if a >= 1000:
        return f"{x:.0f}"
    if a >= 100:
        return f"{x:.1f}"
    if a >= 10:
        return f"{x:.2f}"
    return f"{x:.3f}"


def stat(vals):
    vals = [v for v in vals if v is not None]
    n = len(vals)
    if n == 0:
        return "값 없음"
    if n < 3:
        return "run별 " + ", ".join(fmt(v) for v in vals) + f" (n={n}, 통계 없음)"
    sd = st.stdev(vals)
    return f"{fmt(st.mean(vals))} ± {fmt(sd)} (n={n})"


def mean_of(vals):
    vals = [v for v in vals if v is not None]
    return st.mean(vals) if vals else None


def comp(cell, key, subset="all"):
    runs = VR.get(cell, [])
    if subset == "first":
        runs = [r for r in runs if r["first_attempt_valid"] == "True"]
    return [RM.get((r["run_id"], r["attempt"]), {}).get(key) for r in runs]


def cstat(cell, key):
    """computed value; first subset added when it differs."""
    a = stat(comp(cell, key))
    b = stat(comp(cell, key, "first"))
    return a if a == b else f"{a}; 첫 시도 유효만: {b}"


def C(cell, col):
    """cells.csv value with sd and n, both subsets when they differ."""
    r = cells[cell]
    out = []
    for p in ("all", "first"):
        m = r.get(f"{p}_{col}_mean", "")
        if m == "":
            cens = r.get(f"{p}_{col}_censored", "")
            if cens:
                j = json.loads(cens)
                s = f"중도절단 (값 있는 run {j['값 있는 run']}개: {', '.join(fmt(v) for v in j['값']) or '없음'})"
            else:
                s = "값 없음"
        else:
            sd = r.get(f"{p}_{col}_sd", "")
            n = r.get(f"{p}_{col}_n", "") or r[f"{p}_n"]
            s = f"{fmt(float(m))} ± {fmt(float(sd)) if sd else '–'} (n={n})"
        out.append(s)
    return out[0] if out[0] == out[1] else f"{out[0]}; 첫 시도 유효만: {out[1]}"


def REC(cell):
    r = cells[cell]
    s = f"{r['all_recovered']} 복구"
    if r["all_recovered"] != r["first_recovered"]:
        s += f"; 첫 시도 유효만: {r['first_recovered']}"
    if r["all_n_flag"]:
        s += f" [{r['all_n_flag']}]"
    return s


def PATHS(cell):
    return cells[cell]["paths"]


def landing(cell):
    c = collections.Counter()
    for r in VR.get(cell, []):
        if r["committed"]:
            c["확정 " + r["committed"]] += 1
        elif r["reverted_to"]:
            c["복귀 " + r["reverted_to"]] += 1
        else:
            c[r["path"] or "없음"] += 1
    return ", ".join(f"{k} ×{v}" for k, v in sorted(c.items())) or "없음"


def land_rec(cell):
    """7월 '착지' 와 같은 꼴: 복구한 run의 마지막 metrics 행 combination. 복구 run이 없으면 '—'."""
    c = collections.Counter()
    for r in VR.get(cell, []):
        if r["recovery"] == "복구":
            c[RM.get((r["run_id"], r["attempt"]), {}).get("last_combo", "?")] += 1
    if not c:
        return "—"
    if len(c) == 1 and sum(c.values()) == len(VR.get(cell, [])):
        return next(iter(c))
    return ", ".join(f"{k} ×{v}" for k, v in sorted(c.items()))


def ratio_range(num_cell, num_key, den):
    """den: list of (cell, key). key 'cells:<col>' reads cells.csv mean, else computed."""
    def m(cell, key):
        if key.startswith("cells:"):
            v = cells[cell].get(f"all_{key[6:]}_mean", "")
            return float(v) if v else None
        return mean_of(comp(cell, key))
    a = m(num_cell, num_key)
    rs = [a / m(c, k) for c, k in den if a is not None and m(c, k)]
    if not rs:
        return "계산 못 함"
    return f"{min(rs):.1f}–{max(rs):.1f}×" if len(rs) > 1 else f"{rs[0]:.1f}×"


def delta_summary(cell, kind, direction=None):
    vs = []
    keys = {(r["run_id"], r["attempt"]) for r in VR.get(cell, [])}
    for t in trans:
        if (t["run_id"], t["attempt"]) not in keys or t["kind"] != kind:
            continue
        if kind == "llm_move":
            if t["llm_from"] in ("", "none"):
                continue
            if direction and f"{t['llm_from']}→{t['llm_to']}" != direction:
                continue
        v = f(t["delta_s"])
        if v is not None:
            vs.append(v)
    if not vs:
        return "값 없음"
    return f"n={len(vs)}, 최솟값 {min(vs):.3f}, 중앙값 {st.median(vs):.3f}, 최댓값 {max(vs):.3f} s"


def svc_by_cand(cell):
    per = collections.defaultdict(list)
    for r in VR.get(cell, []):
        for k, v in RM.get((r["run_id"], r["attempt"]), {}).get("svc", {}).items():
            per[k].append(v)
    return {k: (st.mean(v), (st.stdev(v) if len(v) > 1 else None), len(v)) for k, v in sorted(per.items())}


def verdict_counts(cell):
    c = collections.Counter()
    for r in VR.get(cell, []):
        c.update(RM.get((r["run_id"], r["attempt"]), {}).get("verdicts", {}))
    return c


def RP(cell):
    c = collections.Counter(r["revert_placement"] for r in VR.get(cell, []) if r["path"] == "revert")
    return ", ".join(f"{k} {v}" for k, v in c.items()) or "revert run 없음"


def cv(i):
    x = CV[i]
    return f"{x['value']}" + (f" ± {x['sd']}" if x.get("sd") is not None else "")


B1 = lambda sc, m: f"B1-{sc}-{m}-condB-n5-shedoff"
SR_NOTE = "Stop-restart: in-place (재시작 없음)"

# ---------------------------------------------------------------- rows
# (location, old value, new value, basis, period, note)
D = "12월"
J = "7월"
NR = "7월 (재측정 안 함)"
ROWS = collections.OrderedDict()


def add(sec, *row):
    ROWS.setdefault(sec, []).append(row)


# --- Table I
tab1 = [("YOLO11n", "11", "5.07", "25.4"), ("YOLO11s", "37", "6.19", "31.0"), ("YOLO11m", "77", "8.36", "41.8"),
        ("YOLO11l", "98", "10.31", "51.6"), ("YOLO11x", "218", "13.07", "65.4"), ("ResNet50", "98", "2.24", "11.2"),
        ("MobileNet-v2", "14", "1.28", "6.4"), ("LLaMA-1B", "2,357", "302.0", "--"), ("Qwen2-VL", "4,213", "840.0†", "--")]
for i, (m, sz, lat, slo) in enumerate(tab1):
    ln = 442 + i
    for col, v in (("Size (MB)", sz), ("Latency (ms)", lat), ("L_SLO (ms)", slo)):
        add("tab:gpu_models (Table I)", f"main.tex:{ln} {m}, {col}", v,
            "대응 cell 없음", "–", "확인 못 함 (측정 run 미상, docs/report_q_mapping.md 2절)",
            "격리 profiling 값. 이번 campaign에 해당 측정이 없다. 참고: 12월 run의 deadline은 view마다 slo_ms 15 (oracle.md)")

# --- Section III hot-swap resource cost
for v, what in (("574 MiB", "vision 이동의 device memory overshoot 최대"), ("1.8%", "card 대비 비율"),
                ("on the order of a second", "overshoot 지속"), ("3099 MiB", "생성 모델 이동의 host memory transient (GPU)"),
                ("26 MiB", "NPU device memory 변화 최대"), ("3099 / 3291 MiB", "host transient GPU / NPU"),
                ("18× / 17×", "headroom GPU / NPU")):
    add("Section III (main.tex:365) hot-swap 자원 비용", f"main.tex:365 {what}", v, "대응 cell 없음", "–",
        "7월 (2026-07-31 v38 측정, 재측정 안 함)", "이번 campaign은 memory를 재지 않는다 (fig/confirmed_values.json hs_*)")

# --- Section II 5%
add("Section II", "main.tex:233 'nominally left 5% of spare capacity'", "5%", "대응 cell 없음", "–", NR,
    "C3 (Q1.4) 0.95 μ* cell을 가리킨다. C3는 다시 돌리지 않는다")

# --- Q1 / fig:bounded_recovery text
q3bg, q5bg = B1("q3", "BoundGuard"), B1("q5", "BoundGuard")
add("Q1 본문 (fig:bounded_recovery)", "main.tex:555 해석식 T_recovery ≤ 3+5·(3+1)+10", "33 s", "대응 cell 없음", "–", "해석식",
    "실측이 아니다. T_stable≈10 s의 출처 미상 (jsa_rerun/REPORT.md 2절)")
add("Q1 본문 (fig:bounded_recovery)", "main.tex:558 CPU–GPU 복구 (첫 위반부터)", "30.4 ± 0.5 s",
    C(q3bg, "persist_from_fv_s"), q3bg + " persist_from_fv_s", D, "7월 ±는 pstdev, 12월은 n−1")
add("Q1 본문 (fig:bounded_recovery)", "main.tex:558 CPU–NPU 복구 (첫 위반부터)", "27.2 ± 0.4 s",
    C(q5bg, "persist_from_fv_s"), q5bg + " persist_from_fv_s", D, f"경로 {PATHS(q5bg)}")
add("Q1 본문 (fig:bounded_recovery)", "main.tex:558 lead L, GPU", "9.0 s", C(q3bg, "L_s"), q3bg + " L_s", D,
    "L = 건너뛰지 않은 첫 후보의 서비스 시작 − 첫 위반 (v4.3 3.4)")
add("Q1 본문 (fig:bounded_recovery)", "main.tex:558 lead L, NPU", "22.4 s", C(q5bg, "L_s"), q5bg + " L_s", D, "")
add("Q1 본문 (fig:bounded_recovery)", "main.tex:558 NPU에서 controller 활성 전 구간", "9.6 s",
    cstat(q5bg, "ctrl_minus_fv_s"), q5bg + " per_run t_controller_active − t_first_violation", D, "")

# --- fig:bounded_recovery plotted values
fig = "fig:bounded_recovery (그림 값, fig/confirmed_values.json)"
for sc, pre, cell in (("Q3", "q3", q3bg), ("Q5", "q5", q5bg), ("Q1.3 GPU", "q13_gpu", B1("q13gpu", "BoundGuard")),
                      ("Q1.3 NPU", "q13_npu", B1("q13npu", "BoundGuard")), ("§4b", "q4b", B1("q4b", "BoundGuard"))):
    lead_id = f"{pre}_lead"
    srch_id = f"{pre}_bg_search"
    drain_id = f"{pre}_bg_drain"
    bound_id = f"{pre}_bound"
    if lead_id in CV:
        add(fig, f"{sc} lead ({lead_id})", cv(lead_id) + " s", C(cell, "L_s"), cell + " L_s", D, "")
    if srch_id in CV:
        add(fig, f"{sc} search, 첫 위반 → 확정 후보 서비스 시작 ({srch_id})", cv(srch_id) + " s",
            cstat(cell, "E1_s"), cell + " per_run E1_s", D,
            "cells.csv search_s 는 E2/E3 (확정 결정 또는 revert 끝) 라 정의가 다르다: " + C(cell, "search_s"))
    if drain_id in CV:
        add(fig, f"{sc} drain, 확정 → V≤ε ({drain_id})", cv(drain_id) + " s", C(cell, "stab_s"), cell + " stab_s", D,
            "12월 값은 t_recover − 확정 시각. 음수는 확정 전에 V≤ε가 시작된 run")
    if bound_id in CV:
        add(fig, f"{sc} envelope ({bound_id})", cv(bound_id) + " s",
            stat([f(r["cmp_L_k_TvDmax_s"]) for r in VR[cell]]), cell + " per_run cmp_L_k_TvDmax_s", D,
            "식 다름. 7월: lead + k(T_v+δ), k에 건너뛴 cand_1 포함, δ = 후보 label 간격 − T_v 의 최댓값 (REPORT.md 2절). "
            "12월: L + k_evaluated·(T_v + 관측 δ 최댓값)")
q5_persist = "q5_bg_persist"
add(fig, "Q5 persist (q5_bg_persist)", cv(q5_persist) + " s", C(q5bg, "persist_from_fv_s"), q5bg + " persist_from_fv_s", D, "")
add(fig, "Q3 persist (q3_bg_persist)", cv("q3_bg_persist") + " s", C(q3bg, "persist_from_fv_s"), q3bg + " persist_from_fv_s", D, "")
q4bg = B1("q4", "BoundGuard")
add(fig, "Q4 search (q4_search, 검열)", "0 (검열, 회복 후보 없음)", C(q4bg, "search_s"), q4bg + " search_s (E3, revert 끝까지)", D,
    f"경로 {PATHS(q4bg)}. 7월은 search를 정의하지 않았다")
add(fig, "Q4 envelope (q4_bound)", cv("q4_bound") + " s", stat([f(r["cmp_L_k_TvDmax_s"]) for r in VR[q4bg]]),
    q4bg + " per_run cmp_L_k_TvDmax_s", D, "식 다름. 7월: lead + N_cand(T_v+δ) + δ, δ=1.0 s")

# --- Q1.1 (not re-measured)
for ln, what, v in ((580, "throughput (모든 arm, 두 platform)", "12.1 fps, drop 0"),
                    (580, "view별 inference latency GPU", "2.4–2.6 ms"), (580, "view별 inference latency NPU", "2.8–2.9 ms"),
                    (580, "executor CPU 점유 GPU", "16.5–16.7%"), (580, "executor CPU 점유 NPU", "17.4–17.7%"),
                    (580, "반복 수", "3"), (582, "BoundGuard − Static CPU, GPU", "−0.18 pp"),
                    (582, "BoundGuard − Static CPU, NPU", "+0.12 pp"), (584, "transition 실험 buffer", "B = 2000"),
                    (584, "계정 오차", "1–3 in-flight frames"), (584, "이관된 backlog", "several hundred frames"),
                    (586, "바뀌지 않은 view의 최대 완료 간격", "0.15–0.21 s"), (586, "이동한 view의 정지", "about 1.0 s"),
                    (586, "Stop-restart 전체 정지", "1.5–2.2 s")):
    add("Q1.1 (fig:runtime_overhead)", f"main.tex:{ln} {what}", v, "대응 cell 없음", "–", NR,
        "1절 결정: Q1.1은 다시 돌리지 않는다")
add("Q1.1 (fig:runtime_overhead)", "그림 값 q11_* 18개 (throughput, infer_ms, cpu × 3 arm × 2 platform)",
    "fig/confirmed_values.json q11_*", "대응 cell 없음", "–", NR, "")

# --- Q1.2 (offline re-windowing of July runs)
for ln, what, v in ((599, "re-windowing에 쓴 run 수", "25"), (601, "false-positive 수", "0"),
                    (601, "detection lag T=1/3/5", "0.6 / 2.0 / 4.0 s"), (601, "recovery latency T=1 → T=5", "18.0 ± 5.3 → 21.8 ± 6.0 s"),
                    (603, "recovery latency T=1 / T=3", "18.0 / 20.2 s"), (603, "detection lag T=1 / T=3", "0.6 / 2.0 s")):
    add("Q1.2 (fig:detection_sensitivity)", f"main.tex:{ln} {what}", v, "대응 cell 없음", "–", "7월 run의 offline 재계산 (재측정 안 함)",
        "v4.3에 re-windowing 재계산이 없다. 12월 Q3/Q6 run으로 다시 계산하지 않았다")
add("Q1.2 (fig:detection_sensitivity)", "그림 값 q12_* 36개 (T × ε × 4 지표)", "fig/confirmed_values.json q12_*",
    "대응 cell 없음", "–", "7월 run의 offline 재계산 (재측정 안 함)", "")

# --- Q1.3
s13 = {p: {m: B1(f"q13{p}", m) for m in ("Static", "Stop-restart", "Adaptive", "BoundGuard")} for p in ("gpu", "npu")}
add("Q1.3 본문", "main.tex:626 반복 수", "5", "GPU " + "/".join(cells[c]['all_n'] for c in s13['gpu'].values()) + ", NPU " + "/".join(cells[c]['all_n'] for c in s13['npu'].values()),
    "B1-q13{gpu,npu}-* all_n", D, "Static, Stop-restart, Adaptive, BoundGuard 순")
add("Q1.3 본문", "main.tex:626 Static 종단 V", "≈13.8", f"GPU {C(s13['gpu']['Static'], 'terminal_V_noreset')}; NPU {C(s13['npu']['Static'], 'terminal_V_noreset')}",
    "B1-q13{gpu,npu}-Static terminal_V_noreset", D, "run 전체 마지막 행. 7월 정의 (94 s 창, v_score) 값: GPU "
    + cstat(s13['gpu']['Static'], "lastV94") + "; NPU " + cstat(s13['npu']['Static'], "lastV94"))
add("Q1.3 본문", "main.tex:626 Static 관측 창 길이", "94 s",
    f"GPU {stat([f(r['obs_len_s']) for r in VR[s13['gpu']['Static']]])}; NPU {stat([f(r['obs_len_s']) for r in VR[s13['npu']['Static']]])}",
    "per_run obs_len_s", D, "")
for p, old in (("gpu", "1279 ± 1"), ("npu", "1295 ± 7")):
    c = s13[p]["Static"]
    add("Q1.3 본문", f"main.tex:626 Static 누적 위반, {p.upper()}", old,
        f"원고 정의 ∫V dt (94 s): {cstat(c, 'cumV_tw')}; 위반 적분 (공통 구간): {C(c, 'viol_integral_common')}",
        c + " (원고 정의는 이 script, 3.9절)", D, "정의 차이는 3.9절")
add("Q1.3 본문", "main.tex:626 세 reconfiguring method 복구", "every run",
    "; ".join(f"{p.upper()} {m} {cells[s13[p][m]]['all_recovered']}" for p in ("gpu", "npu") for m in ("Stop-restart", "Adaptive", "BoundGuard")),
    "B1-q13* all_recovered", D, "")
pv = [(p, m, cells[s13[p][m]]["all_persist_from_fv_s_mean"]) for p in ("gpu", "npu") for m in ("Stop-restart", "Adaptive", "BoundGuard")]
pvf = [float(x[2]) for x in pv if x[2]]
add("Q1.3 본문", "main.tex:626 persistence 범위 (세 method, 두 platform)", "13.2–15.2 s",
    f"{min(pvf):.2f}–{max(pvf):.2f} s (cell 평균의 범위)", "B1-q13*-{Stop-restart,Adaptive,BoundGuard} persist_from_fv_s", D, "")
cvals = [mean_of(comp(s13[p][m], "cumV_tw")) for p in ("gpu", "npu") for m in ("Stop-restart", "Adaptive", "BoundGuard")]
ivals = [float(cells[s13[p][m]]["all_viol_integral_common_mean"]) for p in ("gpu", "npu") for m in ("Stop-restart", "Adaptive", "BoundGuard")]
add("Q1.3 본문", "main.tex:626 누적 위반 범위 (세 method)", "147–162",
    f"원고 정의 ∫V dt (94 s): {min(cvals):.1f}–{max(cvals):.1f}; 위반 적분 (공통 구간): {min(ivals):.1f}–{max(ivals):.1f}",
    "B1-q13*-{Stop-restart,Adaptive,BoundGuard}", D, "cell 평균의 범위")
for p, old in (("gpu", "8.3×"), ("npu", "8.4×")):
    den = [(s13[p][m], "cumV_tw") for m in ("Stop-restart", "Adaptive", "BoundGuard")]
    deni = [(s13[p][m], "cells:viol_integral_common") for m in ("Stop-restart", "Adaptive", "BoundGuard")]
    add("Q1.3 본문", f"main.tex:626 Static / reconfiguring 누적 위반 비, {p.upper()}", old,
        f"원고 정의: {ratio_range(s13[p]['Static'], 'cumV_tw', den)}; 위반 적분 (공통 구간): {ratio_range(s13[p]['Static'], 'cells:viol_integral_common', deni)}",
        f"B1-q13{p}-Static ÷ 각 method", D, "7월 비율의 계산식은 저장소에서 확인 못 함. 여기서는 Static 평균 ÷ 세 method 평균 각각의 최소–최대")
for p in ("gpu", "npu"):
    c = s13[p]["BoundGuard"]
    add("Q1.3 본문", f"main.tex:628 BoundGuard k, {p.upper()}", "k = 1", C(c, "k_evaluated"), c + " k_evaluated", D, "")
    add("Q1.3 본문", f"main.tex:628 BoundGuard search = harness lead L, {p.upper()}", "10.8 s",
        f"L {C(c, 'L_s')}; E1 {cstat(c, 'E1_s')}", c + " L_s, per_run E1_s", D, "")
q4bA = B1("q4b", "A")
add("Q1.3 본문", "main.tex:628 no-dwell 변형 (Q6 pred.-match) 복구", "2 of 5", REC(q4bA), q4bA + " all_recovered", D,
    f"유효 run {cells[q4bA]['all_n']}개, 미완료 {cells[q4bA]['n_incomplete']}")
add("Q1.3 본문", "main.tex:628 no-dwell 변형 transition 수 대 나머지", "15 대 6",
    f"A {cstat(q4bA, 'hotswaps')}; " + "; ".join(f"{m} {cstat(B1('q4b', m), 'hotswaps')}" for m in ("BoundGuard", "B", "C", "Adaptive")),
    "B1-q4b-* executor.log 'hot-swap complete' 수", D, "7월과 같은 세는 법")
fig13 = "fig:q13-persistence (그림 값)"
for p in ("gpu", "npu"):
    for m, key in (("Stop-restart", "sr"), ("Adaptive", "adaptive"), ("BoundGuard", "bg")):
        i = f"q13_{p}_{key}_persist"
        c = s13[p][m]
        add(fig13, f"{p.upper()} {m} persistence ({i})", cv(i) + " s", C(c, "persist_from_fv_s"), c + " persist_from_fv_s", D, "")
add(fig13, "Static 종단 V (q13_static_lastV, 두 platform 합 n=10)", "13.75 ± 0.2 (GPU 13.61 / NPU 13.93)",
    f"GPU {C(s13['gpu']['Static'], 'terminal_V_noreset')}; NPU {C(s13['npu']['Static'], 'terminal_V_noreset')}",
    "B1-q13{gpu,npu}-Static terminal_V_noreset", D, "platform을 합치지 않았다")
for p in ("gpu", "npu"):
    add(fig13, f"{p.upper()} 복구 수 (left panel)", "Static 0/5, 나머지 5/5",
        "; ".join(f"{m} {cells[s13[p][m]]['all_recovered']}" for m in ("Static", "Stop-restart", "Adaptive", "BoundGuard")),
        f"B1-q13{p}-* all_recovered", D, "")
figc = "fig:q13-cumulative (그림 값)"
for p in ("gpu", "npu"):
    for m, key in (("Static", "static"), ("Stop-restart", "sr"), ("Adaptive", "adaptive"), ("BoundGuard", "bg")):
        i = f"q13_{p}_{key}_cumV"
        c = s13[p][m]
        add(figc, f"{p.upper()} {m} 누적 위반 ({i})", cv(i),
            f"원고 정의 ∫V dt (94 s): {cstat(c, 'cumV_tw')}; 위반 적분 (공통 구간): {C(c, 'viol_integral_common')}",
            c, D, "정의 차이는 3.9절")

# --- Q1.4 C3 (not re-measured)
for ln, what, v in ((636, "sweep 부하", "0.70 / 0.90 / 0.95 × μ*"), (645, "accumulation slope 오차", "0.2% (18 cell)"),
                    (645, "drain slope 회귀 GPU / NPU", "1.007 / 1.083"), (647, "역산 service rate 산포 GPU / NPU", "±0.15 / ±0.79 fps"),
                    (647, "anchor 대비 차이 GPU / NPU", "−6.8% / +12.5%"), (647, "saturation GPU / NPU", "79 / 65 fps"),
                    (647, "effective drain rate GPU / NPU", "113 / 97 fps"), (647, "inference alone GPU / NPU", "144 / 231 fps"),
                    (649, "0.95 μ* 에서 effective 비", "1.02")):
    add("Q1.4 (fig:fluid_validation)", f"main.tex:{ln} {what}", v, "대응 cell 없음", "–", NR,
        "7월 C3 sweep은 적응을 끈 run이다 (docs/report_q_mapping.md 1절). 12월 B3-c3npu070-* 은 BoundGuard의 shedding 사례라 대응시키지 않는다")
add("Q1.4 (fig:fluid_validation)", "그림 값 c3_* 45개", "fig/confirmed_values.json c3_*", "대응 cell 없음", "–", NR, "")

# --- Q1.5 tab:b2 (not re-measured)
b2 = [("GPU", "Static", "33.7 s", "37.5 s", "63%", "65:35"), ("GPU", "Stop-restart", "10.1 s", "10.8 s", "20%", "0:100"),
      ("GPU", "Adaptive", "7.6 s", "8.3 s", "19%", "9:91"), ("GPU", "BoundGuard", "7.4 s", "8.2 s", "19%", "8:92"),
      ("NPU", "Static", "32.5 s", "33.1 s", "63%", "54:46"), ("NPU", "Stop-restart", "9.5 s", "10.4 s", "20%", "0:100"),
      ("NPU", "Adaptive", "6.8 s", "7.6 s", "18%", "6:94"), ("NPU", "BoundGuard", "7.0 s", "7.8 s", "19%", "7:93")]
for i, (pl, m, p99, p999, miss, dl) in enumerate(b2):
    ln = 665 + i + (1 if pl == "NPU" else 0)
    for col, v in (("p99", p99), ("p999", p999), ("Miss", miss), ("drop:late", dl)):
        note = "1절 결정: Q1.5는 다시 돌리지 않는다"
        if m == "Stop-restart" and col == "Miss":
            note = ("7월 기록에서 reset으로 누락된 drop을 보정해 재계산한 miss rate: "
                    + ("22.93%" if pl == "GPU" else "22.42%") + " (03_offline/offline_report.md 1-3). 한계는 아래 Q1.5 절")
        if m == "Stop-restart" and col == "drop:late":
            note = ("같은 reset의 영향을 받는다. 복원한 drop 수 (하한) " + ("250.2" if pl == "GPU" else "141.0")
                    + ", late " + ("1122.4" if pl == "GPU" else "887.8") + " (offline_report.md 1-3)")
        add("Q1.5 (tab:b2)", f"main.tex:{ln} {pl} {m}, {col}", v, "대응 cell 없음", "–", NR, note)
for ln, what, v in ((685, "GPU Static drop β_B 0.5 → 1.5", "1979 → 958"), (685, "GPU Static miss β_B 0.5 → 1.5", "63% → 53%"),
                    (685, "Static tail 변화", "0.4% 이내"), (687, "reconfiguring method miss / p99", "about 19% / 6.8–10.1 s"),
                    (687, "tail 비 / miss 비", "3.3–4.7 / more than three"), (689, "Stop-restart 대 in-place p99", "10.1 s 대 7.4–7.6 s"),
                    (689, "tail 감소", "26%"), (689, "in-place drop:late", "8:92"), (691, "BoundGuard 대 Adaptive p99 차", "at most 3%"),
                    (691, "BoundGuard hot-swap 수", "a single hot-swap")):
    add("Q1.5 본문", f"main.tex:{ln} {what}", v, "대응 cell 없음", "–", NR,
        "'a single hot-swap' 의 1을 낸 집계는 저장소에 없다 (00_checks/report.md 5절)" if "single" in v else "")
add("Q1.5 (fig:b2)", "그림 값 q15_* (β_B × method × platform: p99, drop)", "fig/confirmed_values.json q15_*", "대응 cell 없음", "–", NR, "")

# --- Q2
q4b = {m: B1("q4b", m) for m in ("BoundGuard", "A", "B", "C", "Adaptive")}
pv2 = [float(cells[q4b[m]]["all_persist_from_fv_s_mean"]) for m in ("BoundGuard", "Adaptive", "B", "C")]
add("Q2 본문", "main.tex:701 reconfiguring method 복구", "all five runs",
    "; ".join(f"{m} {cells[q4b[m]]['all_recovered']}" for m in ("BoundGuard", "Adaptive", "B", "C")), "B1-q4b-* all_recovered", D, "")
add("Q2 본문", "main.tex:701 복구 시간 범위 (BoundGuard, Adaptive, B, C)", "13.0–13.8 s",
    f"{min(pv2):.2f}–{max(pv2):.2f} s (cell 평균의 범위)", "B1-q4b-* persist_from_fv_s", D,
    "; ".join(f"{m} {C(q4b[m], 'persist_from_fv_s')}" for m in ("BoundGuard", "Adaptive", "B", "C")))
add("Q2 본문", "main.tex:701 no-dwell 변형 복구", "two runs of five", REC(q4b["A"]), q4b["A"] + " all_recovered", D,
    f"유효 {cells[q4b['A']]['all_n']}, 미완료 {cells[q4b['A']]['n_incomplete']}")

# --- Q3
q3 = {m: B1("q3", m) for m in ("Static", "Stop-restart", "Adaptive", "BoundGuard")}
add("Q3 본문 (fig:misprediction)", "main.tex:713 baseline이 머무는 V", "≈3.7–4.1",
    "peak: " + "; ".join(f"{m} {C(q3[m], 'peak_V_noreset')}" for m in ("Static", "Stop-restart", "Adaptive"))
    + " | terminal: " + "; ".join(f"{m} {C(q3[m], 'terminal_V_noreset')}" for m in ("Static", "Stop-restart", "Adaptive")),
    "B1-q3-{Static,Stop-restart,Adaptive}", D, SR_NOTE + ". 원고 값이 peak인지 확인 못 함 (7월 maxV 3.8–4.1, fig/confirmed_values.json)")
add("Q3 본문 (fig:misprediction)", "main.tex:713 baseline 복구", "do not recover",
    "; ".join(f"{m} {cells[q3[m]]['all_recovered']}" for m in ("Static", "Stop-restart", "Adaptive")), "B1-q3-* all_recovered", D, SR_NOTE)
add("Q3 본문 (fig:misprediction)", "main.tex:715 기각 후보 수와 확정 후보", "top + next three 기각, 다섯째 확정 (cand_1 건너뜀, REPORT.md 3절)",
    f"k_evaluated {C(q3['BoundGuard'], 'k_evaluated')}; 착지 {landing(q3['BoundGuard'])}", q3["BoundGuard"] + " k_evaluated, per_run committed", D,
    "후보 배치는 order_shuffle.md q3 (cand_5 = gggc)")
add("Q3 본문 (fig:misprediction)", "main.tex:715 BoundGuard 복구", "every time (5/5)", REC(q3["BoundGuard"]), q3["BoundGuard"], D, "")
add("Q3 본문 (fig:misprediction)", "main.tex:715 지속시간 (첫 위반부터)", "30.4 ± 0.5 s", C(q3["BoundGuard"], "persist_from_fv_s"),
    q3["BoundGuard"] + " persist_from_fv_s", D, "")
add("Q3 본문 (fig:misprediction)", "main.tex:715 search (첫 위반 → 확정 후보 서비스 시작)", "26.6 ± 1.0 s", cstat(q3["BoundGuard"], "E1_s"),
    q3["BoundGuard"] + " per_run E1_s", D, "cells.csv search_s (E2, 확정 결정까지): " + C(q3["BoundGuard"], "search_s"))
add("Q3 본문 (fig:misprediction)", "main.tex:715 stabilization", "3.8 ± 0.7 s", C(q3["BoundGuard"], "stab_s"), q3["BoundGuard"] + " stab_s", D, "")
add("Q3 본문 (fig:misprediction)", "main.tex:715 baseline 종단 V", "≈3.5",
    "; ".join(f"{m} {C(q3[m], 'terminal_V_noreset')}" for m in ("Static", "Stop-restart", "Adaptive")), "B1-q3-* terminal_V_noreset", D, SR_NOTE)
add("Q3 본문 (fig:misprediction)", "main.tex:715 harness lead L", "9.0 ± 0.6 s", C(q3["BoundGuard"], "L_s"), q3["BoundGuard"] + " L_s", D, "")
add("Q3 본문 (fig:misprediction)", "main.tex:715 envelope L + k(T_v+δ)", "58.0 ± 4.3 s",
    stat([f(r["cmp_L_k_TvDmax_s"]) for r in VR[q3["BoundGuard"]]]), q3["BoundGuard"] + " per_run cmp_L_k_TvDmax_s", D,
    "k, δ 정의 다름 (fig:bounded_recovery 행 참조)")
add("Q3 본문 (fig:misprediction)", "main.tex:715 vision in-place hot-swap δ", "about a second",
    delta_summary(q3["BoundGuard"], "vision_hot_swap"), q3["BoundGuard"] + " transitions.csv vision_hot_swap delta_s", D, "")
add("Q3 본문 (fig:misprediction)", "main.tex:715 LLM 이동 δ", "δ ≈ 2.9 s",
    delta_summary(q3["BoundGuard"], "llm_move", "gpu→cpu"), q3["BoundGuard"] + " transitions.csv llm_move gpu→cpu (bg.sync 길이)", D, "")
add("Q3 (fig:misprediction 그림 값)", "q3_baseline_lastV", cv("q3_baseline_lastV"),
    "; ".join(f"{m} {C(q3[m], 'terminal_V_noreset')}" for m in ("Static", "Stop-restart", "Adaptive")), "B1-q3-* terminal_V_noreset", D, SR_NOTE)

# --- Q4
q4 = {m: B1("q4", m) for m in ("BoundGuard", "A", "B", "C", "Adaptive")}
add("Q4 본문 (fig:bounded)", "main.tex:740 YOLO11x 단독 지속 rate", "61.5 ± 5.3 fps", "대응 cell 없음", "–",
    "7월 (2026-07-31 probe, 재측정 안 함)", "")
add("Q4 본문 (fig:bounded)", "main.tex:740 top-N_cand 후보가 모두 infeasible", "every candidate saturates",
    "oracle.md q4: 조건 B 1–5위 모두 0/5 실패. 전수 측정 qfull 평균: "
    + "; ".join(f"{p} {fmt(float(cells['B2-q4-exh-' + p]['all_final_qfull_mean']))}" for p in ("gggg", "gggc", "gcgg", "ggcg", "cggg")),
    "oracle.md q4, B2-q4-exh-* all_final_qfull_mean", D, "")
add("Q4 본문 (fig:bounded)", "main.tex:740 네 method 모두 위반 진입", "all four",
    "; ".join(f"{m} 위반 미발생 {cells[q4[m]]['all_no_violation_n'] or 0}" for m in q4), "B1-q4-* all_no_violation_n", D, "")
add("Q4 본문 (fig:bounded)", "main.tex:742 BoundGuard 후보 평가와 경로", "all rejected, revert",
    f"k_evaluated {C(q4['BoundGuard'], 'k_evaluated')}; 경로 {PATHS(q4['BoundGuard'])}; revert_placement {RP(q4['BoundGuard'])}",
    q4["BoundGuard"], D, "'관측한 최선의 배치로 복귀' 서술은 revert_placement 일치 run에만 쓴다")
add("Q4 본문 (fig:bounded)", "main.tex:742 BoundGuard 종단 V", "362 ± 112", C(q4["BoundGuard"], "terminal_V_noreset"),
    q4["BoundGuard"] + " terminal_V_noreset", D, "7월 정의 (94 s 창, v_score): " + cstat(q4["BoundGuard"], "lastV94"))
tv = [float(cells[q4[m]]["all_terminal_V_noreset_mean"]) for m in ("B", "C", "Adaptive")]
add("Q4 본문 (fig:bounded)", "main.tex:742 list를 순회하지 않는 변형의 종단 V", "293–315",
    f"{min(tv):.1f}–{max(tv):.1f} (B, C, Adaptive cell 평균의 범위)", "B1-q4-{B,C,Adaptive} terminal_V_noreset", D, "")
add("Q4 본문 (fig:bounded)", "main.tex:742 BoundGuard peak V", "480 ± 46", C(q4["BoundGuard"], "peak_V_noreset"),
    q4["BoundGuard"] + " peak_V_noreset", D, "7월 정의 (94 s 창): " + cstat(q4["BoundGuard"], "maxV94"))
pk = [float(cells[q4[m]]["all_peak_V_noreset_mean"]) for m in ("B", "C", "Adaptive")]
add("Q4 본문 (fig:bounded)", "main.tex:742 비순회 변형 peak V", "298–323", f"{min(pk):.1f}–{max(pk):.1f} (B, C, Adaptive)",
    "B1-q4-{B,C,Adaptive} peak_V_noreset", D, "")
add("Q4 본문 (fig:bounded)", "main.tex:742 비순회 변형 transition 수", "no transitions at all",
    "; ".join(f"{m} {cstat(q4[m], 'hotswaps')}" for m in ("B", "C", "Adaptive")), "B1-q4-* executor.log 'hot-swap complete' 수", D, "")
vb, vc = verdict_counts(q4["BoundGuard"]), verdict_counts(q4["C"])
add("Q4 본문 (fig:bounded)", "main.tex:744 순회한 run 수와 saturation 경로 기각 수", "10 runs, 45 of 45",
    f"BoundGuard {len(VR[q4['BoundGuard']])} run: validate_end {dict(vb)}; C {len(VR[q4['C']])} run: validate_end {dict(vc)}",
    "B1-q4-{BoundGuard,C} executor.log validate_end", D, "A는 검증 창이 없다 (validate_end 없음)")
sv = svc_by_cand(q4["BoundGuard"])
if sv:
    best = max(sv.items(), key=lambda kv: kv[1][0])
    worst = min(sv.items(), key=lambda kv: kv[1][0])
    svs = "; ".join(f"{k} {v[0]:.1f}" + (f" ± {v[1]:.1f}" if v[1] is not None else "") + f" (n={v[2]})" for k, v in sv.items())
    add("Q4 본문 (fig:bounded)", "main.tex:744 측정 service rate 최고 / 최저 후보", "231 fps (cand_2) / 176 fps (cand_5, 예측 최하위)",
        f"최고 {best[0]} {best[1][0]:.1f} / 최저 {worst[0]} {worst[1][0]:.1f} fps. 후보별: {svs}",
        q4["BoundGuard"] + " executor.log validate_end svc", D, "후보 배치는 oracle.md q4 조건 B 1–5위 (gggg, gggc, gcgg, ggcg, cggg). Q4 top-5는 7월과 같은 5개, 순서 다름 (jsa_rerun/REPORT.md 4절)")
add("Q4 본문 (fig:bounded)", "main.tex:744 BoundGuard peak 대 baseline peak", "146 대 75–78", "대응 cell 없음", "–",
    "7/24 (증발한 q4_bsf_out, per-model SLO)", "00_checks/report.md 7절. 12월 Q4 cell에는 Static, Stop-restart가 없다. 12월 peak는 아래 Q4 표")
add("Q4 본문 (2-gen)", "main.tex:746 Q3 회복 배치 순위 (GPU)", "rank five", "조건 B 5위 (만족 배치의 최고 순위 5)", "oracle.md q3", D, "")
add("Q4 본문 (2-gen)", "main.tex:746 Q5 회복 배치 순위 (NPU)", "rank two", "조건 B 2위 (만족 배치의 최고 순위 2)", "oracle.md q5", D, "")
for what, v in (("두 생성 모델을 CPU로 옮긴 배치의 V 대 top-ranked", "0 대 51–59"), ("회복 배치의 순위", "rank twelve")):
    add("Q4 본문 (2-gen)", f"main.tex:746 {what}", v, "대응 cell 없음", "–", "12월 재측정 없음 (기존 값의 측정 시기 확인 못 함)",
        "2-gen working set (Q3_mispred_2gen) 은 이번 campaign에 없다")
for what, v in (("BoundGuard 대 baseline 종단 V (NPU)", "≈25 대 54–60"), ("생성 모델 하나만 옮긴 두 배치의 V", "≈26, ≈40")):
    add("Q4 본문 (2-gen)", f"main.tex:748 {what}", v, "대응 cell 없음", "–", "12월 재측정 없음 (기존 값의 측정 시기 확인 못 함)", "")
add("fig:bounded (caption)", "main.tex:733 BoundGuard가 기각한 후보 수", "all five", C(q4["BoundGuard"], "k_evaluated"),
    q4["BoundGuard"] + " k_evaluated", D, "건너뛴 cand_1은 k에 세지 않는다")
add("fig:bounded (caption)", "main.tex:733 'ends below the baselines'", "(서술)",
    f"BoundGuard terminal {fmt(float(cells[q4['BoundGuard']]['all_terminal_V_noreset_mean']))}; B/C/Adaptive {min(tv):.1f}–{max(tv):.1f}",
    "B1-q4-* terminal_V_noreset", D, "값만 적는다")
add("fig:bounded (그림 값)", "q4_bg_lastV", cv("q4_bg_lastV"), C(q4["BoundGuard"], "terminal_V_noreset"), q4["BoundGuard"], D, "")
add("fig:budget-rank", "main.tex:753 caption 단일 δ", "δ = 1 s (in-place vision swap)",
    delta_summary(q3["BoundGuard"], "vision_hot_swap"), q3["BoundGuard"] + " transitions.csv vision_hot_swap", D, "그림은 해석식이다")
add("fig:budget-rank", "main.tex:753 생성 모델 이동 δ", "≈2.9 s", delta_summary(q3["BoundGuard"], "llm_move", "gpu→cpu"),
    q3["BoundGuard"] + " transitions.csv llm_move gpu→cpu", D, "")
add("fig:budget-rank", "main.tex:753 Q3 bound / 그림 값", "24–26 s / 23 s", "대응 cell 없음", "–", "해석식",
    "생성 code (fig/sim_d2.py) 가 저장소에 없다 (REPORT.md 2절)")
add("fig:budget-rank", "operating point k* (Q3 / 2-gen)", "5 / 12", "Q3 5 (oracle.md q3); 2-gen 대응 cell 없음", "oracle.md q3", D, "")

# --- Q5
q5 = {m: B1("q5", m) for m in ("Static", "Stop-restart", "Adaptive", "BoundGuard")}
add("Q5 본문 (fig:npu_violation)", "main.tex:774 부하 증가 전 V", "≈7",
    "; ".join(f"{m} {cstat(q5[m], 'v_before_rate')}" for m in q5), "B1-q5-* metrics.csv (rate_change 직전 행의 v_score_noreset)", D,
    "7월 값의 정의 확인 못 함. Static은 burst rate로 시작해 rate_change 앞의 행이 없다")
add("Q5 본문 (fig:npu_violation)", "main.tex:774 top-ranked 배치의 V (부하 증가 뒤)", "≈34–49",
    f"전수 측정 nnnn: peak {C('B2-q5-exh-nnnn', 'peak_V_noreset')}, terminal {C('B2-q5-exh-nnnn', 'terminal_V_noreset')}",
    "B2-q5-exh-nnnn", D, "7월 값의 정의 확인 못 함")
add("Q5 본문 (fig:npu_violation)", "main.tex:774 LLM을 CPU로 옮긴 배치의 V", "0",
    f"전수 측정 nnnc: terminal {C('B2-q5-exh-nnnc', 'terminal_V_noreset')}; oracle 만족 5/5", "B2-q5-exh-nnnc, oracle.md q5", D, "")
add("Q5 본문 (fig:npu_violation)", "main.tex:774 vision 속도 비", "4.4×", "확인 못 함", "–", D,
    "원고 4.4×의 정의 (처리량 비 또는 latency 비) 를 확인 못 함. 참고 값: oracle.md cand_1 처리량 nnnc 240.01, nnnn 95.88 fps")
add("Q5 본문 (fig:npu_violation)", "main.tex:774 회복 배치의 순위", "position two", "조건 B 2위", "oracle.md q5", D, "")
add("Q5 본문 (fig:npu_violation)", "main.tex:776 baseline 종단 V", "≈27",
    "; ".join(f"{m} {C(q5[m], 'terminal_V_noreset')}" for m in ("Static", "Stop-restart", "Adaptive")), "B1-q5-* terminal_V_noreset", D, SR_NOTE)
add("Q5 본문 (fig:npu_violation)", "main.tex:776 baseline 복구", "never reach ε",
    "; ".join(f"{m} {cells[q5[m]]['all_recovered']}" for m in ("Static", "Stop-restart", "Adaptive")), "B1-q5-* all_recovered", D, SR_NOTE)
add("Q5 본문 (fig:npu_violation)", "main.tex:776 BoundGuard 복구 (첫 위반부터)", "27.2 ± 0.4 s",
    f"{REC(q5['BoundGuard'])}; {C(q5['BoundGuard'], 'persist_from_fv_s')}", q5["BoundGuard"] + " persist_from_fv_s", D,
    f"경로 {PATHS(q5['BoundGuard'])}; 부하 증가부터: {C(q5['BoundGuard'], 'persist_from_rate_s')}")
add("Q5 본문 (fig:npu_violation)", "main.tex:776 lead", "22.4 ± 3.8 s", C(q5["BoundGuard"], "L_s"), q5["BoundGuard"] + " L_s", D, "")
add("Q5 본문 (fig:npu_violation)", "main.tex:776 controller 활성 전 구간", "9.6 s", cstat(q5["BoundGuard"], "ctrl_minus_fv_s"),
    q5["BoundGuard"] + " per_run", D, "")
add("Q5 본문 (fig:npu_violation)", "main.tex:776 같은 후보에서 확정", "all five, same candidate",
    f"착지 {landing(q5['BoundGuard'])}; revert_placement {RP(q5['BoundGuard'])}", q5["BoundGuard"] + " per_run committed / reverted_to", D,
    "revert run은 cand_2로 복귀 (order_shuffle.md q5 r0)")
add("Q5 본문 (fig:npu_violation)", "main.tex:776 stabilization 구간 없음", "no separate stabilization", C(q5["BoundGuard"], "stab_s"),
    q5["BoundGuard"] + " stab_s", D, "")
add("Q5 본문 (fig:npu_violation)", "main.tex:776 LLM 이동 δ", "δ ≈ 2.9 s", delta_summary(q5["BoundGuard"], "llm_move", "npu→cpu"),
    q5["BoundGuard"] + " transitions.csv llm_move npu→cpu", D, "")
add("Q5 (그림 값)", "q5_bg_search (첫 위반 → 확정 후보 서비스 시작)", cv("q5_bg_search") + " s", cstat(q5["BoundGuard"], "E1_s"),
    q5["BoundGuard"] + " per_run E1_s", D, "revert run은 E1 없음")
add("Q5 (그림 값)", "q5_baseline_lastV", cv("q5_baseline_lastV"),
    "; ".join(f"{m} {C(q5[m], 'terminal_V_noreset')}" for m in ("Static", "Stop-restart", "Adaptive")), "B1-q5-* terminal_V_noreset", D, SR_NOTE)

# --- Q6 table and text
q6 = {m: B1("q6", m) for m in ("BoundGuard", "A", "B", "C", "Adaptive")}
old_tab = {"BoundGuard": ("5/5", "5/5", "0/5 bounded"), "A": ("2/5", "0/5", "0/5 bounded"), "B": ("5/5", "0/5", "0/5 bounded"),
           "C": ("5/5", "0/5", "0/5 bounded"), "Adaptive": ("5/5", "0/5", "0/5 bounded")}
for i, m in enumerate(("BoundGuard", "A", "B", "C", "Adaptive")):
    ln = 792 + i + (1 if m == "Adaptive" else 0)
    for j, (reg, sc) in enumerate((("Pred.-match", "q4b"), ("Mispred.", "q6"), ("Infeasible", "q4"))):
        c = B1(sc, m)
        nv = REC(c) + (f"; 경로 {PATHS(c)}" if reg == "Infeasible" else "")
        add("Q6 (tab:c2-ablation)", f"main.tex:{ln} {m}, {reg}", old_tab[m][j], nv, c + " all_recovered, paths", D,
            "12월 경로 이름: revert, exhausted_hold_current, fixed, commit" if reg == "Infeasible" else "")
add("Q6 본문", "main.tex:816 B, C 종단 V (misprediction)", "≈3.3",
    f"B {C(q6['B'], 'terminal_V_noreset')}; C {C(q6['C'], 'terminal_V_noreset')}", "B1-q6-{B,C} terminal_V_noreset", D, "")
add("Q6 본문", "main.tex:816 B, C transition 수 (misprediction)", "not a single transition",
    f"B {cstat(q6['B'], 'hotswaps')}; C {cstat(q6['C'], 'hotswaps')}", "B1-q6-{B,C} executor.log 'hot-swap complete' 수", D, "")
add("Q6 본문", "main.tex:818 A 종단 V (misprediction)", "51.7 ± 0.2", C(q6["A"], "terminal_V_noreset"), q6["A"] + " terminal_V_noreset", D,
    f"경로 {PATHS(q6['A'])}; 착지 {landing(q6['A'])}; 7월 정의 (94 s 창): {cstat(q6['A'], 'lastV94')}")
add("Q6 본문", "main.tex:818 A / 무전환 변형 종단 V 비", "16 times",
    ratio_range(q6["A"], "cells:terminal_V_noreset", [(q6[m], "cells:terminal_V_noreset") for m in ("B", "C", "Adaptive")]),
    "B1-q6-A ÷ B1-q6-{B,C,Adaptive}", D, "Cell 평균의 비의 최소–최대")
add("Q6 본문", "main.tex:818 A 대 BoundGuard transition 수", "7 대 6",
    f"A {cstat(q6['A'], 'hotswaps')}; BoundGuard {cstat(q6['BoundGuard'], 'hotswaps')}", "B1-q6-* executor.log 'hot-swap complete' 수", D, "")
add("Q6 본문", "main.tex:818 누적 위반 A 대 Adaptive", "2226 ± 34 대 264 ± 4",
    f"원고 정의 ∫V dt (94 s): A {cstat(q6['A'], 'cumV_tw')}; Adaptive {cstat(q6['Adaptive'], 'cumV_tw')} | 위반 적분 (공통 구간): A {C(q6['A'], 'viol_integral_common')}; Adaptive {C(q6['Adaptive'], 'viol_integral_common')}",
    "B1-q6-{A,Adaptive}", D, "정의 차이는 3.9절")
add("Q6 본문", "main.tex:818 A 복구와 transition (pred.-match)", "2 of 5, 15 대 6",
    f"{REC(q4b['A'])}; A {cstat(q4b['A'], 'hotswaps')}; 나머지 " + ", ".join(f"{m} {fmt(mean_of(comp(q4b[m], 'hotswaps')))}" for m in ("BoundGuard", "B", "C", "Adaptive")),
    "B1-q4b-*", D, "")
add("Q6 본문", "main.tex:820 A가 깨진 run (pred.-match)", "3 of 5",
    f"미복구 {int(cells[q4b['A']]['all_n']) - int(cells[q4b['A']]['all_recovered'].split('/')[0])}/{cells[q4b['A']]['all_n']}",
    q4b["A"], D, f"유효 run {cells[q4b['A']]['all_n']}개")
add("Q6 본문", "main.tex:822 fluid simulation 재현 오차", "8%", "대응 cell 없음", "–", "해석 (simulation)", "")
figq6 = "fig:c2-ablation (그림 값)"
for m, key in (("BoundGuard", "bg"), ("A", "a"), ("B", "b"), ("C", "c"), ("Adaptive", "adaptive")):
    add(figq6, f"q6_{key}_lastV", cv(f"q6_{key}_lastV"), C(q6[m], "terminal_V_noreset"), q6[m] + " terminal_V_noreset", D, "")
    add(figq6, f"q6_{key}_recoveries", f"{CV[f'q6_{key}_recoveries']['value']}/5", REC(q6[m]), q6[m], D, "")
    add(figq6, f"q6_{key}_hotswaps", str(CV[f"q6_{key}_hotswaps"]["value"]), cstat(q6[m], "hotswaps"), q6[m] + " executor.log", D, "")
for m, key in (("BoundGuard", "bg"), ("B", "b"), ("C", "c"), ("Adaptive", "adaptive")):
    add(figq6, f"q4b_{key}_persist", cv(f"q4b_{key}_persist") + " s", C(q4b[m], "persist_from_fv_s"), q4b[m] + " persist_from_fv_s", D, "")
for m, key in (("BoundGuard", "bg"), ("A", "a"), ("B", "b"), ("C", "c"), ("Adaptive", "adaptive")):
    add(figq6, f"q4b_{key}_recoveries", f"{CV[f'q4b_{key}_recoveries']['value']}/5", REC(q4b[m]), q4b[m], D, "")

# ---------------------------------------------------------------- Q4 terminal / peak table
q4tab = []
for m in ("BoundGuard", "A", "B", "C", "Adaptive"):
    c = q4[m]
    old_t = cv(f"q4_{'bg' if m == 'BoundGuard' else m.lower()}_lastV")
    old_p = cv(f"q4_{'bg' if m == 'BoundGuard' else m.lower()}_maxV")
    q4tab.append((m, old_t, C(c, "terminal_V_noreset"), C(c, "terminal_V_vscore"), cstat(c, "lastV94"),
                  old_p, C(c, "peak_V_noreset"), C(c, "peak_V_vscore"), cstat(c, "maxV94"), PATHS(c)))

# ---------------------------------------------------------------- 3.9 table
t39 = []
for c in sorted(k for k in cells if k.startswith("B1-")):
    t39.append((c, cells[c]["all_n"], cstat(c, "cumV_tw"), cstat(c, "cumV_rowsum"), cstat(c, "excess_tw"),
                cstat(c, "cumV_tw_nr"), cstat(c, "excess_tw_nr"), C(c, "viol_integral_common"), C(c, "viol_time_common"),
                cells[c]["all_common_verdicts"]))

# ---------------------------------------------------------------- 7/29 comparison
jtxt = open(os.path.join(REPO, "docs/main_rerun_report.md")).read().splitlines()
SCMAP = {"Q1.3": "q13", "Q3": "q3", "Q6": "q6", "Q5": "q5", "§4b": "q4b", "Q4": "q4"}
july = {}
sc = sub = None
hdr = None
for ln in jtxt[:115]:
    m = re.match(r"### (\S+)", ln)
    if m:
        sc = SCMAP.get(m.group(1))
        sub = None
        hdr = None
        continue
    if not sc or not ln.startswith("|"):
        continue
    cellsx = [x.strip().replace("**", "") for x in ln.strip().strip("|").split("|")]
    if cellsx[0] in ("기법", "변형"):
        hdr = cellsx
        continue
    if set(cellsx[0]) <= set("-"):
        continue
    if cellsx[0] in ("CPU–GPU", "CPU–NPU"):
        sub = "gpu" if cellsx[0] == "CPU–GPU" else "npu"
        continue
    meth = cellsx[0].split(" ")[0]
    scen = sc + (sub or "") if sc == "q13" else sc
    july[B1(scen, meth)] = dict(zip(hdr, cellsx))


def dec_of(s):
    m = re.match(r"\s*(-?[0-9.]+)", s)
    if not m:
        return None, None
    t = m.group(1)
    return float(t), (len(t.split(".")[1]) if "." in t else 0)


changed, same = [], []
for c, jr in july.items():
    if c not in cells:
        continue
    diffs = []
    for k, v in jr.items():
        if k in ("기법", "변형", "dwell", "progress"):
            continue
        if k == "회복":
            new = cells[c]["all_recovered"]
            if new != v:
                diffs.append(f"회복 {v} → {new}")
        elif k.startswith("persist"):
            nm = cells[c]["all_persist_from_fv_s_mean"]
            new = f"{float(nm):.1f} ± {float(cells[c]['all_persist_from_fv_s_sd']):.1f}" if nm else "중도절단"
            jv, dp = dec_of(v)
            if jv is None:
                if nm:
                    diffs.append(f"persist {v} → {new}")
            elif not nm or round(float(nm), dp) != jv:
                diffs.append(f"persist {v} → {new}")
        elif k.startswith("종단"):
            jv, dp = dec_of(v)
            nmv = mean_of(comp(c, "lastV94"))
            if jv is not None and nmv is not None and round(nmv, dp) != jv:
                diffs.append(f"종단 V (94 s 창) {v} → {stat(comp(c, 'lastV94'))}")
        elif k.startswith("cumV"):
            jv, dp = dec_of(v)
            nmv = mean_of(comp(c, "cumV_rowsum"))
            if jv is not None and nmv is not None and round(nmv, dp) != jv:
                diffs.append(f"cumV (94 s 창, 7월 code) {v} → {stat(comp(c, 'cumV_rowsum'))}")
        elif k == "hot-swap":
            jv, dp = dec_of(v)
            nmv = mean_of(comp(c, "hotswaps"))
            if jv is not None and nmv is not None and round(nmv, dp) != jv:
                diffs.append(f"hot-swap {v} → {stat(comp(c, 'hotswaps'))}")
        elif k == "착지":
            new = land_rec(c)
            if new != v:
                diffs.append(f"착지 {v} → {new}")
    (changed if diffs else same).append((c, diffs))

# ---------------------------------------------------------------- write
def esc(x):
    return str(x).replace("|", "\\|")


WS = collections.defaultdict(set)
for c, runs in VR.items():
    if c.startswith("B1-"):
        for r in runs:
            if r["W_s"]:
                WS[r["scenario"]].add(r["W_s"])
L = []
w = L.append
w("# 원고 값과 12월 값 (paper_values.md)")
w("")
w("- 지시문: v4.3 6절 '낼 파일'. 계산과 규칙: `paper_values.py` 머리말 (계산 전에 적음). 이 파일은 그 script가 썼다.")
w("- 12월 값: commit `457136d`, `cells.csv`, `per_run.csv`, `transitions.csv`, `oracle.md`, `order_shuffle.md`, run 폴더의 `metrics.csv`, `executor.log`.")
w("- 7월 값: `paper/main.tex` 에 인쇄된 값. 그림에만 있는 값은 `fig/confirmed_values.json` 의 id로 적었다.")
w("- 12월 sd는 n−1로 나눈다. 7월 \"±\" 는 pstdev (ddof 0) 다 (`jsa_rerun/REPORT.md` 1절). 두 시기의 값을 한 통계로 합치지 않았다.")
w("- 12월 V는 평가용 V (`v_score_noreset`) 다. Peak와 terminal은 run 전체 기준이다 (7월은 첫 행부터 94 s 창). 7월 정의로 다시 계산한 값은 비고에 따로 적었다.")
w("- \"첫 시도 유효만\" 값은 전체 유효 run의 값과 다를 때만 적었다.")
w("- Q3, Q5의 Stop-restart cell은 in-place (재시작 없음) 경로다.")
w("- 원고와의 대조와 수정은 chat에서 한다. 이 파일은 값만 적는다.")
if CHECK:
    w("- 유효 run 수가 `cells.csv` 와 다른 cell: " + "; ".join(CHECK))
else:
    w("- 유효 run 수는 모든 cell에서 `cells.csv` 의 `all_n`, `first_n` 과 같다.")
w("")
n_rows = sum(len(v) for v in ROWS.values())
n_unmapped = sum(1 for v in ROWS.values() for r in v if r[2] in ("대응 cell 없음", "확인 못 함"))
w(f"행 수 {n_rows}. 그중 \"대응 cell 없음\" 또는 \"확인 못 함\" {n_unmapped}, 12월 값이 있는 행 {n_rows - n_unmapped}.")
w("")
w("숫자가 없는 표와 그림: `tab:dependability_mapping` (개념 표), `fig:architecture`. 설정값 (T, T_v, ε, Δ, N_cand, λ, B) 은 실험 결과가 아니므로 행으로 넣지 않았다.")
w("")
w("## 1. 값별 대조")
w("")
for sec, rows in ROWS.items():
    w(f"### {sec}")
    w("")
    w("| 원고 위치 | 기존 값 | 새 값 | 근거 cell | 측정 시기 | 비고 |")
    w("|---|---|---|---|---|---|")
    for loc, old, new, basis, period, note in rows:
        per = period
        if period == D:
            per = "새 값 12월 / 기존 값 7월"
        w("| " + " | ".join(esc(x) for x in (loc, old, new, basis, per, note)) + " |")
    w("")
w("## 2. Q4: method별 terminal V와 peak V")
w("")
w("12월 세 정의를 나란히 둔다. 평가용 V run 전체 (`cells.csv`), controller V run 전체 (`cells.csv`), 7월 정의 (v_score, 첫 행부터 94 s 창, 이 script).")
w("")
w("| Method | 기존 terminal (7월) | 새 terminal, v_score_noreset | 새 terminal, v_score | 새 terminal, 94 s 창 | 기존 peak (7월) | 새 peak, v_score_noreset | 새 peak, v_score | 새 peak, 94 s 창 | 12월 경로 |")
w("|---|---|---|---|---|---|---|---|---|---|")
for row in q4tab:
    w("| " + " | ".join(esc(x) for x in row) + " |")
w("")
w("- 근거 cell: `B1-q4-<method>-condB-n5-shedoff`. 기존 값: `fig/confirmed_values.json` `q4_*_lastV`, `q4_*_maxV` (7/29, n=5, pstdev).")
w("- 원고 L744의 \"146\" 과 \"75–78\" 은 7/24 run의 값이다. 대응 cell 없음 (1절 Q4 행).")
w("")
w("## 3. 3.9 확인: 원고의 누적 위반 지표와 공통 구간의 두 값")
w("")
w("원고의 정의 (인용):")
w("")
w("- `main.tex:609`: \"Failure persistence measures the duration for which $V(t) > \\epsilon$, while cumulative violation captures the time-integrated excess above the threshold.\"")
w("- `main.tex:621` (fig:q13-cumulative caption): \"Cumulative QoS violation $\\int V(t)\\,dt$ over the same runs.\"")
w("- `main.tex:626`: \"computed over a window fixed at $94$\\,s for every method so that the ratio is not an artifact of unequal observation lengths.\"")
w("- 7월 값을 낸 code (`scripts/aggregate_v33_campaign.py` 머리말): \"cumV    time-weighted integral of v_score over the window (1 s samples -> sum)\", 창은 \"a window of fixed length from the first sample\".")
w("")
w("공통 구간의 정의 (`aggregate_v43.py` 머리말, 인용):")
w("")
w("- \"viol_time_common = sum over window rows of dt where v_score_noreset > EPS; dt = next row's epoch - this row's epoch, the last window row runs to min(next row, t0 + W). The part from t0 to the first window row is not counted (no row value there).\"")
w("- \"viol_integral_common = same sum of max(0, v_score_noreset - EPS) * dt.\"")
w("- 창: \"t0 = first rate_change with combo=combination_burst; W from common_window.json\". 주 실험의 W (`per_run.csv` `W_s`): " + "; ".join(f"{k} {'/'.join(sorted(v))} s" for k, v in sorted(WS.items())) + ".")
w("- 지시문 v4.3 3.9의 표: 위반 시간 = \"`v_score_noreset > ε` 인 시간 (s). 행의 값이 다음 행까지 이어진다고 보고 실제 시각으로 더한다\", 위반 적분 = \"max(0, `v_score_noreset` − ε) 를 같은 방식으로 시간에 대해 더한 값\".")
w("")
w("**판정: 다름.**")
w("")
w("| 항목 | 원고 | 위반 적분 (공통 구간) | 위반 시간 (공통 구간) |")
w("|---|---|---|---|")
w("| 피적분 | caption: V(t). 본문: \"excess above the threshold\". 7월 code: v_score (ε를 빼지 않음) | max(0, V − ε) | V > ε 인 시간 (적분이 아니라 길이) |")
w("| V | v_score (reset이 있는 V) | v_score_noreset | v_score_noreset |")
w("| 창의 시작 | 첫 metrics 행 | burst의 첫 rate_change | burst의 첫 rate_change |")
w("| 창의 길이 | 94 s (run이 짧으면 run 전체) | W (64 또는 52 s) | W |")
w("| 시간 가중 | 7월 code는 1 s 행의 합 | 행 간격 dt | 행 간격 dt |")
w("")
w("- 원고 안에서도 caption (∫V dt) 과 본문 (threshold 위의 초과분) 이 다르다. 그래서 원고 정의로 두 가지를 냈다.")
w("- 원고의 \"failure persistence\" 는 본문에서 \"V > ε 인 시간\" 이다. 7월 값은 t_recover − 첫 위반이다 (`docs/main_rerun_report.md` 1절). 위반 시간 (공통 구간) 과도 정의가 다르다. 12월의 t_recover − 첫 위반은 `cells.csv` `persist_from_fv_s` 다.")
w("")
w("원고 정의로 다시 계산한 값 (cell별, 유효 run 전체, 첫 시도 유효만 값은 다를 때 덧붙임). 규칙은 script 머리말:")
w("")
w("| Cell | n | ∫V dt, v_score, 94 s | Σ V (행 합), v_score, 94 s (7월 code) | ∫max(0,V−ε) dt, v_score, 94 s | ∫V dt, v_score_noreset, 94 s | ∫max(0,V−ε) dt, v_score_noreset, 94 s | 위반 적분 (공통) | 위반 시간 (공통, s) | 구간 안의 판정 |")
w("|---|---|---|---|---|---|---|---|---|---|")
for row in t39:
    w("| " + " | ".join(esc(str(x)) for x in row) + " |")
w("")
w("- 94 s 창은 첫 metrics 행부터다. Run이 94 s보다 짧은 cell (예: q4 A, q3 BoundGuard) 은 run 전체를 쓴다. 7월 code와 같다.")
w("- Run의 마지막 행은 dt = 0 이다. 행이 2 s 넘게 빈 곳은 앞 행의 값이 이어진다고 본다 (시간 가중 값만).")
w("")
w("## 4. Q1.5의 7월 값")
w("")
w("- Q1.5는 다시 돌리지 않았다. `tab:b2` 의 값은 모두 7월 값이다.")
w("- Stop-restart β_B=0.5의 22.93% (GPU) 와 22.42% (NPU) 는 \"7월 기록에서 reset으로 누락된 drop을 보정해 재계산한 miss rate\"다. 원고의 20% 는 마지막 행의 drop (0) 으로 계산한 값이다 (`03_offline/offline_report.md` 1-3: 0.1957, 0.1996).")
w("- 복원한 drop 수는 하한이다: GPU 평균 250.2 (run별 238–269), NPU 평균 141.0 (run별 120–155).")
w("- 한계:")
w("  - Drop은 1 s 간격으로만 남아 있다. Reset 직전의 증가분은 빠질 수 있다.")
w("  - 종료 시 미완료 요청은 7월 기록에 없다. 도착 수는 `served + 복원한 drop` 으로 계산했다.")
w("  - 미완료 요청이 없다는 한계는 Q1.5의 모든 cell에 해당한다.")
w("- Pilot 2차의 R15는 새 계측의 검산이다. 7월 값을 확정한 것이 아니다.")
w("")
w("## 5. 7/29 결과와 달라진 cell")
w("")
w("비교 대상: `docs/main_rerun_report.md` 1절의 7/29 cell 표. 12월 값의 정의는 7월과 맞췄다. 회복 k/n과 persist는 `cells.csv` (평가용 V), 종단 V와 cumV는 7월 code의 정의 (v_score, 첫 행부터 94 s 창, 행 합), hot-swap은 `executor.log` 의 \"hot-swap complete\" 줄 수, 착지는 복구한 run의 마지막 `metrics.csv` 행의 combination (복구 run이 없으면 \"—\"). 달라짐의 규칙은 script 머리말 (7월 표의 자릿수로 반올림해 다르면 달라짐). 해석은 붙이지 않는다.")
w("")
w("| Cell | 달라진 항목 (7월 → 12월) |")
w("|---|---|")
for c, diffs in changed:
    w(f"| {c} | " + esc("; ".join(diffs)) + " |")
w("")
w("달라지지 않은 cell: " + (", ".join(c for c, _ in same) if same else "없음") + ".")
w("")
w("Q1.5, Q1.1, C3 (Q1.4) 는 다시 돌리지 않았으므로 이 목록에 없다.")
w("")
w("달라진 조건 (v4.3 1절, 3절):")
w("")
w("- `xfer_lost` (전환 중 유실) 를 센다. Miss rate의 분자에 들어간다 (`(late + qfull + policy + xfer_lost) / arrived`, run 전체).")
w("- F8: revert가 LLM도 복귀 목표로 되돌린다 (`FSRR_REVERT_BG_SYNC=1`). LLM이 있는 revert run의 동작이 7월과 다르다.")
w("- LLM load 시간이 다르다 (`HF_HUB_OFFLINE=1`, cache의 `W8` snapshot).")
w("- Ranking이 다르다: `gkf_*` + 조건 B (7/29는 `deploy_*`). 후보 순서와 구성이 scenario마다 다르다 (`jsa_rerun/REPORT.md` 4절).")
w("- 복구 판정은 `v_score_noreset` 으로 한다. sd는 n−1로 나눈다.")
w("")
open(OUT, "w").write("\n".join(L) + "\n")
print(f"wrote {OUT}: rows {n_rows}, unmapped {n_unmapped}, changed cells {len(changed)}, same {len(same)}, check {CHECK}")
