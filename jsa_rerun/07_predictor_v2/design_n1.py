#!/usr/bin/env python3
"""N1 (instruction v5 section 5): fix the design before any equipment run.

Rules (written here before anything is generated; values are not changed afterwards):

  * E-group: for each of the five conditions c (design/conditions.json, from N0 item 4),
    rate vector f x b_c with f in {0.75, 1.25}. Model set, view order, platform and
    background as in c. Buffer = c's buffer (user decision 2026-12-09, n0_check.md 4).
  * N-group: 14 sets drawn with random.Random(20261209) by the plan of 3.1 (redraw when the
    (set, LLM) pair was drawn before or equals a condition's). View order = pool order.
    Rate f x r_ref on every vision view, f in {0.25, 0.5, 1.0}, r_ref = 80 (median of the
    16 condition-B view rates, n0_values.json). Buffer 12 on both platforms (user
    decision). LLM sets: llama1b background, infps 2, --background (Q3/Q5 setting).
  * Rates are written unrounded (emit_combo writes the float; the feeder reads float()).
  * Placements: every model on CPU or the accelerator, 2^n, enumerated as
    itertools.product over [cpu, accelerator] in working-set order (vision views in view
    order, llama1b last) -- the order rankings/generate_rankings.enumerate_placements uses.
    Placement code = first letter of each device in that order (campaign tag_of).
  * run_id = jsa2_<platform>_<workload>_f<f>_<code>. Kind (field `kind`, never parsed from
    run_id): "수집 (LLM 있음)" / "수집 (LLM 없음)" / "anchor".
  * Order: platform block NPU then GPU; inside a block random.Random(20261209).shuffle of
    the collection runs (list built in design order: E-groups by condition then f, then
    N01..N14 by f, placements in enumeration order).
  * Anchor: N01, f = 1.0, all-accelerator. One anchor at the block start, then one after
    every 25 collection runs, and one at the block end when the last chunk is not already
    followed by one. Anchor run_id = jsa2_<platform>_anchor_<k> (k = 1..). Not trained on.
  * Sample groups (3.5): per platform, random.Random(20261211).sample(groups, 15) on that
    platform's evaluation groups in design.json order (a fresh Random per platform, NPU
    first). Fixed here; never changed.
  * Pilot (6): per platform -- 100 s: N01 x f{0.25,0.5,1.0} x {all-CPU, all-acc, vision acc
    + LLM CPU, vision CPU + LLM acc}; N06 x f{0.25,0.5,1.0} x {all-CPU, all-acc, first and
    last of the enumeration without those two}; anchor x3. 60 s: all-CPU and all-acc of N01
    and N06 at f 0.5/1.0, N01's two mixed placements at f 0.5/1.0. Range points (100 s and
    60 s each): the E-group whose largest view rate is highest, f = 1.25, all-acc; N10
    f = 1.0 all-acc and all-CPU. Pilot order per platform: anchor 1 first, the other runs
    shuffled with random.Random(20261209), anchor 2 after half of them, anchor 3 last.
    run_id jsa2p_<platform>_<workload>_f<f>_<code>_L<100|060> (anchor: _anchor_<k>).
  * Run arguments (structure F, path of the exhaustive measurement): mode 1, no trigger,
    --combo-duration combination_stable=15 combination_burst=10 cand_1=75 (60 s: 35),
    --stop-after cand_1, --duration 100 (60), --buffer, --background when the set has an
    LLM; env FSRR_PHASE_TS=1 FSRR_ACCT_CUM=1 FSRR_REVERT_BG_SYNC=1 (campaign), HF_HUB_OFFLINE=1
    by the wrapper.
  * Time estimate (2-8): attempts = 1.07 x run_ids; seconds per attempt 113 (LLM) / 103
    (no LLM) for 100 s, minus 40 for 60 s.

usage: design_n1.py   (writes design/design.json, design.md, schedules_100/, schedules_060/,
                       design.sha256)
"""
import hashlib, itertools, json, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
D = os.path.join(HERE, "design")
sys.path.insert(0, HERE)
import gen_schedules_v2 as G

POOL = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "resnet50", "mobilenet_v2"]
LLM = "llama1b"
PLAN = [(3, True)] * 5 + [(3, False)] * 4 + [(4, False)] * 3 + [(2, True)] * 2
F_E, F_N = (0.75, 1.25), (0.25, 0.5, 1.0)
SEED_SETS, SEED_ORDER, SEED_SAMPLE = 20261209, 20261209, 20261211
BUFFER_N = 12
ANCHOR_EVERY = 25
PLATFORMS = ("npu", "gpu")        # block order
LEN = {100: ("combination_stable=15", "combination_burst=10", "cand_1=75"),
       60: ("combination_stable=15", "combination_burst=10", "cand_1=35")}
ENV = {"FSRR_PHASE_TS": "1", "FSRR_ACCT_CUM": "1", "FSRR_REVERT_BG_SYNC": "1"}
SEC = {(100, True): 113, (100, False): 103, (60, True): 73, (60, False): 63}
RETRY = 1.07
COND_PLAT = {"Q1.3 GPU": "gpu", "Q1.3 NPU": "npu", "Q3": "gpu", "Q5": "npu", "Q4": "gpu"}
COND_ID = {"Q1.3 GPU": "E_Q1.3", "Q1.3 NPU": "E_Q1.3", "Q3": "E_Q3", "Q5": "E_Q5", "Q4": "E_Q4"}


def fstr(f):
    return f"{f:.2f}".rstrip("0").rstrip(".") if f != int(f) else f"{f:.1f}"


def draw_sets(conds):
    taken = {(tuple(v["model"] for v in c["views"]), bool(c["background"])) for c in conds.values()}
    rng, got = random.Random(SEED_SETS), []
    redraws = 0
    for k, llm in PLAN:
        while True:
            s = tuple(sorted(rng.sample(POOL, k), key=POOL.index))
            if (s, llm) in got or (s, llm) in taken:
                redraws += 1
                continue
            got.append((s, llm))
            break
    return got, redraws


def placements(ws, acc):
    out = []
    for assign in itertools.product(["cpu", acc], repeat=len(ws)):
        pl = dict(zip(ws, assign))
        out.append(("".join(pl[m][0] for m in ws), pl))
    return out


def groups(conds, sets, r_ref):
    G_ = []
    for name, c in conds.items():
        pl = COND_PLAT[name]
        vis = [v["model"] for v in c["views"]]
        ws = vis + ([LLM] if c["background"] else [])
        for f in F_E:
            G_.append({"platform": pl, "workload": COND_ID[name], "f": f, "family": "E", "condition": name,
                       "vision": vis, "ws": ws, "has_llm": bool(c["background"]),
                       "rate": round(f * c["views"][0]["rate_B"], 6), "buffer": c["buffer"],
                       "rate_B": c["views"][0]["rate_B"]})
            assert len({v["rate_B"] for v in c["views"]}) == 1
    for pl in PLATFORMS:
        pass
    for i, (s, llm) in enumerate(sets, 1):
        for pl in ("gpu", "npu"):
            for f in F_N:
                G_.append({"platform": pl, "workload": f"N{i:02d}", "f": f, "family": "N", "condition": None,
                           "vision": list(s), "ws": list(s) + ([LLM] if llm else []), "has_llm": llm,
                           "rate": round(f * r_ref, 6), "buffer": BUFFER_N})
    return G_


def run_of(g, code, pl, prefix, length, extra=""):
    acc = g["platform"]
    rid = f"{prefix}_{acc}_{g['workload']}_f{fstr(g['f'])}_{code}{extra}"
    return {"run_id": rid, "kind": "수집 (LLM 있음)" if g["has_llm"] else "수집 (LLM 없음)",
            "platform": acc, "workload": g["workload"], "f": g["f"], "family": g["family"],
            "placement_code": code, "placement": pl, "ws": g["ws"], "vision": g["vision"],
            "has_llm": g["has_llm"], "rate": g["rate"], "buffer": g["buffer"], "background": g["has_llm"],
            "length_s": length, "durations": list(LEN[length]), "stop_after": "cand_1", "mode": 1,
            "triggers": [], "env": ENV,
            "schedule": sched_rel(g, code, length),
            "tag": rid.replace("jsa2p_", "jsa2p").replace("jsa2_", "jsa2")}


def sched_rel(g, code, length):
    return (f"jsa_rerun/07_predictor_v2/design/schedules_{length:03d}/"
            f"{g['platform']}_{g['workload']}_f{fstr(g['f'])}_{code}.yaml")


def write_schedule(g, code, pl, length):
    p = os.path.join(PROJECT, sched_rel(g, code, length))
    gens = [LLM] if g["has_llm"] else []
    hdr = [f"# GENERATED by jsa_rerun/07_predictor_v2/design_n1.py (instruction v5 N1) -- do not hand-edit.",
           f"# structure F: combination_stable, combination_burst, cand_1 = placement {code} at the target rate",
           f"# platform      : cpu-{g['platform']}",
           f"# workload      : {g['workload']} (f = {g['f']}){' condition ' + g['condition'] if g['condition'] else ''}",
           f"# working set   : {g['ws']}  (foreground vision = {g['vision']}, background generative = {gens})",
           f"# lambda        : {g['rate']} fps/view on every block (generative {G.gs.GEN_FPS} req/s); uniform L_SLO {G.gs.SLO_UNIFORM_MS} ms",
           f"# buffer        : {g['buffer']} (run argument --buffer)",
           f"# run length    : {length} s (run argument --combo-duration {' '.join(LEN[length])})",
           f"# active background: {gens if gens else 'none'}"]
    open(p, "w").write(G.emit_schedule(hdr, pl, g["ws"], g["rate"], gens))
    return p


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    conds = json.load(open(os.path.join(D, "conditions.json")))
    n0 = json.load(open(os.path.join(HERE, "n0_values.json")))
    r_ref = st.median(v["rate_B"] for c in conds.values() for v in c["views"])
    assert r_ref == n0["item4_r_ref_median"] == 80
    sets, redraws = draw_sets(conds)
    GR = groups(conds, sets, r_ref)
    for ln in (100, 60):
        os.makedirs(os.path.join(D, f"schedules_{ln:03d}"), exist_ok=True)
    # collection runs (design order) and schedules
    coll = {p: [] for p in PLATFORMS}
    for g in GR:
        g["placements"] = [c for c, _ in placements(g["ws"], g["platform"])]
        for code, pl in placements(g["ws"], g["platform"]):
            for ln in (100, 60):
                write_schedule(g, code, pl, ln)
            coll[g["platform"]].append(run_of(g, code, pl, "jsa2", 100))
    # anchor group
    anc_g = {p: next(g for g in GR if g["platform"] == p and g["workload"] == "N01" and g["f"] == 1.0)
             for p in PLATFORMS}
    anc_code = {p: anc_g[p]["placements"][-1] for p in PLATFORMS}      # last in product order = all-acc
    for p in PLATFORMS:
        assert set(anc_code[p]) == {p[0]}
    # order + anchors
    order = []
    for p in PLATFORMS:
        rs = list(coll[p])
        random.Random(SEED_ORDER).shuffle(rs)
        k = 0
        def anchor():
            nonlocal k
            k += 1
            g = anc_g[p]
            r = run_of(g, anc_code[p], dict(zip(g["ws"], [p] * len(g["ws"]))), "jsa2", 100)
            r.update({"run_id": f"jsa2_{p}_anchor_{k}", "kind": "anchor", "tag": f"jsa2{p}anchor{k}",
                      "anchor_k": k})
            return r
        order.append(anchor())
        for i, r in enumerate(rs, 1):
            order.append(r)
            if i % ANCHOR_EVERY == 0:
                order.append(anchor())
        if order[-1]["kind"] != "anchor":
            order.append(anchor())
    for i, r in enumerate(order):
        r["order"] = i
    # sample groups (3.5)
    sample = {}
    for p in PLATFORMS:
        gl = [f"{g['platform']}|{g['workload']}|{g['f']}" for g in GR if g["platform"] == p]
        sample[p] = random.Random(SEED_SAMPLE).sample(gl, 15)
    # pilot
    pilot = []
    for p in PLATFORMS:
        g = lambda w, f: next(x for x in GR if x["platform"] == p and x["workload"] == w and x["f"] == f)
        n01, n06 = g("N01", 1.0), g("N06", 1.0)
        acc = p[0]
        c_allc = lambda gg: "c" * len(gg["ws"])
        c_alla = lambda gg: acc * len(gg["ws"])
        n01_vacc_llmc = acc * len(n01["vision"]) + "c"
        n01_vc_llmacc = "c" * len(n01["vision"]) + acc
        mid06 = [c for c in n06["placements"] if c not in (c_allc(n06), c_alla(n06))]
        P = []
        for f in F_N:
            for code in (c_allc(n01), c_alla(n01), n01_vacc_llmc, n01_vc_llmacc):
                P.append((g("N01", f), code, 100, "pilot"))
            for code in (c_allc(n06), c_alla(n06), mid06[0], mid06[-1]):
                P.append((g("N06", f), code, 100, "pilot"))
        for f in (0.5, 1.0):
            for w in ("N01", "N06"):
                gg = g(w, f)
                P.append((gg, c_allc(gg), 60, "pilot60"))
                P.append((gg, c_alla(gg), 60, "pilot60"))
            P.append((g("N01", f), n01_vacc_llmc, 60, "pilot60"))
            P.append((g("N01", f), n01_vc_llmacc, 60, "pilot60"))
        eg = [x for x in GR if x["platform"] == p and x["family"] == "E" and x["f"] == 1.25]
        top = max(eg, key=lambda x: x["rate"])
        n10 = g("N10", 1.0)
        for gg, code in ((top, c_alla(top)), (n10, c_alla(n10)), (n10, c_allc(n10))):
            for ln in (100, 60):
                P.append((gg, code, ln, "range"))
        runs = []
        for gg, code, ln, role in P:
            pl = dict(zip(gg["ws"], [{"c": "cpu"}.get(ch, p) for ch in code]))
            r = run_of(gg, code, pl, "jsa2p", ln, f"_L{ln:03d}")
            r["pilot_role"] = role
            runs.append(r)
        random.Random(SEED_ORDER).shuffle(runs)
        def panchor(k):
            gg = anc_g[p]
            r = run_of(gg, anc_code[p], dict(zip(gg["ws"], [p] * len(gg["ws"]))), "jsa2p", 100)
            r.update({"run_id": f"jsa2p_{p}_anchor_{k}", "kind": "anchor", "tag": f"jsa2p{p}anchor{k}",
                      "anchor_k": k, "pilot_role": "anchor"})
            return r
        half = len(runs) // 2
        pilot += [panchor(1)] + runs[:half] + [panchor(2)] + runs[half:] + [panchor(3)]
    for i, r in enumerate(pilot):
        r["order"] = i
    # estimates
    def est(rs, length=None):
        s = sum(SEC[(length or r["length_s"], r["has_llm"])] for r in rs) * RETRY
        return round(s / 3600, 2)
    ids = [r["run_id"] for r in order] + [r["run_id"] for r in pilot]
    assert len(ids) == len(set(ids)), "duplicate run_id"
    design = {
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(timespec="seconds"),
        "instruction": "instruction_v5.md (sha256 0aee6ad5…)", "criteria": "평가기준 v7 (sha256 e9614e7b…)",
        "rules": {
            "pool": POOL, "llm": LLM, "plan": [[k, l] for k, l in PLAN], "seed_sets": SEED_SETS,
            "seed_order": SEED_ORDER, "seed_sample": SEED_SAMPLE, "f_E": F_E, "f_N": F_N, "r_ref": r_ref,
            "slo_ms": 15, "anchor_every": ANCHOR_EVERY, "platform_block_order": list(PLATFORMS),
            "placement_enumeration": "itertools.product([cpu, accelerator]) over working-set order (vision, then llama1b)",
            "rates_rounded": False,
            "arrival_check_case_b_allowed": False,
            "arrival_check_case_b_reason": "n0_check.md 15: feeder n_copies = int((now-last)/interval) has no cap and "
                                           "catches up after a stall; no per-interval bound in code",
            "y3_cpu_llm_case": 3,
            "y3_cpu_llm_case_reason": "n0_check.md 10: July rows y3=0 but masked from y3 training; ranking adds beta*y3_pred "
                                      "for every generative candidate",
            "buffer": {"E": "condition's buffer (Q1.3 2, Q3/Q5 12, Q4 300)", "N": BUFFER_N,
                       "note": "지시문 3.1의 규칙 (가장 많이 쓰인 값) 이 동률이라 정해지지 않았다 (GPU 2/12/300 각 1, NPU 2/12 각 1; "
                               "주 실험 run 수로도 2와 12가 동률). Buffer는 과부하를 drop (2) 으로 보일지 latency (12, 300) 로 "
                               "보일지를 바꿔 SLO 판정에 영향을 준다. 그래서 수집 전에 사용자가 정했다 (2026-12-09): E-group은 "
                               "그 조건의 값, N-group은 12. Buffer는 feature 37개에 없다.",
                       "decided_by": "user, 2026-12-09, before collection"},
            "buffer2_lossless_rule": "E-group with buffer 2 (E_Q1.3): SLO verdict always shown with lossless flag; "
                                     "count placements 만족 with drops",
            "run_args": {"mode": 1, "triggers": [], "stop_after": "cand_1", "durations": {str(k): v for k, v in LEN.items()},
                         "env": ENV, "HF_HUB_OFFLINE": "1 (wrapper)"},
            "estimate_sec_per_attempt": {f"{k[0]}s_{'llm' if k[1] else 'nollm'}": v for k, v in SEC.items()},
            "estimate_retry_factor": RETRY,
            "e_window_rule": "E = floor(min(planned_end - t_wr) - 2) over runs of that length (pilot)",
            "o_window_rule": "o in {10,15,25}: median |y2(o)-y2(25)| <= 0.01, first of 10, 15, else 25 (pilot, rc_arr y2)",
        },
        "n_sets": {f"N{i:02d}": {"vision": list(s), "llm": l} for i, (s, l) in enumerate(sets, 1)},
        "n_set_redraws": redraws,
        "groups": [{k: v for k, v in g.items()} for g in GR],
        "sample_groups": sample,
        "anchor": {p: {"workload": "N01", "f": 1.0, "placement_code": anc_code[p]} for p in PLATFORMS},
        "collection": order,
        "pilot": pilot,
        "counts": {
            "groups": {p: sum(1 for g in GR if g["platform"] == p) for p in PLATFORMS},
            "collection_runs": {p: sum(1 for r in order if r["platform"] == p and r["kind"] != "anchor") for p in PLATFORMS},
            "anchor_runs": {p: sum(1 for r in order if r["platform"] == p and r["kind"] == "anchor") for p in PLATFORMS},
            "E_runs": sum(1 for r in order if r.get("family") == "E" and r["kind"] != "anchor"),
            "pilot": {"100": sum(1 for r in pilot if r["length_s"] == 100), "60": sum(1 for r in pilot if r["length_s"] == 60)},
        },
        "estimate_h": {"pilot": est(pilot), "N3_100s": est(order, 100), "N3_60s": est(order, 60)},
    }
    out = os.path.join(D, "design.json")
    json.dump(design, open(out, "w"), indent=1, ensure_ascii=False)
    open(os.path.join(D, "design.sha256"), "w").write(f"{sha(out)}  design.json\n")
    print(json.dumps({"n_sets": design["n_sets"], "redraws": redraws, "counts": design["counts"],
                      "estimate_h": design["estimate_h"], "sample": sample}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
