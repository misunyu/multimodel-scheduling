#!/usr/bin/env python3
"""JSA I5: schedules for the v3.1 campaign, into jsa_rerun/05_campaign/schedules/.

scripts/generate_schedules.py is imported as a module; only OUT_DIR and the ranking
paths are changed, in memory. Nothing in schedules/ or rankings/ is written.

Order of work (v3.1 I5):
  1. main schedules: gkf_* + condition B ranking (01_rankings_gkf/out), via
     generate_schedules.generate() -> <sc>_<plat>.yaml, _failure_only, _reapply_top1.
  2. every other schedule copies the main schedule's combination_stable and
     combination_burst blocks VERBATIM and writes only new cand_* blocks. The ranking
     is never altered and fed back to the generator (that would move the top1 burst).

Kinds written here: main, exhaustive (2^N, cand_1 = one placement), random order
(Q3, Q5; seed 20261207 + r), N_cand sensitivity (Q3, condition A top-5 / top-7).
Oracle-direct / Oracle-first are written later by gen_oracle_schedules() once the
oracle placement is fixed by rule (5절 4.2).
"""
import hashlib, importlib.util, itertools, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "schedules")
RK = "jsa_rerun/01_rankings_gkf/out"

spec = importlib.util.spec_from_file_location("gs", os.path.join(PROJECT, "scripts", "generate_schedules.py"))
gs = importlib.util.module_from_spec(spec); spec.loader.exec_module(gs)
gs.OUT_DIR = OUT                               # in-memory redirect (scripts/ file untouched)

# scenario -> (ranking stem, platform). Rates (lam_stable, lam_burst) come from gs.SCENARIOS
# unchanged, so they equal the 7/29 schedules.
MAIN = {
    "q13_persistence_gpu": ("Q1_3_persist_v3", "cpu-gpu"),
    "q13_persistence_npu": ("Q1_3_persist_v3", "cpu-npu"),
    "q3_misprediction":    ("Q3Q6_paper_v3", "cpu-gpu"),
    "q6_ablation":         ("Q3Q6_paper_v3", "cpu-gpu"),
    "q5_misprediction":    ("Q5_paper_v3", "cpu-npu"),
    "q4b_control":         ("Q4b_control_v3", "cpu-gpu"),
    "q4_infeasible":       ("Q4_heavy4", "cpu-gpu"),
}
# exhaustive-measurement conditions (4.2): Q1.3 GPU, Q1.3 NPU, Q3, Q5, Q4
EXH = ["q13_persistence_gpu", "q13_persistence_npu", "q3_misprediction", "q5_misprediction",
       "q4_infeasible"]
RANDOM_SC = ["q3_misprediction", "q5_misprediction"]
SEED0 = 20261207


def ranking_rel(stem, plat, cond):
    return f"{RK}/ranking_{stem}_{plat}__gkf_{cond}_b1.0.json"


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def split_blocks(text):
    """header lines (leading '#'/blank) and {top-level key: block text} in file order."""
    lines = text.splitlines()
    head, i = [], 0
    while i < len(lines) and (lines[i].startswith("#") or not lines[i].strip()):
        head.append(lines[i]); i += 1
    blocks, order, cur = {}, [], None
    for ln in lines[i:]:
        if ln and not ln.startswith(" ") and ln.endswith(":"):
            cur = ln[:-1]; order.append(cur); blocks[cur] = [ln]
        elif cur is not None:
            blocks[cur].append(ln)
    return head, order, {k: "\n".join(v).rstrip("\n") for k, v in blocks.items()}


def ws_info(sc):
    stem, plat = MAIN[sc]
    art = json.load(open(os.path.join(PROJECT, ranking_rel(stem, plat, "B"))))
    ws = art["_provenance"]["workload"]["working_set"]
    gens = [m for m in ws if m in ("llama1b", "qwen2_vl")]
    return ws, gens, art


def pl_of(entry):
    return {v["model"]: v["device"] for v in entry["placement"].values()}


def tag_of(pl, ws):
    return "".join(pl[m][0] for m in ws)          # e.g. ggcg = yolo11s@gpu ...


def write_derived(sc, name, cands, header_extra):
    """New schedule = main header + extra lines, main stable+burst verbatim, new cands."""
    main_p = os.path.join(OUT, f"{sc}_{MAIN[sc][1]}.yaml")
    head, order, blocks = split_blocks(open(main_p).read())
    ws, gens, _ = ws_info(sc)
    lam_b = gs.SCENARIOS[sc][2]
    body = [blocks["combination_stable"], "", blocks["combination_burst"], ""]
    for i, pl in enumerate(cands, 1):
        body += gs.emit_combo(f"cand_{i}", pl, ws, lam_b, gens) + [""]
    keep = [h for h in head if h.strip() and "candidate order: READ FROM" not in h
            and "Q6 ablation corners" not in h and "distinguished by executor mode" not in h]
    hdr = keep + [f"# JSA derived from: {os.path.relpath(main_p, PROJECT)}"
                                            f" (sha256 {sha256(main_p)})",
                                            "# combination_stable / combination_burst copied verbatim"
                                            " from that file; only cand_* are new."] + header_extra + [""]
    out = os.path.join(OUT, name)
    open(out, "w").write("\n".join(hdr + body))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    index = {"main": {}, "exhaustive": {}, "random": {}, "ncand": {}}
    # 1. main
    for sc, (stem, plat) in MAIN.items():
        lam_s, lam_b = gs.SCENARIOS[sc][1], gs.SCENARIOS[sc][2]
        out, top, ws, gens = gs.generate(sc, ranking_rel(stem, plat, "B"), lam_s, lam_b)
        index["main"][sc] = {"file": os.path.relpath(out, PROJECT), "ranking": ranking_rel(stem, plat, "B"),
                             "lam": [lam_s, lam_b], "top5": [pl_of(e) for e in top]}
        print(f"[main] {sc}: {os.path.relpath(out, PROJECT)}")
    # 2. exhaustive: every placement of the ranking (= enumerate_placements, 2^N)
    for sc in EXH:
        ws, gens, art = ws_info(sc)
        main_p = os.path.join(OUT, f"{sc}_{MAIN[sc][1]}.yaml")
        burst = {}
        import yaml
        cfg = yaml.safe_load(open(main_p))
        burst = {e["model"]: e["execution"] for e in cfg["combination_burst"].values()}
        ents = []
        for e in art["ranking"]:
            pl = pl_of(e)
            t = tag_of(pl, ws)
            same = (pl == burst)
            name = f"exh_{sc}_{t}.yaml"
            write_derived(sc, name, [pl], [
                f"# EXHAUSTIVE: cand_1 = placement {t} (condition-B gkf rank {e['rank']}).",
                f"# burst placement identical: {'yes -> 전환 없음' if same else 'no'}"])
            ents.append({"file": f"jsa_rerun/05_campaign/schedules/{name}", "placement": pl, "tag": t,
                         "rank_B": e["rank"], "no_transition": same})
        assert len(ents) == 2 ** len(ws), (sc, len(ents))
        index["exhaustive"][sc] = ents
        print(f"[exh] {sc}: {len(ents)} placements")
    # 3. random order (seed 20261207 + r): shuffle the 2^N placements, first 5 = cand_1..5
    for sc in RANDOM_SC:
        ws, gens, art = ws_info(sc)
        base = sorted((pl_of(e) for e in art["ranking"]), key=lambda p: tag_of(p, ws))
        index["random"][sc] = []
        for r in range(5):
            seed = SEED0 + r
            order = list(base)
            random.Random(seed).shuffle(order)
            first5 = order[:5]
            name = f"rand_{sc}_s{seed}.yaml"
            write_derived(sc, name, first5, [
                f"# RANDOM ORDER: seed {seed} (= 20261207 + rep {r}); base order = placements "
                f"sorted by device tag over {ws}.",
                f"# shuffled order: {' '.join(tag_of(p, ws) for p in order)}",
                f"# cand_1..5 = first five: {' '.join(tag_of(p, ws) for p in first5)}"])
            index["random"][sc].append({"file": f"jsa_rerun/05_campaign/schedules/{name}", "seed": seed,
                                        "rep": r, "order": [tag_of(p, ws) for p in order],
                                        "cands": [tag_of(p, ws) for p in first5]})
        print(f"[rand] {sc}: 5 seeds")
    # 4. N_cand sensitivity: Q3, condition A ranking, top-5 and top-7
    sc = "q3_misprediction"
    stem, plat = MAIN[sc]
    art_a = json.load(open(os.path.join(PROJECT, ranking_rel(stem, plat, "A"))))
    ws, gens, _ = ws_info(sc)
    for n in (5, 7):
        cands = [pl_of(e) for e in art_a["ranking"][:n]]
        name = f"ncand{n}_{sc}_condA.yaml"
        write_derived(sc, name, cands, [
            f"# N_CAND SENSITIVITY: cand_1..{n} = gkf_* condition A top-{n} "
            f"({ranking_rel(stem, plat, 'A')}, sha256 {sha256(os.path.join(PROJECT, ranking_rel(stem, plat, 'A')))}).",
            "# burst = main-experiment burst (copied), not condition A's top1."])
        index["ncand"][n] = {"file": f"jsa_rerun/05_campaign/schedules/{name}",
                             "cands": [tag_of(p, ws) for p in cands]}
    print("[ncand] q3: top-5, top-7")
    json.dump(index, open(os.path.join(HERE, "schedules_index.json"), "w"), indent=1)


def gen_oracle_schedules(sc, oracle_pl):
    """Oracle-direct (cand_1 = oracle) and Oracle-first (cand_1 = oracle, cand_2..5 =
    condition-B ranking minus the oracle, top 4). Called after 4.2 fixes the oracle."""
    ws, gens, art = ws_info(sc)
    rest = [pl_of(e) for e in art["ranking"] if pl_of(e) != oracle_pl][:4]
    t = tag_of(oracle_pl, ws)
    a = write_derived(sc, f"oracle_direct_{sc}.yaml", [oracle_pl],
                      [f"# ORACLE-DIRECT: cand_1 = oracle placement {t} (rule 4.2)."])
    b = write_derived(sc, f"oracle_first_{sc}.yaml", [oracle_pl] + rest,
                      [f"# ORACLE-FIRST: cand_1 = oracle {t}; cand_2..5 = condition-B ranking minus oracle, top 4."])
    return a, b


if __name__ == "__main__":
    main()
