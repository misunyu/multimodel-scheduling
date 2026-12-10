#!/usr/bin/env python3
"""v4.3 S4: "same candidates, different order" schedules (Q3, Q5; 5 reps each).

The main BoundGuard schedule's cand_1..5 are re-ordered only. Rep r uses the permutation
random.Random(20261208 + r).shuffle([0..4]); if it equals the predicted order (identity), the
seed gets +1000 and is drawn again. combination_stable / combination_burst are copied verbatim
by gen_schedules_jsa.write_derived (redirected to schedules_v43/; existing files untouched).
Writes schedules_v43/ and schedules_v43_index.json.
"""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.argv = sys.argv[:1]
import gen_schedules_jsa as G  # noqa: E402
import check_schedules as C  # noqa: E402

OUT = os.path.join(HERE, "schedules_v43")
SEED0 = 20261208


def main():
    os.makedirs(OUT, exist_ok=True)
    G_OUT = G.OUT
    index = {}
    for sc in ("q3_misprediction", "q5_misprediction"):
        ws, gens, art = G.ws_info(sc)
        main_rel = f"jsa_rerun/05_campaign/schedules/{sc}_{G.MAIN[sc][1]}.yaml"
        main = C.load(main_rel)
        cands = [{k: v.lower() for k, v in C.pl(main, f"cand_{i}").items()} for i in range(1, 6)]
        index[sc] = []
        for r in range(5):
            seed = SEED0 + r
            while True:
                perm = list(range(5))
                random.Random(seed).shuffle(perm)
                if perm != list(range(5)):
                    break
                seed += 1000
            order = [cands[i] for i in perm]
            name = f"shuffle_{sc}_r{r}_s{seed}.yaml"
            G.OUT = OUT     # write_derived reads the main file from G.OUT -> pass through below
            p = _write(sc, name, order, ws, [
                f"# SAME CANDIDATES, DIFFERENT ORDER (v4.3 S4): rep {r}, seed {seed} "
                f"(20261208 + r{', +1000 redraw' if seed != SEED0 + r else ''}).",
                f"# permutation of main cand_1..5 (0-based): {perm}",
                f"# predicted order: {' '.join(G.tag_of(c, ws) for c in cands)}",
                f"# this order     : {' '.join(G.tag_of(c, ws) for c in order)}"], G_OUT)
            index[sc].append({"file": os.path.relpath(p, PROJECT), "rep": r, "seed": seed, "perm": perm,
                              "order": [G.tag_of(c, ws) for c in order],
                              "predicted": [G.tag_of(c, ws) for c in cands]})
    G.OUT = G_OUT
    json.dump(index, open(os.path.join(HERE, "schedules_v43_index.json"), "w"), indent=1)
    print(json.dumps({k: [(e["seed"], e["perm"]) for e in v] for k, v in index.items()}))


def _write(sc, name, order, ws, extra, main_dir):
    # same as G.write_derived, but the main schedule is read from main_dir and written to OUT
    G.OUT = main_dir
    main_p = os.path.join(main_dir, f"{sc}_{G.MAIN[sc][1]}.yaml")
    head, _, blocks = G.split_blocks(open(main_p).read())
    _, gens, _ = G.ws_info(sc)
    lam_b = G.gs.SCENARIOS[sc][2]
    body = [blocks["combination_stable"], "", blocks["combination_burst"], ""]
    for i, pl in enumerate(order, 1):
        body += G.gs.emit_combo(f"cand_{i}", pl, ws, lam_b, gens) + [""]
    keep = [h for h in head if h.strip() and "candidate order: READ FROM" not in h
            and "Q6 ablation corners" not in h and "distinguished by executor mode" not in h]
    hdr = keep + [f"# JSA derived from: {os.path.relpath(main_p, PROJECT)} (sha256 {G.sha256(main_p)})",
                  "# combination_stable / combination_burst copied verbatim from that file; only cand_* "
                  "are new."] + extra + [""]
    out = os.path.join(OUT, name)
    open(out, "w").write("\n".join(hdr + body))
    return out


if __name__ == "__main__":
    main()
