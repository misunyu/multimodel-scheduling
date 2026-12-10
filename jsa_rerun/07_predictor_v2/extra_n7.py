#!/usr/bin/env python3
"""N7 extra runs (instruction v5 11절, criteria v7 10절). Written before any N7 run.

Order check (no run): for each of the five conditions, the candidate order BoundGuard
actually walks = cand_1..5 minus candidates whose placement equals the burst placement
(boundguard.py auto-advance guard: "placement identical to the current (violating)
placement"). Burst = the main schedule's combination_burst (gkf_* condition-B rank 1).
gkf_* order: the main schedule's cand_1..5. New order: rc_arr condition-B ranking
(eval/rankings_rc, full model) ranks 1-5. Same -> "순서 같음", no run. Exhaustive verdicts
are not looked at for this choice.
Schedule: the main schedule's combination_stable / combination_burst blocks verbatim
(gen_shuffle_v43._write way), new cand_1..5 = rc_arr ranks 1-5, written to
extra_runs/schedules/; checked with 05_campaign/check_schedules.check_run against the main
BoundGuard rep-0 run (FAIL -> not run).
Runs: BoundGuard x 5 per condition, arguments = the main BoundGuard spec (mode, durations,
triggers, buffer, background, duration), env = v4.3 switches (FSRR_PHASE_TS, FSRR_ACCT_CUM,
FSRR_REVERT_BG_SYNC = 1), tag jsa2x<sc>_BoundGuard, rep 0-4, run_id B7-<sc>-rc_arr-BoundGuard-r<k>.
Completion / retry: v4.3 (06_results/judge.judge, up to 3 attempts, else 미완료).
Burst comparison (no run): rc_arr rank 1 with the inputs the main schedule used for the burst
(condition B) vs the burst placement, with the exhaustive verdict of that rank 1.
usage: extra_n7.py --plan | --run
"""
import argparse, datetime, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
CAMP = os.path.join(PROJECT, "jsa_rerun", "05_campaign")
sys.path.insert(0, CAMP)
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
P = lambda *a: os.path.join(HERE, "extra_runs", *a)
SHORT = {"q13gpu": "q13_persistence_gpu", "q13npu": "q13_persistence_npu", "q3": "q3_misprediction",
         "q5": "q5_misprediction", "q4": "q4_infeasible"}
RK = {"q13gpu": "ranking_Q1_3_persist_v3_cpu-gpu__rc_arr_B_b1.0.json",
      "q13npu": "ranking_Q1_3_persist_v3_cpu-npu__rc_arr_B_b1.0.json",
      "q3": "ranking_Q3Q6_paper_v3_cpu-gpu__rc_arr_B_b1.0.json",
      "q5": "ranking_Q5_paper_v3_cpu-npu__rc_arr_B_b1.0.json",
      "q4": "ranking_Q4_heavy4_cpu-gpu__rc_arr_B_b1.0.json"}
ENV = {"FSRR_PHASE_TS": "1", "FSRR_ACCT_CUM": "1", "FSRR_REVERT_BG_SYNC": "1"}


def plan():
    sys.argv = sys.argv[:1]
    import gen_schedules_jsa as G
    import check_schedules as C
    camp = json.load(open(os.path.join(CAMP, "campaign_plan.json")))["runs"]
    ora = json.load(open(os.path.join(PROJECT, "jsa_rerun/06_results/oracle_final.json")))["conditions"]
    os.makedirs(P("schedules"), exist_ok=True)
    out = {"conditions": {}, "runs": []}
    for s, sc in SHORT.items():
        ws, gens, _ = G.ws_info(sc)
        main_run = next(r for r in camp if r["scenario"] == s and r["bundle"] == 1 and r["method"] == "BoundGuard"
                        and r["rep"] == 0)
        main = C.load(main_run["schedule"])
        burst = {k: v.lower() for k, v in C.pl(main, "combination_burst").items()}
        old = [{k: v.lower() for k, v in C.pl(main, f"cand_{i}").items()} for i in range(1, 6)]
        R = json.load(open(os.path.join(HERE, "eval", "rankings_rc", RK[s])))["ranking"]
        new = [{v["model"]: v["device"] for v in e["placement"].values()} for e in R[:5]]
        tag = lambda p: G.tag_of(p, ws)
        eff_old = [tag(p) for p in old if p != burst]
        eff_new = [tag(p) for p in new if p != burst]
        pls = {p["placement"]: p for p in ora[s]["placements"]}
        c = {"burst": tag(burst), "gkf_cands": [tag(p) for p in old], "new_cands": [tag(p) for p in new],
             "gkf_effective": eff_old, "new_effective": eff_new, "same_order": eff_old == eff_new,
             "new_rank1": tag(new[0]), "new_rank1_equals_burst": new[0] == burst,
             "new_rank1_exhaustive": f"{pls[tag(new[0])]['n_ok']}/{pls[tag(new[0])]['n_valid']} "
                                     f"({pls[tag(new[0])]['summary']})",
             "burst_exhaustive": f"{pls[tag(burst)]['n_ok']}/{pls[tag(burst)]['n_valid']} ({pls[tag(burst)]['summary']})"}
        if not c["same_order"]:
            main_p = os.path.join(PROJECT, main_run["schedule"])
            head, _, blocks = G.split_blocks(open(main_p).read())
            lam_b = G.gs.SCENARIOS[sc][2]
            body = [blocks["combination_stable"], "", blocks["combination_burst"], ""]
            for i, p in enumerate(new, 1):
                body += G.gs.emit_combo(f"cand_{i}", p, ws, lam_b, gens) + [""]
            keep = [h for h in head if h.strip() and "candidate order: READ FROM" not in h
                    and "Q6 ablation corners" not in h and "distinguished by executor mode" not in h]
            hdr = keep + [f"# JSA derived from: {os.path.relpath(main_p, PROJECT)} (sha256 {G.sha256(main_p)})",
                          "# combination_stable / combination_burst copied verbatim from that file; only cand_* "
                          "are new.",
                          f"# N7 (instruction v5 11절): cand_1..5 = rc_arr condition-B ranks 1-5 "
                          f"(07_predictor_v2/eval/rankings_rc/{RK[s]})", ""]
            fn = P("schedules", f"rc_arr_{sc}.yaml")
            open(fn, "w").write("\n".join(hdr + body))
            c["schedule"] = os.path.relpath(fn, PROJECT)
            for k in range(5):
                r = {k2: main_run[k2] for k2 in ("scenario", "method", "mode", "durations", "triggers", "stop_after",
                                                  "buffer", "background", "duration", "perframe")}
                r.update({"run_id": f"B7-{s}-rc_arr-BoundGuard-r{k}", "rep": k, "tag": f"jsa2x{s}_BoundGuard",
                          "schedule": c["schedule"], "env": dict(ENV)})
                errs = C.check_run(r, main, main_run)
                if errs:
                    raise SystemExit(f"check_schedules FAIL {r['run_id']}: {errs}")
                out["runs"].append(r)
            c["check_schedules"] = "OK"
        out["conditions"][s] = c
    json.dump(out, open(P("plan.json"), "w"), indent=1, ensure_ascii=False)
    return out


def run():
    import judge
    import run_campaign_jsa as rcj
    pl = json.load(open(P("plan.json")))
    state_p = P("extra_state.jsonl")
    out_root = P("runs")
    os.makedirs(out_root, exist_ok=True)
    state = [json.loads(l) for l in open(state_p)] if os.path.isfile(state_p) else []
    ok, info = rcj.devices_ok()
    print(f"device check: {ok} {info}", flush=True)
    if not ok:
        return 2
    for r in pl["runs"]:
        hist = [x for x in state if x["run_id"] == r["run_id"]]
        if any(x.get("run_status") for x in hist):
            continue
        while True:
            attempt = len(hist) + 1
            env = {k: v for k, v in os.environ.items() if not k.startswith("FSRR_")}
            env.update(r["env"])
            t0 = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            p = subprocess.run(rcj.cmd_of(r, out_root), cwd=PROJECT, env=env, capture_output=True, text=True)
            rd = next((l.split("run_dir=", 1)[1].split()[0] for l in p.stdout.splitlines() if "run_dir=" in l), None)
            v = judge.judge(rd, r["method"]) if rd else {"verdict": "실행 실패", "missing": ["no run directory"]}
            line = {"run_id": r["run_id"], "attempt": attempt, "started_utc": t0,
                    "run_dir": os.path.relpath(rd, PROJECT) if rd else None,
                    **{k: v.get(k) for k in ("verdict", "path", "executor_rc", "missing", "v34_reasons", "n_exec_start",
                                             "n_exec_start_planned", "llm_reasons", "llm_flags") if k in v}}
            hist.append(line)
            if v["verdict"] == "유효":
                line["run_status"] = "완료"
            elif attempt >= 3:
                line["run_status"] = "미완료"
            with open(state_p, "a") as f:
                f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
            state.append(line)
            print(f"{r['run_id']} attempt {attempt}: {v['verdict']} path={v.get('path')} dir={line['run_dir']}",
                  flush=True)
            if line.get("run_status"):
                break
    print("list done", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.plan:
        o = plan()
        print(json.dumps(o["conditions"], indent=1, ensure_ascii=False))
        print("runs", len(o["runs"]))
    elif a.run:
        sys.exit(run())
