#!/usr/bin/env python3
"""JSA 4.6 campaign driver: plan with unique run_ids, run, judge (4.7), resume by run_id.

  plan   -> write campaign_plan.json (bundles 1-3 known now) + pilot_plan.json, check
            run_id uniqueness and bundle counts against the 4.6 table.
  run    -> execute a plan's bundle (or listed run_ids) through run_scenario_jsa.py;
            append one line per attempt to the state file; skip run_ids whose last
            verdict is 유효; stop after 3 failed attempts of one run_id.

Method -> executor arguments are taken from scripts/run_campaign.method_args (imported,
not copied), so they equal the 7/29 settings. Per-scenario buffer/background equal the
7/29 manifests (03_offline: q13*/q4b buffer 2, q3/q6/q5 buffer 12 + background,
q4 buffer 300).
"""
import argparse, collections, datetime, importlib.util, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
PY = os.path.join(PROJECT, ".venv", "bin", "python3")
WRAP = os.path.join(HERE, "run_scenario_jsa.py")
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))

spec = importlib.util.spec_from_file_location("rc", os.path.join(PROJECT, "scripts", "run_campaign.py"))
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)

SCH = "jsa_rerun/05_campaign/schedules"
SC = {  # short: (scenario, platform, buffer, background)
    "q13gpu": ("q13_persistence_gpu", "cpu-gpu", 2, False),
    "q13npu": ("q13_persistence_npu", "cpu-npu", 2, False),
    "q3": ("q3_misprediction", "cpu-gpu", 12, True),
    "q6": ("q6_ablation", "cpu-gpu", 12, True),
    "q5": ("q5_misprediction", "cpu-npu", 12, True),
    "q4b": ("q4b_control", "cpu-gpu", 2, False),
    "q4": ("q4_infeasible", "cpu-gpu", 300, False),
}
MAIN_METHODS = {"q13gpu": ["Static", "Stop-restart", "Adaptive", "BoundGuard"],
                "q13npu": ["Static", "Stop-restart", "Adaptive", "BoundGuard"],
                "q3": ["Static", "Stop-restart", "Adaptive", "BoundGuard"],
                "q5": ["Static", "Stop-restart", "Adaptive", "BoundGuard"],
                "q6": ["BoundGuard", "A", "B", "C", "Adaptive"],
                "q4b": ["BoundGuard", "A", "B", "C", "Adaptive"],
                "q4": ["BoundGuard", "A", "B", "C", "Adaptive"]}
EXH = ["q13gpu", "q13npu", "q3", "q5", "q4"]
PHASE_ENV = {"FSRR_PHASE_TS": "1", "FSRR_ACCT_CUM": "1"}
EXPECT = {1: 155, 2: 320, 3: 40}   # bundle 3 now = random 10 + shedding 10 + N_cand 10
                                   # + v4.3 same-candidates-shuffled 10 (appended last);
                                   # oracle comparisons (0-50) are added after bundle 2


def spec_for(method, schedule, buffer, background, extra_env=None, ncand=5, duration=rc.WINDOW,
             durations=None, triggers=None, stop_after="__method__", mode=None, perframe=False):
    m, trig, extra, dur, stop = rc.method_args(method)
    if ncand == 7 and method == "BoundGuard":
        dur = ([f"combination_stable={rc.STABLE}", f"combination_burst={rc.BURST}"]
               + [f"cand_{i}=20" for i in range(1, 7)] + ["cand_7=45"])
        trig = [f"cand_{i}=validate" for i in range(1, 8)]
    env = dict(extra); env.update(extra_env or {})
    sched = schedule
    if method == "C":
        sched = schedule.replace(".yaml", "_reapply_top1.yaml")
    if method == "Static":
        sched = schedule.replace(".yaml", "_failure_only.yaml")
    return {"method": method, "schedule": sched, "mode": m if mode is None else mode,
            "durations": dur if durations is None else durations,
            "triggers": trig if triggers is None else triggers,
            "stop_after": stop if stop_after == "__method__" else stop_after,
            "buffer": buffer, "background": background, "env": env, "duration": duration,
            "perframe": perframe}


def build_plan():
    idx = json.load(open(os.path.join(HERE, "schedules_index.json")))
    runs = []
    # bundle 1: main experiment
    for s, methods in MAIN_METHODS.items():
        sc, plat, buf, bg = SC[s]
        for meth in methods:
            for r in range(5):
                sp = spec_for(meth, f"{SCH}/{sc}_{plat}.yaml", buf, bg, PHASE_ENV)
                runs.append({"run_id": f"B1-{s}-{meth}-condB-n5-shedoff-r{r}", "bundle": 1, "scenario": s,
                             "rep": r, "tag": f"jsa1{s}_{meth}", "ranking_cond": "B", "budget": 5,
                             "shed": "off", **sp})
    # bundle 2: exhaustive measurement (Adaptive path, cand_1 = the placement)
    for s in EXH:
        sc, plat, buf, bg = SC[s]
        for e in idx["exhaustive"][sc]:
            for r in range(5):
                sp = spec_for("Adaptive", e["file"], buf, bg, PHASE_ENV)
                runs.append({"run_id": f"B2-{s}-exh-{e['tag']}-r{r}", "bundle": 2, "scenario": s, "rep": r,
                             "tag": f"jsa1{s}exh{e['tag']}_Adaptive", "placement": e["placement"],
                             "placement_tag": e["tag"], "no_transition": e["no_transition"],
                             "ranking_cond": "B", "budget": 1, "shed": "off", **sp})
    # bundle 3 (known now): random order, shedding case, N_cand sensitivity
    for s in ("q3", "q5"):
        sc, plat, buf, bg = SC[s]
        for e in idx["random"][sc]:
            sp = spec_for("BoundGuard", e["file"], buf, bg, PHASE_ENV)
            runs.append({"run_id": f"B3-{s}-random-seed{e['seed']}-r{e['rep']}", "bundle": 3, "scenario": s,
                         "rep": e["rep"], "tag": f"jsa1{s}rand{e['seed']}_BoundGuard", "seed": e["seed"],
                         "ranking_cond": "none", "budget": 5, "shed": "off", **sp})
    for shed in ("on", "off"):
        for r in range(5):
            env = dict(PHASE_ENV, **({"FSRR_SHED": "1"} if shed == "on" else {}))
            sp = spec_for("BoundGuard", "schedules/c3_fluid_npu_070_cpu-npu.yaml", 8000, False, env,
                          duration=60, durations=["combination_stable=3", "combination_burst=18", "cand_1=35"],
                          triggers=["cand_1=validate"], stop_after="cand_1", perframe=True)
            runs.append({"run_id": f"B3-c3npu070-BoundGuard-shed{shed}-r{r}", "bundle": 3, "scenario": "c3npu070",
                         "rep": r, "tag": f"jsa1c3npu070shed{shed}_BoundGuard", "ranking_cond": "B",
                         "budget": 1, "shed": shed, **sp})
    for n in (5, 7):
        sc, plat, buf, bg = SC["q3"]
        for r in range(5):
            sp = spec_for("BoundGuard", idx["ncand"][str(n)]["file"], buf, bg, PHASE_ENV, ncand=n)
            runs.append({"run_id": f"B3-q3-BoundGuard-condA-n{n}-r{r}", "bundle": 3, "scenario": "q3",
                         "rep": r, "tag": f"jsa1q3n{n}_BoundGuard", "ranking_cond": "A", "budget": n,
                         "shed": "off", **sp})
    # v4.3 S4: same candidates, different order (Q3, Q5), appended after the 505 v4.1 entries
    shuf = json.load(open(os.path.join(HERE, "schedules_v43_index.json")))
    for s in ("q3", "q5"):
        sc, plat, buf, bg = SC[s]
        for e in shuf[sc]:
            sp = spec_for("BoundGuard", e["file"], buf, bg, PHASE_ENV)
            runs.append({"run_id": f"B3-{s}-shuffle-seed{e['seed']}-r{e['rep']}", "bundle": 3, "scenario": s,
                         "rep": e["rep"], "tag": f"jsa1{s}shuf{e['seed']}_BoundGuard", "seed": e["seed"],
                         "perm": e["perm"], "ranking_cond": "B-shuffled", "budget": 5, "shed": "off", **sp})
    return runs


def build_pilot():
    q15 = "schedules/q15_buffer_gpu_cpu-gpu.yaml"
    q15dur = ["combination_stable=1", "combination_burst=8", "cand_1=35"]
    c3 = "schedules/c3_fluid_npu_070_cpu-npu.yaml"
    c3dur = ["combination_stable=3", "combination_burst=18", "cand_1=35"]
    P = [
        ("P1", "q3", spec_for("BoundGuard", "schedules/q3_misprediction_cpu-gpu.yaml", 12, True, {})),
        ("P2", "q3", spec_for("BoundGuard", f"{SCH}/q3_misprediction_cpu-gpu.yaml", 12, True, PHASE_ENV)),
        ("P3", "q4", spec_for("BoundGuard", f"{SCH}/q4_infeasible_cpu-gpu.yaml", 300, False, PHASE_ENV)),
        ("P4", "q5", spec_for("BoundGuard", f"{SCH}/q5_misprediction_cpu-npu.yaml", 12, True, PHASE_ENV)),
        ("P5", "q3", spec_for("Stop-restart", f"{SCH}/q3_misprediction_cpu-gpu.yaml", 12, True, PHASE_ENV)),
        ("P6", "q15gpu", spec_for("Stop-restart", q15, 252, False, PHASE_ENV, duration=44, durations=q15dur,
                                  triggers=[], stop_after="cand_1", perframe=True)),
        ("P7", "q15gpu", spec_for("BoundGuard", q15, 252, False, PHASE_ENV, duration=44, durations=q15dur,
                                  triggers=["cand_1=validate"], stop_after="cand_1", perframe=True)),
        ("P8on", "c3npu070", spec_for("BoundGuard", c3, 8000, False, dict(PHASE_ENV, FSRR_SHED="1"), duration=60,
                                      durations=c3dur, triggers=["cand_1=validate"], stop_after="cand_1",
                                      perframe=True)),
        ("P8off", "c3npu070", spec_for("BoundGuard", c3, 8000, False, PHASE_ENV, duration=60, durations=c3dur,
                                       triggers=["cand_1=validate"], stop_after="cand_1", perframe=True)),
        ("P9", "q4", spec_for("A", f"{SCH}/q4_infeasible_cpu-gpu.yaml", 300, False, PHASE_ENV)),
    ]
    return [{"run_id": f"PILOT-{p}-{s}-{sp['method']}", "bundle": 0, "scenario": s, "rep": 0,
             "tag": f"jsa1{p.lower()}{s}_{sp['method']}", **sp} for p, s, sp in P]


def build_pilot2():
    """v3.4 4절: pilot 2, 17 runs (R1-R6 alternate off/on). Tag prefix jsa1p2."""
    q15 = "schedules/q15_buffer_gpu_cpu-gpu.yaml"
    q15dur = ["combination_stable=1", "combination_burst=8", "cand_1=35"]
    c3 = "schedules/c3_fluid_npu_070_cpu-npu.yaml"
    c3dur = ["combination_stable=3", "combination_burst=18", "cand_1=35"]
    q3 = f"{SCH}/q3_misprediction_cpu-gpu.yaml"
    q4 = f"{SCH}/q4_infeasible_cpu-gpu.yaml"
    P = []
    for i, sw in enumerate(["off", "on", "off", "on", "off", "on"], 1):
        P.append((f"R{i:02d}", "q3", sw, spec_for("BoundGuard", q3, 12, True, PHASE_ENV if sw == "on" else {})))
    P += [
        ("R07", "q4", "on", spec_for("BoundGuard", q4, 300, False, PHASE_ENV, perframe=True)),
        ("R08", "q5", "on", spec_for("BoundGuard", f"{SCH}/q5_misprediction_cpu-npu.yaml", 12, True, PHASE_ENV)),
        ("R09", "q4", "on", spec_for("A", q4, 300, False, PHASE_ENV)),
        ("R10", "q6", "on", spec_for("A", f"{SCH}/q6_ablation_cpu-gpu.yaml", 12, True, PHASE_ENV)),
        ("R11", "q4", "on", spec_for("C", q4, 300, False, PHASE_ENV)),
        ("R12", "q13gpu", "on", spec_for("Static", f"{SCH}/q13_persistence_gpu_cpu-gpu.yaml", 2, False, PHASE_ENV)),
        ("R13", "q13gpu", "on", spec_for("Adaptive", f"{SCH}/q13_persistence_gpu_cpu-gpu.yaml", 2, False, PHASE_ENV)),
        ("R14", "q3", "on", spec_for("Stop-restart", q3, 12, True, PHASE_ENV)),
        ("R15", "q15gpu", "on", spec_for("Stop-restart", q15, 252, False, PHASE_ENV, duration=44, durations=q15dur,
                                         triggers=[], stop_after="cand_1", perframe=True)),
        ("R16", "c3npu070", "on", spec_for("BoundGuard", c3, 8000, False, dict(PHASE_ENV, FSRR_SHED="1"), duration=60,
                                           durations=c3dur, triggers=["cand_1=validate"], stop_after="cand_1",
                                           perframe=True)),
        ("R17", "c3npu070", "on", spec_for("BoundGuard", c3, 8000, False, PHASE_ENV, duration=60, durations=c3dur,
                                           triggers=["cand_1=validate"], stop_after="cand_1", perframe=True)),
    ]
    return [{"run_id": f"PILOT2-{p}-{s}-{sp['method']}-{sw}", "bundle": 0, "scenario": s, "rep": 0,
             "switch": sw, "tag": f"jsa1p2{p.lower()}{s}_{sp['method']}", **sp} for p, s, sw, sp in P]


def build_pilot3():
    """v4.1 E5: pilot 3, 5 diagnostic runs (tag prefix jsa1p3). T1/T2 use the diagnostic
    Q3 schedule (cand_5 all-CPU, 04_pilot3/schedules/); F8 on except T2."""
    diag = "jsa_rerun/04_pilot3/schedules/diag_q3_misprediction_cand5cpu.yaml"
    q3 = f"{SCH}/q3_misprediction_cpu-gpu.yaml"
    q4 = f"{SCH}/q4_infeasible_cpu-gpu.yaml"
    F8 = dict(PHASE_ENV, FSRR_REVERT_BG_SYNC="1")
    P = [
        ("T1", "q3diag", "f8on", spec_for("BoundGuard", diag, 12, True, F8)),
        ("T2", "q3diag", "f8off", spec_for("BoundGuard", diag, 12, True, PHASE_ENV)),
        ("T3", "q4", "f8on", spec_for("BoundGuard", q4, 300, False, F8, perframe=True)),
        ("T4", "q6", "f8on", spec_for("A", f"{SCH}/q6_ablation_cpu-gpu.yaml", 12, True, F8)),
        ("T5", "q3", "f8on", spec_for("BoundGuard", q3, 12, True, F8)),
    ]
    return [{"run_id": f"PILOT3-{p}-{s}-{sp['method']}-{sw}", "bundle": 0, "scenario": s, "rep": 0,
             "switch": sw, "tag": f"jsa1p3{p.lower()}{s}_{sp['method']}", **sp} for p, s, sw, sp in P]


def build_pilot4():
    """v4.3 S5: pilot 4, 5 runs (tag prefix jsa1p4), all with F8 on."""
    diag = "jsa_rerun/04_pilot3/schedules/diag_q3_misprediction_cand5cpu.yaml"
    F8 = dict(PHASE_ENV, FSRR_REVERT_BG_SYNC="1")
    exh = next(r for r in build_plan() if r["run_id"] == "B2-q3-exh-cccc-r0")
    P = [
        ("P1", "q3diag", spec_for("BoundGuard", diag, 12, True, F8)),
        ("P2", "q3", spec_for("BoundGuard", f"{SCH}/q3_misprediction_cpu-gpu.yaml", 12, True, F8)),
        ("P3", "q5", spec_for("BoundGuard", f"{SCH}/q5_misprediction_cpu-npu.yaml", 12, True, F8)),
        ("P4", "q13gpu", spec_for("Stop-restart", f"{SCH}/q13_persistence_gpu_cpu-gpu.yaml", 2, False, F8)),
        ("P5", "q3", spec_for("Adaptive", exh["schedule"], 12, True, F8)),
    ]
    return [{"run_id": f"PILOT4-{p}-{s}-{sp['method']}", "bundle": 0, "scenario": s, "rep": 0,
             "tag": f"jsa1p4{p.lower()}{s}_{sp['method']}", **sp} for p, s, sp in P]


def check_plan(runs, expect):
    ids = [r["run_id"] for r in runs]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    by = collections.Counter(r["bundle"] for r in runs)
    return {"n": len(ids), "duplicates": dup, "per_bundle": dict(sorted(by.items())),
            "expected": expect, "counts_match": {b: by.get(b, 0) == n for b, n in expect.items()}}


def cmd_of(r, out_root):
    args = ["--schedule", os.path.join(PROJECT, r["schedule"]), "--mode", str(r["mode"]), "--tag", r["tag"],
            "--duration", str(r["duration"]), "--buffer", str(r["buffer"]), "--rep", str(r["rep"])]
    for d in r["durations"]:
        args += ["--combo-duration", d]
    for t in r["triggers"]:
        args += ["--combo-trigger", t]
    if r["stop_after"]:
        args += ["--stop-after", r["stop_after"]]
    if r["background"]:
        args += ["--background"]
    if r.get("perframe"):
        args += ["--perframe"]
    return [PY, WRAP, "--run-id", r["run_id"], "--out-root", out_root, "--method", r["method"], "--"] + args


def devices_ok():
    g = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return g.returncode == 0 and bool(g.stdout.strip()) and os.path.exists("/dev/aries0"), \
        {"nvidia-smi": g.stdout.strip() or g.stderr.strip(), "/dev/aries0": os.path.exists("/dev/aries0")}


def run(plan_path, state_path, out_root, bundle=None, only=None, max_attempts=3, add_env=None):
    import judge
    runs = json.load(open(plan_path))["runs"]
    if bundle is not None:
        runs = [r for r in runs if r["bundle"] == bundle]
    if only:
        runs = [r for r in runs if r["run_id"] in only]
    ok, info = devices_ok()
    print(f"[campaign] device check: {ok} {info}", flush=True)
    if not ok:
        return 2
    state = [json.loads(l) for l in open(state_path)] if os.path.isfile(state_path) else []
    for r in runs:
        hist = [s for s in state if s["run_id"] == r["run_id"]]
        if hist and hist[-1]["verdict"] == "유효":
            continue
        attempt = len(hist) + 1
        if hist and len(hist) >= max_attempts:
            continue
        if attempt > 3:
            print(f"[campaign] {r['run_id']} failed 3 times -- stopping", flush=True)
            return 5
        env = {k: v for k, v in os.environ.items() if not k.startswith("FSRR_")}
        env.update(r["env"])
        env.update(add_env or {})
        t0 = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        p = subprocess.run(cmd_of(r, out_root), cwd=PROJECT, env=env, capture_output=True, text=True)
        rd = next((l.split("run_dir=", 1)[1].split()[0] for l in p.stdout.splitlines() if "run_dir=" in l), None)
        if rd is None:
            v = {"verdict": "실행 실패", "missing": ["no run directory"], "wrapper_rc": p.returncode,
                 "stdout_tail": p.stdout[-800:], "stderr_tail": p.stderr[-800:]}
        elif env.get("FSRR_PHASE_TS") != "1":
            v = {"verdict": "판정 대상 아님 (switch off)", "run_dir": os.path.basename(rd)}
        else:
            v = judge.judge(rd, r["method"])
        line = {"run_id": r["run_id"], "attempt": attempt, "started_utc": t0,
                "env_fsrr": {k: v for k, v in env.items() if k.startswith("FSRR_")},
                "run_dir": os.path.relpath(rd, PROJECT) if rd else None, **{k: v.get(k) for k in
                ("verdict", "path", "executor_rc", "last_minus_planned_s", "missing",
                 "abnormal_exit_after_last_record", "verdict_v31", "v34_reasons", "n_exec_start",
                 "n_exec_start_planned", "llm_reasons", "llm_flags")}}
        with open(state_path, "a") as f:
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        state.append(line)
        if rd and line["verdict"] not in ("유효", "판정 대상 아님 (switch off)"):
            open(os.path.join(rd, "FAILED.md"), "w").write(
                f"# {line['verdict']}\n\nrun_id {r['run_id']} attempt {attempt}\n\n"
                f"missing: {line.get('missing')}\n\nlast_minus_planned_s: {line.get('last_minus_planned_s')}\n")
        print(f"[campaign] {r['run_id']} attempt {attempt}: {line['verdict']} path={line.get('path')} "
              f"rc={line.get('executor_rc')} dir={line['run_dir']}", flush=True)
    return 0


# ---------------- v4.3 stage 4 (4.6 / 4.7) ----------------
SWITCHES = ("FSRR_PHASE_TS", "FSRR_ACCT_CUM", "FSRR_REVERT_BG_SYNC")
MAX_INCOMPLETE = 20


def kind_of(r):
    """4.7 run kinds for the first-run gate."""
    rid = r["run_id"]
    if r["bundle"] == 2:
        return "전수 측정"
    if "-oracle-direct-" in rid:
        return "Oracle-direct"
    if "-oracle-first-" in rid:
        return "Oracle-first"
    if "-random-" in rid:
        return "순위 없는 탐색"
    if "-shuffle-" in rid:
        return "같은 후보 다른 순서"
    if "shedon" in rid:
        return "Shedding 켬"
    if "shedoff" in rid:
        return "Shedding 끔"
    if r.get("budget") == 7:
        return "N_cand 7"
    m = r["method"]
    if m == "Stop-restart":
        return "Stop-restart (재시작 있음)" if r["scenario"].startswith("q13") else "Stop-restart (in-place)"
    return {"A": "변형 A", "B": "변형 B", "C": "변형 C"}.get(m, m)


def _status(hist):
    """-> (finished, n_exec_attempts, pending_judge_retry) from one run_id's state lines."""
    if any(h.get("run_status") in ("완료", "미완료") for h in hist):
        return True, None, False
    n_exec = sum(1 for h in hist if not h.get("is_judge_retry"))
    pending = bool(hist) and hist[-1].get("judge_retry") == "대기"
    return False, n_exec, pending


def oracle_append(plan_path, state_path, log):
    """After bundle 2: oracle by rule -> schedules -> check -> append bundle-3 run_ids."""
    import oracle_summary as OSM
    import gen_oracle_v43 as GO
    import check_schedules as C
    res = OSM.summarize(plan_path, state_path)
    out = os.path.join(PROJECT, "jsa_rerun", "06_results", "oracle")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "oracle_after_bundle2.json"), "w"), indent=1, ensure_ascii=False,
              default=str)
    P = json.load(open(plan_path))
    have = {r["run_id"] for r in P["runs"]}
    mains = {r["scenario"]: r for r in P["runs"] if r["bundle"] == 1 and r["method"] == "BoundGuard" and r["rep"] == 0}
    added, fails = [], []
    for s in EXH:
        R = res.get(s) or {}
        if not R.get("oracle"):
            log(f"[campaign] oracle {s}: 없음 ({R.get('oracle_none_kind')}) -> no comparison runs")
            continue
        fd, ff = GO.gen(s, R["oracle"])
        sc, plat, buf, bg = SC[s]
        for kind, f, meth in (("direct", fd, "Adaptive"), ("first", ff, "BoundGuard")):
            for r in range(5):
                sp = spec_for(meth, f, buf, bg, PHASE_ENV)
                run = {"run_id": f"B3-{s}-oracle-{kind}-r{r}", "bundle": 3, "scenario": s, "rep": r,
                       "tag": f"jsa1{s}or{kind}_{meth}", "oracle": R["oracle"], "ranking_cond": "B",
                       "budget": 1 if kind == "direct" else 5, "shed": "off", **sp}
                errs = C.check_run(run, C.load(mains[s]["schedule"]), mains[s])
                if errs:
                    fails.append((run["run_id"], errs))
                elif run["run_id"] not in have:
                    added.append(run)
        log(f"[campaign] oracle {s}: {R['oracle']} -> {fd}, {ff}")
    if fails:
        log(f"[campaign] oracle schedules FAILED check_schedules: {fails}")
        return False
    P["runs"] += added
    P["check_after_oracle"] = check_plan(P["runs"], {})
    if P["check_after_oracle"]["duplicates"]:
        log(f"[campaign] duplicate run_ids after oracle append: {P['check_after_oracle']['duplicates']}")
        return False
    json.dump(P, open(plan_path, "w"), indent=1)
    log(f"[campaign] oracle comparison runs appended: {len(added)}; plan n={len(P['runs'])}")
    return True


def campaign(plan_path, state_path, out_root, add_env, expect_commit, bundles=(1, 2, 3)):
    """v4.3 stage 4. Retry cap 3 per run_id (-> 미완료, continue); judge retry once for a 판정
    불가 exhaustive run (separate from the cap); first-run gate per kind; stop on 20 미완료,
    2 consecutive load FAILED in one scenario, device failure at a bundle start, or a switch /
    commit mismatch on the first run of a bundle. Resume skips finished run_ids only."""
    import judge
    import oracle_summary as OSM

    def log(m):
        print(m, flush=True)

    for b in bundles:
        if b == 3 and not any(r.get("run_id", "").startswith(tuple(f"B3-{s}-oracle-" for s in EXH))
                              for r in json.load(open(plan_path))["runs"]):
            st = [json.loads(l) for l in open(state_path)] if os.path.isfile(state_path) else []
            b2 = [r["run_id"] for r in json.load(open(plan_path))["runs"] if r["bundle"] == 2]
            open_b2 = [x for x in b2 if not _status([y for y in st if y["run_id"] == x])[0]]
            if open_b2:
                log(f"[campaign] bundle 2 not finished ({len(open_b2)} open): oracle not fixed, stop")
                return 7
            if not oracle_append(plan_path, state_path, log):
                return 7
        runs = [r for r in json.load(open(plan_path))["runs"] if r["bundle"] == b]
        ok, info = devices_ok()
        log(f"[campaign] bundle {b} device check: {ok} {info}")
        if not ok:
            return 2
        first_checked = False
        for r in runs:
            state = [json.loads(l) for l in open(state_path)] if os.path.isfile(state_path) else []
            hist = [x for x in state if x["run_id"] == r["run_id"]]
            fin, n_exec, pending = _status(hist)
            if fin:
                continue
            n_incomplete = len({x["run_id"] for x in state if x.get("run_status") == "미완료"})
            if n_incomplete >= MAX_INCOMPLETE:
                log(f"[campaign] 미완료 {n_incomplete} >= {MAX_INCOMPLETE}: stop")
                return 6
            kind = kind_of(r)
            plan_all = json.load(open(plan_path))["runs"]
            first_of_kind = next(x["run_id"] for x in plan_all if kind_of(x) == kind)
            while True:
                is_jr = pending
                attempt = len(hist) + 1
                env = {k: v for k, v in os.environ.items() if not k.startswith("FSRR_")}
                env.update(r["env"]); env.update(add_env or {})
                t0 = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
                p = subprocess.run(cmd_of(r, out_root), cwd=PROJECT, env=env, capture_output=True, text=True)
                rd = next((l.split("run_dir=", 1)[1].split()[0] for l in p.stdout.splitlines() if "run_dir=" in l),
                          None)
                if rd is None:
                    v = {"verdict": "실행 실패", "missing": ["no run directory"], "wrapper_rc": p.returncode,
                         "stdout_tail": p.stdout[-800:], "stderr_tail": p.stderr[-800:]}
                else:
                    v = judge.judge(rd, r["method"])
                line = {"run_id": r["run_id"], "attempt": attempt, "is_judge_retry": is_jr, "kind": kind,
                        "bundle": b, "started_utc": t0,
                        "env_fsrr": {k: x for k, x in env.items() if k.startswith("FSRR_")},
                        "run_dir": os.path.relpath(rd, PROJECT) if rd else None,
                        **{k: v.get(k) for k in ("verdict", "path", "executor_rc", "last_minus_planned_s", "missing",
                                                 "abnormal_exit_after_last_record", "verdict_v31", "v34_reasons",
                                                 "n_exec_start", "n_exec_start_planned", "llm_reasons", "llm_flags",
                                                 "wrapper_rc", "stdout_tail", "stderr_tail") if k in v}}
                if b == 2:
                    if v["verdict"] == "유효":
                        sv = OSM.run_verdict(rd)
                        line["slo_verdict"], line["slo_why"] = sv["verdict"], sv.get("why")
                        if is_jr:
                            line["judge_retry"] = "끝남"
                        else:
                            line["judge_retry"] = "대기" if sv["verdict"] == "판정 불가" else "필요 없음"
                    elif is_jr:
                        line["judge_retry"] = "끝남"
                        line["slo_verdict_kept"] = "원래 시도의 판정 불가"
                if v["verdict"] == "유효" and line.get("judge_retry") != "대기":
                    line["run_status"] = "완료"
                elif is_jr:
                    line["run_status"] = "완료"
                elif v["verdict"] != "유효" and (n_exec or 0) + 1 >= 3:
                    line["run_status"] = "미완료"
                with open(state_path, "a") as f:
                    f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
                hist.append(line)
                if rd and v["verdict"] != "유효":
                    open(os.path.join(rd, "FAILED.md"), "w").write(
                        f"# {v['verdict']}\n\nrun_id {r['run_id']} attempt {attempt}\n\nmissing: {v.get('missing')}"
                        f"\n\nv34_reasons: {v.get('v34_reasons')}\n\nllm_reasons: {v.get('llm_reasons')}\n"
                        f"\nlast_minus_planned_s: {v.get('last_minus_planned_s')}\n")
                log(f"[campaign] {r['run_id']} attempt {attempt}{' (판정 재시도)' if is_jr else ''}: {v['verdict']}"
                    f" path={v.get('path')} slo={line.get('slo_verdict')} jr={line.get('judge_retry')}"
                    f" status={line.get('run_status')} dir={line['run_dir']}")
                # first run of a bundle: switches + commit from run_env.json
                if not first_checked and rd:
                    first_checked = True
                    try:
                        e = json.load(open(os.path.join(rd, "run_env.json")))
                        sw = e.get("fsrr_switches") or {}
                        bad = [k for k in SWITCHES if sw.get(k) != "1"]
                        if e.get("HF_HUB_OFFLINE") != "1":
                            bad.append("HF_HUB_OFFLINE")
                        if not str(e.get("git_commit", "")).startswith(expect_commit):
                            bad.append(f"commit {e.get('git_commit')}")
                    except Exception as ex:
                        bad = [f"run_env.json unreadable: {ex}"]
                    log(f"[campaign] bundle {b} first-run switch/commit check: {'OK' if not bad else bad}")
                    if bad:
                        return 8
                # first-run gate per kind
                if (r["run_id"] == first_of_kind and attempt == 1 and not is_jr and v["verdict"] == "계측 실패"):
                    log(f"[campaign] first run of kind '{kind}' first attempt 계측 실패: stop")
                    return 9
                # load FAILED twice in a row in one scenario
                if any("load FAILED" in x for x in (v.get("v34_reasons") or [])):
                    sc_lines = [x for x in [json.loads(l) for l in open(state_path)]
                                if x.get("bundle") is not None and
                                next((q["scenario"] for q in plan_all if q["run_id"] == x["run_id"]), None)
                                == r["scenario"]]
                    if len(sc_lines) >= 2 and all(any("load FAILED" in y for y in (z.get("v34_reasons") or []))
                                                  for z in sc_lines[-2:]):
                        log(f"[campaign] load FAILED twice in a row in {r['scenario']}: stop")
                        return 10
                fin, n_exec, pending = _status(hist)
                if fin:
                    break
    log("[campaign] all bundles done")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("plan2")
    sub.add_parser("plan3")
    sub.add_parser("plan4")
    sub.add_parser("check")
    pc = sub.add_parser("campaign")
    pc.add_argument("--add-env", action="append", default=[])
    pc.add_argument("--plan", required=True)
    pc.add_argument("--state", required=True)
    pc.add_argument("--out-root", required=True)
    pc.add_argument("--expect-commit", required=True)
    pc.add_argument("--bundles", type=int, nargs="*", default=[1, 2, 3])
    pr = sub.add_parser("run")
    pr.add_argument("--add-env", action="append", default=[],
                    help="KEY=VAL added to every run's env after the plan's env (v4.1 stage 4: "
                         "FSRR_REVERT_BG_SYNC=1); written to the state line")
    pr.add_argument("--max-attempts", type=int, default=3,
                    help="pilot 2: 1 (a rerun is asked for explicitly with --only)")
    pr.add_argument("--plan", required=True)
    pr.add_argument("--state", required=True)
    pr.add_argument("--out-root", required=True)
    pr.add_argument("--bundle", type=int, default=None)
    pr.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.cmd == "plan":
        runs = build_plan()
        chk = check_plan(runs, EXPECT)
        json.dump({"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                   "note": "bundle 3 holds random order 10 + shedding 10 + N_cand 10 now; oracle-direct / "
                           "oracle-first (40, +10 for Q4 if it has an oracle) are appended after bundle 2.",
                   "check": chk, "runs": runs},
                  open(os.path.join(HERE, "campaign_plan.json"), "w"), indent=1)
        pil = build_pilot()
        pchk = check_plan(pil, {0: 10})
        pdir = os.path.join(PROJECT, "jsa_rerun", "04_pilot")
        os.makedirs(pdir, exist_ok=True)
        json.dump({"check": pchk, "runs": pil}, open(os.path.join(pdir, "pilot_plan.json"), "w"), indent=1)
        print(json.dumps(chk), json.dumps(pchk))
        return 0
    if a.cmd == "plan2":
        pil = build_pilot2()
        pchk = check_plan(pil, {0: 17})
        pdir = os.path.join(PROJECT, "jsa_rerun", "04_pilot2")
        os.makedirs(pdir, exist_ok=True)
        json.dump({"check": pchk, "runs": pil}, open(os.path.join(pdir, "pilot2_plan.json"), "w"), indent=1)
        print(json.dumps(pchk))
        return 0
    if a.cmd == "plan3":
        pil = build_pilot3()
        pchk = check_plan(pil, {0: 5})
        pdir = os.path.join(PROJECT, "jsa_rerun", "04_pilot3")
        os.makedirs(pdir, exist_ok=True)
        json.dump({"check": pchk, "runs": pil}, open(os.path.join(pdir, "pilot3_plan.json"), "w"), indent=1)
        print(json.dumps(pchk))
        return 0
    if a.cmd == "plan4":
        pil = build_pilot4()
        pchk = check_plan(pil, {0: 5})
        pdir = os.path.join(PROJECT, "jsa_rerun", "04_pilot4")
        json.dump({"check": pchk, "runs": pil}, open(os.path.join(pdir, "pilot4_plan.json"), "w"), indent=1)
        print(json.dumps(pchk))
        return 0
    if a.cmd == "check":
        # v3.4 condition 11: rebuild the plan in memory and compare with the stored
        # campaign_plan.json (the file is not rewritten).
        stored = json.load(open(os.path.join(HERE, "campaign_plan.json")))
        old = json.load(open(os.path.join(HERE, "campaign_plan_v41_505.json")))
        runs = build_plan()
        chk = check_plan(runs, EXPECT)
        same = [r for r in runs] == stored["runs"][:len(runs)]
        old_kept = stored["runs"][:505] == old["runs"]
        print(json.dumps({"rebuilt": chk, "stored_check": stored["check"], "rebuilt_equals_stored": same,
                          "first_505_equal_v41": old_kept, "n_stored": len(stored["runs"])},
                         ensure_ascii=False))
        return 0 if (same and old_kept and not chk["duplicates"] and chk["n"] == 515) else 1
    if a.cmd == "campaign":
        return campaign(a.plan, a.state, a.out_root, dict(x.split("=", 1) for x in a.add_env), a.expect_commit,
                        tuple(a.bundles))
    return run(a.plan, a.state, a.out_root, a.bundle, a.only, a.max_attempts,
               dict(x.split("=", 1) for x in a.add_env))


if __name__ == "__main__":
    sys.exit(main())
