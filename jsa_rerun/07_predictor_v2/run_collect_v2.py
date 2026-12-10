#!/usr/bin/env python3
"""Runner for the new-predictor runs (instruction v5: N2 pilot, N3 collection, N6 confirm).

Each run goes through the campaign wrapper 05_campaign/run_scenario_jsa.py unchanged
(it takes --out-root, so no copy is needed; 2절 9). Arguments are built from the run's
design entry (design_n1.py): mode 1, no trigger, three --combo-duration, --stop-after
cand_1, --buffer, --background iff llama1b. Env: FSRR_* removed, then the design's env
(FSRR_PHASE_TS, FSRR_ACCT_CUM, FSRR_REVERT_BG_SYNC = 1); HF_HUB_OFFLINE=1 by the wrapper.

Completion verdict (3.4; written before any run):
  유효      : the process ran to the planned observation end -- the wrapper's recorded end
              (run_manifest.json finished_utc, whole seconds, so +1 s) >= planned end
              (export_phase_times.analyze: last combo apply_done + timer); warmup_reset and
              the path's mandatory events (06_results/judge.required_missing) present;
              [ACCT_FINAL] present; run_manifest.json and run_env.json present;
              n_exec_start == 1; none of v4.3 4.7's added rules (load FAILED, bg_gen rules,
              acct_final gap / xfer sums) hit. metrics.csv row times are NOT used.
  계측 실패  : reached the planned end but a record above is missing.
  실행 실패  : the process ended before the planned end (or no planned end could be
              formed and the log lacks "All combinations executed"), or a v4.3 4.7
              execution failure (load FAILED, unintended restart).
  gap_with_done: a >2 s hole between metrics rows across which some vision view's
              done_cum rose. Flag only; not rerun.
Attempts per run_id: 3. 배치 불가 = all three attempts carry "load FAILED"; 미완료 = three
failures otherwise. Failed directories are kept. Result values never decide a rerun.

Stop rules: first run of each plan block: run_env.json switches + commit 457136d, else
stop. Device check (nvidia-smi, /dev/aries0) at each platform block start, else stop.
N3 stop rules (7절) are applied by --collect: first run of each kind first attempt 계측
실패; 5 consecutive load failures over different run_ids; 미완료 >= 4% of run_ids (배치 불가
excluded); label 측정 부족 >= 5% of finished runs (after 100); 2 consecutive anchor 이탈.

usage: run_collect_v2.py --list pilot|collection [--only ID ...]
"""
import argparse, datetime, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
PY = os.path.join(PROJECT, ".venv", "bin", "python3")
WRAP = os.path.join(PROJECT, "jsa_rerun", "05_campaign", "run_scenario_jsa.py")
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))
import judge as J
import export_phase_times as ept

EXPECT_COMMIT = "457136d"
SWITCHES = ("FSRR_PHASE_TS", "FSRR_ACCT_CUM", "FSRR_REVERT_BG_SYNC")
OUT = {"pilot": ("pilot/runs", "pilot/pilot_state.jsonl"),
       "collection": ("runs/runs", "runs/collect_state.jsonl"),
       "confirm": ("confirm/runs", "confirm/confirm_state.jsonl")}
RULE = ("v5 3.4: valid iff process end (run_manifest finished_utc + 1 s) >= planned end "
        "(export_phase_times.analyze); last-row rule not used")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def cmd_of(r, out_root):
    a = ["--schedule", os.path.join(PROJECT, r["schedule"]), "--mode", str(r["mode"]), "--tag", r["tag"],
         "--duration", str(r["length_s"]), "--buffer", str(r["buffer"]), "--rep", "0"]
    for d in r["durations"]:
        a += ["--combo-duration", d]
    for t in r["triggers"]:
        a += ["--combo-trigger", t]
    a += ["--stop-after", r["stop_after"]]
    if r["background"]:
        a += ["--background"]
    return [PY, WRAP, "--run-id", r["run_id"], "--out-root", out_root, "--method", "Adaptive",
            "--rule", RULE, "--"] + a


def devices_ok():
    g = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    ok = g.returncode == 0 and bool(g.stdout.strip()) and os.path.exists("/dev/aries0")
    return ok, {"nvidia-smi": (g.stdout or g.stderr).strip(), "/dev/aries0": os.path.exists("/dev/aries0")}


def gap_with_done(rows, views):
    n = 0
    for a, b in zip(rows, rows[1:]):
        try:
            if float(b["epoch_s"]) - float(a["epoch_s"]) > 2.0 and any(
                    int(b[f"{v}_done_cum"]) > int(a[f"{v}_done_cum"]) for v in views):
                n += 1
        except (KeyError, ValueError):
            continue
    return n


def judge_v2(rd, r):
    """-> dict with verdict (3.4) and the facts it used."""
    out = {"run_dir": os.path.relpath(rd, PROJECT)}
    man_p, env_p = os.path.join(rd, "run_manifest.json"), os.path.join(rd, "run_env.json")
    man = json.load(open(man_p)) if os.path.isfile(man_p) else None
    log = os.path.join(rd, "executor.log")
    lines = open(log, errors="replace").read().splitlines() if os.path.isfile(log) else []
    ev = ept.parse_T(log) if lines else []
    rows = ept.load_metrics(rd)
    res = ept.analyze(rd) if ev else {}
    pe = res.get("planned_end_epoch")
    end = None
    if man and man.get("finished_utc"):
        end = datetime.datetime.fromisoformat(man["finished_utc"]).timestamp() + 1.0
    out.update({"path": res.get("path"), "planned_end_epoch": pe, "process_end_epoch": end,
                "executor_rc": man.get("executor_rc") if man else None,
                "wallclock_s": man.get("wallclock_s") if man else None})
    reached = pe is not None and end is not None and end >= pe
    out["process_end_minus_planned_s"] = (end - pe) if (pe is not None and end is not None) else None
    miss = J.required_missing(rd, "Adaptive", ev, res, rows) if ev else ["no [T] events"]
    if not any(l.startswith("[ACCT_FINAL] ") and "{" in l for l in lines):
        miss.append("[ACCT_FINAL]")
    if man is None:
        miss.append("run_manifest.json")
    if not os.path.isfile(env_p):
        miss.append("run_env.json")
    out["missing"] = miss
    finished = any("All combinations executed" in l for l in lines)
    if reached and not miss:
        v = "유효"
    elif reached or (pe is None and finished):
        v = "계측 실패"
    else:
        v = "실행 실패"
    acct_on = any(l.startswith("[ACCT_FINAL]") for l in lines)
    v4, reasons, _ = J.v34_rules(rd, "Adaptive", ev, res, lines, acct_on) if (lines and man) else (None, [], None)
    out["v4_reasons"], out["n_exec_start"] = reasons, res.get("n_exec_start")
    out["load_failed"] = any("load FAILED" in l for l in lines)
    if v4 == "실행 실패" or (v4 == "계측 실패" and v == "유효"):
        v = v4
    lv, lr, lf = J.llm_rules(rd, ev) if ev else (None, [], {})
    out["llm_reasons"], out["llm_flags"] = lr, lf
    if lv == "계측 실패" and v == "유효":
        v = lv
    out["verdict"] = v
    out["n_rows"] = len(rows)
    out["gap_with_done"] = gap_with_done(rows, [f"view{i}" for i in range(1, len(r["vision"]) + 1)])
    return out


def env_check(rd):
    try:
        e = json.load(open(os.path.join(rd, "run_env.json")))
        sw = e.get("fsrr_switches") or {}
        bad = [k for k in SWITCHES if sw.get(k) != "1"]
        if e.get("HF_HUB_OFFLINE") != "1":
            bad.append("HF_HUB_OFFLINE")
        if not str(e.get("git_commit", "")).startswith(EXPECT_COMMIT):
            bad.append(f"commit {e.get('git_commit')}")
        if any(k for k in sw if k not in SWITCHES):
            bad.append(f"extra switches {sorted(k for k in sw if k not in SWITCHES)}")
        return bad
    except Exception as ex:
        return [f"run_env.json unreadable: {ex}"]


def run_list(list_name, runs, only=None, hook=None, after=None):
    out_rel, state_rel = OUT[list_name]
    out_root = os.path.join(HERE, out_rel)
    state_p = os.path.join(HERE, state_rel)
    os.makedirs(out_root, exist_ok=True)
    if only:
        runs = [r for r in runs if r["run_id"] in only]
    log = lambda m: print(f"[{now()}] {m}", flush=True)
    state = [json.loads(l) for l in open(state_p)] if os.path.isfile(state_p) else []
    checked_env, cur_plat = False, None
    for r in runs:
        hist = [x for x in state if x["run_id"] == r["run_id"]]
        if any(x.get("run_status") for x in hist):
            continue
        if r["platform"] != cur_plat:
            cur_plat = r["platform"]
            ok, info = devices_ok()
            log(f"device check (block {cur_plat}): {ok} {info}")
            with open(state_p, "a") as f:
                f.write(json.dumps({"device_check": ok, "info": info, "block": cur_plat, "at": now()},
                                   ensure_ascii=False) + "\n")
            if not ok:
                return 2
            checked_env = False
        while True:
            attempt = len(hist) + 1
            env = {k: v for k, v in os.environ.items() if not k.startswith("FSRR_")}
            env.update(r["env"])
            t0, w0 = now(), time.time()
            p = subprocess.run(cmd_of(r, out_root), cwd=PROJECT, env=env, capture_output=True, text=True)
            wall = time.time() - w0
            rd = next((l.split("run_dir=", 1)[1].split()[0] for l in p.stdout.splitlines() if "run_dir=" in l), None)
            if rd is None:
                v = {"verdict": "실행 실패", "missing": ["no run directory"], "wrapper_rc": p.returncode,
                     "stdout_tail": p.stdout[-800:], "stderr_tail": p.stderr[-800:], "load_failed": False}
            else:
                v = judge_v2(rd, r)
            line = {"run_id": r["run_id"], "attempt": attempt, "kind": r["kind"], "platform": r["platform"],
                    "started_utc": t0, "wall_s": round(wall, 1), **v}
            hist.append(line)
            if v["verdict"] == "유효":
                line["run_status"] = "완료"
            elif attempt >= 3:
                line["run_status"] = "배치 불가" if all(h.get("load_failed") for h in hist) else "미완료"
            if hook and line.get("run_status") == "완료":
                line.update(hook(r, rd) or {})
            with open(state_p, "a") as f:
                f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
            state.append(line)
            if rd and v["verdict"] != "유효":
                open(os.path.join(rd, "FAILED.md"), "w").write(
                    f"# {v['verdict']}\n\nrun_id {r['run_id']} attempt {attempt}\n\n{json.dumps(v, ensure_ascii=False, default=str, indent=1)}\n")
            log(f"{r['run_id']} attempt {attempt}: {v['verdict']} wall={wall:.0f}s status={line.get('run_status')} "
                f"dir={v.get('run_dir')}")
            if not checked_env and rd:
                checked_env = True
                bad = env_check(rd)
                log(f"first run of block {cur_plat}: switch/commit check {'OK' if not bad else bad}")
                if bad:
                    return 8
            if after:
                why = after(r, line, state)
                if why:
                    log(f"STOP: {why}")
                    with open(state_p, "a") as f:
                        f.write(json.dumps({"stop": why, "at": now()}, ensure_ascii=False) + "\n")
                    return 9
            if line.get("run_status"):
                break
    log("list done")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, choices=["pilot", "collection"])
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    d = json.load(open(os.path.join(HERE, "design", "design.json")))
    runs = d["pilot"] if a.list == "pilot" else d["collection"]
    return run_list(a.list, runs, a.only)


if __name__ == "__main__":
    sys.exit(main())
