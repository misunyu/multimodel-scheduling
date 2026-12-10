#!/usr/bin/env python3
"""JSA v4.3 5단계 -- `gkf_*` 의 학습 범위, controller가 켜지는 시각 (둘 다 장비 없음).

출력: 이 파일 옆의 `train_range.md` 하나. 입력은 모두 읽기만 한다.

규칙 (계산 전에 적음)
--------------------
학습 범위
- 학습 표: `analysis_common.load_dataset(platform)` (A2 점검의 scratch 사본, oof_rank.py와 같은
  import 경로). Model set = 학습 표 `models` 열의 값 (정렬한 model 이름을 ","로 이은 것).
- Model별 학습 rate: `analysis_common.infps_map_for(platform)` (load_dataset이 feature에 넣는
  {(model, device): infps}) 를 학습 표의 540 combination에 대해 모아, model마다 장치를 합친
  최소와 최대를 쓴다.
- 조건과 학습 표: Q1.3 GPU = gpu, Q1.3 NPU = npu, Q3 = gpu, Q5 = npu, Q4 = gpu
  (`gkf_cpu_gpu` 는 gpu 표, `gkf_cpu_npu` 는 npu 표로 학습).
- 조건의 schedule: `05_campaign/campaign_plan.json` 에서 bundle 1 (주 실험) 의 run이 쓰는
  schedule 전부 (scenario 이름 q13gpu, q13npu, q3, q5, q4).
- Model set이 학습 data에 있는가: schedule의 model 이름 집합을 정렬해 ","로 이은 값이 학습 표
  `models` 값 중에 있으면 "있음". 한 구간에 같은 model이 두 번 나오면 그 사실을 적는다.
- 설정 rate: schedule의 구간 (combination_stable, combination_burst, cand_*) 마다 model의
  `infps`. 범위 안: 학습 최소 ≤ rate ≤ 학습 최대.
- 해석을 붙이지 않는다.

Controller가 켜지는 시각
- 작업 저장소의 code를 읽어 `[T] controller_active` 가 찍히는 곳과 그 호출 경로를 file:line으로
  인용한다. 인용은 파일에서 직접 읽고, 기대한 문자열이 그 행에 없으면 멈춘다.
- Run별 값은 여기서 계산하지 않는다 (per_run.csv 를 가리킨다).
"""
import sys
sys.dont_write_bytecode = True

import collections
import hashlib
import json
import subprocess
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
FSRR = HERE.parents[1]
MOB = Path("/home/msyu/PycharmProjects/multimodel-scheduling-mobilint")
SCR = FSRR / "jsa_rerun/03_predictor_check/scratch/b_475a208"
sys.path.insert(0, str(SCR / "xgboost_model/full_collection_540/scripts"))
import analysis_common as ac  # noqa: E402

PLAN = FSRR / "jsa_rerun/05_campaign/campaign_plan.json"
CONDS = [("Q1.3 GPU", "q13gpu", "gpu"), ("Q1.3 NPU", "q13npu", "npu"),
         ("Q3", "q3", "gpu"), ("Q5", "q5", "npu"), ("Q4", "q4", "gpu")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def g(x):
    t = f"{x:.6f}".rstrip("0").rstrip(".")
    return t if t else "0"


md = ["# `gkf_*` 의 학습 범위, controller가 켜지는 시각 (장비 없음)\n",
      "Script: `jsa_rerun/06_results/train_range.py`. 규칙은 script 머리말에 있다. 해석은 붙이지 않는다.\n"]

# ------------------------------------------------------------------ training table
TR = {}
for pl in ("gpu", "npu"):
    X, Y, M = ac.load_dataset(pl)
    im = ac.infps_map_for(pl)
    rates = collections.defaultdict(set)
    for c in M["combination"]:
        for (m, d), v in im[c].items():
            rates[m].add(float(v))
    TR[pl] = {"sets": set(M["models"].astype(str)), "rates": rates, "rows": len(M)}

plan = json.load(open(PLAN))
inputs = [("campaign_plan.json", PLAN)]
for rel in ("xgboost_model/full_collection_540/scripts/analysis_common.py",
            "xgboost_model/full_collection_540/cpu_gpu/performance_gpu_full540.json",
            "xgboost_model/full_collection_540/cpu_npu/performance_npu_full540.json",
            "xgboost_model/schedules/collection/collect_cpu_gpu.yaml",
            "xgboost_model/schedules/collection/collect_cpu_npu.yaml",
            "xgboost_model/performance_data/sample_profiling_data/sample_profiling_data.json"):
    inputs.append((f"scratch {rel}", SCR / rel))

md.append("## 1. 학습 범위\n")
summary = []
detail = []
for name, sc, pl in CONDS:
    scheds = sorted({r["schedule"] for r in plan["runs"] if r["bundle"] == 1 and r["scenario"] == sc})
    methods = sorted({r["method"] for r in plan["runs"] if r["bundle"] == 1 and r["scenario"] == sc})
    seg_rates = collections.defaultdict(lambda: collections.defaultdict(set))  # model -> seg -> rates
    model_names = set()
    dup_notes = []
    for s in scheds:
        p = FSRR / s
        inputs.append((s, p))
        doc = yaml.safe_load(p.read_text())
        for seg, blob in doc.items():
            if not isinstance(blob, dict):
                continue
            cnt = collections.Counter()
            for v in blob.values():
                if isinstance(v, dict) and v.get("model"):
                    model_names.add(v["model"])
                    cnt[v["model"]] += 1
                    segk = "cand_*" if seg.startswith("cand_") else seg
                    seg_rates[v["model"]][segk].add(float(v["infps"]))
            for m, n in cnt.items():
                if n > 1:
                    dup_notes.append(f"{Path(s).name}:{seg} {m}×{n}")
    key = ",".join(sorted(model_names))
    present = key in TR[pl]["sets"]
    out_cnt = 0
    for m in sorted(model_names):
        tr = TR[pl]["rates"].get(m)
        lo, hi = (min(tr), max(tr)) if tr else (None, None)
        for segk in ("combination_stable", "combination_burst", "cand_*"):
            for r in sorted(seg_rates[m].get(segk, ())):
                inside = (lo is not None and lo <= r <= hi)
                out_cnt += (not inside)
                detail.append((name, m, segk, r, lo, hi, tr, inside))
    summary.append((name, pl, key, present, len(scheds), methods, dup_notes, out_cnt))

md.append("| 조건 | 학습 표 | Model set (schedule) | 학습 data에 있음 | 범위 밖 (model, 구간, rate) 수 | Schedule 수 (bundle 1) |")
md.append("|---|---|---|---|---|---|")
for name, pl, key, present, ns, methods, dup, oc in summary:
    md.append(f"| {name} | {pl} | `{key}` | {'있음' if present else '없음'} | {oc} | {ns} |")
md.append("")
for name, pl, key, present, ns, methods, dup, oc in summary:
    md.append(f"- {name}: bundle 1 method = {', '.join(methods)}. "
              + ("같은 구간에 같은 model 두 번: " + "; ".join(dup) if dup else "같은 구간에 같은 model이 두 번 나오는 곳 없음."))

md.append("\n### Model별 설정 rate와 학습 rate의 범위\n")
md.append("| 조건 | model | 구간 | 설정 rate (`infps`) | 학습 최소 | 학습 최대 | 범위 안 |")
md.append("|---|---|---|---|---|---|---|")
for name, m, segk, r, lo, hi, tr, inside in detail:
    md.append(f"| {name} | {m} | {segk} | {g(r)} | {g(lo) if lo is not None else '학습 data에 없음'} "
              f"| {g(hi) if hi is not None else '학습 data에 없음'} | {'예' if inside else '아니오'} |")

md.append("\n### 학습 표의 model별 rate 값 (장치 합침)\n")
md.append("| 학습 표 | model | 서로 다른 rate 값 |")
md.append("|---|---|---|")
used = sorted({(pl, m) for (name, sc, pl) in CONDS for (n2, m, *_r) in detail if n2 == name})
for pl, m in used:
    tr = TR[pl]["rates"].get(m)
    md.append(f"| {pl} | {m} | {', '.join(g(x) for x in sorted(tr)) if tr else '학습 data에 없음'} |")
md.append("")
md.append(f"- 학습 표 행 수: gpu {TR['gpu']['rows']}, npu {TR['npu']['rows']}. 학습 표의 model set 수: "
          f"gpu {len(TR['gpu']['sets'])}, npu {len(TR['npu']['sets'])}.")
md.append("- `infps` 는 schedule과 학습 수집 schedule (`collect_cpu_{gpu,npu}.yaml`) 의 같은 이름의 필드다. "
          "생성 model (llama1b) 도 같은 필드를 비교했다.")

# ------------------------------------------------------------------ controller_active
md.append("\n## 2. Controller가 켜지는 시각\n")
FILES = {"boundguard.py": FSRR / "boundguard.py", "adaptive_deploy.py": FSRR / "adaptive_deploy.py",
         "unified_viewer.py": FSRR / "unified_viewer.py"}
LINES = {k: p.read_text().splitlines() for k, p in FILES.items()}


def head_blob_sha(rel):
    r = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=FSRR, capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None


head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=FSRR, capture_output=True, text=True).stdout.strip()
md.append(f"작업 저장소 HEAD `{head}`.\n")
md.append("| 파일 | sha256 (작업 트리) | HEAD의 파일과 같음 |")
md.append("|---|---|---|")
for k, p in FILES.items():
    s = sha(p)
    md.append(f"| `{k}` | `{s}` | {'예' if s == head_blob_sha(k) else '아니오'} |")


def quote(f, a, b, must):
    seg = LINES[f][a - 1:b]
    txt = "\n".join(seg)
    for m in must:
        if m not in txt:
            raise SystemExit(f"quote check failed: {f}:{a}-{b} lacks {m!r}")
    md.append(f"\n`{f}:{a}-{b}`\n")
    md.append("```python")
    md.append(txt)
    md.append("```")


# where the event is emitted (all occurrences in the three files)
occ = [(k, i + 1) for k, ls in LINES.items() for i, l in enumerate(ls) if "controller_active" in l]
md.append(f"\n`controller_active` 문자열이 있는 행 (세 파일 전체): "
          + ", ".join(f"`{k}:{n}`" for k, n in occ) + ".\n")

md.append("**(a) Event를 찍는 곳.** `_maybe_start_qos_trigger(combo)` 안이다. 그 combo에 trigger policy가 "
          "없으면 바로 돌아간다. 있으면 run에서 처음 한 번만 찍는다. 이 행들은 V를 읽기 전에 있다 "
          "(V를 읽는 poll은 같은 함수의 뒤쪽에서 만든다).")
quote("boundguard.py", 1343, 1351, ["def _maybe_start_qos_trigger", "policy = self.combo_triggers.get(combo)",
                                    "if not policy:", '_tlog("controller_active"'])

md.append("\n**(b) Trigger policy의 출처.** `combo_triggers` 는 명령행 `--combo-trigger COMBO=POLICY` 로만 채운다.")
quote("boundguard.py", 1945, 1956, ["combo_triggers: dict = {}", "args.combo_trigger", "combo_triggers[name.strip()] = pol"])

trig = collections.defaultdict(set)
durs = collections.defaultdict(set)
for r in plan["runs"]:
    if r["bundle"] == 1 and r["scenario"] in {c[1] for c in CONDS}:
        trig[(r["scenario"], r["method"])].add(tuple(r["triggers"]))
        durs[(r["scenario"], r["method"])].add(tuple(r["durations"]))
md.append("\n`campaign_plan.json` (bundle 1) 의 trigger와 구간 길이:\n")
md.append("| scenario | method | triggers | durations |")
md.append("|---|---|---|---|")
for k in sorted(trig):
    md.append(f"| {k[0]} | {k[1]} | {'; '.join(', '.join(t) or '(없음)' for t in sorted(trig[k]))} "
              f"| {'; '.join(', '.join(d) for d in sorted(durs[k]))} |")
md.append("\n- `combination_stable` 과 `combination_burst` 에 trigger가 있는 run은 위 표에 없다. "
          "Trigger가 없는 method (표에서 \"(없음)\") 의 run에서는 이 event가 찍히지 않는다 (위 (a) 의 `if not policy: return`).")

md.append("\n**(c) Trigger가 없는 구간이 끝나는 방법.** 구간 길이 (`combo_durations`, 명령행 `--combo-duration`) 로 "
          "timer를 건다. 이 timer가 `_after_stop` 을 부르고, `_after_stop` 이 다음 combo로 넘어간다.")
quote("boundguard.py", 529, 539, ["measured_duration = int(self.combo_durations.get(combo, self.default_duration))",
                                  "run_duration = measured_duration + 1"])
quote("boundguard.py", 628, 641, ["after_ms = max(1000, (run_duration - 1) * 1000)", "self._duration_timer.start(after_ms)"])
quote("boundguard.py", 1655, 1656, ["self._index += 1", "QTimer.singleShot(300, self._run_next)"])
md.append("\n`_run_next` 가 다음 combo (cand_1) 를 적용한 뒤 같은 호출 안에서 (a) 를 부른다:")
quote("boundguard.py", 652, 655, ["self._maybe_start_qos_trigger(combo)"])
md.append("\n(mode 3 static 경로는 `boundguard.py:401`, mode 0 in-place 경로는 `boundguard.py:433` 에서 같은 함수를 부른다.)")
for ln, s in ((401, "self._maybe_start_qos_trigger(combo)"), (433, "self._maybe_start_qos_trigger(combo)")):
    if s not in LINES["boundguard.py"][ln - 1]:
        raise SystemExit(f"quote check failed: boundguard.py:{ln}")

md.append("\n**(d) V로 구간을 줄이는 경로.** `_qos_advance` 는 trigger가 걸린 combo 안에서만 불린다 "
          "(`_maybe_start_qos_trigger` 가 만든 poll). 주석의 설명:")
quote("boundguard.py", 91, 95, ['"v-above" | "validate"', "self.combo_triggers = dict(combo_triggers or {})"])

md.append("\n**(e) `rate_change` 를 찍는 곳 (참고).**")
quote("adaptive_deploy.py", 280, 282, ['_tlog("rate_change", combo=combo_key, path="hot_swap"'])
quote("unified_viewer.py", 1018, 1019, ['_tlog("rate_change"', 'path="start"'])
quote("unified_viewer.py", 1345, 1346, ['_tlog("rate_change"', 'path="in_place"'])

md.append("\n**정리 (code에서 읽은 것만).**\n")
md.append("- `controller_active` 는 trigger policy가 있는 첫 combo에 들어갈 때 찍힌다. 이번 campaign의 bundle 1에서 "
          "trigger가 있는 combo는 `cand_1`–`cand_5` 뿐이다.")
md.append("- `cand_1` 로 넘어가는 시각은 앞 구간 (`combination_stable`, `combination_burst`) 의 timer로 정해진다. "
          "Timer의 설정값은 위 표의 durations다. 그 뒤 `_after_stop` 의 300 ms `singleShot` 과 `cand_1` 적용이 있다.")
md.append("- `cand_1` 로 넘어가는 조건 (timer, `_after_stop`, `_index` 진행) 에 V가 들어가지 않는다. 즉 schedule의 구간 길이로 정해진다.")
md.append("- `_run_next` 는 이 경로에서 V를 읽기는 한다 (아래 행). 읽은 값은 rollback 기준값 (`prev_vscore`, "
          "`_prev_stable_vscore`) 으로 넘기거나 저장할 뿐, timer와 combo 진행에는 쓰이지 않는다. "
          "Validate/v-above의 V 판정은 event가 찍힌 뒤 시작하는 poll에서 한다.")
for ln, s_ in ((453, "prev_vscore = _live_vscore(self._viewer)"),
               (564, "prev_vscore_for_mgr = _live_vscore(self._viewer)"),
               (592, "self._prev_stable_vscore = _collect_vscore(self._viewer)")):
    if s_ not in LINES["boundguard.py"][ln - 1]:
        raise SystemExit(f"quote check failed: boundguard.py:{ln}")
    md.append(f"  - `boundguard.py:{ln}`: `{LINES['boundguard.py'][ln - 1].strip()}`")

md.append("\n### Run별 값\n")
md.append("Run별 값: per_run.csv 의 controller_active − rate_change, controller_active − 첫 위반 열. "
          "여기서는 계산하지 않았다.")

md.append("\n## 입력 파일\n")
md.append("| 구분 | 경로 | sha256 |")
md.append("|---|---|---|")
seen = set()
for k, p in inputs:
    if str(p) in seen:
        continue
    seen.add(str(p))
    md.append(f"| {k} | `{p}` | `{sha(p)}` |")

(HERE / "train_range.md").write_text("\n".join(md) + "\n")
print("wrote", HERE / "train_range.md")
