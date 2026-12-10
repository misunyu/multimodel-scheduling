# (e) Section II 동기 실험 계획

작성 2026-12-07. 계획서다. 다시 잴지는 정해지지 않았다.

## 1. 지금 원고의 동기 실험

- 현재 Section II ("Problem Context", `paper/main.tex:92-276`) 에는 그림이 없다.
  - Failure mode 두 가지 (static, stop-and-restart) 는 L157-160에 글로만 있다.
  - 숫자는 L233의 "5%" 하나다. Section IV C3를 가리킨다.
- 예전 동기 그림은 `qos_score_validation.pdf` 다. v35에서 원고에서 빠졌다.
  - 근거: `docs/report_q_mapping.md:18`, `fig/confirmed_values.json` 의 `_meta.removed_figures.qos_score_validation`.
  - PDF는 `docs/figures/qos_score_validation.pdf` 에 남아 있다.
- `main.tex:936` (Threats) 은 아직 이 측정을 언급한다: "The motivating measurement of Section~\ref{problem_context} … was taken with a model set that the runtime no longer supports … cannot be repeated".

| 항목 | 값 | 출처 |
|---|---|---|
| Script | `scripts/qos_recovery_validation.py`. `boundguard.py` 를 mode 0 (stop-and-restart) 과 mode 3 (static) 으로 돌린다. `--no-run`, `--csv` 로 다시 그릴 수 있다 | `docs/q1_workload_attribution.md` §2 |
| Schedule | `tests/stale_phantom/qos_recovery_schedule.yaml`. 3 phase: initial (all CPU, infps 3/3/4/4), overload (all CPU, infps 400/400/50/40), offload (GPU) | 같음 |
| Model set | mnasnet, squeezenet1.0-12, resnet50, resnext50. `slo_ms` 가 없어 deadline이 1000/infps (약 333 ms) 로 떨어진다 | `docs/q1_workload_attribution.md:53-95` |
| Data | `backup/results_pre_mla100_20260720_185647/results/qos_recovery_*.csv` (2026-04-09/10, 24개). 그림에 쓴 파일은 **확인 못 함** | 같음 |

## 2. 지금 지원하는 model set으로 다시 재려면

- `model_registry.py:72-115` 가 등록하는 모델은 yolo11n/s/m/l/x, resnet50, mobilenet_v2, llama1b, qwen2_vl 이다. 예전 4개 중 남은 것은 resnet50 하나다.
- 필요한 것은 다음과 같다.
  1. 등록된 모델로 새 3-phase schedule을 만든다. 예: vision-3 (yolo11s, resnet50, mobilenet_v2).
     - initial과 overload의 infps를 새로 정해야 한다. 예전 rate (all CPU에서 400 fps, 추론 185–255 ms) 는 옮겨 쓸 수 없다.
     - Overload rate를 결과를 보고 고르면 안 된다. Q1.3의 λ 결정 규칙 (`docs/lambda_redetermination_report.md`: drop 0 구간, 0.9·μ\*) 처럼 미리 정한 규칙으로 정해야 한다.
  2. `slo_ms` 규약을 정한다. 다른 실험과 같은 uniform 15 ms 를 쓸지 정한다.
  3. `scripts/qos_recovery_validation.py --schedule <new>` 로 stop-and-restart와 static을 돌린다.
     - 이 script는 `scripts/` 안에 있다. 고치지 않고 새 schedule 경로만 넘긴다.
     - 출력 경로가 기존 결과를 덮어쓰는지는 구현 전에 확인해야 한다.
- 새 schedule 파일은 `jsa_rerun/` 아래에 둔다. `tests/` 는 건드리지 않는다.

## 3. 실행 시간

- 예전 schedule은 phase 3개다. Phase 길이는 확인하지 않았다. 7/29 run 길이 (약 100–110 s) 로 잡는다.
- 2 mode × 5 rep × 약 110 s = 약 18 분이다.
- λ를 정하는 사전 sweep이 따로 든다. Q1.3의 v32 λ 재판정 규모를 보면 수십 run이다. 정확한 run 수는 규칙을 정한 뒤에 정한다.

## 4. 위험

- 동기 그림의 주장이 새 model set에서 같은 모양으로 나온다는 보장은 없다. 결과가 달라도 그대로 보고한다.
- 동기 실험이 Section IV의 Q1.3과 거의 같은 조건이 될 수 있다. 같은 working set, all-CPU failure, Static 대 Stop-restart 이기 때문이다. 이 경우 Q1.3 결과로 대신할 수 있는지 정해야 한다.

## 5. 미선님이 정할 것

1. 동기 실험을 다시 잴지, 그림 없이 둘지, Q1.3 결과로 대신할지.
2. 다시 잰다면 working set, overload rate 규칙, SLO 규약.
3. `main.tex:936` 의 문장을 어떻게 할지 (원고 수정은 chat session에서 한다).
