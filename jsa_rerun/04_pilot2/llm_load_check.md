# A단계: NPU LLM load 확인 (v3.4 2절)

작성 2026-12-08. 측정 run이 아니다. HF cache는 읽기만 했다. Model을 새로 받지 않았다. Hub에는 질의하지 않았다.

| 산출물 | 내용 |
|---|---|
| `llm_cache_snapshot.tsv` | snapshot 파일별 크기, mtime, sha256 |
| `llm_load_check.py` | 4번의 load 확인 script |
| `load_check/load_check.json` | 4번의 결과 |
| `load_check/llm_{npu,gpu,cpu}.log` | LLM child log |
| `load_check/v{1..4}_*/` | vision load 확인 run (schedule, `executor.log`, `metrics.csv`) |

## 1. Cache 상태 (`models--mobilint--Llama-3.2-1B-Instruct`)

**refs**

| 파일 | 내용 | mtime |
|---|---|---|
| `refs/W8` | `f53e1b5a2d1c960b86a028ec7dad38a9a1f76b48` | 2026-07-08 14:36:52 |

`refs/` 에는 이 파일 하나뿐이다. `refs/main` 은 없다.

**snapshots**: directory는 하나다. `snapshots/f53e1b5a2d1c960b86a028ec7dad38a9a1f76b48` (mtime 2026-07-08 14:37:25).

| 파일 | 크기 (byte) | mtime | sha256 |
|---|---|---|---|
| `config.json` | 1248 | 2026-07-08 14:36:53 | `460eafef73310ba477bea90e980a7a2ec462bedb1736d3567d12a5f12fe2d5f4` |
| `generation_config.json` | 189 | 2026-07-08 14:36:53 | `88effbb63300dbbc7390143fbbdd9d9fa50587b37e8bfd16c8c90d4970a74a36` |
| `.gitattributes` | 1561 | 2026-07-08 14:36:53 | `72ba71546eb8d80d3425ba777cc7368772deabeacec34c78e1a59e9ee6257a28` |
| `Llama-3.2-1B-Instruct-W8.mxq` | 1261361635 | 2026-07-08 14:37:24 | `5ab7a33957950dbd7bbaae05070ced50346bf4a16d2854f4c3fd7a33f1b279d2` |
| `model.safetensors` | 1050673264 | 2026-07-08 14:37:25 | `f7518c7c9922821b6193efd6aaa82533bba5213600e90403094196c1b45f7eb1` |
| `proxy_llama.py` | 478 | 2026-07-08 14:36:53 | `19c3afec8bc51b8f573b2f8701ece66f19b5a9261c2ca15ed9a0ca70b7ad7a53` |
| `README.md` | 755 | 2026-07-08 14:36:53 | `d97a52f07e2d596c003fe3bef0f89ff31233ee1031c38275ecbb0ce75de9683f` |
| `special_tokens_map.json` | 296 | 2026-07-08 14:36:53 | `6f38c73729248f6c127296386e3cdde96e254636cc58b4169d3fd32328d9a8ec` |
| `tokenizer_config.json` | 54526 | 2026-07-08 14:36:54 | `05cd3226f5121278d103a3cb143d69f5caa628e31ee91b37afaa66871ba6e8f2` |
| `tokenizer.json` | 9085657 | 2026-07-08 14:36:54 | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` |

- `.mxq` 와 `model.safetensors` 의 sha256은 blob 이름과 같다.
- `.no_exist/f53e1b5a…/` 에 빈 표시 파일 4개가 있다 (`added_tokens.json`, `chat_template.jinja`, `tokenizer.model`, `custom_generate/`). mtime은 2026-07-22 13:37이다. Model directory의 mtime (07-22 13:37) 은 이것 때문이다.

GPU, CPU용 LLM (`unsloth/Llama-3.2-1B-Instruct`, registry에 revision 없음) 도 적는다.

| 항목 | 값 |
|---|---|
| `refs/main` | `5a8abab4a5d6f164389b1079fb721cfab8d7126c` (mtime 2026-07-08 14:37:25) |
| snapshots | `5a8abab4…` 하나 |
| `model.safetensors` (blob 이름 = sha256) | `1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f` |

## 2. 7/29에 쓴 snapshot

**판정: 7/29에 `f53e1b5a…` 를 썼다고 확인.**

근거:

- `runs/20260729T060516Z_q5_BoundGuard_r0/executor.log` 2행: `Model constructed. (/home/msyu/.cache/huggingface/hub/models--mobilint--Llama-3.2-1B-Instruct/snapshots/f53e1b5a2d1c960b86a028ec7dad38a9a1f76b48/Llama-3.2-1B-Instruct-W8.mxq)`. 5행: `[bg-llm llama1b/npu] loaded (4755 ms)`.
- 7/28–30 run 403개의 `executor.log` 에서 `start llama1b on npu` 는 29회다. 29개 log 모두 위 경로 하나만 나온다. 다른 snapshot 경로는 없다.
  - 29개 run: `q5_Static` 5, `q5_Stop-restart` 5, `q5_Adaptive` 5, `q5_BoundGuard` 5, `lam25_top1` 2, `lam40_top1` 2, `lam45_top1` 2, `lam55_top1` 1, `lam65_top1` 1, `lam80_top1` 1.
- `refs/W8` 의 mtime은 2026-07-08이다. Cache에 snapshot은 하나뿐이다.
- Package: `huggingface_hub` 1.16.1, `transformers` 5.9.0, `mblt-model-zoo` 1.5.1. Dist-info의 mtime은 모두 2026-07-21이다 (7/29 전, 그 뒤 바뀌지 않음).
- 7/29 `run_manifest.json` 에는 package version이 없다 (`python` 3.10.12, `repo_commit` `1f578f40…` 만 있다). `results/performance_*.json` 에는 snapshot 정보가 없다.

## 3. 7/28–30 run의 load 실패

- 대상: `runs/20260728*`, `runs/20260729*`, `runs/20260730*` 403개. 모두 `executor.log` 가 있다.
- `load FAILED` 줄: **0개 run**.
- `[bg-llm] start` 109회, `] loaded (` 109회. 그 가운데 NPU는 start 29회, loaded 29회다.
- 그때 code (`1f578f4:runtime/bg_entry.py:42`) 에도 같은 `load FAILED` 문자열이 있다.

## 4. Offline load (`HF_HUB_OFFLINE=1`)

**LLM**: `python -m runtime.bg_entry --model llama1b --device <d>` 로 띄웠다. 실행기의 `BackgroundManager._start_one` 과 같은 명령이다. 이 child의 환경에만 `HF_HUB_OFFLINE=1` 을 주었다. Ready 뒤 20 s 두고 SIGTERM으로 내렸다.

| 장치 | `loaded` 줄 | load 시간 | ready 파일 | `load FAILED` | 생성 호출 | 읽은 snapshot | 종료 |
|---|---|---|---|---|---|---|---|
| NPU | 있음 | 1298 ms | `ready` (3.5 s) | 없음 | 7회 (`pad_token_id` 줄) | `snapshots/f53e1b5a…/Llama-3.2-1B-Instruct-W8.mxq` (qbruntime `Model constructed` 줄). `/proc/<pid>/maps` 에 blob `f7518c7c…` (`model.safetensors`) | rc 0, `Model disposed`, `stopped` |
| GPU | 있음 | 1127 ms | `ready` (3.0 s) | 없음 | 63회 (`max_new_tokens` 경고 줄) | 확인 못 함. `maps` 와 열린 fd에 HF 파일이 남아 있지 않았다 (load 뒤 닫힘). Cache의 snapshot은 `5a8abab4…` 하나뿐이다 | rc 0, `stopped` |
| CPU | 있음 | 798 ms | `ready` (2.5 s) | 없음 | 3회 | GPU와 같음 | rc 0, `stopped` |

**Vision과 LLM을 함께**: 실행기 (`boundguard.py`, mode 3, 15 s) 를 `HF_HUB_OFFLINE=1` 로 돌렸다. Model과 장치 쌍은 campaign schedule 505개에 나오는 것 전부다 (vision 15쌍, LLM 3장치).

| 묶음 | vision 쌍 | background LLM | rc | Traceback | `load FAILED` | LLM loaded | 마지막 행의 view별 fps |
|---|---|---|---|---|---|---|---|
| v1_cpu | yolo11s, yolo11m, yolo11l, yolo11x (CPU) | CPU | 0 | 없음 | 없음 | 796 ms | 4.77, 1.56, 1.36, 0.61 |
| v2_mix | resnet50, mobilenet_v2 (CPU), yolo11s, yolo11m (GPU) | GPU | 0 | 없음 | 없음 | 1137 ms | 16.86, 172.74, 78.80, 62.16 |
| v3_gpu | yolo11l, yolo11x, resnet50, mobilenet_v2 (GPU) | 없음 | 0 | 없음 | 없음 | 해당 없음 | 70.20, 63.00, 399.88, 609.21 |
| v4_npu | yolo11s, resnet50, mobilenet_v2 (NPU) | NPU | 0 | 없음 | 없음 | 1359 ms | 35.63, 43.68, 50.44 |

- v4_npu의 `Model constructed` 줄: LLM은 `snapshots/f53e1b5a…/Llama-3.2-1B-Instruct-W8.mxq`, vision은 `models/mobilint/{yolo11s,resnet50,mobilenet_v2}.mxq`.
- 이 값들은 load 확인용이다. 측정값으로 쓰지 않는다.
- 처음 v1_cpu를 `--schedule_name combination_burst` 로 돌렸을 때는 실행기가 같은 combination을 24번 다시 시작했다. 390 s에 timeout으로 끊었다. 그 기록은 `load_check/v1_cpu_try1_schedule_name_loop/` 에 남겼다. 그 run에서도 LLM (CPU, 775 ms) 과 vision은 load되었다. `--stop-after combination_burst` 로 다시 돌린 것이 위 표다. Timeout으로 실행기가 죽은 뒤 남은 LLM child (pid 290367) 는 SIGTERM으로 내렸다.

## 5. 대안

필요 없다. 전체 run에 `HF_HUB_OFFLINE=1` 을 주어도 모든 model이 load되었다. LLM child에만 주는 switch는 만들지 않는다.

## 6. 판정

**통과.** NPU LLM이 `HF_HUB_OFFLINE=1` 에서 7/29와 같은 snapshot (`f53e1b5a…`) 으로 load되고 생성했다. 나머지 model도 모두 load되었다.

## 7. `run_env.json` 에 더하는 것 (B단계에서 wrapper에 넣는다)

- `HF_HUB_OFFLINE` 의 값.
- LLM마다 cache에서 해석한 snapshot commit hash (registry의 revision, 없으면 `main` 의 ref를 읽는다).
- 그 snapshot의 model 파일 sha256 (`.mxq`, `model.safetensors`). Blob 이름이 sha256이므로 run마다 2.3 GB를 다시 읽지 않고, 하루 한 번 계산한 값과 blob 이름을 대조해 적는다.
