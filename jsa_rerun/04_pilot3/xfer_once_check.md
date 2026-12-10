# E2. `xfer_lost` 는 miss에 한 번만 들어가는가

규칙은 계산 전에 `xfer_once_check.py` 머리말에 적었다.

**결과: R07 재계산 "일치" (0.732978 → 0.7330). 켠 run 14개 모두 전환별 `xfer_lost` 합 = `acct_final` ("일치").** Code에서 겹쳐 셀 수 있는 곳은 하나다. Hot-swap의 출력 queue를 재고 비우는 사이의 짧은 경쟁 구간이다 (2절 표의 마지막 행).

## 1. R07을 `[ACCT_FINAL]` 로 다시 계산

| view | arrived | done | late | qfull | policy | xfer_lost |
|---|---|---|---|---|---|---|
| view1 | 6371 | 3681 | 3599 | 2387 | 0 | 2 |
| view2 | 6372 | 1514 | 1302 | 4545 | 0 | 12 |
| view3 | 6369 | 4492 | 4217 | 1578 | 0 | 0 |
| view4 | 6369 | 6311 | 977 | 42 | 0 | 16 |
| 합 | 25481 | 15998 | 10095 | 8552 | 0 | 30 |

- miss = (10095 + 8552 + 0 + 30) / 25481 = 0.732978. 보고의 0.7330과 "일치".
- Run: `jsa_rerun/04_pilot2/runs/20261208T030253Z_jsa1p2r07q4_BoundGuard_r0`

## 2. Code 확인: `xfer_lost` 로 센 frame이 다른 counter에 다시 들어가는가

| `xfer_lost` 의 출처 | 그 frame의 행방 | 다른 counter에 들어가는가 |
|---|---|---|
| Hot-swap 이관 실패 (`adaptive_deploy._transfer`, `lost`) | 옛 input queue에서 꺼냈지만 새 queue에 못 넣어 버린다 | 아니다. `qfull` 은 feeder (`view_handlers.py`) 에서만 더한다. 처리되지 않으니 `done` 도 아니다 |
| Hot-swap 옛 output queue 잔량 (`out_lost`, `adaptive_deploy.py:369–373`) | 잰 뒤 `_drain` 으로 버린다. Handler는 그 전에 새 output queue로 바뀌었다 (3단계) | 아니다. 단, 재기 (`_qlen`) 와 비우기 사이에 handler가 옛 queue에서 하나를 이미 꺼내던 중이면 (handler loop가 `_rq = self.result_queue` 로 잡은 참조, `view_handlers.py:421–422`, `:485–486`) 그 하나가 `done` 과 `xfer_lost` 에 둘 다 들어갈 수 있다. 짧은 경쟁 구간이다. 일어났는지는 확인 못 함 (frame 단위 기록 없음) |
| 교체된 queue의 남은 수 (`retired_residual`, run 끝) | Run이 끝날 때 옛 queue에 남아 있다. 아무도 꺼내지 않는다 | 아니다. 옛 worker는 멈췄고, handler는 옛 output queue를 읽지 않는다 |
| View 정지 (`_stop_view_worker`) | 잰 뒤 비운다 | 아니다 |
| Stop-restart의 output queue 잔량 (`unified_viewer.py`, `_restart_pending`) | 잰 뒤 `drain_queue` 로 버린다 | 아니다 |

- `late` 는 `done` 의 부분집합이다 (`view_handlers._acct_complete`). `policy` 는 shedding이 queue에서 꺼내 버린 frame이다 (`_shed_drain`). 네 항은 위 경쟁 구간 말고는 서로 겹치지 않는다.

## 3. 전환별 합과 `acct_final`

| run | 전환별 합 | `acct_final` | 판정 |
|---|---|---|---|
| R02 | 11 | 11 | 일치 |
| R04 | 8 | 8 | 일치 |
| R06 | 4 | 4 | 일치 |
| R07 | 30 | 30 | 일치 |
| R08 | 0 | 0 | 일치 |
| R09 | 1 | 1 | 일치 |
| R10 | 12 | 12 | 일치 |
| R11 | 0 | 0 | 일치 |
| R12 | 0 | 0 | 일치 |
| R13 | 7 | 7 | 일치 |
| R14 | 0 | 0 | 일치 |
| R15 | 0 | 0 | 일치 |
| R16 | 5 | 5 | 일치 |
| R17 | 4 | 4 | 일치 |

- View별로도 모두 같았다 (`xfer_once_check.json`).
- 전환별 값은 `export_phase_times.py` 가 낸다. Hot-swap의 `lost + out_lost` 와, 그 전환의 apply_start–apply_done 안에서 교체된 queue의 남은 수를 더한다.

## 4. 4단계 집계에 넣은 것

- `06_results/judge.py`: view별 전환별 `xfer_lost` 합이 `acct_final` 과 다르면 "계측 실패" (5절 4.7).
- 전환에 붙지 않던 유실 경로 둘을 기록에 더했다 (commit `60e0adf`, 기록만).
  - Stop-restart가 버린 output queue 결과: `[T] xfer_lost view= n= where=restart_outq`.
  - View 정지: `apply_done kind=stop` 에 `lost=`.
- `export_phase_times.py` 가 이 둘과 `fresh` / `restart` 로 교체된 queue의 남은 수를 전환에 붙인다. 이 경로들은 pilot 2차에서 0이었다. 그래서 위 3절의 결과는 바뀌지 않았다 (고친 뒤 다시 계산해 같음을 확인했다).
