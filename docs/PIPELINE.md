# 파이프라인 사용법·설정 (`src/pipeline`)

데이터 → 타깃 → 분할·경계 공백 → 이벤트 구간까지 담당한다. 모델은 `docs/MODELS.md`, 튜닝은 `docs/TUNING.md`, 평가는 `docs/EVALUATION.md`를 본다.
처음 설정(가상환경, KRX Open API 인증키, `.env`)은 **`docs/SETUP.md`**를 먼저 본다.

> ⚠️ `openapi`(기본): 가격·지수는 KRX Open API, 구성종목·이벤트는 손으로 내려받은 **공식 구성종목 스냅샷**과 공지 목록에서 만든다 (9절).
> `dev_legacy`: 가격·구성종목 모두 개발용 기존 수집 데이터(네이버 수정주가, pykrx).
> `meta.json`이 `reportable: false`이거나 `hold_reasons`가 남아 있는 동안 수치는 결과로 보고하지 않는다 (CLAUDE.md 10.2). `limitations`(공지 없는 이벤트 제외 등)는 결과와 함께 밝힐 한계다.
> `reportable`은 `hold_reasons`가 비어 있을 때만 `true`다. 설정 `final: false`도 보류 사유다 — `final`은 팀원이 승인한 PR로만 켠다 (CLAUDE.md 4.1, #66).

## 1. 실행

```bash
# 필요한 로컬 파일 (git 제외): data/raw/openapi (Open API 수집), data/manual/krx_constituents (구성종목 xlsx),
#   data/manual/events (공지 목록), data/raw/events/announcements.csv (공지일, docs/EVENTS.md)
# 기존 데이터 폴더(선택 — openapi에서는 유가증권 이전 상장 구분에만 씀, dev_legacy에서는 필수)
#   (a) configs/pipeline.yaml의 legacy_dir에 경로 적기 (로컬 경로라 커밋하지 않는 것을 권장)
#   (b) .env 또는 환경변수에 LEGACY_DATA_DIR=.../kosdaq150_forecast/data
.venv/Scripts/python -m src.pipeline prepare                 # Windows
python -m src.pipeline prepare --config configs/pipeline.yaml  # 설정 파일 지정
```

결과는 `data/dev/`(git 제외)에 저장된다.

| 파일 | 내용 |
|---|---|
| `targets_h{h}.parquet` | `ticker, origin_date, horizon, yz_var, split, embargo` — 종목·거래일마다 다음 h일의 Yang–Zhang 분산 |
| `features.parquet` | `ticker, date` + 모델 입력 특성 (아래 표). 모델은 `load_panel`로 읽는다 |
| `event_phases.parquet` | 이벤트 × 5구간: `start, end, complete, reason, split, crosses_split, baseline_overlaps_prev, baseline_overlaps_any_prev` |
| `members.parquet` | `date, ticker` — 그날의 구성종목. 공통 평가의 대조군에 쓴다 (`docs/EVALUATION.md`) |
| `event_features.parquet` | `ticker, date` + 이벤트 단위 변수 5개 (CLAUDE.md 6.2). `load_panel(..., event_features=True)`로 읽는다 |
| `meta.json` | data_source, as_of, 사용한 config 전체, git commit, 패키지 버전, 건수 요약, **`reportable`과 `hold_reasons`** (`final: false`, 공지일 파일에 `crawled` 행이 있음, 임시 공지일, legacy 데이터 등 최종 결과에 반영하지 않는 이유. 비어 있으면 `reportable: true`), `limitations`(공지 없는 이벤트를 뺀 건수 등 보고할 때 밝힐 한계), `members_source`(`official_snapshots` / `legacy`) |

모델이 쓸 수 있는 예측 행 = `yz_var`가 결측이 아니고 `embargo == False`.
이벤트 구간 분석에 쓸 수 있는 행 = `complete == True` 이고 `crosses_split == False`.

### 모델 입력 패널 (`src/pipeline/features.py`, CLAUDE.md 6.2) [제안]

```python
from src.pipeline.features import load_panel
panel = load_panel("data/dev", h=5)   # 특성 + yz_var + log_var + split + embargo
usable = panel[panel["log_var"].notna() & ~panel["embargo"]]
```

t일 특성은 t일 장 마감까지 알 수 있는 값만 쓴다 (3장). 창 안에 결측이 있으면 NaN (보간 없음).
Open API는 유효한 KRX 당일 기준가를 야간·종가 수익률의 분모로 사용한다. legacy는 전일 종가를 사용한다.

| 특성 | 정의 |
|---|---|
| `rv_d` | o_t² + u_t(u_t − c_t) + d_t(d_t − c_t) — 일별 분산 대용치 (야간 수익률 제곱 + Rogers–Satchell) |
| `rv_w`, `rv_m` | `rv_d`의 최근 5일·22일 평균 — HAR 구성요소 (Corsi, 2009) |
| `yz_5`, `yz_22` | 구간 t−h+1 ~ t의 Yang–Zhang 분산 (타깃과 같은 정의, origin t−h의 타깃) |
| `ret` | Open API: ln(C_t / 기준가_t), legacy: ln(C_t / C_{t−1}) |
| `log_turnover` | ln(거래량 / 상장주식수) − `share_lag` (legacy는 보정 없음) |
| `log_mcap` | ln(시가총액) + `share_lag` (legacy는 보정 없음) |
| `is_member` | t일 구성종목 여부 |
| `n_obs` | 종목 첫 행부터 t까지 거래일 수 (이력 길이, 6.3) |
| `log_var` | ln(yz_var) — 학습 타깃(5.2). `yz_var ≤ 0`이면 NaN |

모델별 입력 길이(lookback)는 튜닝 후보로 두었고(`configs/tuning.yaml`), 공통 평가는 모든 모델이 예측한 행만 쓴다. 이 처리는 팀 확인 전이다 (CLAUDE.md 6.3).

테스트: `.venv/Scripts/python -m unittest` (합성 데이터, 네트워크 없음)

## 2. 설정 (`configs/pipeline.yaml`)

| 키 | 기본값 | 설명 |
|---|---|---|
| `data_source` | `openapi` | 데이터 어댑터. `dev_legacy`(기존 데이터만) / `openapi`(가격·지수는 Open API, 구성종목·이벤트는 공식 스냅샷, 9절) |
| `legacy_dir` | `null` | 기존 데이터 폴더. `null`이면 환경변수 `LEGACY_DATA_DIR`. `dev_legacy`에서는 필수, `openapi`에서는 선택(이전 상장 구분에만 씀, 8절) |
| `constituents.snapshot_dir` | `data/manual/krx_constituents` | 공식 구성종목 파일 `kosdaq150_YYYY-MM-DD.xlsx` (`openapi`일 때, 9절) |
| `constituents.notices_path` | `data/manual/events/kosdaq150_changes_2015_2025.csv` | 공지 목록. 이벤트 유형을 적용일의 공지 변경유형에서 가져온다 |
| `constituents.special_inclusions` | 2건 | 특례편입 `{ticker, effective_date, source}`. 공지 목록에 종목이 없어 따로 적는다 |
| `openapi_dir` | `data/raw/openapi` | Open API 수집 폴더 (`openapi`일 때) |
| `corporate_action.gap_limit` | `0.30` | 이전 5.4 규칙의 가격 기준 변경일 판정(`corp_action`): ratio = 시가/전일 종가가 ratio > 1 + 값 또는 ratio < 1 − 값 (기본 1.3 / 0.7). `openapi`에서는 기준가(CLAUDE.md 5.4)를 쓰므로 **비교·검증용 표시로만 남고 타깃·특성 계산에는 쓰지 않는다** — 8절 |
| `corporate_action.shares_ratio` | `1.5` | 같은 판정(비교용): 상장주식수가 전일 대비 이 배수 이상(또는 역수 이하)으로 바뀐 날 |
| `as_of` | `"2024-12-30"` | 데이터 기준일. 이후 데이터는 잘라낸다. 원래 계획은 2025년 마지막 거래일. 공식 스냅샷은 2025-12-12까지 있지만 슬라이딩 윈도우 분할(테스트 2020~2024)을 바꾸지 않으려고 유지한다 (#55) |
| `split.train_end` | `"2021-12-31"` | 이전 고정 분할의 학습 구간 끝. 검증 = 2022~2023. 슬라이딩 윈도우(CLAUDE.md 4.1)는 이 값을 쓰지 않는다 — 아래 2.1 |
| `split.val_end` | `"2023-12-31"` | 검증 구간 끝. 테스트 = 그다음 날 ~ `as_of` |
| `horizons` | `[5, 22]` | 예측 기간 h(영업일). 분할 경계마다 h일씩 비운다 |
| `yang_zhang.demean` | `true` | Yang–Zhang 분산의 평균 처리 — 아래 3절 |
| `event_phases` | CLAUDE.md 4.3 | 구간별 기준점(`anchor`: `announce` 공지일 / `effective` 편입일)과 영업일 오프셋 `range: [시작, 끝]`(양 끝 포함). `announce_to_effective`(공지일 ~ 편입일 직전)는 고정 |
| `placeholder_announce` | `effective` | 공지일이 없을 때 쓰는 임시 공지일. 지금은 편입일만 지원 — 아래 4절 |
| `events_path` | `data/raw/events/announcements.csv` | 실제 공지일 CSV (`python -m src.events from-notices`로 생성). 설정하면 기존 구성종목 변화와 일대일 대조한 뒤 실제 공지일을 사용한다. 형식은 `docs/EVENTS.md`. `null`이면 임시 공지일 |
| `events_missing` | `drop` | 공지일이 없는 이벤트 처리. `error` = 중단(일대일 대응 필수), `drop` = 빼고 진행(건수는 출력·meta의 `limitations`에 남김, 2026-12-07 확정 #62). 구성종목 변화가 없는 공지는 어느 쪽이든 중단 |
| `event_known_from` | 2018-02-09, 2018-06-28 | 이벤트 단위 변수를 쓰기 시작할 공지일 (적용일 → 공지일). 아래 2.2 |
| `out_dir` | `data/dev` | 결과 저장 폴더 (레포 루트 기준) |

### 2.1 슬라이딩 윈도우 (CLAUDE.md 4.1, #50)

`prepare` 결과는 윈도우와 관계없이 하나다. 윈도우별 분할은 패널을 불러올 때 붙인다: `load_panel(data_dir, h, window=2020)` (`windows.assign_window`).

- `split`: 테스트 연도 Y마다 학습 Y−4 ~ Y−2(`train`), 검증 Y−1(`val`), 테스트 Y(`test`), 다음 해 Y+1(`next`), 학습 전(`pre`). 그 뒤 행은 뺀다.
- `pre` 행은 EWMA 초기값, 시퀀스 입력 창처럼 예측 시점 이전 정보를 쓰는 데만 쓰이고 학습에는 들어가지 않는다.
- `embargo`: 학습·검증의 마지막 h일, 그리고 타깃 구간이 달력 밖(`as_of` 이후)인 행. 테스트와 다음 해 사이에는 두지 않는다.
- `targets_h{h}.parquet`과 `event_phases.parquet`의 `split`·`embargo`·`crosses_split`은 이전 고정 분할 값이며 윈도우에서는 쓰지 않는다.

### 2.2 이벤트 단위 변수의 시점 (CLAUDE.md 6.2, #50)

`src/pipeline/event_features.py`. 공지 다음 거래일부터 쓴다.

- **`event_known_from`**: 공지일 CSV는 같은 적용일의 이벤트에 첫 공지일을 붙인다(`docs/EVENTS.md`). 공지가 여러 건이면 나중 공지의 내용이 미리 반영되므로 변수에는 늦은 공지일을 쓴다.
  - 2018-02-09: 셀트리온 이전상장. 변경일이 2018-02-07 공지에서 확정됨 (첫 공지 02-06)
  - 2018-06-28: 공지 2건(06-22, 06-26). 종목별 공지를 구분하는 자료가 없어 늦은 쪽을 씀
  - 공지 목록에서 같은 적용일에 공지가 2건 이상인 날은 이 이틀뿐이다. 달라지는 행은 10행이다 (개발용). 5구간의 공지일은 바꾸지 않는다.
- **한계**: 공지됐다가 실시되지 않은 변경은 구성종목이 바뀌지 않아 이벤트 자료에 없다. 2021-05-24에 예정됐다가 2021-05-18에 미실시로 공지된 서부T&D 변경이 그렇다.
  공지 시점에는 예정된 변경이었으므로 그 기간의 변수는 사후 정보로 0이 된 셈이다. 공지 목록에 원래 공지가 없어 반영할 수 없다. 적용일이 빈 조건부 공지 6건도 변수에 들어가지 않는다.

### 3. `yang_zhang.demean` — n = 5에서의 평균 처리 (CLAUDE.md 5.3)

h일 구간(n = h)의 야간 수익률 o, 장중 수익률 c의 분산을 어떻게 구할지 정한다.

| 값 | 식 | 특징 |
|---|---|---|
| `true` (기본) | σo² = 1/(n−1)·Σ(o − ō)², σc² = 1/(n−1)·Σ(c − c̄)² | Yang & Zhang (2000) 원래 정의. n = 5에서 자유도 4라 흔들릴 수 있다 |
| `false` | σo² = 1/n·Σo², σc² = 1/n·Σc² | 평균 0 가정. 짧은 구간에서 덜 흔들리지만 추세가 있으면 커진다 |

두 경우 모두 σRS² = 1/n·Σ[u(u−c) + d(d−c)], σYZ² = σo² + k·σc² + (1−k)·σRS²,
k = 0.34 / (1.34 + (n+1)/(n−1)) (n = 5 → 0.120, n = 22 → 0.140). 식은 `src/pipeline/target.py` docstring에도 있다.
값을 바꾸면 이전 결과와 비교할 수 없으므로 `meta.json`의 `config`로 어느 설정인지 확인한다.

### 4. 임시 공지일 (`placeholder_announce`)

시점 규칙(CLAUDE.md 3장)과 5구간(4.3)은 공지일 기준인데, 기존 데이터에는 공지일이 없다.
개발용으로 **편입일을 공지일로 쓰고 `announce_source = placeholder`** 로 표시한다. 그 결과:

- `announce_to_effective` 구간은 항상 빈 구간 (`reason = 빈 구간 (임시 공지일)`)
- `baseline`·`anticipation`은 실제보다 공지~편입 기간만큼 뒤로 밀린다
- 이벤트의 분할 배정도 실제 공지일과 다를 수 있다

→ 이 상태의 구간별 결과는 해석하지 않는다. 실제 공지일을 구축한 뒤 `events_path`에
`data/raw/events/announcements.csv`를 설정하면 `src/events`가 기존 구성종목 변화와 일대일 대조하고,
실제 공지일과 `announce_source`의 `crawled`/`manual` 값을 사용한다.

## 5. 처리 규칙 요약

- **거래정지**: 시가·고가·저가가 0이거나 **거래량이 0인 날**은 OHLC·거래량을 결측으로 둔다 (보간 없음).
  기존 데이터에는 OHLC가 직전 종가로 채워지고 거래량만 0인 날이 있어 거래량 0도 거래정지로 본다.
- **타깃 결측**: 구간 안에 결측이 하나라도 있으면 NaN. 거래정지일과 그다음 날의 수익률은 결측이다
  (legacy는 직전 종가가 없어서, Open API는 기준가가 있어도 CLAUDE.md 5.3에 따라). 상장 전·첫 관측일·데이터 끝(as_of 이후)도 NaN.
- **경계 공백**: origin의 분할과 타깃 구간 끝(origin + h영업일)의 분할이 다르면 `embargo = True`.
- **이벤트 분할**: 공지일 기준. 전체 윈도우(기준 구간 시작 ~ 사후 구간 끝)가 경계를 넘으면 `crosses_split = True`.
- **불완전 구간**: 달력 시작 전 / as_of 이후 / 종목 데이터 기간 밖이면 `complete = False`, 이유는 `reason`.
- **기준 구간 겹침**: 기준 구간과 이전 이벤트의 단기 충격·사후 구간이 날짜상 실제로 교차하면 표시한다. 같은 종목이면 `baseline_overlaps_prev`, 다른 종목도 포함하면 `baseline_overlaps_any_prev`다. 두 판정은 적용일 순서로 하며, 민감도 분석에서는 같은 종목 겹침을 기본 제외한다 (`docs/EVALUATION.md`).
- **구성종목 검증**: 편입 이벤트는 편입일에 구성종목이고 직전 거래일엔 아닌지(편출은 반대) 확인해 불일치 건수를 출력한다.

## 6. 실행 건수 (개발용 — 결과 아님)

`prepare` 출력의 건수만 기록한다 (파이프라인 점검용).

**2026-11-05: `openapi`, 실제 공지일, 검증 2년, 기준가 규칙·거래정지 직후 제외·주식수 시차 보정 (코드 `b7bd9e3`, 출력 `data/dev_bp`)**

- 2026-11-06 재튜닝·검증 평가(`docs/TUNING.md` 4.1)가 이 결과를 썼다.
- 종목·거래일 행 809,992, 이전 상장 추정 15종목, 상장폐지 추정 25종목
- 수익률 제외 행: 기준가 방식 12,232 (검증식 불일치·계산 불가 11,535, 거래정지 직후 311) / 비교용 전일 종가 방식 12,494.
  이전 규칙의 가격 기준 변경 표시(`corp_action`) 329건(종목·거래일) 중 262건은 기준가로 수익률을 계산함. 주식수 시차 보정 5,074행·142종목
- 이벤트 568 (공지 없어 뺀 이벤트 16, EVENTS.md 참고): train 402 / val 114 / test 52. 윈도우가 분할 경계를 넘어 제외: train 34 / val 64 / test 32
- h = 5: 사용 가능 예측 행 train 541,079 / val 169,531 / test 81,057, yz_var ≤ 0 1건
- h = 22: train 531,736 / val 162,992 / test 74,989, yz_var ≤ 0 0건

**2026-11-03: `openapi`, 실제 공지일, 검증 2년, 이전 5.4 규칙 (이전 기록)**

- 종목·거래일 행 809,992, 가격 기준 변경 표시 329일, 이전 상장 추정 15종목, 상장폐지 추정 25종목
- 이벤트 568 (공지 없어 뺀 이벤트 16): train 402 / val 114 / test 52. 윈도우가 분할 경계를 넘어 제외: train 34 / val 64 / test 32
- h = 5: 사용 가능 예측 행 train 540,181 / val 169,228 / test 80,977, yz_var ≤ 0 1건
- h = 22: train 528,297 / val 161,896 / test 74,752, yz_var ≤ 0 0건

**2026-10-17: `dev_legacy`, 임시 공지일, 검증 1년 (이전 기록)**

- 거래일 2,328 (2015-07-13 ~ 2024-12-30), 종목 386, 이벤트 584 (구성종목 변화와 불일치 0)
- h = 5: 사용 가능 예측 행 train 601,401 / val 86,562 / test 84,517, yz_var ≤ 0 3건 (5일 내내 가격이 같은 구간, −8e−8 수준 부동소수점 오차)
- h = 22: train 591,353 / val 80,159 / test 78,225, yz_var ≤ 0 0건
- 이벤트(공지일 기준 분할): train 462 / val 64 / test 58. **윈도우가 분할 경계를 넘어 제외: train 28 / val 64(전부) / test 38**

## 7. 알려진 문제 · 팀 논의 필요

1. **[해결 — 2026-11-03, 검증 2년으로 변경]** 원래 검증 구간(2023)에는 쓸 수 있는 이벤트가 없었다. 이벤트 윈도우(공지일 −120 ~ 편입일 +120, 중앙값 253거래일)가
   검증 구간 1년(2023, 약 245영업일)보다 길어, "윈도우가 경계를 넘으면 그 구간에서 제외"(CLAUDE.md 3장)를
   적용하면 6월·12월 정기변경 이벤트는 모두 빠졌고 주 예측 기간 선택 규칙(7.4)을 쓸 수 없었다. 검증을 2년으로 늘려 해결했다 (CLAUDE.md 4.1, DECISIONS.md D18).
2. **as_of와 테스트 구간**: Open API 원시 데이터는 2025-12-30까지 있지만, 처음에는 구성종목 이력(기존 데이터)이 2024-12-30에서 끝나 `as_of`를 2024-12-30으로 두었다.
   공식 스냅샷으로 바꾼 뒤(#55)에도 분할(CLAUDE.md 4.1, 테스트 2020~2024)을 바꾸지 않으려고 유지한다. 테스트 구간은 개발 중에 보지 않는다(4.1). 2026-11-03 열람 기록도 CLAUDE.md 4.1에 있다.
3. **yz_var ≤ 0**: 모델은 로그 분산으로 학습하므로(5.2) 0 이하 값의 처리(제외 등)를 모델 단계에서 정해야 한다. 건수는 `meta.json`에 있다.
   `load_panel`은 이 행의 `log_var`를 NaN으로 두어 학습·평가에서 빠지게 한다.
4. 견고성 확인용 편입일 ±250영업일 윈도우(4.3)와 종가-종가 실현변동성 타깃(5.2)은 아직 없다.
5. **[해결 — 2026-12-03, #55]** 구성종목 이력·이벤트는 `openapi`에서 공식 구성종목 스냅샷으로 만든다 (9절, DECISIONS.md D33).

## 8. KRX Open API 수집·어댑터 (`src/krxapi`, `src/pipeline/openapi.py`)

공식 경로. 승인된 API 세 개를 쓴다: **코스닥 일별매매정보**(`sto/ksq_bydd_trd`, 날짜별 코스닥 전 종목),
**KOSDAQ 시리즈 일별시세정보**(`idx/kosdaq_dd_trd`, `IDX_NM == "코스닥 150"` 행), **코스닥 종목기본정보**
(`sto/ksq_isu_base_info`, 상장일). 유가증권 일별매매정보는 신청하지 않았다. 명세서: `docs/API 명세서/Spec.docx`.

```bash
# .env: KRX_OPENAPI_KEY(인증키), COLLECTOR_ID
.venv/Scripts/python -m src.krxapi collect --date 2015-07-13  # 시험: 하루만
.venv/Scripts/python -m src.krxapi collect --limit 5          # 시험: 처음 5평일
.venv/Scripts/python -m src.krxapi collect                    # 전체 (하루 한도에 닿으면 멈춤 → 다음 날 다시 실행하면 이어 받음)
.venv/Scripts/python -m src.krxapi validate --complete        # 저장된 파일 검사 (네트워크 없음)
.venv/Scripts/python -m src.krxapi verify                     # MANIFEST 해시 대조
```

- 설정 `configs/krxapi.yaml`: `as_of`(2025-12-30, [미확인]), `start`, `sleep_sec`(0.5), `retries`(3), `daily_limit`(9,500 — 키당 하루 10,000건)
- 순서: 평일마다 지수 → `코스닥 150` 행이 있는 날(거래일)마다 종목 → 달마다 마지막 거래일에 종목기본정보.
  - **휴장일 판정**: 지수가 비면 종목 API도 비었는지 확인해야 휴장일로 본다. 휴장일은 0행 지수·종목 파일로 남겨 다시 요청하지 않는다.
    지수만 비고 종목 데이터가 있으면 실패로 기록한다. 끝나면 연도별 평일 휴장 수를 출력한다(KRX 휴장일과 대조).
  - 종목기본정보는 과거 날짜로 조회하면 그날 상장돼 있던 종목 전체(나중에 상장폐지된 종목 포함)가 오고 상장일은 바뀌지 않으므로
    월 1회면 충분하다 (한 달 안에 상장·폐지된 종목만 빠질 수 있음).
- **응답 검증** (실패하면 파일을 만들지 않고, 다시 실행하면 그 단위만 받는다): 필수 열, `BAS_DD == 요청일`,
  종목코드(`ISU_CD`, `ISU_SRT_CD`) 빈 값·중복, `코스닥 150` 행이 정확히 1개, 거래일인데 0행.
- **`validate`**: 휴장일 표시 파일 짝, 거래일 종목 파일 존재·검증, 거래가 있던 종목의 OHLC 관계(저가 ≤ 시가·종가 ≤ 고가,
  거래정지 행 제외), 월말 종목기본 파일. `--complete`는 모든 평일 지수 파일이 있는지도 본다.
- **호출 수**: `data/_state/openapi-requests-YYYY-MM-DD.json`에 날짜별로 누적한다. 같은 날 여러 번 실행해도 합산해 `daily_limit`에서 멈춘다.
  429(요청 제한)도 그날 수집을 멈춘다. 종료 코드: 0 정상 / 1 실패한 단위 있음 / 2 한도·요청 제한으로 멈춤.
- 401 `Unauthorized Key` = 키 문제, `Unauthorized API Call` = 그 API 이용신청이 승인되지 않음 → 재시도하지 않고 멈춘다.
  네트워크 오류·5xx·JSON이 아닌 응답은 최대 `retries`회 재시도한다.
- 저장: `data/raw/openapi/{kosdaq_index|kosdaq_daily|kosdaq_basic}/date=YYYYMMDD.parquet` (원본 문자열), `progress.jsonl`, `MANIFEST.csv`, `snapshot.json`
- 요청 수: 2015-01 ~ 2025-12 평일 약 2,870 + 거래일 약 2,710 + 휴장일 확인 약 160 + 월말 132 ≈ 5,900건 (하루 안에 가능)
- 휴장일 이중 확인, 응답 검증, `validate`, 날짜별 호출 수 기록, 429 처리, `--date`는 이나영 님 수집기(`topic/krx-openapi`의 `src/crawl`)에서 가져왔다.

**어댑터에서 처리하는 것**

- 확인된 사실 (2015-07-13 시험): `ISU_CD`는 6자리 단축코드, 숫자에 쉼표 없음, **수정주가가 아님**(카카오 종가 134,800),
  그날 KOSDAQ150 150종목이 모두 응답에 있음(현재 상장폐지된 16종목 포함), 코스닥 150 지수 값이 기존 데이터와 같음.
  가격 데이터의 생존 편향은 이렇게 완화되지만, 스냅샷 사이 거래일은 직접 확인하지 않았고 공지 없는 이벤트 제외·이전 상장 구간 절단이 있어 완전히 제거됐다고 단정하지 않는다 (CLAUDE.md 2.2).
- 숫자 변환: 쉼표 제거, `""`·`"-"`는 결측. 거래정지(시가·고가·저가 0·결측 또는 거래량 0)는 OHLC·거래량 결측.
- **KRX 기준가**: `CMPPREVDD_PRC`를 숫자로 보존하고 `base_price = close - cmp_prevdd_prc`로 복원한다.
  Yang–Zhang 야간 수익률은 `ln(open / base_price)`, `ret`은 `ln(close / base_price)`로 계산한다. 장중 항은 그대로다.
  `FLUC_RT ≈ 100 × cmp_prevdd_prc / base_price`를 소수 둘째 자리 반올림 범위에서 검증한다.
- **기준가 방식 제외 행**: 기준가 결측·0 이하, 검증식 불일치, 신규상장·종목 첫 관측일, OHLC 결측·0,
  거래량 0인 행, 거래정지 직후(직전 거래일에 거래나 행이 없는 날). `prepare`는 이 건수와 기존 방식의 제외 건수를 `meta.json`과 콘솔에 함께 남긴다.
- **기존 `corp_action` 규칙**: 시가/전일 종가 1.3 초과·0.7 미만 또는 주식 수 1.5배 변화 규칙은
  기준가 계산을 막지 않으며 검증·견고성 비교용으로 유지한다.
- **외부 검증**: 기존 네이버 수정 OHLC와 가격 수준이 아닌 종가·야간 수익률을 비교하는 방법과 실행 명령은
  `docs/PRICE_VALIDATION.md`에 정리한다. 외부 수정주가는 검증에만 사용하고 모델 입력으로 사용하지 않는다.
- **주식수 시차(`share_lag`, 이슈 #36)**: 권리락·분할일에 가격은 바뀌지만 `LIST_SHRS`와 `MKTCAP`은 신주 상장일에 바뀌는 경우가 많다.
  5% 넘는 기준가 하락에서 주식수가 맞게 바뀌지 않으면 미반영분을 로그로 기록해 `log_mcap`·`log_turnover`를 보정한다.
  주식수가 미반영분의 절반 이상 늘면 반영된 것으로 보고, 120거래일 안에 없으면 보정을 멈춘다. 기준가가 오른 날은 다루지 않는다.
  t일까지의 값만 쓰며 원본 `mcap`·`shares`는 바꾸지 않는다. ETF PDF 비중 drift에는 아직 적용하지 않았다.
- **이전 상장 종목**: 승인된 API는 코스닥뿐이라, 유가증권시장으로 옮긴 종목은 이전 이후 데이터가 없다. 그 구간은
  `event_phases`에서 "종목 데이터 기간 밖"으로 자동 제외되고, `prepare`가 이전 상장 추정 종목 수와 제외된 구간 수를 출력한다.
  판정(`early_end`): universe 종목 중 코스닥 데이터가 as_of 전에 끝나는데 기존 데이터는 7일 넘게 이어지면 `moved`, 같이 끝나면 `ended`(상장폐지 추정).
  기존 데이터 폴더(`legacy_dir`)가 없으면 `unknown`으로 두고 이전 상장 제외 건수를 따로 출력하지 않는다. 데이터와 제외 구간은 같다.
- 상장일(`listing`): 월말 종목기본정보의 `LIST_DD`를 종목별로 모은다.

## 9. 공식 구성종목 스냅샷 (`src/pipeline/official.py`, #55)

KRX Open API는 구성종목 이력을 주지 않는다. 대신 KRX 화면에서 **손으로** 내려받은 KOSDAQ150 구성종목 파일을 쓴다
(129개, 2015-07-13 ~ 2025-12-12, 변경 적용일과 그 전 거래일. 검증은 `docs/CONSTITUENT_VALIDATION.md`).

- 날짜순으로 이웃한 두 스냅샷이 연속 거래일이면 뒤 날짜에 변화를 적용한다: 앞에만 있으면 편출, 뒤에만 있으면 편입.
- 연속 거래일이 아닌 두 스냅샷은 종목 집합이 같아야 한다. 다르면 변경일을 알 수 없으므로 `prepare`가 멈춘다.
- 스냅샷 사이 거래일의 구성종목은 앞 스냅샷과 같다고 본다. 마지막 스냅샷 이후 날짜는 만들지 않는다.
- **이벤트 유형**: 같은 적용일의 반영된 공지 변경유형이 정기변경이면 정기변경, 수시변경·특별변경이면 수시변경.
  반영된 공지가 없는 적용일(16건, DECISIONS.md 2.7)은 수시변경으로 두며, 공지일 결합에서 빠진다.
  특례편입은 `constituents.special_inclusions`로 바꾼다 (192080 2015-12-11, 265520 2017-06-09, KRX 보도자료로 확인).
- 공지일은 여기서 붙이지 않는다. `events_path`의 공지일 CSV(`python -m src.events from-notices`, `docs/EVENTS.md`)가 붙인다.

기존 데이터(legacy)와 비교 (2026-12-03, `as_of: 2024-12-30`, 개발용):

| 항목 | 결과 |
|---|---|
| 일별 구성종목 (`members.parquet`) | 349,180행 모두 같음 (2015-07-13 ~ 2024-12-30). 같은 날짜 안의 행 순서만 다름 (종목코드순) |
| 이벤트 584건의 적용일·종목·방향 | 모두 같음 |
| 이벤트 유형 | 10건이 다름: 정기변경 → 수시변경 (2018-06-28 4건, 2021-06-29·2023-06-20·2024-06-24 각 2건). 공지 제목이 합병·이전상장에 따른 수시변경 |
| `targets_h5`·`targets_h22`·`features` | 809,992행 모두 같음 |
| `event_phases` | 2,840행 중 `event_type` 50행(10건 × 5구간)만 다름. 구간·제외 이유는 같음 |
| `event_features` | `event_type` 177행만 1 → 0 (2018년 74, 2021년 45, 2023년 30, 2024년 28). 나머지 변수 4개는 같음 |
| `meta.json` 건수 | 같음 (이벤트 568, 공지 없어 뺀 이벤트 16, 이전 상장 추정 15종목 — `legacy_dir`를 준 실행) |

따라서 변수 없는 9개 모델의 튜닝·예측은 그대로 쓰고, `event_type`을 입력으로 받는 이벤트 변수 모델 60개 조합만 다시 튜닝한다.
