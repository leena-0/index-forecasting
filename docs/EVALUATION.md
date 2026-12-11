# 공통 평가 사용법 (`src/evaluate`)

모델마다 평가 코드를 따로 만들지 않는다 (CLAUDE.md 6.2). 모든 모델은 예측 테이블만 내고, 이 코드가 지표를 계산한다.

> ⚠️ prepare 결과의 `reportable: false`가 평가 결과 `meta.json`에도 그대로 넘어간다. 이 상태의 수치는 결과로 보고하지 않는다.

## 1. 실행

```bash
# 먼저 prepare 결과 폴더가 있어야 한다 (members.parquet 포함 — 예전 결과 폴더는 prepare를 다시 실행)
.venv/Scripts/python -m src.evaluate --pred 예측1.parquet 예측2.parquet --data-dir data/dev --split val
```

- `--split test`는 `--final`을 함께 줘야 실행된다. 테스트 구간은 한 번만 본다 (CLAUDE.md 4.1, 열람 기록도 여기에 있다).
- `--alpha`(MCS 유의수준, 기본 0.10), `--B`(부트스트랩 횟수, 기본 1000), `--seed`(기본 0), `--out`(기본 `data/eval/<split>`)

예측 테이블 열 (CLAUDE.md 6.2): `ticker, origin_date, horizon(5|22), pred_log_var, model, seed, version`

| 결과 파일 | 내용 |
|---|---|
| `summary.csv` | split, horizon, model별 평가 행 수와 평균 QLIKE·MSE |
| `dm_h{h}.csv` | 모델 쌍별 Diebold–Mariano (QLIKE). `stat < 0`이면 `model_1`의 손실이 작다 |
| `mcs_h{h}.csv` | Model Confidence Set (QLIKE). `in_mcs`, `mcs_p`, 빠진 순서 |
| `sensitivity.csv` | 편입 민감도 Sens_{m,s} (QLIKE), 구간별 이벤트 수 |
| `sensitivity_all_baselines.csv` | 기준 구간 겹침도 포함한 민감도 (이전 방식과 비교) |
| `sensitivity_no_prior_event_overlap.csv` | 다른 종목의 이전 이벤트와 날짜가 겹친 기준 구간까지 제외한 민감도 (표본 감소 확인용) |
| `baseline_overlap_audit.csv` | 편입 이벤트별 기준 구간 겹침·완전성·분할 경계 여부 |
| `no_baseline_post.csv` | 유효한 기준 구간이 없는 편입 이벤트의 사후 구간 ln(L^E / L^C) |
| `event_window.csv` | 편입 이벤트 윈도우 안의 평균 QLIKE·MSE (split, horizon, model) |
| `horizon_choice.csv` | 7.4 주 예측 기간 선택: EWMA 대비 1단계 모델 평균 QLIKE 개선율 (`docs/TUNING.md` 3절). 7.4는 검증 구간 규칙이라 `--split val`의 파일만 쓴다 (테스트 평가에도 만들어지지만 쓰지 않는다) |
| `meta.json` | 입력 모델·seed·version, 설정, 건수, prepare의 `reportable`·`hold_reasons` |

### 1.1 슬라이딩 윈도우 평가 (CLAUDE.md 4.1, 7장, #50)

```bash
.venv/Scripts/python -m src.evaluate.walk_forward --preds data/preds/wf --data-dir data/dev --final
```

`--preds` 폴더의 `w{테스트 연도}/` 다섯 개를 읽는다 (`src.tune --window`, 같은 모델·h가 모두 있어야 한다). 테스트 결과라 `--final`을 줘야 실행된다. 2026-12-08에 한 번 실행했고 다시 실행하지 않는다 (실행 기록과 결과 요약은 `docs/TEST_RESULTS.md`).

| 결과 파일 | 내용 |
|---|---|
| `summary.csv`, `summary_by_year.csv` | 이어 붙인 테스트 예측의 평균 QLIKE·MSE (전체, 테스트 연도별) |
| `dm_h{h}.csv`, `mcs_h{h}.csv` | 이어 붙인 테스트 예측의 DM·MCS |
| `sensitivity.csv` | 편입 민감도. `variant`: `main`(주 결과), `phase_min_1`·`base_33`·`base_any`·`with_overlap`(조건을 하나씩 바꾼 결과, `with_overlap`은 겹친 기준 구간 포함), `stitched`(이어 붙인 예측). `sens` = 이벤트 평균, `median`, `pooled`(이전 방식), `ci_low`·`ci_high`, `loo_min`·`loo_max`(이벤트를 하나씩 뺐을 때의 범위) |
| `event_sens.csv`, `leave_one_out.csv` | 주 결과의 이벤트별 민감도, 이벤트를 하나씩 뺐을 때의 변화 (변화가 큰 순) |
| `exclusions.csv` | variant·h·구간별 이벤트 수와 제외 이유 (이유가 빈칸이면 사용) |
| `no_baseline_post.csv` | 기준 구간 조건으로 빠진 이벤트의 사후 구간 ln(L^E / L^C) |
| `summary_by_regime.csv` | 공매도 제도 구간별 평균 QLIKE·MSE (CLAUDE.md 4.2). 타깃 기간 t+1 ~ t+h가 한 구간 안에 들어가는 예측만 쓰고, 경계에 걸쳐 뺀 (종목, 시점) 수는 `meta.json`의 `counts.regime_straddle_dropped` |
| `sensitivity_by_regime.csv` | 주 결과의 편입 민감도를 편입(편출)일이 속한 공매도 제도 구간별로 집계 (열은 `sensitivity.csv`와 같고 `regime`, `rule`이 붙음). 서술용이며 제도의 효과로 해석하지 않는다 |
| `sensitivity_wide250.csv`, `exclusions_wide250.csv` | 견고성: 편입일 −250 ~ −1(기준)과 0 ~ +249(`post`) 두 구간의 민감도, 이벤트 수와 제외 이유 (CLAUDE.md 4.3, `src/evaluate/wide_window.py`). 이어 붙인 예측을 쓰고, 두 구간 모두 예측 50% 이상, 같은 종목의 다른 이벤트가 ±250 안에 있으면 제외 |

- **이벤트 모델**: 기준 구간 첫 예측 시점의 연도 윈도우 하나. 해를 넘는 예측은 그 윈도우의 다음 해 예측을 쓴다. 공통 표본은 윈도우마다 따로 구한다.
- **구간 배정**: 예측 시점 a−1 ~ b−h (타깃이 구간 [a, b] 안). 기준 구간 조건의 분모는 이 개수다 (h = 5는 56, h = 22는 39).
- **대조군**: 타깃 기간이 어떤 이벤트 윈도우와도 겹치지 않는 구성종목. 예측 시점으로만 판정하면 첫 예측 시점(윈도우 전날)에 편입 종목이 자기 대조군에 들어간다.
- **기준 구간 겹침**: `event_phases.parquet`의 `baseline_overlaps_prev`(같은 종목)가 True인 이벤트는 주 결과에서 빠지고 `no_baseline_post.csv`로 간다.
- **이벤트 단위 변수**: 예측 폴더에 `{모델}+EV`가 있으면 위 파일은 변수 없는 예측만으로 만들고(주 결과), `with_events/`에 넣은 것과 뺀 것을 같은 공통 표본으로 다시 평가한다.
  `event_feature_effect.csv`는 같은 모델의 유무 비교(평균 QLIKE 차이와 DM)다. 두 결과는 공통 표본이 달라 서로 섞어 비교하지 않는다.
- **사후 세부 분석** (#72, 테스트 결과를 본 뒤 추가): `python -m src.evaluate.model_contrast --in <위 결과 폴더> --out data/eval/rq1_detail`은
  `event_sens.csv`만 다시 집계해 모델 쌍의 민감도 차이(`sens_pairwise.csv`, 같은 편입일 부트스트랩 추출), 구간별 손실 수준과 모델 순위(`phase_levels.csv`),
  모델 계열별 민감도(`family_sens.csv`, `family_pairwise.csv`)를 낸다. 예측·테스트 평가는 다시 실행하지 않는다. 결과 요약은 `docs/TEST_RESULTS.md` 7절.
- **사후 세부 분석 2차** (#74): `python -m src.evaluate.event_profile --preds data/preds/wf --data-dir data/dev_wf --final-dir <위 결과 폴더> --out data/eval/rq1_profile`은
  저장된 테스트 예측에서 주 결과와 같은 이벤트·구간·모델 예측을 다시 모아(예측 수·손실 합이 `event_sens.csv`와 다르면 멈춤)
  편향 x = ln(σ²/σ̂²)과 흩어짐(`bias.csv`), 실현 변동성 수준 변화(`realized.csv`), 편입일 기준 날짜별 흐름(`profile.csv`)을 낸다. 결과 요약은 `docs/TEST_RESULTS.md` 8절.
- **사후 분석 3차** (#76): `python -m src.evaluate.naive_benchmark --preds data/preds/wf --data-dir data/dev_wf --final-dir <위 결과 폴더> --out data/eval/rq1_naive`는
  직전 변동성 예측(Naive, pred_log_var = ln `yz_h`, 학습 없음)을 저장된 테스트 예측에 더해 같은 평가 코드로 별도 폴더에 평가한다.
  9개 모델의 전체 손실과 이벤트별 손실 합이 주 결과와 다르면 멈춘다. `naive_pairwise.csv`는 Naive와 각 모델의 민감도 차이. 결과 요약은 `docs/TEST_RESULTS.md` 9절.
- **사후 분석 4차** (#78): `python -m src.evaluate.calibration --preds data/preds/wf --data-dir data/dev_wf --final-dir <위 결과 폴더> --out data/eval/rq1_calibration`은
  이어 붙인 테스트 예측으로 모델별 보정(`calibration.csv`: r̄ = 평균 σ²/σ̂², QLIKE = 수준 편향 + 흩어짐 분해, Mincer–Zarnowitz), HAR 대비 차이(`calibration_vs_ref.csv`),
  예측 시점의 시장·종목 변동성(`yz_22`) 5분위별 손실·순위(`vol_levels.csv`)를 낸다. 날짜 단위 원형 블록 부트스트랩(22거래일). 모델별 n·평균 QLIKE가 `summary.csv`와 다르면 멈춘다. 결과 요약은 `docs/TEST_RESULTS.md` 10절.
- 아래 2절 5~6번은 이전 고정 분할 평가(`python -m src.evaluate`)의 방식이다.

## 2. 계산 방식과 가정

정의식은 각 모듈의 docstring에 있다 (`losses.py`, `compare.py`, `sensitivity.py`).

1. **공통 표본**: 모든 모델이 예측한 (종목, 날짜, h)만 평가한다. 빠진 행 수는 `meta.json`의 `dropped_not_common` (CLAUDE.md 6.3).
2. **제외 행**: `embargo == True`, 타깃 결측, `yz_var ≤ 0`(QLIKE 계산 불가).
3. **seed가 여러 개**: 예측값을 평균하지 않고 seed별 손실을 평균한다.
4. **DM·MCS 입력**: 날짜마다 종목 평균 손실을 낸 시계열. DM은 Newey–West HAC(시차 h−1), MCS는 T_max 통계량 +
   원형 블록 부트스트랩(블록 길이 h).
5. **대조군**: 그날의 구성종목 중 어떤 편입·편출 이벤트 윈도우(첫 구간 시작 ~ 마지막 구간 끝)에도 들지 않은 종목.
6. **L^E, L^C**: 이벤트 × 날짜를 모두 모은 평균. 구간 s마다 기준 구간과 s가 모두 완전한 편입 이벤트만 쓴다.
   공통 표본에서 기준 구간의 예측이 하나도 없거나 같은 종목의 이전 이벤트 단기 충격·사후 구간과 겹친 이벤트는 `sensitivity.csv`에서 제외한다. 다른 종목의 이전 이벤트와 같은 날짜가 겹치는 경우는 별도 결과로 비교한다. 겹침 자체는 구간의 `complete` 값을 바꾸지 않는다.
7. **기준 구간 없는 사후 비교**: 기준 구간 불완전·예측 결측·같은 종목 겹침으로 기준 구간을 사용할 수 없는 이벤트는 `no_baseline_post.csv`의 사후 비교 후보가 된다. 2026-11-06 기존 검증 평가(겹침 규칙 적용 전, 개발용)에서는 편입 이벤트 25건 중 8건이 해당했다 — 기준 구간 불완전 3건, 시퀀스 모델 66일 입력 창 안 결측 4건, 기준 구간 타깃 결측 1건. 새 겹침 규칙의 건수는 재실행 후 `meta.json`의 `counts.baseline_overlap`에서 확인한다. 기존 prepare 산출물에는 새 겹침 열이 없어 다시 prepare해야 한다.
8. **편입 민감도 해석**: Sens는 시장 공통 변화(대조군 손실 변화)를 차감한 편입 관련 **상대적 오차 변화**다. 인과효과로 해석하지 않는다
   (편입은 시가총액 순위로 정해지는 비무작위 선정이고, 평행 추세를 확인하지 않음 — CLAUDE.md 7.2). 모델 간 상대 비교에 쓴다.

이 겹침 규칙은 편입 민감도에만 적용한다. 전체 구간 QLIKE·MSE, DM·MCS, 이벤트 윈도우 평균, 예측 기간 선택 계산은 그대로다.

### 1.2 −60영업일 경계 확인 (CLAUDE.md 4.3, #68)

```bash
python -m src.evaluate.anticipation --data-dir data/dev --out data/eval/anticipation
```

모델·예측을 쓰지 않는다. 2020-01-01 전에 끝나는 이벤트만 쓰며(`--cutoff`, 2020년 이후는 거부), 공지일 기준 상대일 −120 ~ +19의 비정상 로그 회전율
(종목의 공지일 −250 ~ −121 평균 대비, 그날 구성종목 중앙값의 같은 변화를 뺌)을 `daily.csv`·`bins.csv`(10영업일 묶음, 공지일 단위 부트스트랩 95%)로 낸다.
그룹: 정기변경 편입(주), 모든 편입, 편출.

## 3. 아직 없는 것

- (7.4 주 예측 기간 선택은 `horizon_choice.csv`로 추가됨)
- 이벤트 윈도우만 떼어 낸 DM·MCS. 지금은 분할 전체로 검정한다.
- 이전 고정 분할 평가의 `sensitivity.csv`에는 신뢰구간이 없다 (슬라이딩 윈도우 평가에는 편입일 단위 부트스트랩이 있다).
