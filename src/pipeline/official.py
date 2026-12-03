"""공식 KOSDAQ150 구성종목 스냅샷 → 일별 구성종목과 편입·편출 이벤트 (data_source = openapi, CLAUDE.md 2.2).

입력 (configs/pipeline.yaml의 constituents)
  snapshot_dir        KRX 화면에서 손으로 내려받은 구성종목 파일 kosdaq150_YYYY-MM-DD.xlsx
                      (변경 적용일과 그 전 거래일. 읽기·검사는 src.constituent_validation.load_snapshots)
  notices_path        KRX 지수 공지 목록 (src/events/notices.py 형식) — 이벤트 유형에만 쓴다
  special_inclusions  특례편입 목록 [{ticker, effective_date, source}]. 공지 목록에는 종목이 없어 따로 적는다

규칙
- 날짜순으로 이웃한 두 스냅샷 a, b가 연속 거래일이면 b일에 변화를 적용한다 (a에만 있으면 편출, b에만 있으면 편입).
- 연속 거래일이 아닌 두 스냅샷은 종목 집합이 같아야 한다. 다르면 변경일을 알 수 없으므로 중단한다.
- 스냅샷 사이 거래일의 구성종목은 앞 스냅샷과 같다고 본다. 마지막 스냅샷 이후 날짜는 만들지 않는다.
- 이벤트 유형: 같은 적용일의 반영된 공지(load_notices의 applied) 변경유형이 정기변경이면 정기변경,
  수시변경·특별변경이면 수시변경. 한 적용일에 둘이 섞이면 중단한다.
  반영된 공지가 없는 적용일(공지 누락·적용일이 빈 조건부 공지)은 수시변경으로 둔다 — 공지일 결합에서 빠진다.
  special_inclusions의 편입은 특례편입으로 바꾼다.
- 공지일은 여기서 붙이지 않는다 (announce_date = effective_date, announce_source = placeholder).
  events_path의 공지일 CSV가 덮어쓴다 (src.events.reconcile_events).

돌려주는 것: members DataFrame[date, ticker], events (legacy.load와 같은 열), members_until
"""
from pathlib import Path

import pandas as pd

from src.constituent_validation import load_snapshots
from src.events.notices import load_notices

TYPE_FROM_NOTICE = {"정기변경": "정기변경", "수시변경": "수시변경", "특별변경": "수시변경"}
NO_NOTICE_TYPE = "수시변경"
EVENT_COLUMNS = ["event_id", "ticker", "event_type", "direction", "announce_date", "effective_date",
                 "announce_source"]


def event_types(notices):
    """반영된 공지의 적용일 → 이벤트 유형."""
    applied = notices[notices["applied"]]
    unknown = set(applied["notice_type"]) - set(TYPE_FROM_NOTICE)
    if unknown:
        raise ValueError(f"알 수 없는 공지 변경유형: {sorted(unknown)}")
    types = applied.assign(t=applied["notice_type"].map(TYPE_FROM_NOTICE)).groupby("effective_date")["t"].unique()
    mixed = types[types.map(len) > 1]
    if len(mixed):
        raise ValueError(f"한 적용일에 정기·수시 공지가 섞였습니다: {[str(d.date()) for d in mixed.index]}")
    return types.map(lambda s: s[0]).to_dict()


def build_history(snapshots, calendar, types, special_inclusions, as_of):
    """snapshots: {날짜: 종목코드 모음}, calendar: 거래일, types: {적용일: 유형}, special_inclusions: [{ticker, effective_date}]."""
    calendar = pd.DatetimeIndex(calendar).sort_values()
    as_of = pd.Timestamp(as_of)
    dates = sorted(snapshots)
    off = [str(d.date()) for d in dates if d not in calendar]
    if off:
        raise ValueError(f"거래일이 아닌 스냅샷 날짜: {off}")
    pos = {d: i for i, d in enumerate(calendar)}

    changes, rows = {}, []
    for a, b in zip(dates, dates[1:]):
        before, after = set(snapshots[a]), set(snapshots[b])
        if pos[b] == pos[a] + 1:
            changes[b] = after
            rows += [(t, "편출", b) for t in sorted(before - after)] + [(t, "편입", b) for t in sorted(after - before)]
        elif before != after:
            raise ValueError(f"{a.date()}와 {b.date()} 사이에 구성종목이 바뀌었지만 변경일을 알 수 없습니다 "
                             "(연속 거래일 스냅샷 필요).")

    members_until = min(as_of, dates[-1])
    days = calendar[(calendar >= dates[0]) & (calendar <= members_until)]
    state, members = set(snapshots[dates[0]]), []
    for d in days:
        state = changes.get(d, state)
        members += [(d, t) for t in sorted(state)]
    members = pd.DataFrame(members, columns=["date", "ticker"])

    events = pd.DataFrame(rows, columns=["ticker", "direction", "effective_date"])
    events["event_type"] = events["effective_date"].map(types).fillna(NO_NOTICE_TYPE)
    special = {(s["ticker"], pd.Timestamp(s["effective_date"])) for s in special_inclusions or []}
    hit = events.set_index(["ticker", "effective_date"]).index.isin(list(special)) & (events["direction"] == "편입")
    missing = special - set(zip(events.loc[hit, "ticker"], events.loc[hit, "effective_date"]))
    if missing:
        raise ValueError(f"스냅샷 변화에 없는 특례편입: {sorted((t, str(d.date())) for t, d in missing)}")
    events.loc[hit, "event_type"] = "특례편입"
    events = events[events["effective_date"] <= as_of].sort_values(["effective_date", "ticker"], ignore_index=True)
    events["announce_date"] = events["effective_date"]  # 임시 공지일. events_path가 덮어쓴다
    events["announce_source"] = "placeholder"
    events.insert(0, "event_id", range(len(events)))
    return {"members": members, "events": events[EVENT_COLUMNS], "members_until": members_until}


def load(constituents_cfg, calendar, as_of, repo=Path(".")):
    """configs/pipeline.yaml의 constituents 설정으로 build_history를 실행한다. 경로는 repo 기준."""
    path = lambda p: Path(p) if Path(p).is_absolute() else Path(repo) / p
    snapshots, _ = load_snapshots(path(constituents_cfg["snapshot_dir"]))
    types = event_types(load_notices(path(constituents_cfg["notices_path"])))
    return build_history(snapshots, calendar, types, constituents_cfg.get("special_inclusions"), as_of)
