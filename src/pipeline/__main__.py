"""파이프라인 준비 단계: 데이터 → 타깃 → 분할·경계 공백 → 이벤트 구간.

    python -m src.pipeline prepare [--config configs/pipeline.yaml]

결과(out_dir, git 제외):
  targets_h{h}.parquet   ticker, origin_date, horizon, yz_var, split, embargo
  features.parquet       ticker, date, 모델 입력 특성 (features.py, 불러오기는 features.load_panel)
  event_phases.parquet   이벤트 × 구간 (complete, reason, split, crosses_split, baseline_overlaps_prev, baseline_overlaps_any_prev)
  members.parquet        date, ticker — 그날의 구성종목 (평가의 대조군, src.evaluate)
  event_features.parquet ticker, date, 이벤트 단위 변수 (event_features.py, load_panel(event_features=True))
  meta.json              data_source, as_of, config, git commit, 패키지 버전, 건수 요약
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from src.events import load_announcements, reconcile_events

from . import legacy, openapi
from .event_features import build_event_features
from .features import build_features
from .target import forward_yz
from .windows import assign_splits, event_phases, summarize

REPO = Path(__file__).resolve().parents[2]


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def hold_reasons(data_source, announce_sources, n_dropped, final=False):
    """최종 결과에 반영하지 않는 이유(hold)와, 보고할 때 함께 밝힐 한계(limitations)를 돌려준다.
    hold가 비어 있어야 reportable이다 (이슈 #66).

    announce_sources: 공지일 파일의 source_type 값 집합 (공지일 파일이 없으면 None)
    n_dropped: 공지일이 없어 뺀 이벤트 수 (events_missing: drop, 2026-12-07 확정 #62 → 한계로 보고)
    final: configs/pipeline.yaml의 final. 팀원이 승인한 PR로만 켠다 (CLAUDE.md 4.1)
    """
    hold, limitations = [], []
    if not final:
        hold.append("팀 확인 전 (configs/pipeline.yaml final: false, CLAUDE.md 4.1)")
    if data_source == "dev_legacy":
        hold.append("구성종목·이벤트가 legacy(개발용) 데이터")
    if announce_sources is None:
        hold.append("공지일이 임시값(편입일)")
        if data_source == "openapi":  # 이벤트 유형은 공지 목록에서 오는데 그 출처를 알 수 없음
            hold.append("공지 목록 출처의 이용 조건·원문 대조 미확인 (CLAUDE.md 2.4)")
    elif "crawled" in announce_sources:
        hold.append("공지 목록 출처의 이용 조건·원문 대조 미확인 (CLAUDE.md 2.4)")
    if n_dropped:
        limitations.append(f"공지일이 없어 뺀 이벤트 {n_dropped}건 (events_missing: drop, CLAUDE.md 2.4)")
    if data_source == "dev_legacy":
        hold.append("가격도 legacy(네이버 수정주가)")
    if data_source == "openapi":
        limitations.append("두 사람이 각자 받은 Open API 데이터의 MANIFEST 해시를 대조하지 않음 (CLAUDE.md 9.3)")
    return hold, limitations


def apply_missing_policy(reconciled, policy):
    """공지일 결합 결과에서 공지가 없는 이벤트 처리 (configs/pipeline.yaml의 events_missing).
    error = 일대일 대응이 아니면 중단, drop = 공지 누락 이벤트를 빼고 계속.
    구성종목 변화가 없는 공지(unexpected)는 어느 쪽이든 중단한다.
    돌려주는 것: (공지일을 붙인 이벤트, 뺀 이벤트)"""
    if policy not in ("error", "drop"):
        raise ValueError(f"events_missing은 error 또는 drop이어야 합니다: {policy}")
    if policy == "drop" and reconciled.unexpected.empty:
        return reconciled.events, reconciled.missing
    reconciled.require_complete()
    return reconciled.events, reconciled.missing


def prepare(cfg):
    legacy_dir = cfg.get("legacy_dir") or os.environ.get("LEGACY_DATA_DIR")
    counts = {}
    if cfg["data_source"] == "dev_legacy":
        if not legacy_dir:
            sys.exit("configs/pipeline.yaml의 legacy_dir 또는 환경변수 LEGACY_DATA_DIR를 설정하세요.")
        data = legacy.load(legacy_dir, cfg["as_of"], cfg["placeholder_announce"])
    elif cfg["data_source"] == "openapi":
        ca = cfg["corporate_action"]
        data = openapi.load(REPO / cfg["openapi_dir"], cfg["constituents"], cfg["as_of"], ca["gap_limit"],
                            ca["shares_ratio"], legacy_dir, REPO)
        universe = set(data["members"]["ticker"])
        data["prices"] = data["prices"][data["prices"]["ticker"].isin(universe)].reset_index(drop=True)
        ee = data["early_end"]
        op = data["prices"]
        previous_close = op.groupby("ticker", sort=False)["close"].shift(1)
        previous_close_valid = (op[["open", "close"]].notna().all(axis=1)
                                & (op[["open", "close"]] > 0).all(axis=1)
                                & previous_close.notna() & (previous_close > 0)
                                & ~op["corp_action"])
        counts["corp_action_days"] = int(op["corp_action"].sum())
        counts["previous_close_method_excluded_rows"] = int((~previous_close_valid).sum())
        counts["base_price_excluded_rows"] = int((~op["base_price_valid"]).sum())
        counts["base_price_formula_invalid_rows"] = int((~op["base_price_formula_valid"]).sum())
        counts["base_price_after_halt_rows"] = int(op["base_price_after_halt"].sum())
        counts["share_lag_rows"] = int((op["share_lag"] > 0).sum())
        counts["share_lag_tickers"] = int(op.loc[op["share_lag"] > 0, "ticker"].nunique())
        counts["base_price_recovered_corp_action_rows"] = int(
            (op["corp_action"] & op["base_price_valid"]).sum())
        counts["early_end"] = ee["kind"].value_counts().to_dict()
        counts["moved_tickers"] = ee.loc[ee["kind"] == "moved", "ticker"].tolist()
        counts["event_types"] = data["events"]["event_type"].value_counts().to_dict()
        print(f"[openapi] 구성종목·이벤트는 공식 스냅샷({data['members_until'].date()}까지, 유형 "
              f"{counts['event_types']}), "
              f"기존 전일 종가 방식 제외 {counts['previous_close_method_excluded_rows']}행 "
              f"(기업행사 규칙 {counts['corp_action_days']}일) / 기준가 방식 제외 "
              f"{counts['base_price_excluded_rows']}행 (검증식 불일치·계산 불가 "
              f"{counts['base_price_formula_invalid_rows']}행, 거래정지 직후 "
              f"{counts['base_price_after_halt_rows']}행, 기존 규칙 중 기준가로 복원 "
              f"{counts['base_price_recovered_corp_action_rows']}행), "
              f"주식수 시차 보정 {counts['share_lag_rows']}행·{counts['share_lag_tickers']}종목, "
              f"코스닥 데이터가 일찍 끝나는 종목 {counts['early_end']} (moved = 유가증권 이전 상장 추정, "
              f"unknown = legacy_dir이 없어 구분 안 함)")
    else:
        raise ValueError(f"지원하지 않는 data_source: {cfg['data_source']}")
    cal, prices, events = data["calendar"], data["prices"], data["events"]
    events_path = cfg.get("events_path")
    announce_sources = None
    if events_path:
        path = Path(events_path)
        if not path.is_absolute():
            path = REPO / path
        announcements = load_announcements(path, cfg["as_of"])
        reconciled = reconcile_events(events, announcements)
        events, dropped = apply_missing_policy(reconciled, cfg.get("events_missing", "error"))
        data["events"] = events
        counts["announcements"] = len(announcements)
        counts["events_dropped_no_announcement"] = len(dropped)
        announce_sources = set(announcements["source_type"])
        counts["announce_source_type"] = sorted(announce_sources)
        print(f"[events] 실제 공지일 {len(events)}건 결합: {path} (source_type {sorted(announce_sources)})")
        if len(dropped):
            by_date = dropped.groupby(["effective_date", "event_type"]).size().to_dict()
            print(f"[events] 공지일이 없어 뺀 이벤트 {len(dropped)}건 (events_missing: drop): {by_date}")

    bad = legacy.check_events(events, data["members"], cal)
    print(f"거래일 {len(cal)} ({cal[0].date()} ~ {cal[-1].date()}), 종목 {prices['ticker'].nunique()}, "
          f"이벤트 {len(events)} (구성종목 변화와 안 맞음 {len(bad)})")

    out_dir = REPO / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    counts.update({"events": len(events), "events_mismatch": len(bad)})
    for h in cfg["horizons"]:
        t = assign_splits(forward_yz(prices, cal, h, cfg["yang_zhang"]["demean"]), cal, cfg["split"])
        usable = t["yz_var"].notna() & ~t["embargo"]
        c = {"rows": len(t), "yz_nan": int(t["yz_var"].isna().sum()), "embargo": int(t["embargo"].sum()),
             "nonpositive": int((t["yz_var"] <= 0).sum()),
             "usable_by_split": t[usable].groupby("split").size().to_dict()}
        counts[f"h{h}"] = c
        print(f"h={h}: 행 {c['rows']}, 타깃 결측 {c['yz_nan']}, 경계 공백 {c['embargo']}, "
              f"0 이하 {c['nonpositive']}, 사용 가능 {c['usable_by_split']}")
        t.to_parquet(out_dir / f"targets_h{h}.parquet", index=False)

    feats = build_features(prices, cal, data["members"], cfg["yang_zhang"]["demean"])
    feats.to_parquet(out_dir / "features.parquet", index=False)
    counts["features_nan"] = feats.drop(columns=["ticker", "date"]).isna().sum().to_dict()
    print(f"특성 {len(feats)}행, 결측 {counts['features_nan']}")

    ef = build_event_features(feats[["ticker", "date"]], events, cal, cfg.get("event_known_from"))
    ef.to_parquet(out_dir / "event_features.parquet", index=False)
    counts["event_feature_rows"] = int(ef["event_active"].sum())
    print(f"이벤트 변수가 있는 행 {counts['event_feature_rows']} / {len(ef)}")

    ph = event_phases(events, cal, prices, cfg["event_phases"], cfg["split"])
    ph.to_parquet(out_dir / "event_phases.parquet", index=False)
    data["members"].to_parquet(out_dir / "members.parquet", index=False)
    s = summarize(ph)
    print("\n이벤트 구간 (split, phase, 제외 이유, 건수; 이유가 빈칸이면 사용 가능):")
    print(s.to_string(index=False))
    ev_split = ph.drop_duplicates("event_id")
    counts["events_by_split"] = ev_split.groupby("split").size().to_dict()
    counts["events_crossing_split"] = ev_split[ev_split["crosses_split"]].groupby("split").size().to_dict()
    counts["baseline_overlaps_prev"] = int(ev_split["baseline_overlaps_prev"].sum())
    counts["baseline_overlaps_any_prev"] = int(ev_split["baseline_overlaps_any_prev"].sum())
    if "moved_tickers" in counts:  # 이전 상장 종목: 코스닥 데이터가 끝난 뒤 구간은 "종목 데이터 기간 밖"으로 제외됨
        mv = ph[ph["ticker"].isin(counts["moved_tickers"])]
        out_mv = mv[mv["reason"] == "종목 데이터 기간 밖"]
        counts["moved_excluded_phases"] = out_mv.groupby(["direction", "phase"]).size().rename("n")             .reset_index().to_dict("records")
        print(f"이전 상장 추정 {len(counts['moved_tickers'])}종목의 이벤트 {mv['event_id'].nunique()}건 중 "
              f"코스닥 데이터 밖이라 제외된 구간 {len(out_mv)}개: {counts['moved_excluded_phases']}")
    print(f"\n분할별 이벤트 {counts['events_by_split']}, 그중 윈도우가 경계를 넘어 제외 "
          f"{counts['events_crossing_split']}, 기준 구간과 이전 충격·사후 구간 겹침 "
          f"(같은 종목 {counts['baseline_overlaps_prev']}, 다른 종목 포함 {counts['baseline_overlaps_any_prev']})")

    # 최종 결과에 반영하지 않는 이유 (meta.json의 hold_reasons)와 보고할 때 밝힐 한계 (limitations)
    hold, limitations = hold_reasons(cfg["data_source"], announce_sources,
                                     counts.get("events_dropped_no_announcement", 0), bool(cfg.get("final", False)))
    print(f"\n[보류] 최종 결과에 반영하지 않음: {', '.join(hold) or '없음'}")
    if limitations:
        print(f"[한계] {', '.join(limitations)}")
    meta = {"data_source": cfg["data_source"], "as_of": cfg["as_of"], "created_at": dt.datetime.now()
            .astimezone().isoformat(timespec="seconds"), "git_commit": git_commit(), "config": cfg,
            "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__},
            "counts": counts,
            "members_source": "official_snapshots" if cfg["data_source"] == "openapi" else "legacy",
            "announce_source": "events_file" if events_path else "placeholder",
            "reportable": not hold, "hold_reasons": hold, "limitations": limitations,
            "note": "보고 가능 — limitations를 함께 밝힌다" if not hold else "개발용 — 결과 수치로 보고하지 않는다"}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                       encoding="utf-8")
    print(f"\n저장: {out_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.pipeline")
    ap.add_argument("command", choices=["prepare"])
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    args = ap.parse_args(argv)
    load_dotenv(REPO / ".env", override=False)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    prepare(cfg)


if __name__ == "__main__":
    main()
