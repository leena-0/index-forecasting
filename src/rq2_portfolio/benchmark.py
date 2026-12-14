"""추적오차의 참조 시계열: 지연 없는 ETF PDF 대용치 (RQ2_DESIGN 2절).

t일 수익률에 t일자 `weight_before_return`(전날 종가 뒤 보유, 구성종목으로 한정해
합 1로 재정규화)을 적용한다. 매일 t−1일 종가에 그 비중으로 맞추는 비용 없는
포트폴리오로 계산하므로 거래정지 종목은 수량을 동결하고, 확인된 합병은 두 전략과
같은 합성 수량 전환을 쓴다. 당시 실행 가능한 전략이라고 주장하지 않는다.

    r_bench,t = NAV_t / NAV_{t−1} − 1,  NAV는 t−1 종가에 w_t(before_return)로 맞춘 보유의 t 종가 평가
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from .core import Portfolio, PortfolioError
from .timing import MergerEvent, _calendar


def run_benchmark(
    dates: Sequence[pd.Timestamp],
    prices_by_date: Mapping[pd.Timestamp, Mapping[str, float | None]],
    weights_for_return_date: Mapping[pd.Timestamp, Mapping[str, float]],
    *,
    start_return_date: pd.Timestamp,
    halted_by_date: Mapping[pd.Timestamp, set[str]] | None = None,
    merger_events: Sequence[MergerEvent] = (),
) -> pd.DataFrame:
    """`start_return_date`부터 지연 없는 대용치의 일별 수익률을 만든다.

    `weights_for_return_date[t]`는 t일 수익률을 내는 비중(합 1)이다. 그 비중으로
    t−1일 종가에 비용 없이 맞춘다. 거래 가능한 목표 종목의 가격이 없으면 오류다.
    """
    calendar = _calendar(dates)
    start = pd.Timestamp(start_return_date)
    if start not in calendar or calendar.get_loc(start) < 1:
        raise PortfolioError("기준 시계열 시작일 전날이 거래일 달력에 있어야 합니다")
    mergers: dict[pd.Timestamp, list[MergerEvent]] = {}
    for event in merger_events:
        mergers.setdefault(event.listing_date, []).append(event)
    portfolio = Portfolio()
    rows = []
    first = calendar.get_loc(start) - 1
    for i in range(first, len(calendar)):
        date = calendar[i]
        prices = prices_by_date[date]
        halted = set() if halted_by_date is None else set(halted_by_date.get(date, set()))
        halted.update(event.old_ticker for event in mergers.get(date, []))
        for event in mergers.get(date, []):
            if event.old_ticker not in portfolio.units:
                continue
            successor = prices.get(event.successor_ticker)
            if successor is None:
                raise PortfolioError(f"합병 신주 상장일 가격이 없습니다: {event.successor_ticker}")
            portfolio.apply_merger_continuous(
                event.old_ticker, event.successor_ticker,
                shares_per_old_share=event.shares_per_old_share,
                old_raw_close=event.old_raw_close,
                successor_raw_close=event.successor_raw_close,
                successor_adjusted_close=successor)
        target = None
        if i + 1 < len(calendar):
            target = weights_for_return_date.get(calendar[i + 1])
            if target is None:
                raise PortfolioError(f"기준 시계열 비중이 없습니다: {calendar[i + 1].date()}")
            target = {t: w for t, w in target.items() if w > 0 and (t in halted or prices.get(t) is not None)}
            total = sum(target.values())
            if total <= 0:
                raise PortfolioError(f"기준 시계열 비중이 비었습니다: {calendar[i + 1].date()}")
            target = {t: w / total for t, w in target.items()}
        result = portfolio.close(prices, halted=halted, target=target)
        if i > first:
            rows.append({"date": date, "benchmark_return": result["net_return"],
                         "benchmark_nav": result["nav"]})
    return pd.DataFrame(rows)
