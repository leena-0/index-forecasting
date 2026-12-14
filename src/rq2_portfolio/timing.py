"""RQ2의 정보 시점, 종가 체결, 신규 편입 120거래일 규칙.

날짜만으로 ETF PDF의 공개 시각을 추정하지 않는다. 주문을 만들 때
비중의 사용 가능 시각을 명시적으로 제공해야 한다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from .core import Portfolio, PortfolioError, adjusted_weights
from .physical import IntegerPortfolio


@dataclass(frozen=True)
class Order:
    signal_date: pd.Timestamp
    execution_date: pd.Timestamp
    return_start_date: pd.Timestamp
    kind: str


@dataclass(frozen=True)
class Entry:
    ticker: str
    effective_date: pd.Timestamp


@dataclass(frozen=True)
class TargetInput:
    weights: Mapping[str, float]
    available_at: pd.Timestamp
    availability_basis: str = "verified"


@dataclass(frozen=True)
class MergerEvent:
    listing_date: pd.Timestamp
    old_ticker: str
    successor_ticker: str
    shares_per_old_share: float
    old_raw_close: float
    successor_raw_close: float


def merger_events_from_audit(audit: pd.DataFrame) -> list[MergerEvent]:
    """KRX 전후 원종가가 확인된 정산 감사표만 개발용 합병 일정으로 바꾼다."""
    required = {"new_share_listing_date", "ticker", "successor_ticker", "shares_per_old_share",
                "old_last_active_raw_close", "successor_listing_close", "old_close_status",
                "settlement_price_status"}
    if required - set(audit):
        raise PortfolioError(f"합병 감사표 필수 열이 없습니다: {sorted(required - set(audit))}")
    if audit["ticker"].duplicated().any():
        raise PortfolioError("합병 감사표 소멸 종목이 중복됩니다")
    events = []
    for row in audit.itertuples(index=False):
        if row.old_close_status != "old_close_observed" or row.settlement_price_status != "listing_close_observed":
            raise PortfolioError(f"합병 전후 KRX 원종가가 미확인입니다: {row.ticker}")
        events.append(MergerEvent(pd.Timestamp(row.new_share_listing_date), str(row.ticker).zfill(6),
                                  str(row.successor_ticker).zfill(6), float(row.shares_per_old_share),
                                  float(row.old_last_active_raw_close), float(row.successor_listing_close)))
    return sorted(events, key=lambda event: (event.listing_date, event.old_ticker))


def _calendar(dates: Sequence[pd.Timestamp]) -> pd.DatetimeIndex:
    calendar = pd.DatetimeIndex(pd.to_datetime(dates))
    if calendar.has_duplicates or not calendar.is_monotonic_increasing or len(calendar) < 3:
        raise PortfolioError("거래일은 중복 없이 오름차순으로 3일 이상이어야 합니다")
    if calendar.tz is not None:
        raise PortfolioError("거래일은 시간대 없는 한국 거래일 날짜여야 합니다")
    return calendar


def regular_orders(dates: Sequence[pd.Timestamp], horizon: int, first_signal: str | pd.Timestamp) -> list[Order]:
    """t일 종가 신호 → t+1일 종가 체결 → t+2일 수익률 반영."""
    calendar = _calendar(dates)
    if horizon not in (5, 22):
        raise PortfolioError("정기 조정 주기는 h=5 또는 h=22여야 합니다")
    first = pd.Timestamp(first_signal)
    if first not in calendar:
        raise PortfolioError("첫 예측일이 거래일 달력에 없습니다")
    return [Order(calendar[i], calendar[i + 1], calendar[i + 2], "regular")
            for i in range(calendar.get_loc(first), len(calendar) - 2, horizon)]


def entry_order(dates: Sequence[pd.Timestamp], entry: Entry, *, known_date: str | pd.Timestamp) -> Order:
    """편입일 B의 직전일 A 종가에 체결할 후보 주문.

    공지와 예측은 늦어도 A-1 거래일에 알려져 있어야 한다. 기준 비중의
    공개 시각은 run_pair에서 A일 종가보다 빠른지 별도 확인한다.
    """
    calendar = _calendar(dates)
    effective = pd.Timestamp(entry.effective_date)
    if effective not in calendar:
        raise PortfolioError("편입 적용일이 거래일 달력에 없습니다")
    b = calendar.get_loc(effective)
    if b < 2:
        raise PortfolioError("편입 첫날 주문에는 A-1 거래일 예측이 필요합니다")
    known = pd.Timestamp(known_date)
    if known > calendar[b - 2]:
        raise PortfolioError("구성 변경 공지가 A-1 거래일까지 알려지지 않았습니다")
    return Order(calendar[b - 2], calendar[b - 1], calendar[b], "entry")


def combine_orders(regular: Sequence[Order], entries: Sequence[Order]) -> list[Order]:
    """같은 체결일의 첫날 주문은 정기 주문보다 우선하며 한 번만 거래한다."""
    combined = {order.execution_date: order for order in regular}
    for order in entries:
        old = combined.get(order.execution_date)
        if old is not None and old.kind == "entry" and old.signal_date != order.signal_date:
            raise PortfolioError("같은 체결일의 편입 주문 예측일이 다릅니다")
        combined[order.execution_date] = order
    return sorted(combined.values(), key=lambda order: order.execution_date)


def active_entries(dates: Sequence[pd.Timestamp], entries: Sequence[Entry], return_start_date: pd.Timestamp) -> set[str]:
    """편입일을 0일로 세어 0~119거래일에만 축소 대상을 반환한다."""
    calendar = _calendar(dates)
    current = pd.Timestamp(return_start_date)
    if current not in calendar:
        raise PortfolioError("수익률 반영일이 거래일 달력에 없습니다")
    position = calendar.get_loc(current)
    active = set()
    for entry in entries:
        effective = pd.Timestamp(entry.effective_date)
        if effective not in calendar:
            continue
        age = position - calendar.get_loc(effective)
        if 0 <= age < 120:
            active.add(entry.ticker)
    return active


def run_pair(
    dates: Sequence[pd.Timestamp],
    prices_by_date: Mapping[pd.Timestamp, Mapping[str, float | None]],
    orders: Sequence[Order],
    target_by_execution: Mapping[pd.Timestamp, TargetInput],
    volatility_by_signal: Mapping[pd.Timestamp, Mapping[str, float]],
    entries: Sequence[Entry],
    *,
    halted_by_date: Mapping[pd.Timestamp, set[str]] | None = None,
    merger_events: Sequence[MergerEvent] = (),
    initial_capital_won: int | None = None,
    fractional_payment_dates: Mapping[pd.Timestamp, Sequence[str]] | None = None,
    price_basis: Literal["adjusted", "raw"] = "adjusted",
    allow_assumed_pdf_availability: bool = False,
    commission: float = 0.0,
    sell_tax: float = 0.0,
    sell_tax_by_year: Mapping[int, float] | None = None,
) -> pd.DataFrame:
    """동일한 체결일·가격·비용으로 미조정/비중 조정 전략을 함께 실행한다.

    확정된 비중과 시각을 외부에서 받는다. ETF PDF 공개 시각이 미확인인
    실제 자료에는 이 함수를 적용하지 않는다. 정수 주식 모드는 원종가와
    원 단위 초기 원금을 명시적으로 요구한다.
    """
    calendar = _calendar(dates)
    if (initial_capital_won is None and price_basis != "adjusted") or (
        initial_capital_won is not None and price_basis != "raw"
    ):
        raise PortfolioError("합성 회계에는 adjusted, 정수 주식 회계에는 raw 가격이 필요합니다")
    positions = {date: i for i, date in enumerate(calendar)}
    by_execution = {order.execution_date: order for order in orders}
    if len(by_execution) != len(orders):
        raise PortfolioError("같은 거래일에 중복 주문이 있습니다")
    if initial_capital_won is None:
        baseline, adjusted = Portfolio(), Portfolio()
    else:
        baseline, adjusted = IntegerPortfolio(initial_capital_won), IntegerPortfolio(initial_capital_won)
    mergers_by_date: dict[pd.Timestamp, list[MergerEvent]] = {}
    for event in merger_events:
        if event.listing_date not in positions:
            raise PortfolioError(f"합병 신주 상장일이 거래일 달력에 없습니다: {event.listing_date.date()}")
        mergers_by_date.setdefault(event.listing_date, []).append(event)
    rows = []
    for date in calendar:
        order = by_execution.get(date)
        target = None
        treatment = None
        if order is not None:
            i = positions[date]
            if i < 1 or i + 1 >= len(calendar) or order.return_start_date != calendar[i + 1]:
                raise PortfolioError("주문일과 수익률 반영일의 거래일 순서가 맞지 않습니다")
            if order.signal_date >= date:
                raise PortfolioError("체결일 이후 예측을 사용할 수 없습니다")
            item = target_by_execution.get(date)
            if item is None:
                raise PortfolioError(f"체결일 기준 비중이 없습니다: {date.date()}")
            if item.availability_basis != "verified" and not allow_assumed_pdf_availability:
                raise PortfolioError("PDF 공개 시각이 미확인인 비중은 개발용 가정으로만 실행할 수 있습니다")
            available = pd.Timestamp(item.available_at)
            if available.tzinfo is None:
                raise PortfolioError("기준 비중의 사용 가능 시각에 시간대가 없습니다")
            cutoff = date.tz_localize("Asia/Seoul") + pd.Timedelta(hours=15, minutes=30)
            if available.tz_convert("Asia/Seoul") >= cutoff:
                raise PortfolioError("체결일 종가 전에 공개되지 않은 기준 비중입니다")
            if order.signal_date not in volatility_by_signal:
                raise PortfolioError(f"예측일 자료가 없습니다: {order.signal_date.date()}")
            target = item.weights
            new = active_entries(calendar, entries, order.return_start_date) & set(target)
            treatment = adjusted_weights(target, new, volatility_by_signal[order.signal_date])
        prices = prices_by_date[date]
        halted = set() if halted_by_date is None else set(halted_by_date.get(date, set()))
        halted.update(event.old_ticker for event in mergers_by_date.get(date, []))
        applied = 0
        for event in mergers_by_date.get(date, []):
            successor_adjusted_close = prices.get(event.successor_ticker)
            for portfolio in (baseline, adjusted):
                if isinstance(portfolio, IntegerPortfolio):
                    if event.old_ticker not in portfolio.shares:
                        continue
                    if successor_adjusted_close is None or abs(float(successor_adjusted_close) -
                                                                 event.successor_raw_close) > 1e-8:
                        raise PortfolioError("정수 주식 회계에는 신주 상장일 KRX 원종가가 필요합니다")
                    portfolio.apply_merger_integer(
                        event.old_ticker, event.successor_ticker,
                        shares_per_old_share=str(event.shares_per_old_share),
                        successor_listing_close=str(event.successor_raw_close))
                else:
                    if event.old_ticker not in portfolio.units:
                        continue
                    if successor_adjusted_close is None:
                        raise PortfolioError(f"합병 신주 상장일 가격이 없습니다: {event.successor_ticker}")
                    portfolio.apply_merger_continuous(
                        event.old_ticker, event.successor_ticker,
                        shares_per_old_share=event.shares_per_old_share,
                        old_raw_close=event.old_raw_close,
                        successor_raw_close=event.successor_raw_close,
                        successor_adjusted_close=successor_adjusted_close,
                    )
                applied += 1
        if fractional_payment_dates is not None and date in fractional_payment_dates:
            if initial_capital_won is None:
                raise PortfolioError("단주 현금 지급일은 정수 주식 회계에서만 사용합니다")
            for old_ticker in fractional_payment_dates[date]:
                for portfolio in (baseline, adjusted):
                    if old_ticker in portfolio.receivables:
                        portfolio.pay_receivable(old_ticker)
        daily_sell_tax = sell_tax if sell_tax_by_year is None else sell_tax_by_year.get(
            date.year, 0.0 if order is None else None)
        if daily_sell_tax is None:
            raise PortfolioError(f"{date.year}년 매도세율이 없습니다")
        base_result = baseline.close(prices, halted=halted, target=target,
                                     commission=commission, sell_tax=daily_sell_tax)
        adjusted_result = adjusted.close(prices, halted=halted, target=treatment,
                                         commission=commission, sell_tax=daily_sell_tax)
        rows.append({"date": date, "order_kind": order.kind if order else "",
                     "merger_conversions_applied": applied,
                     "pdf_availability_basis": "" if order is None else item.availability_basis,
                     "signal_date": order.signal_date if order else pd.NaT,
                     "return_start_date": order.return_start_date if order else pd.NaT,
                     "baseline_nav": base_result["nav"], "adjusted_nav": adjusted_result["nav"],
                     "baseline_return": base_result["net_return"],
                     "adjusted_return": adjusted_result["net_return"],
                     "baseline_cost": base_result["cost"], "adjusted_cost": adjusted_result["cost"],
                     "baseline_turnover": base_result["turnover"],
                     "adjusted_turnover": adjusted_result["turnover"],
                     # ½ Σ_i |w_A,i − w_미조정,i| (종가 평가 비중, 현금 포함)
                     "weight_gap": 0.5 * sum(
                         abs(adjusted_result["weights"].get(t, 0.0) - base_result["weights"].get(t, 0.0))
                         for t in set(adjusted_result["weights"]) | set(base_result["weights"]))})
    return pd.DataFrame(rows)
