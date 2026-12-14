"""원종가와 정수 주식 수를 쓰는 개발용 포트폴리오 회계."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal, InvalidOperation

from .core import PortfolioError
from .settlement_audit import settle_integer_shares


def _amount(value: object, label: str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise PortfolioError(f"{label}은 숫자여야 합니다") from exc
    if not amount.is_finite() or amount <= 0:
        raise PortfolioError(f"{label}은 유한한 양수여야 합니다")
    return amount


def _rate(value: object, label: str) -> Decimal:
    try:
        rate = Decimal(str(value))
    except InvalidOperation as exc:
        raise PortfolioError(f"{label}은 숫자여야 합니다") from exc
    if not rate.is_finite() or not 0 <= rate < 1:
        raise PortfolioError(f"{label}은 [0, 1) 범위여야 합니다")
    return rate


@dataclass
class IntegerPortfolio:
    """매매는 정수 주식, 단주 현금은 지급 전까지 사용 불가 채권으로 보유한다."""

    initial_capital_won: int
    cash: Decimal = field(init=False)
    shares: dict[str, int] = field(default_factory=dict)
    last_price: dict[str, Decimal] = field(default_factory=dict)
    receivables: dict[str, Decimal] = field(default_factory=dict)
    previous_nav: Decimal = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.initial_capital_won, bool) or not isinstance(self.initial_capital_won, int) \
                or self.initial_capital_won <= 0:
            raise PortfolioError("초기 원금은 양의 정수 원이어야 합니다")
        self.cash = Decimal(self.initial_capital_won)
        self.previous_nav = self.cash

    def apply_merger_integer(self, old_ticker: str, successor_ticker: str, *,
                             shares_per_old_share: str, successor_listing_close: str) -> dict:
        """신주 상장일 종가 평가 직전에 정수 신주와 단주 현금 채권으로 전환한다."""
        if old_ticker == successor_ticker or self.shares.get(old_ticker, 0) <= 0:
            raise PortfolioError("합병 전 보유 주식 또는 후속 종목이 유효하지 않습니다")
        if old_ticker in self.receivables:
            raise PortfolioError("같은 합병의 단주 현금 채권이 이미 있습니다")
        settlement = settle_integer_shares(
            self.shares[old_ticker], shares_per_old_share, successor_listing_close)
        self.shares.pop(old_ticker)
        self.last_price.pop(old_ticker, None)
        if settlement.successor_shares:
            self.shares[successor_ticker] = self.shares.get(successor_ticker, 0) + settlement.successor_shares
        if settlement.fractional_cash:
            self.receivables[old_ticker] = settlement.fractional_cash
        return {"successor_shares": settlement.successor_shares,
                "fractional_share": settlement.fractional_share,
                "fractional_cash_receivable": settlement.fractional_cash}

    def pay_receivable(self, old_ticker: str) -> Decimal:
        """공식 지급일이 확인된 경우에만 채권을 매매 가능 현금으로 이동한다."""
        if old_ticker not in self.receivables:
            raise PortfolioError(f"단주 현금 채권이 없습니다: {old_ticker}")
        amount = self.receivables.pop(old_ticker)
        self.cash += amount
        return amount

    def close(self, prices: Mapping[str, float | None], *, halted: set[str] | None = None,
              target: Mapping[str, float] | None = None, commission: float = 0.0,
              sell_tax: float = 0.0) -> dict:
        """당일 원종가로 평가하고 정수 주식만 체결한다. 수수료는 반올림 전 이론값."""
        halted = set() if halted is None else set(halted)
        fee_rate = _rate(commission, "commission")
        tax_rate = _rate(sell_tax, "sell_tax")
        current = self.last_price.copy()
        for ticker, raw in prices.items():
            if ticker in halted:
                continue
            if raw is None:
                raise PortfolioError(f"거래 가능한 종목의 가격 결측: {ticker}")
            current[ticker] = _amount(raw, f"{ticker} 원종가")
        for ticker in self.shares:
            if ticker not in current or ticker not in prices and ticker not in halted:
                raise PortfolioError(f"보유 종목의 평가 가격이 없습니다: {ticker}")
        values = {ticker: Decimal(count) * current[ticker] for ticker, count in self.shares.items()}
        gross_nav = self.cash + sum(values.values(), Decimal(0)) + sum(self.receivables.values(), Decimal(0))
        if gross_nav <= 0:
            raise PortfolioError("포트폴리오 가치가 0 이하입니다")
        trades: dict[str, int] = {}
        cost = Decimal(0)
        if target is not None:
            desired = {ticker: Decimal(str(weight)) for ticker, weight in target.items()}
            if any(not weight.is_finite() or weight < 0 for weight in desired.values()) \
                    or abs(sum(desired.values(), Decimal(0)) - 1) > Decimal("1e-8"):
                raise PortfolioError("목표 비중은 음수가 아니고 합계가 1이어야 합니다")
            active = (set(values) | set(desired)) - halted
            if any(ticker not in current for ticker in active if desired.get(ticker, 0) > 0):
                raise PortfolioError("목표 종목의 체결 원종가가 없습니다")
            frozen_value = sum((values.get(ticker, Decimal(0)) for ticker in halted), Decimal(0))
            investable = gross_nav - frozen_value - sum(self.receivables.values(), Decimal(0))
            weight_sum = sum((desired.get(ticker, Decimal(0)) for ticker in active), Decimal(0))
            ideals = {ticker: investable * desired.get(ticker, Decimal(0)) / weight_sum if weight_sum else Decimal(0)
                      for ticker in active}
            for ticker in sorted(active):
                if ticker not in current:
                    continue
                held = self.shares.get(ticker, 0)
                wanted = int((ideals[ticker] / current[ticker]).to_integral_value(rounding=ROUND_FLOOR)) \
                    if ticker in current else 0
                sold = max(0, held - wanted)
                if sold:
                    proceeds = Decimal(sold) * current[ticker]
                    charge = proceeds * (fee_rate + tax_rate)
                    self.cash += proceeds - charge
                    cost += charge
                    self.shares[ticker] = held - sold
                    trades[ticker] = -sold
            for ticker in sorted(active):
                if ticker not in current:
                    continue
                held = self.shares.get(ticker, 0)
                wanted = int((ideals[ticker] / current[ticker]).to_integral_value(rounding=ROUND_FLOOR))
                affordable = int((self.cash / (current[ticker] * (1 + fee_rate))).to_integral_value(
                    rounding=ROUND_FLOOR))
                bought = max(0, min(wanted - held, affordable))
                if bought:
                    purchase = Decimal(bought) * current[ticker]
                    charge = purchase * fee_rate
                    self.cash -= purchase + charge
                    cost += charge
                    self.shares[ticker] = held + bought
                    trades[ticker] = trades.get(ticker, 0) + bought
            self.shares = {ticker: count for ticker, count in self.shares.items() if count > 0}
        self.last_price = current
        nav = self.cash + sum((Decimal(count) * current[ticker] for ticker, count in self.shares.items()), Decimal(0)) \
            + sum(self.receivables.values(), Decimal(0))
        previous = self.previous_nav
        self.previous_nav = nav
        traded_value = sum((abs(count) * current[ticker] for ticker, count in trades.items()), Decimal(0))
        return {"gross_nav": float(gross_nav), "nav": float(nav),
                "gross_return": float(gross_nav / previous - 1), "net_return": float(nav / previous - 1),
                "turnover": float(traded_value / gross_nav), "cost": float(cost), "trades": trades,
                "weights": {**{ticker: float(Decimal(count) * current[ticker] / nav)
                               for ticker, count in self.shares.items()},
                            "cash": float(self.cash / nav),
                            "receivable": float(sum(self.receivables.values(), Decimal(0)) / nav)}}
