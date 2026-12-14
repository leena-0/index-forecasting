"""두 전략이 공유하는 종가 평가·체결 회계.

가격은 분할 전후가 비교 가능한 수정종가 단위다. 따라서 보유 수량도 그
단위의 합성 수량이며 분할 배율을 다시 곱하지 않는다. 합병/종료 정산은
검증된 별도 사건 원장이 필요하므로 이 모듈에서 임의 처리하지 않는다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite


class PortfolioError(ValueError):
    """평가·거래 입력이 불완전하거나 일관되지 않음."""


def _valid_positive(value: float, label: str) -> float:
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise PortfolioError(f"{label}은 유한한 양수여야 합니다: {value}")
    return value


def adjusted_weights(
    base: Mapping[str, float], new_tickers: set[str], predicted_vol: Mapping[str, float]
) -> dict[str, float]:
    """신규 편입 종목만 기존 종목 예측 변동성 중앙값과 비교해 축소한다.

    신규 종목의 예측이 없으면 계수 1을 적용한다. 기존 종목의 중앙값을
    계산할 수 없으면 조정을 수행하지 않고 입력 누락으로 중단한다.
    """
    from statistics import median

    if not base:
        raise PortfolioError("기준 비중이 비어 있습니다")
    if set(new_tickers) - set(base):
        raise PortfolioError("기준 비중에 없는 신규 종목이 있습니다")
    weights = {ticker: float(w) for ticker, w in base.items()}
    if any(not isfinite(w) or w < 0 for w in weights.values()) or abs(sum(weights.values()) - 1) > 1e-8:
        raise PortfolioError("기준 비중은 음수가 아니고 합계가 1이어야 합니다")
    if not new_tickers:
        return weights
    existing = set(weights) - new_tickers
    vols = [_valid_positive(predicted_vol[t], f"{t} 예측 변동성") for t in existing if t in predicted_vol]
    if not vols:
        raise PortfolioError("기존 구성종목의 예측 변동성이 없어 중앙값을 계산할 수 없습니다")
    benchmark = median(vols)
    for ticker in new_tickers:
        if ticker in predicted_vol:
            weights[ticker] *= min(1.0, benchmark / _valid_positive(predicted_vol[ticker], f"{ticker} 예측 변동성"))
    total = sum(weights.values())
    return {ticker: w / total for ticker, w in weights.items()}


@dataclass
class Portfolio:
    """수정종가 합성 수량과 현금을 보유하며 종가에만 리밸런싱한다."""

    cash: float = 1.0
    units: dict[str, float] = field(default_factory=dict)
    last_price: dict[str, float] = field(default_factory=dict)
    previous_nav: float = 1.0

    def apply_merger_continuous(
        self,
        old_ticker: str,
        successor_ticker: str,
        *,
        shares_per_old_share: float,
        old_raw_close: float,
        successor_raw_close: float,
        successor_adjusted_close: float,
    ) -> dict:
        """합성 소수 수량의 합병 전환을 신주 상장일 종가 평가 직전에 적용한다.

        소멸 종목의 마지막 수정종가 평가액을 원종가 기준 소수 주식 수로
        해석한다. 교환비율을 적용한 신주 권리를 후속 종목 수정종가 단위로
        바꾼다. 정수 주식 반올림과 단주 현금은 적용하지 않는다.
        """
        if old_ticker == successor_ticker:
            raise PortfolioError("합병 전후 종목코드가 같습니다")
        if old_ticker not in self.units or old_ticker not in self.last_price:
            raise PortfolioError(f"합병 전 보유 종목과 마지막 가격이 없습니다: {old_ticker}")
        ratio = _valid_positive(shares_per_old_share, "합병 교환비율")
        old_raw = _valid_positive(old_raw_close, "소멸 종목 마지막 원종가")
        successor_raw = _valid_positive(successor_raw_close, "신주 상장일 원종가")
        successor_adjusted = _valid_positive(successor_adjusted_close, "신주 상장일 수정종가")
        old_value = self.units[old_ticker] * self.last_price[old_ticker]
        if not isfinite(old_value) or old_value <= 0:
            raise PortfolioError("합병 전 보유 가치가 유효하지 않습니다")
        old_notional_shares = old_value / old_raw
        new_notional_shares = old_notional_shares * ratio
        new_adjusted_units = new_notional_shares * successor_raw / successor_adjusted
        if not isfinite(new_adjusted_units) or new_adjusted_units <= 0:
            raise PortfolioError("합병 후 합성 수량이 유효하지 않습니다")
        self.units.pop(old_ticker)
        self.last_price.pop(old_ticker)
        self.units[successor_ticker] = self.units.get(successor_ticker, 0.0) + new_adjusted_units
        return {"old_value_at_last_close": old_value,
                "successor_value_at_listing_close": new_notional_shares * successor_raw,
                "continuous_entitlement_return": new_notional_shares * successor_raw / old_value - 1,
                "successor_adjusted_units_added": new_adjusted_units}

    def close(
        self,
        prices: Mapping[str, float | None],
        *,
        halted: set[str] | None = None,
        target: Mapping[str, float] | None = None,
        commission: float = 0.0,
        sell_tax: float = 0.0,
    ) -> dict:
        """당일 종가 평가 후 선택적으로 체결한다. 반환 수익률은 전일 종가 대비다.

        `halted` 종목은 마지막 유효 가격으로 평가하고 수량을 동결한다.
        그 외 보유 종목의 가격 결측은 오류다. 비용은 거래대금에 비례한다.
        """
        halted = set() if halted is None else set(halted)
        for label, rate in (("commission", commission), ("sell_tax", sell_tax)):
            if not isfinite(rate) or rate < 0 or rate >= 1:
                raise PortfolioError(f"{label}은 [0, 1) 범위여야 합니다")
        current = dict(self.last_price)
        for ticker, raw in prices.items():
            if ticker in halted:
                continue  # 공급자가 직전 종가를 채워도 거래정지 중에는 새 가격으로 보지 않는다.
            if raw is None:
                raise PortfolioError(f"거래 가능한 종목의 가격 결측: {ticker}")
            current[ticker] = _valid_positive(raw, f"{ticker} 가격")
        missing = set(self.units) - set(current)
        if missing:
            raise PortfolioError(f"보유 종목의 평가 가격이 없습니다: {sorted(missing)}")
        for ticker in self.units:
            if ticker not in prices and ticker not in halted:
                raise PortfolioError(f"보유 종목의 당일 가격 행이 없습니다: {ticker}")
        values = {ticker: units * current[ticker] for ticker, units in self.units.items()}
        gross_nav = self.cash + sum(values.values())
        if gross_nav <= 0:
            raise PortfolioError("포트폴리오 가치가 0 이하입니다")
        gross_return = gross_nav / self.previous_nav - 1
        trades: dict[str, float] = {}
        cost = 0.0
        if target is not None:
            desired = {ticker: float(w) for ticker, w in target.items()}
            if any(not isfinite(w) or w < 0 for w in desired.values()) or abs(sum(desired.values()) - 1) > 1e-8:
                raise PortfolioError("목표 비중은 음수가 아니고 합계가 1이어야 합니다")
            if any(t not in prices or prices[t] is None for t, w in desired.items() if w > 0 and t not in halted):
                raise PortfolioError("목표 종목의 체결 가격이 없습니다")
            frozen = {ticker: value for ticker, value in values.items() if ticker in halted}
            active = set(values) | set(desired)
            active -= halted
            investable = gross_nav - sum(frozen.values())
            target_active_sum = sum(desired.get(t, 0.0) for t in active)
            if target_active_sum > 0:
                ideal = {t: investable * desired.get(t, 0.0) / target_active_sum for t in active}
            else:
                ideal = {t: 0.0 for t in active}
            # 먼저 매도해 확보한 현금에서 수수료·매도세를 제한다.
            sells = {t: max(0.0, values.get(t, 0.0) - ideal[t]) for t in active}
            sell_total = sum(sells.values())
            sell_cost = sell_total * (commission + sell_tax)
            available = self.cash + sell_total - sell_cost
            wanted = {t: max(0.0, ideal[t] - values.get(t, 0.0)) for t in active}
            buy_total = sum(wanted.values())
            buy_scale = min(1.0, max(0.0, available) / (buy_total * (1 + commission))) if buy_total else 0.0
            for ticker in active:
                amount = wanted[ticker] * buy_scale - sells[ticker]
                if abs(amount) > 1e-14:
                    trades[ticker] = amount
                    self.units[ticker] = self.units.get(ticker, 0.0) + amount / current[ticker]
                    if abs(self.units[ticker]) < 1e-14:
                        self.units.pop(ticker)
            bought = sum(max(0.0, value) for value in trades.values())
            sold = -sum(min(0.0, value) for value in trades.values())
            cost = commission * (bought + sold) + sell_tax * sold
            self.cash += sold - bought - cost
            if self.cash < -1e-10:
                raise PortfolioError("거래 비용 반영 후 현금이 음수입니다")
            self.cash = max(0.0, self.cash)
        self.last_price = current
        nav = self.cash + sum(units * current[ticker] for ticker, units in self.units.items())
        weights = {ticker: units * current[ticker] / nav for ticker, units in self.units.items()}
        weights["cash"] = self.cash / nav
        if abs(sum(weights.values()) - 1) > 1e-10:
            raise PortfolioError("평가 비중 합계가 1이 아닙니다")
        result = {
            "gross_nav": gross_nav,
            "nav": nav,
            "gross_return": gross_return,
            "net_return": nav / self.previous_nav - 1,
            "turnover": sum(abs(v) for v in trades.values()) / gross_nav,
            "cost": cost,
            "trades": trades,
            "weights": weights,
        }
        self.previous_nav = nav
        return result
