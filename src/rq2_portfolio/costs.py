"""2020–2024 한국 상장주식 매도 거래세 총부담 가정.

코스닥 증권거래세 및 코스피 증권거래세+농어촌특별세 총합은 해당 연도에
같다. 위탁수수료는 증권사·계좌별로 다르므로 연구 가정으로만 둔다.
"""

SELL_TAX_BY_YEAR = {2020: 0.0025, 2021: 0.0023, 2022: 0.0023,
                    2023: 0.0020, 2024: 0.0018}
COMMISSION_SCENARIOS = {"zero": 0.0, "base_assumed": 0.00015,
                        "double_assumed": 0.00030}


def sell_tax_for_year(year: int) -> float:
    try:
        return SELL_TAX_BY_YEAR[year]
    except KeyError as exc:
        raise ValueError(f"매도세율을 검증하지 않은 연도입니다: {year}") from exc
