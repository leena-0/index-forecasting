"""127개 보유 규칙 플래그를 관측 근거별로 분해한다.

KRX 기준가 조정과 가격 급변 휴리스틱은 공시로 확인된 기업행사 유형이 아니다.
이 표는 미확정 사건을 자동으로 확정하지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def run(root: Path, out_dir: Path) -> dict:
    review = pd.read_csv(out_dir / "holdings_rule_review.csv", dtype={"ticker": str})
    cases = pd.read_csv(root / "data/interim/rq2_returns/corporate_action_candidates.csv",
                        dtype={"ticker": str})
    merged = review.merge(cases, on=["date", "ticker"], how="left", validate="one_to_one",
                          suffixes=("", "_price"))
    if len(merged) != len(review) or merged["base_adjustment"].isna().any():
        raise ValueError("보유 규칙과 KRX 가격 후보의 사건 키가 일치하지 않습니다")
    base_review = pd.read_csv(root / "data/interim/rq2_returns/base_adjustment_review.csv",
                              dtype={"ticker": str})
    merged = merged.merge(base_review[["date", "ticker", "implied_share_factor",
                                       "reference_change_abs", "calendar_hint", "review_priority"]],
                          on=["date", "ticker"], how="left", validate="one_to_one")
    def classify(row: pd.Series) -> str:
        if row["accounting_status"] != "action_type_or_rule_pending":
            return "verified_split_or_bonus"
        if row["base_adjustment"]:
            return "krx_base_adjustment_with_price_check"
        if row["price_audit_status"] == "crosschecked_with_krx":
            return "heuristic_only_price_crosschecked"
        return "heuristic_only_return_gap"
    merged["evidence_class"] = merged.apply(classify, axis=1)
    merged["action_type_confirmed"] = merged["verified_action_type"].notna() & merged[
        "verified_action_type"].ne("")
    merged["synthetic_value_rule"] = merged["evidence_class"].map({
        "verified_split_or_bonus": "adjusted_close_no_extra_share_factor",
        "krx_base_adjustment_with_price_check": "adjusted_close_observed; action_rights_unverified",
        "heuristic_only_price_crosschecked": "adjusted_close_observed; action_not_established",
        "heuristic_only_return_gap": "last_valid_close_frozen; resume_requires_review",
    })
    merged["physical_value_rule"] = merged["evidence_class"].map({
        "verified_split_or_bonus": "raw_share_entitlement_not_integrated",
        "krx_base_adjustment_with_price_check": "corporate_rights_or_cash_not_verified",
        "heuristic_only_price_crosschecked": "raw_close_observed; event_not_established",
        "heuristic_only_return_gap": "last_raw_close_frozen; resume_requires_review",
    })
    merged["disclosure_review_needed"] = ~merged["action_type_confirmed"] & (
        merged["base_adjustment"] | merged["price_audit_status"].ne("crosschecked_with_krx"))
    cols = ["date", "ticker", "evidence_class", "base_adjustment", "corp_action",
            "price_audit_status", "raw_return", "krx_base_return", "adjusted_return",
            "adjusted_minus_base", "implied_share_factor", "reference_change_abs",
            "calendar_hint", "review_priority", "verified_action_type", "action_source_url",
            "synthetic_value_rule", "physical_value_rule", "disclosure_review_needed"]
    out_dir.mkdir(parents=True, exist_ok=True)
    merged[cols].to_csv(out_dir / "action_evidence_triage.csv", index=False)
    counts = merged["evidence_class"].value_counts().to_dict()
    result = {"rows": len(merged), "classes": counts,
              "pending_action_type": int((~merged["action_type_confirmed"]).sum()),
              "pending_large_reference_changes": int((~merged["action_type_confirmed"] &
                                                       merged["review_priority"].eq(
                                                           "large_reference_change")).sum()),
              "disclosure_review_needed": int(merged["disclosure_review_needed"].sum()),
              "final_accounting_verified": False}
    (out_dir / "action_evidence_triage_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.root / "data/interim/rq2_preflight"),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
