"""공식 구성종목 스냅샷 → 일별 구성종목·이벤트 (src/pipeline/official.py)."""
import unittest

import pandas as pd

from src.pipeline.official import build_history, event_types

CAL = pd.bdate_range("2020-01-01", "2020-01-14")  # 01-01 ~ 01-14 평일 10일


def d(i):
    return CAL[i]


class BuildHistoryTest(unittest.TestCase):
    def snapshots(self):
        # 0: {A, B} / 2→3 연속 거래일: B 편출, C 편입 / 6→7: A 편출, D 편입 / 9: 변화 없음 확인용
        return {d(0): {"A", "B"}, d(2): {"A", "B"}, d(3): {"A", "C"}, d(6): {"A", "C"}, d(7): {"C", "D"},
                d(9): {"C", "D"}}

    def test_members_and_events(self):
        h = build_history(self.snapshots(), CAL, {d(3): "정기변경"}, [], "2020-01-14")
        m = h["members"].groupby("date")["ticker"].apply(set)
        self.assertEqual(m[d(1)], {"A", "B"})       # 스냅샷 사이는 앞 스냅샷과 같다
        self.assertEqual(m[d(5)], {"A", "C"})
        self.assertEqual(m[d(9)], {"C", "D"})
        self.assertEqual(h["members_until"], d(9))  # 마지막 스냅샷 이후는 만들지 않는다
        self.assertEqual(m.index.max(), d(9))
        ev = h["events"]
        self.assertEqual(ev[["ticker", "direction", "effective_date", "event_type"]].values.tolist(),
                         [["B", "편출", d(3), "정기변경"], ["C", "편입", d(3), "정기변경"],
                          ["A", "편출", d(7), "수시변경"], ["D", "편입", d(7), "수시변경"]])  # 공지 없는 날 = 수시변경
        self.assertEqual(ev["event_id"].tolist(), [0, 1, 2, 3])
        self.assertTrue((ev["announce_date"] == ev["effective_date"]).all())
        self.assertEqual(set(ev["announce_source"]), {"placeholder"})

    def test_as_of_cuts_members_and_events(self):
        h = build_history(self.snapshots(), CAL, {}, [], d(5))
        self.assertEqual(h["members_until"], d(5))
        self.assertEqual(h["members"]["date"].max(), d(5))
        self.assertEqual(h["events"]["effective_date"].max(), d(3))

    def test_change_between_non_adjacent_snapshots_raises(self):
        s = self.snapshots()
        s[d(6)] = {"A", "E"}  # 3과 6 사이에 바뀌었지만 언제인지 알 수 없다
        with self.assertRaises(ValueError):
            build_history(s, CAL, {}, [], "2020-01-14")

    def test_snapshot_on_non_trading_day_raises(self):
        s = self.snapshots()
        s[pd.Timestamp("2020-01-04")] = {"A", "B"}  # 토요일
        with self.assertRaises(ValueError):
            build_history(s, CAL, {}, [], "2020-01-14")

    def test_special_inclusion(self):
        h = build_history(self.snapshots(), CAL, {d(3): "정기변경"}, [{"ticker": "C", "effective_date": str(d(3).date())}],
                          "2020-01-14")
        ev = h["events"].set_index("ticker")["event_type"]
        self.assertEqual(ev["C"], "특례편입")
        self.assertEqual(ev["B"], "정기변경")
        with self.assertRaises(ValueError):  # 그날 편입이 아닌 종목
            build_history(self.snapshots(), CAL, {}, [{"ticker": "B", "effective_date": str(d(3).date())}], "2020-01-14")


class EventTypesTest(unittest.TestCase):
    def notices(self, rows):
        return pd.DataFrame(rows, columns=["effective_date", "notice_type", "applied"]).assign(
            effective_date=lambda f: pd.to_datetime(f["effective_date"]))

    def test_mapping_and_unapplied(self):
        t = event_types(self.notices([("2020-01-02", "정기변경", True), ("2020-01-03", "특별변경", True),
                                      ("2020-01-06", "수시변경", True), ("2020-01-06", "수시변경", True),
                                      ("2020-01-07", "정기변경", False)]))
        self.assertEqual(t, {pd.Timestamp("2020-01-02"): "정기변경", pd.Timestamp("2020-01-03"): "수시변경",
                             pd.Timestamp("2020-01-06"): "수시변경"})

    def test_mixed_types_raise(self):
        with self.assertRaises(ValueError):
            event_types(self.notices([("2020-01-02", "정기변경", True), ("2020-01-02", "수시변경", True)]))


if __name__ == "__main__":
    unittest.main()
