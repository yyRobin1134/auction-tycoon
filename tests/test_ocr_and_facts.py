from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.facts import Fact, parse_fact, read_facts, validate_fact
from auction_tycoon.screen import Text, amount
from auction_tycoon.valuation import load_catalog


class TestOcrAndFacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_amount_thousand_dot_and_decimals(self) -> None:
        self.assertEqual(amount('690.000'), 690_000)
        self.assertEqual(amount('690,000'), 690_000)
        self.assertEqual(amount('1.500.000'), 1_500_000)
        self.assertEqual(amount('1,500.000'), 1_500_000)
        self.assertEqual(amount('69万'), 690_000)
        self.assertEqual(amount('690'), 690)
        self.assertIsNone(amount('0.500'))
        self.assertIsNone(amount('690.5'))
        self.assertEqual(amount('45,333.33', allow_decimal=True), 45_333)
        self.assertEqual(amount('53,687.5', allow_decimal=True), 53_688)
        self.assertEqual(amount('118458.33', allow_decimal=True), 118_458)
        self.assertEqual(amount('108613.64', allow_decimal=True), 108_614)

    def test_parse_fact_and_split_tokens(self) -> None:
        self.assertEqual(
            parse_fact('收藏纪念类藏品的平均单件价值为690.000'),
            Fact('category', '收藏纪念', 'per_item', 690_000),
        )
        self.assertEqual(
            parse_fact('战术装备类藏品的平均单件价值为118458.33'),
            Fact('category', '战术装备', 'per_item', 118_458),
        )
        self.assertEqual(
            parse_fact('服饰日用类藏品的平均单件价值为108613.64'),
            Fact('category', '日用服饰', 'per_item', 108_614),
        )
        self.assertEqual(parse_fact('本场藏品的最高品质为S级'), Fact('grade', 'S', 'highest_grade', 1))
        self.assertEqual(parse_fact('随机1件占格最多藏品的占格数为4格'), Fact('all', '', 'max_cells', 4))
        self.assertEqual(parse_fact('随机1件最高价值藏品的价值为1,500,000'), Fact('all', '', 'max_price', 1_500_000))
        self.assertEqual(parse_fact('随机1件占格最多藏品的价值为480,000'), Fact('all', '', 'known_item', 480_000))

        split_words = [
            Text('战术装备类藏品的平均单件价值为118', 1420, 400),
            Text(',458.33', 1590, 401),
            Text('收藏纪念类藏品的平均单件价值为690', 1420, 520),
            Text('.000', 1580, 522),
        ]
        self.assertEqual(
            read_facts(split_words),
            {
                Fact('category', '战术装备', 'per_item', 118_458),
                Fact('category', '收藏纪念', 'per_item', 690_000),
            },
        )

    def test_catalog_sanity_validation(self) -> None:
        self.assertIsNotNone(validate_fact(Fact('category', '收藏纪念', 'per_item', 690), self.catalog))
        self.assertIsNotNone(validate_fact(Fact('category', '战术装备', 'per_item', 118), self.catalog))
        self.assertIsNotNone(validate_fact(Fact('category', '日用服饰', 'per_item', 108), self.catalog))
        self.assertIsNotNone(validate_fact(Fact('all', '', 'total', 0), self.catalog))
        self.assertIsNone(validate_fact(Fact('grade', 'Z', 'total', 0), self.catalog))
        self.assertIsNone(validate_fact(Fact('category', '收藏纪念', 'per_item', 690_000), self.catalog))
        self.assertIsNone(validate_fact(Fact('category', '战术装备', 'per_item', 118_458), self.catalog))


if __name__ == '__main__':
    unittest.main()
