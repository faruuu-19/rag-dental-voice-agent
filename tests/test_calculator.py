import unittest

from app.services.calculator import CalculatorService


class CalculatorTests(unittest.TestCase):
    def test_calculator_handles_basic_math(self) -> None:
        service = CalculatorService()
        self.assertEqual(service.evaluate("(2 + 3) * 4"), 20.0)


if __name__ == "__main__":
    unittest.main()
