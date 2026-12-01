# from https://stackoverflow.com/questions/18172257/efficient-calculation-of-fibonacci

import unittest
from functools import cache
from time import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


def fib1(n: int) -> int:
    """Naively returns the Nth fibonacci number."""
    if n <= 0:
        return 0
    if n == 1:
        return 1
    return fib1(n - 2) + fib1(n - 1)


@cache
def fib2(n: int) -> int:
    if n <= 0:
        return 0
    if n == 1:
        return 1
    return fib2(n - 2) + fib2(n - 1)


def fib3(n: int) -> int:
    a, b, p, q = 1, 0, 0, 1
    while n > 0:
        if n % 2 == 0:
            p, q = p * p + q * q, 2 * p * q + q * q
            n //= 2
        else:
            a, b = b * q + a * q + a * p, b * p + a * q
            n -= 1
    return b


fibs: list[Callable[[int], int]] = [fib1, fib2, fib3]

big = 222_232_244_629_420_445_529_739_893_461_909_967_206_666_939_096_499_764_990_979_600


class FastFiboTest(unittest.TestCase):

    def test_fib_values(self) -> None:

        expected_values = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
        n = len(expected_values)
        for i, expected in zip(range(n), expected_values, strict=True):
            for fib in fibs:
                self.assertEqual(expected, fib(i))

    def test_speed(self, deadline: float = 0.6) -> None:
        t0 = time()
        for fib in fibs:
            self.assertEqual(9_227_465, fib(35))
        elapsed = time() - t0
        self.assertLess(elapsed, deadline)

        for fib in fibs[1:]:
            self.assertEqual(big, fib(300))
