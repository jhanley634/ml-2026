#! /usr/bin/env python

"""
Proof-of-concept for a performance issue in soupsieve library.

Demonstrates how the time taken by soupsieve.select() grows
exponentially with nesting depth of a CSS selector.
"""

# cf vuln description at https://github.com/jhanley634/ml-2026/security/dependabot/122

import time

import bs4
import soupsieve as sv


def bench_at_depth(k: int = 200) -> float:
    """
    Benchmark soupsieve.select() performance with nesting depth K.
    """
    soup = bs4.BeautifulSoup("<div>" * k, "html.parser")
    t = time.process_time()
    sv.select("section div div div", soup)
    return round(time.process_time() - t, 3)


def bench() -> None:
    k = 64
    while k <= 2**15:
        elapsed = bench_at_depth(k)
        print(f"{k=}\t  {elapsed=}")
        k *= 2


if __name__ == "__main__":
    bench()
