# from https://stackoverflow.com/questions/80018040/shuffle-so-item-is-different-from-previous

import json
import unittest
from collections import deque
from io import StringIO
from pathlib import Path
from random import shuffle

import pandas as pd
from stackapi import StackAPI

SO_URL = "https://stackoverflow.com/questions/80018040/shuffle-so-item-is-different-from-previous"

CACHE_DIR = Path("/tmp/k/question")


def _get_title_and_body(question_num: int) -> tuple[str, str]:
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"{question_num}.json"
    if not cache_file.exists():
        site = StackAPI("stackoverflow")
        q = site.fetch(f"questions/{question_num}", filter="withbody")
        # filter types:  https://api.stackexchange.com/docs/filters , /create-filter
        # e.g. https://api.stackexchange.com/docs/types/question , /answer, /user
        quota_remaining = q["quota_remaining"]
        print(f"{quota_remaining=}")

        item = q["items"][0]
        assert len(item["title"]) > 0
        assert item["title"].startswith("Shuffle so item remains in same position, and ")

        with cache_file.open("w") as fout:
            json.dump(item, fout)

    with cache_file.open() as fin:
        item = json.load(fin)

    return (
        item["title"],
        item["body"],
    )


def read_so_table(question_num: int = 80018040) -> pd.DataFrame:
    """Reads the first MarkDown table it encounters, and turns it into a DataFrame."""

    _, body = _get_title_and_body(question_num)
    html_string_io = StringIO(body)
    # columns are:  "Name list", "Previous name"
    return pd.read_html(html_string_io)[0].drop(columns=["Name to use"])


def shuffled(deck: list[str]) -> list[str]:
    deck = deck.copy()
    shuffle(deck)
    return deck


def _validate(prev: list[list[str]]) -> None:
    n = len(prev[0])
    assert n > 0
    assert all(len(p) == n for p in prev), "need same length"
    assert all(set(p) == set(prev[0]) for p in prev), "need same content"
    for i in range(len(prev)):
        for j in range(len(prev)):
            if i == j:
                continue
            for k in range(n):
                assert prev[i][k] != prev[j][k], "need unique slot content"


def constrained_permutation(prev: list[list[str]]) -> list[str]:
    """Turns one or more permutations of some names into a fresh permutation.
    We guarantee that none of the N slots will repeat a name.
    """
    _validate(prev)
    deck = deque(shuffled(prev[0]))
    perm: list[str] = []  # invariant: slot k is unique across the prev slot k values
    n = len(deck)
    while len(perm) < n:
        good = False
        while not good:
            name = deck.pop()
            # print(deck, "\t", name)
            k = len(perm)
            good = all(p[k] != name for p in prev)
            if good:
                perm.append(name)
            else:
                deck.extendleft([name])

    assert len(perm) == n
    _validate([*prev, perm])
    return perm


class ConstrainedShuffleTest(unittest.TestCase):

    def test_read_so_table(self, *, _verbose: bool = False) -> None:
        df = read_so_table()
        self.assertEqual(5, len(df))
        prev = [list(df[col]) for col in df.columns]
        prev2 = [
            ["Albert", "Bob", "Chad", "David", "Elmer"],
            ["Bob", "Elmer", "David", "Chad", "Albert"],
        ]
        assert prev == prev2
        prev2 += [
            ["David", "Chad", "Elmer", "Albert", "Bob"],
            ["Chad", "Albert", "Bob", "Elmer", "David"],
            # ["Elmer", "David", "Albert", "Bob", "Chad"],
        ]
        # Clearly that last one can't be added, as we are "full" at that point.

        self.assertEqual(5, len(constrained_permutation(prev2)))
