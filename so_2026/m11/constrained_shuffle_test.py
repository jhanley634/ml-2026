# from https://stackoverflow.com/questions/80018040/shuffle-so-item-is-different-from-previous

import json
import unittest
from io import StringIO
from pathlib import Path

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


class ConstrainedShuffleTest(unittest.TestCase):

    def test_read_so_table(self, *, _verbose: bool = False) -> None:
        df = read_so_table()
        self.assertEqual(5, len(df))
        if _verbose:
            for col in df.columns:
                print(list(df[col]))
