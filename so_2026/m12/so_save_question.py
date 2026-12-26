#! /usr/bin/env python

import json
from datetime import UTC, datetime
from pathlib import Path

import requests
import requests_cache
from stackapi import StackAPI

from so_2026.m11.constrained_shuffle_test import get_title_and_body

TEMP = Path("/tmp/k")
CACHE_DIR = TEMP / "question"

TTL = 86_400

# https://api.stackexchange.com/2.3/answer/80024289/?pagesize=100&page=1&filter=withbody&site=stackoverflow

q, ans = (
    80024259,
    80024289,
)


def so_save_question(question_num: int = q) -> Path:
    """
    Queries the SO public API and saves question in JSON format.
    """
    so = StackAPI("stackoverflow")
    answer = so.fetch("answers/{id}", id=ans, filter="withbody")
    comments = so.fetch("answers/{id}/comments", id=ans)

    answer["comments"] = comments["items"]

    today = datetime.now(tz=UTC).strftime("%Y-%m-%d")
    outfile = TEMP / f"answers_{today}_{question_num}.json"
    with Path(outfile).open("w", encoding="utf-8") as fout:
        json.dump(answer, fout, indent=2, ensure_ascii=False)

    print(f"Saved question {question_num} to {outfile}")
    return outfile


if __name__ == "__main__":
    so_save_question()
