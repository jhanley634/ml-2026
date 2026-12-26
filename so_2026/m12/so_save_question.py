#! /usr/bin/env python

import json
from datetime import UTC, datetime
from pathlib import Path

import requests
import requests_cache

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
    requests_cache.install_cache(
        cache_name=f"{CACHE_DIR}/so_cache",
        expire_after=TTL,
    )
    title, _body = get_title_and_body(question_num)
    assert title == "Why does my script using angr only try to input empty strings?"

    url = f"https://api.stackexchange.com/2.3/answers/{ans}"
    params = {"site": "stackoverflow", "filter": "withbody"}
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    url = f"https://api.stackexchange.com/2.3/answers/{ans}/comments"
    response = requests.get(url, params=params)
    response.raise_for_status()
    comments = response.json()
    data["comments"] = comments["items"]

    today = datetime.now(tz=UTC).strftime("%Y-%m-%d")
    outfile = TEMP / f"answers_{today}_{question_num}.json"
    with Path(outfile).open("w", encoding="utf-8") as fout:
        json.dump(data, fout, indent=2, ensure_ascii=False)

    print(f"Saved question {question_num} to {outfile}")
    return outfile


if __name__ == "__main__":
    so_save_question()
