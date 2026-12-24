#! /usr/bin/env python

import json
from datetime import UTC, datetime
from pathlib import Path

import requests
import requests_cache
from stackapi import StackAPI

TEMP = Path("/tmp/k")
CACHE_DIR = TEMP / "question"

TTL = 86_400

# https://api.stackexchange.com/2.3/answer/80024289/?pagesize=100&page=1&filter=withbody&site=stackoverflow


def _get_title_and_body(question_num: int) -> tuple[str, str]:
    CACHE_DIR.mkdir(exist_ok=True, parents=True)
    cache_file = CACHE_DIR / f"{question_num}.json"
    if not cache_file.exists():  # pragma: no cover
        site = StackAPI("stackoverflow")
        q = site.fetch(f"questions/{question_num}", filter="withbody")
        quota_remaining = q["quota_remaining"]
        print(f"{quota_remaining=}")

        item = q["items"][0]
        assert len(item["title"]) > 0

        with cache_file.open("w") as fout:
            json.dump(item, fout)

    with cache_file.open() as fin:
        item = json.load(fin)

    return (
        item["title"],
        item["body"],
    )


def so_save_question(question: int = 80024259) -> Path:
    """
    Queries the SO public API and saves question in JSON format.
    """
    requests_cache.install_cache(
        cache_name=f"{CACHE_DIR}/so_cache",
        expire_after=TTL,
    )
    title, _body = _get_title_and_body(question)
    assert title == "Why does my script using angr only try to input empty strings?"

    api_url = f"https://api.stackexchange.com/2.3/questions/{question}"
    params = {"site": "stackoverflow", "filter": "withbody"}
    response = requests.get(api_url, params=params)
    response.raise_for_status()
    data = response.json()

    timestamp = datetime.now(tz=UTC).strftime("%Y-%m-%d")
    outfile = TEMP / f"question_{timestamp}_{question}.json"
    with Path(outfile).open("w", encoding="utf-8") as fout:
        json.dump(data, fout, indent=2, ensure_ascii=False)

    print(f"Saved question {question} to {outfile}")
    return outfile


if __name__ == "__main__":
    so_save_question()
