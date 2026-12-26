#! /usr/bin/env python

import json
from datetime import UTC, datetime
from pathlib import Path

from cappa import invoke
from stackapi import StackAPI

assert callable(invoke)

TEMP = Path("/tmp/k")
CACHE_DIR = TEMP / "question"

TTL = 86_400

# https://api.stackexchange.com/2.3/answer/80024289/?pagesize=100&page=1&filter=withbody&site=stackoverflow

# q = 80024259
q = 80024660


def so_save_question(question_num: int = q) -> Path:
    """
    Queries the SO public API and saves question in JSON format.
    """
    so = StackAPI("stackoverflow")
    params = {"filter": "withbody", "page": 1}
    answers = so.fetch("questions/{id}/answers", id=question_num, **params)

    for ans in answers["items"]:
        assert ans["question_id"] == question_num
        comments = so.fetch("answers/{id}/comments", id=ans["answer_id"], **params)
        ans["comments"] = comments["items"]

    question = so.fetch("questions/{id}", id=question_num, **params)
    q_comments = so.fetch("questions/{id}/comments", id=question_num, **params)
    question["comments"] = q_comments["items"]
    question["answers"] = answers["items"]

    today = datetime.now(tz=UTC).strftime("%Y-%m-%d")
    outfile = TEMP / f"answers_{today}_{question_num}.json"
    with Path(outfile).open("w", encoding="utf-8") as fout:
        json.dump(question, fout, indent=2, ensure_ascii=False)

    print(f"Saved question {question_num} to {outfile}")
    return outfile


def main(question_num: int = q) -> None:
    so_save_question(question_num)


if __name__ == "__main__":
    invoke(main)
