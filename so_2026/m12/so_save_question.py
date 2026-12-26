#! /usr/bin/env python

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests_cache
from cappa import invoke
from stackapi import StackAPI

assert callable(invoke)

TEMP = Path("/tmp/k")
CACHE_DIR = TEMP / "question"

TTL = 86_400

# 80024259
# https://api.stackexchange.com/2.3/answer/80024289/?pagesize=100&page=1&filter=withbody&site=stackoverflow


def so_save_question(question_num: int) -> Path:
    """
    Queries the SO public API and saves question in JSON format.
    """
    requests_cache.install_cache(
        cache_name=f"{CACHE_DIR}/so_cache",
        expire_after=TTL,
    )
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


dashes = "-" * 30


def display_question(infile: Path) -> None:
    """Formats the display of a SO question."""
    with infile.open(encoding="utf-8") as fin:
        question = json.load(fin)

    items = question.get("items", [])
    if not items:
        print(f"No question data found in {infile}")
        raise ValueError

    assert len(items) == 1
    q = items[0]
    print(q["title"])
    print(q["link"])
    print()

    owner = q["owner"]
    name = owner["display_name"]
    rep = owner["reputation"]
    print(f"asked by   {name} ({rep:,})\n")

    tags = [f"[{tag}]" for tag in q.get("tags", [])]
    if tags:
        print(", ".join(tags))
        print()

    print("Question:")
    print(dashes + dashes)
    print(q["body"])
    print(dashes + dashes)
    print()

    q_comments = question.get("comments", [])
    if q_comments:
        print("\nQuestion Comments:")
        print(dashes)
        _display_comments(q_comments)

    answers = question.get("answers", [])
    if answers:
        print(f"Answers ({len(answers)}):")
        print(dashes)

        for i, answer in enumerate(answers, 1):
            _display_answer(answer, i)


def _display_answer(answer: dict[str, Any], answer_index: int) -> None:
    """Displays a single answer, along with its comments."""
    print(f"\nAnswer {answer_index}:")
    print(dashes)

    owner = answer["owner"]
    print("By: ", owner["display_name"])

    score = answer.get("score", 0)
    print(f"Score: {score}")

    answer_body = answer.get("body", "")
    if answer_body:
        print(answer_body)

    if answer.get("comments"):
        comments: list[dict[str, Any]] = answer["comments"]
        if comments:
            print("\nComments:")
            _display_comments(comments)


def _display_comments(comments: list[dict[str, Any]]) -> None:
    for comment in comments:
        name = comment["owner"]["display_name"]
        text = comment["body"]
        print(f" - {name}: {text}")


def main(question_num: int = 80_024_660) -> None:
    file = so_save_question(question_num)
    display_question(file)


if __name__ == "__main__":
    invoke(main)
