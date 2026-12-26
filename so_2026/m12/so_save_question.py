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


def display_question(infile: Path) -> None:
    """Formats a SO question and displays it nicely."""
    with infile.open(encoding="utf-8") as fin:
        question = json.load(fin)

    items = question.get("items", [])
    if not items:
        print(f"No question data found in {infile}")
        raise ValueError

    q = items[0]
    print(q["title"])
    print(q["link"])
    print()

    owner = q.get("owner", {})
    if owner:
        rep = owner["reputation"]
        print(f"asked by   {owner['display_name']} ({rep:,})")
        print()

    tags = q.get("tags", [])
    if tags:
        print(f"Tags: {', '.join(tags)}")
        print()

    dashes = "-" * 50
    print("Question:")
    print(dashes)
    print(q["body"])
    print(dashes)
    print()

    answers = q.get("answers", [])
    if answers:
        print(f"Answers ({len(answers)}):")
        print(dashes)

        for i, answer in enumerate(answers, 1):
            print(f"\nAnswer {i}:")
            print("-" * 30)

            answer_owner = answer.get("owner", {})
            if answer_owner:
                print(f"By: {answer_owner.get('display_name', 'Unknown User')}")

            score = answer.get("score", 0)
            print(f"Score: {score}")

            answer_body = answer.get("body", "")
            if answer_body:
                print(answer_body)

            comments = answer.get("comments", [])
            if comments:
                print("\nComments:")
                for comment in comments:
                    comment_owner = comment.get("owner", {})
                    comment_body = comment.get("body", "")
                    if comment_body:
                        print(
                            f"  {comment_owner.get('display_name', 'Unknown User')}: {comment_body}",
                        )

    q_comments = question.get("comments", [])
    if q_comments:
        print("\nQuestion Comments:")
        print(dashes)
        for comment in q_comments:
            comment_owner = comment.get("owner", {})
            comment_body = comment.get("body", "")
            if comment_body:
                print(f"{comment_owner.get('display_name', 'Unknown User')}: {comment_body}")


def main(question_num: int = q) -> None:
    file = so_save_question(question_num)
    display_question(file)


if __name__ == "__main__":
    invoke(main)
