#! /usr/bin/env python

import json
from datetime import datetime
from pathlib import Path

import requests
import requests_cache

TEMP = Path("/tmp/k")

TTL = 86_400


def so_save_question(question: int = 80024289) -> Path:
    """
    Queries the SO public API and saves question in JSON format.
    """
    requests_cache.install_cache(
        cache_name=f"{TEMP}/so_cache",
        backend="sqlite",
        expire_after=TTL,
        allowable_methods=["GET"],
        allowable_codes=[200],
    )
    api_url = f"https://api.stackexchange.com/2.3/questions/{question}"
    params = {"site": "stackoverflow", "filter": "withbody"}
    response = requests.get(api_url, params=params)
    response.raise_for_status()
    data = response.json()

    timestamp = datetime.now().strftime("%Y-%m-%d")
    outfile = TEMP / f"question_{timestamp}_{question}.json"
    with open(outfile, "w") as fout:
        json.dump(data, fout, indent=2, ensure_ascii=False)

    print(f"Saved question {question} to {outfile}")
    return outfile


if __name__ == "__main__":
    so_save_question()
