#!/usr/bin/env python3
"""Download the Balatro Wiki Joker page or its MediaWiki source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PAGE_URL = "https://balatrowiki.org/w/Jokers"
USER_AGENT = "balatro-bot-research/1.0 (+local script)"


def download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("balatrowiki_jokers.html"),
        help="Output file path; defaults to balatrowiki_jokers.html",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Download MediaWiki source instead of rendered HTML",
    )
    args = parser.parse_args()

    raw_url = f"{PAGE_URL}?action=raw"
    api_url = "https://balatrowiki.org/w/api.php?" + urlencode(
        {
            "action": "parse",
            "page": "Jokers",
            "prop": "wikitext",
            "format": "json",
        }
    )
    urls = [raw_url, api_url] if args.raw else [PAGE_URL, raw_url, api_url]

    last_error: Exception | None = None
    for url in urls:
        try:
            contents = download(url)
            if url.endswith("format=json"):
                payload = json.loads(contents)
                contents = payload["parse"]["wikitext"]["*"].encode("utf-8")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(contents)
            print(f"Downloaded {url}")
            print(f"Saved {len(contents):,} bytes to {args.output}")
            return
        except (HTTPError, URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
            last_error = error
            print(f"Request failed for {url}: {error}")

    raise SystemExit(
        "Could not download the page. The site may be blocking automated requests; "
        f"last error: {last_error}"
    )


if __name__ == "__main__":
    main()
