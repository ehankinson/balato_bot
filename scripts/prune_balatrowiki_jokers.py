#!/usr/bin/env python3
"""Extract the useful Joker data from a downloaded Balatro Wiki page.

The wiki page contains navigation, styling, images, and several supporting
tables.  This script keeps the main Joker table and writes a compact Markdown
reference that is easier to use while implementing the simulator.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from html.parser import HTMLParser


@dataclass
class Cell:
    parts: list[str] = field(default_factory=list)
    hrefs: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = []
        for line in "".join(self.parts).split("\n"):
            line = " ".join(line.split())
            if line:
                lines.append(line)
        return " ".join(lines)


@dataclass
class TableRow:
    cells: list[Cell]


class WikiTableParser(HTMLParser):
    """Collect table rows while ignoring CSS and script contents."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[TableRow]] = []
        self._table_stack: list[list[TableRow]] = []
        self._row: list[Cell] | None = None
        self._cell: Cell | None = None
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            rows: list[TableRow] = []
            self.tables.append(rows)
            self._table_stack.append(rows)
        elif tag == "tr" and self._table_stack:
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = Cell()
            self._row.append(self._cell)
        elif tag in {"style", "script", "noscript"}:
            self._ignored_depth += 1
        elif tag == "br" and self._cell is not None and not self._ignored_depth:
            self._cell.parts.append("\n")
        elif tag == "a" and self._cell is not None and not self._ignored_depth:
            href = dict(attrs).get("href")
            if href:
                self._cell.hrefs.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"style", "script", "noscript"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag in {"td", "th"}:
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table_stack:
            self._table_stack[-1].append(TableRow(self._row))
            self._row = None
        elif tag == "table" and self._table_stack:
            self._table_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._cell is not None and not self._ignored_depth:
            self._cell.parts.append(data)


def clean(value: str) -> str:
    return " ".join(value.replace("\xa0", " ").split())


def find_joker_rows(tables: Iterable[list[TableRow]]) -> list[TableRow]:
    for table in tables:
        rows = [row for row in table if len(row.cells) >= 8]
        numbered = [row for row in rows if row.cells[0].text().isdigit()]
        if len(numbered) >= 100 and any(row.cells[2].text() for row in numbered):
            return numbered
    raise ValueError("Could not find the main Joker table in the downloaded HTML")


def category_name(cell: Cell) -> str:
    for href in cell.hrefs:
        match = re.search(r"/Category:([^#?]+)", href)
        if match and not match.group(1).endswith("_Jokers"):
            return match.group(1).replace("_", " ")
        if match and match.group(1).endswith("_Jokers"):
            return match.group(1)[: -len("_Jokers")].replace("_", " ")
    return clean(cell.text())


def parse_rows(source: Path) -> list[dict[str, str]]:
    parser = WikiTableParser()
    parser.feed(source.read_text(encoding="utf-8"))
    rows = find_joker_rows(parser.tables)
    result = []
    for row in rows:
        cells = row.cells
        result.append(
            {
                "number": clean(cells[0].text()),
                "name": clean(cells[1].text()),
                "effect": clean(cells[2].text()),
                "cost": clean(cells[3].text()),
                "rarity": clean(cells[4].text()),
                "type": category_name(cells[6]),
                "activation": clean(cells[7].text()),
            }
        )
    return result


def render_markdown(source: Path, jokers: list[dict[str, str]]) -> str:
    lines = [
        "# Balatro Joker Effects",
        "",
        "> Compact implementation reference generated from `data/balatrowiki_jokers.html`.",
        "> Effect text is preserved from the downloaded wiki page; navigation, images, and layout noise are removed.",
        "",
        f"Source: https://balatrowiki.org/w/Jokers",
        f"Jokers extracted: {len(jokers)}",
        "",
    ]

    rarity_order = {"Common": 0, "Uncommon": 1, "Rare": 2, "Legendary": 3}
    grouped: dict[str, list[dict[str, str]]] = {}
    for joker in jokers:
        grouped.setdefault(joker["rarity"], []).append(joker)

    for rarity in sorted(grouped, key=lambda value: rarity_order.get(value, 99)):
        lines.extend([f"## {rarity}", ""])
        for joker in grouped[rarity]:
            lines.extend(
                [
                    f"### {joker['number']}. {joker['name']}",
                    f"- Effect: {joker['effect']}",
                    f"- Activation: {joker['activation']}",
                    f"- Type: {joker['type']}",
                    f"- Cost: {joker['cost']}",
                    "",
                ]
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Downloaded wiki HTML")
    parser.add_argument("output", type=Path, help="Markdown output path")
    args = parser.parse_args()

    jokers = parse_rows(args.source)
    args.output.write_text(render_markdown(args.source, jokers), encoding="utf-8")
    print(f"Wrote {len(jokers)} Joker entries to {args.output}")


if __name__ == "__main__":
    main()
