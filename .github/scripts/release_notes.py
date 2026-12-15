"""Print the GitHub Release notes for a version of python-qecx.

The notes are the version's entry in CHANGELOG.md, with its hard-wrapped lines joined
(GitHub shows every newline in Release notes), then links to the release on PyPI and to
the full changelog.

Usage: python release_notes.py VERSION   (run from the repo's root)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

FOOTER = """On PyPI: [python-qecx {version}](https://pypi.org/project/python-qecx/{version}/)

**Full changelog:** https://qecx.haiqu.ai/changelog/"""


def changelog_entry(version: str) -> str:
    lines = Path("CHANGELOG.md").read_text(encoding="utf-8").splitlines()
    heading = re.compile(rf"^##\s+\[?{re.escape(version)}\]?(?:\s|$)")
    start = next((i for i, line in enumerate(lines) if heading.match(line)), None)
    if start is None:
        sys.exit(f"CHANGELOG.md has no entry for {version}")
    body = []
    for line in lines[start + 1:]:
        if line.startswith("## ") or re.match(r"^\[[^\]]+\]:\s", line):
            break
        body.append(line)
    return "\n".join(body).strip()


def unwrap(markdown: str) -> str:
    """Join hard-wrapped lines, keeping headings, list items, quotes, tables and code."""
    lines: list[str] = []
    fenced = False
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
            lines.append(line)
            continue
        previous = lines[-1].strip() if lines else ""
        continues = (not fenced and stripped and previous
                     and not re.match(r"(#|[-*+]\s|\d+[.)]\s|>|\|)", stripped)
                     and not previous.startswith(("#", "|", "```")))
        if continues:
            lines[-1] = lines[-1].rstrip() + " " + stripped
        else:
            lines.append(line)
    return "\n".join(lines)


def main() -> int:
    version = sys.argv[1]
    print(unwrap(changelog_entry(version)))
    print()
    print(FOOTER.format(version=version))
    return 0


if __name__ == "__main__":
    sys.exit(main())
