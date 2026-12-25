"""Check the CLI cases before an absent subject can short-circuit the smoke gate."""

import hashlib
import re
import sys
from pathlib import Path

MANIFEST = Path(__file__).parent / "fixtures/ontology_cli_cases.sha256"


def fingerprint(body: str) -> str:
    # Bash normalizes comments and indentation. Ignore result labels, but
    # retain the actual verdict, assertions and literal batch input.
    body = re.sub(r'^ +(ok|fail) "[^"\n]*";?$', r"\1", body, flags=re.M)
    return hashlib.sha256(body.encode()).hexdigest()


def check(source: str, total: int, calls: list[str]) -> None:
    definitions = re.findall(r"^(test_\w+) \(\) *\n\{ *\n(.*?)^\}$", source, re.M | re.S)
    names = [name for name, _ in definitions]
    if len(set(names)) != total or len(names) != total or sorted(calls) != sorted(names):
        sys.exit("ontology CLI: expected one definition and call per inventoried case")
    observed = [f"{fingerprint(body)}  {name}" for name, body in definitions]
    if sorted(observed) != sorted(MANIFEST.read_text().splitlines()):
        sys.exit("ontology CLI: case inventory changed; review inputs and assertions")


if __name__ == "__main__":
    check(sys.stdin.read(), int(sys.argv[1]), sys.argv[2:])
