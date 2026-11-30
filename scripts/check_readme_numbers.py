"""Check that the result numbers in the README and the results pages come from readme_numbers.json.

Usage: python scripts/check_readme_numbers.py [PAGE.md ...]   (default: README and docs/results.md)

Every percentage and every decimal on the page (in the README, up to "Repository layout") must
match a value in results/readme_numbers.json (written by scripts/make_readme_figures.py): as a
percentage rounded to a whole number or one decimal place, or as the value rounded to the same
number of decimals. Code, links and paths are skipped.
Numbers that are settings or targets rather than results (the agreed 80%, the 15% target) are
listed in ALLOWED with the place they come from. The number of decisions quoted must equal the
number of entries in docs/decisions.md. Exits 1 and lists any number it cannot trace.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from herdsight.utils.config import REPO_ROOT

# Settings and targets quoted in the text, not results; each with where it is set.
ALLOWED = {
    "80%": "S1 targets and the onboarding rule (configs/specs.yaml, D-52)",
    "15%": "S3 target (configs/specs.yaml)",
    "65%": "S4 target (configs/specs.yaml)",
    "85%": "S2 range coverage and S7 grouping targets (configs/specs.yaml)",
    "90%": "the S2 range level (configs/specs.yaml)",
    "95%": "S2 range coverage upper limit and S7 herds-found target (configs/specs.yaml)",
    "10%": "thermal pass rule (docs/plans/phase5-simulation-mission.md)",
    "1.5": "S4 false-alarm target (configs/specs.yaml)",
    "0.45": "S2 target (configs/specs.yaml)",
    "0.5": "box-overlap (IoU) match threshold (configs/evaluation.yaml)",
    "3.12": "Python version (pyproject.toml)",
    "3.4": "training hours of the final D-FINE S (run.json of session final-1)",
    "1.3": "training hours of the final D-FINE N (run.json), and the INT8 speed rule (D-63)",
    "0.01": "INT8 accuracy rule (scripts/speed_study.py, D-63)",
    "5%": "text: 'within 5%' of the thermal count (results/phase5/thermal_count_study_v3.json)",
    "250%": "rounded from the add-up error (readme_numbers flight_count_error_add_up)",
    "70%": "status line: share of tracker tasks done (tracker)",
    "75%": "status line: share of tracker tasks done (tracker)",
}


def candidates(v: float) -> set[str]:
    out = {f"{v:g}", f"{v:.0f}", f"{v:.1f}", f"{v:.2f}"}
    if abs(v) <= 3:  # a share: also as a percentage
        out |= {f"{100 * v:.0f}%", f"{100 * v:.1f}%"}
    return out


def flatten(d: dict) -> list[float]:
    vals = []
    for v in d.values():
        if isinstance(v, bool):
            continue
        if isinstance(v, int | float):
            vals.append(float(v))
        elif isinstance(v, dict):
            vals += flatten(v)
        elif isinstance(v, list):
            vals += flatten(dict(enumerate(v)))
    return vals


def check_page(page: Path, known: set[str]) -> tuple[int, list[str]]:
    text = page.read_text(encoding="utf-8")
    body = text.split("## Repository layout")[0]
    body = re.sub(r"\[[^\]]*10\.\d{4,}[^\]]*\]", " ", body)  # DOIs
    body = re.sub(r"\]\([^)]*\)|`[^`]*`|^```.*?^```", " ", body, flags=re.M | re.S)  # links, code
    found = re.findall(r"(?<![\w./])(\d+(?:\.\d+)?%|\d+\.\d+)(?!\w|\.\d)", body)
    return len(found), sorted({x for x in found if x not in known and x not in ALLOWED})


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    pages = [Path(a) for a in args] or [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "results.md",
        REPO_ROOT / "docs" / "model.md",
        REPO_ROOT / "docs" / "drone.md",
    ]
    nums = json.loads((REPO_ROOT / "results" / "readme_numbers.json").read_text(encoding="utf-8"))
    known: set[str] = set()
    for v in flatten(nums):
        known |= candidates(v)
    log = (REPO_ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    entries = len(re.findall(r"^## D-\d+:", log, flags=re.M))
    bad = 0
    for page in pages:
        n, missing = check_page(page, known)
        for x in missing:
            print(f"{page.name}: not traced to results/readme_numbers.json: {x}")
        quoted = re.search(r"\[(\d+) decisions\]\(docs/decisions.md\)", page.read_text("utf-8"))
        if quoted and int(quoted.group(1)) != entries:
            missing.append("decision count")
            print(f"{page.name} says {quoted.group(1)} decisions; the log has {entries}")
        print(f"{page.name}: {n} numbers checked, {len(missing)} not traced")
        bad += len(missing)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
