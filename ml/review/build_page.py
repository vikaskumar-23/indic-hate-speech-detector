"""Turn a review CSV into one self-contained page: open it and click, nothing to load.

    python ml/review/build_page.py <batch.csv> <out.html> [--name labels-1]

The CSV needs id, text, group and proposed_label (hateful or normal). The proposed label comes
preselected and the reviewer changes only the wrong ones, so agreement with the proposed labels
is a check, not an independent second opinion. The download keeps the CSV's columns and adds
reviewer_label (hateful, normal, unsure, or empty for a screen not confirmed yet).
"""

import argparse
import csv
import json
from pathlib import Path

COLUMNS = ("id", "text", "group", "proposed_label")


def build(csv_path: Path, name: str) -> str:
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = [{c: r[c] for c in COLUMNS} for r in csv.DictReader(f)]
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("ids must be unique: answers are stored by id")
    bad = {r["proposed_label"] for r in rows} - {"hateful", "normal"}
    if bad:
        raise ValueError(f"unexpected proposed_label values: {sorted(bad)}")
    # "<" is escaped so a comment containing "</script>" cannot end the script block.
    data = json.dumps({"name": name, "rows": rows}, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    return template.replace("/*DATA*/null", data, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", default="labels-1", help="names the saved progress and the download")
    a = p.parse_args()
    a.out.write_text(build(a.csv, a.name), encoding="utf-8")
    print(f"wrote {a.out}")
