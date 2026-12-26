"""Render the results tables in README.md and docs/model-card.md from ml/reports/.

    uv run python scripts/render_results.py          # rewrite the tables
    uv run python scripts/render_results.py --check  # exit 1 if they are out of date (CI)

Each table lives between ``<!-- results:NAME -->`` and ``<!-- /results:NAME -->``
markers, so documented numbers cannot drift from the committed reports.
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "ml" / "reports"
TARGETS = (REPO / "README.md", REPO / "docs" / "model-card.md")
NAMES = {
    "muril-v2": "MuRIL v2, fine-tuned (on the site)",
    "xlmr-v2": "XLM-R v2, fine-tuned",
    "tfidf-v2": "TF-IDF + logistic regression",
    "cnerg-v2": "CNERG abusive-speech MuRIL, published (zero-shot)",
}
GROUPS = {
    "v2_test_en": "English",
    "v2_test_hi": "Hindi",
    "v2_test_mr": "Marathi",
    "v2_test_bn": "Bengali",
    "romanised": "Hindi/Urdu in English letters",
    "short_1_to_5_words": "Comments of 1 to 5 words",
}
FAMILIES = {"muril": "MuRIL", "xlmr": "XLM-R base", "tfidf": "TF-IDF + LR"}
VARIANTS = {
    "pytorch_fp32": "PyTorch fp32",
    "onnx_fp32": "ONNX Runtime fp32",
    "onnx_int8": "ONNX Runtime INT8 (on the site)",
}


def _load(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def _f(value: float) -> str:
    return f"{value:.3f}"


def comparison(metrics: dict) -> str:
    languages = metrics["languages"]
    head = "| Model | Overall | " + " | ".join(languages.values()) + " | Hate P | Hate R |"
    rule = "|---" * (len(languages) + 4) + "|"
    rows = []
    for run in metrics["comparison"]:
        test = metrics["models"][run]["test"]
        cells = [_f(test["overall"]["macro_f1"])]
        cells += [_f(test["by_language"][code]["macro_f1"]) for code in languages]
        cells += [_f(test["overall"]["hate_precision"]), _f(test["overall"]["hate_recall"])]
        name = NAMES.get(run, run)
        if run == metrics["primary_model"]:
            name, cells = f"**{name}**", [f"**{c}**" for c in cells]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    counts = metrics["test_set"]["rows_by_language"]
    note = (
        f"Test macro-F1 on {metrics['test_set']['rows']:,} held-out comments ("
        + ", ".join(f"{languages[c]} {counts[c]:,}" for c in languages)
        + "). Hate P/R: hate-class precision and recall. Thresholds tuned on validation."
    )
    return "\n".join([head, rule, *rows, "", note])


def golive(report: dict) -> str:
    """The site's default model against the one it replaced, each 8-bit at the cut-offs it uses."""
    now_side = report["finalists"]["xlmr"]
    before, now = report["live"]["groups"], now_side["groups"]
    lines = [
        "| Test comments | Rows | Macro-F1 | Hateful comments found | Normal comments flagged |",
        "|---|---|---|---|---|",
    ]
    for key, name in GROUPS.items():
        a, b = before[key], now[key]
        # Divided by 100 first, as the site does: 7.65 (7.648 in full) must show as 7.6, not 7.7.
        flagged = [f"{side['normal_flagged_pct'] / 100:.1%}" for side in (a, b)]
        lines.append(
            f"| {name} | {b['rows']:,} | {_f(a['macro_f1'])} → {_f(b['macro_f1'])} "
            f"| {a['hate_recall']:.1%} → {b['hate_recall']:.1%} "
            f"| {flagged[0]} → {flagged[1]} |"
        )
    note = (
        "MuRIL v2 (the previous default) → XLM-R v3 (the default now), both in the 8-bit form "
        "the site runs, at cut-offs chosen on validation. XLM-R v3 flags comments in English "
        f"letters from {now_side['latin_threshold']:.2f} and all others from "
        f"{now_side['threshold']:.2f} (`ml/reports/v3/latin_cutoff.json`)."
    )
    return "\n".join([*lines, "", note])


def hindi_fix(metrics: dict, audit: dict | None) -> str:
    fix = metrics["hindi_fix"]
    lines = [
        "| Model | Original Hindi data | Rebuilt Hindi data | Original data, own old test split |",
        "|---|---|---|---|",
    ]
    for family, entry in fix["models"].items():
        before = _f(entry["before"]["all"]["macro_f1"])
        after = _f(entry["after"]["all"]["macro_f1"])
        old_test = _f(entry["before_on_original_hindi_test"]["macro_f1"])
        lines.append(f"| {FAMILIES.get(family, family)} | {before} | **{after}** | {old_test} |")
    lines += [
        "",
        f"Hindi test macro-F1 on the same {fix['test_rows']:,} rebuilt Hindi test comments "
        "(official labels) for the first two columns. The last column is what the old setup would "
        "have reported on its own, mislabelled test split.",
    ]
    if audit:
        v1, v2 = audit["v1_audit"], audit["v2_audit"]
        text = (
            f"Label review: an AI first pass judged {v1['label_errors']} of {v1['n']} sampled "
            f"original Hindi rows wrong ({v1['error_rate']:.0%})."
        )
        if recheck := audit.get("v1_author_recheck"):
            low, high = recheck["original_error_rate_95ci"]
            agreed = recheck["n"] - recheck["disagrees_with_first_pass"]
            text += (
                f" The author then checked {recheck['n']} of those rows, with the first pass's "
                f"label preselected, and agreed with {'all ' if agreed == recheck['n'] else ''}"
                f"{agreed}; {recheck['original_label_errors']} "
                f"of them had a wrong label in the original file "
                f"({recheck['original_error_rate']:.0%}, 95% interval {low:.0%} to {high:.0%})."
            )
        text += (
            f" The same first pass found {v2['label_errors']} of {v2['n']} rebuilt rows wrong "
            f"({v2['error_rate']:.0%})."
        )
        lines.append(text)
    return "\n".join(lines)


def compression(parity: dict, scan_cost: dict | None = None) -> str:
    lines = [
        "| Variant | Size (MB) | p50 / p95 ms, 1 comment | p50 / p95 ms, 64 comments "
        "| Comments/s | Test macro-F1 |",
        "|---|---|---|---|---|---|",
    ]
    for key, name in VARIANTS.items():
        v = parity["variants"][key]
        one, many = v["latency_ms"]["batch_1"], v["latency_ms"]["batch_64"]
        lines.append(
            f"| {name} | {v['size_mb']:.0f} | {one['p50']:.1f} / {one['p95']:.1f} "
            f"| {many['p50']:.0f} / {many['p95']:.0f} | {v['comments_per_second']:.0f} "
            f"| {_f(v['test_macro_f1'])} |"
        )
    agree = parity["agreement"]["onnx_int8_vs_pytorch"]["label_agreement_pct"]
    delta = parity["int8_vs_pytorch"]
    by_lang = ", ".join(f"{k} {v:+.3f}" for k, v in delta["macro_f1_delta_by_language"].items())
    hw = parity["hardware"]
    speedup = delta["batch_1_p95_speedup_x"]
    speed = f"{speedup:.1f}x faster" if speedup >= 1 else f"{1 / speedup:.1f}x slower"
    timing = parity.get("timing")
    load = (
        f"timed with other processes using {timing['cpu_load_before_pct']:.0f}% of the CPU"
        if timing
        else "timed on a laptop shared with other jobs, so latency is noisy"
    )
    lines += [
        "",
        f"INT8 vs PyTorch: {delta['size_reduction_x']:.1f}x smaller, batch-1 p95 latency "
        f"{speed}, macro-F1 change "
        f"{delta['macro_f1_delta']:+.3f} ({by_lang}); same decision on {agree:.2f}% of "
        f"{parity['test_rows']:,} test comments. CPU: {hw['cpu']}, {hw['threads']} threads, "
        f"{load}.",
        "",
        "What the columns measure: *1 comment* is one comment at a time. *64 comments* are "
        "random batches, each padded to its longest comment (several times the typical length), "
        "so they show a worst case, not the app. The app sorts comments by length before batching.",
    ]
    if scan_cost:
        scans = {s["comments"]: s for s in scan_cost["scans"]}
        big = scans[max(scans)]
        lines.append(
            f"A real {big['comments']}-comment scan with the API's own classifier on "
            f"{scan_cost['onnx_threads']} thread took {big['scan_cpu_seconds']:.0f} CPU-seconds "
            f"({big['comments'] / big['scan_wall_seconds']:.1f} comments/s) and peaked at "
            f"{big['peak_rss_mb']:,} MB of memory (`ml/reports/scan_cost.json`)."
        )
    return "\n".join(lines)


def data_table(split: dict) -> str:
    names = {"en": "English", "hi": "Hindi", "mr": "Marathi", "bn": "Bengali"}
    lines = ["| Language | Not hate | Hate | Total |", "|---|---|---|---|"]
    for code, r in split["final_rows"].items():
        lines.append(f"| {names[code]} | {r['0']:,} | {r['1']:,} | {r['0'] + r['1']:,} |")
    totals, dup = split["split_totals"], split["duplicates"]
    leak = split["naive_split_counterfactual"]
    leaked = leak["exact_in_train"] + leak["normalised_in_train"]
    english = sum(split["final_rows"]["en"].values())
    lines += [
        "",
        f"The author, with friends, checked all {english:,} English comments. No training label "
        "was changed because of that check.",
        "",
        f"After cleaning and deduplication ({dup['exact_duplicate_rows']:,} exact and "
        f"{dup['normalised_duplicate_rows']:,} normalised duplicates removed, "
        f"{dup['conflicting_groups']:,} groups with conflicting labels dropped). Split "
        f"{totals['train']:,} / {totals['val']:,} / {totals['test']:,}. A plain random split "
        f"would have leaked {leaked:,} test rows into training.",
    ]
    return "\n".join(lines)


def blocks() -> dict[str, str]:
    metrics, parity = _load("metrics.json"), _load("parity.json")
    split, audit = _load("data/split_report_v2.json"), _load("data/hindi_audit.json")
    out = {}
    if report := _load("v3/latin_cutoff.json"):
        out["golive"] = golive(report)
    if metrics and metrics["comparison"]:
        out["comparison"] = comparison(metrics)
        if metrics["hindi_fix"]["models"]:
            out["hindi"] = hindi_fix(metrics, audit)
    if parity:
        out["compression"] = compression(parity, _load("scan_cost.json"))
    if split:
        out["data"] = data_table(split)
    return out


def render(text: str, rendered: dict[str, str]) -> str:
    def replace(match: re.Match) -> str:
        name = match.group(1)
        if name not in rendered:
            return match.group(0)
        return f"<!-- results:{name} -->\n{rendered[name]}\n<!-- /results:{name} -->"

    return re.sub(r"<!-- results:(\w+) -->.*?<!-- /results:\1 -->", replace, text, flags=re.S)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    rendered = blocks()
    stale = []
    for target in TARGETS:
        if not target.exists():
            continue
        text = target.read_text("utf-8")
        new = render(text, rendered)
        if new != text:
            stale.append(target.relative_to(REPO))
            if not check:
                target.write_text(new, "utf-8", newline="\n")
    if check and stale:
        print(f"Results tables out of date in: {', '.join(map(str, stale))}", file=sys.stderr)
        sys.exit(1)
    done = "are up to date." if check else f"rendered into {len(stale)} file(s)."
    print(f"Results tables {done}")


if __name__ == "__main__":
    main()
