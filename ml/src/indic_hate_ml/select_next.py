"""Apply the selection rules written before training and write the next run list (DGX chain).

    uv run python -m indic_hate_ml.select_next arms       # after the data arms -> phase B runs
    uv run python -m indic_hate_ml.select_next settings   # after phase B -> phase C seeds
    uv run python -m indic_hate_ml.select_next finalists  # after phase C -> finalists.json
    uv run python -m indic_hate_ml.select_next clean      # build v3-clean -> its run lists
    uv run python -m indic_hate_ml.select_next clean-verdict  # after its runs -> decision
    uv run python -m indic_hate_ml.select_next rom-weights-verdict  # v3-rom with its row weights

Every decision uses v3 VALIDATION only (compare_runs.run_scores); no test set is read here. Each
command writes its output once and does nothing if it already exists, so a re-queued job can run
it again safely. The rules (written before the tuning runs started):

ARMS. An arm passes when, for both MuRIL and XLM-R, (a) its mean selection number over its seeds
is higher than the same model's v2 mean, and (b) no original language group (English original
rows, Hindi, Marathi, Bengali) is more than 0.01 macro-F1 below the same model's v2 mean. The best
passing arm (highest selection number averaged over the two models) is tuned. If no arm passes,
the best two arms by that average are both tuned, and the decision is left to the author.

SETTINGS. Phase B runs seed 1 of every setting in GRID for both models on the chosen arm(s). The
best setting per model is the one with the highest selection number (ties: fewer epochs, then the
lower learning rate). Phase C adds seeds 2 and 3 of that setting. A run that failed is left out
and the rule is applied to the runs that finished; the decision file lists what it used.

FINALISTS. For each model the finalist is the best setting's run with the median selection
number over its three seeds (a typical run, not the luckiest one).

The DGX disk is shared and nearly full, so each step deletes the saved weights it no longer needs
(predictions are kept): after "arms" every phase A and arm model, after "settings" every phase B
model except the best settings, after "finalists" everything but the two finalists.

The labels from the 100-row doubtful review are not used in the tuning chain (it trains on the
labels as published). They feed one separate arm, queued after finalize:

CLEAN (written 2026-12-25, before any v3-clean score existed). v3-clean is the first arm in
arm_decision.json's "chosen" list with its training rows cleaned by prepare_v3.clean_train: the
author's label on the 100 reviewed training rows, their "unsure" rows dropped, and every other
doubtful row (both models' out-of-fold scores confidently against the label) dropped. It trains
with the default setting (the one every arm used), 3 seeds, both models. It passes when, for both
models, its mean selection number is higher than the same arm's mean without cleaning and no
original language group is more than 0.01 below the same model's v2 mean. It is reported as its
own comparison; it never changes the finalists of the tuning chain.

ROM WEIGHTS (written 2026-12-27, before any score of these runs existed). The v3-rom runs trained
without their row weights (decision 14). v3-romw is the same arm, same setting and same seeds with
the weights in the loss. The ARMS rule is applied to it unchanged, next to v3-rom and v3-syn. It is
reported as its own comparison; it never changes the finalists or the served models.
"""

import argparse
import itertools
import json
import re
import shutil
import statistics
from pathlib import Path

from indic_hate_ml.compare_runs import run_scores
from indic_hate_ml.paths import ML_DIR, MODELS_DIR, PREDICTIONS_DIR, REPORTS_DIR
from indic_hate_ml.predictions import available_runs, load_predictions, load_split

RUNS_DIR = ML_DIR.parent / "dgx" / "runs"
CHAIN_DIR = REPORTS_DIR / "v3"
ARMS = ("v3", "v3-rom", "v3-syn", "v3-nohx")
OTHER_ARMS = ("v3-rom", "v3-romw", "v3-syn", "v3-nohx", "v3-clean")
ARM_PREFIX = {"v3": "a"} | dict.fromkeys(OTHER_ARMS, "b")
MODELS = ("muril", "xlmr")
ORIGINAL_GROUPS = ("english_original_rows", "hi", "mr", "bn")
MAX_DROP = 0.01
GRID = list(itertools.product((2e-5, 3e-5, 5e-5), (3, 4), (False, True)))  # lr, epochs, train emb


def _scores(prefixes: tuple[str, ...]) -> dict[str, dict]:
    val = load_split("v3", "val")
    out = {}
    for run in available_runs():
        if not run.startswith(prefixes):
            continue
        meta, preds = load_predictions(run)
        name = "val" if meta["data_version"].startswith("v3") else "val_v3"
        if name in preds:
            merged = val.merge(preds[name], on="id")
            if len(merged) == len(val):
                out[run] = run_scores(merged, merged["prob"].to_numpy())
    return out


def _group_value(scores: dict, group: str) -> float:
    if group == "english_original_rows":
        return scores[group]
    return scores["macro_f1_by_group"][group]


def _arm_runs(scores: dict, model: str, arm: str) -> list[dict]:
    tag = arm.replace("-", "")
    pattern = re.compile(rf"{ARM_PREFIX[arm]}-{model}-{tag}-s\d$")
    return [s for run, s in scores.items() if pattern.fullmatch(run)]


def _write_once(path: Path, text: str) -> bool:
    if path.exists():
        print(f"{path} exists; leaving it")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, "utf-8")
    tmp.replace(path)
    return True


def prune_models(prefixes: tuple[str, ...], keep: set[str], models_dir: Path = MODELS_DIR) -> list:
    """Delete saved weights of finished runs (meta.json written) that start with a prefix."""
    gone = []
    for folder in sorted(models_dir.glob("*")) if models_dir.exists() else []:
        name = folder.name
        finished = (PREDICTIONS_DIR / name / "meta.json").exists()
        if name.startswith(prefixes) and name not in keep and finished:
            shutil.rmtree(folder, ignore_errors=True)
            gone.append(name)
    print(f"deleted weights of {len(gone)} runs")
    return gone


def choose_arms(scores: dict, arms: tuple[str, ...] = ARMS) -> dict:
    """Apply the ARMS rule; returns the decision with the evidence behind it."""
    v2 = {
        m: [s for run, s in scores.items() if re.fullmatch(rf"a-{m}-v2-s\d", run)] for m in MODELS
    }
    table = {}
    for arm in arms:
        per_model = {}
        for model in MODELS:
            runs = _arm_runs(scores, model, arm)
            if len(runs) < 2 or not v2[model]:
                per_model = None
                break
            mean = statistics.mean(s["selection"] for s in runs)
            base = statistics.mean(s["selection"] for s in v2[model])
            drops = {
                g: round(
                    statistics.mean(_group_value(s, g) for s in runs)
                    - statistics.mean(_group_value(s, g) for s in v2[model]),
                    4,
                )
                for g in ORIGINAL_GROUPS
            }
            per_model[model] = {
                "seeds": len(runs),
                "selection_mean": round(mean, 4),
                "v2_selection_mean": round(base, 4),
                "change_by_original_group": drops,
                "passes": mean > base and min(drops.values()) >= -MAX_DROP,
            }
        if per_model:
            table[arm] = {
                "models": per_model,
                "average_selection": round(
                    statistics.mean(m["selection_mean"] for m in per_model.values()), 4
                ),
                "passes": all(m["passes"] for m in per_model.values()),
            }
    ranked = sorted(table, key=lambda a: table[a]["average_selection"], reverse=True)
    passing = [a for a in ranked if table[a]["passes"]]
    chosen = passing[:1] if passing else ranked[:2]
    return {"arms": table, "chosen": chosen, "rule_passed": bool(passing)}


def phase_b_lines(arms: list[str]) -> list[str]:
    lines = []
    for arm in arms:
        tag = arm.replace("-", "")
        for model in MODELS:
            for lr, epochs, train_emb in GRID:
                name = f"c-{model}-{tag}-lr{lr:g}-e{epochs}-{'emb' if train_emb else 'frz'}-s1"
                args = f"--model {model} --data {arm} --seed 1 --lr {lr:g} --epochs {epochs}"
                lines.append(f"{name} {args}" + (" --train-embeddings" if train_emb else ""))
    return lines


def _setting_key(run: str) -> str:
    return re.sub(r"-s\d$", "", run)


def choose_settings(scores: dict) -> dict:
    best = {}
    for model in MODELS:
        runs = {r: s for r, s in scores.items() if r.startswith(f"c-{model}-")}
        if not runs:
            continue

        def order(item: tuple[str, dict]) -> tuple:
            run, s = item
            epochs = int(re.search(r"-e(\d)-", run).group(1))
            lr = float(re.search(r"-lr([0-9.]+e-\d+|[0-9.]+)-e\d", run).group(1))
            return (-s["selection"], epochs, lr)

        run, s = sorted(runs.items(), key=order)[0]
        best[model] = {"setting": _setting_key(run), "seed1_selection": s["selection"]}
    return best


def phase_c_lines(best: dict) -> list[str]:
    lines = []
    phase_b = {line.split()[0]: line.split(maxsplit=1)[1] for line in _read_lines("phase_b")}
    for choice in best.values():
        args = phase_b[f"{choice['setting']}-s1"].replace("--seed 1", "--seed {seed}")
        lines += [f"{choice['setting']}-s{seed} {args.format(seed=seed)}" for seed in (2, 3)]
    return lines


def _read_lines(name: str) -> list[str]:
    lines = []
    for part in sorted(RUNS_DIR.glob(f"{name}_*.txt")):
        lines += [
            ln for ln in part.read_text("utf-8").splitlines() if ln and not ln.startswith("#")
        ]
    return lines


def split_lines(lines: list[str]) -> tuple[list[str], list[str]]:
    """Two run lists for a 2-GPU job and a 1-GPU job: two lines of every three go to the first."""
    return [ln for i, ln in enumerate(lines) if i % 3 != 2], lines[2::3]


def _split_write(name: str, lines: list[str], header: str) -> None:
    for k, chunk in enumerate(split_lines(lines), start=1):
        _write_once(RUNS_DIR / f"{name}_{k}.txt", f"# {header}\n" + "\n".join(chunk) + "\n")


def choose_finalists(scores: dict, best: dict) -> dict:
    final = {}
    for model, choice in best.items():
        runs = sorted(
            ((r, s) for r, s in scores.items() if _setting_key(r) == choice["setting"]),
            key=lambda item: item[1]["selection"],
        )
        run, s = runs[len(runs) // 2]
        final[model] = {
            "run": run,
            "selection": s["selection"],
            "threshold": s["threshold"],
            "seeds": {r: x["selection"] for r, x in runs},
        }
    return final


def clean_verdict(scores: dict, base: str) -> dict:
    """Apply the CLEAN rule."""
    table = choose_arms(scores, arms=(base, "v3-clean"))["arms"]
    if "v3-clean" not in table or base not in table:
        return {"base": base, "arms": table, "passes": False, "note": "runs missing"}
    clean, plain = table["v3-clean"]["models"], table[base]["models"]
    better = {m: clean[m]["selection_mean"] > plain[m]["selection_mean"] for m in MODELS}
    no_drop = {m: min(clean[m]["change_by_original_group"].values()) >= -MAX_DROP for m in MODELS}
    return {
        "base": base,
        "arms": table,
        "beats_base": better,
        "no_original_group_down": no_drop,
        "passes": all(better.values()) and all(no_drop.values()),
    }


def _clean_plan() -> None:
    from indic_hate_ml.prepare_v3 import build_arm, synthetic_rows  # heavy: only for this step

    base = json.loads((CHAIN_DIR / "arm_decision.json").read_text("utf-8"))["chosen"][0]
    extra = synthetic_rows("ml/data/v3/review_answers_labels-1.csv") if base == "v3-syn" else None
    summary = build_arm(base, extra, clean=True)
    lines = [
        f"b-{model}-v3clean-s{seed} --model {model} --data v3-clean --seed {seed}"
        for seed in (1, 2, 3)
        for model in MODELS
    ]
    _split_write("clean", lines, f"v3-clean on {base}: written by select_next clean")
    plan = {"base": base, "data": summary, "runs": [ln.split()[0] for ln in lines]}
    _write_once(CHAIN_DIR / "clean_plan.json", json.dumps(plan, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "step",
        choices=["arms", "settings", "finalists", "clean", "clean-verdict", "rom-weights-verdict"],
    )
    parser.add_argument("--dry-run", action="store_true", help="print the decision, write nothing")
    args = parser.parse_args()
    if args.dry_run:
        if args.step == "arms":
            decision = choose_arms(_scores(("a-", "b-")))
            print(json.dumps(decision, indent=2))
            print("\n".join(phase_b_lines(decision["chosen"])[:4]), "...")
        else:
            print(json.dumps(choose_settings(_scores(("c-",))), indent=2))
        return
    if args.step == "clean":
        if (CHAIN_DIR / "clean_plan.json").exists():
            print("clean plan exists; leaving it")
            return
        _clean_plan()
        return
    if args.step == "clean-verdict":
        base = json.loads((CHAIN_DIR / "clean_plan.json").read_text("utf-8"))["base"]
        verdict = clean_verdict(_scores(("a-", "b-")), base)
        _write_once(CHAIN_DIR / "clean_decision.json", json.dumps(verdict, indent=2) + "\n")
        print(json.dumps({"passes": verdict["passes"]}))
        prune_models(("b-muril-v3clean", "b-xlmr-v3clean"), keep=set())
        return
    if args.step == "rom-weights-verdict":
        decision = choose_arms(_scores(("a-", "b-")), arms=("v3-rom", "v3-romw", "v3-syn"))
        models = decision["arms"].get("v3-romw", {}).get("models", {})
        if [m["seeds"] for m in models.values()] != [3, 3]:
            raise SystemExit("the v3-romw runs are not finished")
        _write_once(CHAIN_DIR / "rom_weights_decision.json", json.dumps(decision, indent=2) + "\n")
        print(json.dumps({"chosen": decision["chosen"]}))
        return
    if args.step == "arms":
        if (CHAIN_DIR / "arm_decision.json").exists():
            print("arm decision exists; leaving it")
            return
        decision = choose_arms(_scores(("a-", "b-")))
        _split_write(
            "phase_b", phase_b_lines(decision["chosen"]), "phase B: written by select_next arms"
        )
        _write_once(CHAIN_DIR / "arm_decision.json", json.dumps(decision, indent=2) + "\n")
        print(json.dumps({"chosen": decision["chosen"], "rule_passed": decision["rule_passed"]}))
        prune_models(("a-", "b-", "oof-"), keep=set())
    elif args.step == "settings":
        if (CHAIN_DIR / "setting_decision.json").exists():
            print("setting decision exists; leaving it")
            return
        best = choose_settings(_scores(("c-",)))
        _split_write("phase_c", phase_c_lines(best), "phase C: written by select_next settings")
        _write_once(CHAIN_DIR / "setting_decision.json", json.dumps(best, indent=2) + "\n")
        print(json.dumps(best))
        prune_models(("c-",), keep={f"{b['setting']}-s1" for b in best.values()})
    else:
        best = json.loads((CHAIN_DIR / "setting_decision.json").read_text("utf-8"))
        final = choose_finalists(_scores(("c-",)), best)
        _write_once(CHAIN_DIR / "finalists.json", json.dumps(final, indent=2) + "\n")
        print(json.dumps(final))
        prune_models(("c-",), keep={f["run"] for f in final.values()})


if __name__ == "__main__":
    main()
