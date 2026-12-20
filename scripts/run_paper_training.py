"""Schedule the paper's training jobs using the original campaign implementation."""

import importlib
from functools import partial

DATASETS = ("mams", "imdb", "semeval14", "sst5")
SEEDS = {11, 29, 47}
MAIN_VARIANTS = (("overall", {"text", "nexus"}), ("fusion", {"static"}))
ABLATIONS = {"context_free", "no_gate", "unbounded"}


def paper_rows(plan):
    """Select the exact published scope from the immutable, resolved plan."""
    expected = {
        (dataset, group, variant, seed)
        for dataset in DATASETS
        for group, variants in (
            (*MAIN_VARIANTS, ("ablation", ABLATIONS))
            if dataset == "mams" else MAIN_VARIANTS
        )
        for variant in variants
        for seed in SEEDS
    }
    rows = [row for row in plan["runs"] if row["dataset"] in DATASETS]
    actual = {
        (row["dataset"], row["group"], row["variant"], row["seed"])
        for row in rows
    }
    if (
        len(rows) != len(expected)
        or actual != expected
        or len({row["key"] for row in rows}) != len(rows)
        or any(row["model"] != "deberta" or row["adaptation"] != "lora" for row in rows)
    ):
        raise ValueError("Frozen plan does not match the approved 45-run paper scope")
    priority = {dataset: index for index, dataset in enumerate(DATASETS)}
    return sorted(rows, key=lambda row: priority[row["dataset"]])


def main():
    runner = importlib.import_module("scripts.run_campaign")

    class PaperTraining(runner.Campaign):
        def next_action(self, busy=()):
            if self.selected is None:
                saved = runner.read_json(self.final)
                resolved = runner.resolved_plan(self.selections, precision=self.precision)
                if saved != resolved:
                    raise ValueError("Frozen plan differs from the original HPO selections")
                self.selected = {**saved, "runs": paper_rows(saved)}

            active = {action[1] for action in busy}
            for row in self.selected["runs"]:
                key = row["key"]
                if key in active or (self.runs / key / "finished.json").is_file():
                    continue
                config = runner.run_config(row)
                prepared = self.run_path(config)
                if self.preparation(config) is not None:
                    raise ValueError(f"Original prepared data missing for {key}")
                runner.validate_selection(row, prepared)
                return "train", key, partial(
                    runner.train, config, prepared, self.runs, self.max_updates
                )
            return None

        def publish(self, status, action=None, **details):
            scope = self.selected["runs"] if self.selected else []
            done = sum((self.runs / row["key"] / "finished.json").is_file() for row in scope)
            if status == "core_complete":
                status = "paper_training_complete"
            return super().publish(
                status, action, paper_training_total=45, paper_training_done=done,
                paper_training_only=True, **details
            )

    runner.Campaign = PaperTraining
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
