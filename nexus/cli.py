import argparse
import json
from pathlib import Path

from .config import (
    Run,
    DATASETS,
    MODELS,
    evaluation_plan,
    add_plan_options,
    plan_options,
)
from .util import read_json, write_json


def main(argv=None):
    p = argparse.ArgumentParser(description="NEXUS reproducible evaluation suite")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("environment")
    q.add_argument("--output", default="environment.json")
    q = sub.add_parser("convert-knowledge")
    q.add_argument("--input", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--version", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--dataset", choices=DATASETS, required=True)
    q.add_argument("--model", choices=MODELS, default="deberta")
    q.add_argument("--resource", required=True)
    q.add_argument("--output", default="data/prepared")
    q.add_argument("--raw-dir")
    q = sub.add_parser("plan")
    q.add_argument("--output", default="configs/plan.json")
    add_plan_options(q)
    q.add_argument("--selections")
    for name in ("train", "tune"):
        q = sub.add_parser(name)
        q.add_argument("--config", required=True)
        q.add_argument("--prepared", required=True)
        q.add_argument("--output", default="runs")
        q.add_argument("--max-updates", type=int)
        q.add_argument("--mirror")
        if name == "tune":
            q.add_argument("--selections", default="selections")
    q = sub.add_parser("next")
    q.add_argument("--plan", default="configs/final.json")
    q.add_argument("--prepared", default="data/prepared")
    q.add_argument("--senticvec-prepared", default="data/senticvec")
    q.add_argument("--output", default="runs")
    q.add_argument("--max-updates", type=int, default=200)
    q.add_argument("--mirror")
    q = sub.add_parser("status")
    q.add_argument("--plan", default="configs/final.json")
    q.add_argument("--output", default="runs")
    for name in ("test", "diagnose", "benchmark"):
        q = sub.add_parser(name)
        q.add_argument("--run", required=True)
        q.add_argument("--prepared")
        if name == "test":
            q.add_argument("--split", choices=["test", "dev"], default="test")
        if name == "diagnose":
            q.add_argument("--limit", type=int, default=500)
            q.add_argument("--repeats", type=int, default=5)
        if name == "benchmark":
            q.add_argument("--resource")
            q.add_argument("--repetitions", type=int, default=30)
    q = sub.add_parser("report")
    q.add_argument("--runs", default="runs")
    q.add_argument("--output", default="reports")
    q.add_argument("--plan", default="configs/final.json")
    q.add_argument("--selections", default="selections")
    q = sub.add_parser("compare")
    q.add_argument("--a", nargs="+", required=True)
    q.add_argument("--b", nargs="+", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--draws", type=int, default=2000)
    q = sub.add_parser("compare-primary")
    q.add_argument("--runs", default="runs")
    q.add_argument("--plan", default="configs/final.json")
    q.add_argument("--output", default="reports/primary_comparisons")
    q.add_argument("--draws", type=int, default=2000)
    q = sub.add_parser("holm")
    q.add_argument("--files", nargs="+", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("senticvec-prepare")
    q.add_argument("--dataset", choices=["sst5", "tweet_eval"], required=True)
    q.add_argument("--lexicon", required=True)
    q.add_argument("--output", default="data/senticvec")
    q.add_argument("--raw-prepared", default="data/prepared")
    q.add_argument("--spacy-model", default="en_core_web_sm")
    q = sub.add_parser("senticvec-train")
    q.add_argument("--prepared", required=True)
    q.add_argument("--output", default="runs")
    q.add_argument("--seed", type=int, default=11)
    q.add_argument("--max-updates", type=int)
    q.add_argument("--mirror")
    q = sub.add_parser("amazon-prepare")
    q.add_argument("--electronics", required=True)
    q.add_argument("--home", required=True)
    q.add_argument("--output", default="data/amazon_ood.jsonl")
    q.add_argument("--per-class-category", type=int, default=2500)
    for name in ("ood", "behavior-test"):
        q = sub.add_parser(name)
        q.add_argument("--run", required=True)
        q.add_argument("--input", required=True)
        q.add_argument("--resource", required=True)
    q = sub.add_parser("behavior-template")
    q.add_argument("--output", default="data/behavior_review.jsonl")
    q = sub.add_parser("audit-sample")
    q.add_argument("--run", required=True)
    q.add_argument("--output", default="reports/grounding_review.jsonl")
    q.add_argument("--limit", type=int, default=100)
    q = sub.add_parser("audit-summary")
    q.add_argument("--run", required=True)
    q.add_argument("--input", required=True)
    args = p.parse_args(argv)
    cmd = args.command
    result = None
    if cmd == "environment":
        from .util import environment

        result = environment()
        write_json(args.output, result)
    elif cmd == "convert-knowledge":
        from .knowledge import convert_senticnet

        convert_senticnet(args.input, args.output, args.version)
        result = {"resource": args.output}
    elif cmd == "prepare":
        from .data import prepare

        result = str(
            prepare(args.dataset, args.model, args.resource, args.output, args.raw_dir)
        )
    elif cmd == "plan":
        from .experiment import resolved_plan

        plan = (
            resolved_plan(args.selections, **plan_options(args))
            if args.selections
            else evaluation_plan(**plan_options(args))
        )
        write_json(args.output, plan)
        result = {
            "output": args.output,
            "training_runs": len(plan["runs"]),
            "external_runs": len(plan["external"]),
            "hyperparameters_selected": bool(args.selections),
        }
    elif cmd in ("train", "tune"):
        cfg = Run(
            **{
                k: v
                for k, v in read_json(args.config).items()
                if k not in ("group", "key", "selection")
            }
        )
        if cmd == "train":
            from .train import train

            result = str(
                train(cfg, args.prepared, args.output, args.max_updates, args.mirror)
            )
        else:
            from .experiment import tune

            result = tune(
                cfg,
                args.prepared,
                args.output,
                args.selections,
                args.max_updates,
                args.mirror,
            )
    elif cmd in ("next", "status"):
        plan = read_json(args.plan)
        if not plan.get("hyperparameters_selected") or any(
            "key" not in row for row in plan["runs"]
        ):
            raise ValueError("Resolve the plan with --selections first")
        if cmd == "next":
            from .util import source_hash

            if plan.get("code_sha256") != source_hash():
                raise ValueError("Frozen plan source differs from current code")
        rows = []
        chosen = None
        for row in plan["runs"]:
            cfg = Run(
                **{
                    k: v
                    for k, v in row.items()
                    if k not in ("group", "key", "selection")
                }
            )
            root = Path(args.output) / cfg.key
            status = (
                "finished"
                if (root / "finished.json").exists()
                else "paused"
                if (root / "last.pt").exists()
                else "pending"
            )
            rows.append(dict(key=cfg.key, status=status))
            if chosen is None and status != "finished":
                chosen = cfg
                chosen_row = row
        if cmd == "status":
            result = dict(runs=rows, external=plan["external"])
        elif chosen:
            from .train import train
            from .experiment import validate_selection

            validate_selection(
                chosen_row, Path(args.prepared) / chosen.dataset / chosen.model
            )

            result = str(
                train(
                    chosen,
                    Path(args.prepared) / chosen.dataset / chosen.model,
                    args.output,
                    args.max_updates,
                    args.mirror,
                )
            )
        else:
            from .senticvec import run_senticvec

            # One interactive invocation advances one external job only.
            for row in plan["external"]:
                candidates = [
                    x
                    for x in Path(args.output).glob(
                        f"{row['dataset']}-senticvec-s{row['seed']}-*"
                    )
                    if (x / "finished.json").exists()
                ]
                if not candidates:
                    result = str(
                        run_senticvec(
                            Path(args.senticvec_prepared) / row["dataset"],
                            args.output,
                            row["seed"],
                            args.max_updates,
                            args.mirror,
                        )
                    )
                    break
            if result is None:
                result = {
                    "status": "all training complete; evaluate selected runs explicitly"
                }
    elif cmd == "test":
        protocol = read_json(Path(args.run) / "protocol.json")
        if protocol["config"]["model"] == "senticvec":
            if args.split != "test":
                raise ValueError(
                    "External runner exposes test separately from training validation"
                )
            from .senticvec import test_senticvec

            result = test_senticvec(args.run)
        else:
            from .train import test_run

            result = test_run(args.run, args.prepared, args.split)
    elif cmd == "diagnose":
        from .diagnostics import diagnose

        result = str(diagnose(args.run, args.prepared, args.limit, args.repeats))
    elif cmd == "benchmark":
        protocol = read_json(Path(args.run) / "protocol.json")
        if protocol["config"]["model"] == "senticvec":
            if args.resource:
                raise ValueError(
                    "SenticVec supports cached-feature timing only; omit --resource"
                )
            from .senticvec import benchmark_senticvec

            result = dict(cached=benchmark_senticvec(args.run, args.repetitions))
            print(json.dumps(result, indent=2))
            return
        from .diagnostics import benchmark

        result = dict(
            cached=benchmark(args.run, args.prepared, repetitions=args.repetitions)
        )
        if args.resource:
            from .extra import benchmark_end_to_end

            result["end_to_end"] = benchmark_end_to_end(
                args.run, args.resource, args.repetitions, args.prepared
            )
    elif cmd == "report":
        from .report import collect

        result = collect(args.runs, args.output, args.plan, args.selections)
    elif cmd == "compare":
        from .report import paired_compare

        result = paired_compare(args.a, args.b, args.output, args.draws)
    elif cmd == "compare-primary":
        from .report import compare_primary

        result = compare_primary(args.runs, args.plan, args.output, args.draws)
    elif cmd == "holm":
        from .report import holm

        holm(args.files, args.output)
        result = {"output": args.output}
    elif cmd == "senticvec-prepare":
        from .senticvec import prepare_senticvec

        result = str(
            prepare_senticvec(
                args.dataset,
                args.lexicon,
                args.output,
                args.raw_prepared,
                args.spacy_model,
            )
        )
    elif cmd == "senticvec-train":
        from .senticvec import run_senticvec

        result = str(
            run_senticvec(
                args.prepared, args.output, args.seed, args.max_updates, args.mirror
            )
        )
    elif cmd == "amazon-prepare":
        from .extra import prepare_amazon

        result = str(
            prepare_amazon(
                {"Electronics": args.electronics, "Home_and_Kitchen": args.home},
                args.output,
                args.per_class_category,
            )
        )
    elif cmd in ("ood", "behavior-test"):
        from .extra import evaluate_external

        result = evaluate_external(
            args.run,
            args.input,
            args.resource,
            "behavior" if cmd == "behavior-test" else "ood",
            cmd == "behavior-test",
        )
    elif cmd == "behavior-template":
        from .extra import behavior_template

        behavior_template(args.output)
        result = {
            "output": args.output,
            "status": "manual review required before scoring",
        }
    elif cmd == "audit-sample":
        from .extra import audit_sample

        audit_sample(args.run, args.output, args.limit)
        result = {"output": args.output}
    elif cmd == "audit-summary":
        from .extra import summarize_audit

        result = summarize_audit(args.run, args.input)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
