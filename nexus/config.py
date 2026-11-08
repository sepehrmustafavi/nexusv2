from dataclasses import dataclass, asdict


DATASETS = {
    "imdb": dict(classes=2, multilabel=False, length=512),
    "sst5": dict(classes=5, multilabel=False, length=256),
    "tweet_eval": dict(classes=3, multilabel=False, length=256),
    "semeval14": dict(classes=3, multilabel=False, length=256),
    "mams": dict(classes=3, multilabel=False, length=256),
    "goemotions": dict(classes=28, multilabel=True, length=256),
}
MODELS = {"deberta": "microsoft/deberta-v3-base", "roberta": "FacebookAI/roberta-base"}
SEEDS = (11, 29, 47)
ABLATIONS = ("no_gate", "uniform", "unbounded", "no_dropout", "context_free")


@dataclass
class Run:
    dataset: str
    model: str = "deberta"
    variant: str = "nexus"
    adaptation: str = "lora"
    seed: int = 11
    lr: float = 0.0001
    head_lr: float = 0.001
    epochs: int = 10
    patience: int = 2
    batch: int = 8
    accumulation: int = 4
    eval_batch: int = 32
    warmup: float = 0.06
    weight_decay: float = 0.01
    new_l2: float = 0.000001
    rank: int = 16
    alpha: int = 32
    adapter_dropout: float = 0.05
    record_dropout: float = 0.1
    set_dropout: float = 0.1
    bound: float = 2.0
    knowledge_dim: int = 64
    query_dim: int = 128
    max_records: int = 32
    checkpoint_steps: int = 100
    precision: str = "bf16"
    # Model revisions are resolved to commit SHAs at preparation time.
    model_revision: str | None = None

    def __post_init__(self):
        if self.dataset not in DATASETS or self.model not in MODELS:
            raise ValueError("Unknown dataset/model")
        if self.variant not in ("text", "nexus", "static", *ABLATIONS):
            raise ValueError("Unknown architecture variant")
        if self.adaptation not in ("lora", "flex", "dora", "full", "frozen"):
            raise ValueError("Unknown adaptation policy")
        if (
            min(
                self.batch,
                self.accumulation,
                self.eval_batch,
                self.epochs,
                self.patience,
                self.max_records,
                self.checkpoint_steps,
            )
            < 1
        ):
            raise ValueError("Positive counts required")
        if self.bound <= 0 or self.lr <= 0 or self.head_lr <= 0:
            raise ValueError("Positive scale/learning rates required")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("Supported precision: fp32 or bf16")
        if not all(
            0 <= p < 1
            for p in (
                self.record_dropout,
                self.set_dropout,
                self.adapter_dropout,
                self.warmup,
            )
        ):
            raise ValueError("Probabilities must be in [0,1)")

    def dict(self):
        return asdict(self)

    @property
    def key(self):
        from .util import digest

        return f"{self.dataset}-{self.model}-{self.variant}-{self.adaptation}-s{self.seed}-{digest(self.dict())[:10]}"


def evaluation_plan(include_dora=False):
    runs = []
    for model, tasks in [
        ("deberta", list(DATASETS)),
        ("roberta", ["sst5", "mams", "goemotions"]),
    ]:
        for task in tasks:
            for variant in ("text", "nexus"):
                for seed in SEEDS:
                    runs.append(
                        dict(
                            group="overall",
                            **Run(task, model, variant, seed=seed).dict(),
                        )
                    )
    for task in ("mams", "goemotions"):
        for seed in SEEDS:
            runs.append(
                dict(group="fusion", **Run(task, variant="static", seed=seed).dict())
            )
            for variant in ABLATIONS:
                runs.append(
                    dict(
                        group="ablation", **Run(task, variant=variant, seed=seed).dict()
                    )
                )
            for variant in ("text", "nexus"):
                runs.append(
                    dict(
                        group="adaptation",
                        **Run(
                            task,
                            variant=variant,
                            adaptation="flex",
                            seed=seed,
                            lr=0.00002,
                        ).dict(),
                    )
                )
                if include_dora:
                    runs.append(
                        dict(
                            group="optional_dora",
                            **Run(
                                task, variant=variant, adaptation="dora", seed=seed
                            ).dict(),
                        )
                    )
    return {
        "protocol": "lean-v3",
        "runs": runs,
        "external": [
            {"dataset": task, "seed": seed, "method": "senticvec_paper_mlp"}
            for task in ("sst5", "tweet_eval")
            for seed in SEEDS
        ],
        "hpo_included": False,
    }
