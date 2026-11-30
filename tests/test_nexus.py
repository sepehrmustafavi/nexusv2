"""Offline structural/integration tests. Random tiny models are never research results."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from transformers import (
    BertConfig,
    BertModel,
    BertTokenizerFast,
    DebertaV2Config,
    DebertaV2Model,
    RobertaConfig,
    RobertaModel,
)

from nexus.config import CORE_VARIANTS, DATASETS, SEEDS, Run, evaluation_plan
from nexus.data import Collate, tokenize_row, parse_absa
from nexus.knowledge import Knowledge, convert_senticnet
from nexus.model import Nexus
from nexus.metrics import compute, choose_threshold
from nexus.util import write_json, write_jsonl, sha256, read_json, read_jsonl


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


@pytest.fixture
def assets(tmp_path):
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "the",
        "food",
        "service",
        "was",
        "good",
        "bad",
        "not",
        "very",
        "but",
        ".",
        "excellent",
        "awful",
    ]
    vocabfile = tmp_path / "vocab.txt"
    vocabfile.write_text("\n".join(vocab))
    tokenizer = BertTokenizerFast(vocab_file=str(vocabfile), do_lower_case=True)
    kgfile = tmp_path / "knowledge.json"
    write_json(
        kgfile,
        dict(
            source="fixture",
            version="test-only",
            fields=["polarity", "other"],
            entries={"good": [0.8, None], "bad": [-0.8, 0.0], "very_good": [1.0, 0.5]},
        ),
    )
    kg = Knowledge(kgfile)
    return tokenizer, kg


def tiny(kind="bert"):
    common = dict(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=600,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )
    if kind == "deberta":
        return DebertaV2Model(DebertaV2Config(**common, relative_attention=False))
    if kind == "roberta":
        return RobertaModel(RobertaConfig(**common, pad_token_id=0))
    return BertModel(BertConfig(**common))


def row(
    tokenizer,
    kg,
    text="the food was very good but service was bad",
    label=2,
    target=None,
    i=0,
):
    return tokenize_row(
        dict(id=str(i), group=str(i), text=text, label=label, target=target),
        tokenizer,
        kg,
        32,
        32,
    )


def test_plan_counts_and_unique_keys():
    plan = evaluation_plan()
    assert len(plan["runs"]) == 72 and not plan["external"]
    keys = [
        Run(**{k: v for k, v in r.items() if k != "group"}).key for r in plan["runs"]
    ]
    assert len(set(keys)) == 72
    main = [r for r in plan["runs"] if r["group"] != "ablation"]
    assert {(r["dataset"], r["variant"], r["seed"]) for r in main} == {
        (dataset, variant, seed)
        for dataset in DATASETS
        for variant in CORE_VARIANTS
        for seed in SEEDS
    }
    assert all(r["model"] == "deberta" and r["adaptation"] == "lora" for r in main)
    assert len(evaluation_plan(True)["runs"]) == 84
    assert len(evaluation_plan(include_roberta=True)["runs"]) == 99
    assert len(evaluation_plan(include_flex=True)["runs"]) == 84
    assert len(evaluation_plan(include_senticvec=True)["external"]) == 6


def test_grounding_missingness_visibility_occurrences(assets):
    tok, kg = assets
    r = row(tok, kg)
    assert [r["concept"] for r in r["records"]] == ["very_good", "bad"]
    assert r["records"][0]["positions"]
    r = row(tok, kg, "good good not good")
    assert len(r["records"]) == 3
    r = row(tok, kg, "bad")
    assert r["records"][0]["available"] == [True, True]  # neutral != missing
    r = tokenize_row(
        dict(id="a", group="a", text="the food was good", label=0, target=None),
        tok,
        kg,
        5,
        32,
    )
    assert not r["records"]  # truncated tail cannot leak knowledge


def test_target_window_preserves_offset(assets):
    tok, kg = assets
    text = "the " * 20 + "food was bad"
    start = text.index("food")
    r = tokenize_row(
        dict(id="a", group="a", text=text, label=0, target=[start, start + 4]),
        tok,
        kg,
        8,
        32,
    )
    assert any(r["target_mask"]) and len(r["input_ids"]) <= 8
    assert any(x["concept"] == "bad" for x in r["records"])


@pytest.mark.parametrize("kind", ["bert", "deberta", "roberta"])
@pytest.mark.parametrize("policy", ["lora", "flex", "dora"])
def test_adaptation_gradient_boundaries(kind, policy, assets):
    tok, kg = assets
    cfg = Run(
        "mams",
        adaptation=policy,
        rank=2,
        alpha=4,
        query_dim=8,
        knowledge_dim=4,
        precision="fp32",
    )
    model = Nexus(tiny(kind), 3, 2, cfg)
    batch = Collate(tok.pad_token_id, 2)([row(tok, kg, target=[4, 8])])
    out = model(batch)
    out["logits"].sum().backward()
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    if policy == "flex":
        assert any("embeddings." in n for n in names)
        assert any("encoder.layer.1." in n for n in names)
        assert not any("encoder.layer.0." in n for n in names)
    else:
        assert all("lora_" in n for n in names if n.startswith("backbone."))
    assert any(p.grad is not None for p in model.new_parameters())


def test_additivity_bound_empty_set_and_interventions(assets):
    tok, kg = assets
    cfg = Run("mams", adaptation="frozen", query_dim=8, knowledge_dim=4)
    model = Nexus(tiny(), 3, 2, cfg).eval()
    with torch.no_grad():
        model.value.weight.normal_()
    b = Collate(0, 2)([row(tok, kg), row(tok, kg, "the food was the")])
    state = model.encode(b)
    out = model(b, state=state)
    assert torch.allclose(
        out["logits"], out["text_logits"] + out["contributions"].sum(1)
    )
    assert torch.all(out["correction"].abs() <= cfg.bound * out["eta"][:, None] + 1e-6)
    assert not out["contributions"][1].any()
    empty = model(b, state=state, keep=torch.zeros_like(b["present"]))
    assert torch.equal(empty["logits"], out["text_logits"])
    keep = b["present"].clone()
    keep[:, 0] = False
    removed = out["logits"] - out["contributions"][:, 0]
    recomputed = model(b, state=state, keep=keep)
    assert torch.equal(recomputed["text_logits"], out["text_logits"])
    assert torch.allclose(recomputed["alpha"][0].sum(), torch.tensor(1.0))
    assert not torch.allclose(removed[0], recomputed["logits"][0])


def test_dropout_and_multilabel(assets):
    tok, kg = assets
    cfg = Run(
        "goemotions",
        adaptation="frozen",
        query_dim=8,
        knowledge_dim=4,
        set_dropout=0.99999,
    )
    model = Nexus(tiny(), 28, 2, cfg).train()
    b = Collate(0, 2, True)([row(tok, kg, label=[1] + [0] * 27)])
    out = model(b)
    assert out["logits"].shape == (1, 28) and out["eta"].item() == 0
    torch.nn.functional.binary_cross_entropy_with_logits(
        out["logits"], b["labels"]
    ).backward()
    model.eval()
    assert model(b)["eta"].item() > 0


def test_convert_data_only_no_execution(tmp_path):
    p = tmp_path / "kg.py"
    p.write_text(
        "senticnet = {'good': ['0.1','0.2','0.3','0.4','a','b','positive','0.8']}\n"
    )
    out = tmp_path / "kg.json"
    convert_senticnet(p, out, "8")
    assert Knowledge(out).raw["entries"]["good"] == [0.8, 0.1, 0.2, 0.3, 0.4]
    p.write_text(
        "senticnet={}\n"
        "senticnet['good'] = [0.1,0.2,0.3,0.4,'a','b','positive',0.8]\n"
        "senticnet[':'-d'] = [1,0,0,0,'a','b','positive',1]\n"
        "senticnet['] ='] = [0,0,0,0,'a','b','neutral',0]\n"
    )
    convert_senticnet(p, out, "8")
    assert read_json(out)["entries"][":'-d"] == [1, 1, 0, 0, 0]
    assert read_json(out)["entries"]["] ="] == [0, 0, 0, 0, 0]
    p.write_text("senticnet = __import__('os').system('false')")
    with pytest.raises((ValueError, TypeError)):
        convert_senticnet(p, out, "8")


def test_absa_parser_conflict_and_offsets(tmp_path):
    p = tmp_path / "data.xml"
    p.write_text(
        '<sentences><sentence id="1"><text>good food</text><aspectTerms>'
        '<aspectTerm term="food" from="5" to="9" polarity="positive"/>'
        '<aspectTerm term="food" from="5" to="9" polarity="conflict"/>'
        "</aspectTerms></sentence></sentences>"
    )
    rows, removed = parse_absa(p, "train")
    assert len(rows) == 1 and removed == 1 and rows[0]["label"] == 2


def make_prepared(tmp_path, assets):
    tok, kg = assets
    path = tmp_path / "prepared"
    path.mkdir()
    base = tmp_path / "backbone"
    tiny().save_pretrained(base)
    tok.save_pretrained(path / "tokenizer")
    files = {}
    for split, n in [("train", 9), ("dev", 5), ("test", 6)]:
        rows = [
            row(
                tok,
                kg,
                "the food was good" if i % 2 else "the food was bad",
                label=2 if i % 2 else 0,
                i=i,
            )
            for i in range(n)
        ]
        write_jsonl(path / f"{split}.jsonl", rows)
        files[split] = sha256(path / f"{split}.jsonl")
    write_json(
        path / "manifest.json",
        dict(
            dataset="mams",
            model="deberta",
            model_id=str(base),
            model_revision=None,
            fields=kg.fields,
            max_records=32,
            files=files,
            knowledge_sha256=kg.sha,
            label_names=["negative", "neutral", "positive"],
        ),
    )
    return path


def test_end_to_end_resume_matches_uninterrupted(tmp_path, assets):
    from nexus.train import train, test_run

    path = make_prepared(tmp_path, assets)
    cfg = Run(
        "mams",
        adaptation="lora",
        rank=2,
        alpha=4,
        query_dim=8,
        knowledge_dim=4,
        epochs=2,
        batch=2,
        accumulation=2,
        eval_batch=3,
        precision="fp32",
        checkpoint_steps=1,
    )
    uninterrupted = train(cfg, path, tmp_path / "full")
    resumed = train(cfg, path, tmp_path / "resume", max_updates=2)
    assert not (resumed / "finished.json").exists()
    resumed = train(cfg, path, tmp_path / "resume")
    a = torch.load(uninterrupted / "last.pt", weights_only=False, map_location="cpu")
    b = torch.load(resumed / "last.pt", weights_only=False, map_location="cpu")
    assert a["state"]["step"] == b["state"]["step"]
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name]), name
    assert not (resumed / "test_metrics.json").exists()
    metrics = test_run(resumed)
    assert 0 <= metrics["macro_f1"] <= 1
    from nexus.diagnostics import diagnose, benchmark

    out = diagnose(resumed, limit=3, repeats=1)
    assert read_json(out / "summary.json")["max_empty_set_error"] == 0
    detail = read_json(out / "summary.json")
    assert detail["utility"]["bound_violation_count"] == 0
    assert detail["deletion"]
    assert read_json(resumed / "finished.json")["sessions"] == 2
    assert read_json(uninterrupted / "finished.json")["sessions"] == 1
    assert len(benchmark(resumed, batches=(1,), repetitions=2, warmup=1)) == 1
    from nexus.extra import benchmark_end_to_end

    # More repetitions than test rows must still produce exactly the requested
    # measured forwards after warmup, without empty/NaN timing summaries.
    timing = benchmark_end_to_end(resumed, assets[1].path, repetitions=8, prepared=path)
    assert timing["repetitions"] == 8 and timing["median_ms"] > 0
    from nexus.report import collect, paired_compare

    test_run(uninterrupted)
    report = collect(tmp_path / "resume", tmp_path / "reports")
    assert report["evaluated_runs"] == 1
    comparison = paired_compare(
        [resumed], [uninterrupted], tmp_path / "stats.json", draws=10
    )
    assert comparison["difference_a_minus_b"] == 0


def test_metrics_full_inventory_and_threshold():
    y = np.array([[1, 0], [0, 1], [1, 1]])
    p = np.array([[0.8, 0.1], [0.1, 0.8], [0.7, 0.7]])
    t = choose_threshold(y, p)
    assert compute(y, p, True, t)["micro_f1"] == 1
    result = compute([0, 0], np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1]]))
    assert result["macro_f1"] == pytest.approx(1 / 3)


def test_behavior_template_offsets(tmp_path):
    from nexus.extra import behavior_template

    p = tmp_path / "behavior.jsonl"
    behavior_template(p)
    assert len(read_jsonl(p)) == 200
    for r in read_jsonl(p):
        assert r["text"][r["target"][0] : r["target"][1]] in ("food", "service")
        assert not r["reviewed"]


def test_senticvec_model_and_resume(tmp_path):
    from nexus.senticvec import run_senticvec, test_senticvec, benchmark_senticvec

    p = tmp_path / "sv"
    p.mkdir()
    files = {}
    for split in ("train", "dev", "test"):
        rows = [
            dict(
                id=str(i),
                group=str(i),
                label=i % 3,
                pos=[1, 2],
                features=[[0.1] * 38] * 2,
            )
            for i in range(6)
        ]
        write_jsonl(p / f"{split}.jsonl", rows)
        files[split] = sha256(p / f"{split}.jsonl")
    write_json(
        p / "manifest.json", dict(protocol=dict(dataset="tweet_eval"), files=files)
    )
    root = run_senticvec(p, tmp_path / "external", max_updates=1)
    assert not (root / "finished.json").exists()
    root = run_senticvec(p, tmp_path / "external")
    assert "macro_f1" in test_senticvec(root)
    timing = benchmark_senticvec(root, repetitions=2, batches=(1,), warmup=1)
    assert timing[0]["median_ms"] > 0 and timing[0]["device"] == "cpu"
    assert read_json(root / "finished.json")["sessions"] == 2


@pytest.mark.parametrize("task", ["imdb", "sst5", "tweet_eval", "goemotions"])
def test_hf_dataset_adapters_without_network(task, monkeypatch):
    import datasets
    import huggingface_hub
    from nexus.data import load_raw

    class API:
        def dataset_info(self, *args):
            return type("Info", (), {"sha": "fixture-only-sha"})()

    monkeypatch.setattr(huggingface_hub, "HfApi", API)

    def load(*args, **kwargs):
        assert kwargs["revision"] == "fixture-only-sha"
        data = {}
        for split, n in [("train", 60), ("validation", 6), ("test", 6)]:
            if task == "imdb" and split == "validation":
                continue
            data[split] = [
                dict(
                    text=f"{split} sample {i}",
                    label=i % 2,
                    labels=[i % 27, 27] if i % 3 == 0 else [i % 27],
                )
                for i in range(n)
            ]
        return data

    monkeypatch.setattr(datasets, "load_dataset", load)
    data, meta = load_raw(task)
    assert set(data) == {"train", "dev", "test"}
    assert meta["revision"] == "fixture-only-sha"
    if task == "goemotions":
        assert (
            len(data["train"][0]["label"]) == 28 and sum(data["train"][0]["label"]) == 2
        )
    if task == "imdb":
        assert meta["cross_split_duplicate_text_groups"]["train:dev"] == 0


def test_raw_absa_adapters_and_grouped_split(tmp_path):
    from nexus.data import load_raw

    for split in ("train", "val", "test"):
        xml = (
            "<sentences>"
            + "".join(
                f'<sentence id="{i}"><text>{split} {i} good food</text><aspectTerms>'
                f'<aspectTerm term="food" from="{len(split) + len(str(i)) + 7}" to="{len(split) + len(str(i)) + 11}" polarity="positive"/>'
                "</aspectTerms></sentence>"
                for i in range(30)
            )
            + "</sentences>"
        )
        (tmp_path / f"{split}.xml").write_text(xml)
    for task in ("mams", "semeval14"):
        data, meta = load_raw(task, tmp_path)
        assert (
            data["dev"] and meta["cross_split_duplicate_text_groups"]["train:dev"] == 0
        )


@pytest.mark.parametrize(
    "variant",
    [
        "text",
        "static",
        "nexus",
        "no_gate",
        "uniform",
        "unbounded",
        "no_dropout",
        "context_free",
    ],
)
def test_all_architecture_arms(variant, assets):
    tok, kg = assets
    cfg = Run(
        "mams", variant=variant, adaptation="frozen", query_dim=8, knowledge_dim=4
    )
    model = Nexus(tiny(), 3, 2, cfg).eval()
    batch = Collate(0, 2)([row(tok, kg)])
    out = model(batch)
    assert torch.isfinite(out["logits"]).all()
    if variant == "text":
        assert torch.equal(out["logits"], out["text_logits"])
    if variant == "no_gate":
        assert torch.equal(out["gates"], torch.ones_like(out["gates"]))
    if variant == "uniform":
        p = out["present"][0]
        assert torch.allclose(
            out["alpha"][0, p], torch.full((int(p.sum()),), 1 / p.sum())
        )


def test_punctuation_does_not_form_phrase(assets):
    tok, kg = assets
    r = row(tok, kg, "very. good")
    assert [x["concept"] for x in r["records"]] == ["good"]


def test_plan_resolves_and_ablations_inherit(tmp_path):
    from nexus.experiment import resolved_plan, selection_key
    from nexus.util import source_hash

    for row in evaluation_plan()["runs"]:
        if row["group"] == "ablation":
            continue
        cfg = Run(**{k: v for k, v in row.items() if k != "group"})
        write_json(
            tmp_path / (selection_key(cfg) + ".json"),
            dict(
                config=dict(cfg.dict(), lr=0.0002),
                data_sha256="fixture",
                code_sha256=source_hash(),
            ),
        )
    plan = resolved_plan(tmp_path)
    assert len(plan["runs"]) == 72 and plan["hyperparameters_selected"]
    assert all(r["lr"] == 0.0002 and "key" in r for r in plan["runs"])
    selected_file = tmp_path / (selection_key(Run("imdb", variant="text")) + ".json")
    changed = read_json(selected_file)
    changed["config"]["bound"] = 999
    write_json(selected_file, changed)
    with pytest.raises(ValueError, match="fixed settings"):
        resolved_plan(tmp_path)
    changed["code_sha256"] = "old-code"
    write_json(selected_file, changed)
    with pytest.raises(ValueError, match="source differs"):
        resolved_plan(tmp_path)


def test_amazon_deterministic_sampling_and_counts(tmp_path):
    from nexus.extra import prepare_amazon

    files = {}
    for category in ("Electronics", "Home_and_Kitchen"):
        p = tmp_path / (category + ".jsonl")
        write_jsonl(
            p,
            [
                dict(
                    title="",
                    text=f"{category} review {i}",
                    rating=1 if i % 2 else 5,
                    timestamp=1650000000000,
                    parent_asin=str(i),
                )
                for i in range(20)
            ],
        )
        files[category] = p
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    prepare_amazon(files, a, 2)
    prepare_amazon(files, b, 2)
    assert a.read_bytes() == b.read_bytes() and len(read_jsonl(a)) == 8


def test_guard_on_modified_prepared_data(tmp_path, assets):
    from nexus.data import load_prepared

    p = make_prepared(tmp_path, assets)
    with (p / "train.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Corrupt"):
        load_prepared(p)


def test_text_arm_does_not_execute_knowledge(assets):
    tok, kg = assets
    cfg = Run("mams", variant="text", adaptation="frozen", query_dim=8, knowledge_dim=4)
    model = Nexus(tiny(), 3, 2, cfg).eval()
    assert not hasattr(model, "project")
    b = Collate(0, 2, use_knowledge=False)([row(tok, kg)])
    assert not b["present"].any()
    b["attributes"].fill_(float("nan"))
    assert torch.isfinite(model(b)["logits"]).all()


def test_tuning_reuses_finished_trial_without_test_scoring(
    tmp_path, assets, monkeypatch
):
    from nexus.experiment import tune, selection_key
    import nexus.train as training

    path = make_prepared(tmp_path, assets)
    cfg = Run(
        "mams",
        adaptation="lora",
        rank=2,
        alpha=4,
        query_dim=8,
        knowledge_dim=4,
        epochs=1,
        batch=4,
        accumulation=1,
        precision="fp32",
        checkpoint_steps=1,
    )

    def forbid(*args, **kwargs):
        raise AssertionError("HPO must not score test")

    monkeypatch.setattr(training, "test_run", forbid)
    result = tune(cfg, path, tmp_path / "hpo", tmp_path / "selections")
    assert len(result["trials"]) == 2
    assert (tmp_path / "selections" / (selection_key(cfg) + ".json")).exists()
    assert not list((tmp_path / "hpo").rglob("test_predictions.jsonl"))
    selected = replace(cfg, lr=result["config"]["lr"])
    selected_path = training.train(selected, path, tmp_path / "hpo")
    assert str(selected_path) in [trial["path"] for trial in result["trials"]]


@pytest.mark.parametrize("variant", ["context_free", "nexus"])
def test_context_ablation_blocks_both_context_inputs(variant, assets):
    tok, kg = assets
    cfg = Run(
        "mams", variant=variant, adaptation="frozen", query_dim=8, knowledge_dim=4
    )
    model = Nexus(tiny(), 3, 2, cfg).eval()
    with torch.no_grad():
        model.value.weight.fill_(0.7)
    batch = Collate(0, 2)([row(tok, kg)])
    h, q, text = model.encode(batch)
    a = model(batch, state=(h, q, text))
    b = model(batch, state=(h + 10, q - 10, text))
    if variant == "context_free":
        assert not hasattr(model, "rq") and not hasattr(model, "rs")
        for key in ("alpha", "gates", "contributions", "logits"):
            assert torch.equal(a[key], b[key])
    else:
        assert not torch.allclose(a["gates"], b["gates"])


def test_measured_utility_and_margin_guarantee():
    from nexus.analysis import utility_summary

    traces = [
        dict(
            id="a",
            label=1,
            text_logits=[0.1, 0],
            logits=[0, 0.1],
            eta=0.1,
            coverage=0.2,
        ),
        dict(
            id="b",
            label=0,
            text_logits=[0.1, 0],
            logits=[0, 0.1],
            eta=0.1,
            coverage=0.3,
        ),
        dict(id="c", label=0, text_logits=[3, 0], logits=[3, 0], eta=0, coverage=0),
    ]
    for trace in traces:
        trace.update(reconstruction_error=0, empty_set_error=0)
    result = utility_summary(traces, False, bound=2)
    assert result["corrected"] == result["harmed"] == result["unchanged"] == 1
    assert result["margin_condition_count"] == 1
    assert (
        result["bound_violation_count"] == result["margin_preservation_violations"] == 0
    )
    traces[2]["logits"] = [0, 3]
    invalid = utility_summary(traces, False, bound=2)
    assert (
        invalid["bound_violation_count"]
        == invalid["margin_preservation_violations"]
        == 1
    )


def test_multilabel_utility_counts_binary_decisions():
    from nexus.analysis import utility_summary

    result = utility_summary(
        [
            dict(
                label=[1, 0, 0],
                text_logits=[-1, -1, -3],
                logits=[1, 1, -3],
                eta=0.5,
                coverage=0.2,
                reconstruction_error=0,
                empty_set_error=0,
            )
        ],
        True,
        bound=4,
    )
    assert result["total_decisions"] == 3
    assert result["corrected"] == result["harmed"] == 1
    assert result["examples_with_any_label_change"] == 1

    assert result["threshold_margin_condition_count"] == 1
    assert result["threshold_margin_preservation_violations"] == 0


def test_multilabel_deletion_targets_and_cohort_weighting():
    from nexus.analysis import deletion_summary, multilabel_deletion_targets

    targets = multilabel_deletion_targets(np.array([1.1, 2.0, 0.3]), 0.75)
    assert targets == {
        "top_logit": [1],
        "predicted_active": [0, 1],
        "nearest_threshold": [0],
    }
    assert (
        multilabel_deletion_targets(np.array([-2, -1]), 0.75)["predicted_active"] == []
    )
    curves = [
        dict(
            id=i,
            class_id=c,
            label_scope=scope,
            order=o,
            fraction=0.5,
            fixed_effect=x,
            recomputed_effect=x,
        )
        for i, c, scope, o, x in [
            ("a", 0, "predicted_active", "random0", 0),
            ("a", 0, "predicted_active", "random1", 2),
            ("a", 1, "predicted_active", "random0", 3),
            ("a", 0, "nearest_threshold", "random0", 0),
            ("b", 1, "predicted_active", "random0", 4),
        ]
    ]
    result = deletion_summary(curves, [dict(id=i, records=[1]) for i in ("a", "b")])
    active = [r for r in result if r["label_scope"] == "predicted_active"]
    assert all(r["mean"] == 3 and r["label_decisions"] == 3 for r in active)


def test_deletion_averages_repeats_before_examples_and_excludes_empty():
    from nexus.analysis import deletion_summary

    curves = [
        dict(id=i, order=o, fraction=0.5, fixed_effect=x, recomputed_effect=x)
        for i, o, x in [
            ("a", "random0", 0),
            ("a", "random1", 2),
            ("b", "random0", 3),
            ("empty", "random0", 100),
        ]
    ]
    result = deletion_summary(
        curves,
        [
            dict(id="a", records=[1]),
            dict(id="b", records=[1]),
            dict(id="empty", records=[]),
        ],
    )
    assert all(r["mean"] == 2 and r["examples"] == 2 for r in result)
    assert all(r["sample_sd"] == pytest.approx(np.sqrt(2)) for r in result)


def test_frozen_plan_rejects_changed_data_and_source(tmp_path):
    from nexus.experiment import validate_selection
    from nexus.util import source_hash

    write_json(tmp_path / "manifest.json", {"fixture": 1})
    row = dict(
        selection=dict(
            code_sha256=source_hash(), data_sha256=sha256(tmp_path / "manifest.json")
        )
    )
    validate_selection(row, tmp_path)
    write_json(tmp_path / "manifest.json", {"fixture": 2})
    with pytest.raises(ValueError, match="data differ"):
        validate_selection(row, tmp_path)
    row["selection"]["code_sha256"] = "wrong"
    with pytest.raises(ValueError, match="source differs"):
        validate_selection(row, tmp_path)


def test_report_selects_only_frozen_runs_and_exports_metrics(tmp_path):
    import csv
    from nexus.report import collect

    cfg = Run("goemotions")
    root = tmp_path / "runs"
    plan = dict(
        hyperparameters_selected=True,
        external=[],
        runs=[
            dict(
                cfg.dict(),
                key=cfg.key,
                selection=dict(
                    data_sha256="data", code_sha256="code", selection_sha256="selection"
                ),
            )
        ],
    )
    env = dict(python="fixture", gpu=[], cpu_count=1, packages={})
    protocol = dict(
        config=cfg.dict(),
        fingerprint="fp",
        environment=env,
        manifest_sha256="data",
        code_sha256="code",
        prepared=str(tmp_path / "absent"),
    )
    run = root / cfg.key
    write_json(run / "protocol.json", protocol)
    write_json(run / "finished.json", dict(fingerprint="fp"))
    write_json(
        run / "test_metrics.json",
        dict(
            fingerprint="fp",
            metrics=dict(
                pr_auc_macro=0.75, subset_accuracy=0.2, per_label_f1=[0.4, 0.6]
            ),
        ),
    )
    write_json(run / "end_to_end_latency.json", dict(median_ms=3, scope="end to end"))
    write_json(run / "ood_metrics.json", dict(metrics=dict(accuracy=0.5)))
    # An unselected HPO candidate must not enter the final table.
    write_json(root / "unselected" / "test_metrics.json", {"invalid": True})
    out = tmp_path / "reports"
    assert collect(root, out, plan)["evaluated_runs"] == 1
    with (out / "4.5_overall.csv").open() as f:
        result = list(csv.DictReader(f))[0]
    assert float(result["pr_auc_macro_mean"]) == 0.75
    assert float(result["subset_accuracy_mean"]) == 0.2
    assert len(read_json(out / "4.9_ood.json")) == 1
    assert "end to end" in (out / "4.7_latency.csv").read_text()
    assert "label_id" in (out / "4.3_per_label_f1.csv").read_text()
    assert not read_json(out / "inventory.json")["report_complete"]
    protocol["code_sha256"] = "different"
    write_json(run / "protocol.json", protocol)
    with pytest.raises(ValueError, match="data/code differ"):
        collect(root, out, plan)


def test_report_rejects_mixed_seed_protocols(tmp_path):
    from nexus.report import collect

    for seed, bound in [(11, 2), (29, 3)]:
        cfg = Run("mams", seed=seed, bound=bound)
        p = tmp_path / cfg.key
        write_json(
            p / "protocol.json",
            dict(
                config=cfg.dict(),
                environment=dict(python="fixture", gpu=[], cpu_count=1, packages={}),
                prepared="absent",
            ),
        )
        write_json(p / "finished.json", {})
        write_json(p / "test_metrics.json", dict(metrics=dict(macro_f1=0.5)))
    with pytest.raises(ValueError, match="Mixed"):
        collect(tmp_path, tmp_path / "reports")


def test_human_audit_requires_real_frozen_annotations(tmp_path, assets):
    from nexus.extra import audit_sample, summarize_audit

    prepared = make_prepared(tmp_path, assets)
    root = tmp_path / "run"
    write_json(root / "protocol.json", dict(prepared=str(prepared)))
    sample = tmp_path / "review.jsonl"
    audit_sample(root, sample, limit=3)
    with pytest.raises(ValueError, match="Actual annotator"):
        summarize_audit(root, sample)
    rows = read_jsonl(sample)
    for r in rows:
        r.update(
            annotator="fixture-reviewer",
            grounding_correct=True,
            contextually_relevant=False,
        )
    write_jsonl(sample, rows)
    result = summarize_audit(root, sample)
    assert (
        result["grounding_correct_rate"] == 1
        and result["contextually_relevant_rate"] == 0
    )
    rows[0]["text"] = "tampered"
    write_jsonl(sample, rows)
    with pytest.raises(ValueError, match="frozen grounding sample"):
        summarize_audit(root, sample)


def test_primary_comparisons_use_frozen_matched_family(tmp_path, monkeypatch):
    from nexus import report

    runs = tmp_path / "runs"
    plan = evaluation_plan()
    plan["hyperparameters_selected"] = True
    for spec in plan["runs"]:
        cfg = Run(**{k: v for k, v in spec.items() if k != "group"})
        spec["key"] = cfg.key
        spec["selection"] = dict(
            data_sha256=cfg.dataset, code_sha256="code", selection_sha256="selection"
        )
        if spec["group"] == "ablation":
            continue
        root = runs / cfg.key
        write_json(
            root / "protocol.json",
            dict(config=cfg.dict(), manifest_sha256=cfg.dataset, code_sha256="code"),
        )
        for name in ("finished.json", "test_metrics.json", "test_predictions.jsonl"):
            (root / name).touch()

    def compare(a, b, output, draws):
        assert len(a) == len(b) == 3 and draws == 10
        assert all("-nexus-" in p.name for p in a)
        assert all("-text-" in p.name or "-static-" in p.name for p in b)
        return {"paired_cluster_randomization_p": 0.01}

    monkeypatch.setattr(report, "paired_compare", compare)
    result = report.compare_primary(runs, plan, tmp_path / "comparisons", draws=10)
    adjusted = read_json(result["adjusted"])
    assert len(adjusted) == result["comparisons"] == 12
    assert {r["method_b"] for r in adjusted} == {"text", "static"}
    assert all(r["holm_adjusted_p"] == pytest.approx(0.12) for r in adjusted)
    a = next(runs.glob("imdb-deberta-static-lora-s11-*"))
    (a / "test_predictions.jsonl").unlink()
    with pytest.raises(ValueError, match="Missing selected test results"):
        report.compare_primary(runs, plan, tmp_path / "missing")
