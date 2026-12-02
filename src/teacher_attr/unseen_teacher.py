"""Evaluate frozen teacher retrieval on one additional controlled distillation lineage."""

from __future__ import annotations

import re
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

import numpy as np

from teacher_attr.baselines import matching_tfidf
from teacher_attr.config import file_hash, initialize_run, load_config
from teacher_attr.exclusions import training_exclusions
from teacher_attr.generation import output_path, read_outputs
from teacher_attr.io import load_jsonl, save_json, save_yaml, write_jsonl
from teacher_attr.metrics import classification_metrics, cluster_interval
from teacher_attr.pairs import align, load_pairs
from teacher_attr.prompts import verify_prompts
from teacher_attr.research import POOLS

UNSEEN_METHODS = {
    "trained_cosine",
    "tfidf_matching",
    "frozen_cosine",
    "generic_cosine",
    "bow",
    "bertscore",
}
ENCODER_METHODS = {"trained_cosine", "frozen_cosine", "generic_cosine"}


def prepare_unseen_teacher(cfg, destination, teacher, model, revision, identity_patterns=()):
    parent = initialize_run(cfg)
    manifest = verify_prompts(parent)
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(parent):
        raise ValueError("Choose a new run directory outside the original run")
    if teacher in cfg["teachers"] or any(m["hf_name"] == model for m in cfg["teachers"].values()):
        raise ValueError("Choose a teacher model outside the original candidate set")
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Supply the teacher model's pinned Hub commit SHA")
    for pattern in identity_patterns:
        re.compile(pattern, re.IGNORECASE)
    for split in POOLS:
        if file_hash(parent / "prompts" / f"{split}.jsonl") != manifest["sha256"][split]:
            raise ValueError(f"Original prompt pool changed: {split}")
    subset = parent / "prompts/nested_subsets.json"
    if file_hash(subset) != manifest["nested_subsets_sha256"]:
        raise ValueError("Original distillation prompt subset changed")

    raw = {**cfg, "run_dir": str(destination)}
    raw["research"] = {**cfg["research"]}
    raw["research"].pop("student_root", None)
    raw["research"].pop("split_seeds", None)
    exclusions = training_exclusions(cfg)
    raw["research"]["unseen_teacher"] = {
        "id": teacher,
        "original_run": str(parent),
        "original_teachers": list(cfg["teachers"]),
        "original_test_pairs_sha256": file_hash(parent / "pairs/test.jsonl"),
        "original_training_exclusions": exclusions["prompt_ids"] if exclusions else [],
    }
    raw["teachers"] = {
        **cfg["teachers"],
        teacher: {
            "hf_name": model,
            "revision": revision,
            "prompt_format": "chat",
            "model_class": "AutoModelForCausalLM",
        },
    }
    if identity_patterns:
        raw["teachers"][teacher]["identity_patterns"] = list(identity_patterns)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "run"
        config = stage / "unseen.yaml"
        save_yaml(config, raw)
        resolved = load_config(config)
        copytree(parent / "prompts", stage / "prompts")
        # The old teacher files are needed for the standard matched training QC.
        for split in ("distill_train", "distill_val"):
            for name in cfg["teachers"]:
                read_outputs(cfg, "teachers", name, split)
                source = output_path(parent, "teachers", name, split)
                target = output_path(stage, "teachers", name, split)
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(source, target)
                copy2(source.with_suffix(".meta.json"), target.with_suffix(".meta.json"))
        save_json(stage / "experiment.json", resolved)
        stage.rename(destination)
    return {"config": str(destination / "unseen.yaml"), "teacher": teacher}


def unseen_test_rows(cfg, reference):
    root = initialize_run(cfg)
    verify_prompts(root)
    spec = cfg["research"]["unseen_teacher"]
    teacher, known = spec["id"], spec["original_teachers"]
    ref_root = Path(reference["run_dir"])
    if list(reference["teachers"]) != known or any(
        reference["teachers"][name] != cfg["teachers"][name] for name in known
    ):
        raise ValueError("Reference candidate teachers differ from the original teachers")
    if file_hash(ref_root / "pairs/test.jsonl") != spec["original_test_pairs_sha256"]:
        raise ValueError("Reference run must have the original held-out test pairs")
    original = load_pairs(reference)
    student = next(name for name, model in cfg["students"].items() if model["teacher"] == teacher)
    fresh = {
        "teachers": read_outputs(cfg, "teachers", teacher, "test"),
        "students": read_outputs(cfg, "students", student, "test"),
    }
    known_responses = {r["prompt_id"]: r["teacher_responses"] for r in original["test"]}
    prompts = load_jsonl(root / "prompts/test.jsonl")
    excluded = {p["prompt_id"] for p in prompts} - known_responses.keys()
    excluded.update(
        r["prompt_id"]
        for outputs in fresh.values()
        for r in outputs
        if r["quality_flags"] or not r["response"].strip()
    )
    added = align(
        prompts,
        {teacher: fresh["teachers"]},
        {student: fresh["students"]},
        cfg["students"],
        excluded,
    )
    novel_responses = {r["prompt_id"]: r["teacher_responses"] for r in added}
    rows = [
        {
            **r,
            "teacher_responses": {
                **known_responses[r["prompt_id"]],
                **novel_responses[r["prompt_id"]],
            },
        }
        for r in [*original["test"], *added]
        if r["prompt_id"] in novel_responses
    ]
    return original, rows, [*known, teacher], sorted(excluded)


def retrieval_metrics(scores, rows, teachers, repeats, seed):
    labels = np.array([teachers.index(r["true_teacher"]) for r in rows])
    prompts = np.array([r["prompt_id"] for r in rows])
    novel = labels == len(teachers) - 1
    predicted = scores.argmax(axis=1)
    correct = predicted == labels
    result = classification_metrics(scores, labels, teachers)
    if not novel.any() or novel.all():
        raise ValueError("Expected both known and unseen student response rows")
    for key, values, subset in (
        ("known_expanded_candidates", correct, ~novel),
        ("unseen_expanded_candidates", correct, novel),
        ("known_false_unseen_rate", predicted == len(teachers) - 1, ~novel),
    ):
        result[key] = {
            "rate": float(values[subset].mean()),
            "ci95": cluster_interval(values[subset], prompts[subset], repeats, seed),
        }
    correct_four = scores[~novel, :-1].argmax(axis=1) == labels[~novel]
    result["known_original_candidates"] = {
        "rate": float(correct_four.mean()),
        "ci95": cluster_interval(correct_four, prompts[~novel], repeats, seed),
    }
    return result


def unseen_encoder_scores(reference, checkpoint, rows, teachers, methods):
    import torch
    from transformers import AutoTokenizer

    from teacher_attr.encoders import AttributionEncoder
    from teacher_attr.evaluation import encode_rows
    from teacher_attr.training import load_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores = {}
    if {"trained_cosine", "frozen_cosine"} & methods:
        model, tokenizer, payload = load_checkpoint(checkpoint, reference, device)
        enc = payload["encoder"]
        if "trained_cosine" in methods:
            if enc["objective"] == "classification":
                raise ValueError(
                    "Unseen-teacher retrieval requires a contrastively trained encoder"
                )
            scores["trained_cosine"] = encode_rows(
                model, tokenizer, rows, enc, teachers, device, projected=True
            )["cosine"]
        del model
        if "frozen_cosine" in methods:
            frozen = {**enc, "revision": payload.get("resolved_revision") or enc["revision"]}
            model = AttributionEncoder.pretrained(frozen, len(teachers)).to(device)
            scores["frozen_cosine"] = encode_rows(
                model, tokenizer, rows, frozen, teachers, device, projected=False
            )["cosine"]
            del model
    if "generic_cosine" in methods:
        generic = {
            **reference["encoder"],
            **reference["evaluation"]["generic_encoder"],
            "input_mode": "response",
        }
        model = AttributionEncoder.pretrained(generic, len(teachers)).to(device)
        tokenizer = AutoTokenizer.from_pretrained(generic["hf_name"], revision=generic["revision"])
        scores["generic_cosine"] = encode_rows(
            model, tokenizer, rows, generic, teachers, device, projected=False
        )["cosine"]
    return scores


def evaluate_unseen_teacher(
    cfg,
    reference_config,
    checkpoint,
    *,
    name="unseen_teacher",
    methods=("trained_cosine", "tfidf_matching"),
    bertscore_overflow="error",
):
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise ValueError("Evaluation name must be a safe lowercase identifier")
    methods = set(methods)
    if not methods or methods - UNSEEN_METHODS:
        raise ValueError(f"Choose evaluation methods from {', '.join(sorted(UNSEEN_METHODS))}")
    if bertscore_overflow not in {"error", "truncate"}:
        raise ValueError("Unknown BERTScore overflow policy")
    reference = load_config(reference_config)
    original, rows, teachers, excluded = unseen_test_rows(cfg, reference)
    out = Path(cfg["run_dir"]) / "evaluations" / name
    if out.exists():
        raise ValueError(f"Evaluation already exists: {out}")
    matched = {"train": original["train"], "test": rows}
    scores = {}
    if methods & ENCODER_METHODS:
        scores.update(unseen_encoder_scores(reference, checkpoint, rows, teachers, methods))
    if "tfidf_matching" in methods:
        scores["tfidf_matching"] = matching_tfidf(matched, teachers, train_teachers=teachers[:-1])
    if "bow" in methods:
        from teacher_attr.paper_baselines import bow_scores

        scores["bow"] = bow_scores(matched, teachers, train_teachers=teachers[:-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "evaluation"
        report = {
            "teacher_ids": teachers,
            "unseen_teacher": teachers[-1],
            "reference_checkpoint_sha256": file_hash(checkpoint),
            "reference_pair_sha256": {
                split: file_hash(Path(reference["run_dir"]) / "pairs" / f"{split}.jsonl")
                for split in original
            },
            "retained_prompts": len({r["prompt_id"] for r in rows}),
            "excluded_prompt_ids": excluded,
        }
        if "bertscore" in methods:
            from teacher_attr.paper_scoring import bertscore_matching

            scores["bertscore"], report["bertscore"] = bertscore_matching(
                reference, rows, teachers, stage, overflow=bertscore_overflow
            )
        report["methods"] = {
            method: retrieval_metrics(
                value, rows, teachers, cfg["evaluation"]["bootstrap_repeats"], cfg["seed"]
            )
            for method, value in scores.items()
        }
        save_json(stage / "metrics.json", report)
        write_jsonl(
            stage / "predictions.jsonl",
            (
                {
                    **{
                        key: r[key]
                        for key in ("prompt_id", "student_id", "true_teacher", "source_dataset")
                    },
                    "scores": {name: value[i].tolist() for name, value in scores.items()},
                }
                for i, r in enumerate(rows)
            ),
        )
        stage.rename(out)
    return report
