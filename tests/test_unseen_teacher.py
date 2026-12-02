import json
from pathlib import Path

import numpy as np

from teacher_attr.config import file_hash, fingerprint, load_config
from teacher_attr.generation import generation_spec, output_path, read_outputs
from teacher_attr.io import save_json, save_yaml, write_jsonl
from teacher_attr.research import POOLS
from teacher_attr.unseen_teacher import (
    evaluate_unseen_teacher,
    prepare_unseen_teacher,
    retrieval_metrics,
    unseen_test_rows,
)


def store_outputs(cfg, role, name, split, prompts, flagged=()):
    path = output_path(Path(cfg["run_dir"]), role, name, split)
    manifest = {"spec": generation_spec(cfg, role, name, split)}
    save_json(path.with_suffix(".meta.json"), manifest)
    write_jsonl(
        path,
        [
            {
                **row,
                "model_id": name,
                "response": f"Response from {name}",
                "quality_flags": ["test flag"] if row["prompt_id"] in flagged else [],
                "generation_fingerprint": fingerprint(manifest),
            }
            for row in prompts
        ],
    )


def test_unseen_teacher_reuses_distillation_and_aligns_one_matched_test_pool(tmp_path, monkeypatch):
    original = tmp_path / "original"
    raw = load_config("configs/research_qc_v3.yaml")
    original_config = tmp_path / "original.yaml"
    save_yaml(original_config, {**raw, "run_dir": str(original)})
    cfg = load_config(original_config)
    teachers = list(cfg["teachers"])
    hashes = {}
    for split in POOLS:
        prompts = [
            {
                "prompt_id": f"{split}-{i}",
                "source_dataset": "example",
                "prompt": f"{split} {i}",
                "split": split,
            }
            for i in range(2)
        ]
        path = original / "prompts" / f"{split}.jsonl"
        write_jsonl(path, prompts)
        hashes[split] = file_hash(path)
        if split.startswith("distill_"):
            for name in teachers:
                store_outputs(cfg, "teachers", name, split, prompts)
        else:
            write_jsonl(
                original / "pairs" / f"{split}.jsonl",
                [
                    {
                        **row,
                        "student_id": name,
                        "true_teacher": model["teacher"],
                        "student_response": name,
                        "teacher_responses": {teacher: teacher for teacher in teachers},
                    }
                    for row in prompts
                    for name, model in cfg["students"].items()
                ],
            )
    subset = original / "prompts/nested_subsets.json"
    save_json(subset, {"5000": ["distill_train-0", "distill_train-1"]})
    save_json(
        original / "prompts/manifest.json",
        {"sha256": hashes, "nested_subsets_sha256": file_hash(subset)},
    )
    save_json(
        original / "pairs/manifest.json",
        {
            "teacher_ids": teachers,
            "outputs_sha256": {},
            "sha256": {
                split: file_hash(original / "pairs" / f"{split}.jsonl")
                for split in ("train", "val", "test")
            },
        },
    )

    result = prepare_unseen_teacher(
        cfg, tmp_path / "variant", "new", "example/model", "0" * 40, [r"\bnew-model\b"]
    )
    variant = load_config(result["config"])
    assert variant["research"]["student"] == cfg["research"]["student"]
    for name in teachers:
        assert read_outputs(variant, "teachers", name, "distill_train") == read_outputs(
            cfg, "teachers", name, "distill_train"
        )
    assert json.loads((original / "experiment.json").read_text(encoding="utf-8")) == cfg
    name = next(name for name, model in variant["students"].items() if model["teacher"] == "new")
    assert variant["students"][name]["identity_patterns"] == [r"\bnew-model\b"]
    store_outputs(variant, "teachers", "new", "test", prompts)
    store_outputs(variant, "students", name, "test", prompts, flagged={"test-1"})
    _, rows, candidates, excluded = unseen_test_rows(variant, cfg)
    assert candidates == [*teachers, "new"]
    assert excluded == ["test-1"]
    assert len(rows) == len(candidates)
    assert {r["prompt_id"] for r in rows} == {"test-0"}
    assert all(list(r["teacher_responses"]) == candidates for r in rows)

    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"mock checkpoint")
    cosine = np.eye(len(candidates))

    def encoder_scores(reference, checkpoint_path, test_rows, test_teachers, methods):
        assert reference == cfg
        assert checkpoint_path == checkpoint
        assert test_rows == rows and test_teachers == candidates
        return {name: cosine for name in ("frozen_cosine", "generic_cosine") if name in methods}

    def bertscore_scores(reference, test_rows, test_teachers, out, *, overflow):
        assert reference == cfg
        assert test_rows == rows and test_teachers == candidates
        save_json(out / "bertscore_token_audit.json", {"overflow_policy": overflow})
        return cosine, {"overflow_policy": overflow}

    monkeypatch.setattr("teacher_attr.unseen_teacher.unseen_encoder_scores", encoder_scores)
    monkeypatch.setattr("teacher_attr.paper_scoring.bertscore_matching", bertscore_scores)
    report = evaluate_unseen_teacher(
        variant,
        original_config,
        checkpoint,
        name="extra_baselines",
        methods=("frozen_cosine", "generic_cosine", "bow", "bertscore"),
        bertscore_overflow="truncate",
    )
    assert set(report["methods"]) == {"frozen_cosine", "generic_cosine", "bow", "bertscore"}
    assert report["bertscore"]["overflow_policy"] == "truncate"
    out = Path(variant["run_dir"]) / "evaluations/extra_baselines"
    assert (out / "predictions.jsonl").is_file()
    assert (out / "bertscore_token_audit.json").is_file()
    assert not (out.parent / "unseen_teacher").exists()


def test_retrieval_reports_false_new_assignments_separately():
    teachers = ["a", "b", "new"]
    rows = [{"true_teacher": t, "prompt_id": "same"} for t in teachers]
    scores = np.array([[0.7, 0.1, 0.9], [0.1, 0.8, 0.2], [0.3, 0.4, 0.9]])
    report = retrieval_metrics(scores, rows, teachers, 7, 13)
    assert report["accuracy"] == 2 / 3
    assert report["known_expanded_candidates"]["rate"] == 0.5
    assert report["unseen_expanded_candidates"]["rate"] == 1.0
    assert report["known_false_unseen_rate"]["rate"] == 0.5
    assert report["known_original_candidates"]["rate"] == 1.0
