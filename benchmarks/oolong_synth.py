"""Select and score OOLONG-Synth using its unlabelled source data."""

import hashlib
import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from pyarrow.parquet import ParquetFile

from benchmarks.vendor.oolong_synth import synth_process_response

DATASET = "oolongbench/oolong-synth"
REVISION = "49898a421f4b14f2c9cae084d2d270f930ff4c90"
PAPER = "https://arxiv.org/html/2512.24601v3"
EVALUATOR = "abertsch72/oolong@0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c"
INVENTORY = Path(__file__).with_name("oolong_synth_validation.json")
IDENTITY_COLUMNS = ("id", "dataset", "context_len", "task", "task_group", "answer_type")
SOLVER_COLUMNS = ("question", "context_window_text")
SCORER_COLUMNS = ("answer", "context_window_id")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Case:
    path: Path
    row_group: int
    row_number: int
    original_index: int
    identity: dict

    def metadata(self) -> dict:
        return {
            "case_id": self.identity["id"],
            "original_sample_index": self.original_index,
            "question_type": self.identity["task"],
            "task_group": self.identity["task_group"],
            "answer_type": self.identity["answer_type"],
            "source_path": str(self.path.resolve()),
            "row_group": self.row_group,
            "row_in_group": self.row_number,
        }

    def read_columns(self, columns: tuple[str, ...]) -> dict:
        table = ParquetFile(self.path).read_row_group(self.row_group, columns=columns)
        return table.slice(self.row_number, 1).to_pylist()[0]

    def evaluate(self, prediction: str | None, model: str) -> dict:
        row = self.identity | self.read_columns(SCORER_COLUMNS)
        evaluation = {
            "case_id": row["id"],
            "question_type": row["task"],
            "answer_type": row["answer_type"],
            "ground_truth_raw": row["answer"],
            "predicted_answer": prediction,
            "evaluator_version": EVALUATOR,
            "oolong_score": None,
            "parsed_answer": None,
            "answer_format_validity": None,
            "evaluation_status": "unscored",
        }
        scored = synth_process_response(row, prediction or "", model)
        evaluation["ground_truth"] = scored["answer"]
        if prediction is not None:
            evaluation.update(
                oolong_score=float(scored["score"]),
                parsed_answer=scored["attempted_parse"],
                parse_confidence=scored["parse_confidence"],
                answer_format_validity=scored["parse_confidence"] != "low",
                evaluation_status="scored",
            )
        return evaluation


def read_inputs(cases: list[Case]):
    for (path, row_group), members in groupby(cases, key=lambda case: (case.path, case.row_group)):
        table = ParquetFile(path).read_row_group(row_group, columns=SOLVER_COLUMNS)
        for case in members:
            row = table.slice(case.row_number, 1).to_pylist()[0]
            yield case, row["question"], row["context_window_text"]


def scan_dataset(
    dataset_path: Path, revision: str, split: str, subset: str, context_length: int
) -> tuple[list[Case], dict]:
    dataset_path = dataset_path.resolve()
    paths = sorted(dataset_path.glob(f"{split}-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No {split} Parquet shards found in {dataset_path}")

    distribution = json.loads(INVENTORY.read_text())
    pinned = (revision, split) == (distribution["revision"], distribution["split"])
    expected = {entry["name"]: entry for entry in distribution["files"]} if pinned else {}
    if pinned and set(expected) != {path.name for path in paths}:
        raise ValueError("The pinned validation split requires all seven official shards")
    index, selected, files = 0, [], []
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if pinned and digest != expected[path.name]["sha256"]:
            raise ValueError(f"Dataset SHA-256 differs from the pinned revision: {path.name}")
        parquet = ParquetFile(path)
        files.append(
            {
                "path": str(path),
                "rows": parquet.metadata.num_rows,
                "size_bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
        for group in range(parquet.num_row_groups):
            rows = parquet.read_row_group(group, columns=IDENTITY_COLUMNS).to_pylist()
            selected.extend(
                Case(path, group, offset, index + offset, row)
                for offset, row in enumerate(rows)
                if row["dataset"] == subset and row["context_len"] == context_length
            )
            index += len(rows)
    ids = [case.identity["id"] for case in selected]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Dataset group is empty or has duplicate case IDs")
    if pinned and (subset, context_length) == ("trec_coarse", 131072) and len(ids) != 50:
        raise ValueError("The pinned TREC-Coarse 131072 validation group must have 50 cases")
    manifest = {
        "dataset_name": DATASET,
        "dataset_revision": revision,
        "revision_verification": "verified_shard_sha256" if pinned else "caller_supplied_revision",
        "dataset_split": split,
        "dataset_subset": subset,
        "benchmark_context_length": context_length,
        "original_row_count": index,
        "source_files": files,
        "available_case_count": len(ids),
        "available_cases": [case.metadata() for case in selected],
        "paper_case_ids_verified": False,
        "selection_order": "lexicographic shard filename, then original parquet row order",
    }
    return selected, manifest


def case_manifest(case: Case, question: str, context: str, dataset: dict) -> dict:
    return {
        **{name: value for name, value in dataset.items() if name != "available_cases"},
        **case.metadata(),
        "context_sha256": sha256(context),
        "question_sha256": sha256(question),
        "context_characters": len(context),
        "context_bytes_utf8": len(context.encode("utf-8")),
    }
