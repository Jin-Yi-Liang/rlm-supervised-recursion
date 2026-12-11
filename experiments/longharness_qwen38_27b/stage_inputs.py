#!/usr/bin/env python3
"""Stage official model-visible contexts without copying any answer keys."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

TASKS = {
    "constraint-solving-search", "equivalent-program-pair-search",
    "outlier-memo-detection", "program-execution-tracing",
}

def stage(data: Path, target: Path) -> None:
    data, target = data.resolve(), target.absolute()
    if target.exists():
        raise FileExistsError(target)
    rows = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) != 200 or {(r["task"], int(r["index"])) for r in rows} != {
        (t, i) for t in TASKS for i in range(50)
    }:
        raise ValueError("Expected 200 official cases, four suites of 50")
    public_rows = []
    temporary = Path(tempfile.mkdtemp(prefix=".longharness-", dir=target.parent))
    try:
        for row in rows:
            task, index = row["task"], int(row["index"])
            allowed = Path("tasks") / task / "contexts" / f"sample-{index:05d}.md"
            src = data / allowed
            if row["context_path"] != str(allowed) or src.resolve() != data / allowed:
                raise ValueError(f"Unexpected context path for {task}/{index}")
            content = src.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != row["context_sha256"] or len(content) != row["context_bytes"]:
                raise ValueError(f"Context checksum or size mismatch: {allowed}")
            dest = temporary / allowed
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            public_rows.append(dict(task=task, index=index, context_path=str(allowed),
                                    context_bytes=len(content), context_sha256=digest))
        (temporary / "manifest.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in public_rows), encoding="utf-8"
        )
        temporary.chmod(0o755)
        os.rename(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(args.data, args.target)
