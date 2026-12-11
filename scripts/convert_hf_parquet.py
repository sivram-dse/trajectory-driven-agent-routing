"""Rebuild hotpot_train_v1.1.json (original HotpotQA JSON layout) from the official HuggingFace mirror (D-027).

The original host (curtis.ml.cmu.edu) no longer resolves. The `hotpotqa/hotpot_qa` dataset on HuggingFace,
config `distractor`, split `train`, holds the same 90,447 questions as parquet. This script only restructures:
  id -> _id;  supporting_facts {title[], sent_id[]} -> [[title, sent_id], ...];
  context {title[], sentences[][]} -> [[title, [sentences]], ...].
No text is altered. A provenance sidecar (<out>.source.json) records the source files and their SHA-256.

  python scripts/convert_hf_parquet.py data/raw_hf data/hotpot_train_v1.1.json
"""
import json, sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, "src")
from router.integrity import sha256_file

SOURCE = "https://huggingface.co/datasets/hotpotqa/hotpot_qa (config distractor, split train)"


def convert_row(r: dict) -> dict:
    sf, ctx = r["supporting_facts"], r["context"]
    if len(sf["title"]) != len(sf["sent_id"]) or len(ctx["title"]) != len(ctx["sentences"]):
        raise ValueError(f"{r['id']}: misaligned struct lists")
    return {"_id": r["id"], "answer": r["answer"], "question": r["question"],
            "supporting_facts": [[t, int(i)] for t, i in zip(sf["title"], sf["sent_id"])],
            "context": [[t, list(s)] for t, s in zip(ctx["title"], ctx["sentences"])],
            "type": r["type"], "level": r["level"]}


def main(src_dir: str, out: str) -> None:
    files = sorted(Path(src_dir).glob("train-*.parquet"))
    if not files:
        sys.exit(f"no train-*.parquet files in {src_dir}")
    rows = [convert_row(r) for f in files for r in pq.read_table(f).to_pylist()]
    Path(out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    prov = {"source": SOURCE, "converter": "scripts/convert_hf_parquet.py", "n_rows": len(rows),
            "parquet_files": {f.name: sha256_file(f) for f in files}, "output_sha256": sha256_file(out),
            "note": "Restructured from parquet; byte hash differs from the original CMU-hosted JSON."}
    Path(out + ".source.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
