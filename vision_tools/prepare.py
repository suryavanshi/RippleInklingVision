"""Build a pinned, image-disjoint, short-answer Cauldron alignment subset."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import pyarrow as pa
from PIL import Image as PILImage
from transformers import AutoTokenizer

RECIPE = {"vqav2": 24000, "visual7w": 10000, "aokvqa": 10000,
          "ai2d": 2000, "textvqa": 10000, "docvqa": 8000, "chartqa": 2000}


def source_rows(source, info):
    # Local Parquet readers avoid fsspec/Arrow background I/O surviving interpreter
    # shutdown after an early streaming break (PyGILState_Release on Python 3.12).
    files = sorted(x for x in info["dataset_files"] if x.startswith(source + "/"))
    rng = random.Random(42)
    rng.shuffle(files)
    for filename in files:
        path = hf_hub_download("HuggingFaceM4/the_cauldron", filename, repo_type="dataset",
                               revision=info["dataset_revision"])
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=128, use_threads=False):
                rows = batch.to_pylist()
                rng.shuffle(rows)
                yield from rows


def verify_prepared(root, samples, val_total):
    train = [json.loads(x) for x in (root / "train.jsonl").read_text().splitlines()]
    val = [json.loads(x) for x in (root / "validation.jsonl").read_text().splitlines()]
    assert len(train) == samples and len(val) == val_total
    assert len({x["image_sha256"] for x in train + val}) == samples + val_total
    if "image_store" in train[0]:
        with pa.memory_map(str(root / "images.arrow"), "r") as mapping:
            table = pa.ipc.open_file(mapping).read_all()
            assert len(table) == samples + val_total and table["image_bytes"].null_count == 0
            assert all(table["sha256"][x["image_row"]].as_py() == x["image_sha256"] for x in train + val)
    else:
        image_names = {x.name for x in (root / "images").iterdir()}
        assert all(Path(x["image"]).name in image_names for x in train + val)


class ImageStoreWriter:
    def __init__(self, root):
        self.schema = pa.schema([("sha256", pa.string()), ("image_bytes", pa.binary())])
        self.writer = pa.ipc.new_file(str(Path(root) / "images.arrow"), self.schema)
        self.buffer, self.count = [], 0

    def append(self, digest, payload):
        index = self.count
        self.count += 1
        self.buffer.append({"sha256": digest, "image_bytes": payload})
        if len(self.buffer) >= 128:
            self.flush()
        return index

    def flush(self):
        if self.buffer:
            self.writer.write_batch(pa.RecordBatch.from_pylist(self.buffer, schema=self.schema))
            self.buffer.clear()

    def close(self):
        self.flush()
        self.writer.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--samples", type=int, default=500)
    a = p.parse_args()
    assert a.samples == 500 or 50000 <= a.samples <= 100000
    info = json.loads(Path("/work/inspect.json").read_text())
    root = Path(f"/work/data/{a.samples}")
    root.mkdir(parents=True, exist_ok=True)
    val_total = 50 if a.samples == 500 else 500
    if (root / "manifest.json").exists():
        verify_prepared(root, a.samples, val_total)
        print((root / "manifest.json").read_text())
        return
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    rng = random.Random(42)
    seen, train, val, rejected = set(), [], [], Counter()
    writer = ImageStoreWriter(root)
    train_quotas = {k: round(v / 66000 * a.samples) for k, v in RECIPE.items()}
    train_quotas["vqav2"] += a.samples - sum(train_quotas.values())
    val_quotas = {k: round(v / 66000 * val_total) for k, v in RECIPE.items()}
    val_quotas["vqav2"] += val_total - sum(val_quotas.values())
    for source in RECIPE:
        nt = nv = 0
        for row in source_rows(source, info):
            if len(row["images"]) != 1:
                rejected["not_single_image"] += 1
                continue
            pairs = [t for t in row["texts"] if t.get("user") and t.get("assistant")
                     and len(tok.encode(t["assistant"], add_special_tokens=False)) <= 32
                     and len(tok.encode(t["user"], add_special_tokens=False)) <= 256
                     and "<image>" not in t["user"]]
            if not pairs:
                rejected["long_or_empty"] += 1
                continue
            raw = row["images"][0]
            try:
                img = PILImage.open(io.BytesIO(raw["bytes"]) if raw.get("bytes") else raw["path"]).convert("RGB")
                digest = hashlib.sha256(str(img.size).encode() + img.tobytes()).hexdigest()
            except (OSError, ValueError):
                rejected["decode"] += 1
                continue
            if digest in seen:
                rejected["duplicate_image"] += 1
                continue
            seen.add(digest)
            target = val if nv < val_quotas[source] else train
            pair = rng.choice(pairs)
            payload = raw["bytes"] if raw.get("bytes") else Path(raw["path"]).read_bytes()
            image_row = writer.append(digest, payload)
            target.append({"image_store": str(root / "images.arrow"), "image_row": image_row,
                           "image_sha256": digest, "source": source,
                           "question": pair["user"].strip(), "answer": pair["assistant"].strip()})
            if target is val:
                nv += 1
            else:
                nt += 1
            if (nt + nv) % 100 == 0:
                print(json.dumps({"source": source, "train": nt, "validation": nv}), flush=True)
            if nt == train_quotas[source] and nv == val_quotas[source]:
                break
        if nt != train_quotas[source] or nv != val_quotas[source]:
            raise RuntimeError(f"Insufficient eligible {source} images: {nt}, {nv}")
        print(json.dumps({"source_complete": source, "train": nt, "validation": nv}), flush=True)
    writer.close()
    rng.shuffle(train)
    rng.shuffle(val)
    assert len(train) == a.samples and len(val) == val_total
    assert not ({x["image_sha256"] for x in train} & {x["image_sha256"] for x in val})
    for name, rows in [("train", train), ("validation", val)]:
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {"dataset": "HuggingFaceM4/the_cauldron", "revision": info["dataset_revision"],
                "samples": len(train), "validation_samples": len(val), "seed": 42,
                "train_sources": dict(Counter(x["source"] for x in train)),
                "validation_sources": dict(Counter(x["source"] for x in val)),
                "rejected": dict(rejected), "max_answer_tokens": 32,
                "max_question_tokens": 256, "deduplication": "SHA256 of RGB pixels and dimensions",
                "storage": "memory-mapped Arrow IPC with original compressed image bytes",
                "note": "Training splits only. Source licenses and restrictions still apply."}
    verify_prepared(root, a.samples, val_total)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
