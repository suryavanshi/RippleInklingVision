"""Fresh, pinned MMMU validation and ScienceQA test subsets, never used for SFT."""
import ast
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import re

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .prepare import ImageStoreWriter

ROOT = Path("/work/eval-data/unseen-200")
MODEL = "/models/ricursiveAI/Ripple-65B-Preview/b172323ffd63e62de9ce1ba3830dfffe493c7671"


def image_payload(image):
    if not isinstance(image, dict) or not (image.get("bytes") or image.get("path")):
        return None
    return image.get("bytes") or Path(image["path"]).read_bytes()


def raw_rows(repo, revision, files):
    for filename in sorted(files):
        local = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
        row_index = 0
        with pq.ParquetFile(local) as parquet:
            for batch in parquet.iter_batches(batch_size=64, use_threads=False):
                for row in batch.to_pylist():
                    yield filename, row_index, row
                    row_index += 1


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "manifest.json").exists():
        print((ROOT / "manifest.json").read_text())
        return
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    training_hashes = set()
    for name in ["train", "validation"]:
        for line in Path(f"/work/data/66000/{name}.jsonl").read_text().splitlines():
            training_hashes.add(json.loads(line)["image_sha256"])
    seen = set(training_hashes)
    selected, manifests, excluded = [], {}, Counter()
    store = ImageStoreWriter(ROOT)
    api = HfApi()
    rng = random.Random(42)
    for repo, label, split in [("MMMU/MMMU", "MMMU", "validation"),
                                ("derek-thomas/ScienceQA", "ScienceQA", "test")]:
        info = api.dataset_info(repo)
        files = [x.rfilename for x in info.siblings
                 if x.rfilename.endswith(".parquet") and split in x.rfilename]
        assert files, (repo, [x.rfilename for x in info.siblings][:20])
        print(json.dumps({"dataset": repo, "revision": info.sha, "split": split,
                          "files": len(files), "first_files": files[:3]}), flush=True)
        buckets = {}
        for filename, index, row in raw_rows(repo, info.sha, files):
            if label == "MMMU":
                if row["question_type"] != "multiple-choice":
                    continue
                images = [row.get(f"image_{i}") for i in range(1, 8)]
                populated = [x for x in images if isinstance(x, dict) and (x.get("bytes") or x.get("path"))]
                if len(populated) != 1 or populated[0] is not images[0]:
                    continue
                payload = image_payload(images[0])
                options = ast.literal_eval(row["options"]) if isinstance(row["options"], str) else row["options"]
                if any("<image" in x for x in options):
                    continue
                question = re.sub(r"<image\s*1>", "", row["question"]).strip()
                if "<image" in question:
                    continue
                subject = filename.split("/")[0]
                answer = row["answer"].strip()
                source_id = row["id"]
            else:
                payload = image_payload(row.get("image"))
                if payload is None:
                    continue
                options = row["choices"]
                question = row["question"].strip()
                if row.get("hint"):
                    question = "Context: " + row["hint"].strip() + "\n\n" + question
                subject = row.get("subject", "unknown")
                answer = chr(65 + int(row["answer"]))
                source_id = f"{filename}:{index}"
            if not payload or not 2 <= len(options) <= 26 or answer not in [chr(65+i) for i in range(len(options))]:
                continue
            prompt = "Question: " + question + "\nChoices:\n" + "\n".join(
                f"{chr(65+i)}. {option}" for i, option in enumerate(options)) + "\nAnswer with the letter."
            if len(tokenizer.encode(prompt, add_special_tokens=False)) > 512:
                excluded["prompt_over_512_tokens"] += 1
                continue
            buckets.setdefault(subject, []).append({"dataset": label, "subject": subject,
                "source_id": source_id, "question": prompt, "options": options,
                "answer": answer, "payload": payload})
        for bucket in buckets.values():
            rng.shuffle(bucket)
        count = 0
        while count < 100:
            progress = False
            for subject in sorted(buckets):
                bucket = buckets[subject]
                while bucket:
                    candidate = bucket.pop()
                    payload = candidate.pop("payload")
                    try:
                        image = Image.open(io.BytesIO(payload)).convert("RGB")
                        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                    except (OSError, ValueError):
                        excluded["decode"] += 1
                        continue
                    if digest in seen:
                        excluded["sft_or_eval_duplicate_image"] += 1
                        continue
                    seen.add(digest)
                    candidate.update(image_sha256=digest, image_store=str(ROOT / "images.arrow"),
                                     image_row=store.append(digest, payload))
                    selected.append(candidate)
                    count += 1
                    progress = True
                    break
                if count == 100:
                    break
            if not progress:
                raise RuntimeError(f"Insufficient eligible {label} images: {count}")
        manifests[label] = {"repo": repo, "revision": info.sha, "split": split, "samples": count,
                            "subject_counts": dict(Counter(r["subject"] for r in selected if r["dataset"] == label))}
        print(json.dumps({"selected": label, **manifests[label]}), flush=True)
    store.close()
    assert len(selected) == 200 and not (training_hashes & {x["image_sha256"] for x in selected})
    (ROOT / "examples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in selected))
    manifest = {"datasets": manifests, "samples": 200, "seed": 42, "excluded": dict(excluded),
                "eligibility": "single-image MCQ, text-only options, prompt <=512 tokens",
                "sft_exact_rgb_overlap": 0, "sft_weights_updated": False,
                "note": "Development subsets, not full official benchmark scores. Base-model pretraining overlap is unknown."}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
