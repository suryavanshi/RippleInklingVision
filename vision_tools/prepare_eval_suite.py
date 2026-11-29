"""Build an immutable image-essential diagnostic plus retained comparison sets."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import re

from PIL import Image, ImageDraw, ImageFont
import pyarrow as pa

from .prepare import ImageStoreWriter

ROOT = Path("/work/eval-data/hf-suite-v2")


def digest_image(payload):
    with Image.open(io.BytesIO(payload)) as image:
        image = image.convert("RGB")
        return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def synthetic_examples():
    rng = random.Random(20261116)
    for task in ["color", "count", "spatial", "ocr"]:
        for i in range(24):
            image = Image.new("RGB", (512, 512), (245 + i % 10, 245 + i // 10, 250))
            draw = ImageDraw.Draw(image)
            if task == "color":
                options = ["red", "green", "blue", "yellow"]
                answer = options[i % 4]
                colors = {"red": (225, 30, 30), "green": (20, 160, 40), "blue": (25, 60, 230), "yellow": (245, 215, 20)}
                x, y = 115 + i % 7, 115 + i % 5
                draw.rectangle((x, y, x + 260, y + 260), fill=colors[answer])
                question = "What color is the large square?"
            elif task == "count":
                options = ["1", "2", "3", "4"]
                count = 1 + i % 4
                answer = str(count)
                for x, y in [(140, 140), (370, 140), (140, 370), (370, 370)][:count]:
                    draw.ellipse((x - 55 + i % 5, y - 55, x + 55 + i % 5, y + 55), fill=(225, 30, 30))
                question = "How many red circles are shown?"
            elif task == "spatial":
                options = ["above", "below", "left", "right"]
                answer = options[i % 4]
                red, blue = {"above": ((256, 135), (256, 375)), "below": ((256, 375), (256, 135)),
                             "left": ((135, 256), (375, 256)), "right": ((375, 256), (135, 256))}[answer]
                x, y = red
                draw.ellipse((x - 60, y - 60, x + 60, y + 60), fill=(225, 30, 30))
                x, y = blue
                draw.rectangle((x - 60, y - 60, x + 60, y + 60), fill=(25, 60, 230))
                question = "Where is the red circle relative to the blue square?"
            else:
                options = rng.sample([str(n) for n in range(1000, 10000)], 4)
                answer = options[i % 4]
                draw.text((256, 256), answer, fill=(0, 0, 0), anchor="mm", font=ImageFont.load_default(size=90))
                question = "What four-digit number is printed in the image?"
            rng.shuffle(options)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            yield {"dataset": "SyntheticPerception", "subject": task, "source_id": f"{task}-{i}",
                   "question": question, "options": options, "answer": chr(65 + options.index(answer)),
                   "scoring": "mcq", "evaluation_role": "image-essential diagnostic", "payload": buffer.getvalue()}


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        print((root / "manifest.json").read_text(), flush=True)
        return
    train_hashes = {json.loads(line)["image_sha256"] for line in Path("/work/data/66000/train.jsonl").read_text().splitlines()}
    writer, rows, seen = ImageStoreWriter(root), [], set()

    def append(row, payload):
        row = dict(row)
        digest = digest_image(payload)
        if digest in train_hashes or digest in seen:
            raise ValueError("Evaluation image overlaps training or another evaluation image")
        seen.add(digest)
        row.update(image_sha256=digest, image_store=str(root / "images.arrow"), image_row=writer.append(digest, payload))
        rows.append(row)

    original = Path("/work/eval-data/unseen-200")
    with pa.memory_map(str(original / "images.arrow"), "r") as mapping:
        table = pa.ipc.open_file(mapping).read_all()
        for line in (original / "examples.jsonl").read_text().splitlines():
            row = json.loads(line)
            payload = table["image_bytes"][row["image_row"]].as_py()
            row["question"] = re.sub(r"\nAnswer with the letter\.\s*$", "", row["question"])
            row.update(scoring="mcq", evaluation_role="retained unseen benchmark subset")
            append(row, payload)
    holdout = [json.loads(line) for line in Path("/work/data/66000/validation.jsonl").read_text().splitlines()]
    source_counts = Counter()
    with pa.memory_map(holdout[0]["image_store"], "r") as mapping:
        table = pa.ipc.open_file(mapping).read_all()
        for row in holdout:
            source = row["source"]
            if source_counts[source] >= 20:
                continue
            source_counts[source] += 1
            answer = re.sub(r"^Answer:\s*", "", row["answer"], flags=re.I).split("\nRationale:")[0].strip()
            options = re.findall(r"^[A-Z]\. (.+)$", row["question"], re.M)
            is_mcq = len(options) > 1 and answer in [chr(65 + i) for i in range(len(options))]
            example = {"dataset": "CauldronHoldout", "subject": source, "source_id": row["image_sha256"],
                "question": re.sub(r"\nAnswer with the letter\.\s*$", "", row["question"]),
                "answer": answer, "options": options if is_mcq else [], "scoring": "mcq" if is_mcq else "normalized_exact",
                "evaluation_role": "retained development holdout; previously used for loss/probes"}
            append(example, table["image_bytes"][row["image_row"]].as_py())
    for row in synthetic_examples():
        payload = row.pop("payload")
        append(row, payload)
    writer.close()
    (root / "examples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = {"samples": len(rows), "datasets": dict(Counter(row["dataset"] for row in rows)),
        "source_counts": dict(source_counts), "synthetic_tasks": 4, "synthetic_samples": 96,
        "training_image_overlap": 0, "unique_rgb_images": len(seen),
        "original_benchmark_manifest": json.loads((original / "manifest.json").read_text()),
        "note": "Filtered benchmark subsets, development holdout, and synthetic diagnostics. Not official benchmark scores."}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    prepare()
