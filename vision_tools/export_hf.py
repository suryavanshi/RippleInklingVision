"""Export the retained experiment as a complete standard HF sharded checkpoint."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from hf_model.configuration_ripple_vision import RippleVisionConfig
from hf_model.image_processing_ripple_vision import RippleVisionImageProcessor
from hf_model.processing_ripple_vision import RippleVisionProcessor


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def export(model, checkpoint, destination):
    model, checkpoint, destination = map(Path, [model, checkpoint, destination])
    if destination.resolve() == checkpoint.resolve():
        raise ValueError("The original archive must not be overwritten")
    archive = json.loads((checkpoint / "ARCHIVE_COMPLETE.json").read_text())
    expected = next(x["sha256"] for x in archive["files"] if x["path"] == "projector.safetensors")
    assert sha256(checkpoint / "projector.safetensors") == expected
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "EXPORT_COMPLETE.json"
    if marker.exists():
        info = json.loads(marker.read_text())
        assert info["projector_sha256"] == expected
        assert all((destination / x["name"]).stat().st_size == x["bytes"] for x in info["shards"])
        actual_index=json.loads((destination/'model.safetensors.index.json').read_text())
        info['shards']=[{'name':name,'bytes':(destination/name).stat().st_size}
                        for name in sorted(set(actual_index['weight_map'].values()))]
        source_root = Path(__file__).resolve().parents[1] / "hf_model"
        for source in source_root.glob("*.py"):
            shutil.copyfile(source, destination / source.name)
        for name in ["README.md", "requirements.txt"]:
            if (source_root / name).is_file():
                shutil.copyfile(source_root / name, destination / name)
        info["source_hashes"] = {p.name: sha256(p) for p in destination.glob("*.py")}
        marker.write_text(json.dumps(info, indent=2))
        if Path("/work").is_dir():
            Path("/work/hf-export-report.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info), flush=True)
        return info
    raw = json.loads((model / "config.json").read_text())
    raw.pop("model_type", None)
    raw.pop("auto_map", None)
    vision = json.loads((checkpoint / "vision_tower/config.json").read_text())
    metadata_path=checkpoint/'vision_config.json'
    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    # Conversation generation must stop on Ripple's native end-of-turn token.
    # The base decoder config can retain a different pretraining EOS default.
    raw['eos_token_id'] = tokenizer.eos_token_id
    raw['pad_token_id'] = tokenizer.pad_token_id
    for key in ['vision_encoder_type','projector_hidden_size','vision_revision']:raw.pop(key,None)
    config = RippleVisionConfig(vision_config=vision,vision_encoder_type=metadata.get('vision_encoder_type','inkling2'),
        projector_hidden_size=metadata.get('projector_hidden_size'),vision_revision=archive['vision_revision'],**raw)
    config.save_pretrained(destination)
    # Copy immutable base shards. Their original keys are also our decoder keys.
    index = json.loads((model / "model.safetensors.index.json").read_text())
    weight_map = dict(index["weight_map"])
    shards = []
    for name in sorted(set(weight_map.values())):
        source, target = model / name, destination / name
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            partial = target.with_suffix(target.suffix + ".partial")
            shutil.copyfile(source, partial)
            partial.replace(target)
        shards.append({"name": name, "bytes": target.stat().st_size})
        print(json.dumps({"copied_base_shard": name, "bytes": target.stat().st_size}), flush=True)
    extra = {"vision_tower." + k: v for k, v in load_file(str(checkpoint / "vision_tower/vision.safetensors")).items()}
    extra.update({"projector." + k: v for k, v in load_file(str(checkpoint / "projector.safetensors")).items()})
    extra_shard_name = "ripple-vision.safetensors"
    save_file(extra, str(destination / extra_shard_name), metadata={"format": "pt"})
    for key in extra:
        assert key not in weight_map
        weight_map[key] = extra_shard_name
    index["weight_map"] = weight_map
    index.setdefault("metadata", {})["total_size"] = index.get("metadata", {}).get("total_size", 0) + sum(
        v.numel() * v.element_size() for v in extra.values())
    (destination / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    if (checkpoint/'preprocessor_config.json').exists():
        image_processor=RippleVisionImageProcessor.from_pretrained(checkpoint)
    elif (checkpoint/'processor_config.json').exists():
        combined=json.loads((checkpoint/'processor_config.json').read_text())
        image_processor=RippleVisionImageProcessor(**combined.get('image_processor',{}))
    else:
        image_processor=RippleVisionImageProcessor()
    processor = RippleVisionProcessor(image_processor, tokenizer)
    processor.save_pretrained(destination)
    # Include all dependencies explicitly; auto_map is usable without this project installed.
    source_root = Path(__file__).resolve().parents[1] / "hf_model"
    for source in source_root.glob("*.py"):
        shutil.copyfile(source, destination / source.name)
    (destination / "generation_config.json").write_text(json.dumps({
        "bos_token_id": config.bos_token_id, "eos_token_id": config.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id, "do_sample": False, "use_cache": True}, indent=2))
    vision_license='INKLING_LICENSE'
    for label, source in [(vision_license, checkpoint / "vision_tower/LICENSE"),
                          ("RIPPLE_LICENSE", model / "LICENSE")]:
        if source.is_file():
            shutil.copyfile(source, destination / label)
    # Inspect every safetensors header without loading any base tensors.
    for shard in sorted(set(weight_map.values())):
        with safe_open(destination / shard, framework="pt", device="cpu") as handle:
            actual = set(handle.keys())
        assert actual == {k for k, v in weight_map.items() if v == shard}, shard
    assert sha256(checkpoint / "projector.safetensors") == expected
    (destination / "README.md").write_text(
        f"# RippleInkling-65B\n\nComplete BF16 Ripple + frozen {config.vision_encoder_type} tower + trained FP32 projector.\n"
        "Load AutoModelForCausalLM and AutoProcessor with trust_remote_code=True.\n"
        f"Default image budget: {image_processor.max_image_tokens} tokens / {image_processor.max_long_side}px.\n"
        "See EXPORT_COMPLETE.json for provenance. Original archive is unchanged.\n")
    if (source_root/'README.md').exists():
        with (destination/'README.md').open('a') as guide:guide.write('\n'+(source_root/'README.md').read_text())
    for name in ["requirements.txt"]:
        if (source_root / name).is_file():
            shutil.copyfile(source_root / name, destination / name)
    info = {"created_at": datetime.now(timezone.utc).isoformat(), "destination": str(destination),
        "base_model": "ricursiveAI/Ripple-65B-Preview", "base_revision": archive["base_revision"],
        "vision_revision": archive["vision_revision"], "source_archive": str(checkpoint),
        "projector_sha256": expected, "self_contained": True,
        "vision_encoder_type":config.vision_encoder_type,
        "default_image_tokens":image_processor.max_image_tokens,"max_long_side":image_processor.max_long_side,
        "shards": shards + [{"name": extra_shard_name, "bytes": (destination / extra_shard_name).stat().st_size}],
        "source_hashes": {p.name: sha256(p) for p in destination.glob("*.py")}}
    marker.write_text(json.dumps(info, indent=2))
    if Path("/work").is_dir():
        Path("/work/hf-export-report.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    export(args.model, args.checkpoint, args.destination)
