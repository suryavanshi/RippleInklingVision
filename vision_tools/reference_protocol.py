"""Shared inputs and exact candidate math for the known-VLM sanity check."""
import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def question(row):
    if row['dataset'] == 'POPE':
        return row['question'] + '\nAnswer yes or no.'
    return (row['question'] + '\nChoices:\n' + '\n'.join(
        f'{chr(65+i)}. {option}' for i, option in enumerate(row['options'])) + '\nAnswer with the letter.')


def choice_groups(tokenizer, row):
    labels = ['yes', 'no'] if row['dataset'] == 'POPE' else [chr(65+i) for i in range(len(row['options']))]
    groups = []
    for label in labels:
        forms = [' '+label, ' '+label.capitalize()] if row['dataset'] == 'POPE' else [' '+label]
        encoded = [tokenizer.encode(form, add_special_tokens=False) for form in forms]
        if not all(len(ids) == 1 for ids in encoded):
            raise ValueError(f'Fast comparison requires single-token answer forms: {forms}: {encoded}')
        groups.append(sorted({ids[0] for ids in encoded}))
    if len({token for group in groups for token in group}) != sum(map(len, groups)):
        raise ValueError('Overlapping candidate token groups')
    return labels, groups


def probabilities_from_logprobs(values, groups):
    """Sum case variants in the original distribution, then condition on choices."""
    scores = []
    for group in groups:
        entries = [float(values[token]) for token in group]
        if not all(math.isfinite(value) for value in entries):
            raise ValueError('Missing or invalid exact candidate logprobs')
        top = max(entries)
        scores.append(top + math.log(sum(math.exp(value-top) for value in entries)))
    scores = np.asarray(scores, dtype=np.float64)
    top = scores.max()
    normalizer = top + math.log(np.exp(scores-top).sum())
    return np.exp(scores-normalizer).tolist(), math.exp(normalizer)


def donors(rows):
    """Identical deterministic donor selection to the retained Ripple run."""
    output = {}
    def target(row):
        return row['answer'] if row['dataset'] == 'POPE' else row['options'][ord(row['answer'])-65]
    for index, row in enumerate(rows):
        candidates = [i for i, other in enumerate(rows) if other['dataset'] == row['dataset']
            and other['image_sha256'] != row['image_sha256'] and other['subject'] == row['subject']
            and target(other) != target(row) and (row['dataset'] != 'POPE' or other['question'] == row['question'])]
        guaranteed = bool(candidates)
        if not candidates:
            candidates = [i for i, other in enumerate(rows) if other['dataset'] == row['dataset']
                          and other['image_sha256'] != row['image_sha256']]
        output[index] = (candidates[index % len(candidates)], guaranteed)
    return output


def capped_image(image, long_side=448):
    """Same pre-padding aspect-preserving size rule used by Ripple's processor."""
    width, height = image.size
    scale = min(1., math.sqrt(1024 / (max(1., width // 14) * max(1., height // 14))),
                long_side / width, long_side / height)
    size = max(1, int(width*scale)), max(1, int(height*scale))
    return image.resize(size, Image.Resampling.BICUBIC)
