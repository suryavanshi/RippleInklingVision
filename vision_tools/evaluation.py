"""Answer parsing and paired statistics shared by inference and CPU tests."""
import math
import re
import string

import numpy as np


def answer_text(text):
    if "<think>" in text:
        if "</think>" not in text:
            return None
        text = text.rsplit("</think>", 1)[1]
    finals = list(re.finditer(r"(?im)(?:^|\n)\s*(?:final\s+answer|final)\s*:\s*", text))
    if finals:
        text = text[finals[-1].end():]
    return text.strip()


def parse_answer(text, options=None):
    text = answer_text(text)
    if not text:
        return None
    if not options:
        return re.sub(r"(?i)^answer\s*:\s*", "", text).strip()
    valid = {chr(65 + i) for i in range(len(options))}
    explicit = list(re.finditer(r"(?i)(?:final\s+answer|answer|option|choice)(?:\s+is)?\s*[:\-]?\s*\(?([A-Z])\)?(?:\b|$)", text))
    if explicit and explicit[-1].group(1).upper() in valid:
        return explicit[-1].group(1).upper()
    bare = re.fullmatch(r"\s*\(?([A-Za-z])\)?[.)]?\s*", text)
    leading = re.match(r"^\(?([A-Za-z])\)?[.)]\s+", text)
    match = bare or leading
    if match and match.group(1).upper() in valid:
        return match.group(1).upper()
    exact = [chr(65 + i) for i, option in enumerate(options) if normalize(text) == normalize(option)]
    return exact[0] if len(exact) == 1 else None


def normalize(text):
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(string.punctuation + " ")


def restricted_choice_scores(logits, groups):
    """Aggregate capitalization variants, then normalize only over allowed answers."""
    import torch
    scores = torch.stack([torch.logsumexp(logits[group].float(), dim=0) for group in groups])
    conditional = torch.softmax(scores, dim=0)
    mass = torch.exp(torch.logsumexp(scores, dim=0) - torch.logsumexp(logits.float(), dim=0))
    return conditional, mass


def score(text, row):
    parsed = parse_answer(text, row["options"] if row["scoring"] == "mcq" else None)
    expected = row["answer"]
    correct = parsed == expected if row["scoring"] == "mcq" else parsed is not None and normalize(parsed) == normalize(expected)
    return {"parsed_answer": parsed, "correct": bool(correct), "parse_failure": parsed is None}


def wilson(correct, count):
    if not count:
        return [None, None]
    z, p = 1.96, correct / count
    den = 1 + z * z / count
    center = (p + z * z / (2 * count)) / den
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / den
    return [center - radius, center + radius]


def paired_stats(image, control):
    keys = sorted(set(image) & set(control))
    if not keys:
        return None
    a = np.asarray([image[k]["correct"] for k in keys], dtype=np.int32)
    b = np.asarray([control[k]["correct"] for k in keys], dtype=np.int32)
    differences = a - b
    wins, losses = int((differences > 0).sum()), int((differences < 0).sum())
    n = wins + losses
    # Binomial tail in log space avoids overflow on larger evaluation suites.
    if n:
        logs = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
                for k in range(min(wins, losses) + 1)]
        top = max(logs)
        pvalue = min(1., 2 * math.exp(top) * sum(math.exp(x - top) for x in logs))
    else:
        pvalue = 1.
    rng = np.random.default_rng(42)
    bootstrap = differences[rng.integers(0, len(keys), (2000, len(keys)))].mean(-1)
    return {"samples": len(keys), "accuracy_difference": float(differences.mean()),
            "paired_bootstrap_95_interval": np.quantile(bootstrap, [.025, .975]).tolist(),
            "wins": wins, "losses": losses, "exact_mcnemar_p": pvalue}
