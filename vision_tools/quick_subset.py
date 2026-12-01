"""Deterministic 100-image stratification with donors retained from the full pool."""
from collections import Counter, defaultdict
import random


def sample_indices(rows, count):
    if count == len(rows): return list(range(len(rows)))
    if count != 100: raise ValueError('Supported sizes are the complete pool or 100 images')
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row['dataset'], row['subject'], row['answer'])].append(index)
    rng = random.Random(20261129)
    for key in sorted(groups): rng.shuffle(groups[key])
    selected = []
    for answer in ['no', 'yes']:
        pool = groups[('POPE', 'object_presence', answer)]
        if len(pool) < 30: raise ValueError('Insufficient balanced POPE cases')
        selected.extend(pool[:30])
    extras = Counter()
    for subject in ['color', 'count', 'spatial', 'ocr']:
        labels = list('ABCD'); rng.shuffle(labels)
        quotas = dict.fromkeys(labels, 2)
        # Two examples per answer, plus two balanced extras where available.
        eligible = [label for label in labels
                    if len(groups[('SyntheticPerception', subject, label)]) >= 3]
        eligible.sort(key=lambda label: extras[label])
        if len(eligible) < 2: raise ValueError('Insufficient synthetic cases')
        for label in eligible[:2]: quotas[label] += 1; extras[label] += 1
        for label, quota in quotas.items():
            pool = groups[('SyntheticPerception', subject, label)]
            if len(pool) < quota: raise ValueError('Insufficient synthetic answer cases')
            selected.extend(pool[:quota])
    assert len(selected) == len(set(selected)) == 100
    return sorted(selected)
