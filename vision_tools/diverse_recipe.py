"""Pinned training-only 100K mixture; counts are question/answer examples."""
FINEVISION = 'HuggingFaceM4/FineVision'
DOCVQA = 'lmms-lab-encoder/DocVQA'
REVISIONS = {
    FINEVISION: '3c380a731a3429c1d04693d6ec16d7e683def84c',
    DOCVQA: '539088ef8a8ada01ac8e2e6d4e372586748a265e',
}
# Explicit source caps prevent a large natural-image corpus dominating the mix.
RECIPE = [
    (DOCVQA, 'DocVQA', 'documents', 12000),
    (DOCVQA, 'InfographicVQA', 'infographics', 8000),
    (FINEVISION, 'vqav2', 'natural_vqa', 12000),
    (FINEVISION, 'textvqa', 'scene_text', 8000),
    (FINEVISION, 'tallyqa', 'counting', 8000),
    (FINEVISION, 'clevr', 'compositional', 8400),
    (FINEVISION, 'coco_colors', 'color', 4000),
    (FINEVISION, 'vsr', 'spatial', 600),
    (FINEVISION, 'chartqa', 'charts', 2500),
    (FINEVISION, 'dvqa', 'charts', 4000),
    (FINEVISION, 'ai2d_merged', 'diagrams', 1200),
    (FINEVISION, 'CoSyn_400k_chart', 'charts', 9500),
    (FINEVISION, 'CoSyn_400k_document', 'documents', 5000),
    (FINEVISION, 'CoSyn_400k_diagram', 'diagrams', 6800),
    (FINEVISION, 'screenqa', 'screenshots', 4000),
    (FINEVISION, 'textcaps', 'captioning', 3000),
    (FINEVISION, 'ocrvqa', 'scene_text', 3000),
]
assert sum(item[3] for item in RECIPE) == 100000
SEED = 20261117
ROOT = '/work/data/diverse-100k-v1'
MAX_QUESTION_TOKENS = 384
MAX_ANSWER_TOKENS = 128
RATING_KEYS = ['visual_dependency_ratings', 'image_correspondence_ratings',
               'relevance_ratings', 'formatting_ratings']


def rating_eligible(row, index):
    """Filter individual turns, not a good turn's unrelated worst sibling."""
    return all(isinstance(row.get(key), list) and len(row[key]) > index and
               row[key][index] is not None and row[key][index] >= 4 for key in RATING_KEYS)


def split_files(info, config):
    files = sorted(item.rfilename for item in info.siblings
                   if item.rfilename.startswith(config+'/train-') and item.rfilename.endswith('.parquet'))
    if not files:
        raise ValueError(f'No explicit train shards for {config}')
    return files
