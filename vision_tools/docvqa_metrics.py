"""DocVQA ANLS and exact match, with case/whitespace normalization only."""


def normalize(text):
    return ' '.join(str(text).lower().split())


def edit_distance(left,right):
    previous=list(range(len(right)+1))
    for i,a in enumerate(left,1):
        current=[i]
        for j,b in enumerate(right,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(a!=b)))
        previous=current
    return previous[-1]


def score_answer(prediction,answers):
    prediction=normalize(prediction)
    references=[normalize(value) for value in answers if normalize(value)]
    if not references:raise ValueError('DocVQA requires at least one nonempty reference answer')
    similarities=[]
    for answer in references:
        distance=edit_distance(prediction,answer)/max(len(prediction),len(answer))
        similarities.append(1-distance if distance<.5 else 0.)
    return {'anls':max(similarities),'exact_match':prediction in references}


def score_generation(prediction,answers):
    """Extract the final answer without consulting references; keep raw scores too."""
    from .evaluation import parse_answer
    final=parse_answer(prediction)
    raw=score_answer(prediction,answers)
    return {'final_answer':final,'final_answer_missing':not bool(final),
            'reasoning_present':'<think>' in prediction,
            **score_answer(final or '',answers),
            'raw_anls':raw['anls'],'raw_exact_match':raw['exact_match']}
