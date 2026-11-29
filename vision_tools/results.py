"""Render measured evaluation results consistently in both READMEs."""
from pathlib import Path


def evaluation_rows(evaluations):
    rows = []
    for budget, evaluation in evaluations.items():
        for row in evaluation['metrics']:
            if '/' not in row['dataset']:
                rows.append(f"| {budget} | {row['dataset']} | {row['condition']} | {row['correct']}/{row['samples']} | {row['restricted_choice_accuracy']:.1%} |")
    return '\n'.join(rows)


def update_readme(root, report, evaluations):
    path = Path(root) / 'README.md'
    text = path.read_text()
    start, end = '<!-- EVAL_RESULTS_START -->', '<!-- EVAL_RESULTS_END -->'
    first, rest = text.split(start, 1)
    _, last = rest.split(end, 1)
    body = '\n'.join(['', '**Completed RippleInkling-65B grounding diagnostics.**', '',
        f"Held-out answer loss at Lambda resume: **{report['initial_eval']['initial_loss']:.4f}**; "
        f"final held-out answer loss: **{report['final_eval']['final_loss']:.4f}**.", '',
        '| Input cap | Diagnostic | Condition | Correct | Accuracy |', '|---|---|---|---:|---:|',
        evaluation_rows(evaluations), '',
        'These are restricted-choice diagnostics on 224 images, not official full benchmark or',
        'unrestricted-generation scores. Reports include candidate mass, paired controls and provenance.', ''])
    path.write_text(first + start + body + end + last)
