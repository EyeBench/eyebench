"""Generate the leaderboard pages from the formatted benchmark CSV exports.

This script runs inside MkDocs through the ``gen-files`` plugin. It reads the
CSV files in ``results/formatted_eyebench_benchmark_results/`` and writes:

* ``results/index.md``: the overall leaderboard and the per-task summary.
* ``results/<task>.md``: one page per task-dataset pair, with test results
  split by metric and validation results in a collapsible section.

Only the presentation is produced here. The numbers are taken verbatim from
the CSV files; nothing is recomputed, except which entry is the best in a
column, which is used for highlighting.
"""

from __future__ import annotations

import csv
import html
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mkdocs_gen_files

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'results' / 'formatted_eyebench_benchmark_results'
OUTPUT_BASE_PATH = Path('results')
EDIT_PATH = Path('docs/gen_metric_tables.py')

OVERALL_FILE = 'aggregated_results_test_all_metrics'
COMBINED_FILE = 'results_tasks_combined'

# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TaskInfo:
    key: str
    task: str
    dataset: str
    kind: str  # 'Classification' or 'Regression'
    category: str  # 'reader' or 'interaction'
    target: str
    primary_metric: str


TASKS: dict[str, TaskInfo] = {
    info.key: info
    for info in [
        TaskInfo(
            'CopCo_RCS',
            'Reading Comprehension Skill',
            'CopCo',
            'Regression',
            'reader',
            'Continuous reading comprehension score (1–10)',
            'RMSE',
        ),
        TaskInfo(
            'MECOL2_LEX',
            'Vocabulary Knowledge',
            'MECO L2',
            'Regression',
            'reader',
            'LexTALE vocabulary test score (0–100)',
            'RMSE',
        ),
        TaskInfo(
            'CopCo_TYP',
            'Dyslexia Detection',
            'CopCo',
            'Classification',
            'reader',
            'Clinically diagnosed dyslexia (yes / no)',
            'AUROC',
        ),
        TaskInfo(
            'OneStop_RC',
            'Reading Comprehension',
            'OneStop',
            'Classification',
            'interaction',
            'Correct answer to a comprehension question',
            'AUROC',
        ),
        TaskInfo(
            'SBSAT_RC',
            'Reading Comprehension',
            'SB-SAT',
            'Classification',
            'interaction',
            'Correct answer to a comprehension question',
            'AUROC',
        ),
        TaskInfo(
            'PoTeC_RC',
            'Reading Comprehension',
            'PoTeC',
            'Classification',
            'interaction',
            'Correct answer to a comprehension question',
            'AUROC',
        ),
        TaskInfo(
            'SBSAT_STD',
            'Subjective Text Difficulty',
            'SB-SAT',
            'Regression',
            'interaction',
            'Perceived text difficulty rating (Likert scale)',
            'RMSE',
        ),
        TaskInfo(
            'PoTeC_DE',
            'Domain Expertise',
            'PoTeC',
            'Classification',
            'interaction',
            'High vs. low domain expertise in the text topic',
            'AUROC',
        ),
        TaskInfo(
            'IITBHGC_CV',
            'Claim Verification',
            'IITB-HGC',
            'Classification',
            'interaction',
            'Correct verification of a claim about the text',
            'AUROC',
        ),
    ]
}

CATEGORY_LABELS = {
    'reader': ('Reader property', ''),
    'interaction': ('Reader–text interaction', ''),
}

# Citation keys used in the CSV exports, rendered as short author-year labels.
CITATIONS: dict[str, str] = {
    'meziere2023using': 'Mézière et al., 2023',
    'hollenstein2023zuco': 'Hollenstein et al., 2023',
    'makowski2024detection': 'Makowski et al., 2024',
    'ahn2020towards': 'Ahn et al., 2020',
    'reich_inferring_2022': 'Reich et al., 2022',
    'Yang2023PLMASPL': 'Yang & Hollenstein, 2023',
    'haller2022eye': 'Haller et al., 2022',
    'Shubi2024Finegrained': 'Shubi et al., 2024',
}

BASELINES = {'majority class / chance', 'reading speed', 'text-only roberta'}
TRADITIONAL_ML = {'logistic regression', 'svm', 'random forest'}

METRIC_LABELS = {
    'rmse': 'RMSE',
    'mae': 'MAE',
    'r²': 'R²',
    'r2': 'R²',
    'auroc': 'AUROC',
    'balanced accuracy': 'Balanced Accuracy',
    'balancedaccuracy': 'Balanced Accuracy',
    'avg normalized score': 'Avg. normalized score',
    'mean rank': 'Mean rank',
}
LOWER_IS_BETTER = {'RMSE', 'MAE', 'Mean rank'}

REGIME_ORDER = ['Unseen Reader', 'Unseen Text', 'Unseen Text & Reader', 'Average']
REGIME_HINTS = {
    'Unseen Reader': 'Test readers were not seen in training; texts were.',
    'Unseen Text': 'Test texts were not seen in training; readers were.',
    'Unseen Text & Reader': 'Neither the test readers nor the test texts were seen in training.',
    'Average': 'Average over the three generalization regimes.',
}

FEATURE_SHORT = {
    'Layout': 'Layout',
    'Saccade/Fixation': 'Fix./Sacc.',
    'Word-Level': 'Word',
    'Trial-Level': 'Trial',
    'Linguistic': 'Ling.',
    'Embeddings': 'Emb.',
}

FEATURE_HINTS = {
    'Layout': 'Uses fixation coordinates / text layout',
    'Saccade/Fixation': 'Uses fixation- and saccade-level features',
    'Word-Level': 'Uses word-level reading measures',
    'Trial-Level': 'Uses trial-level aggregate measures',
    'Linguistic': 'Uses linguistic word properties',
    'Embeddings': 'Uses contextual text embeddings',
}

# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #

CITE_RE = re.compile(r'~?\\cite[pt]?\{([^}]+)\}')
VALUE_RE = re.compile(r'^\s*(-?\d+(?:\.\d+)?)\s*(?:(?:±|\\pm)\s*(\d+(?:\.\d+)?))?\s*$')


@dataclass
class Model:
    name: str
    refs: list[str]
    family: str
    order: int

    @property
    def is_baseline(self) -> bool:
        return self.family == 'Baseline'


@dataclass
class Cell:
    raw: str
    mean: float = math.nan
    err: str | None = None

    @property
    def is_number(self) -> bool:
        return not math.isnan(self.mean)


@dataclass
class Column:
    label: str
    higher_is_better: bool | None  # None: not a ranked metric
    hint: str = ''
    href: str | None = None
    group: str | None = None
    sublabel: str | None = None
    cells: list[Cell] = field(default_factory=list)


def clean_latex(text: str) -> str:
    text = text.replace('\\&', '&').replace('\\pm', '±').replace('~', ' ')
    text = re.sub(r'\\makecell\{(.*?)\}', r'\1', text)
    text = text.replace('\\\\', ' ')
    text = re.sub(r'\\text(?:bf|it)\{([^}]+)\}', r'\1', text)
    return re.sub(r'\s+', ' ', text).strip()


def parse_model(raw: str, order: int) -> Model:
    keys: list[str] = []
    for match in CITE_RE.finditer(raw):
        keys.extend(k.strip() for k in match.group(1).split(','))
    name = clean_latex(CITE_RE.sub('', raw))
    lname = name.lower()
    if lname in BASELINES:
        family = 'Baseline'
    elif lname in TRADITIONAL_ML:
        family = 'Traditional ML'
    else:
        family = 'Neural'
    if name == 'Text-Only Roberta':
        name = 'Text-only RoBERTa'
    refs = [CITATIONS.get(k, fallback_citation(k)) for k in keys]
    return Model(name=name, refs=refs, family=family, order=order)


def fallback_citation(key: str) -> str:
    match = re.match(r'([A-Za-z]+)[_]?.*?((?:19|20)\d\d)', key)
    if not match:
        return key
    return f'{match.group(1).capitalize()} et al., {match.group(2)}'


def parse_cell(raw: str | None) -> Cell:
    raw = clean_latex(raw or '')
    match = VALUE_RE.match(raw)
    if not match:
        return Cell(raw=raw)
    return Cell(raw=raw, mean=float(match.group(1)), err=match.group(2))


def metric_label(raw: str) -> str:
    key = clean_latex(raw).lower()
    return METRIC_LABELS.get(
        key, METRIC_LABELS.get(key.replace(' ', ''), clean_latex(raw))
    )


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open('r', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


# --------------------------------------------------------------------------- #
# HTML rendering
# --------------------------------------------------------------------------- #

esc = html.escape


def best_indices(
    cells: Sequence[Cell], higher_is_better: bool, skip: set[int]
) -> set[int]:
    candidates = [
        (i, c.mean) for i, c in enumerate(cells) if c.is_number and i not in skip
    ]
    if not candidates:
        return set()
    target = (max if higher_is_better else min)(v for _, v in candidates)
    return {i for i, v in candidates if v == target}


def direction_badge(higher_is_better: bool | None) -> str:
    if higher_is_better is None:
        return ''
    arrow, word = ('↑', 'higher') if higher_is_better else ('↓', 'lower')
    return f'<span class="eb-dir" title="{word.capitalize()} is better">{arrow}</span>'


def render_model_cell(model: Model) -> str:
    slug = model.family.lower().replace(' ', '-')
    meta = f'<span class="eb-fam eb-fam--{slug}">{esc(model.family)}</span>'
    if model.refs:
        meta += f'<span class="eb-ref">{esc("; ".join(model.refs))}</span>'
    return (
        f'<td class="eb-model" data-v="{esc(model.name.lower())}">'
        f'<span class="eb-name">{esc(model.name)}</span>'
        f'<span class="eb-meta">{meta}</span></td>'
    )


def render_value_cell(
    cell: Cell, *, best: bool, bar: bool = False, extra: str = ''
) -> str:
    classes = ['eb-num']
    if best:
        classes.append('eb-best')
    if extra:
        classes.append(extra)
    sort_value = '' if not cell.is_number else repr(cell.mean)
    if not cell.is_number:
        inner = f'<span class="eb-na">{esc(cell.raw or "–")}</span>'
    else:
        inner = f'<span class="eb-mean">{esc(_format_mean(cell))}</span>'
        if cell.err is not None:
            inner += f'<span class="eb-err">±{esc(cell.err)}</span>'
        if bar:
            width = max(0.0, min(1.0, cell.mean))
            inner = f'<span class="eb-bar" style="--eb-w:{width:.3f}"></span>' + inner
    return f'<td class="{" ".join(classes)}" data-v="{sort_value}">{inner}</td>'


def _format_mean(cell: Cell) -> str:
    match = re.match(r'\s*(-?\d+(?:\.\d+)?)', cell.raw)
    return match.group(1) if match else cell.raw


def render_th(
    label: str,
    *,
    sort: str | None,
    higher_is_better: bool | None = None,
    hint: str = '',
    href: str | None = None,
    classes: str = '',
    active: bool = False,
    sublabel: str | None = None,
) -> str:
    attrs = [f'class="{classes}"'] if classes else []
    if sort:
        attrs.append(f'data-sort="{sort}"')
        if higher_is_better is not None:
            attrs.append(f'data-dir="{"desc" if higher_is_better else "asc"}"')
        if active:
            dir_ = 'descending' if higher_is_better else 'ascending'
            attrs.append(f'aria-sort="{dir_}"')
    if hint:
        attrs.append(f'title="{esc(hint)}"')
    text = esc(label)
    if sublabel:
        text += f'<span class="eb-sub">{esc(sublabel)}</span>'
    if href:
        text = f'<a href="{esc(href)}">{text}</a>'
    return f'<th scope="col" {" ".join(attrs)}>{text}{direction_badge(higher_is_better)}</th>'


def render_table(
    models: list[Model],
    columns: list[Column],
    *,
    sort_by: int | None,
    caption: str,
    leading_rank: bool = False,
    bar_columns: Iterable[int] = (),
    check_columns: Iterable[int] = (),
) -> str:
    bar_columns = set(bar_columns)
    check_columns = set(check_columns)
    order = list(range(len(models)))
    if sort_by is not None:
        col = columns[sort_by]
        sign = -1 if col.higher_is_better else 1

        def key(i: int) -> tuple[int, float, int]:
            cell = col.cells[i]
            return (0, sign * cell.mean, i) if cell.is_number else (1, 0.0, i)

        order.sort(key=key)

    skip: set[int] = set()
    bests = [
        best_indices(c.cells, c.higher_is_better, skip)
        if c.higher_is_better is not None
        else set()
        for c in columns
    ]

    # Header (optionally two rows when columns carry a group)
    has_groups = any(c.group for c in columns)
    lead_ths = []
    if leading_rank:
        lead_ths.append(
            render_th('#', sort='num', classes='eb-rank', higher_is_better=None)
        )
    lead_ths.append(render_th('Model', sort='text', classes='eb-model'))

    col_ths = []
    for j, c in enumerate(columns):
        classes = 'eb-num'
        if j in check_columns:
            classes = 'eb-check'
        col_ths.append(
            render_th(
                c.label,
                sort='num',
                higher_is_better=c.higher_is_better,
                hint=c.hint,
                href=c.href,
                classes=classes,
                active=(j == sort_by),
                sublabel=c.sublabel,
            )
        )

    if has_groups:
        group_row = ''.join(
            '<th scope="colgroup" class="eb-spacer"></th>' for _ in lead_ths
        )
        spans: list[tuple[str | None, int]] = []
        for c in columns:
            if spans and spans[-1][0] == c.group:
                spans[-1] = (c.group, spans[-1][1] + 1)
            else:
                spans.append((c.group, 1))
        group_row += ''.join(
            f'<th scope="colgroup" colspan="{n}" class="eb-group">{esc(g or "")}</th>'
            for g, n in spans
        )
        thead = f'<thead><tr class="eb-group-row">{group_row}</tr><tr>{"".join(lead_ths + col_ths)}</tr></thead>'
    else:
        thead = f'<thead><tr>{"".join(lead_ths + col_ths)}</tr></thead>'

    body = []
    for rank, i in enumerate(order, start=1):
        model = models[i]
        cells = []
        if leading_rank:
            cells.append(f'<td class="eb-rank" data-v="{rank}">{rank}</td>')
        cells.append(render_model_cell(model))
        for j, c in enumerate(columns):
            cell = c.cells[i]
            if j in check_columns:
                on = (
                    cell.raw in {'✓', '\\checkmark', 'checkmark'}
                    or 'checkmark' in cell.raw
                )
                mark = (
                    '<span class="eb-yes" aria-label="yes">●</span>'
                    if on
                    else '<span class="eb-no" aria-label="no">·</span>'
                )
                cells.append(
                    f'<td class="eb-check" data-v="{1 if on else 0}">{mark}</td>'
                )
            else:
                cells.append(
                    render_value_cell(
                        cell,
                        best=i in bests[j],
                        bar=j in bar_columns,
                        extra='eb-avg' if c.label == 'Average' else '',
                    )
                )
        row_class = ' class="eb-baseline"' if model.is_baseline else ''
        body.append(f'<tr{row_class}>{"".join(cells)}</tr>')

    return (
        '<div class="eb-table-wrap" markdown="0">'
        f'<table class="eb-table" data-eb-sortable>'
        f'<caption>{esc(caption)}</caption>'
        f'{thead}<tbody>{"".join(body)}</tbody></table></div>'
    )


def indent(text: str, spaces: int) -> str:
    pad = ' ' * spaces
    return '\n'.join(pad + line if line.strip() else line for line in text.splitlines())


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #

LEGEND = (
    '<p class="eb-legend">'
    '<span><b class="eb-best-swatch">Bold</b> best in column</span>'
    '<span><span class="eb-dir">↑</span> higher is better · '
    '<span class="eb-dir">↓</span> lower is better</span>'
    '<span>Click a column header to sort</span>'
    '</p>'
)


def task_href(key: str, from_index: bool) -> str:
    return f'{key.lower()}/' if from_index else f'../{key.lower()}/'


def overall_section(doc) -> None:
    path = DATA_DIR / f'{OVERALL_FILE}.csv'
    if not path.exists():
        return
    fieldnames, rows = read_csv(path)
    models = [parse_model(r[fieldnames[0]], i) for i, r in enumerate(rows)]
    columns: list[Column] = []
    feature_cols: list[int] = []
    for name in fieldnames[1:]:
        label = clean_latex(name)
        mlabel = metric_label(label)
        if mlabel in {'Avg. normalized score', 'Mean rank'}:
            col = Column(
                label=mlabel,
                higher_is_better=mlabel not in LOWER_IS_BETTER,
                hint=(
                    'Mean of min-max normalized primary-metric scores across all tasks'
                    if mlabel.startswith('Avg')
                    else 'Mean rank across all task-dataset pairs'
                ),
            )
        else:
            col = Column(
                label=FEATURE_SHORT.get(label, label),
                higher_is_better=None,
                hint=FEATURE_HINTS.get(label, label),
            )
            feature_cols.append(len(columns))
        col.cells = [parse_cell(r.get(name)) for r in rows]
        columns.append(col)

    # Put the scores first, then the input features.
    score_idx = [j for j in range(len(columns)) if j not in feature_cols]
    ordered = [columns[j] for j in score_idx] + [columns[j] for j in feature_cols]
    for c in ordered[len(score_idx) :]:
        c.group = 'Model inputs'
    for c in ordered[: len(score_idx)]:
        c.group = 'Across all tasks'
    sort_col = next(
        (j for j, c in enumerate(ordered) if c.label.startswith('Avg')), None
    )

    doc.write('## Overall leaderboard\n\n')
    doc.write(
        'Aggregated over all nine task–dataset pairs on the held-out test folds. '
        "The **average normalized score** rescales each task's primary metric "
        '(AUROC or RMSE) to the 0–1 range across models before averaging, and the '
        "**mean rank** averages each model's rank across tasks.\n\n"
    )
    doc.write(
        render_table(
            models,
            ordered,
            sort_by=sort_col,
            caption='Overall EyeBench leaderboard (test)',
            leading_rank=True,
            bar_columns=[sort_col] if sort_col is not None else [],
            check_columns=range(len(score_idx), len(ordered)),
        )
    )
    doc.write('\n\n')


def combined_section(doc) -> None:
    path = DATA_DIR / f'{COMBINED_FILE}.csv'
    if not path.exists():
        return
    fieldnames, rows = read_csv(path)
    models = [parse_model(r[fieldnames[0]], i) for i, r in enumerate(rows)]
    columns: list[Column] = []
    for name in fieldnames[1:]:
        info = TASKS.get(name)
        if info:
            label = info.dataset
            group = f'{info.kind} · {info.primary_metric}'
            hib = info.primary_metric not in LOWER_IS_BETTER
            hint = f'{info.task} ({info.dataset}), {info.primary_metric}'
            href = task_href(info.key, from_index=True)
        else:
            label, group, hib, hint, href = clean_latex(name), None, True, '', None
        col = Column(
            label=label, higher_is_better=hib, hint=hint, href=href, group=group
        )
        if info:
            col.sublabel = abbrev(info.task)
        col.cells = [parse_cell(r.get(name)) for r in rows]
        columns.append(col)

    doc.write('## Results by task\n\n')
    doc.write(
        'Primary metric per task on the test folds, averaged over the three '
        'generalization regimes: **AUROC** for classification tasks and **RMSE** for '
        'regression tasks. Click a task name for its full breakdown.\n\n'
    )
    doc.write(
        render_table(
            models,
            columns,
            sort_by=None,
            caption='Primary metric per task (test)',
        )
    )
    doc.write('\n\n')


def abbrev(task: str) -> str:
    return {
        'Reading Comprehension Skill': 'Comprehension skill',
        'Vocabulary Knowledge': 'Vocabulary',
        'Dyslexia Detection': 'Dyslexia',
        'Reading Comprehension': 'Comprehension',
        'Subjective Text Difficulty': 'Text difficulty',
        'Domain Expertise': 'Expertise',
        'Claim Verification': 'Claim verif.',
    }.get(task, task)


def split_task_columns(fieldnames: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Map metric label -> [(regime, csv column)] in a stable order."""
    by_metric: dict[str, list[tuple[str, str]]] = {}
    for name in fieldnames[1:]:
        if '_' not in name:
            continue
        regime_raw, metric_raw = name.split('_', 1)
        regime = clean_latex(regime_raw)
        by_metric.setdefault(metric_label(metric_raw), []).append((regime, name))
    for cols in by_metric.values():
        cols.sort(
            key=lambda rc: REGIME_ORDER.index(rc[0]) if rc[0] in REGIME_ORDER else 99
        )
    return by_metric


def metric_tabs(
    models_rows: tuple[list[Model], list[dict[str, str]]],
    fieldnames,
    primary,
    caption,
    depth,
) -> str:
    models, rows = models_rows
    by_metric = split_task_columns(fieldnames)
    metrics = sorted(by_metric, key=lambda m: (m != primary, list(by_metric).index(m)))
    out = []
    for metric in metrics:
        hib = metric not in LOWER_IS_BETTER
        columns = []
        for regime, name in by_metric[metric]:
            col = Column(
                label=regime, higher_is_better=hib, hint=REGIME_HINTS.get(regime, '')
            )
            col.cells = [parse_cell(r.get(name)) for r in rows]
            columns.append(col)
        sort_col = next(
            (j for j, c in enumerate(columns) if c.label == 'Average'), None
        )
        table = render_table(
            models,
            columns,
            sort_by=sort_col,
            caption=f'{caption}, {metric}',
            leading_rank=True,
        )
        title = f'{metric} (primary)' if metric == primary else metric
        out.append(f'=== "{title}"\n\n{indent(table, 4)}\n')
    return indent('\n'.join(out), depth)


def render_task_page(
    info: TaskInfo, test_file: Path | None, val_file: Path | None
) -> None:
    output_path = OUTPUT_BASE_PATH / f'{info.key.lower()}.md'
    cat_label, _ = CATEGORY_LABELS[info.category]
    with mkdocs_gen_files.open(str(output_path), 'w') as doc:
        doc.write(f'---\ntitle: {info.task} ({info.dataset})\nhide:\n  - toc\n---\n\n')
        doc.write(f'# {info.task} <small>{info.dataset}</small>\n\n')
        primary_hib = info.primary_metric not in LOWER_IS_BETTER
        doc.write(
            '<div class="eb-facts" markdown>\n\n'
            f'<div><span>Category</span>{cat_label}</div>\n'
            f'<div><span>Dataset</span>{info.dataset}</div>\n'
            f'<div><span>Task type</span>{info.kind}</div>\n'
            f'<div><span>Target</span>{info.target}</div>\n'
            f'<div><span>Primary metric</span>{info.primary_metric} '
            f'({"higher" if primary_hib else "lower"} is better)</div>\n\n'
            '</div>\n\n'
        )
        if not (test_file and test_file.exists()):
            doc.write(
                '!!! info "No results yet"\n    Results for this task are not available.\n'
            )
        else:
            fieldnames, rows = read_csv(test_file)
            models = [parse_model(r[fieldnames[0]], i) for i, r in enumerate(rows)]
            doc.write('## Test results\n\n')
            doc.write(
                'Mean ± standard error across folds, per generalization regime. '
                'Rows are ranked by the average over regimes.\n\n'
            )
            doc.write(LEGEND + '\n\n')
            doc.write(
                metric_tabs(
                    (models, rows),
                    fieldnames,
                    info.primary_metric,
                    f'{info.task} ({info.dataset}), test',
                    0,
                )
            )
            doc.write('\n')

        if val_file and val_file.exists():
            fieldnames, rows = read_csv(val_file)
            models = [parse_model(r[fieldnames[0]], i) for i, r in enumerate(rows)]
            doc.write('\n## Validation results\n\n')
            doc.write('??? abstract "Show validation results"\n\n')
            doc.write(
                '    Scores on the validation folds that were used for model '
                'selection. Report test results when comparing models.\n\n'
            )
            doc.write(
                metric_tabs(
                    (models, rows),
                    fieldnames,
                    info.primary_metric,
                    f'{info.task} ({info.dataset}), validation',
                    4,
                )
            )
            doc.write('\n')

        doc.write(
            '\n\n---\n\n'
            '[:material-arrow-left: Back to the leaderboard](./index.md){ .md-button } '
            '[:material-database-outline: About this task](../benchmark/tasks.md)'
            '{ .md-button }\n'
        )
    mkdocs_gen_files.set_edit_path(str(output_path), EDIT_PATH)


def write_placeholder(output_path: str, message: str) -> None:
    with mkdocs_gen_files.open(output_path, 'w') as doc:
        doc.write('# Leaderboard\n\n')
        doc.write(message.rstrip() + '\n')
    mkdocs_gen_files.set_edit_path(output_path, EDIT_PATH)


def main() -> None:
    main_output_path = str(OUTPUT_BASE_PATH / 'index.md')

    if not DATA_DIR.exists() or not any(DATA_DIR.glob('*.csv')):
        write_placeholder(
            main_output_path,
            'Metric exports are unavailable. Run the EyeBench evaluation pipeline to populate '
            '`results/formatted_eyebench_benchmark_results/` before building the docs.',
        )
        return

    with mkdocs_gen_files.open(main_output_path, 'w') as doc:
        doc.write('---\ntitle: Leaderboard\nhide:\n  - navigation\n  - toc\n---\n\n')
        doc.write('# Leaderboard\n\n')
        doc.write(
            '<p class="eb-lead">How well can a model decode a reader from their eye movements? '
            'Fifteen models and baselines, nine task–dataset pairs, three generalization '
            'regimes. Values are the mean ± standard error across folds.</p>\n\n'
        )
        doc.write(LEGEND + '\n\n')
        overall_section(doc)
        combined_section(doc)
        doc.write('## Task leaderboards\n\n')
        doc.write('<div class="grid cards eb-task-cards" markdown>\n\n')
        for info in TASKS.values():
            doc.write(
                f'-   [**{info.task}**<br><small>{info.dataset} · {info.kind} · '
                f'{info.primary_metric}</small>]({info.key.lower()}.md)\n\n'
            )
        doc.write('</div>\n\n')
        doc.write(
            '!!! tip "Submitting a model"\n'
            '    New models are added through the EyeBench codebase so that they are '
            'trained and evaluated with the same splits and protocol. See '
            '[Add a model or dataset](../contributing.md).\n'
        )
    mkdocs_gen_files.set_edit_path(main_output_path, EDIT_PATH)

    for info in TASKS.values():
        render_task_page(
            info,
            DATA_DIR / f'{info.key}_test.csv',
            DATA_DIR / f'{info.key}_val.csv',
        )


main()
