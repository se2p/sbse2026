"""Figures for the two Search-Based Test Generation lecture notebooks.

Algorithms and measured data live in the notebooks. These helpers only draw
those data, or the explicitly labelled worked examples passed to them.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from matplotlib.ticker import MaxNLocator


def _finish(fig):
    fig.tight_layout()
    plt.show()


def _table(ax, rows, columns, title, widths=None, fontsize=11):
    ax.axis('off')
    ax.set_title(title, pad=15)
    table = ax.table(cellText=rows, colLabels=columns, cellLoc='center',
                     colWidths=widths, loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.9)
    for (row, col), item in table.get_celld().items():
        item.set_edgecolor('#cbd5e1')
        if row == 0:
            item.set_facecolor('#dbeafe')
            item.set_text_props(weight='bold')
        elif row % 2:
            item.set_facecolor('#f1f5f9')
    return table


def plot_search_paths(runs, start):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x, y = np.meshgrid(np.linspace(-1500, 1100, 220), np.linspace(-800, 500, 160))
    field = axes[0].contourf(x, y, abs(x - 2 * (y + 1)), levels=20, cmap='viridis')
    fig.colorbar(field, ax=axes[0], label='Branch distance')
    line_y = np.linspace(-750, 500, 100)
    axes[0].plot(2 * (line_y + 1), line_y, '--', color='white', label='Target: distance 0')
    for (name, run), color, style in zip(runs.items(), ['#ef4444', '#fbbf24'], ['-', '--']):
        path = np.array(run['path'])
        axes[0].plot(path[:, 0], path[:, 1], style, color=color, linewidth=2.5, label=name)
        axes[0].scatter(*path[-1], color=color, s=45, edgecolors='black', zorder=5)
        axes[1].plot(np.arange(1, len(run['fitness']) + 1), run['fitness'], style,
                     color=color, label=f"{name} ({len(run['fitness']):,} evaluations)")
    axes[0].scatter(*start, marker='*', s=150, color='white', edgecolors='black', zorder=6)
    axes[0].set(xlabel='x', ylabel='y', title='Local search trajectories')
    axes[1].set(xlabel='Fitness evaluations', ylabel='Best branch distance', title='Branch distance by evaluation count')
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=9)
    _finish(fig)


def plot_instrumentation_pipeline():
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set(xlim=(0, 13), ylim=(0, 3))
    ax.axis('off')
    labels = [('Source comparison', 'x == 2 * (y + 1)'),
              ('Transformed comparison', 'evaluate_equals(\n    x, 2 * (y + 1))'),
              ('Observed operands', '274, 308\noutcome: False'),
              ('Fitness towards True', 'abs(274 - 308)\n= 34')]
    for i, (heading, content) in enumerate(labels):
        x = i * 3.25
        box = FancyBboxPatch((x + .08, .45), 2.8, 1.85, boxstyle='round,pad=0.08',
                             facecolor='#eff6ff', edgecolor='#2563eb', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x + 1.48, 1.95, heading, ha='center', va='center', fontsize=10, weight='bold')
        ax.text(x + 1.48, 1.22, content, ha='center', va='center', fontsize=10, family='monospace')
        if i < 3:
            ax.annotate('', (x + 3.3, 1.35), (x + 2.95, 1.35),
                        arrowprops={'arrowstyle': '->', 'lw': 1.8})
    ax.set_title('Branch instrumentation pipeline')
    _finish(fig)


def plot_condition_traces(conditions, traces):
    data = []
    for example, score, true, false, reached in traces:
        data.append([mapping[i] if i in reached else -1
                     for i in range(len(conditions)) for mapping in (true, false)])
    fig, axes = plt.subplots(2, 1, figsize=(13, 4.4), gridspec_kw={'height_ratios': [2, 1]})
    values = np.array(data)
    colors = np.where(values < 0, 0, np.where(values == 0, 2, 1))
    axes[0].imshow(colors, aspect='auto', cmap=ListedColormap(['#e2e8f0', '#ffedd5', '#bbf7d0']), vmin=0, vmax=2)
    for row in range(len(data)):
        for col in range(len(data[row])):
            axes[0].text(col, row, '—' if values[row, col] < 0 else f'{values[row, col]:.2f}',
                         ha='center', va='center', fontsize=8)
    axes[0].set_xticks(range(len(conditions) * 2), [f'{i}/{v}' for i in range(len(conditions)) for v in ['T', 'F']], fontsize=8)
    axes[0].set_yticks(range(len(traces)), [f'{example}\nfitness = {score:.2f}' for example, score, *_ in traces], fontsize=9)
    axes[0].set_title('Normalised distances and short-circuit evaluation')
    axes[0].set_xlabel('Atomic condition / target outcome (— = skipped)')
    axes[1].axis('off')
    for i, expression in enumerate(conditions):
        axes[1].text((i % 4) / 4, 1 - (i // 4) * .32, f'{i}: {expression}',
                     family='monospace', fontsize=10, transform=axes[1].transAxes)
    _finish(fig)


def plot_approach_example(inputs, scores):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].axis('off')
    axes[0].text(.06, .9, 'if x > 0:\n    if y == 42:\n        return True\nreturn False',
                 family='monospace', fontsize=16, va='top')
    axes[0].set_title('Nested branch conditions')
    labels = [str(t) for t in inputs]
    axes[1].plot(range(len(scores)), scores, 'o-', linewidth=2)
    axes[1].axhline(1, color='grey', linestyle=':')
    axes[1].set_xticks(range(len(labels)), labels, rotation=20)
    axes[1].set(xlabel='Input (x, y)', ylabel='Approach + normalised distance', title='Approach level and branch distance', ylim=(-.05, 2.1))
    for i, score in enumerate(scores):
        axes[1].annotate(f'{score:.2f}', (i, score), xytext=(0, 9), textcoords='offset points', ha='center')
    _finish(fig)


def plot_copy_mutation(*states):
    fig, ax = plt.subplots(figsize=(10, 2.7))
    ax.axis('off')
    for i, state in enumerate(states):
        ax.text(.16 + .33 * i, .55, str(state), fontsize=18, ha='center',
                bbox={'boxstyle': 'round,pad=.5', 'fc': '#dbeafe', 'ec': '#2563eb'})
        if i < len(states) - 1:
            ax.annotate('', (.39 + .33*i, .55), (.27 + .33*i, .55),
                        arrowprops={'arrowstyle': '->', 'lw': 2})
    ax.set_title('Parameter copying')
    _finish(fig)


def plot_mutation_comparison(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = list(results)
    values = [row['distance'] for row in results.values()]
    axes[0].boxplot(values, showfliers=False)
    axes[0].set_xticks(range(1, len(labels) + 1), labels)
    for i, data in enumerate(values, 1):
        axes[0].scatter(np.linspace(i-.13, i+.13, len(data)), data, s=12, alpha=.5)
    axes[0].set(ylabel='Final distance (lower is better)', title='Final branch distance across 30 runs')
    axes[1].bar(labels, [np.mean(np.array(x) == 0) for x in values], color=['#94a3b8', '#2563eb'])
    axes[1].set(ylabel='Fraction reaching the target', ylim=(0, 1.08), title='Equilateral-triangle target')
    _finish(fig)


def plot_suite_fitness(rows):
    fig, ax = plt.subplots(figsize=(13, 3.2))
    data = [[label, n, f'{t:.2f}', f'{f:.2f}', f'{part:.2f}', f'{total:.2f}']
            for label, n, t, f, part, total in rows]
    _table(ax, data, ['Suite', 'Executions\nof a == b', 'Min True\ndistance', 'Min False\ndistance', 'Condition 6\ncontribution', 'Whole-suite\nfitness'],
           'Worked fitness for condition 6: a == b', [.25, .15, .15, .15, .15, .15], fontsize=10)
    _finish(fig)


def plot_coverage_matrix(tests, matrix):
    fig, ax = plt.subplots(figsize=(13, 4))
    palette = ['#e2e8f0', '#fed7aa', '#16a34a']
    ax.imshow(matrix, cmap=ListedColormap(palette), vmin=0, vmax=2, aspect='auto')
    ax.set_yticks(range(len(tests)), [f'{test}' + (' (duplicate)' if i == len(tests)-1 else '') for i, test in enumerate(tests)])
    ax.set_xticks(range(len(matrix[0])), [f'{i}/{v}' for i in range(len(matrix[0])//2) for v in ['T', 'F']], fontsize=8)
    ax.set(xlabel='Atomic condition / outcome', ylabel='Tests in the suite', title=f'Test–goal coverage matrix ({len(tests)} executions)')
    ax.legend(handles=[Patch(color=color, label=label) for color, label in zip(palette, ['Not reached', 'Reached; positive distance', 'Covered'])],
              loc='upper center', bbox_to_anchor=(.5, -.2), ncol=3, fontsize=9)
    _finish(fig)


def plot_suite_comparison(traces):
    fig, grid = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    axes = grid.ravel()
    budget = max(trace['budget'] for trace in traces.values())
    for name, trace in traces.items():
        executions, fitness = zip(*trace['fitness_progress'])
        axes[0].step(executions, fitness, where='post', label=name)
        spent, coverage, _ = zip(*trace['coverage_progress'])
        axes[1].step(spent, coverage, where='post', label=name)
        axes[2].plot(trace['generation_evaluations'], trace['size'], label=name)
        axes[3].step(trace['generation_evaluations'], range(1, len(trace['size']) + 1),
                     where='post', label=name)
    for ax, title, ylabel in zip(axes, ['Suite fitness', 'Goal coverage', 'Suite size', 'Generations'],
                                 ['Best suite distance', 'Goals covered by one suite',
                                  'Mean tests per suite', 'Generations started']):
        ax.set(ylabel=ylabel, title=title, xlim=(0, budget))
    axes[2].set_yscale('log')
    axes[1].legend(fontsize=8, loc='lower right')
    fig.supxlabel('Test executions')
    fig.suptitle('Suite length controls (seed 0)')
    _finish(fig)


def plot_mosa_step(values, new_values):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, matrix, active, names, title in [
            (axes[0], np.array(values), [0, 1, 2], ['A — specialist', 'B — specialist', 'C — specialist', 'D — compromise'], 'Before: 3 active goals'),
            (axes[1], np.array(values + [new_values]), [1, 2], ['A', 'B — specialist', 'C — specialist', 'D', 'E — archived'], 'After E covers goal 0')]:
        ax.imshow(matrix, cmap='Blues_r', vmin=0, vmax=1, aspect='auto')
        for col in range(3):
            for row in range(len(matrix)):
                ax.text(col, row, f'{matrix[row, col]:.1f}', ha='center', va='center',
                        color='white' if matrix[row, col] < .4 else 'black')
            if col in active:
                row = np.argmin(matrix[:, col])
                ax.add_patch(Rectangle((col-.48, row-.48), .96, .96, fill=False, edgecolor='#dc2626', linewidth=3))
            else:
                ax.add_patch(Rectangle((col-.5, -.5), 1, len(matrix), color='grey', alpha=.35))
        ax.set_xticks(range(3), ['Goal 0', 'Goal 1', 'Goal 2'])
        ax.set_yticks(range(len(names)), names, fontsize=9)
        ax.set_title(title)
    fig.suptitle('MOSA preference sorting and the preferred front')
    _finish(fig)


def plot_mosa_run(coverage_history, front_history, goal_count, *, detail_executions):
    executions, covered = zip(*coverage_history)
    remaining = goal_count - np.asarray(covered)
    first_full = next((spent for spent, count in coverage_history if count == goal_count), None)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 4.6), sharex='col', sharey='row')
    detail = min(detail_executions, executions[-1])
    for (coverage_ax, fronts_ax), (limit, label) in zip(
        axes.T, [(detail, f'First {detail:,} executions'), (executions[-1], 'Full run')]
    ):
        coverage_ax.step((0, *executions), (goal_count, *remaining), where='post', color='#2563eb')
        coverage_ax.set(title=label, ylim=(-0.5, goal_count + 1))
        if front_history:
            ranked_at, front_counts = zip(*front_history)
            fronts_ax.step(ranked_at, front_counts, where='post', color='#0f766e')
        fronts_ax.set_xlim(0, limit)

    axes[0, 0].set_ylabel('Uncovered goals')
    axes[1, 0].set_ylabel('Non-empty fronts')
    fig.supxlabel('Test executions, including initialisation')
    for ax in axes.flat:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis='y', alpha=.2)
        if first_full is not None:
            ax.axvline(first_full, color='#64748b', linestyle='--', linewidth=1)
    if first_full is not None:
        fig.suptitle(f'Full coverage by {first_full:,} test executions')
    _finish(fig)


def plot_mosa_mio_coverage(mosa_history, mio_history, goal_count, *, detail_executions):
    mosa_executions, mosa_covered = zip(*mosa_history)
    mio_executions, mio_covered, focused = zip(*mio_history)
    mosa_remaining = goal_count - np.asarray(mosa_covered)
    mio_remaining = goal_count - np.asarray(mio_covered)
    focused_at = next((spent for spent, active in zip(mio_executions, focused) if active), None)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    budget = max(mosa_executions[-1], mio_executions[-1])
    detail = min(detail_executions, budget)
    windows = [(detail, f'First {detail:,} executions'), (budget, 'Full runs')]
    for ax, (limit, label) in zip(axes, windows):
        ax.step((0, *mosa_executions), (goal_count, *mosa_remaining),
                where='post', color='#2563eb', label='MOSA')
        ax.step((0, *mio_executions), (goal_count, *mio_remaining),
                where='post', color='#0f766e', linestyle='--', label='MIO')
        ax.set(title=label, xlim=(0, limit), ylim=(-0.5, goal_count + 1))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis='y', alpha=.2)
        if focused_at is not None and focused_at <= limit:
            ax.axvline(focused_at, color='#b45309', linestyle=':',
                       label=f'MIO enters focused phase after {focused_at:,}')
    axes[0].set_ylabel('Uncovered goals')
    axes[1].legend(fontsize=9)
    fig.supxlabel('Test executions')
    _finish(fig)


def plot_cgi_progress(mosa_run, mio_run, goal_count, *, detail_executions):
    fig, (coverage_ax, events_ax) = plt.subplots(
        2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={'height_ratios': [3, 1.4]}
    )
    budget = max(mosa_run[0][-1][0], mio_run[0][-1][0])
    for row, (name, run, color, line) in enumerate([
        ('MIO', mio_run, '#0f766e', '--'),
        ('MOSA', mosa_run, '#2563eb', '-'),
    ]):
        history, first_escapes = run
        spent, covered = zip(*history)
        remaining = goal_count - np.asarray(covered)
        coverage_ax.step((0, *spent), (goal_count, *remaining), where='post',
                         color=color, linestyle=line, label=name)
        for behaviour, marker in [('valid', 'o'), ('invalid', 'x')]:
            first = first_escapes.get(behaviour)
            if first is None or first > detail_executions:
                continue
            events_ax.scatter(first, row, marker=marker, color=color, s=35)
            events_ax.annotate(f'{behaviour.capitalize()} at {first}', (first, row),
                               xytext=(5, 6), textcoords='offset points', color=color, fontsize=9)

    coverage_ax.set(title=f'First {detail_executions:,} of {budget:,} test executions',
                    ylabel='Uncovered goals', ylim=(-0.5, goal_count + 0.5))
    coverage_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    coverage_ax.legend(fontsize=9)
    coverage_ax.grid(axis='y', alpha=.2)
    events_ax.set(xlim=(0, detail_executions), ylim=(-0.5, 1.7), xlabel='Test executions',
                  title='First escape of each kind')
    events_ax.set_yticks([0, 1], ['MIO', 'MOSA'])
    events_ax.grid(axis='x', alpha=.2)
    _finish(fig)


def plot_seeding_summary(configurations, costs, total):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), gridspec_kw={'height_ratios': [1, 1.4]})
    labels = list(configurations)
    rates = [np.mean([n == total for n, _ in configurations[name]]) for name in labels]
    axes[0].bar(labels, rates, color=['#64748b', '#16a34a', '#ea580c', '#9333ea'])
    axes[0].set(ylabel='All-goal success fraction', ylim=(0, 1.15), title='30 runs per configuration; the same execution cap')
    for i, rate in enumerate(rates):
        axes[0].text(i, rate+.035, f'{round(rate*30)}/30', ha='center')
    import os
    replay = os.environ.get('LLM_MODE', 'replay') == 'replay'
    rows = []
    information = ['Observed distances', 'Source literals', 'Source + target prompt', 'Observed distances']
    for name, access in zip(labels, information):
        metrics = costs[name]
        requests = np.median([row['model_requests'] for row in metrics])
        rows.append([name, access, f"{np.median([r['test_executions'] for r in metrics]):.0f}",
                     f"{np.median([r['hook_executions'] for r in metrics]):.0f}",
                     f'{requests:.0f}', '0' if replay else f'{requests:.0f}',
                     f"{np.median([r['elapsed_seconds'] for r in metrics]):.3f}"])
    _table(axes[1], rows, ['Configuration', 'Information', 'Tests', 'Local-search\ntests', 'Model\nrequests', 'Live model\ncalls', 'Elapsed\nseconds'],
           'Median observed costs per run — replay time excludes model generation' if replay else 'Median observed costs per run',
           [.21, .23, .09, .12, .11, .12, .12], fontsize=9)
    _finish(fig)


def plot_coverage_progress(configurations, total, budget):
    fig, ax = plt.subplots(figsize=(10, 4))
    grid = np.arange(25, budget + 1, 25)
    colors = ['#2563eb', '#16a34a', '#f97316', '#9333ea']
    styles = ['-', '-', '--', ':']
    for (label, results), color, style in zip(configurations.items(), colors, styles):
        curves = []
        for _, history in results:
            x, y = np.array(history).T
            positions = np.maximum(0, np.searchsorted(x, grid, side='right') - 1)
            curves.append(y[positions])
        curves = np.array(curves)
        ax.step(grid, curves.mean(axis=0), where='post', label=label, color=color, linestyle=style, linewidth=2)
        ax.fill_between(grid, curves.min(axis=0), curves.max(axis=0), step='post', color=color, alpha=.09)
    ax.axhline(total, color='grey', linestyle=':')
    ax.set(xlabel='Test executions, including initialisation and local search', ylabel='Goals covered',
           title='Mean coverage; shading = minimum–maximum across 30 seeds', ylim=(4.5, total+.3))
    ax.set_yticks(range(5, total + 1))
    ax.legend(fontsize=9)
    _finish(fig)


def plot_seed_coverage(baseline, seeded, labels):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, trace, label in zip(axes, [baseline, seeded], ['MOSA', 'MOSA + recorded LLM seed']):
        ax.imshow(np.array([row['covered'] for row in trace]).T, aspect='auto', cmap='binary', vmin=0, vmax=1)
        ax.set(title=label, xlabel='Generation')
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
    _finish(fig)
def plot_seed_timing(baseline, seeded, target_index):
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True)
    for trace, label, style in [(baseline, 'MOSA', '-'), (seeded, 'MOSA + model seed', '--')]:
        x = [row['evaluations'] for row in trace]
        axes[0].step(x, [sum(row['covered']) for row in trace], where='post', label=label, linestyle=style)
        axes[1].step(x, [row['goal_distances'][target_index] for row in trace], where='post', label=label, linestyle=style)
    marked = False
    for row in seeded:
        if row['seeded']:
            for ax in axes:
                ax.axvline(row['trigger_at'], linestyle=':', color='#9333ea', label='Seed requested' if ax is axes[0] and not marked else None)
                ax.axvline(row['evaluations'], linestyle='--', color='#16a34a', label='Coverage recorded at generation end' if ax is axes[0] and not marked else None)
            marked = True
    axes[0].set(ylabel='Goals covered', title='Coverage and distance after a model seed request')
    axes[0].set_yticks(range(5, 9))
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel='Test executions', ylabel='Best observed normalised\ndistance to magic-string goal', ylim=(-.02, 1.02))
    axes[1].legend(fontsize=9)
    _finish(fig)


def plot_seed_trace(baseline, seeded, labels, target_index):
    plot_seed_coverage(baseline, seeded, labels)
    plot_seed_timing(baseline, seeded, target_index)


def plot_composed_ticket(outcomes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={'width_ratios': [1, 1.5]})
    axes[0].axis('off')
    axes[0].text(.05, .88, 'len(s) == 6\n       ↓\ns.startswith("kiwi")\n       ↓\ns[4:] == str(6 * 7)', family='monospace', fontsize=14, va='top')
    axes[0].set_title('Ticket validation constraints')
    rows = []
    for label, candidate, result in outcomes:
        rows.append([label, repr(candidate), str(result), '✓' if result == 100 else '—'])
    _table(axes[1], rows, ['Source baseline', 'Candidate', 'Result', 'Accepted'],
           'One execution per proposed candidate', [.41, .25, .17, .17], fontsize=9)
    _finish(fig)


def show_search_step(function, first=None, last=None):
    """Display an excerpt of the executed implementation, without copying its logic."""
    import inspect
    import textwrap
    from IPython.display import Code, display
    lines = inspect.getsource(function).splitlines()
    start = next(i for i, line in enumerate(lines) if first in line) if first else 0
    end = next(i for i, line in enumerate(lines[start:], start) if last in line) + 1 if last else len(lines)
    display(Code(textwrap.dedent('\n'.join(lines[start:end])), language='python'))


def plot_equality_landscape(codes, equality_distances, character_distances):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(list(codes), equality_distances, color='tab:red')
    axes[0].set(title='Equality: s == "kiwi42"', xlabel='First character (ASCII)',
                ylabel='Distance (0 = match)', ylim=(-.1, 1.1))
    axes[1].plot(list(codes), character_distances, color='tab:blue')
    axes[1].set(title='Character-sum branch distance', xlabel='First character (ASCII)',
                ylabel='Distance to target')
    fig.suptitle('Fitness landscapes for single-character changes')
    _finish(fig)


def plot_baseline_coverage(history, total):
    fig, ax = plt.subplots(figsize=(9, 3.7))
    evaluations, covered = zip(*history)
    ax.step(evaluations, covered, where='post')
    ax.axhline(total, color='grey', linestyle=':', label='All goals')
    ax.set(xlabel='Test executions, including initialisation', ylabel='Goals covered',
           title='Coverage under unseeded MOSA', ylim=(-.2, total+.3))
    ax.set_yticks(range(total + 1))
    ax.legend(fontsize=9)
    _finish(fig)


def plot_codamosa_workflow():
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    labels = [
        ('MOSA population', 'Execute candidate inputs\nupdate coverage archive'),
        ('Coverage stall?', '15 generations with\nno new covered goal'),
        ('Source-guided request', 'Fixed function source\n+ uncovered condition'),
        ('Seed inputs', 'Parse suggestion; fill\nunevaluated offspring slots'),
    ]
    for i, (heading, detail) in enumerate(labels):
        x = .015 + .25 * i
        ax.add_patch(FancyBboxPatch((x, .43), .218, .36, boxstyle='round,pad=.008',
                                   facecolor='#eff6ff', edgecolor='#2563eb'))
        ax.text(x+.109, .70, heading, ha='center', va='center', weight='bold', fontsize=10)
        ax.text(x+.109, .56, detail, ha='center', va='center', fontsize=9)
        if i < 3:
            ax.annotate('', (x+.243, .61), (x+.226, .61),
                        arrowprops={'arrowstyle': '->', 'lw': 1.4})
    ax.plot([.87, .87, .125], [.42, .26, .26], color='0.4')
    ax.annotate('', (.125, .42), (.125, .26), arrowprops={'arrowstyle': '->', 'color': '0.4'})
    ax.text(.50, .29, 'Continue ordinary mutation, crossover and selection', ha='center', fontsize=10)
    ax.text(.50, .10, 'The program under test stays fixed; the searched objects are test inputs.',
            ha='center', fontsize=10)
    ax.set_title('Stagnation-triggered seeding')
    _finish(fig)


def plot_seeding_success(configurations, total, budget):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    labels = list(configurations)
    runs = len(configurations[labels[0]])
    successes = [configurations[name].count(total) for name in labels]
    bars = ax.bar(labels, successes, color=['#64748b', '#16a34a', '#ea580c'])
    ax.set(ylabel='Runs with all goals covered', ylim=(0, runs * 1.18),
           title=f'{runs} matched seeds with {budget:,} test executions per run')
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.bar_label(bars, labels=[f'{n}/{runs}' for n in successes], padding=4)
    _finish(fig)


def plot_seeding_costs(costs):
    import os
    replay = os.environ.get('LLM_MODE', 'replay') == 'replay'
    information = ['Observed distances', 'Source literals', 'Source + target prompt', 'Observed distances']
    rows = []
    for (name, metrics), access in zip(costs.items(), information):
        requests = np.median([row['model_requests'] for row in metrics])
        rows.append([name, access, f"{np.median([r['test_executions'] for r in metrics]):.0f}",
                     f"{np.median([r['hook_executions'] for r in metrics]):.0f}",
                     f'{requests:.0f}', '0' if replay else f'{requests:.0f}',
                     f"{np.median([r['elapsed_seconds'] for r in metrics]):.3f}"])
    fig, ax = plt.subplots(figsize=(12, 3))
    _table(ax, rows, ['Configuration', 'Information', 'Tests', 'Local-search\ntests', 'Model\nrequests',
                     'Live model\ncalls', 'Elapsed\nseconds'],
           'Median costs per run; replay excludes model-generation time' if replay else 'Median costs per run',
           [.21, .23, .09, .12, .11, .12, .12], fontsize=9)
    _finish(fig)


def plot_codamosa_scope():
    fig, ax = plt.subplots(figsize=(11, 3.3))
    rows = [
        ['Searched object', 'Character-string inputs', 'Executable test cases / call sequences'],
        ['Target selection', 'One fixed ticket function', 'Under-covered callables'],
        ['Integrating replies', 'Parse a string, copy into offspring', 'Translate generated code into test representation'],
        ['Feedback', 'Executed coverage and distance', 'Executed coverage'],
    ]
    _table(ax, rows, ['Aspect', 'This teaching prototype', 'CodaMosa tool'],
           'From magic strings to valid API calls; both search for tests', [.18, .35, .47], fontsize=9)
    _finish(fig)


def plot_suite_baseline(run):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    executions, fitness = zip(*run['fitness_progress'])
    axes[0].step(executions, fitness, where='post')
    axes[0].set(xlabel='Actual test executions', ylabel='Best suite distance', title='Best suite distance')
    axes[1].plot(run['generation_evaluations'], run['size'])
    axes[1].set(xlabel='Actual test executions', ylabel='Mean tests per suite', title='Mean suite size')
    _finish(fig)


def plot_goal_comparison(results):
    fig, ax = plt.subplots(figsize=(9, 3.7))
    ax.boxplot(list(results.values()))
    ax.set_xticks(range(1, len(results) + 1), list(results))
    for i, values in enumerate(results.values(), 1):
        ax.scatter(np.linspace(i-.12, i+.12, len(values)), values, s=22, alpha=.7)
    ax.set(ylabel='Fraction of goals covered', title='MOSA and MIO: common seeds and equal test-execution caps')
    _finish(fig)


def plot_branch_landscape(distance):
    x, y = np.meshgrid(np.linspace(-10, 10, 80), np.linspace(-10, 10, 80))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    field = ax.contourf(x, y, distance(x, y), levels=20, cmap='viridis')
    ax.plot(2 * (np.linspace(-6, 4, 100) + 1), np.linspace(-6, 4, 100), '--',
            color='white', label='Target: x = 2(y + 1)')
    ax.set(xlabel='x', ylabel='y', title='Branch distance over the input space')
    ax.legend(fontsize=9)
    fig.colorbar(field, ax=ax, label='Distance')
    _finish(fig)
