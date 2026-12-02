"""Small reference calculations and figures for the MOO Part 2 notebook."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from sbse_support import hypervolume_2d


def raw_hypervolume(points, reference):
    """Profit/value is maximised; cost is minimised."""
    return hypervolume_2d([(-p, c) for p, c in points], (-reference[0], reference[1]))


def contributions(points, reference):
    total = raw_hypervolume(points, reference)
    return [total - raw_hypervolume(points[:i] + points[i+1:], reference)
            for i in range(len(points))]


def exact_spl(model, chunk_size=65536):
    """Enumerate this small model, including every root-off bitvector.

    Use bounded batches rather than materialising the entire Boolean cube.
    Return feasible configurations and distinct nondominated (value, cost) pairs.
    This is a teaching reference calculation, not a scalable SPL solver.
    """
    features = model["features"]
    n = len(features)
    if not 0 < n <= 24 or [f["id"] for f in features] != list(range(n)):
        raise ValueError("Exact reference needs at most 24 consecutively numbered features")
    groups = {}
    for f in features:
        if f["type"] == "xor":
            groups.setdefault(f["parent"], []).append(f["id"])
    feasible = []
    for start in range(0, 1 << n, chunk_size):
        numbers = np.arange(start, min(start + chunk_size, 1 << n), dtype=np.uint32)
        bits = ((numbers[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.uint8)
        valid = bits[:, 0] == 1
        for f in features:
            i, parent, kind = f["id"], f["parent"], f["type"]
            if kind == "mandatory":
                valid &= bits[:, i] == bits[:, parent]
            elif kind == "optional":
                valid &= bits[:, i] <= bits[:, parent]
        for parent, children in groups.items():
            valid &= bits[:, children].sum(axis=1) == bits[:, parent]
        for rule in model["constraints"]:
            a, b = bits[:, rule["from"]], bits[:, rule["to"]]
            if rule["type"] == "requires":
                valid &= a <= b
            elif rule["type"] == "excludes":
                valid &= a + b <= 1
            else:
                raise ValueError(f"Unknown constraint: {rule['type']}")
        feasible.append(bits[valid])
    feasible = np.concatenate(feasible)
    values = feasible @ np.array([f["value"] for f in features])
    costs = feasible @ np.array([f["cost"] for f in features])
    best_value = -np.inf
    front = []
    for cost in sorted(set(costs)):
        value = int(values[costs == cost].max())
        if value > best_value:
            front.append((value, int(cost)))
            best_value = value
    return feasible, front


def _axes(ax, title, value="Profit (maximise →)"):
    ax.set(xlabel=value, ylabel="Cost (minimise ↓)", title=title)
    ax.grid(alpha=0.15)


def plot_sms_deletion(points, reference):
    """Shade exclusive rectangles, not the strips used to sum total HV."""
    labels = list("ABCD")
    delta = contributions(points, reference)
    removed = int(np.argmin(delta))
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharex=True, sharey=True)
    for ax in axes:
        for i, ((p, c), label) in enumerate(zip(points, labels)):
            previous_p = reference[0] if i == 0 else points[i-1][0]
            next_c = reference[1] if i+1 == len(points) else points[i+1][1]
            ax.add_patch(Rectangle((previous_p, c), p-previous_p, next_c-c,
                                   color=colors[i], alpha=0.25))
            ax.scatter(p, c, color=colors[i], s=65, zorder=3)
            ax.annotate(f"{label}: ΔHV={delta[i]:g}", (p, c), xytext=(6, -15),
                        textcoords="offset points", fontsize=9)
        ax.scatter(*reference, marker="x", color="black", label="Reference (0, 10)")
        ax.scatter(*points[removed], s=240, facecolors="none", edgecolors="red",
                   linewidths=2, label=f"Delete {labels[removed]}")
        ax.set(xlim=(-0.5, 10.5), ylim=(0, 11))
        ax.legend(fontsize=8, loc="upper right")
    _axes(axes[0], f"One front: HV = {raw_hypervolume(points, reference):g}")
    axes[1].scatter(9, 0.5, marker="*", s=150, color="black")
    axes[1].annotate("E: front 1", (9, 0.5), xytext=(-55, 12), textcoords="offset points")
    _axes(axes[1], "Two fronts: shade contributions within front 2")
    fig.tight_layout()
    plt.show()


def plot_product_example(model, before, after, value, cost):
    """Draw the relevant subtree; all other optional branches are omitted."""
    positions = {0: (0.5, 1), 1: (0.08, 0.63), 2: (0.5, 0.63),
                 5: (0.5, 0.17), 6: (0.91, 0.63), 7: (0.91, 0.17)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, config, title in zip(axes, [before, after], ["Raw: Camera is missing", "Decoded: Media and Camera added"]):
        for child in (1, 2, 5, 6, 7):
            parent = model["features"][child]["parent"]
            x, y = positions[parent]
            xx, yy = positions[child]
            ax.plot([x, xx], [y, yy], color="0.65", zorder=0)
        for fid, (x, y) in positions.items():
            added = config[fid] and not before[fid]
            face = "#c5ebc5" if added else "#d9e9fc" if config[fid] else "#ffe0df"
            ax.text(x, y, model["features"][fid]["name"], ha="center", va="center",
                    fontsize=9, bbox=dict(boxstyle="round,pad=0.45", facecolor=face, edgecolor="0.4"))
        ax.annotate("", xy=(0.82, 0.17), xytext=(0.65, 0.17),
                    arrowprops=dict(arrowstyle="->", color="firebrick"))
        ax.text(0.735, 0.25, "requires", ha="center", fontsize=8, color="firebrick")
        ax.set(title=f"{title}\nValue {value(config)}, cost {cost(config)}", xlim=(-0.06, 1.08), ylim=(-0.05, 1.22))
        ax.axis("off")
    fig.suptitle("Relevant feature subtree: blue selected, red absent, green added", fontsize=11)
    fig.tight_layout()
    plt.show()


def plot_crossover_parents(features, parents):
    """Relate the two selected feature subtrees to their bitvector positions."""
    positions = {0: (0.46, 0.94), 1: (0.08, 0.63), 2: (0.66, 0.63),
                 3: (0.30, 0.28), 4: (0.65, 0.28), 5: (1.00, 0.28)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (label, config), color in zip(axes, parents, ["#dbeafe", "#ffedd5"]):
        for i in range(1, 6):
            x, y = positions[features[i]["parent"]]
            xx, yy = positions[i]
            ax.plot([x, xx], [y, yy], color="0.65", linewidth=1.2, zorder=0)
        for i, (x, y) in positions.items():
            ax.text(x, y, f"{features[i]['name']}\nbit {i} = {config[i]}",
                    ha="center", va="center", fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.4", facecolor=color if config[i] else "white",
                              edgecolor="0.3", linestyle="solid" if config[i] else "dashed"))
        ax.text(0.66, 0.45, "exactly one screen", ha="center", fontsize=9, color="darkblue")
        for i in range(6):
            x = 0.12 + 0.16 * i
            ax.text(x, -0.02, str(config[i]), ha="center", va="center", fontsize=13,
                    bbox=dict(boxstyle="square,pad=0.3", facecolor=color, edgecolor="0.6"))
            ax.text(x, -0.14, f"bit {i}", ha="center", fontsize=8)
        ax.axvline(0.68, ymin=0.15, ymax=0.26, color="firebrick", linestyle="--")
        ax.text(0.68, -0.26, "cut after bit 3 (BasicScreen)", ha="center", fontsize=9, color="firebrick")
        ax.set(title=f"{label}: valid product", xlim=(-0.10, 1.15), ylim=(-0.33, 1.10))
        ax.axis("off")
    fig.suptitle("Same feature tree, different selections; bitvectors use the same feature order", fontsize=12)
    fig.text(0.5, 0.02, "Filled nodes are selected; dashed nodes are omitted. Other optional branches (bits 6–19) are all off.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    plt.show()


def plot_crossover_screens(rows):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow([bits for _, bits, _ in rows], cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for y, (_, bits, _) in enumerate(rows):
        for x, bit in enumerate(bits):
            ax.text(x, y, str(bit), ha="center", va="center", color="white" if bit else "black", fontsize=15)
    ax.axvline(0.5, color="tab:red", linewidth=2, linestyle="--")
    ax.set_xticks(range(3), ["BasicScreen\nbit 3", "ColorScreen\nbit 4", "HighResScreen\nbit 5"])
    ax.set_yticks(range(4), [f"{label}: {v} violation(s)" for label, _, v in rows])
    ax.set_title("Swap the suffix after bit 3: child A gets two screens; child B gets none")
    fig.tight_layout()
    plt.show()


def plot_penalty_shift(valid_points, invalid_point, violation_count):
    fig, ax = plt.subplots(figsize=(8, 4.7))
    if valid_points:
        ax.scatter(*zip(*valid_points), color="tab:green", label="Feasible products: unchanged scores")
    p, c = invalid_point
    ax.scatter(p, c, color="tab:red", marker="x", s=90, label=f"Invalid raw product: ({p}, {c})")
    for weight, color in [(2, "tab:blue"), (10, "tab:orange"), (30, "tab:purple")]:
        point = (p-weight*violation_count, c+weight*violation_count)
        ax.annotate("", xy=point, xytext=(p, c), arrowprops=dict(arrowstyle="->", color=color))
        ax.scatter(*point, color=color, label=f"λ={weight}: ({point[0]}, {point[1]})")
    _axes(ax, "Penalty moves scores; it leaves the invalid product unchanged", "Value / penalised value (maximise →)")
    ax.set_ylabel("Cost / penalised cost (minimise ↓)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_spl_fronts(strategies, exact_front, value, cost, violations):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(*zip(*exact_front), ".--", color="black", linewidth=1, markersize=4,
            label="Exact feasible front (discrete products)")
    for name, front, decode, color in strategies:
        configs = [decode(ind) for ind in front]
        for invalid, marker in [(False, "o"), (True, "x")]:
            points = sorted({(value(c), cost(c)) for c in configs if bool(violations(c)) == invalid})
            if points:
                style = dict(facecolors="none", edgecolors=color, s=90) if name == "repair" else dict(color=color, s=35)
                ax.scatter(*zip(*points), marker=marker, **style,
                           label=f"{name}: {'infeasible' if invalid else 'feasible'}", zorder=3)
    _axes(ax, "Search fronts against every feasible trade-off", "Raw user value (maximise →)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.show()


def animate_spl_population(frames, exact_front, strategy, raw_bounds, interval=180):
    """Animate immutable observations, using only a private figure and artists."""
    from matplotlib.animation import FuncAnimation

    names = {"ignore": "Ignore constraints", "penalty": "Penalise violations", "repair": "Repair before scoring"}
    selection = {"ignore": "Selection uses raw objectives", "penalty": "Selection uses penalised objectives",
                 "repair": "Selection uses repaired products"}
    spl_fig, spl_axes = plt.subplots(1, 2, figsize=(11.4, 4.8), sharex=True, sharey=True)
    raw_limit = np.asarray(raw_bounds, dtype=float)
    scored = np.concatenate([np.asarray(frame["scored"], dtype=float) for frame in frames])
    low = np.minimum(scored.min(axis=0), 0)
    high = np.maximum(scored.max(axis=0), raw_limit)
    pad = np.maximum(high - low, 1) * 0.04
    for ax in spl_axes:
        ax.plot(*zip(*exact_front), ".--", color="black", linewidth=1, markersize=3,
                label="Exact feasible front", alpha=0.65)
        ax.grid(alpha=0.15)
        ax.set(xlim=(low[0]-pad[0], high[0]+pad[0]), ylim=(low[1]-pad[1], high[1]+pad[1]))
        ax.tick_params(axis="y", labelleft=True)
    spl_axes[0].set(title="Stored population: raw objectives", xlabel="Raw user value (maximise →)",
                    ylabel="Raw cost (minimise ↓)")
    spl_axes[1].set(title=selection[strategy], xlabel="Value used for selection (maximise →)",
                    ylabel="Cost used for selection (minimise ↓)")
    raw_good = spl_axes[0].scatter([], [], color="tab:green", s=35, label="Feasible genotype")
    raw_bad = spl_axes[0].scatter([], [], color="tab:red", marker="x", s=38, label="Infeasible genotype")
    ranked_good = spl_axes[1].scatter([], [], color="tab:green", s=40, label="Feasible product")
    ranked_bad = spl_axes[1].scatter([], [], color="tab:red", marker="x", s=38, label="Infeasible product")
    original = spl_axes[1].scatter([], [], color="0.65", marker="x", s=25,
                                   label="Raw position before change" if strategy != "ignore" else "_unused")
    count = len(frames[0]["raw"])
    arrows = spl_axes[1].quiver(np.zeros(count), np.zeros(count), np.zeros(count), np.zeros(count),
                                angles="xy", scale_units="xy", scale=1, color="0.5", alpha=0.45, width=0.003)
    for ax in spl_axes:
        ax.legend(fontsize=8, loc="upper left")
    heading = spl_fig.suptitle("")
    raw_status = spl_fig.text(0.27, 0.025, "", ha="center", fontsize=9)
    ranked_status = spl_fig.text(0.76, 0.025, "", ha="center", fontsize=9)
    total = frames[-1]["evaluations"]

    def update(index):
        frame = frames[index]
        raw = np.asarray(frame["raw"], dtype=float)
        ranked = np.asarray(frame["scored"], dtype=float)
        valid_raw = np.asarray(frame["raw_feasible"], dtype=bool)
        valid_product = np.asarray(frame["product_feasible"], dtype=bool)
        raw_good.set_offsets(raw[valid_raw])
        raw_bad.set_offsets(raw[~valid_raw])
        ranked_good.set_offsets(ranked[valid_product])
        ranked_bad.set_offsets(ranked[~valid_product])
        delta = ranked - raw
        changed = np.any(delta != 0, axis=1)
        original.set_offsets(raw[changed])
        arrows.set_offsets(raw)
        arrows.set_UVC(np.ma.masked_where(~changed, delta[:, 0]),
                       np.ma.masked_where(~changed, delta[:, 1]))
        heading.set_text(f"{names[strategy]} — generation {frame['generation']} | {frame['evaluations']:,}/{total:,} evaluations")
        raw_status.set_text(f"Feasible stored genotypes: {valid_raw.sum()}/{len(raw)}")
        ranked_status.set_text(f"Feasible products: {valid_product.sum()}/{len(raw)}; "
                               f"distinct products: {frame['distinct_products']}")

    spl_fig.tight_layout(rect=(0, 0.08, 1, 0.91))
    update(0)
    movie = FuncAnimation(spl_fig, update, frames=len(frames), interval=interval,
                          repeat_delay=1500, blit=False)
    plt.close(spl_fig)
    return movie


def plot_spl_algorithms(runs, exact_count, strategy):
    """One treatment per slide: feasible area versus distinct exact matches."""
    labels = {"ignore": "Ignoring constraints", "penalty": "Penalty λ=10",
              "repair": "Shared repair"}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))
    names = list(runs)
    panels = [("hv_ratio", 100, "Area covered by feasible products",
               "Exact-front hypervolume covered (%)", 100),
              ("recovered", 1, "Distinct exact trade-offs returned",
               f"Exact vectors returned (out of {exact_count})", exact_count)]
    for ax, (metric, scale, title, ylabel, ceiling) in zip(axes, panels):
        values = [[scale * trial[metric] for trial in runs[name]] for name in names]
        ax.boxplot(values, widths=0.5)
        for index, scores in enumerate(values, 1):
            ax.scatter(index + np.linspace(-0.07, 0.07, len(scores)), scores,
                       color="black", s=20, alpha=0.65, zorder=3)
        ax.set(xticks=range(1, len(names)+1), xticklabels=names,
               ylabel=ylabel, title=title)
        ax.tick_params(axis="x", labelrotation=15)
        ax.axhline(ceiling, color="0.5", linestyle="--", linewidth=1)
        ax.set_ylim(-0.03 * ceiling, 1.04 * ceiling)
        ax.grid(axis="y", alpha=0.2)
    trials = next(iter(runs.values()))
    budget = trials[0]["evaluations"]
    fig.suptitle(f"{labels[strategy]}: {len(trials)} seeds; {budget:,} evaluations per run",
                 fontsize=12)
    fig.tight_layout()
    plt.show()


def plot_penalty_sweep(weights, trials, exact_front, reference, value, cost, violations):
    feasibility, quality = [], []
    optimum = raw_hypervolume(exact_front, reference)
    for trial in trials:
        front = trial["front"]
        valid = [c for c in front if violations(c) == 0]
        feasibility.append(len(valid)/len(front))
        quality.append(raw_hypervolume([(value(c), cost(c)) for c in valid], reference)/optimum)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, scores, title in zip(axes, [feasibility, quality],
                                 ["Feasible fraction of returned front", "Feasible HV / exact feasible HV"]):
        ax.plot(range(len(weights)), scores, "o-")
        ax.set(xticks=range(len(weights)), xticklabels=weights, xlabel="Penalty coefficient λ",
               ylim=(-0.03, 1.05), title=title)
        ax.grid(alpha=0.2)
    fig.suptitle("Same seed and objective cap; one illustrative run per coefficient", fontsize=11)
    fig.tight_layout()
    plt.show()


def plot_repair_bias(features, inputs, repaired, feasible):
    from collections import Counter
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.7, 1]})
    x = np.arange(len(features))
    for offset, data, label in [(-0.25, inputs, "Uniform raw: sample"),
                                 (0, repaired, "Repaired same sample"),
                                 (0.25, feasible, "Uniform feasible: exact")]:
        axes[0].bar(x+offset, np.mean(data, axis=0), width=0.25, label=label)
    axes[0].set(xticks=x, xticklabels=[f["name"] for f in features], ylim=(0, 1.1),
                ylabel="Probability feature is selected", title="Compare repair with uniform feasible products")
    axes[0].tick_params(axis="x", labelrotation=65, labelsize=8)
    for label in axes[0].get_xticklabels():
        label.set_ha("right")
    axes[0].legend(fontsize=8)
    counts = Counter(map(tuple, repaired))
    top = counts.most_common(8)
    axes[1].bar(range(len(top)), [n/len(repaired) for _, n in top], color="tab:green")
    axes[1].axhline(1/len(feasible), color="black", linestyle="--", label="Uniform feasible probability")
    axes[1].set(xticks=range(len(top)), xticklabels=[f"P{i+1}" for i in range(len(top))],
                ylabel="Observed fraction after repair", title="Eight most frequent decoded products")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_feasibility(trials):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for name, trial in trials.items():
        axes[0].plot(trial["decoded_feasibility"], label=name)
    axes[1].plot(trials["repair"]["raw_feasibility"], label="Stored genotypes")
    axes[1].plot(trials["repair"]["decoded_feasibility"], label="Decoded products")
    for ax, title in zip(axes, ["Feasibility of products being scored", "Repair: genotype ≠ decoded product"]):
        ax.set(xlabel="Generation (0 = initial population)", ylabel="Fraction feasible", ylim=(-0.03, 1.03), title=title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    fig.tight_layout()
    plt.show()


def plot_progress(runs):
    budget = next(iter(runs.values()))[0]["history"][-1][0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for index, (name, trials) in enumerate(runs.items()):
        grid = sorted(set(x for trial in trials for x, _ in trial["history"]))
        curves = np.array([np.interp(grid, *np.array(trial["history"]).T) for trial in trials])
        low, med, high = np.percentile(curves, [25, 50, 75], axis=0)
        axes[0].plot(grid, med, label=name)
        axes[0].fill_between(grid, low, high, alpha=0.2)
        axes[1].scatter(index+np.linspace(-0.06, 0.06, len(trials)),
                        [t["seconds"] for t in trials], label=name)
    axes[0].set(xlabel="Objective-vector evaluations (initialisation included)",
                ylabel="Current-population hypervolume\n(higher is better)",
                title="Quality versus objective evaluations\nMedian hypervolume; shaded band = IQR")
    axes[0].legend()
    axes[1].set(xticks=range(len(runs)), xticklabels=list(runs),
                ylabel="Elapsed seconds per run (lower is better)",
                title=f"Runtime for the same evaluation budget\nEach dot = one {budget:,}-evaluation run")
    fig.text(0.5, 0.02, "Timing includes search and progress recording; animation disabled. Times depend on the machine.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    plt.show()


def plot_zdt_fronts(named_fronts, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    x = np.linspace(0, 1, 200)
    for ax in axes:
        for name, fronts in named_fronts.items():
            front = fronts[0]
            ax.scatter([p.fitness1 for p in front], [p.fitness2 for p in front], s=18, alpha=0.7, label=name)
        ax.plot(x, 1-np.sqrt(x), "k--", linewidth=2, label="Analytic Pareto front: g = 1")
        ax.set(xlabel="f1 (minimise)", ylabel="f2 (minimise)", xlim=(-0.02, 1.02))
        ax.grid(alpha=0.15)
    axes[0].set_title(f"{title}: seed 0 for every algorithm")
    axes[1].set(title="Zoom near the analytic front", ylim=(-0.05, 1.5))
    if not any(-0.05 <= p.fitness2 <= 1.5 for fronts in named_fronts.values() for p in fronts[0]):
        axes[1].text(0.5, 0.85, "No returned points in this window", ha="center",
                     transform=axes[1].transAxes, fontsize=10)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_paes_archive(before, after, candidate, removed, grid_size):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    for ax, points, title in zip(axes, [before, after], ["Full archive: A and B share a cell", "Admit E; evict one member of the crowded cell"]):
        for objective, draw in [("fitness1", ax.axvline), ("fitness2", ax.axhline)]:
            values = [getattr(p, objective) for p in points]
            for line in np.linspace(min(values), max(values), grid_size+1):
                draw(line, color="0.85", linewidth=0.7)
        for p in points:
            if p is candidate:
                continue
            ax.scatter(p.fitness1, p.fitness2, color="tab:blue")
            ax.annotate(p.label, (p.fitness1, p.fitness2), xytext=(3, 6), textcoords="offset points")
        ax.scatter(candidate.fitness1, candidate.fitness2, marker="*", s=130, color="tab:green")
        ax.annotate("E", (candidate.fitness1, candidate.fitness2), xytext=(5, 5), textcoords="offset points")
        _axes(ax, title)
    axes[1].scatter(removed.fitness1, removed.fitness2, marker="x", s=80, color="red", label=f"Evicted {removed.label}")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_spea2_scores(points):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.4]})
    for p in points:
        axes[0].scatter(p.fitness1, p.fitness2, color="tab:green" if p.raw_fitness == 0 else "tab:orange")
        axes[0].annotate(p.label, (p.fitness1, p.fitness2), xytext=(5, 5), textcoords="offset points")
    _axes(axes[0], "Green: nondominated; orange: dominated")
    table = axes[1].table(cellText=[[p.label, p.score, p.raw_fitness, f"{p.distance:.3f}", f"{p.fitness:.3f}"] for p in points],
                          colLabels=["Point", "S", "R", "Density", "F = R + D"], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)
    axes[1].set_title("Scores computed by the notebook's SPEA2 functions")
    axes[1].axis("off")
    fig.tight_layout()
    plt.show()


def plot_twoarchive_routes(routes):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for y, (candidate, destination, ca, da) in zip([0.85, 0.5, 0.15], routes):
        ax.text(0.03, y, candidate, ha="left", va="center", bbox=dict(boxstyle="round,pad=0.5", facecolor="#d9e9fc"))
        ax.annotate("", xy=(0.43, y), xytext=(0.24, y), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="0.4"))
        ax.text(0.32, y+0.08, destination, ha="center", fontsize=9)
        ax.text(0.46, y, f"CA: {', '.join(ca)}\nDA: {', '.join(da)}", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#e4f2df"))
    ax.set_title("Independent insertions into CA={A}, DA={B}; A=(2,2), B=(5,5)")
    ax.set(xlim=(0, 0.85), ylim=(0, 1))
    ax.axis("off")
    fig.tight_layout()
    plt.show()
