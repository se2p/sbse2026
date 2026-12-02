"""Plotting details kept off the algorithm slides."""
import math
import random
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def _nrp_axes(ax, title, profit_limit, cost_limit):
    ax.set(xlabel="Profit (maximise →)", ylabel="Cost (minimise ↓)",
           title=title, xlim=(0, profit_limit), ylim=(0, cost_limit))
    ax.grid(alpha=0.15)


def plot_nrp_weights(points, front, weighted_results, limits):
    """Equal-fitness lines on an exact front, alongside actual GA outcomes."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(*zip(*points), color="0.7", label="All eight releases")
    axes[0].plot(*zip(*front), "o--", color="black", label="Exact front (discrete)")
    x = np.linspace(0, 14, 200)
    for weight, color in zip((0.1, 1.4, 10), ("tab:blue", "tab:green", "tab:red")):
        best = max(front, key=lambda p: p[0] - weight * p[1])
        score = best[0] - weight * best[1]
        axes[0].plot(x, (x - score) / weight, color=color,
                     label=f"Equal score through optimum: λ={weight:g}")
        axes[0].scatter(*best, s=140, facecolors="none", edgecolors=color)
    axes[0].scatter([2, 5], [2, 4], marker="x", s=90, color="tab:orange",
                    label="Nondominated, never a weighted-sum optimum")
    _nrp_axes(axes[0], "Weighted fitness: profit − λ × cost", 14, 10)
    for label, solution in weighted_results:
        axes[1].scatter(solution.fitness1, solution.fitness2, s=65, label=label)
    _nrp_axes(axes[1], "Three weighted GA runs on nrp1", *limits)
    for ax in axes:
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_nrp_dominance(points, selected):
    fig, ax = plt.subplots(figsize=(7, 5))
    p, c = selected.fitness1, selected.fitness2
    ax.add_patch(Rectangle((0, c), p, 10-c, color="tab:red", alpha=0.12,
                           label="Selected point dominates (except itself)"))
    ax.add_patch(Rectangle((p, 0), 10-p, c, color="tab:green", alpha=0.12,
                           label="Dominates selected point (except itself)"))
    ax.add_patch(Rectangle((0, 0), p, c, color="0.8", alpha=0.2))
    ax.add_patch(Rectangle((p, c), 10-p, 10-c, color="0.8", alpha=0.2,
                           label="Trade-offs: incomparable in the interiors"))
    ax.axvline(p, color="0.6", linestyle=":")
    ax.axhline(c, color="0.6", linestyle=":")
    for i, point in enumerate(points, 1):
        ax.scatter(point.fitness1, point.fitness2, color="black")
        ax.annotate(f"x{i}", (point.fitness1, point.fitness2), xytext=(6, 7),
                    textcoords="offset points")
    _nrp_axes(ax, "Dominance around x1: higher profit, lower cost", 10, 10)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_nrp_crowding(front, selected):
    ordered = sorted(front, key=lambda p: p.fitness1)
    focus = next(i for i, point in enumerate(ordered) if point is selected)
    previous, following = ordered[focus-1], ordered[focus+1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([p.fitness1 for p in ordered], [p.fitness2 for p in ordered], "o--")
    ax.add_patch(Rectangle((previous.fitness1, previous.fitness2),
                           following.fitness1-previous.fitness1,
                           following.fitness2-previous.fitness2,
                           facecolor="tab:orange", alpha=0.2, edgecolor="black"))
    for i, point in enumerate(ordered, 1):
        value = "∞" if math.isinf(point.distance) else f"{point.distance:.3f}"
        ax.annotate(f"C{i}: {value}", (point.fitness1, point.fitness2),
                    xytext=(7, -14), textcoords="offset points", fontsize=9)
    ax.scatter(selected.fitness1, selected.fitness2, s=100, color="tab:orange", zorder=4)
    _nrp_axes(ax, "Crowding distance: neighbour gaps / objective ranges", 11, 10)
    ax.text(0.04, 0.96, "Orange box marks C3's neighbour gaps\n(boundary distances are infinite)",
            transform=ax.transAxes, va="top", fontsize=9)
    fig.tight_layout()
    plt.show()


def plot_nsgaii_survival(combined, fronts, survivors, parent_count):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharex=True, sharey=True)
    colors = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    for i, point in enumerate(combined):
        marker = "o" if i < parent_count else "^"
        axes[0].scatter(point.fitness1, point.fitness2, marker=marker,
                        color="tab:blue" if i < parent_count else "tab:orange")
        axes[0].annotate(point.label, (point.fitness1, point.fitness2),
                         xytext=(4, 5), textcoords="offset points", fontsize=8)
    for rank, indices in enumerate(fronts):
        for index in indices:
            point = combined[index]
            for ax in axes[1:]:
                ax.scatter(point.fitness1, point.fitness2, color=colors[rank % len(colors)])
                ax.annotate(point.label, (point.fitness1, point.fitness2),
                            xytext=(4, 5), textcoords="offset points", fontsize=8)
        axes[1].scatter([], [], color=colors[rank % len(colors)], label=f"Front {rank+1}")
    axes[2].scatter([p.fitness1 for p in survivors], [p.fitness2 for p in survivors],
                    s=170, facecolors="none", edgecolors="black", linewidths=1.5,
                    label="Survives")
    for ax, title in zip(axes, ("1. Combine parents ○ and offspring △",
                                "2. Sort into fronts", "3. Fill six places: all F1 + two F2")):
        _nrp_axes(ax, title, 10, 10)
    axes[1].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_distance_arrows(candidate, reference, scales):
    candidate = np.array([(p.fitness1/scales[0], p.fitness2/scales[1]) for p in candidate])
    reference = np.array([(p.fitness1/scales[0], p.fitness2/scales[1]) for p in reference])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for ax, sources, targets, title in zip(axes, (candidate, reference), (reference, candidate),
                                          ("GD: candidate → nearest reference", "IGD: reference → nearest candidate")):
        ax.scatter(*reference.T, marker="x", s=70, color="black", label="Exact reference front")
        ax.scatter(*candidate.T, s=90, facecolors="none", edgecolors="tab:blue", label="Candidate set")
        for source in sources:
            target = min(targets, key=lambda t: np.linalg.norm(source-t))
            ax.annotate("", xy=target, xytext=source,
                        arrowprops={"arrowstyle": "->", "color": "tab:orange", "lw": 1.5})
        _nrp_axes(ax, title, 1.08, 1.08)
        ax.set(xlabel="Normalised profit (maximise →)", ylabel="Normalised cost (minimise ↓)")
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_nrp_comparison(ga_solution, front, limits):
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = sorted(front, key=lambda p: p.fitness1)
    ax.plot([p.fitness1 for p in ordered], [p.fitness2 for p in ordered], "o--",
            label="NSGA-II front (different releases)")
    ax.scatter(ga_solution.fitness1, ga_solution.fitness2, marker="*", s=180,
               color="tab:red", label="GA compromise")
    dominated = [p for p in front
                 if ga_solution.fitness1 >= p.fitness1 and ga_solution.fitness2 <= p.fitness2
                 and (ga_solution.fitness1 > p.fitness1 or ga_solution.fitness2 < p.fitness2)]
    if dominated:
        ax.scatter([p.fitness1 for p in dominated], [p.fitness2 for p in dominated],
                   marker="x", s=85, color="tab:orange", linewidths=2, zorder=4,
                   label="NSGA-II release dominated by GA")
    for point, label, offset in ((max(front, key=lambda p: p.fitness1), "Most profitable release", (-10, 12)),
                                  (min(front, key=lambda p: p.fitness2), "Cheapest release", (10, -17))):
        ax.annotate(label, (point.fitness1, point.fitness2), xytext=offset,
                    textcoords="offset points", ha="right" if offset[0] < 0 else "left", fontsize=9)
    _nrp_axes(ax, "GA solution and NSGA-II front: run 0", *limits)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_nrp_hypervolumes(panels, reference, profit_limit, annotate_areas=False):
    """Shade disjoint strips in the original profit-max/cost-min coordinates."""
    from sbse_support import hypervolume_2d
    fig, axes = plt.subplots(1, len(panels), figsize=(6*len(panels), 4.8),
                             squeeze=False, sharex=True, sharey=True)
    for ax, (title, points) in zip(axes[0], panels):
        previous_profit = reference[0]
        # Scan from highest profit so dominated points cannot add spurious area.
        valid, lowest_cost = [], reference[1]
        for profit, cost in sorted(set(points), reverse=True):
            if profit >= reference[0] and cost < lowest_cost:
                valid.append((profit, cost))
                lowest_cost = cost
        for profit, cost in reversed(valid):
            width, height = profit-previous_profit, reference[1]-cost
            ax.add_patch(Rectangle((previous_profit, cost), width, height,
                                   facecolor="tab:blue", edgecolor="white", alpha=0.3))
            if annotate_areas and width*height > 0:
                ax.text(previous_profit+width/2, cost+height/2, f"{width*height:g}",
                        ha="center", va="center", fontsize=9)
            previous_profit = profit
        if points:
            ax.scatter(*zip(*points), color="tab:blue", s=35, zorder=3, label="Release(s)")
        ax.scatter(*reference, color="tab:red", marker="x", s=70, zorder=4, label="Reference point")
        value = hypervolume_2d([(-p, c) for p, c in points], (-reference[0], reference[1]))
        _nrp_axes(ax, f"{title}\nHypervolume = {value:,.0f}", profit_limit, reference[1]*1.08)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    plt.show()


def plot_nrp_decisions(front, budgets, choices, limits):
    fig, axes = plt.subplots(1, len(budgets), figsize=(6*len(budgets), 4.5),
                             squeeze=False, sharex=True, sharey=True)
    for ax, budget, choice in zip(axes[0], budgets, choices):
        ax.scatter([p.fitness1 for p in front], [p.fitness2 for p in front], label="Available releases")
        ax.axhspan(0, budget, color="tab:green", alpha=0.08)
        ax.axhline(budget, color="tab:green", linestyle="--", label=f"Budget = {budget}")
        if choice is not None:
            ax.scatter(choice.fitness1, choice.fitness2, marker="*", s=200,
                       color="tab:red", label=f"Chosen: profit {choice.fitness1}, cost {choice.fitness2}")
        _nrp_axes(ax, "Release selection under a budget", *limits)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_hypervolume(points, reference):
    from sbse_support import hypervolume_2d
    fig, ax = plt.subplots(figsize=(5, 4))
    lowest = reference[1]
    for x, y in sorted(set(points)):
        if x <= reference[0] and y < lowest:
            ax.add_patch(Rectangle((x, y), reference[0] - x, lowest - y,
                                  facecolor="tab:blue", alpha=0.25, edgecolor="black"))
            lowest = y
    if points:
        ax.scatter(*zip(*points), color="tab:blue", label="minimisation front")
    ax.scatter(*reference, marker="x", color="tab:red", label="reference")
    ax.set(xlabel="Objective 1 (minimise)", ylabel="Objective 2 (minimise)",
           title=f"Non-overlapping dominated rectangles: HV = {hypervolume_2d(points, reference):.2f}")
    ax.autoscale_view()
    ax.legend()
    plt.show()


def plot_goal_trace(baseline, seeded, labels):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, trace, title in zip(axes, [baseline, seeded], ["MOSA", "MOSA + LLM seeds"]):
        ax.imshow(np.array([row["covered"] for row in trace]).T, aspect="auto",
                  cmap="binary", interpolation="nearest", origin="upper")
        ax.set(title=title, xlabel="Generation")
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
    fig.tight_layout()
    plt.show()
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for trace, label in [(baseline, "MOSA"), (seeded, "MOSA + LLM")]:
        x = [row["evaluations"] for row in trace]
        axes[0].plot(x, [sum(row["covered"]) for row in trace], label=label)
        axes[1].plot(x, [row["goal_distances"][-2] for row in trace], label=label)
    for row in seeded:
        if row["seeded"]:
            axes[0].axvline(row["evaluations"], linestyle="--", color="tab:green", label="seed evaluated")
    axes[0].set_ylabel("Goals covered")
    axes[0].legend()
    axes[1].set(xlabel="Test executions", ylabel="Best distance to magic string")
    axes[1].legend()
    fig.tight_layout()
    plt.show()


def plot_gantt(panels, jobs, dispatch, num_machines):
    rng = random.Random(7)
    failures = {job.id: rng.random() < job.fail_prob for job in jobs}
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 3 * len(panels)), sharex=True, squeeze=False)
    colors = plt.get_cmap("tab20")
    for ax, (label, code, result) in zip(axes[:, 0], panels):
        for job, machine, start, end in dispatch(code, jobs):
            failed = failures[job.id]
            ax.barh(machine, end - start, left=start, height=0.8, color=colors(job.id % 20),
                    edgecolor="red" if failed else "none", linewidth=2.5 if failed else 0,
                    hatch="//" if failed else None)
        ax.set_yticks(range(num_machines), [f"machine {i}" for i in range(num_machines)])
        ax.set_title(f"{label}: fitness={result['fitness']:.2f}, makespan={result['makespan']:.1f}")
    axes[-1, 0].set_xlabel("Time")
    fig.suptitle("Same jobs and sampled outcomes; red outlines indicate failures")
    fig.tight_layout()
    plt.show()


def plot_partition_encodings():
    parent = [0, 0, 1, 1, 2, 2]
    equivalent = [2, 2, 0, 0, 1, 1]
    other = [0, 1, 0, 1, 2, 2]
    rows = [parent, equivalent, other, parent[:3] + other[3:], equivalent[:3] + other[3:]]
    labels = ["Parent A", "Same partition, different labels", "Parent B",
              "A × B", "Relabelled A × B"]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.imshow(rows, cmap="Set2", vmin=0, vmax=2, aspect="auto")
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center")
    ax.set_yticks(range(len(rows)), labels)
    ax.set_xticks(range(6), [f"module {i}" for i in range(6)])
    ax.axvline(2.5, color="black", linestyle="--")
    ax.set_title("Cluster labels are arbitrary; single-point crossover is label-sensitive")
    fig.tight_layout()
    plt.show()
