"""Figures 3 to 6 of the paper.

    python make_figures.py

Reads the tables in ../experiment2, ../experiment3 and ../human_data and writes fig3.png to fig6.png.
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import ScaledTranslation
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHS = ("MLP", "CNN", "GRU")
WIDE = "0.035/0.36"
REFERENCE = "random_predonly"
TRAINED_AT = {WIDE: REFERENCE, "0.07/0.33": REFERENCE + "_07_33",
              "0.1/0.3": REFERENCE + "_10_30", "0.15/0.25": REFERENCE + "_15_25"}
CONDITIONS = [("self_joint", "Self-selected", "joint encoder"),
              ("self_predonly", "Self-selected", "prediction only"),
              ("random_joint", "Random", "joint encoder"),
              ("random_predonly", "Random", "prediction only")]
CELLS = [("self_self", "own", "own"), ("self_random", "own", "random"),
         ("random_self", "random", "own"), ("random_random", "random", "random")]

NAVY, GREY, GRID, PALE, BLACK = "#14283F", "#54667A", "#DCE5ED", "#EEF3F7", "#111820"
ORANGE, GREEN, BLUE, LIGHT_BLUE = "#B5481B", "#E6F2EE", "#255C9A", "#7FA6CF"
COLOR = dict(MLP="#255C9A", CNN="#00716A", GRU="#6E4685")
MARKER = dict(MLP="o", CNN="s", GRU="D")
TITLE, SMALL, TINY = 8.5, 7.6, 7.2
DASHED = (0, (4, 2.5))
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Liberation Sans", "Arial", "Helvetica") if f in INSTALLED), "DejaVu Sans")

plt.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "custom", "mathtext.bf": FONT + ":bold", "mathtext.rm": FONT,
    "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": GREY, "ytick.color": NAVY, "axes.edgecolor": GREY,
    "savefig.bbox": "standard", "axes.spines.top": False, "axes.spines.right": False,
})


# Data

def interval(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return [float(v) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def per_network(condition, kind, risks, arch):
    s = EXPERIMENT2
    s = s[(s.condition == condition) & (s.kind == kind) & (s.test_risks == risks) & (s.arch == arch)]
    return s.sort_values("network")


def followup(arch, column):
    return FOLLOWUP[FOLLOWUP.arch == arch][column]


EXPERIMENT2 = pd.read_csv(ROOT / "experiment2" / "per_network.csv")
EXPERIMENT3 = json.loads((ROOT / "experiment3" / "summary.json").read_text())["experiment3"]
FOLLOWUP = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "experiment3").glob("followup_*.csv"))])
FOLLOWUP = FOLLOWUP.sort_values(["arch", "network"])
if len(FOLLOWUP) != 72 or FOLLOWUP.duplicated(["arch", "network"]).any():
    raise SystemExit("experiment3/followup_*.csv must have one row for each of the 72 networks")
OBSERVER = json.loads((ROOT / "experiment2" / "observer.json").read_text())
IDEAL_CONTRAST = OBSERVER["pairs"][WIDE]["choice_contrast"]
PEOPLE = pd.read_csv(ROOT / "human_data" / "human_data.csv")


# Drawing helpers

def points_per_unit(ax):
    """Points per data unit in x and in y."""
    box, fig = ax.get_position(), ax.figure
    return (box.width * fig.get_figwidth() * 72 / abs(np.ptp(ax.get_xlim())),
            box.height * fig.get_figheight() * 72 / abs(np.ptp(ax.get_ylim())))


def swarm(x, ax, size, half, placed=()):
    """Vertical offsets that keep markers of this size (points) apart within +-half of the row."""
    sx, sy = points_per_unit(ax)
    x = np.asarray(x, float)
    y = np.zeros(len(x))
    placed = list(placed)
    offsets = sorted(np.linspace(-half, half, 121), key=abs)
    for i in np.argsort(x):
        best, best_gap = 0.0, -1.0
        for offset in offsets:
            gap = min((math.hypot((x[i] - a) * sx, (offset - b) * sy) for a, b in placed), default=math.inf)
            if gap >= size:
                best = offset
                break
            if gap > best_gap:
                best, best_gap = offset, gap
        y[i] = best
        placed.append((x[i], best))
    return y


def panel_title(ax, letter, text, x=0.0):
    above = ax.transAxes + ScaledTranslation(0, 3 / 72, ax.figure.dpi_scale_trans)
    for s in (letter, "     " + text):
        ax.text(x, 1, s, transform=above, fontsize=TITLE, fontweight="bold", va="bottom")


def clean(ax, grid="x"):
    ax.tick_params(length=0, labelsize=TINY, pad=3)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def shade(ax, x, y, width, height, color=PALE):
    ax.add_patch(Rectangle((x, y), width, height, fc=color, ec="none", zorder=0))


def point(marker, filled=True, color=GREY, size=3.9):
    """Legend entry for a marker."""
    if filled:
        return Line2D([], [], marker=marker, ls="", ms=size, mfc=color, mec=color)
    return Line2D([], [], marker=marker, ls="", ms=size, mfc="white", mec=color, mew=0.9)


def minus(labels):
    return [str(v).replace("-", "\N{MINUS SIGN}") for v in labels]


# Figure 3: lock-in

def choice_contrasts(ax, arch):
    """Choice contrast of every network in the four conditions of Experiment 2."""
    size = 3.2
    shade(ax, -8, -0.5, 100, 2)
    clean(ax)
    ax.set_xlim(-8, 86)
    ax.set_ylim(3.55, -0.5)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_yticks([])
    ax.axvline(IDEAL_CONTRAST, color=ORANGE, ls=DASHED, lw=1.1, zorder=1)
    sx, sy = points_per_unit(ax)
    style = dict(marker=MARKER[arch], s={"MLP": 9, "CNN": 8, "GRU": 6.5}[arch])

    for row, (condition, _, _) in enumerate(CONDITIONS):
        d = per_network(condition, "single", WIDE, arch)
        contrast = d.choiceA.to_numpy()
        locked = (abs(d.mean_pi - 0.5) > 0.45).to_numpy()
        x, y = contrast.copy(), np.zeros(len(contrast))

        # Networks that are locked in with a contrast below 3 points share a box with two columns
        boxed = np.flatnonzero(locked & (abs(contrast) < 3))
        others = np.setdiff1d(np.arange(len(contrast)), boxed)
        lines = math.ceil(len(boxed) / 2)
        slots = [(line, side) for line in range(lines) for side in (-0.5, 0.5)
                 if not (len(boxed) % 2 and line == lines // 2 and side > 0)]
        for k, (line, side) in zip(boxed, slots):
            x[k] = side * size / sx
            y[k] = (line - (lines - 1) / 2) * size / sy
        if len(boxed):
            corner = (-1.22 * size / sx, row - (lines / 2 + 0.16) * size / sy)
            ax.add_patch(Rectangle(corner, 2.44 * size / sx, (lines + 0.32) * size / sy,
                                   fc="white", ec=GREY, lw=0.6, zorder=2))
        y[others] = swarm(contrast[others], ax, size * 0.95, 0.42, zip(x[boxed], y[boxed]))
        y += row

        ax.scatter(x[~locked], y[~locked], fc=COLOR[arch], ec="white", lw=0.3, zorder=3, **style)
        ax.scatter(x[locked], y[locked], fc="white", ec=COLOR[arch], lw=0.8, zorder=3, **style)
        n = locked.sum()
        ax.text(84, row - 0.40, f"{n}/{len(contrast)}", ha="right", va="center", fontsize=TINY,
                color=NAVY if n else GREY, fontweight="bold" if n else "normal")
    ax.set_title(arch, fontsize=TITLE, fontweight="bold", color=COLOR[arch], loc="center", pad=4)


def locked_networks(ax):
    """Share of networks that lock in in each cell of Experiment 3."""
    clean(ax)
    ax.set_xlim(-3, 92)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_ylim(3.5, -0.5)
    ax.set_yticks([])
    shade(ax, -3, -0.5, 95, 2)
    ax.set_xlabel("Networks locked in (%)", fontsize=SMALL, labelpad=2)
    text = dict(ha="right", va="center", fontsize=TINY)
    for row, (cell, predictor, selector) in enumerate(CELLS):
        counts = EXPERIMENT3[cell]["locked"]
        low, high = EXPERIMENT3[cell]["exact"]
        n = sum(counts)
        ax.plot([low, high], [row, row], color=NAVY, lw=1.1, zorder=2)
        ax.plot([100 * n / 72] * 2, [row - 0.3, row + 0.3], color=BLACK, lw=1.8, zorder=2, solid_capstyle="butt")
        for j, arch in enumerate(ARCHS):
            ax.scatter([100 * counts[j] / 24], [row + (j - 1) * 0.24], s=9 if arch == "GRU" else 11,
                       marker=MARKER[arch], fc=COLOR[arch], ec="white", lw=0.3, zorder=3, clip_on=False)
        ax.text(90, row, f"{n}/72", color=NAVY if n else GREY, fontweight="bold" if n else "normal", **text)
        ax.text(-17.5, row, predictor, fontweight="bold", clip_on=False, **text)
        ax.text(-5, row, selector, color=GREY, clip_on=False, **text)
    text.update(va="bottom", color=GREY, clip_on=False, linespacing=1.05)
    ax.text(-17.5, -0.62, "predictor's\nchecks", **text)
    ax.text(-5, -0.62, "selector's\nchecks", **text)


def figure3():
    height = 4.12
    left, width, gap = 0.245, 0.2329, 0.0233
    fig = plt.figure(figsize=(4.8, height))
    axes = [fig.add_axes([left + k * (width + gap), 1.62 / height, width, 1.95 / height]) for k in range(3)]
    for ax, arch in zip(axes, ARCHS):
        choice_contrasts(ax, arch)
    axes[1].set_xlabel("Choice contrast (pp)", fontsize=SMALL)
    text = dict(ha="right", fontsize=TINY, clip_on=False)
    for row, (_, checks, encoder) in enumerate(CONDITIONS):
        axes[0].text(-12, row - 0.12, checks, va="center", fontweight="bold", **text)
        axes[0].text(-12, row + 0.16, encoder, va="center", color=GREY, **text)
    axes[0].text(-12, -0.60, "checks in training,\nencoder", va="bottom", color=GREY, linespacing=1.15, **text)
    locked_networks(fig.add_axes([left, 0.36 / height, 0.99 - left, 0.72 / height]))

    for y, s in ((4.02, "a   Experiment 2"), (1.43, "b   Experiment 3")):
        fig.text(0.012, y / height, s, fontsize=TITLE, fontweight="bold", va="center")
    handles = [point("o", filled=False), point("o"), Line2D([], [], color=ORANGE, ls=DASHED, lw=1.1)]
    fig.legend(handles, ["Locked in (boxed: contrast near 0)", "Not locked in", "Ideal observer"],
               loc="center right", ncol=3, frameon=False, fontsize=TINY, handletextpad=0.3, columnspacing=1.0,
               bbox_to_anchor=(1.0, 4.02 / height))
    return fig


# Figure 4: removal of the information about A

INTERVENTIONS = [("intact", "Intact"), ("A", "Remove A"), ("R", "Random"), ("B", "Remove B"),
                 ("fixed", "Fix forecast")]


def contrast_after(kind, measure, intervention, arch):
    if intervention != "fixed":
        column = {"forecast": "forecast", "choice": "choiceA"}[measure]
        if intervention != "intact":
            column += "_" + intervention
        return interval(per_network(REFERENCE, kind, WIDE, arch)[column])
    if measure == "forecast":
        return interval(followup(arch, "pinned_forecast"))
    # In composites the aimed intervention leaves the choice of the partner network as it was
    return interval(followup(arch, "pinned_choice" if kind == "single" else "choice"))


def contrasts(ax, measure, limits):
    rows = len(INTERVENTIONS)
    for row in range(1, rows, 2):
        shade(ax, -20, row - 0.5, 140, 1)
    clean(ax)
    ax.set_xlim(*limits)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    for row, (intervention, _) in enumerate(INTERVENTIONS):
        for kind, offset in (("single", -0.225), ("composite", 0.225)):
            for j, arch in enumerate(ARCHS):
                mean, low, high = contrast_after(kind, measure, intervention, arch)
                y = row + offset + (j - 1) * 0.13
                ax.plot([low, high], [y, y], color=COLOR[arch], lw=1, zorder=2)
                ax.scatter([mean], [y], s=9, marker=MARKER[arch], fc=COLOR[arch] if kind == "single" else "white",
                           ec=COLOR[arch], lw=0.8, zorder=3)
    ax.set_yticks(range(rows))


def correlations(ax):
    """Correlation of forecast and choice with the history of errors held fixed, one marker per network."""
    clean(ax)
    ax.set_ylim(5.55, -0.55)
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    kinds = (("single", "cov_history"), ("composite", "composite_cov_history"))
    values = FOLLOWUP[[column for _, column in kinds]].to_numpy()
    ax.set_xlim(values.min() - 0.03, values.max() + 0.03)
    for j, arch in enumerate(ARCHS):
        if j == 1:
            shade(ax, -2, 2 * j - 0.5, 4, 2)
        for i, (kind, column) in enumerate(kinds):
            x, row = followup(arch, column).to_numpy(), 2 * j + i
            y = row + swarm(x, ax, 3.4, 0.42)
            fill = dict(fc=COLOR[arch], ec="white", lw=0.35)
            if kind == "composite":
                fill = dict(fc="white", ec=COLOR[arch], lw=0.8)
            ax.scatter(x, y, s={"MLP": 9, "CNN": 8, "GRU": 7}[arch], marker=MARKER[arch], zorder=3, **fill)
            ax.plot([x.mean()] * 2, [row - 0.40, row + 0.40], color=NAVY, lw=1.8, zorder=4, solid_capstyle="butt")
        ax.text(-0.187, 2 * j + 0.5, arch, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=SMALL, fontweight="bold", color=COLOR[arch])
    ax.set_yticks(range(6))
    ax.set_yticklabels(["single", "composite"] * 3, fontsize=TINY)


def figure4():
    height = 4.15
    fig = plt.figure(figsize=(4.8, height))
    a = fig.add_axes([0.168, 2.10 / height, 0.365, 1.68 / height])
    b = fig.add_axes([0.612, 2.10 / height, 0.373, 1.68 / height])
    c = fig.add_axes([0.168, 0.22 / height, 0.817, 1.40 / height])
    contrasts(a, "forecast", (-3, 34))
    a.set_yticklabels([label for _, label in INTERVENTIONS], fontsize=SMALL)
    panel_title(a, "a", "Forecast contrast for A (pp)", -0.02)
    contrasts(b, "choice", (-7, 92))
    b.set_yticklabels([""] * len(INTERVENTIONS), fontsize=SMALL)
    panel_title(b, "b", "Choice contrast for A (pp)", -0.02)
    correlations(c)
    panel_title(c, "c", "Correlation of forecast and choice, history of errors fixed", -0.009)
    handles = [point(MARKER[arch], color=COLOR[arch]) for arch in ARCHS] + [point("o"), point("o", filled=False)]
    fig.legend(handles, [*ARCHS, "Single network", "Composite"], loc="upper center", ncol=5, frameon=False,
               fontsize=TINY, handletextpad=0.3, columnspacing=1.5, bbox_to_anchor=(0.55, 1.005))
    return fig


# Figure 5: cost of the removal at other error rates

def lost_history(low, high, n=12):
    """Rise in the mean Brier loss of the ideal observer without the history of A."""
    k = np.arange(n + 1)
    ways = np.array([math.comb(n, i) for i in k])
    at_low, at_high = (np.array([ways[i] * p ** i * (1 - p) ** (n - i) for i in k]) for p in (low, high))
    p_count = (at_low + at_high) / 2
    q = (low * at_low + high * at_high) / (at_low + at_high)
    return (p_count * (q - (low + high) / 2) ** 2).sum() / 3


def error_bar(ax, x, values, arch, filled=True):
    mean, low, high = values
    fill = dict(fc=COLOR[arch], ec="white", lw=0.35) if filled else dict(fc="white", ec=COLOR[arch], lw=0.9)
    ax.plot([x, x], [low, high], color=COLOR[arch], lw=1, zorder=3)
    ax.scatter([x], [mean], s=13, marker=MARKER[arch], zorder=4, **fill)


def figure5():
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.5))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.825, bottom=0.175, wspace=0.24)
    gaps = {WIDE: 0.325, "0.07/0.33": 0.26, "0.1/0.3": 0.20, "0.15/0.25": 0.10}
    for ax in (a, b):
        clean(ax, "y")
        ax.set_xlim(0.06, 0.355)
        ax.set_xticks([0.10, 0.20, 0.26, 0.325])
        ax.set_xticklabels(["0.15\n0.25", "0.10\n0.30", "0.07\n0.33", "0.035\n0.36"], fontsize=TINY)
        ax.axhline(0, color=GREY, lw=0.8, zorder=1)

    x = np.linspace(0.0001, 0.345, 200)
    ideal = np.array([1e3 * lost_history(0.2 - gap / 2, 0.2 + gap / 2) for gap in x])
    limit = float(np.interp(5, ideal, x))  # below this distance even complete loss stays within the tolerance
    shade(a, 0.0, -5, 1, 10, GREEN)
    a.plot(x, ideal, color=ORANGE, lw=1.4, zorder=2)
    a.annotate("", (limit, 5.75), (0.062, 5.75), arrowprops=dict(
        arrowstyle="|-|,widthA=.18,widthB=.18", lw=0.9, color=NAVY, shrinkA=0, shrinkB=0))
    a.text((0.062 + limit) / 2, 6.15, "even complete loss passes", ha="center", va="bottom", fontsize=TINY)
    for j, arch in enumerate(ARCHS):
        for risks, gap in gaps.items():
            x = gap + (j - 1) * 0.0085
            d = per_network(TRAINED_AT[risks], "single", risks, arch)
            error_bar(a, x, interval(d.dBrier0_A), arch)
            error_bar(b, x, interval(d.dAcc0_A), arch)
            if risks != WIDE:
                d = per_network(REFERENCE, "transfer", risks, arch)
                error_bar(a, x, interval(d.dBrier0_A), arch, filled=False)
    a.set_ylim(-5.6, 9)
    a.set_yticks([-5, 0, 5])
    b.set_ylim(-1.15, 1.85)
    b.set_yticks([-1, 0, 1])
    b.set_yticklabels(minus([-1, 0, 1]))
    a.set_yticklabels(minus([-5, 0, 5]))
    shade(b, 0, -1, 1, 2, GREEN)
    panel_title(a, "a", r"Change in Brier loss ($\mathbf{\times10^{-3}}$)", -0.10)
    panel_title(b, "b", "Change in accuracy (pp)", -0.09)
    for ax in (a, b):
        ax.set_xlabel("Low and high error rate", fontsize=SMALL, labelpad=3)
    handles = [point(MARKER[arch], color=COLOR[arch]) for arch in ARCHS]
    handles += [point("o", filled=False), Line2D([], [], color=ORANGE, lw=1.4),
                Rectangle((0, 0), 1, 1, fc="#CFE6DE", ec="none")]
    fig.legend(handles, [*ARCHS, "Trained at 0.035/0.36", "Ideal observer", "Tolerance"], loc="upper center",
               ncol=6, frameon=False, fontsize=TINY, handletextpad=0.3, columnspacing=0.9, handlelength=1.1,
               bbox_to_anchor=(0.5, 1.01))
    return fig


# Figure 6: signal detection observer and human data

def beliefs(ax):
    """Belief in answer 1 with evidence of high, low and unknown reliability (sensitivity 3, 1 or either)."""
    x = np.linspace(-3.2, 3.2, 400)

    def density(mean):
        return np.exp(-0.5 * (x - mean) ** 2)

    first, second = density(0.5) + density(1.5), density(-0.5) + density(-1.5)
    clean(ax, "y")
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    ax.axhline(0.5, color=GREY, lw=0.8, zorder=1)
    ax.plot(x, 1 / (1 + np.exp(-1 * x)), color=LIGHT_BLUE, lw=1.7, zorder=3)
    ax.plot(x, 1 / (1 + np.exp(-3 * x)), color=BLUE, lw=1.7, zorder=3)
    ax.plot(x, first / (first + second), color=ORANGE, ls=(0, (3.5, 2)), lw=1.5, zorder=3)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([-2, 0, 2])
    ax.set_xticklabels(minus([-2, 0, 2]))
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"], color=GREY)
    ax.set_xlabel("Evidence", fontsize=SMALL, labelpad=2)
    text = dict(fontsize=TINY, ha="center", va="center", color=GREY, linespacing=1.15)
    ax.text(1.7, 0.20, "answer 1\nin every case", **text)
    ax.text(-1.7, 0.80, "answer 2\nin every case", **text)


def people(ax, rows, limits, ticks):
    """One marker per person and the mean, for each row (label, column, color)."""
    clean(ax)
    ax.set_xlim(*limits)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    ax.set_xticks(ticks)
    ax.set_xticklabels(minus(ticks))
    ax.set_yticks([])
    for row, (label, column, color) in enumerate(rows):
        x = PEOPLE[column].to_numpy(float)
        ax.scatter(x, row + swarm(x, ax, 2.1, 0.40), s=4.2, marker="o", fc=color, ec="white", lw=0.2, zorder=3)
        ax.plot([x.mean()] * 2, [row - 0.43, row + 0.43], color=BLACK, lw=1.6, zorder=4, solid_capstyle="butt")
        ax.text(limits[0] - 0.03 * (limits[1] - limits[0]), row, label, ha="right", va="center", fontsize=TINY,
                color=NAVY, clip_on=False, linespacing=1.05)


def figure6():
    fig = plt.figure(figsize=(4.8, 2.75))
    a = fig.add_axes([0.075, 0.15, 0.345, 0.69])
    b = fig.add_axes([0.665, 0.535, 0.325, 0.305])
    c = fig.add_axes([0.665, 0.15, 0.325, 0.205])
    beliefs(a)
    panel_title(a, "a", "Belief in answer 1", -0.10)
    handles = [Line2D([], [], color=BLUE, lw=1.7), Line2D([], [], color=LIGHT_BLUE, lw=1.7),
               Line2D([], [], color=ORANGE, lw=1.5, ls=(0, (3.5, 2))), point("o", size=3),
               Line2D([], [], marker="|", ls="", ms=7, mew=1.6, color=BLACK)]
    fig.legend(handles, ["Reliability high", "low", "unknown", "One person", "Mean"], loc="upper center", ncol=5,
               frameon=False, fontsize=TINY, handletextpad=0.4, columnspacing=1.4, handlelength=1.6,
               bbox_to_anchor=(0.5, 1.01))

    people(b, [("Reliability lost,\nequal priors", "reliability_accuracy", ORANGE),
               ("Reliability lost,\n70:30 priors", "reliability_accuracy_70", ORANGE),
               ("Confidence lost", "confidence_accuracy", NAVY)], (-2.3, 4.5), [-2, 0, 2, 4])
    panel_title(b, "b", "Accuracy lost (pp)", -0.50)
    people(c, [("Reliability lost", "reliability_brier", ORANGE),
               ("Confidence lost", "confidence_brier", NAVY)], (-9, 66), [0, 20, 40, 60])
    panel_title(c, "c", r"Brier loss added ($\mathbf{\times10^{-3}}$)", -0.50)

    for row, x, column in ((0, 0.18, "reliability_accuracy"), (2, 0.95, "confidence_accuracy")):
        n = int((PEOPLE[column].abs() < 1e-9).sum())
        b.text(x, row, f"0 for all {n}" if n == len(PEOPLE) else f"0 for {n}", fontsize=TINY, va="center",
               color=GREY, bbox=dict(fc="white", ec="none", pad=0.8), zorder=2)
    return fig


if __name__ == "__main__":
    for name, draw in (("fig3", figure3), ("fig4", figure4), ("fig5", figure5), ("fig6", figure6)):
        draw().savefig(HERE / f"{name}.png", dpi=486)
