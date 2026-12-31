"""Generate the figures used in the README, in talks and in applications.

Every number here comes from reports/eval.json (120 questions, memory store,
hashing embedder, extractive generator). Nothing is simulated.

    python docs/figures/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

# Validated categorical slots (light surface), plus a status amber.
BLUE, AQUA, GREEN, AMBER = "#257de0", "#00b894", "#008a17", "#bf8700"
INK, MUTED, FAINT = "#191919", "#666666", "#d8dee4"
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.family": "Inter",
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
})


TITLE_PAD, LINE_H, BOT_PAD = 0.46, 0.34, 0.18


def card(ax, cx, top, w, title, lines, colour, fontsize=10.5):
    """A rounded card, auto-sized to its content, anchored by its top centre."""
    h = TITLE_PAD + LINE_H * len(lines) + BOT_PAD
    x, y = cx - w / 2, top - h
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.10",
        linewidth=1.4, edgecolor=colour, facecolor=colour + "14", zorder=2))
    ax.add_patch(FancyBboxPatch(
        (x, y), 0.05, h, boxstyle="round,pad=0,rounding_size=0.04",
        linewidth=0, facecolor=colour, zorder=3))
    ax.text(cx, top - 0.30, title, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=INK, zorder=4)
    for i, line in enumerate(lines):
        ax.text(cx, top - TITLE_PAD - 0.17 - i * LINE_H, line, ha="center",
                va="center", fontsize=fontsize - 1.5, color=MUTED, zorder=4)
    return y  # bottom edge, for arrows


def arrow(ax, start, end, label=None, colour=MUTED, dashed=False, dx=0.0):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13, linewidth=1.3,
        color=colour, zorder=1, shrinkA=1, shrinkB=3,
        linestyle="--" if dashed else "-"))
    if label:
        mx = (start[0] + end[0]) / 2 + dx
        my = (start[1] + end[1]) / 2
        ax.text(mx, my, f" {label} ", ha="center", va="center", fontsize=8.4,
                color=colour, zorder=5,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))


# --------------------------------------------------------------- figure 1
def figure_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(6, 9.80, "Biomedical GraphRAG \u2014 answer pipeline", ha="center",
            fontsize=16, fontweight="bold")
    ax.text(6, 9.45, "Each stage emits evidence that the next stage must cite",
            ha="center", fontsize=10.5, color=MUTED)

    q_bot = card(ax, 6, 8.95, 6.0, "Question",
                 ["Which approved drugs target genes in the TCA Cycle?"], INK)
    p_bot = card(ax, 6, 7.50, 6.0, "Planner", [
        "target kind \u2192 Compound        anchor \u2192 Pathway::WP78",
        "out-of-vocabulary check over the graph vocabulary"], BLUE)

    a_top, g_top, d_top = 5.30, 5.30, 5.30
    card(ax, 1.25, a_top, 2.3, "Abstain", [
        "refuses rather than", "matching the nearest",
        "fuzzy candidate"], AMBER, fontsize=10)
    g_bot = card(ax, 4.70, g_top, 4.2, "Graph traversal", [
        "templated, bounded", "no generated Cypher",
        "Compound \u2192BINDS\u2192 Gene \u2192 Pathway"], BLUE)
    d_bot = card(ax, 9.35, d_top, 4.2, "Document retrieval", [
        "vector \u00b7 full text \u00b7 entity mention",
        "fused by reciprocal rank fusion",
        "over indexed PubMed abstracts"], AQUA)

    ans_bot = card(ax, 6, 2.70, 7.6, "Answer + audit", [
        "extractive by default, or a local LLM via Ollama",
        "every marker resolved \u00b7 uncited sentences counted "
        "\u00b7 stray entities flagged"], GREEN)
    card(ax, 6, 0.95, 4.0, "Cited answer + audit scores", [], GREEN, fontsize=10.5)

    arrow(ax, (6, q_bot), (6, 7.50))
    arrow(ax, (4.3, p_bot), (1.25, a_top), "unknown term", AMBER, dashed=True)
    arrow(ax, (5.4, p_bot), (4.70, g_top), "intent", BLUE, dx=-0.15)
    arrow(ax, (7.2, p_bot), (9.35, d_top), "intent", AQUA, dx=0.15)
    arrow(ax, (4.70, g_bot), (5.3, 2.70), "[G1] [G2] \u2026", BLUE, dx=-0.40)
    arrow(ax, (9.35, d_bot), (6.7, 2.70), "[P1] [P2] \u2026", AQUA, dx=0.40)
    arrow(ax, (6, ans_bot), (6, 0.95), None, GREEN)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- figure 2
def figure_evaluation() -> None:
    metrics = [
        ("Recall@25", 0.74, "bounded by construction: the mean gold set is 59 answers"),
        ("Precision@25", 0.89, ""),
        ("Entity linking", 0.97, "the anchor resolved to the right node"),
        ("Intent routing", 0.99, "the right traversal template was chosen"),
        ("Correct abstention", 1.00, "refused the unanswerable questions, and only those"),
        ("Citation validity", 1.00, "every marker resolved to retrieved evidence"),
    ]
    labels = [m[0] for m in metrics]
    values = [m[1] for m in metrics]
    notes = [m[2] for m in metrics]

    fig, ax = plt.subplots(figsize=(10, 5.0))
    fig.subplots_adjust(left=0.20, right=0.97, top=0.78, bottom=0.17)

    y = list(range(len(metrics)))
    ax.barh(y, values, height=0.44, color=BLUE, zorder=3)
    for i, (v, note) in enumerate(zip(values, notes, strict=True)):
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", ha="left",
                fontsize=11.5, fontweight="bold", color=INK, zorder=4)
        if note:
            ax.text(0.008, i - 0.33, note, va="center", ha="left",
                    fontsize=8.6, color=MUTED, zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.7, len(metrics) - 0.4)
    ax.set_xlabel("score", fontsize=9.5, color=MUTED, labelpad=6)
    ax.xaxis.grid(True, color=FAINT, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)
    ax.tick_params(axis="y", length=0, pad=9)

    fig.text(0.013, 0.945, "Evaluation \u2014 120 generated questions",
             fontsize=15.5, fontweight="bold", va="top")
    fig.text(0.013, 0.880,
             "Gold answers are computed from the raw edge lists by set logic that never "
             "calls the retrieval code,\nso a bug in a traversal fails the test instead "
             "of being confirmed by it.",
             fontsize=9.6, color=MUTED, va="top", linespacing=1.5)
    fig.text(0.013, 0.035,
             "49 direct \u00b7 67 paraphrased \u00b7 4 unanswerable          "
             "mean latency 4 ms, p95 8.3 ms          grounded sentences 1.00          "
             "entities named but absent from evidence: 0",
             fontsize=8.6, color=MUTED)

    fig.savefig(OUT / "fig2_evaluation.png", dpi=300)
    plt.close(fig)



def _tick(ax, x, y, colour=GREEN, s=0.075):
    """A drawn check mark, so the figure does not depend on a font glyph."""
    ax.plot([x - s, x - s * 0.15, x + s], [y, y - s * 0.85, y + s * 0.9],
            color=colour, linewidth=2.2, solid_capstyle="round", zorder=5)


def rich_text(fig, ax, x, y, parts, fontsize=11.5):
    """Draw coloured runs of text in a row, measuring each so none overlap.

    parts: (string, colour, weight). Returns the centre x of each run.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    gap = inv.transform((3.0, 0))[0] - inv.transform((0, 0))[0]
    centres, cursor = [], x
    for string, colour, weight in parts:
        artist = ax.text(cursor, y, string, fontsize=fontsize, color=colour,
                         fontweight=weight, va="center", ha="left", zorder=4)
        bbox = artist.get_window_extent(renderer=renderer)
        width = inv.transform((bbox.width, 0))[0] - inv.transform((0, 0))[0]
        centres.append(cursor + width / 2)
        cursor += width + gap
    return centres


# --------------------------------------------------------------- figure 3
def figure_audit() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    # Fix the axes box before any text is measured: tight_layout afterwards
    # would rescale data-to-pixel and make every measured width wrong.
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ax.text(6, 7.80, "Anatomy of an audited answer", ha="center",
            fontsize=16, fontweight="bold")
    ax.text(6, 7.45, "The audit runs after the answer is written, against the "
            "evidence the answer was given", ha="center", fontsize=10.5,
            color=MUTED)

    ax.add_patch(FancyBboxPatch((0.5, 5.28), 11.0, 1.80,
                 boxstyle="round,pad=0,rounding_size=0.10", linewidth=1.4,
                 edgecolor=GREEN, facecolor=GREEN + "10", zorder=2))
    ax.text(0.85, 6.86, "ANSWER", fontsize=8.8, color=GREEN,
            fontweight="bold", va="center")

    size = 10.6
    rich_text(fig, ax, 0.85, 6.44, [
        ("The knowledge graph records 4 pathways involving DAPK3: Apoptosis",
         INK, "normal"),
        ("[G1]", BLUE, "bold"),
        (", Bladder Cancer", INK, "normal"),
        ("[G2]", BLUE, "bold"),
        (",", INK, "normal"),
    ], fontsize=size)
    rich_text(fig, ax, 0.85, 6.06, [
        ("Regulation of Apoptosis", INK, "normal"),
        ("[G3]", BLUE, "bold"),
        (", Role of DCC in regulating apoptosis", INK, "normal"),
        ("[G4]", BLUE, "bold"),
        (".", INK, "normal"),
    ], fontsize=size)
    rich_text(fig, ax, 0.85, 5.68, [
        ("8 indexed abstracts mention these entities, the closest being",
         INK, "normal"),
        ("[P1]", AQUA, "bold"),
        ("[P2]", AQUA, "bold"),
        ("[P3]", AQUA, "bold"),
        (".", INK, "normal"),
    ], fontsize=size)

    ax.text(6, 5.05, "every marker resolves to a retrieved item \u2014 "
            "two of them, below", ha="center", fontsize=9.4, color=MUTED,
            style="italic")

    ax.add_patch(FancyBboxPatch((0.5, 3.15), 5.3, 1.75,
                 boxstyle="round,pad=0,rounding_size=0.10", linewidth=1.4,
                 edgecolor=BLUE, facecolor=BLUE + "10", zorder=2))
    ax.text(0.85, 4.60, "[G1]   GRAPH EDGE", fontsize=8.8, color=BLUE,
            fontweight="bold", va="center")
    ax.text(0.85, 4.14, "DAPK3 \u2014PARTICIPATES_IN\u2192 Apoptosis",
            fontsize=11, va="center", color=INK)
    ax.text(0.85, 3.72, "Hetionet v1.0 \u00b7 metaedge GpPW", fontsize=9.4,
            va="center", color=MUTED)
    ax.text(0.85, 3.40, "retrieved by the traversal, not written by the answer",
            fontsize=9.0, va="center", color=MUTED, style="italic")

    ax.add_patch(FancyBboxPatch((6.2, 3.15), 5.3, 1.75,
                 boxstyle="round,pad=0,rounding_size=0.10", linewidth=1.4,
                 edgecolor=AQUA, facecolor=AQUA + "10", zorder=2))
    ax.text(6.55, 4.60, "[P1]   PUBMED ABSTRACT", fontsize=8.8, color=AQUA,
            fontweight="bold", va="center")
    ax.text(6.55, 4.14, "\u201cDAPK3 regulates apoptotic signalling \u2026\u201d",
            fontsize=11, va="center", color=INK)
    ax.text(6.55, 3.72, "PMID linked \u00b7 mention + vector + full text",
            fontsize=9.4, va="center", color=MUTED)
    ax.text(6.55, 3.40, "fused by reciprocal rank fusion", fontsize=9.0,
            va="center", color=MUTED, style="italic")

    ax.add_patch(FancyBboxPatch((0.5, 0.30), 11.0, 2.35,
                 boxstyle="round,pad=0,rounding_size=0.10", linewidth=1.4,
                 edgecolor=FAINT, facecolor="#f6f8fa", zorder=2))
    ax.text(0.85, 2.33, "AUDIT", fontsize=8.8, color=MUTED,
            fontweight="bold", va="center")
    checks = [
        ("Every marker resolves", "each [G] and [P] points at evidence that was "
         "actually retrieved", "citation validity 1.00"),
        ("Every sentence is cited", "sentences carrying a claim but no marker "
         "are counted", "grounded sentences 1.00"),
        ("No stray entities", "a drug, gene or disease named but absent from the "
         "evidence is flagged", "0 flagged"),
    ]
    for i, (title, detail, score) in enumerate(checks):
        y = 1.86 - i * 0.56
        _tick(ax, 1.05, y)
        ax.text(1.45, y, title, fontsize=10.6, fontweight="bold",
                va="center", color=INK)
        ax.text(4.15, y, detail, fontsize=9.6, va="center", color=MUTED)
        ax.text(11.25, y, score, fontsize=10, va="center", ha="right",
                color=GREEN, fontweight="bold")

    fig.savefig(OUT / "fig3_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- social card
def figure_card() -> None:
    dark, dink, dmuted = "#0d1117", "#e6edf3", "#8b949e"
    dblue, daqua, dgreen = "#338ced", "#00a888", "#3fb950"
    fig = plt.figure(figsize=(12, 6.27), facecolor=dark)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.27)
    ax.axis("off")
    ax.set_facecolor(dark)

    ax.text(0.7, 5.55, "B I O M E D I C A L   G R A P H R A G", fontsize=11.5,
            color=daqua, fontweight="bold")
    ax.text(0.7, 4.72, "Answers that cite their evidence", fontsize=34,
            color=dink, fontweight="bold", va="center")
    ax.text(0.7, 3.95, "\u2014 and refuse when they cannot", fontsize=34,
            color=dblue, fontweight="bold", va="center")
    ax.text(0.7, 3.18, "Templated traversal over a biomedical knowledge graph, fused "
            "with PubMed\nby reciprocal rank fusion, then audited against its own "
            "evidence.", fontsize=13.5, color=dmuted, va="top", linespacing=1.6)

    stats = [("1.00", "citation\nvalidity"), ("1.00", "correct\nabstention"),
             ("0.97", "entity\nlinking"), ("4 ms", "mean\nlatency")]
    for i, (value, label) in enumerate(stats):
        x = 0.78 + i * 2.55
        ax.text(x, 1.72, value, fontsize=30, color=dgreen, fontweight="bold",
                va="center", ha="left")
        ax.text(x + 1.30, 1.72, label, fontsize=10.5, color=dmuted,
                va="center", ha="left", linespacing=1.5)
    ax.plot([0.7, 11.3], [0.95, 0.95], color="#21262d", linewidth=1.2)
    ax.text(0.7, 0.52, "github.com/hajigul/biomedical-graphrag", fontsize=12.5,
            color=dink, va="center")
    ax.text(11.3, 0.52, "Hetionet v1.0  \u00b7  120-question evaluation",
            fontsize=10.5, color=dmuted, va="center", ha="right")

    fig.savefig(OUT / "fig4_social_card.png", dpi=100, facecolor=dark)
    plt.close(fig)


if __name__ == "__main__":
    figure_architecture()
    figure_evaluation()
    figure_audit()
    figure_card()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
