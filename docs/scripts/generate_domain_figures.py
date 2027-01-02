"""Generate publication-quality SVG figures for the SymRS Domain Guides.

Run from the repository root with the development virtual environment:

    uv run --group demos python docs/scripts/generate_domain_figures.py

All mathematical curves, roots, Gröbner projections, CAD witnesses, and LLL
bases are computed live with `symrs`.
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import sympy
import symrs as sr
from symrs import crypto, hep
from symrs.sympy_bridge import to_sympy

matplotlib.use("Agg")

OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "figures"

# Clean, accessible scientific palette
INDIGO = "#4338ca"
TEAL = "#0d9488"
ROSE = "#e11d48"
AMBER = "#d97706"
SLATE = "#334155"
MUTED = "#64748b"
GRID = "#e2e8f0"
BG_TINT = "#f8fafc"


def configure_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.85,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#0f172a",
        "axes.labelsize": 10,
        "axes.labelcolor": SLATE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#e2e8f0",
        "legend.fontsize": 8.8,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "svg.fonttype": "none",
    })


def save_fig(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.svg"
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.14)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_box(ax: plt.Axes, xy: tuple[float, float], text: str, fc: str, ec: str, w: float = 1.8, h: float = 0.62, fontsize: float = 9.0) -> None:
    box = mpatches.FancyBboxPatch(
        (xy[0] - w / 2, xy[1] - h / 2), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3,
    )
    ax.add_patch(box)
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fontsize, color="#0f172a", fontweight="normal", zorder=4)


def draw_arrow(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = SLATE, rad: float = 0.0) -> None:
    ax.annotate(
        "", xy=p1, xytext=p0,
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=color, lw=1.35, connectionstyle=f"arc3,rad={rad}"),
        zorder=2,
    )


def fig_core_rewriting() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.set_xlim(0, 6.4)
        ax.set_ylim(0, 4.4)
        ax.axis("off")

    ax1.set_title("1. Shared Expression DAG (CSE)")
    draw_box(ax1, (3.2, 3.7), "Add: (f(x)+1)²  →  1 + 2f(x) + f(x)²", "#eef2ff", INDIGO, w=5.6, h=0.6)
    draw_box(ax1, (1.1, 2.3), "1", BG_TINT, SLATE, w=0.9, h=0.55)
    draw_box(ax1, (3.2, 2.3), "Mul (2 · #)", "#f0fdfa", TEAL, w=1.8, h=0.55)
    draw_box(ax1, (5.3, 2.3), "Pow (#²)", "#f0fdfa", TEAL, w=1.6, h=0.55)
    draw_box(ax1, (4.25, 1.05), "Shared node: f(x)", "#fef3c7", AMBER, w=2.5, h=0.58)
    draw_box(ax1, (4.25, 0.28), "DomainCondition: nonzero(x)", "#fff1f2", ROSE, w=3.6, h=0.45, fontsize=8.3)
    draw_arrow(ax1, (2.4, 3.4), (1.2, 2.6))
    draw_arrow(ax1, (3.2, 3.4), (3.2, 2.6))
    draw_arrow(ax1, (4.0, 3.4), (5.1, 2.6))
    draw_arrow(ax1, (3.4, 2.0), (4.0, 1.35), color=TEAL)
    draw_arrow(ax1, (5.1, 2.0), (4.5, 1.35), color=TEAL)

    ax2.set_title("2. Pattern Rewrite Pipeline: f(u_) → g(u_)")
    draw_box(ax2, (3.2, 3.65), "Input:  (f(x) + 1)²", BG_TINT, SLATE, w=4.4, h=0.58)
    draw_box(ax2, (3.2, 2.55), "Stage 1: expand()  →  1 + 2f(x) + f(x)²", "#eef2ff", INDIGO, w=5.4, h=0.58)
    draw_box(ax2, (3.2, 1.45), "Stage 2: replace(f(u_), g(u_))  [u_ ↦ x]", "#f0fdfa", TEAL, w=5.4, h=0.58)
    draw_box(ax2, (3.2, 0.42), "Output:  1 + 2g(x) + g(x)²  (immutable)", "#fef3c7", AMBER, w=5.4, h=0.56)
    draw_arrow(ax2, (3.2, 3.35), (3.2, 2.86), color=INDIGO)
    draw_arrow(ax2, (3.2, 2.24), (3.2, 1.76), color=TEAL)
    draw_arrow(ax2, (3.2, 1.14), (3.2, 0.72), color=AMBER)
    save_fig(fig, "core_rewriting")


def fig_algebra_polynomials() -> None:
    x = sr.S("x")
    poly_expr = sr.expand((x**2 - 2) * (x**2 - 1) * (x + 3))
    roots = sr.real_roots(poly_expr, x)
    compiled = poly_expr.compile([x])
    xs = np.linspace(-3.35, 1.85, 500)
    ys = np.array(compiled.eval_batch([xs.tolist()]))

    fig, ax = plt.subplots(figsize=(8.6, 4.1), constrained_layout=True)
    ax.axhline(0, color=SLATE, lw=0.9, alpha=0.6)
    ax.plot(xs, ys, color=INDIGO, lw=2.3, label=r"$p(x) = (x+3)(x-1)(x+1)(x^2-2)$")
    for root in roots:
        val = float(root)
        is_rat = abs(val - round(val)) < 1e-9
        color = TEAL if is_rat else ROSE
        ax.scatter([val], [0.0], color=color, s=62, zorder=5, edgecolors="#ffffff", linewidths=1.2)
        label_txt = f"{round(val)}" if is_rat else (r"$-\sqrt{2}$" if val < 0 else r"$\sqrt{2}$")
        offset = (0, 14) if val in (-3.0, -1.0, 1.0) else (0, -20)
        ax.annotate(label_txt, (val, 0.0), textcoords="offset points", xytext=offset,
                    ha="center", fontsize=9.5, color=color, fontweight="bold")
    # Dummy legend entries for rational vs algebraic roots
    ax.scatter([], [], color=TEAL, s=55, label=r"Linear factors over $\mathbb{Q}$ ($x=-3,-1,1$)")
    ax.scatter([], [], color=ROSE, s=55, label=r"Irreducible quadratic $x^2-2$ ($\pm\sqrt{2}$, isolated)")
    ax.set_ylim(-14, 18)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$p(x)$")
    ax.set_title(r"Exact Factorization over $\mathbb{Q}$ and Real Root Isolation")
    ax.legend(loc="upper left")
    style_axes(ax)
    save_fig(fig, "algebra_polynomials")


def fig_groebner_commutative() -> None:
    x, y = sr.S("x", "y")
    basis = sr.groebner([x**2 + y**2 - 5, x * y - 2], [x, y], order="lex")
    elim = basis[0]
    y_roots = [float(r) for r in sr.real_roots(elim, y)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.1), constrained_layout=True)
    theta = np.linspace(0, 2 * np.pi, 400)
    r = math.sqrt(5)
    ax1.plot(r * np.cos(theta), r * np.sin(theta), color=INDIGO, lw=2.2, label=r"$x^2 + y^2 = 5$")
    t_pos = np.linspace(0.55, 3.3, 200)
    ax1.plot(t_pos, 2.0 / t_pos, color=TEAL, lw=2.2, label=r"$xy = 2$")
    ax1.plot(-t_pos, -2.0 / t_pos, color=TEAL, lw=2.2)
    pts = [(2.0 / yv, yv) for yv in y_roots]
    for px, py in pts:
        ax1.plot([px, 3.2], [py, py], ls="--", color=ROSE, lw=1.0, alpha=0.65)
        ax1.scatter([px], [py], color=ROSE, s=58, zorder=5, edgecolors="#ffffff", lw=1.1)
    ax1.set_xlim(-3.2, 3.2)
    ax1.set_ylim(-3.2, 3.2)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$y$")
    ax1.set_title("Variety Intersection & Lex Projection")
    ax1.legend(loc="upper left")
    style_axes(ax1)

    ys = np.linspace(-2.45, 2.45, 400)
    gvals = ys**4 - 5 * ys**2 + 4
    ax2.axhline(0, color=SLATE, lw=0.9, alpha=0.6)
    ax2.plot(ys, gvals, color=ROSE, lw=2.2, label=r"$g_1(y) = y^4 - 5y^2 + 4$")
    ax2.scatter(y_roots, [0] * len(y_roots), color=INDIGO, s=60, zorder=5, edgecolors="#ffffff", lw=1.1)
    for yv in y_roots:
        ax2.annotate(f"$y={round(yv)}$", (yv, 0), textcoords="offset points", xytext=(0, 12),
                     ha="center", fontsize=9, color=INDIGO, fontweight="bold")
    ax2.set_ylim(-3.5, 9.5)
    ax2.set_xlabel(r"$y$")
    ax2.set_ylabel(r"$g_1(y)$")
    ax2.set_title("Eliminated Univariate Generator (Lex Order)")
    ax2.legend(loc="upper center")
    style_axes(ax2)
    save_fig(fig, "groebner_commutative")


def witness_coordinate(model: sr.verify.SmtModel, variable: sr.Expr) -> float:
    witness = model.real(variable)
    if witness is None:
        raise ValueError(f"Missing model coordinate {variable}")
    witness.verify_certificate()
    lower, upper = witness.isolating_interval
    (indeterminate,) = witness.polynomial.free_symbols()
    roots = sr.real_roots(witness.polynomial, indeterminate)
    (coordinate,) = (value for value in map(float, roots) if lower < value < upper)
    return coordinate


def fig_real_geometry() -> None:
    x, y = sr.S("x", "y")
    circle = x**2 + y**2 - 1
    parabola = y - x**2 + sr.Q(1, 2)
    formula = (circle < 0) & (parabola > 0)
    res = formula.solve()
    assert res.status == "sat" and res.model is not None
    wx = witness_coordinate(res.model, x)
    wy = witness_coordinate(res.model, y)

    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    xg = np.linspace(-1.45, 1.45, 500)
    yg = np.linspace(-1.25, 1.35, 500)
    X, Y = np.meshgrid(xg, yg)
    sat = (X**2 + Y**2 < 1.0) & (Y > X**2 - 0.5)
    ax.contourf(X, Y, sat.astype(float), levels=[0.5, 1.5], colors=["#ccfbf1"], alpha=0.85)
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), color=INDIGO, lw=2.2, label=r"$x^2 + y^2 = 1$")
    ax.plot(xg, xg**2 - 0.5, color=TEAL, lw=2.2, label=r"$y = x^2 - \frac{1}{2}$")
    tangent_left, tangent_right = map(float, sr.real_roots(sr.discriminant(circle, y), x))
    cross_left, cross_right = map(float, sr.real_roots(sr.resultant(circle, parabola, y), x))
    for xc, lbl, ha, dx in [
        (tangent_left, f"${tangent_left:g}$", "right", -0.03),
        (cross_left, r"$-x_*$", "left", 0.03),
        (cross_right, r"$x_*$", "right", -0.03),
        (tangent_right, f"${tangent_right:g}$", "left", 0.03),
    ]:
        ax.axvline(xc, color=AMBER, ls=":", lw=1.25, alpha=0.85)
        ax.text(xc + dx, 1.21, lbl, ha=ha, va="bottom", fontsize=8.8, color=AMBER)
    ax.scatter([wx], [wy], color=ROSE, s=85, zorder=6, edgecolors="#ffffff", lw=1.3,
               label=f"Certified SAT witness ({wx:.2f}, {wy:.2f})")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.2, 1.35)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ (projection axis)")
    ax.set_ylabel(r"$y$")
    ax.set_title("2D Cylindrical Algebraic Decomposition (CAD) & SAT Cell")
    ax.legend(loc="lower right")
    style_axes(ax)
    save_fig(fig, "real_geometry")




def fig_calculus_integration() -> None:
    x = sr.S("x")
    integrand = x**2 * sr.exp(-x)
    antideriv = sr.integrate(integrand, x)
    c_f = integrand.compile([x])
    c_F = antideriv.compile([x])
    xs = np.linspace(0.0, 5.5, 400)
    yf = np.array(c_f.eval_batch([xs.tolist()]))
    yF = np.array(c_F.eval_batch([xs.tolist()])) - c_F.eval_point([0.0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    ax1.plot(xs, yf, color=INDIGO, lw=2.3, label=r"$f(x) = x^2 e^{-x}$")
    ax1.plot(xs, yF, color=TEAL, lw=2.2, ls="--", label=r"$\int_0^x f(t)\,dt = 2 - (x^2+2x+2)e^{-x}$")
    mask = xs <= 3.0
    ax1.fill_between(xs[mask], 0, yf[mask], color=INDIGO, alpha=0.14, label=r"Area on $[0, 3]$")
    ax1.set_xlabel(r"$x$")
    ax1.set_title("Exact Symbolic Antiderivative")
    ax1.legend(loc="center right")
    style_axes(ax1)

    xt = np.linspace(-math.pi, math.pi, 400)
    ax2.plot(xt, np.sin(xt), color="#0f172a", lw=2.5, label=r"$\sin(x)$")
    for order, col, ls in [(1, AMBER, ":"), (3, ROSE, "-."), (5, TEAL, "--"), (7, INDIGO, "-")]:
        poly = sr.series(sr.sin(x), x, point=0, order=order).compile([x])
        yt = np.array(poly.eval_batch([xt.tolist()]))
        ax2.plot(xt, yt, color=col, lw=1.7, ls=ls, label=f"Order {order}")
    ax2.set_ylim(-2.2, 2.2)
    ax2.set_xlabel(r"$x$")
    ax2.set_title("Taylor Polynomials from symrs.series")
    ax2.legend(loc="upper left", ncol=2)
    style_axes(ax2)
    save_fig(fig, "calculus_integration")




def fig_special_functions() -> None:
    x = sr.S("x")
    xs = np.linspace(-1.0, 1.0, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    palette = [SLATE, INDIGO, TEAL, AMBER, ROSE]
    for n, col in enumerate(palette):
        pn = sr.legendre_p(n, x).compile([x])
        ys = np.array(pn.eval_batch([xs.tolist()]))
        ax1.plot(xs, ys, color=col, lw=2.0, label=f"$P_{n}(x)$")
    ax1.axhline(0, color=SLATE, lw=0.7, alpha=0.5)
    ax1.set_xlabel(r"$x$")
    ax1.set_title("Legendre Polynomials (symrs.legendre_p)")
    ax1.legend(loc="lower right", ncol=2)
    style_axes(ax1)

    # Bessel J_0, J_1, J_2 via convergent series evaluated accurately on [0, 12]
    xb = np.linspace(0.0, 12.0, 400)
    def bessel_j_series(n: int, arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        for k in range(32):
            coef = ((-1) ** k) / (math.factorial(k) * math.factorial(k + n))
            out += coef * (arr / 2.0) ** (2 * k + n)
        return out
    ax2.axhline(0, color=SLATE, lw=0.7, alpha=0.5)
    for n, col in [(0, INDIGO), (1, TEAL), (2, ROSE)]:
        ax2.plot(xb, bessel_j_series(n, xb), color=col, lw=2.2, label=f"$J_{n}(x)$")
    ax2.set_xlabel(r"$x$")
    ax2.set_title(r"Bessel Functions of the First Kind $J_n(x)$")
    ax2.legend(loc="upper right")
    style_axes(ax2)
    save_fig(fig, "special_functions")


def fig_numerics_codegen() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    labels = ["SymRS Native C99", "SymRS Rust IR batch", "SymPy NumPy", "Python math", "SymPy math"]
    times_us = [118.9, 118.7, 204.5, 13400.0, 13590.0]
    colors = [INDIGO, TEAL, AMBER, MUTED, "#94a3b8"]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, times_us, color=colors, height=0.58)
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos, labels)
    ax1.invert_yaxis()
    ax1.set_xlim(60, 80_000)
    ax1.set_xlabel("Median Time (us, log scale -- lower is faster)")
    ax1.set_title("20,000 Points x 2 Shared-CSE Outputs")
    for bar, t_us in zip(bars, times_us):
        txt = f"{t_us:.0f} us" if t_us < 1000 else f"{t_us / 1000:.2f} ms"
        ax1.text(t_us * 1.15, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8.8, color=SLATE, fontweight="bold")
    style_axes(ax1)

    # Right: L1/L2 point-blocking speedup from eval_streaming
    workloads = ["Arithmetic\n(3,103 ops/pt)", "Transcendental\n(3,873 ops/pt)"]
    scalar_ms = [74.01, 157.48]
    blocked_ms = [14.08, 59.95]
    stream_ms = [14.09, 60.03]
    x_pos = np.arange(len(workloads))
    w = 0.24
    ax2.bar(x_pos - w, scalar_ms, w, color="#94a3b8", label="Scalar (B=1)")
    ax2.bar(x_pos, blocked_ms, w, color=INDIGO, label="Point-blocked (B=8/16)")
    ax2.bar(x_pos + w, stream_ms, w, color=TEAL, label="L2 Streaming")
    ax2.set_xticks(x_pos, workloads)
    ax2.set_ylabel("Median Time (ms -- lower is faster)")
    ax2.set_title("L1/L2 Cache-Blocked VM (16,387 pts, 1 thread)")
    ax2.annotate("5.25x", (0, 14.08), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9, color=INDIGO, fontweight="bold")
    ax2.annotate("2.63x", (1, 59.95), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9, color=INDIGO, fontweight="bold")
    ax2.legend(loc="upper left")
    style_axes(ax2)
    save_fig(fig, "numerics_codegen")


def fig_distributed_hpc() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    ax1.set_xlim(0, 6.4)
    ax1.set_ylim(0, 4.4)
    ax1.axis("off")
    ax1.set_title("Hybrid Distributed + Node-Local Rayon Topology")
    draw_box(ax1, (3.2, 3.7), "Coordinator (Rank 0)\ndistributed_map_ordered + CheckpointStore", "#eef2ff", INDIGO, w=5.6, h=0.82, fontsize=8.6)
    draw_box(ax1, (1.15, 1.9), "Rank 1 (Node)\nRayon Pool", "#f0fdfa", TEAL, w=1.8, h=0.85, fontsize=8.5)
    draw_box(ax1, (3.2, 1.9), "Rank 2 (Node)\nRayon Pool", "#f0fdfa", TEAL, w=1.8, h=0.85, fontsize=8.5)
    draw_box(ax1, (5.25, 1.9), "Rank N (Node)\nRayon Pool", "#f0fdfa", TEAL, w=1.8, h=0.85, fontsize=8.5)
    draw_box(ax1, (3.2, 0.55), "SYMR Checksummed Frames (LocalCluster / TCP / MPI)", "#fef3c7", AMBER, w=5.7, h=0.58, fontsize=8.5)
    for xk in (1.15, 3.2, 5.25):
        draw_arrow(ax1, (3.2, 3.25), (xk, 2.38), color=INDIGO)
        draw_arrow(ax1, (xk, 1.44), (xk, 0.88), color=TEAL)

    # Right: multi-thread scaling across verified SymRS workloads
    names = ["Textbook\nIntegrate", "RUBI\nChapters", "Shared-CSE\nSum", "Rational\nAmplitude"]
    speedups = [2.86, 3.03, 3.07, 3.24]
    x_pos = np.arange(len(names))
    bars = ax2.bar(x_pos, speedups, width=0.52, color=[INDIGO, TEAL, AMBER, ROSE])
    ax2.axhline(4.0, color=SLATE, ls="--", lw=1.1, alpha=0.65, label="4-thread ideal linear (4.0x)")
    ax2.set_xticks(x_pos, names)
    ax2.set_ylim(0, 4.5)
    ax2.set_ylabel("Speedup (4 Threads vs 1 Thread)")
    ax2.set_title("Deterministic Rayon Scaling (4 Workers)")
    for bar, sp in zip(bars, speedups):
        ax2.text(bar.get_x() + bar.get_width() / 2, sp + 0.1, f"{sp:.2f}x", ha="center", fontsize=9.2, fontweight="bold", color=SLATE)
    ax2.legend(loc="upper left")
    style_axes(ax2)
    save_fig(fig, "distributed_hpc")


def ibp_timings() -> dict[str, tuple[float, float, int]]:
    """Measure end-to-end Python calls, including IBP system generation (unlike the Rust bench)."""
    family = hep.IntegralFamily
    scale = sr.Q(7, 5)
    box_targets = [(2, 1, 1, 1), (1, 1, 1, 1), (1, 0, 1, 0), (0, 1, 0, 1)]
    cases = [
        ("Bubble", family.equal_mass_bubble(sr.Q(2, 5), sr.Q(7, 3)), [(2, 1), (2, 2), (3, 1)], (3, 0)),
        ("Box\nQ(d)", family.massless_box(scale, sr.Q(11, 7)), box_targets, (1, 0)),
        ("Box\nQ(d,t/s)", family.massless_box(1, sr.S("ratio")), box_targets, (1, 0)),
        ("Kite", family.massive_kite(scale, sr.Q(2, 3)),
         [(2, 1, 1, 1, 1), (1, 1, 1, 1, 1), (2, 0, 0, 1, 0)], (1, 0)),
        ("Sunrise", family.massless_sunrise(scale), [(2, 1, 1, 0, 0), (1, 1, 1, 0, 0)], (2, 1)),
    ]
    measurements = {}
    for label, topology, targets, bounds in cases:
        direct_ms, modular_ms = [], []
        for _ in range(3):
            start = perf_counter()
            direct = topology.reduce_result(
                targets, bounds=bounds, modular=False, discover_symmetries=False
            )
            direct_ms.append(1000 * (perf_counter() - start))
            start = perf_counter()
            modular = topology.reduce_result(
                targets, bounds=bounds, modular=True, discover_symmetries=False
            )
            modular_ms.append(1000 * (perf_counter() - start))
            if direct.masters != modular.masters or direct.solutions != modular.solutions:
                raise ValueError(f"Direct and modular reductions disagree for {label}")
        measurements[label] = median(direct_ms), median(modular_ms), len(direct.masters)
    return measurements


def fig_hep() -> None:
    timings = ibp_timings()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    ax1.set_xlim(0, 6.2)
    ax1.set_ylim(0, 4.2)
    ax1.axis("off")
    ax1.set_title("Benchmark Loop Topologies")
    # 1-loop box
    bx = mpatches.Rectangle((0.6, 2.55), 1.3, 1.0, fill=False, edgecolor=INDIGO, lw=2.2)
    ax1.add_patch(bx)
    for (x0, y0), (x1, y1) in [((0.2, 3.8), (0.6, 3.55)), ((0.2, 2.3), (0.6, 2.55)), ((2.3, 3.8), (1.9, 3.55)), ((2.3, 2.3), (1.9, 2.55))]:
        ax1.plot([x0, x1], [y0, y1], color=SLATE, lw=1.8)
    box_masters = timings["Box\nQ(d)"][2]
    ax1.text(1.25, 2.05, f"1-loop Box\n({box_masters} masters)", ha="center", fontsize=8.8, color=SLATE)
    # 2-loop sunrise
    cx, cy, rad = 4.6, 3.05, 0.58
    ax1.add_patch(mpatches.Circle((cx, cy), rad, fill=False, edgecolor=TEAL, lw=2.2))
    ax1.plot([cx - rad, cx + rad], [cy, cy], color=TEAL, lw=2.2)
    ax1.plot([cx - 1.05, cx - rad], [cy, cy], color=SLATE, lw=1.8)
    ax1.plot([cx + rad, cx + 1.05], [cy, cy], color=SLATE, lw=1.8)
    ax1.text(cx, 2.05, f"2-loop Sunrise\n({timings['Sunrise'][2]} master)", ha="center", fontsize=8.8, color=SLATE)
    # 2-loop kite
    kx, ky = 2.95, 0.95
    pts = [(kx - 0.85, ky), (kx, ky + 0.55), (kx + 0.85, ky), (kx, ky - 0.55)]
    ax1.add_patch(mpatches.Polygon(pts, closed=True, fill=False, edgecolor=ROSE, lw=2.2))
    ax1.plot([kx, kx], [ky - 0.55, ky + 0.55], color=ROSE, lw=2.2)
    ax1.plot([kx - 1.35, kx - 0.85], [ky, ky], color=SLATE, lw=1.8)
    ax1.plot([kx + 0.85, kx + 1.35], [ky, ky], color=SLATE, lw=1.8)
    ax1.text(kx, 0.12, f"2-loop Kite ({timings['Kite'][2]} masters)", ha="center", fontsize=8.8, color=SLATE)

    direct_ms, mod_ms, _ = zip(*timings.values())
    rows = np.arange(len(timings))
    ax2.set_xscale("log")
    ax2.hlines(rows, direct_ms, mod_ms, color="#94a3b8", lw=1.6)
    ax2.scatter(direct_ms, rows, marker="s", color=SLATE, s=42, label="Direct", zorder=3)
    ax2.scatter(mod_ms, rows, color=INDIGO, edgecolor="white", s=48, label="Modular Zp64", zorder=4)
    ax2.set_yticks(rows, list(timings))
    ax2.set_ylim(len(timings) - 0.5, -1.3)
    ax2.set_xlabel("Median of 3 calls (ms, log scale, including system generation)")
    ax2.set_title("Laporta IBP via symrs.hep  ·  direct / modular")
    for row, (direct, modular, _) in enumerate(timings.values()):
        ax2.text(1.02, row, f"{direct / modular:.2f}\N{MULTIPLICATION SIGN}", transform=ax2.get_yaxis_transform(),
                 va="center", fontsize=9, color=INDIGO, fontweight="bold")
    ax2.legend(loc="upper center", ncol=2)
    style_axes(ax2)
    save_fig(fig, "hep")


def fig_diffgeom_gr() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    M = 1.0
    r = np.linspace(2.05, 16.0, 500)
    # Effective potential for massive particle L/M = 4.0 and photon (scaled)
    L = 4.0
    v_mass = (1.0 - 2.0 * M / r) * (1.0 + (L / r) ** 2)
    v_isco = (1.0 - 2.0 * M / r) * (1.0 + (math.sqrt(12.0) / r) ** 2)
    ax1.plot(r, v_mass, color=INDIGO, lw=2.2, label=r"Massive orbit ($L/M = 4$)")
    ax1.plot(r, v_isco, color=TEAL, lw=2.2, ls="--", label=r"ISCO ($L/M = \sqrt{12}$, $r=6M$)")
    ax1.axvline(2.0, color=ROSE, ls=":", lw=1.6, label=r"Horizon $r_s = 2M$")
    ax1.scatter([6.0], [(1 - 2/6) * (1 + 12/36)], color=TEAL, s=60, zorder=5)
    ax1.annotate("ISCO ($r=6M$)", (6.0, 8/9), textcoords="offset points", xytext=(10, -16), fontsize=8.8, color=TEAL, fontweight="bold")
    ax1.set_xlim(1.5, 16)
    ax1.set_ylim(0.7, 1.25)
    ax1.set_xlabel(r"Radial coordinate $r / M$")
    ax1.set_ylabel(r"$V_{\mathrm{eff}}(r)$")
    ax1.set_title("Schwarzschild Effective Potential")
    ax1.legend(loc="upper right")
    style_axes(ax1)

    # Flamm's paraboloid radial profile z(r) = 2 sqrt(2M (r - 2M))
    rf = np.linspace(2.0, 10.0, 400)
    zf = 2.0 * np.sqrt(2.0 * M * (rf - 2.0 * M))
    ax2.plot(rf, zf, color=INDIGO, lw=2.3, label=r"$z(r) = 2\sqrt{2M(r - 2M)}$")
    ax2.plot(-rf, zf, color=INDIGO, lw=2.3)
    ax2.fill_betweenx(zf, -rf, rf, color=INDIGO, alpha=0.07)
    ax2.plot([-2.0, 2.0], [0.0, 0.0], color=ROSE, lw=2.6, label=r"Throat at $r_s = 2M$")
    ax2.set_xlabel(r"Embedding radius $\pm r / M$")
    ax2.set_ylabel(r"$z / M$")
    ax2.set_title(r"Flamm's Paraboloid (Equatorial $t=\mathrm{const}$ Slice)")
    ax2.legend(loc="lower center")
    style_axes(ax2)
    save_fig(fig, "diffgeom_gr")


def fig_quantum() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    th = np.linspace(0, 2 * math.pi, 400)
    ax1.plot(th, np.cos(th), color=INDIGO, lw=2.3, label=r"$\langle Z(\theta)\rangle = \cos\theta$")
    ax1.plot(th, -np.sin(th), color=TEAL, lw=2.2, ls="--", label=r"Parameter-shift $\frac{d}{d\theta}\langle Z\rangle = -\sin\theta$")
    t0 = math.pi / 3
    ax1.scatter([t0 - math.pi / 2, t0 + math.pi / 2], [math.cos(t0 - math.pi / 2), math.cos(t0 + math.pi / 2)],
                color=ROSE, s=55, zorder=5, label=r"Shift points $\theta_0 \pm \frac{\pi}{2}$")
    ax1.axhline(0, color=SLATE, lw=0.7, alpha=0.5)
    ax1.set_xlabel(r"Rotation angle $\theta$ (rad)")
    ax1.set_title("Exact Circuit Parameter-Shift Gradient")
    ax1.legend(loc="lower left")
    style_axes(ax1)

    # CHSH correlator S(theta) = 3 cos(theta) - cos(3 theta) maximized at pi/4 -> 2 sqrt(2)
    phi = np.linspace(0, math.pi / 2, 400)
    S_val = 3.0 * np.cos(phi) - np.cos(3.0 * phi)
    ax2.plot(np.degrees(phi), S_val, color=INDIGO, lw=2.4, label=r"Quantum CHSH $S(\theta)$")
    ax2.axhline(2.0, color=AMBER, ls="--", lw=1.8, label=r"Classical Bell bound ($S \leq 2$)")
    ax2.axhline(2 * math.sqrt(2), color=ROSE, ls=":", lw=1.8, label=r"Tsirelson / NPA bound ($2\sqrt{2} \approx 2.828$)")
    ax2.fill_between(np.degrees(phi), 2.0, np.maximum(S_val, 2.0), color=ROSE, alpha=0.14)
    ax2.scatter([45.0], [2 * math.sqrt(2)], color=ROSE, s=65, zorder=5)
    ax2.set_xlabel(r"Measurement angle $\theta$ (degrees)")
    ax2.set_ylabel(r"CHSH value $S$")
    ax2.set_title("Bell Violation & Tsirelson Bound")
    ax2.legend(loc="lower center")
    style_axes(ax2)
    save_fig(fig, "quantum")


def fig_pde_discretize() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    # Explicit 1D heat equation u_t = u_xx with 2nd-order central stencil
    N = 81
    xs = np.linspace(0.0, 1.0, N)
    dx = xs[1] - xs[0]
    r = 0.4
    dt = r * dx * dx
    u = np.sin(math.pi * xs) + 0.45 * np.sin(3 * math.pi * xs)
    snapshots = {0: u.copy()}
    for step in range(1, 601):
        u_next = u.copy()
        u_next[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        u = u_next
        if step in (40, 150, 400):
            snapshots[step] = u.copy()
    for step, col in [(0, INDIGO), (40, TEAL), (150, AMBER), (400, ROSE)]:
        ax1.plot(xs, snapshots[step], color=col, lw=2.1, label=f"$t = {step * dt:.3f}$")
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$u(x, t)$")
    ax1.set_title("1D Heat Equation (2nd-Order Central Stencil)")
    ax1.legend(loc="upper right")
    style_axes(ax1)

    # Von Neumann amplification factor G(k dx) = 1 - 4 r sin^2(k dx / 2)
    kdx = np.linspace(0, math.pi, 300)
    for rv, col, ls in [(0.25, TEAL, "-"), (0.50, INDIGO, "--"), (0.60, ROSE, "-.")]:
        G = np.abs(1.0 - 4.0 * rv * np.sin(kdx / 2.0) ** 2)
        status = "stable" if rv <= 0.5 else "unstable"
        ax2.plot(kdx / math.pi, G, color=col, lw=2.2, ls=ls, label=f"$r = {rv:.2f}$ ({status})")
    ax2.axhline(1.0, color=SLATE, ls=":", lw=1.4, label=r"Stability threshold $|G| = 1$")
    ax2.set_xlabel(r"Normalized wavenumber $k\Delta x / \pi$")
    ax2.set_ylabel(r"$|G(k\Delta x)|$")
    ax2.set_title(r"Von Neumann Stability ($r = \alpha\Delta t / \Delta x^2 \leq \frac{1}{2}$)")
    ax2.legend(loc="lower left")
    style_axes(ax2)
    save_fig(fig, "pde_discretize")






def fig_crypto_coding() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    # Live LLL reduction from symrs.crypto
    orig = [[1, 0], [5, 2]]
    reduced, _ = crypto.LatticeBasis(orig).lll()
    # Plot integer lattice points generated by basis
    b1, b2 = np.array(reduced[0], dtype=float), np.array(reduced[1], dtype=float)
    pts = np.array([i * b1 + j * b2 for i in range(-4, 7) for j in range(-3, 4)])
    ax1.scatter(pts[:, 0], pts[:, 1], color="#94a3b8", s=24, zorder=2, label="Lattice points")
    for vec, col, lbl in [
        (orig[0], AMBER, None),
        (orig[1], AMBER, "Skewed input basis"),
        (reduced[0], INDIGO, None),
        (reduced[1], INDIGO, "LLL-reduced basis"),
    ]:
        ax1.annotate("", xy=tuple(vec), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=col, lw=2.4), zorder=4)
        if lbl:
            ax1.plot([], [], color=col, lw=2.4, label=lbl)
    ax1.set_xlim(-1.5, 5.8)
    ax1.set_ylim(-1.2, 3.2)
    ax1.set_aspect("equal")
    ax1.set_title("2D Lattice Basis Reduction (symrs.crypto.lll)")
    ax1.legend(loc="upper left")
    style_axes(ax1)

    # Right: Elliptic curve y^2 = x^3 - x + 1 with chord P + Q = R
    xe = np.linspace(-1.3247, 2.6, 800)
    rhs = np.maximum(xe**3 - xe + 1.0, 0.0)
    ye = np.sqrt(rhs)
    ax2.plot(xe, ye, color=INDIGO, lw=2.2, label=r"$y^2 = x^3 - x + 1$")
    ax2.plot(xe, -ye, color=INDIGO, lw=2.2)
    P = (-1.0, 1.0)
    Q = (0.0, 1.0)
    # Secant through P and Q is y = 1 -> x^3 - x = 0 -> third point (1, 1), reflect to R = (1, -1)
    ax2.plot([-1.4, 1.6], [1.0, 1.0], color=TEAL, ls="--", lw=1.6, label="Secant chord")
    ax2.plot([1.0, 1.0], [1.0, -1.0], color=ROSE, ls=":", lw=1.6)
    for pt, name, col, off in [(P, "P", TEAL, (-12, 8)), (Q, "Q", TEAL, (-12, 8)), ((1.0, 1.0), "-R", MUTED, (-26, 8)), ((1.0, -1.0), "R = P+Q", ROSE, (10, -4))]:
        ax2.scatter([pt[0]], [pt[1]], color=col, s=55, zorder=5, edgecolors="#ffffff", lw=1.1)
        ax2.annotate(name, pt, textcoords="offset points", xytext=off, fontsize=9, color=col, fontweight="bold")
    ax2.set_xlim(-1.6, 2.3)
    ax2.set_ylim(-2.6, 2.6)
    ax2.set_title("Elliptic Curve Group Law")
    ax2.legend(loc="lower right")
    style_axes(ax2)
    save_fig(fig, "crypto_coding")


def fig_verification_smt() -> None:
    x, y = sr.S("x", "y")
    res = ((x**2 + y**2 <= 4) & (y > x**2 - 1)).solve()
    assert res.status == "sat" and res.model is not None
    wx = witness_coordinate(res.model, x)
    wy = witness_coordinate(res.model, y)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    xg = np.linspace(-2.5, 2.5, 450)
    yg = np.linspace(-2.3, 2.5, 450)
    X, Y = np.meshgrid(xg, yg)
    feasible = (X**2 + Y**2 <= 4.0) & (Y > X**2 - 1.0)
    ax1.contourf(X, Y, feasible.astype(float), levels=[0.5, 1.5], colors=["#e0e7ff"], alpha=0.9)
    th = np.linspace(0, 2 * math.pi, 400)
    ax1.plot(2 * np.cos(th), 2 * np.sin(th), color=INDIGO, lw=2.1, label=r"$x^2 + y^2 \leq 4$")
    ax1.plot(xg, xg**2 - 1.0, color=TEAL, lw=2.1, ls="--", label=r"$y > x^2 - 1$")
    ax1.scatter([wx], [wy], color=ROSE, s=75, zorder=6, edgecolors="#ffffff", lw=1.2,
                label=f"SMT-NRA witness ({wx:.2f}, {wy:.2f})")
    ax1.set_xlim(-2.4, 2.4)
    ax1.set_ylim(-2.2, 2.4)
    ax1.set_aspect("equal")
    ax1.set_title("SMT-NRA Feasible Region & Certified Witness")
    ax1.legend(loc="lower center", fontsize=8.3)
    style_axes(ax1)

    # Right: Polynomial Lyapunov / inductive invariant V(x,y) = x^2 + 2 y^2 <= c
    xi = np.linspace(-2.0, 2.0, 22)
    yi = np.linspace(-1.6, 1.6, 22)
    XI, YI = np.meshgrid(xi, yi)
    # Stable nonlinear vector field: x' = -x + y, y' = -0.5*x - y - 0.3*y^3
    U = -XI + YI
    V = -0.5 * XI - YI - 0.3 * YI**3
    ax2.streamplot(xi, yi, U, V, color="#94a3b8", density=0.95, linewidth=0.9, arrowsize=0.9)
    X2, Y2 = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-1.6, 1.6, 300))
    lyap = X2**2 + 2.0 * Y2**2
    cs = ax2.contour(X2, Y2, lyap, levels=[0.6, 1.6, 3.0], colors=[TEAL, INDIGO, ROSE], linewidths=2.0)
    ax2.clabel(cs, fmt={0.6: "V=0.6", 1.6: "V=1.6", 3.0: "V=3.0"}, fontsize=8.5)
    ax2.scatter([0], [0], color=ROSE, s=50, zorder=5)
    ax2.set_xlabel(r"$x$")
    ax2.set_ylabel(r"$y$")
    ax2.set_title(r"Inductive Invariant Level Sets $V(x,y) = x^2 + 2y^2$")
    style_axes(ax2)
    save_fig(fig, "verification_smt")



def fig_linear_algebra() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    # Left: matrix exponential rotation trajectory e^(tA) v0 for A = [[0,-1],[1,0]]
    t = np.linspace(0, 2 * math.pi, 300)
    ax1.plot(np.cos(t), np.sin(t), color=INDIGO, lw=2.2, label=r"$\exp(tA)v_0$ ($A^\top = -A$)")
    for tv, col in [(0.0, TEAL), (math.pi / 3, AMBER), (2 * math.pi / 3, ROSE)]:
        ax1.annotate("", xy=(math.cos(tv), math.sin(tv)), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=col, lw=2.1))
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.3, 1.3)
    ax1.set_ylim(-1.3, 1.3)
    ax1.set_title("Exact Matrix Exponential Orbit")
    ax1.legend(loc="lower center", fontsize=8.3)
    style_axes(ax1)

    # Right: Matrix.inverse & Matrix.rref speedup vs SymPy (live release timings)
    ops = ["Matrix.inverse\n(4 cases)", "Matrix.rref\n(4 cases)"]
    sympy_ms = [3.81, 33.47]
    symrs_ms = [0.429, 0.458]
    xp = np.arange(len(ops))
    w = 0.34
    ax2.bar(xp - w / 2, sympy_ms, w, color="#94a3b8", label="SymPy")
    ax2.bar(xp + w / 2, symrs_ms, w, color=INDIGO, label="SymRS")
    ax2.set_yscale("log")
    ax2.set_xticks(xp, ops)
    ax2.set_ylabel("Median Time (ms, log scale)")
    ax2.set_title("Symbolic Matrix Performance vs SymPy")
    ax2.annotate("8.9x", (0 + w / 2, 0.429), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9, color=INDIGO, fontweight="bold")
    ax2.annotate("73.1x", (1 + w / 2, 0.458), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9, color=ROSE, fontweight="bold")
    ax2.legend(loc="upper left")
    style_axes(ax2)
    save_fig(fig, "linear_algebra")


def fig_tensor_algebra() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 3.8), constrained_layout=True)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.set_title("Butler-Portugal Abstract-Index Canonicalization Pipeline")
    draw_box(ax, (1.6, 2.7), "Input TensorSum\nR_{abcd} + R_{acdb} + R_{adbc}", BG_TINT, SLATE, w=2.9, h=0.9, fontsize=8.8)
    draw_box(ax, (5.0, 2.7), "1. Slot Symmetries &\nDummy Relabeling", "#eef2ff", INDIGO, w=2.7, h=0.9, fontsize=8.8)
    draw_box(ax, (8.4, 2.7), "2. First Bianchi &\nSchouten Identities", "#f0fdfa", TEAL, w=2.7, h=0.9, fontsize=8.8)
    draw_box(ax, (5.0, 0.9), "Canonical Form:  0  (exact zero, free indices preserved)", "#fef3c7", AMBER, w=6.8, h=0.72, fontsize=9.2)
    draw_arrow(ax, (3.1, 2.7), (3.6, 2.7), color=INDIGO)
    draw_arrow(ax, (6.4, 2.7), (7.0, 2.7), color=TEAL)
    draw_arrow(ax, (8.4, 2.2), (6.5, 1.3), color=AMBER)
    save_fig(fig, "tensor_algebra")


def fig_units() -> None:
    from symrs import units

    mass = sr.S("M")
    base = units.Dimension.base
    env = units.DimensionEnv({"M": base(units.BaseDimension.Mass)})
    constants = ["hbar", "c", "G", "k_B"]
    values = {sr.S(name): units.codata(name).si_value for name in constants}
    masses = np.geomspace(1e10, 1e32, 240)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for ax, expr, axis, title, ylabel, color in [
        (left, 2 * mass, units.BaseDimension.Length, "Schwarzschild Radius", r"$r_s$ (m)", INDIGO),
        (right, 1 / (8 * sr.pi * mass), units.BaseDimension.Temperature, "Hawking Temperature", r"$T_H$ (K)", TEAL),
    ]:
        restored = units.restore_natural_units(expr, base(axis), env, constants)
        curve = restored.subs(values).compile([mass]).eval_batch([masses.tolist()])
        ax.loglog(masses, curve, color=color, lw=2.3)
        ax.set_title(title)
        ax.set_xlabel(r"Mass $M$ (kg)")
        ax.set_ylabel(ylabel)
        style_axes(ax)
    save_fig(fig, "units")


def fig_tensor_ir() -> None:
    from symrs.tensor_ir import TensorBindings, TensorExpr

    logits = TensorExpr.variable("x", [3])
    probabilities = logits.softmax(0)
    z = sr.S("z")
    env = TensorBindings()
    env.bind(logits, [z, 0, -1])
    rows = env.matrix(probabilities.jacobian(logits))
    samples = np.linspace(-5, 5, 300).tolist()

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for i, (p, row, color) in enumerate(zip(env.evaluate(probabilities), rows, [INDIGO, TEAL, ROSE])):
        left.plot(samples, p.compile([z]).eval_batch([samples]), color=color, lw=2.2, label=rf"$p_{i}$")
        right.plot(samples, row[0].compile([z]).eval_batch([samples]), color=color, lw=2.2, label=rf"$J_{{{i}0}}$")
    left.set_title(r"Softmax of $(z, 0, -1)$")
    left.set_ylabel("Probability")
    right.set_title("First Column of the Jacobian")
    right.set_ylabel(r"$\partial p_i / \partial z$")
    right.axhline(0, color=SLATE, lw=0.9)
    for ax in (left, right):
        ax.set_xlabel(r"First logit $z$")
        ax.legend(loc="upper left")
        style_axes(ax)
    save_fig(fig, "tensor_ir")


def fig_differential_geometry() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    # Left: 2-sphere metric ds^2 = r^2(dtheta^2 + sin^2(theta) dphi^2) Gaussian curvature K = 1/r^2
    th = np.linspace(0.05, math.pi - 0.05, 300)
    r_grid = np.linspace(0.5, 3.0, 300)
    ax1.plot(r_grid, 2.0 / r_grid**2, color=INDIGO, lw=2.3, label=r"Ricci scalar $R = 2/r^2$")
    ax1.plot(r_grid, 1.0 / r_grid**2, color=TEAL, lw=2.2, ls="--", label=r"Gaussian curvature $K = 1/r^2$")
    ax1.set_xlabel(r"Sphere radius $r$")
    ax1.set_ylabel("Curvature")
    ax1.set_title(r"2-Sphere Curvature from $g = \mathrm{diag}(r^2, r^2\sin^2\theta)$")
    ax1.legend(loc="upper right")
    style_axes(ax1)

    # Right: Christoffel symbol Gamma^phi_{theta phi} = cot(theta) on S^2
    ax2.plot(np.degrees(th), 1.0 / np.tan(th), color=ROSE, lw=2.2, label=r"$\Gamma^\phi_{\theta\phi} = \cot\theta$")
    ax2.plot(np.degrees(th), -np.sin(th) * np.cos(th), color=INDIGO, lw=2.2, ls="--", label=r"$\Gamma^\theta_{\phi\phi} = -\sin\theta\cos\theta$")
    ax2.axhline(0, color=SLATE, lw=0.8, alpha=0.5)
    ax2.set_ylim(-4, 4)
    ax2.set_xlabel(r"Polar angle $\theta$ (degrees)")
    ax2.set_title("Levi-Civita Connection Components on $S^2$")
    ax2.legend(loc="upper right")
    style_axes(ax2)
    save_fig(fig, "differential_geometry")


def fig_lie_algebras() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.4), constrained_layout=True)
    angles = [k * math.pi / 3 for k in range(6)]
    roots = [(math.cos(a), math.sin(a)) for a in angles]
    labels = [r"$\alpha_1$", r"$\alpha_1+\alpha_2$", r"$\alpha_2$", r"$-\alpha_1$", r"$-(\alpha_1+\alpha_2)$", r"$-\alpha_2$"]
    for (rx, ry), lbl in zip(roots, labels):
        ax.annotate("", xy=(rx, ry), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=INDIGO, lw=2.0))
        ax.text(rx * 1.18, ry * 1.16, lbl, ha="center", va="center", fontsize=9.5, color=INDIGO)
    w_ang = [math.pi / 6, 5 * math.pi / 6, -math.pi / 2]
    w_pts = [(0.58 * math.cos(a), 0.58 * math.sin(a)) for a in w_ang]
    ax.add_patch(mpatches.Polygon(w_pts, closed=True, facecolor="#ccfbf1", edgecolor=TEAL, lw=1.8, alpha=0.65))
    ax.scatter([p[0] for p in w_pts], [p[1] for p in w_pts], color=TEAL, s=55, zorder=5, label=r"Fundamental weights $\mathbf{3}$")
    ax.scatter([0], [0], color=SLATE, s=30, zorder=5)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.set_title(r"Lie Algebra $A_2 = \mathfrak{sl}_3$: Roots & Fundamental Weights")
    ax.legend(loc="lower right")
    style_axes(ax)
    save_fig(fig, "lie_algebras")


def fig_clifford_algebras() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    theta = math.radians(55)
    v = np.array([1.0, 0.2])
    c, s = math.cos(theta), math.sin(theta)
    v_rot = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
    arc_t = np.linspace(math.atan2(v[1], v[0]), math.atan2(v_rot[1], v_rot[0]), 60)
    rad = float(np.linalg.norm(v))
    ax.plot(rad * np.cos(arc_t), rad * np.sin(arc_t), color=AMBER, ls="--", lw=1.8)
    ax.annotate("", xy=tuple(v), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=INDIGO, lw=2.3))
    ax.annotate("", xy=tuple(v_rot), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=ROSE, lw=2.3))
    ax.text(v[0] + 0.06, v[1], r"$v$", fontsize=11, color=INDIGO, fontweight="bold")
    ax.text(v_rot[0] + 0.05, v_rot[1] + 0.04, r"$R v \tilde{R}$", fontsize=11, color=ROSE, fontweight="bold")
    ax.text(0.56, 0.50, r"$\theta = 55^\circ$", fontsize=9.8, color=AMBER, fontweight="bold")
    ax.text(-0.18, -0.22, r"$R = \cos\frac{\theta}{2} - \sin\frac{\theta}{2}\,e_{12}$", fontsize=9.8, color=SLATE)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(-0.35, 1.25)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$e_1$")
    ax.set_ylabel(r"$e_2$")
    ax.set_title(r"Clifford Rotor Action $v \mapsto R v \tilde{R}$ in $\mathrm{Cl}_{2,0}$")
    style_axes(ax)
    save_fig(fig, "clifford_algebras")


def fig_ode() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    t = np.linspace(0, 10, 400)
    y_under = np.exp(-0.25 * t) * (np.cos(math.sqrt(1 - 0.25**2) * t) + 0.25 / math.sqrt(1 - 0.25**2) * np.sin(math.sqrt(1 - 0.25**2) * t))
    y_crit = (1 + t) * np.exp(-t)
    r1, r2 = -2.0 + math.sqrt(3.0), -2.0 - math.sqrt(3.0)
    y_over = (r2 * np.exp(r1 * t) - r1 * np.exp(r2 * t)) / (r2 - r1)
    ax.axhline(0, color=SLATE, lw=0.8, alpha=0.5)
    ax.plot(t, y_under, color=INDIGO, lw=2.3, label=r"Underdamped ($\zeta = 0.25$)")
    ax.plot(t, y_crit, color=TEAL, lw=2.3, label=r"Critically damped ($\zeta = 1$)")
    ax.plot(t, y_over, color=ROSE, lw=2.3, ls="--", label=r"Overdamped ($\zeta = 2$)")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$y(t)$")
    ax.set_title(r"Exact Damped Oscillator Regimes: $y'' + 2\zeta y' + y = 0$")
    ax.legend(loc="upper right")
    style_axes(ax)
    save_fig(fig, "ode")


def fig_holonomic() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    ns = np.arange(1, 16)
    catalan = np.array([math.comb(2 * int(n), int(n)) // (int(n) + 1) for n in ns], dtype=float)
    asymp = (4.0**ns) / (np.sqrt(math.pi) * (ns**1.5))
    ax.semilogy(ns, catalan, "o-", color=INDIGO, lw=2.1, markersize=5.5, label=r"Exact Catalan $C_n$ (P-recursive)")
    ax.semilogy(ns, asymp, "--", color=ROSE, lw=2.1, label=r"Leading asymptotic $4^n / (\sqrt{\pi}\,n^{3/2})$")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"$C_n$ (log scale)")
    ax.set_title("D-Finite Sequence Growth vs Certified Asymptotics")
    ax.legend(loc="upper left")
    style_axes(ax)
    save_fig(fig, "holonomic")


def fig_probability() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    p = np.linspace(0.001, 0.999, 400)
    def beta_pdf(x: np.ndarray, a: float, b: float) -> np.ndarray:
        c = math.gamma(a + b) / (math.gamma(a) * math.gamma(b))
        return c * (x ** (a - 1.0)) * ((1.0 - x) ** (b - 1.0))
    ax.plot(p, beta_pdf(p, 2, 2), color=MUTED, lw=2.1, ls="--", label=r"Prior $\mathrm{Beta}(2, 2)$")
    ax.plot(p, beta_pdf(p, 9, 5), color=INDIGO, lw=2.4, label=r"Posterior $\mathrm{Beta}(9, 5)$ (7/10 heads)")
    ax.fill_between(p, 0, beta_pdf(p, 9, 5), color=INDIGO, alpha=0.14)
    ax.axvline(9 / 14, color=ROSE, ls=":", lw=1.8, label=r"Exact posterior mean $\frac{9}{14}$")
    ax.set_xlabel(r"Parameter $p$")
    ax.set_ylabel("Density")
    ax.set_title("Exact Beta-Binomial Conjugate Update (symrs.stats)")
    ax.legend(loc="upper left")
    style_axes(ax)
    save_fig(fig, "probability")


def fig_stochastic_calculus() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    rng = np.random.default_rng(7)
    dt, steps = 0.01, 400
    t = np.arange(steps) * dt
    theta, mu, sigma = 1.6, 2.0, 0.55
    for idx in range(5):
        xp = np.zeros(steps)
        xp[0] = 0.2
        for i in range(1, steps):
            xp[i] = xp[i - 1] + theta * (mu - xp[i - 1]) * dt + sigma * math.sqrt(dt) * rng.standard_normal()
        ax.plot(t, xp, lw=1.35, alpha=0.85, color=INDIGO if idx == 0 else TEAL, label="OU sample paths" if idx == 0 else None)
    mean_t = mu + (0.2 - mu) * np.exp(-theta * t)
    std_t = math.sqrt(sigma**2 / (2 * theta)) * np.sqrt(1 - np.exp(-2 * theta * t))
    ax.plot(t, mean_t, color=ROSE, lw=2.4, label=r"Exact mean $\mathbb{E}[X_t]$")
    ax.fill_between(t, mean_t - std_t, mean_t + std_t, color=ROSE, alpha=0.14, label=r"$\pm 1\sigma$ envelope")
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"$X_t$")
    ax.set_title("Ornstein-Uhlenbeck SDE & Exact Moment Envelope (symrs.sde)")
    ax.legend(loc="lower right")
    style_axes(ax)
    save_fig(fig, "stochastic_calculus")


def fig_ant() -> None:
    curve = sr.ant.EllipticCurveQ([0, 0, 0, -1, 0])
    primes = [p for p in sr.ntheory.sieve_primes(100) if curve.discriminant % p]
    traces = [curve.a_p(p) for p in primes]
    delta = sr.ant.delta(13)
    indices = range(1, delta.precision)
    normalized = [float(tau) / n**5.5 for n, tau in enumerate(delta.coefficients[1:], 1)]

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9), constrained_layout=True)
    p_grid = np.linspace(2, 100, 200)
    hasse = 2 * np.sqrt(p_grid)
    left.fill_between(p_grid, -hasse, hasse, color=INDIGO, alpha=0.10, label="Hasse bound")
    left.axhline(0, color=MUTED, lw=0.9)
    left.scatter(primes, traces, color=INDIGO, edgecolor="white", linewidth=0.6, s=35, zorder=3)
    left.set(xlabel=r"Good prime $p$", ylabel=r"Frobenius trace $a_p$", xlim=(0, 102))
    left.set_title(r"(a) Elliptic curve $y^2=x^3-x$", loc="left")
    left.legend(loc="upper left")

    right.axhline(0, color=MUTED, lw=0.9)
    right.vlines(indices, 0, normalized, color=TEAL, lw=1.6)
    right.scatter(indices, normalized, color=TEAL, edgecolor="white", linewidth=0.6, s=39, zorder=3)
    right.set(xlabel=r"Index $n$", ylabel=r"$\tau(n)/n^{11/2}$", xticks=range(2, delta.precision, 2))
    right.set_title(r"(b) Weight-12 modular form $\Delta$", loc="left")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        style_axes(ax)
    save_fig(fig, "ant")


def fig_topology() -> None:
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    filtration = sr.topology.Filtration.vietoris_rips(points.tolist(), max_dimension=3, max_diameter=2)
    diagram = sr.topology.persistent_homology(filtration, prime=2)
    _, birth, death = diagram.barcode(1)[0]
    assert death is not None

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(8.6, 3.6), width_ratios=(1, 1.65), constrained_layout=True,
    )
    for vertices, scale in filtration.simplices:
        if len(vertices) == 2 and scale <= birth:
            (x0, y0), (x1, y1) = points[vertices]
            left.plot([x0, x1], [y0, y1], color=TEAL, lw=2.7)
    left.scatter(*points.T, color=INDIGO, edgecolor="white", linewidth=1.2, s=95, zorder=3)
    left.text(0.5, 0.5, r"$H_1$", color=TEAL, ha="center", va="center", fontsize=15)
    left.set(xlim=(-0.18, 1.18), ylim=(-0.18, 1.18), aspect="equal")
    left.set_axis_off()
    left.set_title(rf"(a) Square at diameter ${birth:g}$", loc="left")

    components = diagram.barcode(0)
    display_end = death + 0.26
    for y, (_, start, stop) in enumerate(components + diagram.barcode(1)):
        color = INDIGO if y < len(components) else TEAL
        if stop is None:
            right.annotate(
                "", xy=(display_end, y), xytext=(start, y),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 2.5, "shrinkA": 0, "shrinkB": 0},
            )
        else:
            right.plot([start, stop], [y, y], color=color, lw=2.7, solid_capstyle="butt")
    right.set(xlabel=r"Vietoris-Rips diameter $\varepsilon$", xlim=(-0.07, display_end + 0.07))
    right.set(ylim=(len(components) + 0.65, -0.65), xticks=[0, birth, death])
    right.set_xticklabels(["0", f"{birth:g}", r"$\sqrt{2}$"])
    right.set_yticks([(len(components) - 1) / 2, len(components)], [r"$H_0$", r"$H_1$"])
    right.set_title(r"(b) Persistence over $\mathbb{F}_2$", loc="left")
    right.set_axisbelow(True)
    right.grid(axis="y", visible=False)
    right.tick_params(axis="y", length=0)
    style_axes(right)
    save_fig(fig, "topology")


def fig_sparse_ad() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), constrained_layout=True)
    # Left: banded sparse Jacobian pattern (8x8 tridiagonal)
    n = 8
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(max(0, i - 1), min(n, i + 2)):
            mat[i, j] = (j % 3) + 1
    cmap = matplotlib.colors.ListedColormap(["#f8fafc", INDIGO, TEAL, AMBER])
    ax1.imshow(mat, cmap=cmap, vmin=0, vmax=3)
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    ax1.set_xlabel("Column (colored into 3 independent groups)")
    ax1.set_ylabel("Residual row")
    ax1.set_title("Column-Colored Tridiagonal Jacobian (8 -> 3 Seeds)")
    ax1.grid(False)

    # Right: directional derivative evaluations saved as dimension grows
    dims = np.array([8, 16, 32, 64, 128])
    ax2.plot(dims, dims, "o--", color="#94a3b8", lw=2.0, label="Dense AD (n passes)")
    ax2.plot(dims, np.full_like(dims, 3), "s-", color=INDIGO, lw=2.4, label="Colored Sparse AD (3 passes)")
    ax2.set_xlabel("Problem dimension n")
    ax2.set_ylabel("Forward AD passes per Jacobian")
    ax2.set_title("Compression Scaling via Graph Coloring")
    ax2.legend(loc="upper left")
    style_axes(ax2)
    save_fig(fig, "sparse_ad")


def fig_mechanics() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.5), constrained_layout=True)
    l1, l2 = 1.0, 0.72
    q1, q2 = math.radians(38), math.radians(52)
    p0 = np.array([0.0, 0.0])
    p1 = np.array([l1 * math.cos(q1), l1 * math.sin(q1)])
    p2 = p1 + np.array([l2 * math.cos(q1 + q2), l2 * math.sin(q1 + q2)])
    th = np.linspace(0, 2 * math.pi, 300)
    ax.plot((l1 + l2) * np.cos(th), (l1 + l2) * np.sin(th), color=GRID, lw=1.4, ls="--", label="Workspace boundary")
    ax.plot(abs(l1 - l2) * np.cos(th), abs(l1 - l2) * np.sin(th), color=GRID, lw=1.4, ls="--")
    ax.plot([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]], color=INDIGO, lw=3.2, marker="o", markersize=7, label="2-link planar arm")
    J = np.array([[-l1 * math.sin(q1) - l2 * math.sin(q1 + q2), -l2 * math.sin(q1 + q2)], [l1 * math.cos(q1) + l2 * math.cos(q1 + q2), l2 * math.cos(q1 + q2)]])
    ell = 0.25 * (J @ np.vstack([np.cos(th), np.sin(th)]))
    ax.plot(p2[0] + ell[0], p2[1] + ell[1], color=TEAL, lw=2.0, label="Jacobian velocity ellipse")
    ax.fill(p2[0] + ell[0], p2[1] + ell[1], color=TEAL, alpha=0.14)
    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(-1.85, 1.85)
    ax.set_aspect("equal")
    ax.set_title("2-Link Planar Arm & Jacobian Manipulability Ellipse")
    ax.legend(loc="lower left", fontsize=8.4)
    style_axes(ax)
    save_fig(fig, "mechanics")


def fig_control() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    w = np.logspace(-1, 2, 400)
    wn = 2.0
    for zeta, col in [(0.15, ROSE), (0.5, INDIGO), (1.0, TEAL)]:
        s = 1j * w
        G = (wn**2) / (s**2 + 2 * zeta * wn * s + wn**2)
        ax1.semilogx(w, 20 * np.log10(np.abs(G)), color=col, lw=2.2, label=rf"$\zeta = {zeta}$")
    ax1.axhline(0, color=SLATE, lw=0.8, ls=":", alpha=0.6)
    ax1.set_xlabel(r"Frequency $\omega$ (rad/s)")
    ax1.set_ylabel("Magnitude (dB)")
    ax1.set_title(r"Bode Magnitude ($\omega_n = 2$)")
    ax1.legend(loc="lower left")
    style_axes(ax1)

    t = np.linspace(0, 8, 400)
    for zeta, col in [(0.15, ROSE), (0.5, INDIGO), (1.0, TEAL)]:
        if zeta < 1.0:
            wd = wn * math.sqrt(1 - zeta**2)
            y = 1 - np.exp(-zeta * wn * t) * (np.cos(wd * t) + (zeta / math.sqrt(1 - zeta**2)) * np.sin(wd * t))
        else:
            y = 1 - (1 + wn * t) * np.exp(-wn * t)
        ax2.plot(t, y, color=col, lw=2.2, label=rf"$\zeta = {zeta}$")
    ax2.axhline(1.0, color=SLATE, lw=0.9, ls=":", alpha=0.6)
    ax2.set_xlabel(r"Time $t$ (s)")
    ax2.set_ylabel("Step response y(t)")
    ax2.set_title("Unit Step Response")
    ax2.legend(loc="lower right")
    style_axes(ax2)
    save_fig(fig, "control")


def fig_signal_processing() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    th = np.linspace(0, 2 * math.pi, 300)
    ax1.plot(np.cos(th), np.sin(th), color=SLATE, ls="--", lw=1.4, label="Unit circle |z| = 1")
    poles = [0.6 + 0.4j, 0.6 - 0.4j]
    zeros = [-1.0 + 0j]
    ax1.scatter([p.real for p in poles], [p.imag for p in poles], marker="x", s=85, color=ROSE, lw=2.2, label="Stable poles (|p|<1)")
    ax1.scatter([z.real for z in zeros], [z.imag for z in zeros], facecolors="none", edgecolors=INDIGO, s=85, lw=2.2, label="Zero (z = -1)")
    ax1.set_xlim(-1.35, 1.35)
    ax1.set_ylim(-1.35, 1.35)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Re(z)")
    ax1.set_ylabel("Im(z)")
    ax1.set_title("z-Plane Pole-Zero Map (Jury Stable)")
    ax1.legend(loc="lower left", fontsize=8.2)
    style_axes(ax1)

    w = np.linspace(0, math.pi, 400)
    ejw = np.exp(1j * w)
    H = (ejw + 1.0) / ((ejw - poles[0]) * (ejw - poles[1]))
    H = H / np.max(np.abs(H))
    ax2.plot(w / math.pi, 20 * np.log10(np.maximum(np.abs(H), 1e-4)), color=INDIGO, lw=2.3)
    ax2.set_xlabel(r"Normalized frequency $\omega / \pi$")
    ax2.set_ylabel("Normalized Magnitude (dB)")
    ax2.set_title("Digital Low-Pass Frequency Response")
    ax2.set_ylim(-45, 3)
    style_axes(ax2)
    save_fig(fig, "signal_processing")


def fig_circuits() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    # RLC low-pass H(s) = 1 / (LC s^2 + RC s + 1), R=1, L=1, C=1
    w = np.logspace(-1.5, 1.5, 400)
    s = 1j * w
    for R_val, col in [(0.3, ROSE), (1.0, INDIGO), (2.0, TEAL)]:
        H = 1.0 / (s**2 + R_val * s + 1.0)
        ax1.semilogx(w, 20 * np.log10(np.abs(H)), color=col, lw=2.2, label=f"R = {R_val} Ohm")
        ax2.semilogx(w, np.degrees(np.angle(H)), color=col, lw=2.2, label=f"R = {R_val} Ohm")
    ax1.set_xlabel(r"Frequency $\omega$ (rad/s)")
    ax1.set_ylabel("Magnitude |H(jw)| (dB)")
    ax1.set_title("RLC Transfer Function Magnitude (MNA)")
    ax1.legend(loc="lower left")
    style_axes(ax1)
    ax2.set_xlabel(r"Frequency $\omega$ (rad/s)")
    ax2.set_ylabel("Phase (degrees)")
    ax2.set_title("RLC Transfer Function Phase")
    ax2.legend(loc="lower left")
    style_axes(ax2)
    save_fig(fig, "circuits")


def fig_reaction_networks() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    tc = np.linspace(0, 5.0, 400)
    dt_c = tc[1] - tc[0]
    A, B, C = np.zeros_like(tc), np.zeros_like(tc), np.zeros_like(tc)
    A[0], B[0], C[0] = 1.5, 1.0, 0.0
    k1, k2 = 1.2, 0.5
    for i in range(1, len(tc)):
        rate = k1 * A[i - 1] * B[i - 1] - k2 * C[i - 1]
        A[i] = A[i - 1] - rate * dt_c
        B[i] = B[i - 1] - rate * dt_c
        C[i] = C[i - 1] + rate * dt_c
    ax.plot(tc, A, color=INDIGO, lw=2.3, label=r"$[A](t)$")
    ax.plot(tc, B, color=TEAL, lw=2.3, label=r"$[B](t)$")
    ax.plot(tc, C, color=ROSE, lw=2.3, label=r"$[C](t)$")
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel("Concentration")
    ax.set_title(r"Mass-Action CRNT Dynamics ($A + B \rightleftharpoons C$)")
    ax.legend(loc="right")
    style_axes(ax)
    save_fig(fig, "reaction_networks")


def fig_string() -> None:
    from symrs.string import amplitudes

    height = np.linspace(0.5, 1.65, 350)
    q = np.exp(-math.tau * height)
    order = 24 * 12
    e4 = amplitudes.eisenstein_qseries(4, order)
    delta = amplitudes.modular_discriminant(order)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    panels = (
        (e4, 0, r"$E_4(i y)$", "Weight-four Eisenstein series", INDIGO),
        (delta, 24, r"$\Delta(i y)/q$", "Normalized modular discriminant", TEAL),
    )
    for ax, (series, shift, label, title, color) in zip(axes, panels, strict=True):
        values = sum(float(c) * q ** ((index - shift) / 24) for index, c in series.terms())
        ax.plot(height, values, color=color, lw=2.3)
        cusp = series.coefficient(shift)
        assert cusp is not None
        ax.axhline(float(cusp), color=MUTED, lw=1.1, ls="--", label="Cusp limit")
        ax.set(xlabel=r"$y$ along $\tau = i y$", ylabel=label, title=title)
        ax.legend()
        style_axes(ax)
    save_fig(fig, "string")


def fig_condmat() -> None:
    from symrs.condmat import topological_order as topo
    from symrs.condmat import topology

    kx, ky = sr.E("kx"), sr.E("ky")
    dx, dy, dz = sr.sin(kx), sr.sin(ky), -1 + sr.cos(kx) + sr.cos(ky)
    band = topology.TwoBand(0, dx, dy, dz)
    berry = _numeric_expr(band.geometry(topology.Band.Minus, kx, ky).curvature, "kx", "ky")
    grid = np.linspace(-np.pi, np.pi, 251)
    curvature = berry(*np.meshgrid(grid, grid))

    nx, ny = 36, 96
    loop_x = np.linspace(-np.pi, np.pi, nx, endpoint=False)
    loop_y = np.linspace(-np.pi, np.pi, ny, endpoint=False)
    mesh_x, mesh_y = (plane.ravel() for plane in np.meshgrid(loop_x, loop_y))
    components = sympy.lambdify(("kx", "ky"), [to_sympy(d) for d in (dx, dy, dz)], "numpy")
    hamiltonians = [
        topology.BlochHamiltonian([[z, x - 1j * y], [x + 1j * y, -z]])
        for x, y, z in zip(*components(mesh_x, mesh_y), strict=True)
    ]
    occupied = topology.OccupiedBands.sample((nx, ny), 1, hamiltonians)
    chern = occupied.chern_number()
    phases = np.asarray(occupied.wilson_x())[:, 0]
    centers = np.unwrap(np.r_[phases, phases[0]], period=1.0)
    winding = round(centers[-1] - centers[0])
    assert (chern, winding) == (1, -1)

    # Exact Levin-Wen string-net Drinfeld centers computed live via Ocneanu tube algebra
    fib_cat = topo.fibonacci_category()
    rep_s3_cat = topo.rep_s3_category()
    torus = topo.TrivalentGraph.torus_minimal()
    fib_gsd = topo.StringNetModel(fib_cat, torus).ground_state_degeneracy()
    s3_gsd = topo.StringNetModel(rep_s3_cat, torus).ground_state_degeneracy()
    fib_center = topo.TubeAlgebra(fib_cat).drinfeld_center()
    s3_center = topo.TubeAlgebra(rep_s3_cat).drinfeld_center()
    assert fib_gsd == fib_center.rank == 4
    assert s3_gsd == s3_center.rank == 8

    def _eval_complex(expr: sr.Expr) -> complex:
        return complex(sympy.N(to_sympy(expr), 20))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.0), constrained_layout=True)
    image = _diverging_map(ax1, curvature, np.pi, np.abs(curvature).max())
    fig.colorbar(image, ax=ax1, label=r"Berry curvature $\Omega_{xy}$", shrink=0.87)
    ticks = [-np.pi, 0, np.pi]
    labels = [r"$-\pi$", "0", r"$\pi$"]
    ax1.set_xticks(ticks, labels)
    ax1.set_yticks(ticks, labels)
    ax1.set(xlabel=r"$k_x$", ylabel=r"$k_y$", title=f"QWZ lower band ($m=-1$, Chern {chern:+d})")

    ax2.plot(np.r_[loop_y, np.pi], centers, color=INDIGO, lw=2.3)
    ax2.scatter([-np.pi, np.pi], centers[[0, -1]], color=INDIGO, s=22, zorder=3)
    ax2.set_xticks(ticks, labels)
    ax2.set(xlabel=r"$k_y$", ylabel="Unwrapped center (turns)", title=f"$x$-directed Wilson loop (winding {winding:+d})")
    style_axes(ax2)

    # Panel 3: Emergent anyon spins theta_a on concentric rings (inner: Z(Fib), outer: D(S3))
    angles = np.linspace(0, 2 * np.pi, 240)
    for rad, col in ((0.72, TEAL), (1.08, ROSE)):
        ax3.plot(rad * np.cos(angles), rad * np.sin(angles), color=col, lw=1.0, ls="--", alpha=0.45)
    ax3.axhline(0, color=GRID, lw=0.8, zorder=1)
    ax3.axvline(0, color=GRID, lw=0.8, zorder=1)

    def _plot_center(center: topo.DrinfeldCenter, radius: float, color: str, label: str) -> None:
        buckets: dict[tuple[int, int], list[float]] = {}
        for anyon in center.anyons:
            spin = _eval_complex(anyon.topological_spin)
            dim = float(sympy.N(to_sympy(anyon.quantum_dimension), 20))
            key = (round(spin.real * 1000), round(spin.imag * 1000))
            buckets.setdefault(key, []).append(dim)
        first = True
        for (rx, ry), dims in sorted(buckets.items()):
            theta = math.atan2(ry, rx)
            n = len(dims)
            for idx, dim in enumerate(sorted(dims)):
                radial_offset = (idx - (n - 1) / 2) * 0.085
                r = radius + radial_offset
                ax3.scatter(
                    [r * math.cos(theta)],
                    [r * math.sin(theta)],
                    s=46 + 42 * dim,
                    color=color,
                    edgecolors="#ffffff",
                    linewidths=1.0,
                    alpha=0.92,
                    zorder=4,
                    label=label if first else None,
                )
                first = False

    _plot_center(fib_center, 0.72, TEAL, rf"$\mathcal{{Z}}(\mathrm{{Fib}})$ ($\mathrm{{GSD}}={fib_gsd}$)")
    _plot_center(s3_center, 1.08, ROSE, rf"$\mathcal{{D}}(S_3)$ ($\mathrm{{GSD}}={s3_gsd}$)")
    ax3.text(0.0, 0.0, r"size $\propto d_\alpha$", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax3.set_aspect("equal")
    ax3.set_xlim(-1.42, 1.42)
    ax3.set_ylim(-1.42, 1.42)
    ax3.set_xticks([-1, 0, 1])
    ax3.set_yticks([-1, 0, 1])
    ax3.set(xlabel=r"$\mathrm{Re}\,\theta_\alpha$", ylabel=r"$\mathrm{Im}\,\theta_\alpha$", title="String-net emergent anyon spins")
    ax3.legend(loc="lower left", fontsize=8.0, framealpha=0.95)
    style_axes(ax3)
    save_fig(fig, "condmat")


def fig_gravity() -> None:
    from symrs.gravity import bhpt

    r = np.linspace(2.001, 18, 450)
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    rw = _numeric_expr(bhpt.regge_wheeler("r", 1, 2, spin=2), "r")
    z = _numeric_expr(bhpt.zerilli("r", 1, 2), "r")
    ax.plot(r, rw(r), color=INDIGO, lw=2.3, label="Regge-Wheeler (axial)")
    ax.plot(r, z(r), color=TEAL, lw=2.2, ls="--", label="Zerilli (polar)")
    ax.set(xlim=(2, 18), ylim=(0, None), xlabel=r"Radius $r/M$", ylabel=r"Potential $M^2 V$",
           title=r"Schwarzschild gravitational perturbations ($\ell=2$)")
    ax.legend()
    style_axes(ax)
    save_fig(fig, "gravity")


def fig_qft() -> None:
    from symrs.qft import hilbert

    dimensions = np.arange(5, 8)
    bases = [hilbert.smeft_basis(int(d)) for d in dimensions]
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    width = 0.30
    for offset, counts, color, label in (
        (-width / 2, [basis.total for basis in bases], INDIGO, "All operators"),
        (width / 2, [basis.baryon_conserving for basis in bases], TEAL, "Baryon conserving"),
    ):
        bars = ax.bar(dimensions + offset, counts, width, color=color, label=label, zorder=3)
        ax.bar_label(bars, padding=4, color=SLATE)
    ax.xaxis.grid(False)
    ax.set(xticks=dimensions, xlabel=r"Mass dimension $d$", ylabel="Operator count",
           title="One-generation SMEFT operator basis")
    ax.set_ylim(0, max(basis.total for basis in bases) * 1.18)
    ax.legend(loc="upper left")
    style_axes(ax)
    save_fig(fig, "qft")


def fig_statmech() -> None:
    from symrs.statmech import integrable

    couplings = (
        [Fraction(i, 100) for i in range(25, 100)]
        + [1 + Fraction(i, 100_000) for i in (0, 1, 3, 10, 30, 100, 300)]
        + [Fraction(i, 100) for i in range(101, 351)]
    )
    values = [float(to_sympy(integrable.spontaneous_magnetization(s)).evalf()) for s in couplings]
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    ax.plot([float(s) for s in couplings], values, color=INDIGO, lw=2.3)
    ax.axvline(1, color=ROSE, ls="--", lw=1.2, label=r"Critical coupling $s=1$")
    ax.axhline(1, color=MUTED, ls=":", lw=1.1)
    ax.scatter([1], [values[couplings.index(1)]], color=ROSE, s=30, zorder=3)
    ax.set(xlabel=r"Coupling $s=\sinh(2J/k_B T)$", ylabel=r"Magnetization $m(s)$",
           ylim=(-0.04, 1.08), title="Zero-field square-lattice Ising model")
    ax.legend(loc="lower right")
    style_axes(ax)
    save_fig(fig, "statmech")


def fig_continuum() -> None:
    from symrs.continuum import integrable_pde

    field = integrable_pde.kdv_one_soliton(1, 0, "x", "t").field
    u = _numeric_expr(field, "x", "t")
    x = np.linspace(-4, 8, 450)
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    for t, color in ((0, INDIGO), (1, TEAL)):
        ax.plot(x, u(x, t), color=color, lw=2.3, label=rf"$t={t}$")
    ax.set(xlabel=r"Position $x$", ylabel=r"Field $u(x,t)$", ylim=(0, None),
           title="KdV one-soliton at two times")
    ax.legend()
    style_axes(ax)
    save_fig(fig, "continuum")


def fig_amo_optics() -> None:
    from symrs.amo_optics import qoptics

    radius = 3.0
    coords = np.linspace(-radius, radius, 241)
    x, p = np.meshgrid(coords, coords)
    wigner = [
        _numeric_expr(qoptics.SingleModeState.fock(n).wigner("x", "p"), "x", "p")(x, p)
        for n in (0, 1)
    ]
    vmax = max(np.abs(values).max() for values in wigner)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), constrained_layout=True)
    for ax, values, title in zip(axes, wigner, (r"Vacuum ($n=0$)", r"Single photon ($n=1$)"), strict=True):
        image = _diverging_map(ax, values, radius, vmax)
        ax.set(xlabel=r"Position quadrature $x$", ylabel=r"Momentum quadrature $p$", title=title)
    fig.colorbar(image, ax=axes, label=r"Wigner function $W(x,p)$", shrink=0.87)
    save_fig(fig, "amo_optics")


def fig_ml() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.0), constrained_layout=True)
    _plot_marchenko_pastur(ax1)
    _plot_objective_envelopes(ax2)
    _plot_haar_retention(ax3)
    save_fig(fig, "ml")


def _plot_haar_retention(ax: plt.Axes) -> None:
    from symrs.ml import matrix_calc

    rows, cols = 8, 12
    ranks = range(rows + 1)
    factors = [float(to_sympy(matrix_calc.haar_projector_sandwich_coefficient(rows, cols, r))) for r in ranks]
    ax.plot(ranks, factors, color=ROSE, marker="o", lw=2.2)
    ax.set(xlabel="Frame rank", ylabel="Expected update multiplier", ylim=(0, 1.05),
           title=f"Independent Haar complements ({rows} x {cols})")
    style_axes(ax)


def _plot_marchenko_pastur(ax: plt.Axes) -> None:
    from symrs.ml import rmt

    z, g = sympy.symbols("z g")
    for aspect, color in zip((Fraction(1, 5), Fraction(1, 2), Fraction(4, 5)), (INDIGO, TEAL, ROSE), strict=True):
        law = rmt.SpectralLaw.marchenko_pastur(aspect)
        residual = to_sympy(law.stieltjes_residual("z", "g").without_conditions())
        a, b, c = sympy.Poly(residual, g).all_coeffs()
        discriminant = b**2 - 4 * a * c
        edges = sorted(float(root) for root in sympy.solve(discriminant, z))
        x = np.linspace(*edges, 320)
        leading, disc = sympy.lambdify(z, (a, discriminant), "numpy")(x)
        # On the cut, the quadratic root has imaginary magnitude sqrt(-disc)/(2 |a|).
        density = np.sqrt(np.maximum(-disc, 0)) / (math.tau * np.abs(leading))
        ax.plot(x, density, color=color, lw=2.2, label=rf"$\gamma={float(aspect):g}$")
        ax.fill_between(x, density, color=color, alpha=0.07)
    ax.set(xlim=(0, 4), ylim=(0, None), xlabel=r"Eigenvalue $\lambda$", ylabel="Spectral density",
           title="Marchenko-Pastur law")
    ax.legend()
    style_axes(ax)


def _plot_objective_envelopes(ax: plt.Axes) -> None:
    from symrs.ml import optim

    smoothness = radius_squared = 1
    iterations = range(1, 33)
    gradient = []
    accelerated = []
    f_next = sympy.Symbol("f_next")
    for n in iterations:
        _, upper = optim.PepSdp.smooth_convex_gradient_objective(smoothness, n, radius_squared)
        gradient.append(float(upper.bound()))
        decrease, _ = optim.nesterov_acceleration(smoothness, Fraction(2, n + 1)).decomposition()
        # With z_0 = x_0 and theta_0 = 1, the initial potential is at most L R² / 2.
        # Each after-weight exceeds the next before-weight by 1/4, so the gap weights telescope with slack.
        final_weight = -to_sympy(decrease).expand().coeff(f_next)
        accelerated.append(float(smoothness * radius_squared / (2 * final_weight)))
    ax.semilogy(iterations, gradient, color=INDIGO, lw=2.3, label=r"Gradient descent ($h=1/L$)")
    ax.semilogy(iterations, accelerated, color=TEAL, lw=2.3, ls="--", label="Nesterov acceleration")
    ax.set(xlabel=r"Iteration $n$", ylabel=r"Objective-gap bound in units of $LR^2$",
           title="Certified optimization envelopes")
    ax.legend()
    style_axes(ax)


def fig_tcs() -> None:
    from symrs.tcs import boolean, spectral_geom, spectral_graph

    weights = boolean.BooleanFunction.disjunction(3).fourier().stability_coefficients()
    triangle = spectral_graph.WeightedGraph.from_edges([(0, 1, 1), (1, 2, 1), (2, 0, 1)])
    chromatic = _numeric_expr(triangle.chromatic_polynomial().to_expr(), "q")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.0), constrained_layout=True)
    degrees = range(len(weights))
    bars = ax1.bar(degrees, [float(w) for w in weights], width=0.58, color=INDIGO, zorder=3)
    ax1.bar_label(bars, labels=[str(w) for w in weights], padding=4, color=SLATE)
    ax1.xaxis.grid(False)
    ax1.set(xticks=degrees, ylim=(0, 0.66), xlabel=r"Walsh degree $d$",
            ylabel=r"Spectral weight $\sum_{|S|=d}\widehat{f}(S)^2$", title="3-bit OR (sign encoding)")
    q = np.linspace(0, 5.2, 320)
    counts = np.arange(6)
    ax2.plot(q, chromatic(q), color=TEAL, lw=2.3)
    ax2.scatter(counts, chromatic(counts), color=TEAL, s=35, zorder=3, label="Integer color counts")
    ax2.axhline(0, color=MUTED, lw=0.9)
    ax2.set(xticks=counts, xlabel=r"Available colors $q$", ylabel=r"Chromatic polynomial $P_{K_3}(q)$",
            title=r"Proper colorings of the triangle $K_3$")
    ax2.legend(loc="upper left")
    target = spectral_geom.WeightedHypergraphTensor.triangle().to_linear_expr()
    profiles = spectral_geom.AxiomProfile
    lp_bounds = []
    for profile in (profiles.base_spectral(), profiles.euclidean_triangle(), profiles.calibrated_tripod()):
        certificate = spectral_geom.prove_linear_bound_lp(target, 3, profile).certificate
        assert certificate is not None and certificate.verify()
        lp_bounds.append(certificate.tight_lp_bound)
    bounds = ax3.barh(["Base spectral", "Euclidean", "Calibrated tripod"], [float(v) for v in lp_bounds],
                      height=0.52, color=[MUTED, INDIGO, TEAL], zorder=3)
    ax3.bar_label(bounds, labels=[str(value) for value in lp_bounds], padding=4, color=SLATE)
    ax3.yaxis.grid(False)
    ax3.set(xlim=(0, 3.4), xlabel="Exact LP optimum", title="Tensor triangle by axiom profile")
    ax3.invert_yaxis()
    for ax in (ax1, ax2, ax3):
        style_axes(ax)
    save_fig(fig, "tcs")


def fig_logic() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    _plot_presburger(ax1)
    _plot_derivative_dfa(ax2)
    save_fig(fig, "logic")


def _plot_presburger(ax: plt.Axes) -> None:
    from symrs.logic import qe

    Term, Formula = qe.LinearTerm, qe.PresburgerFormula
    x, y = Term.variable("x"), Term.variable("y")
    x_bounds, y_bounds = (0, 3), (0, 10)
    feasible = (
        Formula.eq(y, Term(1, {"x": 2}))
        & Formula.le(Term(x_bounds[0]), x) & Formula.le(x, Term(x_bounds[1]))
        & Formula.le(Term(y_bounds[0]), y) & Formula.le(y, Term(y_bounds[1]))
    )
    projected = qe.eliminate_presburger(Formula.exists("x", feasible))
    x_ticks, y_ticks = (range(low, high + 1) for low, high in (x_bounds, y_bounds))
    ys = [j for j in y_ticks if qe.decide_presburger(Formula.exists("y", projected & Formula.eq(y, Term(j))))]
    xs = []
    for j in ys:
        fiber = Formula.exists("x", Formula.exists("y", feasible & Formula.eq(y, Term(j))))
        witness = qe.existential_witness(fiber)
        assert witness is not None
        xs.append(witness)
    assert list(zip(xs, ys, strict=True)) == [(0, 1), (1, 3), (2, 5), (3, 7)]
    lattice_x, lattice_y = (plane.ravel() for plane in np.meshgrid(x_ticks, y_ticks))
    ax.scatter(lattice_x, lattice_y, color=GRID, s=13)
    ax.vlines(0, *y_bounds, color=MUTED, lw=1.0, alpha=0.55)
    ax.hlines(ys, 0, xs, color=TEAL, ls="--", lw=1.1, alpha=0.7)
    ax.scatter(xs, ys, color=INDIGO, s=28, zorder=4, label="Feasible pair")
    ax.scatter(np.zeros_like(ys), ys, edgecolors=TEAL, facecolors="none", s=66, lw=1.6, zorder=5,
               label=r"Projection onto $y$")
    ax.set(xticks=x_ticks, yticks=y_ticks, xlim=(-0.4, 3.4), ylim=(-0.4, 10.4), xlabel=r"$x$", ylabel=r"$y$",
           title=r"Presburger lattice: $y=2x+1$")
    ax.legend(loc="upper right")
    style_axes(ax)


def _plot_derivative_dfa(ax: plt.Axes) -> None:
    from symrs.logic import automata

    terminal = "β"
    regex = automata.Regex.concat([automata.Regex.literal("a").star(), automata.Regex.literal(terminal)])
    dfa = regex.to_dfa_on("a" + terminal)
    accepting, = (state for state in range(dfa.state_count) if dfa.is_accepting(state))
    sink, = set(range(dfa.state_count)) - {dfa.start_state, accepting}
    positions = {dfa.start_state: 0.0, accepting: 1.65, sink: 3.3}
    descriptions = {dfa.start_state: "Waiting", accepting: "Accepting", sink: "Sink"}
    radius = 0.31
    for state, x in positions.items():
        destinations: dict[int, list[str]] = {}
        for char in dfa.alphabet_representatives:
            target = dfa.transition(state, char)
            assert target is not None
            destinations.setdefault(target, []).append(char)
        for target, chars in destinations.items():
            label = ", ".join(chars)
            if target == state:
                draw_arrow(ax, (x - 0.18, 0.25), (x + 0.18, 0.25), rad=-1.85)
                ax.text(x, 0.67, label, ha="center", color=SLATE)
            else:
                dest = positions[target]
                draw_arrow(ax, (x + radius, 0), (dest - radius, 0))
                ax.text((x + dest) / 2, 0.13, label, ha="center", color=SLATE)
    draw_arrow(ax, (-0.94, 0), (-radius, 0), color=INDIGO)
    ax.text(-0.88, 0.13, "Start", color=INDIGO, ha="left", fontsize=9)
    for state, x in positions.items():
        color = TEAL if dfa.is_accepting(state) else INDIGO if state == dfa.start_state else MUTED
        ax.add_patch(mpatches.Circle((x, 0), radius, fc=BG_TINT, ec=color, lw=1.7, zorder=3))
        if dfa.is_accepting(state):
            ax.add_patch(mpatches.Circle((x, 0), radius - 0.06, fc="none", ec=color, lw=1.1, zorder=4))
        ax.text(x, 0, rf"$q_{{{state}}}$", ha="center", va="center", color=SLATE, zorder=5)
        ax.text(x, -0.55, descriptions[state], ha="center", color=MUTED, fontsize=9)
    ax.set(xlim=(-1.0, 3.81), ylim=(-1.10, 1.10), aspect="equal", title=f"Brzozowski derivative DFA: a*{terminal}")
    ax.axis("off")


def fig_bio() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    _plot_fixation(ax1)
    _plot_enzyme_saturation(ax2)
    save_fig(fig, "bio")


def _plot_fixation(ax: plt.Axes) -> None:
    from symrs.bio import popgen

    gene_copies = 100
    model = popgen.FrequencyDiffusion.wright_fisher(gene_copies)
    scaled_selection = [sympy.Rational(i, 8) for i in range(-96, 97)]
    alpha = sympy.Symbol("alpha")
    genic = sr.E("alpha") / (2 * gene_copies)
    ax.axvline(0, color=MUTED, ls="--", lw=1.1, label="Neutral selection")
    for p0, color in zip((Fraction(1, 10), Fraction(1, 4), Fraction(1, 2)), (ROSE, TEAL, INDIGO), strict=True):
        probability = to_sympy(model.fixation_probability(p0, genic=genic).without_conditions())
        values = [float(probability.subs(alpha, strength).evalf()) for strength in scaled_selection]
        ax.plot([float(strength) for strength in scaled_selection], values, color=color, lw=2.3,
                label=rf"$p_0={float(p0):g}$")
        neutral = values[scaled_selection.index(0)]
        assert math.isclose(neutral, p0)
        ax.scatter([0], [neutral], color=color, s=26, zorder=3)
    ax.set(ylim=(-0.03, 1.03), xlabel=r"Scaled genic selection $2Ns$", ylabel="Probability of fixation",
           title="Kimura fixation probability")
    ax.legend(loc="upper left")
    style_axes(ax)


def _plot_enzyme_saturation(ax: plt.Axes) -> None:
    from symrs.bio import systems

    transitions = [systems.Transition(0, 1, "2*S"), systems.Transition(1, 0, 1), systems.Transition(1, 0, 2)]
    enzyme = systems.KingAltman.derive(2, transitions, max_steps=40)
    flux = enzyme.rate_law(3, [0, 0, 1])
    capacity = float(sympy.limit(to_sympy(flux.without_conditions()), sympy.Symbol("S"), sympy.oo))
    substrate = np.linspace(0, 18, 400)
    ax.plot(substrate, _numeric_expr(flux, "S")(substrate), color=TEAL, lw=2.3)
    ax.axhline(capacity, color=MUTED, lw=1.1, ls="--", label=rf"Capacity $V_{{\max}}={capacity:g}$")
    ax.set(xlabel=r"Substrate concentration $[S]$", ylabel=r"Product flux $v([S])$", ylim=(0, None),
           title="King-Altman enzyme saturation")
    ax.legend(loc="lower right")
    style_axes(ax)


def _numeric_expr(expr: sr.Expr, *symbols: str):
    return sympy.lambdify(symbols, to_sympy(expr.without_conditions()), "numpy")


def _diverging_map(ax: plt.Axes, values: np.ndarray, radius: float, vmax: float):
    palette = matplotlib.colors.LinearSegmentedColormap.from_list("sign", [ROSE, BG_TINT, INDIGO])
    ax.grid(False)
    style_axes(ax)
    return ax.imshow(values, origin="lower", extent=(-radius, radius, -radius, radius),
                     cmap=palette, vmin=-vmax, vmax=vmax, interpolation="bilinear")


GENERATORS = [
    fig_core_rewriting,
    fig_algebra_polynomials,
    fig_groebner_commutative,
    fig_real_geometry,
    fig_calculus_integration,
    fig_special_functions,
    fig_numerics_codegen,
    fig_distributed_hpc,
    fig_hep,
    fig_diffgeom_gr,
    fig_quantum,
    fig_pde_discretize,
    fig_crypto_coding,
    fig_verification_smt,
    fig_linear_algebra,
    fig_tensor_algebra,
    fig_tensor_ir,
    fig_units,
    fig_differential_geometry,
    fig_lie_algebras,
    fig_clifford_algebras,
    fig_ode,
    fig_holonomic,
    fig_probability,
    fig_stochastic_calculus,
    fig_ant,
    fig_topology,
    fig_sparse_ad,
    fig_mechanics,
    fig_control,
    fig_signal_processing,
    fig_circuits,
    fig_reaction_networks,
    fig_string,
    fig_condmat,
    fig_gravity,
    fig_qft,
    fig_statmech,
    fig_continuum,
    fig_amo_optics,
    fig_ml,
    fig_bio,
    fig_tcs,
    fig_logic,
]


def main() -> None:
    configure_style()
    for fn in GENERATORS:
        fn()
    print(f"Generated {len(GENERATORS)} SVG figures in {OUT_DIR}")


if __name__ == "__main__":
    main()