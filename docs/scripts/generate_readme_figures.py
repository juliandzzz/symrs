"""Generate GitHub light/dark benchmark SVG figures for the top-level README.md.

Run from the repository root:

    .venv/bin/python docs/scripts/generate_readme_figures.py

Benchmark timings mirror docs/BENCHMARKS.md (scripts/bench_sympy_vs_symrs.py,
5 release runs, Python 3.12, SymPy 1.14).
"""

from __future__ import annotations

import html
import math
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "readme"


# Verified timings from docs/BENCHMARKS.md (scripts/bench_sympy_vs_symrs.py)
BENCHMARKS: list[tuple[str, str, float, str]] = [
    ("Batch diff (96 exprs)", "batch", 943.37, "206 ms → 219 µs"),
    ("Batch integrate (64, core)", "batch", 726.82, "1.82 s → 2.50 ms"),
    ("Symbolic Matrix.rref (4x)", "single", 200.59, "28.8 ms → 143 µs"),
    ("Expansion (x+y+z+1)^9", "single", 171.50, "17.4 ms → 102 µs"),
    ("Polynomial GCD (Zp64)", "single", 146.84, "6.47 ms → 44.1 µs"),
    ("Taylor series (order 20)", "single", 118.48, "100 ms → 845 µs"),
    ("Compiled batch (20k pts)", "batch", 45.52, "36.6 ms → 804 µs"),
    ("Multivariate factor (3-var)", "single", 31.38, "10.0 ms → 320 µs"),
    ("Symbolic Matrix.inverse (4x)", "single", 19.95, "3.59 ms → 180 µs"),
    ("Scalar eval_f64 loop (2k pts)", "caveat", 0.69, "318 µs → 461 µs (FFI)"),
]


THEMES = {
    "light": {
        "bg": "#ffffff",
        "card": "#f8fafc",
        "border": "#e2e8f0",
        "title": "#0f172a",
        "subtitle": "#475569",
        "label": "#1e293b",
        "muted": "#64748b",
        "grid": "#e2e8f0",
        "ref_line": "#334155",
        "single": "#4338ca",
        "batch": "#0d9488",
        "caveat": "#e11d48",
        "badge_single_bg": "#eef2ff",
        "badge_single_fg": "#3730a3",
        "badge_batch_bg": "#f0fdfa",
        "badge_batch_fg": "#115e59",
        "badge_caveat_bg": "#fff1f2",
        "badge_caveat_fg": "#be123c",
    },
    "dark": {
        "bg": "#0d1117",
        "card": "#161b22",
        "border": "#30363d",
        "title": "#f0f6fc",
        "subtitle": "#8b949e",
        "label": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#21262d",
        "ref_line": "#8b949e",
        "single": "#818cf8",
        "batch": "#2dd4bf",
        "caveat": "#fb7185",
        "badge_single_bg": "#1e1b4b",
        "badge_single_fg": "#c7d2fe",
        "badge_batch_bg": "#042f2e",
        "badge_batch_fg": "#99f6e4",
        "badge_caveat_bg": "#4c0519",
        "badge_caveat_fg": "#fecdd3",
    },
}

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def build_benchmarks_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    width = 960
    plot_top = 100
    row_h = 34
    height = plot_top + len(BENCHMARKS) * row_h + 74
    plot_left = 250
    plot_right = 710
    timing_x = 768
    bar_h = 20
    min_exp, max_exp = -0.45, 3.0  # ~0.35x to 1000x

    def x_of(val: float) -> float:
        frac = (math.log10(val) - min_exp) / (max_exp - min_exp)
        return plot_left + frac * (plot_right - plot_left)

    x_one = x_of(1.0)
    ticks = [0.5, 1, 10, 100, 1000]
    plot_bottom = plot_top + len(BENCHMARKS) * row_h + 6

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="bench-title bench-desc">',
        "  <title id=\"bench-title\">SymRS vs SymPy Speedup Benchmarks</title>",
        "  <desc id=\"bench-desc\">Log-scale comparison of SymPy divided by SymRS median wall-clock times across single-expression, Rayon batch, and per-point Python FFI loop workloads.</desc>",
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="{t["bg"]}" stroke="{t["border"]}"/>',
        f'  <text x="28" y="38" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="{t["title"]}">SymRS vs. SymPy — Median Wall-Clock Speedup (log scale)</text>',
        f'  <text x="28" y="60" font-family="{FONT_SANS}" font-size="12.5" fill="{t["subtitle"]}">Higher is faster for symrs · 5 release runs, Python 3.12, SymPy 1.14 · scripts/bench_sympy_vs_symrs.py</text>',
    ]

    legend = [
        (610, "Rayon batch", t["batch"], t["badge_batch_bg"], t["badge_batch_fg"], 104),
        (722, "Single expr", t["single"], t["badge_single_bg"], t["badge_single_fg"], 98),
        (828, "FFI caveat", t["caveat"], t["badge_caveat_bg"], t["badge_caveat_fg"], 104),
    ]
    for lx, ltext, dot, bg_c, fg_c, lw in legend:
        lines.append(f'  <rect x="{lx}" y="22" width="{lw}" height="24" rx="12" fill="{bg_c}"/>')
        lines.append(f'  <circle cx="{lx + 14}" cy="34" r="4.5" fill="{dot}"/>')
        lines.append(f'  <text x="{lx + 25}" y="38.5" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{fg_c}">{esc(ltext)}</text>')

    lines.append(f'  <text x="{x_one:.1f}" y="{plot_top - 14}" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" font-weight="600" fill="{t["label"]}">SymPy (1\u00d7)</text>')
    lines.append(f'  <text x="{timing_x}" y="{plot_top - 14}" font-family="{FONT_SANS}" font-size="11" font-weight="600" fill="{t["muted"]}">SymPy → symrs</text>')

    # Grid lines & bottom axis ticks (clear spacing between 0.5x and 1x)
    for tick in ticks:
        tx = x_of(tick)
        is_one = tick == 1
        stroke = t["ref_line"] if is_one else t["grid"]
        sw = "1.5" if is_one else "1"
        dash = "" if is_one else ' stroke-dasharray="3 3"'
        lines.append(f'  <line x1="{tx:.1f}" y1="{plot_top - 6}" x2="{tx:.1f}" y2="{plot_bottom}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        lbl = f"{tick}\u00d7"
        weight = "700" if is_one else "500"
        color = t["label"] if is_one else t["muted"]
        anchor = "end" if tick == 0.5 else "middle"
        tx_lbl = tx - 2 if tick == 0.5 else tx
        lines.append(f'  <text x="{tx_lbl:.1f}" y="{plot_bottom + 18}" text-anchor="{anchor}" font-family="{FONT_MONO}" font-size="11" font-weight="{weight}" fill="{color}">{lbl}</text>')

    sep_y = plot_top + (len(BENCHMARKS) - 1) * row_h - 1
    lines.append(f'  <line x1="28" y1="{sep_y}" x2="{width - 28}" y2="{sep_y}" stroke="{t["border"]}" stroke-width="1" stroke-dasharray="4 4"/>')

    for idx, (name, kind, speedup, timing) in enumerate(BENCHMARKS):
        cy = plot_top + idx * row_h + row_h / 2
        by = cy - bar_h / 2
        color = t[kind]
        x_val = x_of(speedup)
        if idx % 2 == 0:
            lines.append(f'  <rect x="24" y="{cy - row_h / 2 + 1:.1f}" width="{width - 48}" height="{row_h - 2}" rx="5" fill="{t["card"]}" opacity="0.65"/>')
        lines.append(f'  <text x="{plot_left - 14}" y="{cy + 4:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="12.5" font-weight="500" fill="{t["label"]}">{esc(name)}</text>')
        if speedup >= 1.0:
            bx = x_one
            bw = max(4.0, x_val - x_one)
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{color}"/>')
            sp_str = f"~{round(speedup)}\u00d7"
            lines.append(f'  <text x="{bx + bw + 8:.1f}" y="{cy + 4:.1f}" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{color}">{sp_str}</text>')
        else:
            bx = x_val
            bw = max(4.0, x_one - x_val)
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{color}"/>')
            lines.append(f'  <text x="{x_one + 10:.1f}" y="{cy + 4:.1f}" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{color}">{speedup:.2f}\u00d7 (slower)</text>')
        lines.append(f'  <text x="{timing_x}" y="{cy + 4:.1f}" font-family="{FONT_MONO}" font-size="11" fill="{t["muted"]}">{esc(timing)}</text>')

    lines.append(f'  <text x="28" y="{height - 16}" font-family="{FONT_SANS}" font-size="11" fill="{t["muted"]}">Use eval_batch / NativeEvaluator for numeric sweeps; per-point Python dict loops (eval_f64) pay PyO3 FFI overhead.</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        (OUT_DIR / f"benchmarks-{theme}.svg").write_text(build_benchmarks_svg(theme), encoding="utf-8")
    print("Generated 2 benchmark SVGs in", OUT_DIR)


if __name__ == "__main__":
    main()
