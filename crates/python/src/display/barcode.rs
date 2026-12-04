//! Persistence barcode SVG renderer.

use std::fmt::Write;

use super::svg::{canvas, finish, label};

const DIM_COLORS: [&str; 4] = ["#4338ca", "#0d9488", "#d97706", "#e11d48"];

/// Render a persistence barcode `(dimension, birth, death)` into standalone SVG.
pub(crate) fn barcode_svg(title: &str, bars: &[(usize, f64, Option<f64>)]) -> String {
    let width = 460.0;
    let left = 54.0;
    let right = width - 28.0;
    let row_h = 18.0;
    let top = 28.0;
    let height = (top + (bars.len().max(1) as f64) * row_h + 34.0).max(96.0);
    let mut out = canvas(title, width, height);
    label(&mut out, width / 2.0, 18.0, title, "middle");
    if bars.is_empty() {
        label(
            &mut out,
            width / 2.0,
            height / 2.0,
            "empty barcode",
            "middle",
        );
        return finish(out);
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &(_, birth, death) in bars {
        if birth.is_finite() {
            min_v = min_v.min(birth);
            max_v = max_v.max(birth);
        }
        if let Some(d) = death
            && d.is_finite()
        {
            min_v = min_v.min(d);
            max_v = max_v.max(d);
        }
    }
    if !min_v.is_finite() {
        min_v = 0.0;
        max_v = 1.0;
    }
    let span = (max_v - min_v).abs().max(1.0);
    let x_min = min_v;
    let x_max = max_v + 0.12 * span;
    let map_x = |v: f64| left + ((v - x_min) / (x_max - x_min)) * (right - left);
    let axis_y = top + (bars.len() as f64) * row_h + 6.0;
    let _ = write!(
        out,
        r##"<line x1="{left:.2}" y1="{axis_y:.2}" x2="{right:.2}" y2="{axis_y:.2}" stroke="#94a3b8"/>"##
    );
    label(
        &mut out,
        left,
        axis_y + 16.0,
        &format!("{x_min:.2}"),
        "start",
    );
    label(
        &mut out,
        right,
        axis_y + 16.0,
        &format!("{max_v:.2}"),
        "end",
    );
    for (idx, &(dim, birth, death)) in bars.iter().enumerate() {
        let y = top + (idx as f64 + 0.5) * row_h;
        let color = DIM_COLORS[dim % DIM_COLORS.len()];
        let x1 = map_x(if birth.is_finite() { birth } else { x_min });
        let (x2, essential) = match death {
            Some(d) if d.is_finite() => (map_x(d).max(x1 + 2.0), false),
            _ => (right, true),
        };
        label(&mut out, left - 8.0, y + 4.0, &format!("H{dim}"), "end");
        let _ = write!(
            out,
            r##"<line x1="{x1:.2}" y1="{y:.2}" x2="{x2:.2}" y2="{y:.2}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>"##
        );
        if essential {
            let _ = write!(
                out,
                r##"<polygon points="{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}" fill="{color}"/>"##,
                x2 + 5.0,
                y,
                x2 - 2.0,
                y - 4.0,
                x2 - 2.0,
                y + 4.0
            );
        }
    }
    finish(out)
}
