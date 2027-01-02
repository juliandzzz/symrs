//! Standalone, deterministic scientific diagrams in notebook-friendly SVG.

use super::html::escape;
use std::collections::BTreeMap;
use std::fmt::Write;

pub(crate) enum Arrow {
    Directed,
    Bidirected,
    Undirected,
}
pub(crate) type Edge = (usize, usize, String, Arrow);

pub(crate) fn directed_graph_svg(
    title: &str,
    nodes: &[String],
    edges: &[Edge],
    accepting: &[usize],
) -> String {
    circular_graph(title, nodes, edges, accepting, &[])
}

/// Nodes are in preorder, each with its parent index (or `None` for the root).
pub(crate) fn tree_svg(title: &str, nodes: &[(String, Option<usize>)]) -> String {
    let mut children = vec![Vec::new(); nodes.len()];
    let mut depth = vec![0; nodes.len()];
    for (i, (_, parent)) in nodes.iter().enumerate() {
        if let Some(p) = parent {
            children[*p].push(i);
            depth[i] = depth[*p] + 1;
        }
    }
    let mut positions = vec![Point(0., 0.); nodes.len()];
    let mut leaves = 0;
    let spacing = (nodes
        .iter()
        .map(|(label, _)| label.chars().count())
        .max()
        .unwrap_or(0) as f64
        * 8.
        + 24.)
        .max(80.);
    for (i, descendants) in children.iter().enumerate().rev() {
        let y = if let (Some(first), Some(last)) = (descendants.first(), descendants.last()) {
            (positions[*first].1 + positions[*last].1) / 2.
        } else {
            leaves += 1;
            leaves as f64 * 36.
        };
        positions[i] = Point(20. + spacing * depth[i] as f64, y);
    }
    let mut out = canvas(
        title,
        40. + spacing * (1 + depth.into_iter().max().unwrap_or(0)) as f64,
        30. + leaves as f64 * 36.,
    );
    for point in &mut positions {
        point.1 = (leaves + 1) as f64 * 36. - point.1;
    }
    for (i, (_, parent)) in nodes.iter().enumerate() {
        if let Some(p) = parent {
            let Point(x, y) = positions[*p];
            let Point(u, v) = positions[i];
            write!(
                out,
                r##"<path d="M{x} {y} V{v} H{u}" stroke="#0d9488" fill="none"/>"##
            )
            .unwrap();
        }
    }
    for ((name, _), &Point(x, y)) in nodes.iter().zip(&positions) {
        dot(&mut out, x, y, 4., "#0d9488");
        label(&mut out, x + 8., y - 6., name, "start");
    }
    finish(out)
}

/// A gate is `(target wire, optional control wire, label)` in circuit order.
pub(crate) fn quantum_circuit_svg(
    title: &str,
    wires: usize,
    gates: &[(usize, Option<usize>, String)],
) -> String {
    let widths: Vec<_> = gates
        .iter()
        .map(|(_, _, s)| (s.chars().count() as f64 * 8. + 18.).max(36.))
        .collect();
    let width = 90. + widths.iter().map(|w| w + 16.).sum::<f64>();
    let mut out = canvas(title, width, wires as f64 * 44. + 24.);
    let y = |i: usize| 30. + i as f64 * 44.;
    for i in 0..wires {
        line(&mut out, Point(40., y(i)), Point(width - 12., y(i)));
        label(&mut out, 20., y(i) + 4., &format!("q{i}"), "middle");
    }
    let mut left = 52.;
    for ((wire, control, name), w) in gates.iter().zip(widths) {
        let x = left + w / 2.;
        let top = y(*wire) - 13.;
        if let Some(c) = control {
            line(&mut out, Point(x, y(*c)), Point(x, y(*wire)));
            dot(&mut out, x, y(*c), 5., "#4338ca");
        }
        write!(out,r##"<rect x="{left}" y="{top}" width="{w}" height="26" rx="4" stroke="#4338ca" fill="#eef2ff"/>"##).unwrap();
        label(&mut out, x, y(*wire) + 4., name, "middle");
        left += w + 16.;
    }
    finish(out)
}

pub(crate) enum Spider {
    Z,
    X,
    Boundary,
}

pub(crate) fn zx_diagram_svg(title: &str, nodes: &[(String, Spider)], edges: &[Edge]) -> String {
    let labels: Vec<_> = nodes.iter().map(|(s, _)| s.clone()).collect();
    let colors: Vec<_> = nodes
        .iter()
        .map(|(_, s)| match s {
            Spider::Z => "#99f6b8",
            Spider::X => "#fda4af",
            Spider::Boundary => "#e2e8f0",
        })
        .collect();
    circular_graph(title, &labels, edges, &[], &colors)
}

pub(crate) fn sparsity_pattern_svg(
    title: &str,
    rows: usize,
    cols: usize,
    entries: impl IntoIterator<Item = (usize, usize)>,
) -> String {
    const MAX_BINS: usize = 64;
    let row_step = rows.div_ceil(MAX_BINS).max(1);
    let col_step = cols.div_ceil(MAX_BINS).max(1);
    let ny = rows.div_ceil(row_step);
    let nx = cols.div_ceil(col_step);
    let mut counts = vec![0usize; nx * ny];
    for (r, c) in entries {
        counts[(r / row_step) * nx + c / col_step] += 1;
    }
    let cell = (280. / nx.max(ny).max(1) as f64).min(22.);
    let (w, h) = (cell * nx as f64, cell * ny as f64);
    let grouped = row_step > 1 || col_step > 1;
    let caption = if grouped {
        format!("{rows} × {cols} · bins up to {row_step} × {col_step}")
    } else {
        format!("{rows} × {cols}")
    };
    let mut out = canvas(
        title,
        (w + 28.).max(28. + 8. * caption.chars().count() as f64),
        h + 48.,
    );
    write!(
        out,
        r##"<rect x="12" y="12" width="{w}" height="{h}" stroke="#334155" fill="#f1f5f9"/>"##
    )
    .unwrap();
    for (index, n) in counts
        .into_iter()
        .enumerate()
        .filter(|(_, count)| *count != 0)
    {
        let (r, c) = (index / nx, index % nx);
        let (x, y) = (12. + cell * c as f64, 12. + cell * r as f64);
        let description = if grouped {
            let (r0, c0) = (r * row_step, c * col_step);
            let (r1, c1) = (
                r0.saturating_add(row_step).min(rows) - 1,
                c0.saturating_add(col_step).min(cols) - 1,
            );
            format!("rows {r0}–{r1}, columns {c0}–{c1}: {n} stored")
        } else {
            format!("({r}, {c})")
        };
        write!(out,r##"<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="#4338ca"><title>{description}</title></rect>"##).unwrap();
    }
    label(&mut out, 12., h + 32., &caption, "start");
    finish(out)
}

/// Draw normalized points and their hull, preserving exact data in point tooltips.
pub(crate) fn convex_hull_svg(
    title: &str,
    points: &[(f64, f64, String, String)],
    hull: &[(f64, f64)],
) -> String {
    let mut out = canvas(title, 344., 344.);
    hull_outline(&mut out, hull);
    for (x, y, name, exact) in points {
        let Point(px, py) = hull_screen_point(*x, *y);
        write!(out, "<g><title>{}</title>", escape(exact)).unwrap();
        dot(&mut out, px, py, 5., "#4338ca");
        label(&mut out, px, py - 11., name, "middle");
        out.push_str("</g>");
    }
    finish(out)
}

/// Render a persistence barcode `(dimension, birth, death)` into standalone SVG.
pub(crate) fn barcode_svg(title: &str, bars: &[(usize, f64, Option<f64>)]) -> String {
    const DIM_COLORS: [&str; 4] = ["#4338ca", "#0d9488", "#d97706", "#e11d48"];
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

#[derive(Clone, Copy)]
struct Point(f64, f64);

fn circular_graph(
    title: &str,
    nodes: &[String],
    edges: &[Edge],
    accepting: &[usize],
    colors: &[&str],
) -> String {
    let node_r = (nodes
        .iter()
        .map(|s| s.chars().take(20).count())
        .max()
        .unwrap_or(0) as f64
        * 3.8
        + 6.)
        .max(18.);
    let radius = if nodes.len() < 2 {
        0.
    } else {
        (node_r + 36.) / (std::f64::consts::PI / nodes.len() as f64).sin()
    };
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for edge in edges {
        groups
            .entry((edge.0.min(edge.1), edge.0.max(edge.1)))
            .or_default()
            .push(edge);
    }
    let lanes = groups.values().map(Vec::len).max().unwrap_or(0);
    let padding = 70. + node_r + lanes as f64 * 18.;
    let center = radius + padding;
    let mut out = canvas(title, 2. * center, 2. * center);
    // Two-state automata read left to right, with opposing arcs stacked vertically.
    let phase = if nodes.len() == 2 {
        std::f64::consts::PI
    } else {
        -std::f64::consts::FRAC_PI_2
    };
    let points: Vec<_> = (0..nodes.len())
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / nodes.len() as f64 + phase;
            Point(center + radius * a.cos(), center + radius * a.sin())
        })
        .collect();
    for group in groups.values() {
        for (i, &&(from, to, ref name, ref arrow)) in group.iter().enumerate() {
            if from == to {
                loop_edge(&mut out, points[from], node_r, i, name, arrow);
            } else {
                let offset = 36.
                    * (i as f64 - (group.len() as f64 - 1.) / 2.)
                    * if from < to { 1. } else { -1. };
                curved_edge(
                    &mut out,
                    points[from],
                    points[to],
                    node_r,
                    offset,
                    name,
                    arrow,
                );
            }
        }
    }
    let mut is_accepting = vec![false; nodes.len()];
    for &id in accepting {
        is_accepting[id] = true;
    }
    for (i, (name, &Point(x, y))) in nodes.iter().zip(&points).enumerate() {
        let color = colors.get(i).unwrap_or(&"#e0e7ff");
        dot(&mut out, x, y, node_r, color);
        if is_accepting[i] {
            dot(&mut out, x, y, node_r - 4., color);
        }
        let mut short: String = name.chars().take(20).collect();
        if short.len() < name.len() {
            short.pop();
            short.push('…');
        }
        write!(out, "<g><title>{}</title>", escape(name)).unwrap();
        label(&mut out, x, y + 4., &short, "middle");
        out.push_str("</g>");
    }
    finish(out)
}

fn curved_edge(
    out: &mut String,
    a: Point,
    b: Point,
    r: f64,
    offset: f64,
    name: &str,
    arrow: &Arrow,
) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let d = dx.hypot(dy);
    let mid = Point((a.0 + b.0) / 2., (a.1 + b.1) / 2.);
    let c = Point(mid.0 - dy / d * offset, mid.1 + dx / d * offset);
    let start = towards(a, c, r);
    let end = towards(b, c, r);
    write!(
        out,
        r##"<path d="M{:.2} {:.2} Q{:.2} {:.2} {:.2} {:.2}" fill="none" stroke="#334155"/>"##,
        start.0, start.1, c.0, c.1, end.0, end.1
    )
    .unwrap();
    arrowheads(out, start, end, c, c, arrow);
    label(
        out,
        (start.0 + 2. * c.0 + end.0) / 4.,
        (start.1 + 2. * c.1 + end.1) / 4. - 5.,
        name,
        "middle",
    );
}

fn loop_edge(out: &mut String, Point(x, y): Point, r: f64, lane: usize, name: &str, arrow: &Arrow) {
    let k = std::f64::consts::FRAC_1_SQRT_2 * r;
    let h = r + 40. + 22. * lane as f64;
    let w = r + 28. + 10. * lane as f64;
    let a = Point(x - k, y - k);
    let b = Point(x + k, y - k);
    write!(out,r##"<path d="M{:.2} {:.2} C{:.2} {:.2} {:.2} {:.2} {:.2} {:.2}" fill="none" stroke="#334155"/>"##,a.0,a.1,x-w,y-h,x+w,y-h,b.0,b.1).unwrap();
    arrowheads(out, a, b, Point(x - w, y - h), Point(x + w, y - h), arrow);
    label(out, x, y - (k + 3. * h) / 4. - 3., name, "middle");
}

fn arrowheads(out: &mut String, a: Point, b: Point, c: Point, d: Point, kind: &Arrow) {
    if matches!(kind, Arrow::Directed | Arrow::Bidirected) {
        arrowhead(out, b, d);
    }
    if matches!(kind, Arrow::Bidirected) {
        arrowhead(out, a, c);
    }
}

fn arrowhead(out: &mut String, tip: Point, control: Point) {
    let base = towards(tip, control, 9.);
    let (dx, dy) = ((base.0 - tip.0) * 0.43, (base.1 - tip.1) * 0.43);
    write!(
        out,
        r##"<polygon points="{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}" fill="#334155"/>"##,
        tip.0,
        tip.1,
        base.0 - dy,
        base.1 + dx,
        base.0 + dy,
        base.1 - dx
    )
    .unwrap();
}

fn towards(a: Point, b: Point, length: f64) -> Point {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let scale = length / dx.hypot(dy);
    Point(a.0 + dx * scale, a.1 + dy * scale)
}

fn hull_outline(out: &mut String, hull: &[(f64, f64)]) {
    let vertices = hull
        .iter()
        .map(|&(x, y)| {
            let Point(px, py) = hull_screen_point(x, y);
            format!("{px:.2},{py:.2}")
        })
        .collect::<Vec<_>>()
        .join(" ");
    if hull.len() >= 3 {
        write!(
            out,
            r##"<polygon points="{vertices}" fill="#ccfbf1" stroke="#0f766e" stroke-width="2"/>"##
        )
        .unwrap();
    } else {
        write!(
            out,
            r##"<polyline points="{vertices}" fill="none" stroke="#0f766e" stroke-width="2"/>"##
        )
        .unwrap();
    }
}

fn hull_screen_point(x: f64, y: f64) -> Point {
    Point(42. + 260. * x, 302. - 260. * y)
}

fn canvas(title: &str, w: f64, h: f64) -> String {
    format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" role="img" width="{w:.1}" height="{h:.1}" viewBox="0 0 {w:.1} {h:.1}" style="max-width:100%;height:auto;background:white;font:13px system-ui,sans-serif"><title>{}</title>"#,
        escape(title)
    )
}

fn line(out: &mut String, a: Point, b: Point) {
    write!(
        out,
        r##"<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#334155"/>"##,
        a.0, a.1, b.0, b.1
    )
    .unwrap();
}

fn dot(out: &mut String, x: f64, y: f64, r: f64, color: &str) {
    write!(
        out,
        r##"<circle cx="{x:.2}" cy="{y:.2}" r="{r:.2}" stroke="#4338ca" fill="{color}"/>"##
    )
    .unwrap();
}

fn label(out: &mut String, x: f64, y: f64, name: &str, anchor: &str) {
    write!(out,r##"<text x="{x:.2}" y="{y:.2}" text-anchor="{anchor}" fill="#334155" stroke="white" stroke-width="2" paint-order="stroke">{}</text>"##,escape(name)).unwrap();
}

fn finish(mut out: String) -> String {
    out.push_str("</svg>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_preserves_parallel_edges_loops_and_accepting_states() {
        let edges = [
            (0, 1, "<both>".into(), Arrow::Bidirected),
            (1, 0, "back".into(), Arrow::Directed),
            (0, 0, "loop".into(), Arrow::Undirected),
        ];
        let graph = directed_graph_svg("A&B", &["α".into(), "β".into()], &edges, &[1]);
        assert_eq!(graph.matches("<polygon").count(), 3);
        assert_eq!(graph.matches("<circle").count(), 3);
        assert_eq!(graph.matches("<path").count(), 3);
        assert!(graph.contains("&lt;both&gt;") && graph.contains("A&amp;B"));
        assert!(!graph.contains("NaN"));
    }

    #[test]
    fn circuit_tree_and_sparse_matrix_follow_given_incidence() {
        let tree = tree_svg(
            "phylogeny",
            &[
                ("r".into(), None),
                ("a".into(), Some(0)),
                ("b".into(), Some(0)),
            ],
        );
        assert_eq!(tree.matches("<path").count(), 2);
        let circuit = quantum_circuit_svg("CNOT", 2, &[(1, Some(0), "X".into())]);
        assert_eq!(circuit.matches("<line").count(), 3);
        assert_eq!(circuit.matches("<circle").count(), 1);
        let zx = zx_diagram_svg(
            "spiders",
            &[
                ("p".into(), Spider::Boundary),
                ("Z".into(), Spider::Z),
                ("X".into(), Spider::X),
            ],
            &[],
        );
        assert!(zx.contains("#99f6b8") && zx.contains("#fda4af"));
        let sparse = sparsity_pattern_svg("Jacobian", 3, 5, [(0, 1), (2, 3)]);
        assert_eq!(sparse.matches("<rect").count(), 3);
        assert!(sparse.contains("(2, 3)") && sparse.contains("3 × 5"));
        let dense = sparsity_pattern_svg("Hessian", 1000, 1000, [(0, 0), (1, 1), (999, 999)]);
        assert_eq!(dense.matches("<rect").count(), 3);
        assert!(dense.contains("rows 0–15, columns 0–15: 2 stored"));
        assert!(dense.contains("rows 992–999, columns 992–999: 1 stored"));
    }
}
