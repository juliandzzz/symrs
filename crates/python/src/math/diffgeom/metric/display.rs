//! Metric components and line elements for rich notebook display.

use symrs::Expr;
use symrs_diffgeom::MetricTensor;

use super::super::differential_term;
use crate::core::latex::{bmatrix, inline_math, latex, symbol_latex};
use crate::display::html;

pub(super) fn latex_repr(metric: &MetricTensor) -> String {
    let dimension = metric.dimension();
    let matrix =
        bmatrix((0..dimension).map(|row| {
            (0..dimension).map(move |column| latex(&metric_entry(metric, row, column)))
        }));
    let differentials = metric
        .chart()
        .coordinates()
        .iter()
        .map(|symbol| format!(r"\mathrm{{d}}{}", symbol_latex(symbol.name())))
        .collect::<Vec<_>>();
    let mut terms = Vec::new();
    for (row, left) in differentials.iter().enumerate() {
        for (column, right) in differentials.iter().enumerate().skip(row) {
            let mut coefficient = metric_entry(metric, row, column);
            if coefficient.is_zero() {
                continue;
            }
            if row != column {
                coefficient = Expr::mul([Expr::integer(2), coefficient]);
            }
            let differential = if row == column {
                format!("{left}^2")
            } else {
                format!(r"{left}\,{right}")
            };
            terms.push(differential_term(&coefficient, &differential));
        }
    }
    inline_math(&format!(
        r"g = {matrix} \qquad \mathrm{{d}}s^2 = {}",
        terms.join(" + ")
    ))
}

pub(super) fn html_repr(metric: &MetricTensor) -> String {
    let chart = metric.chart();
    let mut rows = vec![vec![String::new(); chart.dimension() + 1]; chart.dimension()];
    for (row, values) in rows.iter_mut().enumerate() {
        values[0] = chart.coordinates()[row].name().to_owned();
        for (column, value) in values[1..].iter_mut().enumerate() {
            *value = metric_entry(metric, row, column).to_string();
        }
    }
    let headers = std::iter::once("Coordinate")
        .chain(chart.coordinates().iter().map(|symbol| symbol.name()))
        .collect::<Vec<_>>();
    let summary = html::card(
        "Metric tensor",
        "Covariant components",
        &[
            ("Dimension", chart.dimension().to_string()),
            ("Determinant", metric.determinant().to_string()),
        ],
    );
    format!(
        "{summary}{}",
        html::details("Component matrix", &html::table(&headers, &rows))
    )
}

fn metric_entry(metric: &MetricTensor, row: usize, column: usize) -> Expr {
    metric
        .component(row, column)
        .expect("indices are within the metric dimension")
}
