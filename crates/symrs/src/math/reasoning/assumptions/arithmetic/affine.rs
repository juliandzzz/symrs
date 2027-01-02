//! Sparse strict Fourier–Motzkin projection. A bucket contains just the rows
//! whose first remaining coordinate is its pivot; no dense tableau is built.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{integer_gcd, integer_lcm};
use symrs_core::{check_cancelled, graph::DirectedGraph};

use super::Bound;

pub(super) fn feasible(integral: &[bool], rows: &[Bound<'_>]) -> Option<bool> {
    check_cancelled().ok()?;
    // For pure order constraints collapse weak cycles. A strict edge within
    // a component is impossible; otherwise integer heights witness the order.
    if let Some(edges) = rows
        .iter()
        .map(Bound::order_edge)
        .collect::<Option<Vec<_>>>()
    {
        let mut graph = vec![Vec::new(); integral.len()];
        for &(from, to) in &edges {
            graph[from].push(to);
        }
        let labels = DirectedGraph::new(&graph)
            .strongly_connected_components()
            .ok()?
            .labels;
        return Some(
            rows.iter()
                .zip(edges)
                .all(|(row, (a, b))| !row.strict || labels[a] != labels[b]),
        );
    }

    let axes = elimination_order(integral, rows)?;
    let mut projection = Projection::default();
    for row in rows {
        check_cancelled().ok()?;
        let orient = |value: &BigRational| if row.reverse { -value } else { value.clone() };
        let normal = row
            .form
            .terms
            .iter()
            .map(|(i, weight)| (axes[*i], orient(weight)))
            .collect();
        let limit = Limit {
            value: orient(&row.form.bound),
            strict: row.strict,
        };
        if !projection.insert(normal, limit) {
            return Some(false);
        }
    }
    projection.eliminate()
}

impl Bound<'_> {
    fn order_edge(&self) -> Option<(usize, usize)> {
        if !self.form.bound.is_zero() {
            return None;
        }
        let (a, b, weight) = match self.form.terms.as_slice() {
            [] => return Some((0, 0)),
            [(a, weight)] => (*a, 0, weight),
            [(a, x), (b, y)] if x == &-y => (*a, *b, x),
            _ => return None,
        };
        Some(if weight.is_negative() == self.reverse {
            (a, b)
        } else {
            (b, a)
        })
    }
}

// Eliminate continuous coordinates first to expose integer-only cuts, then
// prefer pivots with fewer projected lower/upper pairs (especially leaves).
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Axis {
    integral: bool,
    pairs: usize,
    index: usize,
}

fn elimination_order(integral: &[bool], rows: &[Bound<'_>]) -> Option<Vec<Axis>> {
    let mut counts = vec![[0usize; 2]; integral.len()];
    for row in rows {
        check_cancelled().ok()?;
        for (index, weight) in &row.form.terms {
            counts[*index][usize::from(weight.is_negative() != row.reverse)] += 1;
        }
    }
    Some(
        counts
            .into_iter()
            .enumerate()
            .map(|(index, [pos, neg])| Axis {
                integral: integral[index],
                pairs: pos.saturating_mul(neg),
                index,
            })
            .collect(),
    )
}

type Normal = BTreeMap<Axis, BigRational>;

struct Limit {
    value: BigRational,
    strict: bool,
}

#[derive(Default)]
struct Projection(BTreeMap<Axis, BTreeMap<Normal, Limit>>);

impl Projection {
    fn eliminate(mut self) -> Option<bool> {
        while let Some((_, bucket)) = self.0.pop_first() {
            check_cancelled().ok()?;
            let mut positive = Vec::new();
            let mut negative = Vec::new();
            for (mut row, limit) in bucket {
                let (_, pivot) = row.pop_first().expect("only nonconstant rows are bucketed");
                if pivot.is_positive() {
                    positive.push((pivot, row, limit));
                } else {
                    negative.push((-pivot, row, limit));
                }
            }
            for (p, upper, a) in &positive {
                for (n, lower, b) in &negative {
                    check_cancelled().ok()?;
                    let mut normal: Normal = upper.iter().map(|(&axis, x)| (axis, x * n)).collect();
                    for (&axis, y) in lower {
                        *normal.entry(axis).or_default() += y * p;
                    }
                    normal.retain(|_, value| !value.is_zero());
                    let limit = Limit {
                        value: &a.value * n + &b.value * p,
                        strict: a.strict || b.strict,
                    };
                    if !self.insert(normal, limit) {
                        return Some(false);
                    }
                }
            }
        }
        Some(true)
    }

    fn insert(&mut self, mut normal: Normal, mut limit: Limit) -> bool {
        let Some(&pivot) = normal.keys().next() else {
            return limit.value.is_positive() || (limit.value.is_zero() && !limit.strict);
        };
        // A primitive normal makes proportional rows comparable. Its value
        // is integral if every remaining coordinate is integral.
        let scale = normal.values().fold(BigRational::zero(), |gcd, weight| {
            BigRational::new(
                integer_gcd(gcd.numer(), weight.numer()),
                integer_lcm(gcd.denom(), weight.denom()),
            )
        });
        if !scale.is_one() {
            for weight in normal.values_mut() {
                *weight /= &scale;
            }
            limit.value /= scale;
        }
        if pivot.integral {
            limit.value = if limit.strict {
                limit.value.ceil() - BigRational::one()
            } else {
                limit.value.floor()
            };
            limit.strict = false;
        }
        self.0
            .entry(pivot)
            .or_default()
            .entry(normal)
            .and_modify(|prior| {
                if prior.value > limit.value || (prior.value == limit.value && limit.strict) {
                    prior.value.clone_from(&limit.value);
                    prior.strict = limit.strict;
                }
            })
            .or_insert(limit);
        true
    }
}
