//! Adaptive Thiele interpolation of the sparse outputs of one radial line.

use std::collections::BTreeMap;

use symrs_algebra::Zp64;

use super::super::super::modular::Sample;
use super::coordinate;

const LINE_CHECKS: usize = 2;
const NODE_RETRIES: u64 = 16;

#[derive(Clone)]
pub(super) struct Fraction {
    pub(super) numerator: Vec<u64>,
    pub(super) denominator: Vec<u64>,
}

pub(super) type Line = Vec<BTreeMap<usize, Fraction>>;

pub(super) fn fit(
    field: Zp64,
    max_degree: u32,
    mut sample: impl FnMut(u64) -> Option<Sample>,
) -> Option<Line> {
    let mut observations: Vec<(u64, Sample)> = Vec::new();
    let mut streams = Vec::<BTreeMap<usize, Thiele>>::new();
    let limit = (2 * u64::from(max_degree) + 1 + LINE_CHECKS as u64 + NODE_RETRIES)
        .min(field.characteristic());
    let mut stable = 0;
    let mut skipped = 0;
    for index in 0..limit {
        let x = coordinate(field, 3, index);
        let Some(values) = sample(x) else {
            skipped += 1;
            if skipped > NODE_RETRIES {
                return None;
            }
            continue;
        };
        streams.resize_with(values.len(), BTreeMap::new);
        let mut unchanged = !observations.is_empty();
        for (target, (streams, row)) in streams.iter_mut().zip(&values).enumerate() {
            for &(master, _) in row {
                streams.entry(master).or_insert_with(|| {
                    let mut stream = Thiele::default();
                    for (x, previous) in &observations {
                        stream.observe(field, *x, value(&previous[target], master));
                    }
                    stream
                });
            }
            for (&master, stream) in streams.iter_mut() {
                unchanged &= stream.observe(field, x, value(row, master));
            }
        }
        observations.push((x, values));
        stable = if unchanged { stable + 1 } else { 0 };
        if stable == LINE_CHECKS {
            return streams
                .into_iter()
                .enumerate()
                .map(|(target, streams)| {
                    streams
                        .into_iter()
                        .filter_map(|(master, stream)| {
                            let fraction = stream.finish(field);
                            if fraction.numerator.len() > max_degree as usize + 1
                                || fraction.denominator.len() > max_degree as usize + 1
                                || !observations.iter().all(|(x, rows)| {
                                    fraction.matches(field, *x, value(&rows[target], master))
                                })
                            {
                                return Some(None);
                            }
                            (!fraction.numerator.is_empty()).then_some(Some((master, fraction)))
                        })
                        .collect()
                })
                .collect();
        }
    }
    None
}

fn value(row: &[(usize, u64)], master: usize) -> u64 {
    row.binary_search_by_key(&master, |&(column, _)| column)
        .map_or(0, |index| row[index].1)
}

impl Fraction {
    fn matches(&self, field: Zp64, x: u64, y: u64) -> bool {
        let denominator = evaluate(field, &self.denominator, x);
        denominator != 0 && evaluate(field, &self.numerator, x) == field.mul(y, denominator)
    }
}

#[derive(Default)]
struct Thiele {
    reciprocal: Vec<(u64, u64)>,
    older: Option<Fraction>,
    current: Option<Fraction>,
}

impl Thiele {
    // Returns true only for a sample that tests, rather than extends, the convergent.
    fn observe(&mut self, field: Zp64, x: u64, y: u64) -> bool {
        let Some(current) = &self.current else {
            self.reciprocal.push((x, y));
            self.older = Some(Fraction {
                numerator: vec![1],
                denominator: Vec::new(),
            });
            self.current = Some(Fraction {
                numerator: if y == 0 { Vec::new() } else { vec![y] },
                denominator: vec![1],
            });
            return false;
        };
        if current.matches(field, x, y) {
            return true;
        }
        let mut difference = y;
        for &(node, reciprocal) in &self.reciprocal {
            let Some(next) = field.div(field.sub(x, node), field.sub(difference, reciprocal))
            else {
                return false;
            };
            difference = next;
        }
        let older = self
            .older
            .as_ref()
            .expect("Thiele recurrence has two convergents");
        let node = self.reciprocal.last().unwrap().0;
        let next = Fraction {
            numerator: convergent(
                field,
                &current.numerator,
                &older.numerator,
                node,
                difference,
            ),
            denominator: convergent(
                field,
                &current.denominator,
                &older.denominator,
                node,
                difference,
            ),
        };
        self.reciprocal.push((x, difference));
        self.older = self.current.replace(next);
        false
    }

    fn finish(self, field: Zp64) -> Fraction {
        let mut fraction = self.current.expect("observed at least one sample");
        // The determinant of adjacent convergents is a product of fitted node
        // factors. Any common factor must therefore be one of these linear factors.
        for (x, _) in self.reciprocal {
            if evaluate(field, &fraction.numerator, x) == 0
                && evaluate(field, &fraction.denominator, x) == 0
            {
                fraction.numerator = divide_linear(field, &fraction.numerator, x);
                fraction.denominator = divide_linear(field, &fraction.denominator, x);
            }
        }
        fraction
    }
}

fn convergent(field: Zp64, current: &[u64], older: &[u64], x: u64, scale: u64) -> Vec<u64> {
    let mut result = vec![0; current.len().max(older.len() + 1)];
    for (out, &coefficient) in result.iter_mut().zip(current) {
        *out = field.mul(scale, coefficient);
    }
    for (i, &coefficient) in older.iter().enumerate() {
        result[i] = field.sub(result[i], field.mul(x, coefficient));
        result[i + 1] = field.add(result[i + 1], coefficient);
    }
    result.truncate(result.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1));
    result
}

pub(super) fn evaluate(field: Zp64, polynomial: &[u64], x: u64) -> u64 {
    polynomial.iter().rev().fold(0, |value, &coefficient| {
        field.add(field.mul(value, x), coefficient)
    })
}

pub(super) fn times_linear(field: Zp64, polynomial: &mut Vec<u64>, root: u64) {
    polynomial.push(0);
    for i in (1..polynomial.len()).rev() {
        polynomial[i] = field.sub(polynomial[i - 1], field.mul(root, polynomial[i]));
    }
    polynomial[0] = field.neg(field.mul(root, polynomial[0]));
}

pub(super) fn divide_linear(field: Zp64, polynomial: &[u64], root: u64) -> Vec<u64> {
    let mut quotient = vec![0; polynomial.len().saturating_sub(1)];
    let mut carry = 0;
    for (out, &coefficient) in quotient
        .iter_mut()
        .rev()
        .zip(polynomial.iter().skip(1).rev())
    {
        carry = field.add(coefficient, field.mul(root, carry));
        *out = carry;
    }
    quotient
}
