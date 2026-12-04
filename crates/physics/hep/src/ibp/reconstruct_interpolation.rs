//! Sparse Zippel lifting of homogeneous coefficients of shifted radial lines.

#[path = "reconstruct_line.rs"]
mod line;

use std::collections::{BTreeMap, HashMap};

use symrs_algebra::Zp64;

use super::super::modular::{Exponents, Sample, evaluate_term};
use super::{challenge, coordinate};
use line::{Fraction, Line, divide_linear, evaluate, times_linear};

pub(super) type Terms = BTreeMap<Exponents, u64>;
pub(super) type Image = Vec<BTreeMap<usize, PrimeFunction>>;

pub(super) struct PrimeFunction {
    pub(super) numerator: Terms,
    pub(super) denominator: Terms,
}

impl PrimeFunction {
    pub(super) fn evaluate(&self, field: Zp64, point: &[u64]) -> Option<u64> {
        let evaluate = |terms: &Terms| {
            terms.iter().fold(0, |sum, (exponents, &coefficient)| {
                field.add(sum, evaluate_term(field, point, exponents, coefficient))
            })
        };
        field.div(evaluate(&self.numerator), evaluate(&self.denominator))
    }

    fn monic(field: Zp64, mut numerator: Terms, mut denominator: Terms) -> Self {
        let inverse = field
            .inv(*denominator.last_key_value().expect("nonzero denominator").1)
            .expect("stored terms are nonzero");
        for value in numerator.values_mut().chain(denominator.values_mut()) {
            *value = field.mul(*value, inverse);
        }
        Self {
            numerator,
            denominator,
        }
    }
}

pub(super) fn interpolate(
    field: Zp64,
    shift: &[u64],
    attempt: usize,
    degree_bound: u32,
    mut sample: impl FnMut(&[u64]) -> Option<Sample>,
) -> Option<Image> {
    match shift.len() {
        0 => return Some(constants(sample(&[])?)),
        1 => {
            return Some(univariate(
                field,
                line::fit(field, degree_bound, |x| sample(&[x]))?,
            ));
        }
        _ => {}
    }

    // The t^k coefficient on shift + t * (1, direction) is homogeneous of
    // degree k before dehomogenizing the first direction coordinate to one.
    let anchor = challenge(field, 37, attempt, shift.len() - 1)
        .into_iter()
        .map(|x| x.max(1))
        .collect::<Vec<_>>();
    let mut radial =
        |direction: &[u64]| radial_line(field, shift, direction, degree_bound, &mut sample);
    let seed = radial(&anchor)?;
    let mut lifted = seed
        .iter()
        .map(|row| {
            row.iter()
                .map(|(&master, fraction)| {
                    (
                        master,
                        (start(&fraction.numerator), start(&fraction.denominator)),
                    )
                })
                .collect::<BTreeMap<_, _>>()
        })
        .collect::<Vec<_>>();
    let ratios = challenge(field, 41, attempt, anchor.len())
        .into_iter()
        .map(|x| x.max(1))
        .collect::<Vec<_>>();
    for axis in 0..anchor.len() {
        grow_axis(
            field,
            &seed,
            &anchor,
            &ratios,
            axis,
            &mut lifted,
            &mut radial,
        )?;
    }
    Some(
        lifted
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(master, (numerator, denominator))| {
                        let numerator = translate(field, homogenize(numerator), shift);
                        let denominator = translate(field, homogenize(denominator), shift);
                        (master, PrimeFunction::monic(field, numerator, denominator))
                    })
                    .collect()
            })
            .collect(),
    )
}

fn constants(values: Sample) -> Image {
    values
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|(master, value)| {
                    (
                        master,
                        PrimeFunction {
                            numerator: BTreeMap::from([(Vec::new(), value)]),
                            denominator: BTreeMap::from([(Vec::new(), 1)]),
                        },
                    )
                })
                .collect()
        })
        .collect()
}

fn univariate(field: Zp64, line: Line) -> Image {
    let to_terms = |coefficients: Vec<u64>| {
        coefficients
            .into_iter()
            .enumerate()
            .filter(|&(_, coefficient)| coefficient != 0)
            .map(|(i, coefficient)| (vec![i as u32], coefficient))
            .collect()
    };
    line.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|(master, fraction)| {
                    (
                        master,
                        PrimeFunction::monic(
                            field,
                            to_terms(fraction.numerator),
                            to_terms(fraction.denominator),
                        ),
                    )
                })
                .collect()
        })
        .collect()
}

type Layers = [BTreeMap<usize, (Vec<Terms>, Vec<Terms>)>];

fn grow_axis(
    field: Zp64,
    seed: &Line,
    anchor: &[u64],
    ratios: &[u64],
    axis: usize,
    lifted: &mut Layers,
    radial: &mut impl FnMut(&[u64]) -> Option<Line>,
) -> Option<()> {
    let mut direction = anchor.to_vec();
    // All coefficient polynomials share radial solves within this axis.
    let mut cache = HashMap::from([(direction.clone(), seed.clone())]);
    let stride = field.sub(
        coordinate(field, 43 + axis as u64, 1),
        coordinate(field, 43 + axis as u64, 0),
    );
    let mut coefficient = |previous_power: usize,
                           node,
                           target: usize,
                           master: usize,
                           degree: usize,
                           is_denominator: bool| {
        for ((x, &base), &ratio) in direction[..axis].iter_mut().zip(anchor).zip(ratios) {
            *x = field.mul(base, field.pow(ratio, previous_power as u64));
        }
        direction[axis] = node;
        let line = match cache.entry(direction.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let evaluated = radial(&direction)?;
                if !same_degrees(seed, &evaluated) {
                    return None;
                }
                entry.insert(evaluated)
            }
        };
        let fraction = &line[target][&master];
        let coefficients = if is_denominator {
            &fraction.denominator
        } else {
            &fraction.numerator
        };
        Some(coefficients[degree])
    };
    for (target, row) in lifted.iter_mut().enumerate() {
        for (&master, (numerator, denominator)) in row {
            for (is_denominator, layers) in [(false, numerator), (true, denominator)] {
                for (degree, terms) in layers.iter_mut().enumerate() {
                    let Some(least_prefix_degree) = terms
                        .keys()
                        .map(|powers| powers.iter().map(|&power| power as usize).sum::<usize>())
                        .min()
                    else {
                        continue;
                    };
                    let nodes = (0..=degree - least_prefix_degree)
                        .map(|i| field.add(anchor[axis], field.mul(stride, i as u64)))
                        .collect::<Vec<_>>();
                    *terms = extend(
                        field,
                        terms,
                        degree,
                        &anchor[..axis],
                        &ratios[..axis],
                        &nodes,
                        |rank, node| {
                            coefficient(rank, node, target, master, degree, is_denominator)
                        },
                    )?;
                }
            }
        }
    }
    Some(())
}

fn radial_line(
    field: Zp64,
    shift: &[u64],
    direction: &[u64],
    bound: u32,
    sample: &mut impl FnMut(&[u64]) -> Option<Sample>,
) -> Option<Line> {
    let mut point = shift.to_vec();
    let mut line = line::fit(field, bound, |t| {
        point[0] = field.add(shift[0], t);
        for ((x, &shift), &direction) in point[1..].iter_mut().zip(&shift[1..]).zip(direction) {
            *x = field.add(shift, field.mul(t, direction));
        }
        sample(&point)
    })?;
    for Fraction {
        numerator,
        denominator,
    } in line.iter_mut().flat_map(BTreeMap::values_mut)
    {
        let inverse = field.inv(denominator[0])?;
        for coefficient in numerator.iter_mut().chain(denominator.iter_mut()) {
            *coefficient = field.mul(*coefficient, inverse);
        }
    }
    Some(line)
}

fn same_degrees(reference: &Line, evaluated: &Line) -> bool {
    reference
        .iter()
        .zip(evaluated)
        .all(|(reference, evaluated)| {
            reference.len() == evaluated.len()
                && reference
                    .iter()
                    .zip(evaluated)
                    .all(|((key, a), (other, b))| {
                        key == other
                            && a.numerator.len() == b.numerator.len()
                            && a.denominator.len() == b.denominator.len()
                    })
        })
}

fn start(coefficients: &[u64]) -> Vec<Terms> {
    coefficients
        .iter()
        .map(|&coefficient| {
            if coefficient == 0 {
                Terms::new()
            } else {
                BTreeMap::from([(Vec::new(), coefficient)])
            }
        })
        .collect()
}

fn extend(
    field: Zp64,
    projected: &Terms,
    degree: usize,
    anchor: &[u64],
    ratios: &[u64],
    nodes: &[u64],
    mut sample: impl FnMut(usize, u64) -> Option<u64>,
) -> Option<Terms> {
    let weights = vandermonde_weights(field, projected, anchor, ratios)?;
    let mut values = vec![Vec::with_capacity(nodes.len()); projected.len()];
    let mut samples = vec![0; projected.len()];
    for &node in nodes {
        for (j, value) in samples.iter_mut().enumerate() {
            *value = sample(j, node)?;
        }
        for (weights, values) in weights.iter().zip(&mut values) {
            values.push(
                weights
                    .iter()
                    .zip(&samples)
                    .fold(0, |sum, (&weight, &value)| {
                        field.add(sum, field.mul(weight, value))
                    }),
            );
        }
    }
    let mut lifted = Terms::new();
    for (prefix, values) in projected.keys().zip(values) {
        let prefix_degree = prefix.iter().map(|&power| power as usize).sum::<usize>();
        for (power, coefficient) in newton(field, nodes, values).into_iter().enumerate() {
            if coefficient == 0 {
                continue;
            }
            if power > degree - prefix_degree {
                return None;
            }
            let mut powers = prefix.clone();
            powers.push(power as u32);
            lifted.insert(powers, coefficient);
        }
    }
    Some(lifted)
}

fn vandermonde_weights(
    field: Zp64,
    support: &Terms,
    anchor: &[u64],
    ratios: &[u64],
) -> Option<Vec<Vec<u64>>> {
    // At anchor * ratios^j, each prefix monomial contributes its anchor
    // value times v^j. Lagrange basis coefficient rows invert these moments.
    let mut product = vec![1];
    let nodes = support
        .keys()
        .map(|powers| {
            let node = evaluate_term(field, ratios, powers, 1);
            times_linear(field, &mut product, node);
            node
        })
        .collect::<Vec<_>>();
    support
        .keys()
        .zip(nodes)
        .map(|(powers, node)| {
            let mut weights = divide_linear(field, &product, node);
            let scale = evaluate_term(field, anchor, powers, evaluate(field, &weights, node));
            let inverse = field.inv(scale)?;
            for coefficient in &mut weights {
                *coefficient = field.mul(*coefficient, inverse);
            }
            Some(weights)
        })
        .collect()
}

fn newton(field: Zp64, nodes: &[u64], values: Vec<u64>) -> Vec<u64> {
    let mut interpolant = vec![0; values.len()];
    let mut basis = vec![1];
    for (&node, value) in nodes.iter().zip(values) {
        let residual = field.sub(value, evaluate(field, &interpolant[..basis.len()], node));
        if residual != 0 {
            let scale = field
                .div(residual, evaluate(field, &basis, node))
                .expect("distinct Newton nodes");
            for (coefficient, &basis) in interpolant.iter_mut().zip(&basis) {
                *coefficient = field.add(*coefficient, field.mul(scale, basis));
            }
        }
        times_linear(field, &mut basis, node);
    }
    interpolant
}

fn homogenize(layers: Vec<Terms>) -> Terms {
    layers
        .into_iter()
        .enumerate()
        .flat_map(|(degree, terms)| {
            terms.into_iter().map(move |(powers, coefficient)| {
                let first = degree as u32 - powers.iter().sum::<u32>();
                let powers = std::iter::once(first).chain(powers).collect();
                (powers, coefficient)
            })
        })
        .collect()
}

fn translate(field: Zp64, mut terms: Terms, shift: &[u64]) -> Terms {
    for (axis, &offset) in shift.iter().enumerate().filter(|&(_, &offset)| offset != 0) {
        let mut translated = Terms::new();
        for (mut powers, mut coefficient) in terms {
            let degree = powers[axis];
            for power in (0..=degree).rev() {
                powers[axis] = power;
                let value = translated.entry(powers.clone()).or_default();
                *value = field.add(*value, coefficient);
                if power > 0 {
                    let ratio = field
                        .div(u64::from(power), u64::from(degree - power + 1))
                        .expect("degrees are smaller than the characteristic");
                    coefficient = field.mul(coefficient, field.mul(field.neg(offset), ratio));
                }
            }
        }
        translated.retain(|_, coefficient| *coefficient != 0);
        terms = translated;
    }
    terms
}
