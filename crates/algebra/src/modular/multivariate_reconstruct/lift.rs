//! Projective image normalization and support-keyed CRT/Wang lifting.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use super::{RationalFunction, Symbol, Zp64};
use crate::modular::{CrtPrimeStep, WangReconstruction};
use crate::polynomial::{Monomial, Polynomial};

pub(super) type Terms = BTreeMap<Vec<u32>, u64>;
pub(super) type Support = Vec<Vec<Vec<u32>>>;

/// Alternating numerator/denominator columns in probe-coordinate order.
pub(super) struct PrimeRationalImage {
    field: Zp64,
    columns: Vec<Terms>,
}

impl PrimeRationalImage {
    pub(super) fn new(field: Zp64, mut columns: Vec<Terms>, max_terms: usize) -> Option<Self> {
        if columns.iter().any(|c| c.len() > max_terms) {
            return None;
        }
        for pair in columns.as_chunks_mut::<2>().0 {
            // D(s)=1 is unique within a field, but shifts differ across fields.
            // Make the same original-coordinate monomial monic before CRT.
            let inverse = field.inv(*pair[1].last_key_value()?.1)?;
            for value in pair.iter_mut().flat_map(|p| p.values_mut()) {
                *value = field.mul(*value, inverse);
            }
        }
        Some(Self { field, columns })
    }

    pub(super) fn univariate(
        field: Zp64,
        columns: Vec<Vec<u64>>,
        max_terms: usize,
    ) -> Option<Self> {
        let terms = columns
            .into_iter()
            .map(|poly| {
                poly.into_iter()
                    .enumerate()
                    .filter(|&(_, v)| v != 0)
                    .map(|(i, v)| (vec![i as u32], v))
                    .collect()
            })
            .collect();
        Self::new(field, terms, max_terms)
    }

    pub(super) fn into_columns(self) -> Vec<Terms> {
        self.columns
    }

    pub(super) fn project(
        field: Zp64,
        variables: &[Symbol],
        outputs: &[RationalFunction],
    ) -> Option<Self> {
        let mut columns = Vec::new();
        for output in outputs {
            for poly in [output.numerator(), output.denominator()] {
                let indices = poly
                    .variables()
                    .iter()
                    .map(|symbol| variables.iter().position(|v| v == symbol))
                    .collect::<Option<Vec<_>>>()?;
                let mut terms = Terms::new();
                for (powers, c) in poly.terms() {
                    let value = field.reduce_rational(c)?;
                    if value != 0 {
                        let mut exponents = vec![0; variables.len()];
                        for (&idx, &power) in indices.iter().zip(powers) {
                            exponents[idx] = power;
                        }
                        terms.insert(exponents, value);
                    }
                }
                columns.push(terms);
            }
        }
        Some(Self { field, columns })
    }

    pub(super) fn matches(&self, point: &[u64], expected: &[u64]) -> bool {
        let field = self.field;
        let evaluate = |terms: &Terms| evaluate_terms(field, terms, point);
        self.columns.len() == 2 * expected.len()
            && self
                .columns
                .as_chunks::<2>()
                .0
                .iter()
                .zip(expected)
                .all(|(pair, &value)| {
                    let den = evaluate(&pair[1]);
                    den != 0 && evaluate(&pair[0]) == field.mul(value, den)
                })
    }
}

pub(super) fn evaluate_terms(field: Zp64, terms: &Terms, point: &[u64]) -> u64 {
    terms.iter().fold(0, |sum, (powers, &c)| {
        let term = powers.iter().zip(point).fold(c, |v, (&power, &x)| {
            if power == 0 {
                v
            } else {
                field.mul(v, field.pow(x, u64::from(power)))
            }
        });
        field.add(sum, term)
    })
}

/// An unlucky prime can drop a term or create a new common factor. Never
/// mix the resulting support (or its different normalization) into a good lift.
#[derive(Default)]
pub(super) struct CrtRationalLifter(BTreeMap<Arc<Support>, Lift>);

impl CrtRationalLifter {
    pub(super) fn likely_support(&self) -> Option<Arc<Support>> {
        self.0
            .iter()
            .max_by_key(|(_, lift)| lift.modulus.bits())
            .map(|(support, _)| Arc::clone(support))
    }

    pub(super) fn push(
        &mut self,
        image: PrimeRationalImage,
        variables: &[Symbol],
        require_stable: bool,
    ) -> Option<Vec<RationalFunction>> {
        let support: Support = image
            .columns
            .iter()
            .map(|terms| terms.keys().cloned().collect())
            .collect();
        let residues = image.columns.into_iter().flat_map(BTreeMap::into_values);
        let entry = self.0.entry(Arc::new(support));
        let mut indices: Vec<_> = (0..variables.len()).collect();
        indices.sort_unstable_by_key(|&i| &variables[i]);
        let sorted: Vec<_> = indices.iter().map(|&i| variables[i].clone()).collect();
        let mut entry = match entry {
            std::collections::btree_map::Entry::Vacant(slot) => slot.insert_entry(Lift::new()),
            std::collections::btree_map::Entry::Occupied(slot) => slot,
        };
        let coefficients = entry
            .get_mut()
            .merge(image.field, residues, require_stable)?;
        let mut coefficients = coefficients.into_iter();
        let mut polynomial = |powers: &[Vec<u32>]| {
            let terms = powers
                .iter()
                .zip(&mut coefficients)
                .map(|(exps, c)| {
                    let monomial = Monomial(indices.iter().map(|&i| exps[i]).collect());
                    (monomial, c)
                })
                .collect();
            Polynomial {
                variables: sorted.clone(),
                terms,
            }
        };
        entry
            .key()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| RationalFunction::new(polynomial(&pair[0]), polynomial(&pair[1])).ok())
            .collect()
    }
}

struct Lift {
    modulus: BigInt,
    coefficients: Vec<BigInt>,
    last: Option<Vec<BigRational>>,
}

impl Lift {
    fn new() -> Self {
        Self {
            modulus: BigInt::one(),
            coefficients: Vec::new(),
            last: None,
        }
    }

    fn merge(
        &mut self,
        field: Zp64,
        residues: impl Iterator<Item = u64>,
        require_stable: bool,
    ) -> Option<Vec<BigRational>> {
        let step = CrtPrimeStep::new(&self.modulus, field)?;
        if self.coefficients.is_empty() {
            self.coefficients.extend(residues.map(BigInt::from));
        } else {
            for (current, value) in self.coefficients.iter_mut().zip(residues) {
                *current = step.merge(current, value);
            }
        }
        self.modulus = step.combined_modulus();
        let wang = WangReconstruction::new(&self.modulus)?;
        let previous = self.last.take();
        let values = self
            .coefficients
            .iter()
            .map(|r| wang.recover(r))
            .collect::<Option<Vec<_>>>()?;
        if require_stable && previous.as_ref() != Some(&values) {
            self.last = Some(values);
            return None;
        }
        Some(values)
    }
}
