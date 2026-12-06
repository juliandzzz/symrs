use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::UniPolynomial;

use super::diagram::{CoxeterError, CoxeterMatrix};

// Bound the dense coefficient field before allocating it. The limit concerns
// the common order, not the group order or the length of an element.
const MAX_CYCLOTOMIC_ORDER: usize = 4096;

/// Sign of a real root in the simple-root basis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RootSign {
    Positive,
    Negative,
}

#[derive(Debug)]
pub(super) struct Geometry {
    reflections: Vec<Reflection>,
    fields: Vec<Option<RealCyclotomic>>,
}

#[derive(Clone, Debug, Default)]
struct Reflection {
    field: usize,
    factors: Vec<(usize, UniPolynomial)>,
}

#[derive(Clone, Debug)]
pub(super) struct Action(Vec<Vec<UniPolynomial>>);

impl Geometry {
    pub(super) fn new(matrix: &CoxeterMatrix) -> Result<Self, CoxeterError> {
        let mut reflections = vec![Reflection::default(); matrix.rank()];
        let mut fields = Vec::new();
        for component in matrix.components() {
            let order = common_order(matrix, &component)?;
            let embedding = (order > 2).then(|| RealCyclotomic::new(order));
            let mut by_label = BTreeMap::new();
            for &s in &component {
                let factors = component
                    .iter()
                    .copied()
                    .filter_map(|t| {
                        let m = matrix.rows()[s][t];
                        if m == 1 || m == 2 {
                            return None;
                        }
                        let coefficient = by_label.entry(m).or_insert_with(|| match m {
                            0 => UniPolynomial::constant(BigRational::from_integer(2.into())),
                            3 => UniPolynomial::one(),
                            _ => embedding
                                .as_ref()
                                .expect("nonintegral factor needs a field")
                                .reduce(cosine_polynomial(order / (2 * m))),
                        });
                        Some((t, coefficient.clone()))
                    })
                    .collect();
                reflections[s] = Reflection {
                    field: fields.len(),
                    factors,
                };
            }
            fields.push(embedding);
        }
        Ok(Self {
            reflections,
            fields,
        })
    }

    pub(super) fn action(&self, word: impl IntoIterator<Item = usize>) -> Action {
        let rank = self.reflections.len();
        let mut action = Action(
            (0..rank)
                .map(|s| {
                    let mut column = vec![UniPolynomial::zero(); rank];
                    column[s] = UniPolynomial::one();
                    column
                })
                .collect(),
        );
        for s in word {
            self.reflect(&mut action, s);
        }
        action
    }

    pub(super) fn reflect(&self, action: &mut Action, s: usize) {
        let root = std::mem::take(&mut action.0[s]);
        let reflection = &self.reflections[s];
        let field = &self.fields[reflection.field];
        for (t, factor) in &reflection.factors {
            for (coordinate, delta) in action.0[*t].iter_mut().zip(&root) {
                if !delta.is_zero() {
                    let product = delta * factor;
                    *coordinate += if let Some(embedding) = field {
                        embedding.reduce(product)
                    } else {
                        product
                    };
                }
            }
        }
        action.0[s] = root.into_iter().map(std::ops::Neg::neg).collect();
    }

    pub(super) fn root_sign(&self, action: &Action, s: usize) -> RootSign {
        // A real Coxeter root is nonzero and all its nonzero simple-root
        // coordinates have one sign. Field reduction makes zero detection exact.
        let coordinate = action.0[s]
            .iter()
            .find(|value| !value.is_zero())
            .expect("a reflection word takes a simple root to a nonzero root");
        let sign = if coordinate.degree() == Some(0) {
            coordinate[0].cmp(&BigRational::zero())
        } else {
            self.fields[self.reflections[s].field]
                .as_ref()
                .expect("nonconstant coordinate needs a field")
                .sign(coordinate)
        };
        if sign == Ordering::Less {
            RootSign::Negative
        } else {
            RootSign::Positive
        }
    }
}

fn common_order(matrix: &CoxeterMatrix, component: &[usize]) -> Result<usize, CoxeterError> {
    let mut common = 1;
    for (i, &s) in component.iter().enumerate() {
        for &t in &component[..i] {
            let label = matrix.rows()[s][t];
            if label < 4 {
                continue;
            }
            let reduced = common / gcd(common, label);
            if label > MAX_CYCLOTOMIC_ORDER / 2 / reduced {
                return Err(CoxeterError::CyclotomicOrderLimit {
                    maximum: MAX_CYCLOTOMIC_ORDER,
                });
            }
            common = reduced * label;
        }
    }
    Ok(2 * common)
}

#[derive(Debug)]
struct RealCyclotomic {
    minimal: UniPolynomial,
    lower: BigRational,
}

impl RealCyclotomic {
    fn new(order: usize) -> Self {
        let cyclotomic = cyclotomic_coefficients(order);
        let degree = (cyclotomic.len() - 1) / 2;
        let mut minimal =
            UniPolynomial::constant(BigRational::from_integer(cyclotomic[degree].clone()));
        for (cos, coefficient) in cosine_polynomials().skip(1).zip(&cyclotomic[degree + 1..]) {
            if !coefficient.is_zero() {
                minimal += cos.scale(&BigRational::from_integer(coefficient.clone()));
            }
        }

        // 2 - 48/n² separates 2cos(2π/n) from every other conjugate:
        // 4sin²(π/n) < 40/n², while 4sin²(2π/n) ≥ 64/n².
        let lower = BigRational::new(
            BigInt::from(2 * order * order - 48),
            BigInt::from(order * order),
        );
        Self { minimal, lower }
    }

    fn reduce(&self, value: UniPolynomial) -> UniPolynomial {
        if value.degree() >= self.minimal.degree() {
            value
                .div_rem(&self.minimal)
                .expect("minimal polynomial is monic")
                .1
        } else {
            value
        }
    }

    fn sign(&self, value: &UniPolynomial) -> Ordering {
        let mut lower = self.lower.clone();
        let mut upper = BigRational::from_integer(2.into());
        loop {
            let (lo, hi) = value.coefficients().iter().rev().fold(
                (BigRational::zero(), BigRational::zero()),
                |(lo, hi), coeff| {
                    let low_factor = if lo.is_negative() { &upper } else { &lower };
                    let high_factor = if hi.is_negative() { &lower } else { &upper };
                    (lo * low_factor + coeff, hi * high_factor + coeff)
                },
            );
            if lo.is_positive() {
                return Ordering::Greater;
            }
            if hi.is_negative() {
                return Ordering::Less;
            }
            let mid = (&lower + &upper) / BigInt::from(2);
            // The interval contains only the largest root of the monic minimal
            // polynomial. The reduced nonzero value cannot vanish at that root.
            if self.minimal.evaluate(&mid).is_negative() {
                lower = mid;
            } else {
                upper = mid;
            }
        }
    }
}

fn gcd(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

fn cosine_polynomial(exponent: usize) -> UniPolynomial {
    cosine_polynomials()
        .nth(exponent)
        .expect("the cosine recurrence is infinite")
}

fn cosine_polynomials() -> impl Iterator<Item = UniPolynomial> {
    let mut previous = UniPolynomial::constant(BigRational::from_integer(2.into()));
    let t = UniPolynomial::monomial(1, BigRational::one());
    let mut current = t.clone();
    std::iter::from_fn(move || {
        let next = &current * &t - &previous;
        Some(std::mem::replace(
            &mut previous,
            std::mem::replace(&mut current, next),
        ))
    })
}

fn cyclotomic_coefficients(order: usize) -> Vec<BigInt> {
    let mut degree = order;
    let mut remainder = order;
    let mut divisors = vec![(order, true)];
    for prime in 2..=order {
        if remainder == 1 {
            break;
        }
        if !remainder.is_multiple_of(prime) {
            continue;
        }
        while remainder.is_multiple_of(prime) {
            remainder /= prime;
        }
        degree -= degree / prime;
        let count = divisors.len();
        for i in 0..count {
            let (divisor, positive) = divisors[i];
            divisors.push((divisor / prime, !positive));
        }
    }

    // Φₙ(z) = ∏ (1-zᵈ)^{μ(n/d)}, truncated at its known degree φ(n).
    let mut coefficients = vec![BigInt::zero(); degree + 1];
    coefficients[0] = BigInt::one();
    for (divisor, positive) in divisors {
        if positive {
            for j in (divisor..=degree).rev() {
                let (low, high) = coefficients.split_at_mut(j);
                high[0] -= &low[j - divisor];
            }
        } else {
            for j in divisor..=degree {
                let (low, high) = coefficients.split_at_mut(j);
                high[0] += &low[j - divisor];
            }
        }
    }
    coefficients
}
