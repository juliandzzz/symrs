use num_rational::BigRational;

use super::super::Result;

pub(super) trait Scalar: Clone {
    fn add(&self, rhs: &Self) -> Self;
    fn sub(&self, rhs: &Self) -> Self;
    fn mul(&self, rhs: &Self) -> Self;
    fn pow(&self, power: u32) -> Self;
    fn scale(&self, factor: u32) -> Self;
}

pub(super) struct Evaluator<A> {
    rows: Vec<Vec<Term<A>>>,
    zero: A,
    one: A,
    imaginary_bend: A,
}

impl<A: Scalar> Evaluator<A> {
    pub(super) fn new(
        supports: &[Vec<Vec<u32>>],
        coefficients: &[Vec<BigRational>],
        powers: &[Vec<u32>],
        zero: A,
        one: A,
        imaginary_bend: A,
        coefficient: impl Fn(&BigRational) -> Result<A>,
    ) -> Result<Self> {
        let rows = supports
            .iter()
            .zip(coefficients)
            .zip(powers)
            .map(|((support, coefficients), weights)| {
                support
                    .iter()
                    .zip(coefficients)
                    .zip(weights)
                    .map(|((exponents, value), &time_power)| {
                        Ok(Term {
                            powers: exponents
                                .iter()
                                .copied()
                                .enumerate()
                                .filter(|&(_, p)| p != 0)
                                .collect(),
                            coefficient: coefficient(value)?,
                            time_power,
                        })
                    })
                    .collect::<Result<_>>()
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            rows,
            zero,
            one,
            imaginary_bend,
        })
    }

    pub(super) fn values(&self, t: &A, x: &[A]) -> Vec<A> {
        let q = self.arc(t);
        self.rows
            .iter()
            .map(|row| {
                row.iter().fold(self.zero.clone(), |sum, term| {
                    sum.add(&term.weighted(&q).mul(&term.spatial(x, None, &self.one)))
                })
            })
            .collect()
    }

    pub(super) fn jacobian(&self, t: &A, x: &[A]) -> Vec<Vec<A>> {
        let q = self.arc(t);
        self.rows
            .iter()
            .map(|row| {
                let mut gradient = vec![self.zero.clone(); x.len()];
                for term in row {
                    let weighted = term.weighted(&q);
                    for (index, &(column, power)) in term.powers.iter().enumerate() {
                        let derivative =
                            weighted
                                .scale(power)
                                .mul(&term.spatial(x, Some(index), &self.one));
                        gradient[column] = gradient[column].add(&derivative);
                    }
                }
                gradient
            })
            .collect()
    }

    pub(super) fn parameter_derivative(&self, t: &A, x: &[A]) -> Vec<A> {
        let q = self.arc(t);
        let dq = self
            .one
            .add(&self.imaginary_bend.mul(&self.one.sub(&t.scale(2))));
        self.rows
            .iter()
            .map(|row| {
                row.iter()
                    .filter(|term| term.time_power != 0)
                    .fold(self.zero.clone(), |sum, term| {
                        let derivative = term
                            .coefficient
                            .scale(term.time_power)
                            .mul(&q.pow(term.time_power - 1));
                        sum.add(&derivative.mul(&term.spatial(x, None, &self.one)))
                    })
                    .mul(&dq)
            })
            .collect()
    }

    fn arc(&self, t: &A) -> A {
        t.add(&self.imaginary_bend.mul(t).mul(&self.one.sub(t)))
    }
}

struct Term<A> {
    powers: Vec<(usize, u32)>,
    coefficient: A,
    time_power: u32,
}

impl<A: Scalar> Term<A> {
    fn spatial(&self, x: &[A], derivative: Option<usize>, one: &A) -> A {
        self.powers
            .iter()
            .enumerate()
            .filter_map(|(i, &(column, power))| {
                let exponent = power - u32::from(derivative == Some(i));
                (exponent != 0).then(|| x[column].pow(exponent))
            })
            .reduce(|product, factor| product.mul(&factor))
            .unwrap_or_else(|| one.clone())
    }

    fn weighted(&self, q: &A) -> A {
        if self.time_power == 0 {
            self.coefficient.clone()
        } else {
            self.coefficient.mul(&q.pow(self.time_power))
        }
    }
}
