use num_rational::BigRational;

use super::super::Result as HomotopyResult;

pub(super) trait Scalar: Clone + PartialEq {
    type Error;

    fn zero_like(&self) -> Self;
    fn one_like(&self) -> Self;
    fn add(&self, rhs: &Self) -> Self;
    fn sub(&self, rhs: &Self) -> Self;
    fn mul(&self, rhs: &Self) -> Self;
    fn pow(&self, power: u32) -> Result<Self, Self::Error>;
    fn scale(&self, factor: u32) -> Self;
}

pub(super) struct Evaluator<A> {
    rows: Vec<Vec<Term<A>>>,
    imaginary_bend: A,
}

impl<A: Scalar> Evaluator<A> {
    pub(super) fn new(
        supports: &[Vec<Vec<u32>>],
        coefficients: &[Vec<BigRational>],
        powers: &[Vec<u32>],
        imaginary_bend: A,
        coefficient: impl Fn(&BigRational) -> HomotopyResult<A>,
    ) -> HomotopyResult<Self> {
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
                        symrs_core::check_cancelled()?;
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
                    .collect::<HomotopyResult<_>>()
            })
            .collect::<HomotopyResult<_>>()?;
        Ok(Self {
            rows,
            imaginary_bend,
        })
    }

    pub(super) fn values(&self, t: &A, x: &[A]) -> Result<Vec<A>, A::Error> {
        let one = t.one_like();
        let q = self.arc(t, &one);
        self.rows
            .iter()
            .map(|row| {
                row.iter().try_fold(t.zero_like(), |sum, term| {
                    let value = term.weighted(&q, &one)?.mul(&term.spatial(x, None, &one)?);
                    Ok(sum.add(&value))
                })
            })
            .collect()
    }

    pub(super) fn jacobian_into<'a>(
        &self,
        t: &A,
        x: &[A],
        gradients: impl Iterator<Item = &'a mut [A]>,
    ) -> Result<(), A::Error>
    where
        A: 'a,
    {
        let one = t.one_like();
        let q = self.arc(t, &one);
        for (row, gradient) in self.rows.iter().zip(gradients) {
            gradient.fill(t.zero_like());
            for term in row {
                let weighted = term.weighted(&q, &one)?;
                for (index, &(column, power)) in term.powers.iter().enumerate() {
                    let derivative =
                        weighted
                            .scale(power)
                            .mul(&term.spatial(x, Some(index), &one)?);
                    gradient[column] = gradient[column].add(&derivative);
                }
            }
        }
        Ok(())
    }

    pub(super) fn parameter_derivative(&self, t: &A, x: &[A]) -> Result<Vec<A>, A::Error> {
        let one = t.one_like();
        let q = self.arc(t, &one);
        let dq = one.add(&self.imaginary_bend.mul(&one.sub(&t.scale(2))));
        self.rows
            .iter()
            .map(|row| {
                let mut sum = t.zero_like();
                for term in row.iter().filter(|term| term.time_power != 0) {
                    let derivative = term
                        .coefficient
                        .scale(term.time_power)
                        .mul(&q.pow(term.time_power - 1)?);
                    sum = sum.add(&derivative.mul(&term.spatial(x, None, &one)?));
                }
                Ok(sum.mul(&dq))
            })
            .collect()
    }

    fn arc(&self, t: &A, one: &A) -> A {
        t.add(&self.imaginary_bend.mul(t).mul(&one.sub(t)))
    }
}

struct Term<A> {
    powers: Vec<(usize, u32)>,
    coefficient: A,
    time_power: u32,
}

impl<A: Scalar> Term<A> {
    fn spatial(&self, x: &[A], derivative: Option<usize>, one: &A) -> Result<A, A::Error> {
        let mut factors = self
            .powers
            .iter()
            .enumerate()
            .filter_map(|(i, &(column, power))| {
                let exponent = power - u32::from(derivative == Some(i));
                (exponent != 0).then(|| x[column].pow(exponent))
            });
        let Some(first) = factors.next() else {
            return Ok(one.clone());
        };
        factors.try_fold(first?, |product, factor| Ok(product.mul(&factor?)))
    }

    fn weighted(&self, q: &A, one: &A) -> Result<A, A::Error> {
        if self.time_power == 0 || q == one {
            Ok(self.coefficient.clone())
        } else {
            Ok(self.coefficient.mul(&q.pow(self.time_power)?))
        }
    }
}
