//! Scalar products, propagators, and their denominator-line expansion.

use symrs_algebra::RationalFunction;

use super::error::IntegralFamilyError;
use super::{fraction, integer};

use crate::ibp::linear;

/// One scalar product that a family can express through its denominators.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ScalarProduct {
    /// `l_first . l_second` with `first <= second`.
    LoopLoop { first: usize, second: usize },
    /// `l_loop . p_external`.
    LoopExternal {
        loop_index: usize,
        external_index: usize,
    },
}

impl ScalarProduct {
    /// Creates a loop-loop scalar product in canonical order.
    pub fn loop_loop(first: usize, second: usize) -> Self {
        let (first, second) = if first <= second {
            (first, second)
        } else {
            (second, first)
        };
        Self::LoopLoop { first, second }
    }

    /// Creates a loop-external scalar product.
    pub fn loop_external(loop_index: usize, external_index: usize) -> Self {
        Self::LoopExternal {
            loop_index,
            external_index,
        }
    }
}

/// The typed definition of an ordered integral-family line.
#[derive(Clone, Copy, Debug)]
pub enum Denominator<'a> {
    /// Square of a linear combination of loop and external momenta, minus its mass squared.
    Quadratic {
        loops: &'a [RationalFunction],
        externals: &'a [RationalFunction],
        mass_squared: &'a RationalFunction,
    },
    /// A line defined directly by a scalar product.
    ScalarProduct(ScalarProduct),
}

/// A quadratic propagator `(sum c_i l_i + sum d_j p_j)^2 - m^2`.
#[derive(Clone, Debug)]
pub struct Propagator {
    loop_coefficients: Vec<RationalFunction>,
    external_coefficients: Vec<RationalFunction>,
    mass_squared: RationalFunction,
}

impl Propagator {
    /// Creates a propagator from its loop and external momentum coefficients.
    pub fn new(
        loop_coefficients: Vec<RationalFunction>,
        external_coefficients: Vec<RationalFunction>,
        mass_squared: RationalFunction,
    ) -> Self {
        Self {
            loop_coefficients,
            external_coefficients,
            mass_squared,
        }
    }

    /// Creates a massless propagator.
    pub fn massless(
        loop_coefficients: Vec<RationalFunction>,
        external_coefficients: Vec<RationalFunction>,
    ) -> Self {
        Self::new(
            loop_coefficients,
            external_coefficients,
            RationalFunction::zero(),
        )
    }

    pub(super) fn line(
        &self,
        loop_count: usize,
        external_products: &[Vec<RationalFunction>],
    ) -> Line {
        let external_count = external_products.len();
        let mut loop_matrix = vec![vec![RationalFunction::zero(); loop_count]; loop_count];
        for first in 0..loop_count {
            for second in 0..loop_count {
                loop_matrix[first][second] = linear::mul(
                    &self.loop_coefficients[first],
                    &self.loop_coefficients[second],
                );
            }
        }
        let mut external_matrix = vec![vec![RationalFunction::zero(); external_count]; loop_count];
        for loop_index in 0..loop_count {
            for external_index in 0..external_count {
                external_matrix[loop_index][external_index] = linear::mul(
                    &self.loop_coefficients[loop_index],
                    &self.external_coefficients[external_index],
                );
            }
        }
        let mut constant = RationalFunction::zero();
        for first in 0..external_count {
            for second in 0..external_count {
                let product = linear::mul(
                    &self.external_coefficients[first],
                    &self.external_coefficients[second],
                );
                let term = linear::mul(&product, &external_products[first][second]);
                constant = linear::add(&constant, &term);
            }
        }
        Line {
            loop_matrix,
            external_matrix,
            mass_squared: self.mass_squared.clone(),
            constant,
            scalar_product: false,
            definition: LineDefinition::Square {
                loops: self.loop_coefficients.clone(),
                externals: self.external_coefficients.clone(),
            },
        }
    }

    pub(super) fn validate(
        &self,
        loop_count: usize,
        external_count: usize,
    ) -> Result<(), IntegralFamilyError> {
        if self.loop_coefficients.len() != loop_count {
            return Err(IntegralFamilyError::LoopCoefficientCount {
                expected: loop_count,
                found: self.loop_coefficients.len(),
            });
        }
        if self.external_coefficients.len() != external_count {
            return Err(IntegralFamilyError::ExternalCoefficientCount {
                expected: external_count,
                found: self.external_coefficients.len(),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(super) struct Line {
    pub(super) loop_matrix: Vec<Vec<RationalFunction>>,
    pub(super) external_matrix: Vec<Vec<RationalFunction>>,
    pub(super) mass_squared: RationalFunction,
    pub(super) constant: RationalFunction,
    pub(super) scalar_product: bool,
    pub(super) definition: LineDefinition,
}

#[derive(Clone, Debug)]
pub(super) enum LineDefinition {
    Square {
        loops: Vec<RationalFunction>,
        externals: Vec<RationalFunction>,
    },
    ScalarProduct(ScalarProduct),
}

impl Line {
    pub(super) fn from_scalar_product(
        scalar_product: ScalarProduct,
        loop_count: usize,
        external_count: usize,
    ) -> Self {
        let mut loop_matrix = vec![vec![RationalFunction::zero(); loop_count]; loop_count];
        let mut external_matrix = vec![vec![RationalFunction::zero(); external_count]; loop_count];
        match scalar_product {
            ScalarProduct::LoopLoop { first, second } => {
                if first == second {
                    loop_matrix[first][first] = RationalFunction::one();
                } else {
                    loop_matrix[first][second] = fraction(1, 2);
                    loop_matrix[second][first] = fraction(1, 2);
                }
            }
            ScalarProduct::LoopExternal {
                loop_index,
                external_index,
            } => external_matrix[loop_index][external_index] = fraction(1, 2),
        }
        Self {
            loop_matrix,
            external_matrix,
            mass_squared: RationalFunction::zero(),
            constant: RationalFunction::zero(),
            scalar_product: true,
            definition: LineDefinition::ScalarProduct(scalar_product),
        }
    }

    pub(super) fn quadratic_coefficient(&self, scalar_product: ScalarProduct) -> RationalFunction {
        match scalar_product {
            ScalarProduct::LoopLoop { first, second } => {
                if first == second {
                    self.loop_matrix[first][second].clone()
                } else {
                    linear::mul(&integer(2), &self.loop_matrix[first][second])
                }
            }
            ScalarProduct::LoopExternal {
                loop_index,
                external_index,
            } => linear::mul(
                &integer(2),
                &self.external_matrix[loop_index][external_index],
            ),
        }
    }
}
