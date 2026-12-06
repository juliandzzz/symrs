//! Momentum contraction of family lines into scalar-product base forms.

use symrs_algebra::RationalFunction;

use super::construction::IntegralFamily;
use super::{ScalarProduct, integer};
use crate::ibp::linear;

impl IntegralFamily {
    pub(crate) fn contraction(
        &self,
        line_index: usize,
        loop_index: usize,
        momentum: Momentum,
    ) -> LinearForm {
        let line = &self.lines[line_index];
        let mut form = LinearForm::zero(self.base_line_count());
        for (other, coefficient) in line.loop_matrix[loop_index].iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let factor = linear::mul(&integer(2), coefficient);
            let scalar_product = match momentum {
                Momentum::Loop(target) => ScalarProduct::loop_loop(other, target),
                Momentum::External(target) => ScalarProduct::loop_external(other, target),
            };
            let (expansion, constant) = self.scalar_product_expansion(scalar_product);
            form.add_scalar_product(&factor, &expansion, &constant);
        }
        for external in 0..self.external_count {
            let coefficient = line.external_matrix[loop_index][external].clone();
            if coefficient.is_zero() {
                continue;
            }
            let factor = linear::mul(&integer(2), &coefficient);
            match momentum {
                Momentum::Loop(target) => {
                    let (expansion, constant) = self
                        .scalar_product_expansion(ScalarProduct::loop_external(target, external));
                    form.add_scalar_product(&factor, &expansion, &constant);
                }
                Momentum::External(target) => {
                    let product = self.external_products[external][target].clone();
                    form.constant = linear::add(&form.constant, &linear::mul(&factor, &product));
                }
            }
        }
        form
    }
}

/// A vector of external momenta used to enumerate IBP identities.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Momentum {
    Loop(usize),
    External(usize),
}

pub(crate) struct LinearForm {
    pub(crate) coefficients: Vec<RationalFunction>,
    pub(crate) constant: RationalFunction,
}

impl LinearForm {
    fn zero(size: usize) -> Self {
        Self {
            coefficients: vec![RationalFunction::zero(); size],
            constant: RationalFunction::zero(),
        }
    }

    fn add_scalar_product(
        &mut self,
        factor: &RationalFunction,
        expansion: &[RationalFunction],
        constant: &RationalFunction,
    ) {
        for (target, coefficient) in self.coefficients.iter_mut().zip(expansion) {
            let term = linear::mul(factor, coefficient);
            *target = linear::add(target, &term);
        }
        self.constant = linear::add(&self.constant, &linear::mul(factor, constant));
    }
}
