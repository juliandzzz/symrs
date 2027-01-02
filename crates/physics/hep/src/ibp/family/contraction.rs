//! Momentum contraction of family lines into scalar-product base forms.

use symrs_algebra::{RationalFunction, RationalFunctionError};

use super::construction::IntegralFamily;
use super::{ScalarProduct, integer};

impl IntegralFamily {
    pub(crate) fn contraction(
        &self,
        line_index: usize,
        loop_index: usize,
        momentum: Momentum,
    ) -> Result<LinearForm, RationalFunctionError> {
        let line = &self.lines[line_index];
        let mut form = LinearForm::zero(self.base_line_count());
        for (other, coefficient) in line.loop_matrix[loop_index].iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let factor = integer(2).mul(coefficient)?;
            let scalar_product = match momentum {
                Momentum::Loop(target) => ScalarProduct::loop_loop(other, target),
                Momentum::External(target) => ScalarProduct::loop_external(other, target),
            };
            let (expansion, constant) = self.scalar_product_expansion(scalar_product);
            form.add_scalar_product(&factor, &expansion, &constant)?;
        }
        for external in 0..self.external_count {
            let coefficient = &line.external_matrix[loop_index][external];
            if coefficient.is_zero() {
                continue;
            }
            let factor = integer(2).mul(coefficient)?;
            match momentum {
                Momentum::Loop(target) => {
                    let (expansion, constant) = self
                        .scalar_product_expansion(ScalarProduct::loop_external(target, external));
                    form.add_scalar_product(&factor, &expansion, &constant)?;
                }
                Momentum::External(target) => {
                    let product = &self.external_products[external][target];
                    form.constant = form.constant.add(&factor.mul(product)?)?;
                }
            }
        }
        Ok(form)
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
    ) -> Result<(), RationalFunctionError> {
        for (target, coefficient) in self.coefficients.iter_mut().zip(expansion) {
            *target = target.add(&factor.mul(coefficient)?)?;
        }
        self.constant = self.constant.add(&factor.mul(constant)?)?;
        Ok(())
    }
}
