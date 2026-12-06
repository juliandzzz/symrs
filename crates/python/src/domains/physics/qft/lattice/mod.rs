//! Bindings for symbolic lattice gauge theory.

use num_rational::BigRational;
use num_traits::Zero;
use pyo3::prelude::*;
use symrs::Expr;

use super::fractions;
use crate::core::latex::latex;

mod chpt;
mod finite_volume;
mod haar;
mod hmc;
mod interop;
mod irreps;
mod perturbation;
mod quantization;
mod strong_coupling;
mod wick;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    chpt::register(module)?;
    finite_volume::register(module)?;
    haar::register(module)?;
    hmc::register(module)?;
    interop::register(module)?;
    irreps::register(module)?;
    perturbation::register(module)?;
    quantization::register(module)?;
    strong_coupling::register(module)?;
    wick::register(module)
}

fn polynomial_latex(variable: &str, coefficients: &[BigRational]) -> String {
    let variable = Expr::symbol(variable);
    let terms = coefficients
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(degree, c)| {
            let coefficient = Expr::from_normalized_rational(c.clone());
            if degree == 0 {
                coefficient
            } else {
                let power = Expr::pow(variable.clone(), degree)
                    .expect("positive integer power of a symbol");
                Expr::mul([coefficient, power])
            }
        });
    latex(&Expr::add(terms))
}
