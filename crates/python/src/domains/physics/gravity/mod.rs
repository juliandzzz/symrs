//! Bindings for black-hole, post-Newtonian, and cosmological perturbations.

use num_traits::One;
use pyo3::prelude::*;
use symrs_gravity::SecondOrderOde;

use crate::coerce::{Scalar, register_submodule};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};

mod bhpt;
mod cosmology;
mod pn_eft;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.gravity.bhpt", bhpt::register)?;
    register_submodule(module, "symrs.gravity.pn_eft", pn_eft::register)?;
    register_submodule(module, "symrs.gravity.cosmology", cosmology::register)
}

/// Coefficients of `second * y'' + first * y' + value * y = 0`.
#[pyclass(frozen, eq, name = "SecondOrderOde", module = "symrs.gravity.bhpt")]
#[derive(PartialEq, Eq)]
struct PySecondOrderOde(SecondOrderOde);

#[pymethods]
impl PySecondOrderOde {
    #[getter]
    fn second(&self) -> PyExpr {
        PyExpr::from_expr(self.0.second.clone())
    }

    #[getter]
    fn first(&self) -> PyExpr {
        PyExpr::from_expr(self.0.first.clone())
    }

    #[getter]
    fn value(&self) -> PyExpr {
        PyExpr::from_expr(self.0.value.clone())
    }

    /// Evaluate the left-hand side on a value, slope and curvature.
    fn residual(&self, value: Scalar, first: Scalar, second: Scalar) -> PyExpr {
        PyExpr::from_expr(self.0.residual(&value.0, &first.0, &second.0))
    }

    fn __repr__(&self) -> String {
        format!(
            "SecondOrderOde(second={}, first={}, value={})",
            self.0.second, self.0.first, self.0.value
        )
    }

    fn _repr_latex_(&self) -> String {
        let terms = [
            (&self.0.second, "y''"),
            (&self.0.first, "y'"),
            (&self.0.value, "y"),
        ]
        .into_iter()
        .filter(|(coefficient, _)| !coefficient.is_zero())
        .map(|(coefficient, term)| {
            if coefficient.as_rational().is_some_and(One::is_one) {
                term.to_owned()
            } else {
                format!(r"\left({}\right){term}", latex(coefficient))
            }
        })
        .collect::<Vec<_>>();
        let lhs = if terms.is_empty() {
            "0".to_owned()
        } else {
            terms.join("+")
        };
        inline_math(&format!("{lhs}=0"))
    }
}
