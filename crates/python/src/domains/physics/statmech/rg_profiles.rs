//! O(N), cubic, Gross–Neveu, and Landau–Potts loop profiles.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_statmech::rg::{critical, flow};

use crate::coerce::{Scalar, expressions};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Phi4Profile>()?;
    module.add_class::<GrossNeveuRg>()?;
    module.add_class::<PottsRg>()?;
    module.add_function(wrap_pyfunction!(on_profile, module)?)?;
    module.add_function(wrap_pyfunction!(cubic_profile, module)?)?;
    module.add_function(wrap_pyfunction!(gross_neveu, module)?)?;
    module.add_function(wrap_pyfunction!(potts, module)?)
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct Phi4Profile {
    beta: Vec<Expr>,
    gamma_phi: Expr,
    gamma_mass_squared: Expr,
}

#[pymethods]
impl Phi4Profile {
    #[getter]
    fn beta(&self) -> Vec<PyExpr> {
        expressions(self.beta.iter().cloned())
    }
    #[getter]
    fn gamma_phi(&self) -> PyExpr {
        PyExpr::from_expr(self.gamma_phi.clone())
    }
    #[getter]
    fn gamma_mass_squared(&self) -> PyExpr {
        PyExpr::from_expr(self.gamma_mass_squared.clone())
    }
    fn _repr_latex_(&self) -> String {
        let betas = format!(
            "({})",
            self.beta.iter().map(latex).collect::<Vec<_>>().join(", ")
        );
        inline_math(&format!(
            r"\begin{{aligned}}\boldsymbol{{\beta}} &={}\\ \gamma_\phi &={}\\ \gamma_{{m^2}} &={}\end{{aligned}}",
            betas,
            latex(&self.gamma_phi),
            latex(&self.gamma_mass_squared)
        ))
    }

    fn __repr__(&self) -> String {
        format!("Phi4Profile(couplings={})", self.beta.len())
    }
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct GrossNeveuRg(critical::GrossNeveuRg);

#[pymethods]
impl GrossNeveuRg {
    #[getter]
    fn beta(&self) -> PyExpr {
        PyExpr::from_expr(self.0.beta().clone())
    }
    #[getter]
    fn gamma_psi(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gamma_psi().clone())
    }
    #[getter]
    fn gamma_mass(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gamma_mass().clone())
    }
    #[getter]
    fn gamma_phi(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gamma_phi().clone())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\beta &={}\\ \gamma_\psi &={}\\ \gamma_m &={}\\ \gamma_\phi &={}\end{{aligned}}",
            latex(self.0.beta()),
            latex(self.0.gamma_psi()),
            latex(self.0.gamma_mass()),
            latex(self.0.gamma_phi())
        ))
    }

    fn __repr__(&self) -> String {
        format!("GrossNeveuRg(beta={})", self.0.beta())
    }
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct PottsRg(critical::PottsRg);

#[pymethods]
impl PottsRg {
    #[getter]
    fn beta(&self) -> PyExpr {
        PyExpr::from_expr(self.0.beta().clone())
    }
    #[getter]
    fn gamma_phi(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gamma_phi().clone())
    }
    #[getter]
    fn gamma_mass_squared(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gamma_mass_squared().clone())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\beta &={}\\ \gamma_\phi &={}\\ \gamma_{{m^2}} &={}\end{{aligned}}",
            latex(self.0.beta()),
            latex(self.0.gamma_phi()),
            latex(self.0.gamma_mass_squared())
        ))
    }

    fn __repr__(&self) -> String {
        format!("PottsRg(beta={})", self.0.beta())
    }
}

#[pyfunction]
fn on_profile(n: Scalar, u: Scalar, epsilon: Scalar) -> Phi4Profile {
    profile(flow::on_profile(&n.0, &u.0, &epsilon.0))
}

#[pyfunction]
fn cubic_profile(n: Scalar, u: Scalar, v: Scalar, epsilon: Scalar) -> Phi4Profile {
    profile(flow::cubic_profile(&n.0, &u.0, &v.0, &epsilon.0))
}

#[pyfunction]
#[pyo3(signature = (n, g, epsilon, *, order = 4))]
fn gross_neveu(n: Scalar, g: Scalar, epsilon: Scalar, order: u8) -> PyResult<GrossNeveuRg> {
    critical::gross_neveu(&n.0, &g.0, &epsilon.0, loop_order(order)?)
        .map(GrossNeveuRg)
        .map_err(symrs_error)
}

#[pyfunction]
#[pyo3(signature = (q, g, epsilon, *, order = 3))]
fn potts(q: Scalar, g: Scalar, epsilon: Scalar, order: u8) -> PyResult<PottsRg> {
    critical::potts(&q.0, &g.0, &epsilon.0, loop_order(order)?)
        .map(PottsRg)
        .map_err(symrs_error)
}

fn profile<const N: usize>(value: flow::Phi4Profile<N>) -> Phi4Profile {
    Phi4Profile {
        beta: Vec::from(value.beta),
        gamma_phi: value.gamma_phi,
        gamma_mass_squared: value.gamma_mass_squared,
    }
}

fn loop_order(order: u8) -> PyResult<critical::LoopOrder> {
    match order {
        1 => Ok(critical::LoopOrder::One),
        2 => Ok(critical::LoopOrder::Two),
        3 => Ok(critical::LoopOrder::Three),
        4 => Ok(critical::LoopOrder::Four),
        _ => Err(symrs_error("loop order must be between 1 and 4")),
    }
}
