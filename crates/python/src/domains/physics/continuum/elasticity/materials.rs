//! Isotropic parameters, anisotropic stiffness families, and cubic acoustic modes.

use pyo3::prelude::*;
use symrs::math::PredicateDecision;
use symrs_continuum::elasticity as e;

use super::Stiffness;
use crate::coerce::{Scalar, expressions};
use crate::core::PyExpr;
use crate::core::assumptions::decide_property;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LameParameters>()?;
    module.add_class::<YoungPoissonParameters>()?;
    module.add_class::<CubicElasticity>()?;
    module.add_class::<TransverselyIsotropicElasticity>()?;
    module.add_class::<OrthotropicElasticity>()?;
    module.add_class::<CubicDirection>()?;
    module.add_class::<AcousticMode>()?;
    Ok(())
}

/// Lamé coefficients of an isotropic elastic solid.
#[pyclass(frozen, eq, module = "symrs.continuum.elasticity")]
#[derive(Clone, PartialEq)]
struct LameParameters(e::LameParameters);

#[pymethods]
impl LameParameters {
    #[new]
    fn new(lambda_: Scalar, mu: Scalar) -> Self {
        Self(e::LameParameters {
            lambda: lambda_.0,
            mu: mu.0,
        })
    }

    #[getter]
    fn lambda_(&self) -> PyExpr {
        PyExpr::from_expr(self.0.lambda.clone())
    }

    #[getter]
    fn mu(&self) -> PyExpr {
        PyExpr::from_expr(self.0.mu.clone())
    }

    fn stiffness(&self) -> Stiffness {
        Stiffness(self.0.stiffness())
    }

    fn to_young_poisson(&self) -> PyResult<YoungPoissonParameters> {
        self.0
            .to_young_poisson()
            .map(YoungPoissonParameters)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\lambda &= {}\\ \mu &= {}\end{{aligned}}",
            latex(&self.0.lambda),
            latex(&self.0.mu)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "LameParameters(lambda_={}, mu={})",
            self.0.lambda, self.0.mu
        )
    }
}

/// Young’s modulus and Poisson’s ratio.
#[pyclass(frozen, eq, module = "symrs.continuum.elasticity")]
#[derive(Clone, PartialEq)]
struct YoungPoissonParameters(e::YoungPoissonParameters);

#[pymethods]
impl YoungPoissonParameters {
    #[new]
    fn new(young_modulus: Scalar, poisson_ratio: Scalar) -> Self {
        Self(e::YoungPoissonParameters {
            young_modulus: young_modulus.0,
            poisson_ratio: poisson_ratio.0,
        })
    }

    #[getter]
    fn young_modulus(&self) -> PyExpr {
        PyExpr::from_expr(self.0.young_modulus.clone())
    }

    #[getter]
    fn poisson_ratio(&self) -> PyExpr {
        PyExpr::from_expr(self.0.poisson_ratio.clone())
    }

    fn to_lame(&self) -> PyResult<LameParameters> {
        self.0.to_lame().map(LameParameters).map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}E &= {}\\ \nu &= {}\end{{aligned}}",
            latex(&self.0.young_modulus),
            latex(&self.0.poisson_ratio)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "YoungPoissonParameters(young_modulus={}, poisson_ratio={})",
            self.0.young_modulus, self.0.poisson_ratio
        )
    }
}

/// Independent elastic stiffness constants of a cubic crystal.
#[pyclass(frozen, eq, module = "symrs.continuum.elasticity")]
#[derive(Clone, PartialEq)]
struct CubicElasticity(e::CubicElasticity);

#[pymethods]
impl CubicElasticity {
    #[new]
    fn new(c11: Scalar, c12: Scalar, c44: Scalar) -> Self {
        Self(e::CubicElasticity {
            c11: c11.0,
            c12: c12.0,
            c44: c44.0,
        })
    }

    #[getter]
    fn c11(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c11.clone())
    }

    #[getter]
    fn c12(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c12.clone())
    }

    #[getter]
    fn c44(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c44.clone())
    }

    fn stiffness(&self) -> Stiffness {
        Stiffness(self.0.stiffness())
    }

    fn born_margins(&self) -> Vec<PyExpr> {
        expressions(self.0.born_margins())
    }

    /// None means the sign of a stability margin could not be decided.
    ///
    /// Exact positivity first uses the kernel sign engine, then the Python
    /// symbol declarations (`positive=True`) that the kernel treats as opaque.
    fn born_stability(&self) -> PyResult<Option<bool>> {
        let mut undecided = false;
        for (margin, decision) in self
            .0
            .born_margins()
            .into_iter()
            .zip(self.0.born_margin_decisions().map_err(symrs_error)?)
        {
            match decision {
                PredicateDecision::True => {}
                PredicateDecision::False => return Ok(Some(false)),
                PredicateDecision::Unknown => match decide_property(&margin, "positive")? {
                    Some(true) => {}
                    Some(false) => return Ok(Some(false)),
                    None => undecided = true,
                },
            }
        }
        Ok(if undecided { None } else { Some(true) })
    }

    fn acoustic_modes(&self, direction: CubicDirection) -> Vec<AcousticMode> {
        self.0
            .acoustic_modes(direction.into())
            .into_iter()
            .map(AcousticMode)
            .collect()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}C_{{11}} &= {}\\ C_{{12}} &= {}\\ C_{{44}} &= {}\end{{aligned}}",
            latex(&self.0.c11),
            latex(&self.0.c12),
            latex(&self.0.c44)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "CubicElasticity(c11={}, c12={}, c44={})",
            self.0.c11, self.0.c12, self.0.c44
        )
    }
}

/// Hexagonal or transversely isotropic stiffness with symmetry axis z.
#[pyclass(frozen, eq, module = "symrs.continuum.elasticity")]
#[derive(Clone, PartialEq)]
struct TransverselyIsotropicElasticity(e::TransverselyIsotropicElasticity);

#[pymethods]
impl TransverselyIsotropicElasticity {
    #[new]
    fn new(c11: Scalar, c12: Scalar, c13: Scalar, c33: Scalar, c44: Scalar) -> Self {
        Self(e::TransverselyIsotropicElasticity {
            c11: c11.0,
            c12: c12.0,
            c13: c13.0,
            c33: c33.0,
            c44: c44.0,
        })
    }

    #[getter]
    fn c11(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c11.clone())
    }

    #[getter]
    fn c12(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c12.clone())
    }

    #[getter]
    fn c13(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c13.clone())
    }

    #[getter]
    fn c33(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c33.clone())
    }

    #[getter]
    fn c44(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c44.clone())
    }

    fn stiffness(&self) -> Stiffness {
        Stiffness(self.0.stiffness())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}C_{{11}} &= {}\\ C_{{12}} &= {}\\ C_{{13}} &= {}\\ C_{{33}} &= {}\\ C_{{44}} &= {}\end{{aligned}}",
            latex(&self.0.c11),
            latex(&self.0.c12),
            latex(&self.0.c13),
            latex(&self.0.c33),
            latex(&self.0.c44)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "TransverselyIsotropicElasticity(c11={}, c12={}, c13={}, c33={}, c44={})",
            self.0.c11, self.0.c12, self.0.c13, self.0.c33, self.0.c44
        )
    }
}

/// Orthorhombic or orthotropic stiffness in the principal axes.
#[pyclass(frozen, eq, module = "symrs.continuum.elasticity")]
#[derive(Clone, PartialEq)]
struct OrthotropicElasticity(e::OrthotropicElasticity);

#[pymethods]
impl OrthotropicElasticity {
    /// Normal (C11, C22, C33), cross (C12, C13, C23), and shear (C44, C55, C66).
    #[new]
    fn new(normal: [Scalar; 3], cross: [Scalar; 3], shear: [Scalar; 3]) -> Self {
        let [c11, c22, c33] = normal.map(|x| x.0);
        let [c12, c13, c23] = cross.map(|x| x.0);
        let [c44, c55, c66] = shear.map(|x| x.0);
        Self(e::OrthotropicElasticity {
            c11,
            c22,
            c33,
            c12,
            c13,
            c23,
            c44,
            c55,
            c66,
        })
    }

    #[getter]
    fn c11(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c11.clone())
    }

    #[getter]
    fn c22(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c22.clone())
    }

    #[getter]
    fn c33(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c33.clone())
    }

    #[getter]
    fn c12(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c12.clone())
    }

    #[getter]
    fn c13(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c13.clone())
    }

    #[getter]
    fn c23(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c23.clone())
    }

    #[getter]
    fn c44(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c44.clone())
    }

    #[getter]
    fn c55(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c55.clone())
    }

    #[getter]
    fn c66(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c66.clone())
    }

    fn stiffness(&self) -> Stiffness {
        Stiffness(self.0.stiffness())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}C_{{11}} &= {}\\ C_{{22}} &= {}\\ C_{{33}} &= {}\\ C_{{12}} &= {}\\ C_{{13}} &= {}\\ C_{{23}} &= {}\\ C_{{44}} &= {}\\ C_{{55}} &= {}\\ C_{{66}} &= {}\end{{aligned}}",
            latex(&self.0.c11),
            latex(&self.0.c22),
            latex(&self.0.c33),
            latex(&self.0.c12),
            latex(&self.0.c13),
            latex(&self.0.c23),
            latex(&self.0.c44),
            latex(&self.0.c55),
            latex(&self.0.c66)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "OrthotropicElasticity(c11={}, c22={}, c33={}, c12={}, c13={}, c23={}, c44={}, c55={}, c66={})",
            self.0.c11,
            self.0.c22,
            self.0.c33,
            self.0.c12,
            self.0.c13,
            self.0.c23,
            self.0.c44,
            self.0.c55,
            self.0.c66
        )
    }
}

/// High-symmetry directions in a cubic crystal.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    module = "symrs.continuum.elasticity"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum CubicDirection {
    D100,
    D110,
    D111,
}

#[pymethods]
impl CubicDirection {
    fn miller_indices(&self) -> Vec<i64> {
        e::CubicDirection::from(*self).miller_indices().to_vec()
    }
}

/// A Christoffel eigenvalue and integer polarization.
#[pyclass(frozen, eq, module = "symrs.continuum.elasticity")]
#[derive(Clone, PartialEq)]
struct AcousticMode(e::AcousticMode);

#[pymethods]
impl AcousticMode {
    #[getter]
    fn eigenvalue(&self) -> PyExpr {
        PyExpr::from_expr(self.0.eigenvalue.clone())
    }

    #[getter]
    fn polarization(&self) -> Vec<i64> {
        self.0.polarization.to_vec()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\lambda &= {}\\ \boldsymbol{{e}} &= {}\end{{aligned}}",
            latex(&self.0.eigenvalue),
            bmatrix(self.0.polarization.iter().map(|v| [v.to_string()]))
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "AcousticMode(eigenvalue={}, polarization={:?})",
            self.0.eigenvalue, self.0.polarization
        )
    }
}

impl From<CubicDirection> for e::CubicDirection {
    fn from(direction: CubicDirection) -> Self {
        match direction {
            CubicDirection::D100 => Self::D100,
            CubicDirection::D110 => Self::D110,
            CubicDirection::D111 => Self::D111,
        }
    }
}
