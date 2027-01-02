//! Exact static dimensional analysis, similarity groups and changes of scale.

mod dimension;
mod inference;
mod quantity;

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::units::{self, BaseDimension, CharacteristicScale, Dimension, PiGroup};

use self::dimension::{PyBaseDimension, PyDimension};
use self::inference::{PyDimensionEnv, analysis_error};
use self::quantity::{PyQuantity, PyUnit};
use crate::coerce::{Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBaseDimension>()?;
    module.add_class::<PyDimension>()?;
    register_dimensions(module)?;
    module.add_class::<PyUnit>()?;
    module.add_class::<PyQuantity>()?;
    module.add_class::<PyPiGroup>()?;
    module.add_class::<PyCharacteristicScale>()?;
    inference::register(module)?;
    module.add_function(wrap_pyfunction!(buckingham_pi, module)?)?;
    module.add_function(wrap_pyfunction!(codata, module)?)?;
    module.add_function(wrap_pyfunction!(nondimensionalize, module)?)?;
    module.add_function(wrap_pyfunction!(restore_natural_units, module)?)
}

fn register_dimensions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("DIMENSIONLESS", PyDimension(Dimension::dimensionless()))?;
    for (name, base) in [
        ("LENGTH", BaseDimension::Length),
        ("MASS", BaseDimension::Mass),
        ("TIME", BaseDimension::Time),
        ("CURRENT", BaseDimension::ElectricCurrent),
        ("TEMPERATURE", BaseDimension::Temperature),
        ("AMOUNT", BaseDimension::AmountOfSubstance),
        ("LUMINOUS_INTENSITY", BaseDimension::LuminousIntensity),
    ] {
        module.add(name, PyDimension(Dimension::base(base)))?;
    }
    for (name, [length, mass, time]) in [
        ("AREA", [2, 0, 0]),
        ("VOLUME", [3, 0, 0]),
        ("SPEED", [1, 0, -1]),
        ("ACCELERATION", [1, 0, -2]),
        ("FORCE", [1, 1, -2]),
        ("ENERGY", [2, 1, -2]),
        ("POWER", [2, 1, -3]),
        ("PRESSURE", [-1, 1, -2]),
        ("FREQUENCY", [0, 0, -1]),
        ("VISCOSITY", [-1, 1, -1]),
    ] {
        let dimension = Dimension::new([length, mass, time, 0, 0, 0, 0]);
        module.add(name, PyDimension(dimension))?;
    }
    Ok(())
}

/// A dimensionless monomial, with integer powers in input order.
#[pyclass(frozen, eq, name = "PiGroup", module = "symrs.units")]
#[derive(Eq, PartialEq)]
struct PyPiGroup(PiGroup);

#[pymethods]
impl PyPiGroup {
    #[getter]
    fn exponents(&self) -> Vec<BigInt> {
        self.0.exponents.clone()
    }

    #[getter]
    fn expression(&self) -> PyExpr {
        PyExpr::from_expr(self.0.expression.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&latex(&self.0.expression))
    }
}

/// Recover an integer basis of dimensionless products of (expression, dimension) pairs.
#[pyfunction]
fn buckingham_pi(
    py: Python<'_>,
    variables: Vec<(Scalar, PyDimension)>,
) -> PyResult<Vec<PyPiGroup>> {
    py.detach(|| {
        let variables = variables
            .into_iter()
            .map(|(expr, dim)| (expr.0, dim.0))
            .collect::<Vec<_>>();
        units::buckingham_pi(&variables).map(|groups| groups.into_iter().map(PyPiGroup).collect())
    })
    .map_err(analysis_error)
}

/// A substitution variable = scale * scaled for a symbol or a scalar field.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "CharacteristicScale",
    module = "symrs.units"
)]
#[derive(Clone, Eq, PartialEq)]
struct PyCharacteristicScale(CharacteristicScale);

#[pymethods]
impl PyCharacteristicScale {
    #[new]
    fn new(variable: String, scaled: String, scale: Scalar) -> Self {
        Self(CharacteristicScale::new(variable, scaled, scale.0))
    }

    #[getter]
    fn variable(&self) -> &str {
        &self.0.variable
    }

    #[getter]
    fn scaled(&self) -> &str {
        &self.0.scaled
    }

    #[getter]
    fn scale(&self) -> PyExpr {
        PyExpr::from_expr(self.0.scale.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"{} = \left({}\right)\,{}",
            symbol_latex(self.variable()),
            latex(&self.0.scale),
            symbol_latex(self.scaled())
        ))
    }
}

fn scales_inner(scales: Vec<PyCharacteristicScale>) -> Vec<CharacteristicScale> {
    scales.into_iter().map(|scale| scale.0).collect()
}

/// Jointly transform (residual, residual scale) pairs, sharing dimension constraints.
#[pyfunction]
fn nondimensionalize(
    py: Python<'_>,
    residuals: Vec<(Scalar, Scalar)>,
    env: &PyDimensionEnv,
    scales: Vec<PyCharacteristicScale>,
) -> PyResult<Vec<PyExpr>> {
    env.analyze(py, |env| {
        let pairs = residuals
            .into_iter()
            .map(|(expr, scale)| (expr.0, scale.0))
            .collect::<Vec<_>>();
        units::nondimensionalize_system(&pairs, env, &scales_inner(scales))
    })
    .map(wrap_exprs)
}

/// Return a CODATA 2022 value in coherent SI or None for unknown names.
/// Set uncertainty=True for the absolute standard uncertainty (zero if exact).
#[pyfunction(signature = (name, *, uncertainty=false))]
fn codata(name: &str, uncertainty: bool) -> Option<PyQuantity> {
    if uncertainty {
        units::codata_uncertainty(name)
    } else {
        units::codata(name)
    }
    .map(PyQuantity)
}

/// Restore symbolic powers of suppressed physical constants to match a target dimension.
#[pyfunction]
fn restore_natural_units(
    py: Python<'_>,
    expr: Scalar,
    target: PyDimension,
    env: &PyDimensionEnv,
    constants: Vec<String>,
) -> PyResult<PyExpr> {
    env.analyze(py, |env| {
        let names = constants.iter().map(String::as_str).collect::<Vec<_>>();
        units::restore_natural_units(&expr.0, target.0, env, &names)
    })
    .map(PyExpr::from_expr)
}
