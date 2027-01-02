//! Fixed binary precision flow with exact decimal input and output.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};
use symrs_algebra::GaussianRational;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionReal, MAX_NUMERIC_RATIONAL_BITS,
};
use symrs_hep::flow::{
    GraphFlowError, LogBranch, MpBoundarySeed, MpFeynmanFlow, MpFlowSettings, MpIntegralEvaluator,
    MpLaurentSeries, MpMatrixJet, MpTransportedValues,
};
use symrs_hep::{IntegralId, SeedBounds};

use crate::core::float::{decimal_string, parse_decimal};
use crate::core::{PyExpr, Symbol};
use crate::numerics::PyComplexBall;
use crate::support::symrs_error;

use super::super::graph::{PyFeynmanGraph, gram_matrix};
use super::super::ibp::{PyIntegralFamily, integral_id, propagators};
use super::{PyDifferentialEquationSystem, PyEvaluationOptions};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMpLaurentSeries>()?;
    module.add_class::<PyMpBoundarySeed>()?;
    module.add_class::<PyMpIntegralEvaluator>()?;
    module.add_class::<PyMpFeynmanFlow>()
}

type DecimalComplex = (String, String);
type MpEvaluation = (Vec<PyMpLaurentSeries>, Vec<String>);
type MatrixOutput = Vec<Vec<Vec<PyComplexBall>>>;

struct DecimalInput(BigRational, BigRational);

impl<'a, 'py> FromPyObject<'a, 'py> for DecimalInput {
    type Error = PyErr;

    fn extract(value: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let value = value.as_any();
        if let Ok(parts) = value.cast::<PyTuple>() {
            let (real, imag) = parts.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
            return Ok(Self(
                checked_rational_component(&real)?,
                checked_rational_component(&imag)?,
            ));
        }
        Ok(Self(
            checked_rational_component(value)?,
            BigRational::from_integer(BigInt::from(0)),
        ))
    }
}

/// A multiprecision Laurent series with decimal string coefficients.
#[pyclass(frozen, name = "MpLaurentSeries", module = "symrs.hep")]
struct PyMpLaurentSeries {
    inner: MpLaurentSeries,
}

#[pymethods]
impl PyMpLaurentSeries {
    /// Accepts real decimal strings or pairs (real, imag) of decimal strings.
    /// Each part is rounded once to `precision_bits` fractional binary bits.
    #[new]
    fn new(min_power: i32, coefficients: Vec<DecimalInput>, precision_bits: u32) -> PyResult<Self> {
        let precision = BinaryPrecision::new(precision_bits).map_err(symrs_error)?;
        let coefficients = coefficients
            .into_iter()
            .map(|value| value.at_precision(precision))
            .collect::<PyResult<_>>()?;
        let inner = MpLaurentSeries::new(min_power, coefficients).map_err(symrs_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn precision_bits(&self) -> u32 {
        self.inner.precision().bits()
    }

    #[getter]
    fn min_power(&self) -> i32 {
        self.inner.min_power()
    }

    #[getter]
    fn max_power(&self) -> i32 {
        self.inner.max_power()
    }

    /// Exact (real, imag) decimal string pairs in increasing regulator power.
    #[getter]
    fn coefficients(&self) -> Vec<DecimalComplex> {
        self.inner
            .coefficients()
            .iter()
            .map(complex_decimal)
            .collect()
    }

    /// Exact (real, imag) decimal string pair; returns ("0", "0") outside the interval.
    fn coefficient(&self, power: i32) -> DecimalComplex {
        complex_decimal(&self.inner.coefficient(power))
    }
}

/// Multiprecision master values at a decimal complex coordinate.
#[pyclass(frozen, name = "MpBoundarySeed", module = "symrs.hep")]
pub(super) struct PyMpBoundarySeed {
    pub(super) inner: MpBoundarySeed,
}

#[pymethods]
impl PyMpBoundarySeed {
    /// Coordinate and Laurent series must have the same fractional binary precision.
    #[new]
    fn new(
        coordinate: DecimalInput,
        values: Vec<PyRef<'_, PyMpLaurentSeries>>,
        precision_bits: u32,
    ) -> PyResult<Self> {
        let precision = BinaryPrecision::new(precision_bits).map_err(symrs_error)?;
        let coordinate = coordinate.at_precision(precision)?;
        let values = values.iter().map(|value| value.inner.clone()).collect();
        let inner = MpBoundarySeed::new(coordinate, values).map_err(symrs_error)?;
        Ok(Self { inner })
    }

    /// Round a nonnegative decimal uncertainty outward, even below one grid unit.
    fn with_abs_error(&self, abs_error: &str) -> PyResult<Self> {
        let exact = checked_decimal(abs_error)?;
        if exact.is_negative() {
            return Err(PyValueError::new_err(
                "boundary uncertainty must be nonnegative",
            ));
        }
        let precision = self.inner.precision();
        let scale = BigInt::from(1) << precision.bits();
        let units = (&exact * &scale).ceil().to_integer();
        let error = HighPrecisionReal::from_rational(&BigRational::new(units, scale), precision)
            .map_err(symrs_error)?;
        let inner = self
            .inner
            .clone()
            .with_abs_error(error)
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn precision_bits(&self) -> u32 {
        self.inner.precision().bits()
    }

    /// Exact (real, imag) decimal string pair.
    #[getter]
    fn coordinate(&self) -> DecimalComplex {
        complex_decimal(self.inner.coordinate())
    }

    #[getter]
    fn values(&self) -> Vec<PyMpLaurentSeries> {
        series_output(self.inner.values().to_vec())
    }

    /// Exact decimal absolute error estimate, or None.
    #[getter]
    fn abs_error(&self) -> Option<String> {
        self.inner.abs_error().map(real_decimal)
    }
}

/// Compiled multiprecision connection for transport from a boundary point.
#[pyclass(frozen, name = "MpIntegralEvaluator", module = "symrs.hep")]
struct PyMpIntegralEvaluator {
    inner: MpIntegralEvaluator,
}

#[pymethods]
impl PyMpIntegralEvaluator {
    /// Compiles with at least 32 fractional binary bits.
    #[new]
    #[pyo3(signature = (system, precision_bits, options = None))]
    fn new(
        py: Python<'_>,
        system: &PyDifferentialEquationSystem,
        precision_bits: u32,
        options: Option<&PyEvaluationOptions>,
    ) -> PyResult<Self> {
        let precision = BinaryPrecision::new(precision_bits).map_err(symrs_error)?;
        let options = options.map_or_else(Default::default, |options| options.inner);
        let inner = py
            .detach(|| system.compile_mp_evaluator(precision, options))
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn precision_bits(&self) -> u32 {
        self.inner.precision().bits()
    }

    /// Transports a seed to a real decimal string or a (real, imag) string pair.
    /// Each error bounds all retained coefficients of one master, treating the stored
    /// dyadic boundary as exact unless supplied with an absolute uncertainty.
    fn evaluate(
        &self,
        py: Python<'_>,
        boundary: &PyMpBoundarySeed,
        destination: DecimalInput,
    ) -> PyResult<MpEvaluation> {
        let destination = destination.at_precision(self.inner.precision())?;
        let (values, errors) = py
            .detach(|| self.inner.evaluate(&boundary.inner, &destination))
            .map_err(symrs_error)?;
        Ok(evaluation_output(values, errors))
    }

    /// Certified matrix `U(destination, start)`, indexed by `[epsilon power][row][column]`.
    fn fundamental_matrix(
        &self,
        py: Python<'_>,
        start: DecimalInput,
        destination: DecimalInput,
    ) -> PyResult<MatrixOutput> {
        let start = start.at_precision(self.inner.precision())?;
        let destination = destination.at_precision(self.inner.precision())?;
        py.detach(|| self.inner.fundamental_matrix(&start, &destination))
            .map(matrix_output)
            .map_err(symrs_error)
    }

    /// Continue square ComplexBall coefficients for orders zero through epsilon_order.
    fn evaluate_matrix(
        &self,
        py: Python<'_>,
        initial_matrix: Vec<Vec<Vec<PyRef<'_, PyComplexBall>>>>,
        start: DecimalInput,
        destination: DecimalInput,
    ) -> PyResult<MatrixOutput> {
        let start = start.at_precision(self.inner.precision())?;
        let destination = destination.at_precision(self.inner.precision())?;
        let initial: MpMatrixJet = initial_matrix
            .into_iter()
            .map(|matrix| {
                matrix
                    .into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|entry| entry.as_ball().clone())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        py.detach(|| self.inner.evaluate_matrix(&initial, &start, &destination))
            .map(matrix_output)
            .map_err(symrs_error)
    }

    /// Certified H(z) exp(R log z), H(0)=I, on arg(z) in (-π,π] plus 2π winding.
    /// Coordinates are exact decimal or p/q strings, integers, Fractions, rational
    /// expressions, or (real, imaginary) pairs of these. The origin must be an exact pole.
    #[pyo3(signature = (singular_point, destination, *, winding = 0))]
    fn evaluate_frobenius_matrix(
        &self,
        py: Python<'_>,
        singular_point: &Bound<'_, PyAny>,
        destination: &Bound<'_, PyAny>,
        winding: i32,
    ) -> PyResult<MatrixOutput> {
        let start = rational_coordinate(singular_point)?;
        let destination = rational_coordinate(destination)?;
        py.detach(|| {
            self.inner.evaluate_frobenius_matrix_exact(
                &start,
                &destination,
                LogBranch::new(winding),
            )
        })
        .map(matrix_output)
        .map_err(symrs_error)
    }

    /// Enclose Phi_end(match_point)^-1 Phi_start(match_point) on the principal branches.
    /// Both origins and the shared match point use exact rational coordinates.
    fn connection_matrix(
        &self,
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        match_point: &Bound<'_, PyAny>,
    ) -> PyResult<MatrixOutput> {
        let start = rational_coordinate(start)?;
        let end = rational_coordinate(end)?;
        let matching = rational_coordinate(match_point)?;
        py.detach(|| self.inner.connection_matrix_exact(&start, &end, &matching))
            .map(matrix_output)
            .map_err(symrs_error)
    }

    /// Continues a Frobenius mode from a singular boundary on the principal branch.
    /// Errors include a numerical estimate for extraction of the singular mode.
    fn evaluate_frobenius(
        &self,
        py: Python<'_>,
        boundary: &PyMpBoundarySeed,
        exponent: &PyMpLaurentSeries,
        destination: DecimalInput,
    ) -> PyResult<MpEvaluation> {
        let destination = destination.at_precision(self.inner.precision())?;
        let (values, errors) = py
            .detach(|| {
                self.inner
                    .evaluate_frobenius(&boundary.inner, &exponent.inner, &destination)
            })
            .map_err(symrs_error)?;
        Ok(evaluation_output(values, errors))
    }
}

/// Multiprecision continuation of an IBP family in the supplied master basis.
#[pyclass(frozen, name = "MpFeynmanFlow", module = "symrs.hep")]
struct PyMpFeynmanFlow {
    inner: MpFeynmanFlow,
    precision: BinaryPrecision,
}

#[pymethods]
impl PyMpFeynmanFlow {
    /// Builds a flow in routed edge order followed by completion lines; None if scaleless.
    #[staticmethod]
    #[pyo3(signature = (graph, gram, parameter, epsilon, basis, precision_bits = 128, r_max = 3, s_max = 1, *, completion = None, dimension = "d", options = None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "Python signature exposes native graph and flow settings"
    )]
    fn from_graph(
        py: Python<'_>,
        graph: &PyFeynmanGraph,
        gram: &Bound<'_, PyAny>,
        parameter: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        basis: &Bound<'_, PyAny>,
        precision_bits: u32,
        r_max: u32,
        s_max: u32,
        completion: Option<&Bound<'_, PyAny>>,
        dimension: &str,
        options: Option<&PyEvaluationOptions>,
    ) -> PyResult<Option<Self>> {
        let gram = gram_matrix(gram)?;
        let completion = propagators(completion)?;
        let dimension = Symbol::new(dimension);
        let basis = flow_basis(basis)?;
        let settings = flow_settings(parameter, epsilon, precision_bits, r_max, s_max, options)?;
        let precision = settings.precision;
        let inner = py
            .detach(|| -> Result<_, GraphFlowError> {
                graph
                    .routed_ibp_family(gram, completion, dimension)?
                    .map(|family| MpFeynmanFlow::from_family(&family, &basis, settings))
                    .transpose()
                    .map_err(GraphFlowError::from)
            })
            .map_err(symrs_error)?;
        Ok(inner.map(|inner| Self { inner, precision }))
    }

    /// Derives and compiles the connection for an existing IBP family and master basis.
    #[staticmethod]
    #[pyo3(signature = (family, parameter, epsilon, basis, precision_bits = 128, r_max = 3, s_max = 1, *, options = None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "Python signature exposes native flow settings"
    )]
    fn from_family(
        py: Python<'_>,
        family: &PyIntegralFamily,
        parameter: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        basis: &Bound<'_, PyAny>,
        precision_bits: u32,
        r_max: u32,
        s_max: u32,
        options: Option<&PyEvaluationOptions>,
    ) -> PyResult<Self> {
        let basis = flow_basis(basis)?;
        let settings = flow_settings(parameter, epsilon, precision_bits, r_max, s_max, options)?;
        let precision = settings.precision;
        let inner = py
            .detach(|| MpFeynmanFlow::from_family(&family.inner, &basis, settings))
            .map_err(symrs_error)?;
        Ok(Self { inner, precision })
    }

    /// Compiles auxiliary-mass flow for a family whose physical squared masses already include z.
    #[staticmethod]
    #[pyo3(signature = (family, z, epsilon, basis, precision_bits = 128, r_max = 3, s_max = 1, *, options = None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "Python signature exposes native flow settings"
    )]
    fn from_shifted_family(
        py: Python<'_>,
        family: &PyIntegralFamily,
        z: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        basis: &Bound<'_, PyAny>,
        precision_bits: u32,
        r_max: u32,
        s_max: u32,
        options: Option<&PyEvaluationOptions>,
    ) -> PyResult<Self> {
        let basis = flow_basis(basis)?;
        let settings = flow_settings(z, epsilon, precision_bits, r_max, s_max, options)?;
        let precision = settings.precision;
        let inner = py
            .detach(|| MpFeynmanFlow::from_shifted_family(&family.inner, &basis, settings))
            .map_err(symrs_error)?;
        Ok(Self { inner, precision })
    }

    /// Integral powers in master order, the order used by boundary seeds and results.
    #[getter]
    fn basis(&self) -> Vec<Vec<i32>> {
        self.inner
            .basis()
            .iter()
            .map(|id| id.powers().to_vec())
            .collect()
    }

    /// Continues a regular boundary to one destination, with estimated errors in basis order.
    fn evaluate(
        &self,
        py: Python<'_>,
        seed: &PyMpBoundarySeed,
        destination: DecimalInput,
    ) -> PyResult<MpEvaluation> {
        py.detach(|| {
            let destination = destination.at_precision(self.precision)?;
            let (values, errors) = self
                .inner
                .evaluate(&seed.inner, &destination)
                .map_err(symrs_error)?;
            Ok(evaluation_output(values, errors))
        })
    }

    /// Continues one regular boundary independently to destinations in input order.
    fn evaluate_many(
        &self,
        py: Python<'_>,
        seed: &PyMpBoundarySeed,
        destinations: Vec<DecimalInput>,
    ) -> PyResult<Vec<MpEvaluation>> {
        crate::support::cancel::run_detach(py, || {
            let destinations = destinations
                .into_iter()
                .map(|destination| destination.at_precision(self.precision))
                .collect::<PyResult<Vec<_>>>()?;
            let results = self
                .inner
                .evaluate_many(&seed.inner, &destinations)
                .map_err(symrs_error)?;
            Ok(results
                .into_iter()
                .map(|(values, errors)| evaluation_output(values, errors))
                .collect())
        })
    }
}

fn flow_basis(value: &Bound<'_, PyAny>) -> PyResult<Vec<IntegralId>> {
    value
        .try_iter()?
        .map(|item| integral_id(&item?).map(IntegralId::new))
        .collect()
}

fn flow_settings(
    parameter: &Bound<'_, PyAny>,
    epsilon: &Bound<'_, PyAny>,
    precision_bits: u32,
    r_max: u32,
    s_max: u32,
    options: Option<&PyEvaluationOptions>,
) -> PyResult<MpFlowSettings> {
    Ok(MpFlowSettings {
        parameter: PyExpr::coerce_symbol(parameter)?,
        epsilon: PyExpr::coerce_symbol(epsilon)?,
        bounds: SeedBounds::new(r_max, s_max),
        precision: BinaryPrecision::new(precision_bits).map_err(symrs_error)?,
        evaluation: options.map_or_else(Default::default, |options| options.inner),
    })
}

impl DecimalInput {
    fn at_precision(self, precision: BinaryPrecision) -> PyResult<HighPrecisionComplex> {
        HighPrecisionComplex::new(
            HighPrecisionReal::from_rational(&self.0, precision).map_err(symrs_error)?,
            HighPrecisionReal::from_rational(&self.1, precision).map_err(symrs_error)?,
        )
        .map_err(symrs_error)
    }
}

fn rational_coordinate(value: &Bound<'_, PyAny>) -> PyResult<GaussianRational> {
    let point = if let Ok(parts) = value.cast::<PyTuple>() {
        let (real, imag) = parts.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
        GaussianRational::new(rational_component(&real)?, rational_component(&imag)?)
    } else {
        GaussianRational::from_rational(rational_component(value)?)
    };
    point.map_err(symrs_error)
}

fn rational_component(value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
    let Ok(text) = value.cast::<PyString>() else {
        return crate::coerce::rational(value);
    };
    let text = text.extract::<String>()?;
    if text.contains('/') {
        return text.trim().parse::<BigRational>().map_err(|_| {
            PyValueError::new_err("expected a rational p/q with a nonzero denominator")
        });
    }
    parse_decimal(&text)
}

fn checked_rational_component(value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
    let Ok(text) = value.cast::<PyString>() else {
        return crate::coerce::rational(value);
    };
    let text = text.extract::<String>()?;
    let trimmed = text.trim();
    if trimmed.contains('/') {
        if trimmed.len() > MAX_NUMERIC_RATIONAL_BITS as usize {
            return Err(PyValueError::new_err("rational input is too long"));
        }
        return trimmed.parse::<BigRational>().map_err(|_| {
            PyValueError::new_err("expected a rational p/q with a nonzero denominator")
        });
    }
    checked_decimal(trimmed)
}

fn checked_decimal(text: &str) -> PyResult<BigRational> {
    // The fixed-grid APIs reject oversized input before decimal expansion.
    let limit = MAX_NUMERIC_RATIONAL_BITS as usize;
    let text = text.trim();
    if text.len() > limit
        || text.split_once(['e', 'E']).is_some_and(|(_, exponent)| {
            !exponent
                .parse::<i64>()
                .is_ok_and(|value| value.unsigned_abs() <= limit as u64)
        })
    {
        return Err(PyValueError::new_err(
            "decimal input is too long or its exponent is out of range",
        ));
    }
    parse_decimal(text)
}

fn real_decimal(value: &HighPrecisionReal) -> String {
    decimal_string(&value.to_rational(), value.precision().bits() as usize)
}

fn complex_decimal(value: &HighPrecisionComplex) -> DecimalComplex {
    (real_decimal(value.real()), real_decimal(value.imaginary()))
}

fn series_output(values: MpTransportedValues) -> Vec<PyMpLaurentSeries> {
    values
        .into_iter()
        .map(|inner| PyMpLaurentSeries { inner })
        .collect()
}

fn matrix_output(values: MpMatrixJet) -> MatrixOutput {
    values
        .into_iter()
        .map(|matrix| {
            matrix
                .into_iter()
                .map(|row| row.into_iter().map(PyComplexBall::from).collect())
                .collect()
        })
        .collect()
}

fn evaluation_output(values: MpTransportedValues, errors: Vec<HighPrecisionReal>) -> MpEvaluation {
    (
        series_output(values),
        errors.iter().map(real_decimal).collect(),
    )
}
