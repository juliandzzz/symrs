//! Spinor-helicity algebra, Berends–Giele recursion, and DDM color metrics.

mod brackets;

use num_bigint::BigInt;
use num_complex::Complex64 as PythonComplex;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyString};
use symrs_algebra::modular::Zp64;
use symrs_hep::flow::Complex64;
use symrs_hep::spinor::{
    self, ComplexField, DdmColorMetric, Helicity, RationalField, SpinorError, SpinorField,
    SpinorKinematics, SpinorPair,
};

use crate::coerce::fraction;
use crate::core::PyExpr;
use crate::support::symrs_error;

use super::color::PyGaugeGroup;
use brackets::{PyBracketPolynomial, PyParkeTaylorAmplitude};

/// Registers the spinor-helicity API on `symrs.hep`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    brackets::register(module)?;
    module.add_class::<PySpinorKinematics>()?;
    module.add_class::<PyDdmColorMetric>()?;
    module.add_function(wrap_pyfunction!(gluon_amplitude, module)?)?;
    module.add_function(wrap_pyfunction!(quark_gluon_amplitude, module)?)?;
    module.add_function(wrap_pyfunction!(gluon_gauge_invariant, module)?)?;
    Ok(())
}

/// Validated momentum-conserving on-shell kinematics over one scalar field.
#[pyclass(frozen, name = "SpinorKinematics", module = "symrs.hep")]
struct PySpinorKinematics(Kinematics);

enum Kinematics {
    Complex(SpinorKinematics<ComplexField>),
    Rational(SpinorKinematics<RationalField>),
    Modular(SpinorKinematics<Zp64>),
}

macro_rules! with_point {
    ($kinematics:expr, |$point:ident| $body:expr) => {
        match &($kinematics).0 {
            Kinematics::Complex($point) => $body,
            Kinematics::Rational($point) => $body,
            Kinematics::Modular($point) => $body,
        }
    };
}

#[pymethods]
impl PySpinorKinematics {
    /// Validate supplied complex spinor pairs `(lambda, lambda_tilde)` by leg.
    #[staticmethod]
    fn from_spinors_complex(py: Python<'_>, spinors: Vec<InputPair<'_>>) -> PyResult<Self> {
        from_spinors(py, ComplexField, spinors)
            .map(Kinematics::Complex)
            .map(Self)
    }

    /// Validate supplied exact rational spinor pairs by leg.
    #[staticmethod]
    fn from_spinors_rational(py: Python<'_>, spinors: Vec<InputPair<'_>>) -> PyResult<Self> {
        from_spinors(py, RationalField, spinors)
            .map(Kinematics::Rational)
            .map(Self)
    }

    /// Validate supplied modular spinor pairs with integer entries.
    #[staticmethod]
    fn from_spinors_modular(
        py: Python<'_>,
        prime: u64,
        spinors: Vec<InputPair<'_>>,
    ) -> PyResult<Self> {
        from_spinors(py, modular_field(prime)?, spinors)
            .map(Kinematics::Modular)
            .map(Self)
    }

    /// Construct complex kinematics from cyclic momentum twistors.
    #[staticmethod]
    fn from_twistors_complex(py: Python<'_>, twistors: Vec<InputTwistor<'_>>) -> PyResult<Self> {
        from_twistors(py, ComplexField, twistors)
            .map(Kinematics::Complex)
            .map(Self)
    }

    /// Construct exact rational kinematics from cyclic momentum twistors.
    #[staticmethod]
    fn from_twistors_rational(py: Python<'_>, twistors: Vec<InputTwistor<'_>>) -> PyResult<Self> {
        from_twistors(py, RationalField, twistors)
            .map(Kinematics::Rational)
            .map(Self)
    }

    /// Construct modular kinematics from cyclic momentum twistors with integer entries.
    #[staticmethod]
    fn from_twistors_modular(
        py: Python<'_>,
        prime: u64,
        twistors: Vec<InputTwistor<'_>>,
    ) -> PyResult<Self> {
        from_twistors(py, modular_field(prime)?, twistors)
            .map(Kinematics::Modular)
            .map(Self)
    }

    /// Generate a reproducible complex momentum-twistor sample.
    #[staticmethod]
    fn generate_complex(py: Python<'_>, n: usize, seed: u64) -> PyResult<Self> {
        py.detach(|| SpinorKinematics::generate(ComplexField, n, seed))
            .map(Kinematics::Complex)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Generate a reproducible exact rational momentum-twistor sample.
    #[staticmethod]
    fn generate_rational(py: Python<'_>, n: usize, seed: u64) -> PyResult<Self> {
        py.detach(|| SpinorKinematics::generate(RationalField, n, seed))
            .map(Kinematics::Rational)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Generate a reproducible modular momentum-twistor sample.
    #[staticmethod]
    fn generate_modular(py: Python<'_>, prime: u64, n: usize, seed: u64) -> PyResult<Self> {
        let field = modular_field(prime)?;
        py.detach(|| SpinorKinematics::generate(field, n, seed))
            .map(Kinematics::Modular)
            .map(Self)
            .map_err(symrs_error)
    }

    /// The scalar domain: "complex", "rational", or "modular".
    #[getter]
    fn field(&self) -> &'static str {
        match self.0 {
            Kinematics::Complex(_) => "complex",
            Kinematics::Rational(_) => "rational",
            Kinematics::Modular(_) => "modular",
        }
    }

    /// The modulus for modular kinematics, or None in characteristic zero.
    #[getter]
    fn prime(&self) -> Option<u64> {
        match &self.0 {
            Kinematics::Modular(point) => Some(point.field().characteristic()),
            _ => None,
        }
    }

    /// The `(lambda, lambda_tilde)` spinor pairs in zero-based leg order.
    #[getter]
    fn legs(&self, py: Python<'_>) -> PyResult<Vec<OutputMatrix>> {
        with_point!(self, |point| point
            .legs()
            .iter()
            .map(|pair| {
                let field = point.field();
                Ok((
                    write_vector(field, py, pair.lambda())?,
                    write_vector(field, py, pair.lambda_tilde())?,
                ))
            })
            .collect())
    }

    /// The row-major momentum bispinor for one leg.
    fn momentum(&self, py: Python<'_>, leg: usize) -> PyResult<OutputMatrix> {
        with_point!(self, |point| write_matrix(
            point.field(),
            py,
            point.momentum(leg)
        ))
    }

    /// Evaluate the oriented angle bracket for two legs.
    fn angle(&self, py: Python<'_>, i: usize, j: usize) -> PyResult<Py<PyAny>> {
        with_point!(self, |point| write_scalar(
            point.field(),
            py,
            point.angle(i, j)
        ))
    }

    /// Evaluate the oriented square bracket for two legs.
    fn square(&self, py: Python<'_>, i: usize, j: usize) -> PyResult<Py<PyAny>> {
        with_point!(self, |point| write_scalar(
            point.field(),
            py,
            point.square(i, j)
        ))
    }

    /// Evaluate `angle(i,j) * square(j,i)`.
    fn mandelstam(&self, py: Python<'_>, i: usize, j: usize) -> PyResult<Py<PyAny>> {
        with_point!(self, |point| write_scalar(
            point.field(),
            py,
            point.mandelstam(i, j)
        ))
    }

    /// Evaluate an exact bracket polynomial in this point's domain.
    fn evaluate_polynomial(
        &self,
        py: Python<'_>,
        poly: &PyBracketPolynomial,
    ) -> PyResult<Py<PyAny>> {
        with_point!(self, |point| {
            let result = py.detach(|| point.evaluate_polynomial(poly.as_polynomial()));
            write_scalar(point.field(), py, result)
        })
    }

    /// Evaluate a Parke–Taylor amplitude with its overall `i` removed.
    fn evaluate_parke_taylor_reduced(
        &self,
        py: Python<'_>,
        pt: &PyParkeTaylorAmplitude,
    ) -> PyResult<Py<PyAny>> {
        with_point!(self, |point| {
            let result = py.detach(|| point.evaluate_parke_taylor_reduced(pt.as_amplitude()));
            write_scalar(point.field(), py, result)
        })
    }

    /// Evaluate a Parke–Taylor amplitude including its `i` phase, over complex kinematics only.
    fn evaluate_parke_taylor(
        &self,
        py: Python<'_>,
        pt: &PyParkeTaylorAmplitude,
    ) -> PyResult<PythonComplex> {
        let point = self.complex_point()?;
        py.detach(|| point.evaluate_parke_taylor(pt.as_amplitude()))
            .map(to_python_complex)
            .map_err(symrs_error)
    }

    /// Polarization bispinor divided by `sqrt(2)`; None selects a nonsingular reference.
    #[pyo3(signature = (leg, helicity, reference=None))]
    fn reduced_polarization(
        &self,
        py: Python<'_>,
        leg: usize,
        helicity: &Bound<'_, PyAny>,
        reference: Option<InputPair<'_>>,
    ) -> PyResult<OutputMatrix> {
        let helicity = read_helicity(helicity)?;
        with_point!(self, |point| {
            let field = point.field();
            let reference = reference.map(|value| read_pair(field, value)).transpose()?;
            write_matrix(
                field,
                py,
                spinor::reduced_polarization(point, leg, helicity, reference.as_ref()),
            )
        })
    }
}

impl PySpinorKinematics {
    fn complex_point(&self) -> PyResult<&SpinorKinematics<ComplexField>> {
        match &self.0 {
            Kinematics::Complex(point) => Ok(point),
            _ => Err(PyValueError::new_err(
                "this evaluation requires complex spinor kinematics",
            )),
        }
    }
}

/// Color-ordered gluon tree amplitude divided by `i g^(n-2)`.
/// Helicity signs and optional reference spinor pairs are indexed by leg.
#[pyfunction]
#[pyo3(signature = (kinematics, order, helicities, references=None))]
fn gluon_amplitude(
    py: Python<'_>,
    kinematics: &PySpinorKinematics,
    order: Vec<usize>,
    helicities: Vec<Bound<'_, PyAny>>,
    references: Option<Vec<InputPair<'_>>>,
) -> PyResult<Py<PyAny>> {
    let helicities = read_helicities(&helicities)?;
    with_point!(kinematics, |point| {
        let field = point.field();
        let references = references
            .map(|pairs| read_pairs(field, pairs))
            .transpose()?;
        let result = py
            .detach(|| spinor::gluon_amplitude(point, &order, &helicities, references.as_deref()));
        write_scalar(field, py, result)
    })
}

/// Color-ordered quark–gluon tree amplitude divided by `i g^(n-2)`.
/// The first and last labels of `order` are the outgoing quark and antiquark.
#[pyfunction]
#[pyo3(signature = (kinematics, order, helicities, references=None))]
fn quark_gluon_amplitude(
    py: Python<'_>,
    kinematics: &PySpinorKinematics,
    order: Vec<usize>,
    helicities: Vec<Bound<'_, PyAny>>,
    references: Option<Vec<InputPair<'_>>>,
) -> PyResult<Py<PyAny>> {
    let helicities = read_helicities(&helicities)?;
    with_point!(kinematics, |point| {
        let field = point.field();
        let references = references
            .map(|pairs| read_pairs(field, pairs))
            .transpose()?;
        let result = py.detach(|| {
            spinor::quark_gluon_amplitude(point, &order, &helicities, references.as_deref())
        });
        write_scalar(field, py, result)
    })
}

/// Compare gluon amplitudes with independently chosen gauge references.
/// Only complex binary64 kinematics use the nonnegative comparison tolerance.
#[pyfunction]
#[pyo3(signature = (kinematics, order, helicities, first, second, tolerance=1e-10))]
fn gluon_gauge_invariant(
    py: Python<'_>,
    kinematics: &PySpinorKinematics,
    order: Vec<usize>,
    helicities: Vec<Bound<'_, PyAny>>,
    first: Vec<InputPair<'_>>,
    second: Vec<InputPair<'_>>,
    tolerance: f64,
) -> PyResult<bool> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(PyValueError::new_err(
            "gauge comparison tolerance must be finite and nonnegative",
        ));
    }
    let helicities = read_helicities(&helicities)?;
    with_point!(kinematics, |point| {
        let field = point.field();
        let first = read_pairs(field, first)?;
        let second = read_pairs(field, second)?;
        py.detach(|| {
            spinor::gluon_gauge_invariant(point, &order, &helicities, &first, &second, tolerance)
        })
        .map_err(symrs_error)
    })
}

/// Exact DDM half-ladder Gram matrix with endpoint legs 0 and n−1.
#[pyclass(frozen, name = "DdmColorMetric", module = "symrs.hep")]
struct PyDdmColorMetric(DdmColorMetric);

#[pymethods]
impl PyDdmColorMetric {
    #[new]
    fn new(py: Python<'_>, n: usize, group: &PyGaugeGroup) -> PyResult<Self> {
        crate::support::cancel::run_detach(py, || {
            DdmColorMetric::new(n, group.as_group())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// The cyclic color orders labeling the Gram matrix axes.
    fn orders(&self) -> Vec<Vec<usize>> {
        self.0.orders().map(<[usize]>::to_vec).collect()
    }

    /// An exact Gram entry without vertex normalization, or None outside the matrix.
    fn entry(&self, i: usize, j: usize) -> Option<PyExpr> {
        self.0.entry(i, j).cloned().map(PyExpr::from_expr)
    }

    /// Sum over gluon colors at a complex kinematic point; no averaging or coupling.
    #[pyo3(signature = (kinematics, helicities, references=None))]
    fn gluon_squared(
        &self,
        py: Python<'_>,
        kinematics: &PySpinorKinematics,
        helicities: Vec<Bound<'_, PyAny>>,
        references: Option<Vec<InputPair<'_>>>,
    ) -> PyResult<f64> {
        let point = kinematics.complex_point()?;
        let helicities = read_helicities(&helicities)?;
        let references = references
            .map(|pairs| read_pairs(ComplexField, pairs))
            .transpose()?;
        crate::support::cancel::run_detach(py, || {
            self.0
                .gluon_squared(point, &helicities, references.as_deref())
                .map_err(symrs_error)
        })
    }
}

type InputPair<'py> = [[Bound<'py, PyAny>; 2]; 2];
type InputTwistor<'py> = [Bound<'py, PyAny>; 4];
type OutputVector = (Py<PyAny>, Py<PyAny>);
type OutputMatrix = (OutputVector, OutputVector);

fn from_spinors<F: PythonSpinorField>(
    py: Python<'_>,
    field: F,
    spinors: Vec<InputPair<'_>>,
) -> PyResult<SpinorKinematics<F>> {
    let pairs = read_pairs(field, spinors)?;
    py.detach(|| SpinorKinematics::try_from_spinors(field, pairs))
        .map_err(symrs_error)
}

fn from_twistors<F: PythonSpinorField>(
    py: Python<'_>,
    field: F,
    twistors: Vec<InputTwistor<'_>>,
) -> PyResult<SpinorKinematics<F>> {
    let twistors = twistors
        .into_iter()
        .map(|twistor| {
            let [a, b, c, d] = twistor;
            Ok([
                field.read(&a)?,
                field.read(&b)?,
                field.read(&c)?,
                field.read(&d)?,
            ])
        })
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| SpinorKinematics::from_momentum_twistors(field, &twistors))
        .map_err(symrs_error)
}

fn read_pairs<F: PythonSpinorField>(
    field: F,
    pairs: Vec<InputPair<'_>>,
) -> PyResult<Vec<SpinorPair<F::Scalar>>> {
    pairs
        .into_iter()
        .map(|pair| read_pair(field, pair))
        .collect()
}

fn read_pair<F: PythonSpinorField>(
    field: F,
    pair: InputPair<'_>,
) -> PyResult<SpinorPair<F::Scalar>> {
    let [[a, b], [c, d]] = pair;
    Ok(SpinorPair::new(
        [field.read(&a)?, field.read(&b)?],
        [field.read(&c)?, field.read(&d)?],
    ))
}

fn read_helicities(values: &[Bound<'_, PyAny>]) -> PyResult<Vec<Helicity>> {
    values.iter().map(read_helicity).collect()
}

fn read_helicity(value: &Bound<'_, PyAny>) -> PyResult<Helicity> {
    let sign = if let Ok(value) = value.cast::<PyString>() {
        match value.extract::<String>()?.as_str() {
            "+" => Some(1),
            "-" => Some(-1),
            _ => None,
        }
    } else {
        value.extract::<BigInt>()?.to_i8()
    };
    match sign {
        Some(1) => Ok(Helicity::Plus),
        Some(-1) => Ok(Helicity::Minus),
        _ => Err(PyValueError::new_err(
            "helicity must be '+' or '-', or the integer +1 or -1",
        )),
    }
}

fn write_scalar<F: PythonSpinorField>(
    field: F,
    py: Python<'_>,
    value: Result<F::Scalar, SpinorError>,
) -> PyResult<Py<PyAny>> {
    field.write(py, &value.map_err(symrs_error)?)
}

fn write_matrix<F: PythonSpinorField>(
    field: F,
    py: Python<'_>,
    value: Result<[[F::Scalar; 2]; 2], SpinorError>,
) -> PyResult<OutputMatrix> {
    let [first, second] = value.map_err(symrs_error)?;
    Ok((
        write_vector(field, py, &first)?,
        write_vector(field, py, &second)?,
    ))
}

fn write_vector<F: PythonSpinorField>(
    field: F,
    py: Python<'_>,
    [a, b]: &[F::Scalar; 2],
) -> PyResult<OutputVector> {
    Ok((field.write(py, a)?, field.write(py, b)?))
}

fn modular_field(prime: u64) -> PyResult<Zp64> {
    Zp64::new(prime).ok_or_else(|| PyValueError::new_err(format!("modulus {prime} is not prime")))
}

fn to_python_complex(value: Complex64) -> PythonComplex {
    PythonComplex::new(value.re, value.im)
}

trait PythonSpinorField: SpinorField<Scalar: Send + Sync> + Send + Sync {
    fn read(self, value: &Bound<'_, PyAny>) -> PyResult<Self::Scalar>;
    fn write(self, py: Python<'_>, value: &Self::Scalar) -> PyResult<Py<PyAny>>;
}

impl PythonSpinorField for ComplexField {
    fn read(self, value: &Bound<'_, PyAny>) -> PyResult<Complex64> {
        let number = value.extract::<PythonComplex>()?;
        Ok(Complex64::new(number.re, number.im))
    }

    fn write(self, py: Python<'_>, value: &Complex64) -> PyResult<Py<PyAny>> {
        Ok(to_python_complex(*value)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}

impl PythonSpinorField for RationalField {
    fn read(self, value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
        PyExpr::coerce_rational(value)
    }

    fn write(self, py: Python<'_>, value: &BigRational) -> PyResult<Py<PyAny>> {
        fraction(py, value)
    }
}

impl PythonSpinorField for Zp64 {
    fn read(self, value: &Bound<'_, PyAny>) -> PyResult<u64> {
        let value = value.extract::<BigInt>()?;
        let residue = value.mod_floor(&BigInt::from(self.characteristic()));
        Ok(residue
            .to_u64()
            .expect("residue is nonnegative and below a u64 modulus"))
    }

    fn write(self, py: Python<'_>, value: &u64) -> PyResult<Py<PyAny>> {
        Ok(value.into_pyobject(py)?.into_any().unbind())
    }
}
