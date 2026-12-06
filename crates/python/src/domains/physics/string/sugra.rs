//! Exact Clifford/Fierz algebra, pure-spinor dimensions, t8 contractions, and NS-NS/IIB dualities.

use std::array;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use pyo3::Borrowed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_string::sugra::{
    effective::{
        DoubleTwoForm, MetricSign, TwoForm, linearized_riemann, t8_contract,
        t8_t8_r4 as native_t8_t8_r4,
    },
    effective::{IibAxiodilaton, IibSl2, NsNsBackground},
    fierz::{
        FierzBasis, Statistics, d10_pure_spinor_hilbert_dimension, verify_d10_fundamental_fierz,
        verify_d11_m2_fierz as native_verify_d11_m2_fierz,
    },
    gamma::{
        ChargeConjugation, GammaAlgebra, GammaExpansion, GammaMonomial, GammaPhase, GammaSignature,
        GammaTrace, SpinorProperties, SpinorReality,
    },
};
use symrs_tensor::{Index, Sign, TensorMetric, Variance};

use crate::coerce::{Rows, Scalar, expr_rational, fraction, guarded_matrix_rows, matrix, rational};
use crate::core::latex::{inline_math, latex, matrix_latex, rational_latex, symbol_latex};
use crate::display::html::card;

use crate::core::PyExpr;
use crate::math::tensor::{PyIndex, PyTensorSum};
use crate::support::{symrs_error, type_error};

const T8_MAX_DIMENSION: usize = 16;

macro_rules! dispatch_dimension {
    ($dimension:expr, $function:ident, $signature:expr, $forms:expr) => {
        match $dimension {
            1 => $function::<1>($signature, $forms),
            2 => $function::<2>($signature, $forms),
            3 => $function::<3>($signature, $forms),
            4 => $function::<4>($signature, $forms),
            5 => $function::<5>($signature, $forms),
            6 => $function::<6>($signature, $forms),
            7 => $function::<7>($signature, $forms),
            8 => $function::<8>($signature, $forms),
            9 => $function::<9>($signature, $forms),
            10 => $function::<10>($signature, $forms),
            11 => $function::<11>($signature, $forms),
            12 => $function::<12>($signature, $forms),
            13 => $function::<13>($signature, $forms),
            14 => $function::<14>($signature, $forms),
            15 => $function::<15>($signature, $forms),
            16 => $function::<16>($signature, $forms),
            dimension => Err(PyValueError::new_err(format!(
                "dimension {dimension} is unsupported; t8 bindings support 1 through {T8_MAX_DIMENSION}",
            ))),
        }
    };
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGammaPhase>()?;
    module.add_class::<PySpinorReality>()?;
    module.add_class::<PyStatistics>()?;
    module.add_class::<PyMetricSign>()?;
    module.add_class::<PyGammaSignature>()?;
    module.add_class::<PyChargeConjugation>()?;
    module.add_class::<PySpinorProperties>()?;
    module.add_class::<PyGammaMonomial>()?;
    module.add_class::<PyGammaExpansion>()?;
    module.add_class::<PyGammaTrace>()?;
    module.add_class::<PyGammaAlgebra>()?;
    module.add_class::<PyNsNsBackground>()?;
    module.add_function(wrap_pyfunction!(fierz_contracted_coefficients, module)?)?;
    module.add_function(wrap_pyfunction!(verify_d10_cyclic_fierz, module)?)?;
    module.add_function(wrap_pyfunction!(verify_d11_m2_fierz, module)?)?;
    module.add_function(wrap_pyfunction!(pure_spinor_hilbert_dimensions, module)?)?;
    module.add_function(wrap_pyfunction!(t8_f4, module)?)?;
    module.add_function(wrap_pyfunction!(t8_t8_r4, module)?)?;
    module.add_function(wrap_pyfunction!(buscher_t_duality, module)?)?;
    module.add_function(wrap_pyfunction!(iib_sl2_transform, module)?)?;
    Ok(())
}

/// An exact fourth root of unity.
#[pyclass(
    eq,
    eq_int,
    frozen,
    from_py_object,
    name = "GammaPhase",
    module = "symrs.string.sugra"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyGammaPhase {
    One,
    I,
    MinusOne,
    MinusI,
}

impl From<GammaPhase> for PyGammaPhase {
    fn from(value: GammaPhase) -> Self {
        match value {
            GammaPhase::One => Self::One,
            GammaPhase::I => Self::I,
            GammaPhase::MinusOne => Self::MinusOne,
            GammaPhase::MinusI => Self::MinusI,
        }
    }
}

impl From<PyGammaPhase> for GammaPhase {
    fn from(value: PyGammaPhase) -> Self {
        match value {
            PyGammaPhase::One => Self::One,
            PyGammaPhase::I => Self::I,
            PyGammaPhase::MinusOne => Self::MinusOne,
            PyGammaPhase::MinusI => Self::MinusI,
        }
    }
}

#[pymethods]
impl PyGammaPhase {
    #[getter]
    fn exponent(&self) -> u8 {
        GammaPhase::from(*self).exponent()
    }
}

/// Real type of an irreducible complex Spin module.
#[pyclass(
    eq,
    frozen,
    from_py_object,
    name = "SpinorReality",
    module = "symrs.string.sugra"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PySpinorReality {
    Real,
    Pseudoreal,
    Complex,
}

impl From<SpinorReality> for PySpinorReality {
    fn from(value: SpinorReality) -> Self {
        match value {
            SpinorReality::Real => Self::Real,
            SpinorReality::Pseudoreal => Self::Pseudoreal,
            SpinorReality::Complex => Self::Complex,
        }
    }
}

/// Statistics of the exchanged spinor fields.
#[pyclass(
    eq,
    frozen,
    from_py_object,
    name = "Statistics",
    module = "symrs.string.sugra"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyStatistics {
    Commuting,
    Grassmann,
}

impl From<PyStatistics> for Statistics {
    fn from(value: PyStatistics) -> Self {
        match value {
            PyStatistics::Commuting => Self::Commuting,
            PyStatistics::Grassmann => Self::Grassmann,
        }
    }
}

/// Diagonal entry of an orthonormal-frame metric.
#[pyclass(
    eq,
    frozen,
    from_py_object,
    name = "MetricSign",
    module = "symrs.string.sugra"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyMetricSign {
    Negative,
    Positive,
}

impl From<PyMetricSign> for MetricSign {
    fn from(value: PyMetricSign) -> Self {
        match value {
            PyMetricSign::Negative => Self::Negative,
            PyMetricSign::Positive => Self::Positive,
        }
    }
}

/// Signature `(positive, negative)` of a nondegenerate Clifford algebra.
#[pyclass(frozen, eq, name = "GammaSignature", module = "symrs.string.sugra")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PyGammaSignature(GammaSignature);

#[pymethods]
impl PyGammaSignature {
    #[new]
    fn new(positive: usize, negative: usize) -> PyResult<Self> {
        GammaSignature::new(positive, negative)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn euclidean(dimension: usize) -> PyResult<Self> {
        GammaSignature::euclidean(dimension)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn lorentzian(dimension: usize) -> PyResult<Self> {
        GammaSignature::lorentzian(dimension)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    #[getter]
    fn negative(&self) -> usize {
        self.0.negative()
    }

    #[getter]
    fn volume_phase(&self) -> PyGammaPhase {
        self.0.volume_phase().into()
    }

    #[getter]
    fn volume_phase_exponent(&self) -> u8 {
        self.0.volume_phase_exponent()
    }

    fn spinors(&self) -> PySpinorProperties {
        PySpinorProperties(self.0.spinors())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\operatorname{{sig}}=( {}, {} ),\quad D={}"#,
            self.dimension() - self.negative(),
            self.negative(),
            self.dimension()
        ))
    }
}

/// Dimension, reality class, and bilinear symmetries of the spinor module.
#[pyclass(frozen, eq, name = "SpinorProperties", module = "symrs.string.sugra")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PySpinorProperties(SpinorProperties);

#[pymethods]
impl PySpinorProperties {
    #[getter]
    fn dimension(&self) -> BigInt {
        self.0.dimension()
    }

    #[getter]
    fn reality(&self) -> PySpinorReality {
        self.0.reality().into()
    }

    #[getter]
    fn charge_conjugation(&self) -> PyChargeConjugation {
        PyChargeConjugation(self.0.charge_conjugation())
    }

    #[getter]
    fn alternate_charge_conjugation(&self) -> Option<PyChargeConjugation> {
        self.0
            .alternate_charge_conjugation()
            .map(PyChargeConjugation)
    }

    fn supports_weyl(&self) -> bool {
        self.0.supports_weyl()
    }

    fn supports_majorana(&self) -> bool {
        self.0.supports_majorana()
    }

    fn supports_symplectic_majorana(&self) -> bool {
        self.0.supports_symplectic_majorana()
    }

    fn supports_majorana_weyl(&self) -> bool {
        self.0.supports_majorana_weyl()
    }

    fn supports_symplectic_majorana_weyl(&self) -> bool {
        self.0.supports_symplectic_majorana_weyl()
    }

    fn bilinear_pairs_same_chirality(&self, rank: usize) -> Option<bool> {
        self.0.bilinear_pairs_same_chirality(rank)
    }

    fn _repr_html_(&self) -> String {
        let reality = match self.0.reality() {
            SpinorReality::Real => "Real",
            SpinorReality::Pseudoreal => "Pseudoreal",
            SpinorReality::Complex => "Complex",
        };
        card(
            "Spinor module",
            "Exact Clifford representation properties",
            &[
                ("Dimension", self.0.dimension().to_string()),
                ("Reality", reality.to_owned()),
                ("Weyl", self.0.supports_weyl().to_string()),
                ("Majorana", self.0.supports_majorana().to_string()),
                (
                    "Symplectic Majorana",
                    self.0.supports_symplectic_majorana().to_string(),
                ),
            ],
        )
    }
}

/// Charge-conjugation convention `(Γ^a)^T = τ C Γ^a C⁻¹`, `C^T = ε C`.
#[pyclass(frozen, eq, name = "ChargeConjugation", module = "symrs.string.sugra")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PyChargeConjugation(ChargeConjugation);

#[pymethods]
impl PyChargeConjugation {
    #[getter]
    fn transpose_sign(&self) -> i8 {
        sign_value(self.0.transpose_sign())
    }

    #[getter]
    fn symmetry(&self) -> i8 {
        sign_value(self.0.symmetry())
    }

    fn bilinear_symmetry(&self, rank: usize) -> i8 {
        sign_value(self.0.bilinear_symmetry(rank))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"(\Gamma^a)^\mathsf{{T}}=\tau C\Gamma^a C^{{-1}},\quad C^\mathsf{{T}}=\epsilon C,\quad (\tau,\epsilon)=({},{})"#,
            self.transpose_sign(),
            self.symmetry()
        ))
    }
}

/// One normalized monomial: commuting metric factors and one ordered gamma blade.
#[pyclass(frozen, eq, name = "GammaMonomial", module = "symrs.string.sugra")]
#[derive(Clone, Debug, PartialEq, Eq)]
struct PyGammaMonomial(GammaMonomial);

#[pymethods]
impl PyGammaMonomial {
    #[getter]
    fn blade(&self) -> Vec<PyIndex> {
        self.0.blade().iter().cloned().map(PyIndex::from).collect()
    }

    #[getter]
    fn metrics(&self) -> Vec<(PyIndex, PyIndex)> {
        self.0
            .metrics()
            .iter()
            .map(|pair| {
                (
                    PyIndex::from(pair[0].clone()),
                    PyIndex::from(pair[1].clone()),
                )
            })
            .collect()
    }

    fn _repr_latex_(&self) -> String {
        let body = gamma_monomial_latex(&self.0, r"\Gamma");
        inline_math(if body.is_empty() { "1" } else { &body })
    }
}

/// Sparse exact rational combination of abstract gamma monomials.
#[pyclass(frozen, name = "GammaExpansion", module = "symrs.string.sugra")]
struct PyGammaExpansion(GammaExpansion);

#[pymethods]
impl PyGammaExpansion {
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, PyGammaMonomial)>> {
        self.0
            .terms()
            .map(|(coefficient, monomial)| {
                Ok((
                    fraction(py, coefficient)?,
                    PyGammaMonomial(monomial.clone()),
                ))
            })
            .collect()
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn scaled(&self, py: Python<'_>, scalar: &Bound<'_, PyAny>) -> PyResult<Self> {
        let scalar = rational(scalar)?;
        py.detach(|| self.0.clone().scaled(scalar))
            .map(Self)
            .map_err(symrs_error)
    }

    #[pyo3(signature = (metric = "g", gamma = "gamma"))]
    fn to_tensor_sum(&self, py: Python<'_>, metric: &str, gamma: &str) -> PyResult<PyTensorSum> {
        py.detach(|| self.0.to_tensor_sum(&TensorMetric::new(metric), gamma))
            .map(PyTensorSum::from)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let terms = self
            .0
            .terms()
            .map(|(coefficient, monomial)| (GammaPhase::One, coefficient, monomial));
        inline_math(&gamma_sum_latex(terms, r"\Gamma"))
    }
}

/// Exact scalar tensor trace, possibly with an imaginary epsilon term.
#[pyclass(frozen, name = "GammaTrace", module = "symrs.string.sugra")]
struct PyGammaTrace(GammaTrace);

#[pymethods]
impl PyGammaTrace {
    fn scaled(&self, py: Python<'_>, scalar: &Bound<'_, PyAny>) -> PyResult<Self> {
        let scalar = rational(scalar)?;
        py.detach(|| self.0.clone().scaled(scalar))
            .map(Self)
            .map_err(symrs_error)
    }

    #[pyo3(signature = (metric = "g", epsilon = "epsilon"))]
    fn to_tensor_sums(
        &self,
        py: Python<'_>,
        metric: &str,
        epsilon: &str,
    ) -> PyResult<(PyTensorSum, PyTensorSum)> {
        py.detach(|| self.0.to_tensor_sums(&TensorMetric::new(metric), epsilon))
            .map(|(real, imaginary)| (PyTensorSum::from(real), PyTensorSum::from(imaginary)))
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&gamma_sum_latex(self.0.terms(), r"\varepsilon"))
    }
}

/// Abstract Clifford operations over one fixed signature.
#[pyclass(frozen, name = "GammaAlgebra", module = "symrs.string.sugra")]
struct PyGammaAlgebra {
    inner: GammaAlgebra,
    match_limit: usize,
}

#[pymethods]
impl PyGammaAlgebra {
    #[new]
    #[pyo3(signature = (signature, match_limit = 1_000_000))]
    fn new(signature: &PyGammaSignature, match_limit: usize) -> Self {
        Self {
            inner: GammaAlgebra::new(signature.0).with_match_limit(match_limit),
            match_limit,
        }
    }

    #[getter]
    fn signature(&self) -> PyGammaSignature {
        PyGammaSignature(self.inner.signature())
    }

    #[getter]
    fn match_limit(&self) -> usize {
        self.match_limit
    }

    fn product(
        &self,
        py: Python<'_>,
        left: Vec<IndexInput>,
        right: Vec<IndexInput>,
    ) -> PyResult<PyGammaExpansion> {
        let left = indices(left);
        let right = indices(right);
        py.detach(|| self.inner.product(&left, &right))
            .map(PyGammaExpansion)
            .map_err(symrs_error)
    }

    #[pyo3(signature = (blades, metrics = None))]
    fn contract(
        &self,
        py: Python<'_>,
        blades: Vec<Vec<IndexInput>>,
        metrics: Option<Vec<(IndexInput, IndexInput)>>,
    ) -> PyResult<PyGammaExpansion> {
        let blades = blades.into_iter().map(indices).collect::<Vec<_>>();
        let slices = blades.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let metrics = metrics
            .unwrap_or_default()
            .into_iter()
            .map(|(left, right)| [left.0, right.0])
            .collect::<Vec<_>>();
        py.detach(|| self.inner.contract(&slices, &metrics))
            .map(PyGammaExpansion)
            .map_err(symrs_error)
    }

    fn trace(&self, py: Python<'_>, blades: Vec<Vec<IndexInput>>) -> PyResult<PyGammaTrace> {
        let blades = blades.into_iter().map(indices).collect::<Vec<_>>();
        let slices = blades.iter().map(Vec::as_slice).collect::<Vec<_>>();
        py.detach(|| self.inner.trace(&slices))
            .map(PyGammaTrace)
            .map_err(symrs_error)
    }

    fn chiral_trace(&self, py: Python<'_>, blades: Vec<Vec<IndexInput>>) -> PyResult<PyGammaTrace> {
        let blades = blades.into_iter().map(indices).collect::<Vec<_>>();
        let slices = blades.iter().map(Vec::as_slice).collect::<Vec<_>>();
        py.detach(|| self.inner.chiral_trace(&slices))
            .map(PyGammaTrace)
            .map_err(symrs_error)
    }

    fn weyl_trace(
        &self,
        py: Python<'_>,
        blades: Vec<Vec<IndexInput>>,
        positive: bool,
    ) -> PyResult<PyGammaTrace> {
        let blades = blades.into_iter().map(indices).collect::<Vec<_>>();
        let slices = blades.iter().map(Vec::as_slice).collect::<Vec<_>>();
        py.detach(|| self.inner.weyl_trace(&slices, positive))
            .map(PyGammaTrace)
            .map_err(symrs_error)
    }

    fn hodge_phase(&self, py: Python<'_>, rank: usize) -> PyResult<PyGammaPhase> {
        py.detach(|| self.inner.hodge_phase(rank))
            .map(PyGammaPhase::from)
            .map_err(symrs_error)
    }

    fn sandwich_coefficient(&self, py: Python<'_>, k: usize, r: usize) -> BigInt {
        py.detach(|| self.inner.sandwich_coefficient(k, r))
    }

    fn _repr_html_(&self) -> String {
        card(
            "Clifford algebra",
            "Abstract gamma blades and metric contractions",
            &[
                ("Signature", {
                    let signature = self.inner.signature();
                    format!(
                        "({}, {})",
                        signature.dimension() - signature.negative(),
                        signature.negative()
                    )
                }),
                ("Match limit", self.match_limit.to_string()),
            ],
        )
    }
}

/// Exact string-frame NS-NS background in coordinates adapted to an isometry.
#[pyclass(frozen, name = "NsNsBackground", module = "symrs.string.sugra")]
struct PyNsNsBackground(NsNsBackground);

#[pymethods]
impl PyNsNsBackground {
    #[new]
    fn new(
        py: Python<'_>,
        metric: Vec<Vec<Scalar>>,
        two_form: Vec<Vec<Scalar>>,
        dilaton: Scalar,
    ) -> PyResult<Self> {
        py.detach(|| build_background(metric, two_form, dilaton))
            .map(Self)
    }

    fn buscher(&self, py: Python<'_>, axis: usize) -> PyResult<Self> {
        py.detach(|| self.0.buscher(axis))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn metric(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.metric()))
    }

    #[getter]
    fn two_form(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.two_form()))
    }

    #[getter]
    fn dilaton(&self) -> PyExpr {
        PyExpr::from_expr(self.0.dilaton().clone())
    }

    fn metric_determinant(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.metric_determinant())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn dilaton_density(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.dilaton_density())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn generalized_metric(&self, py: Python<'_>) -> PyResult<Rows> {
        let matrix = py
            .detach(|| self.0.generalized_metric())
            .map_err(symrs_error)?;
        guarded_matrix_rows(&matrix)
    }

    fn _repr_latex_(&self) -> String {
        let metric = self.0.metric();
        let two_form = self.0.two_form();
        let dilaton = latex(self.0.dilaton());
        let body = if metric.rows() <= 12 {
            format!(
                r#"\begin{{aligned}}g&={}\\ B&={}\\ \Phi&={dilaton}\end{{aligned}}"#,
                matrix_latex(metric),
                matrix_latex(two_form)
            )
        } else {
            format!(
                r#"g,B:\ {}\times{}\text{{ matrices}},\quad \Phi={dilaton}"#,
                metric.rows(),
                metric.columns()
            )
        };
        inline_math(&body)
    }
}

/// A Fierz-contracted rank coefficient tuple `(crossed_rank, coefficient)`.
#[pyfunction]
#[pyo3(signature = (dim, rank, *, negative = 1, statistics = PyStatistics::Commuting))]
fn fierz_contracted_coefficients(
    py: Python<'_>,
    dim: usize,
    rank: usize,
    negative: usize,
    statistics: PyStatistics,
) -> PyResult<Vec<(usize, Py<PyAny>)>> {
    if negative > dim {
        return Err(PyValueError::new_err(
            "negative dimension count exceeds the total dimension",
        ));
    }
    let signature = GammaSignature::new(dim - negative, negative).map_err(symrs_error)?;
    let basis = FierzBasis::dirac(signature);
    let coefficients = py
        .detach(|| basis.contracted(rank, statistics.into()))
        .map_err(symrs_error)?;
    coefficients
        .into_iter()
        .map(|(crossed_rank, value)| Ok((crossed_rank, fraction(py, &value)?)))
        .collect()
}

/// Check the D=10 fundamental Fierz cyclic identity.
#[pyfunction]
fn verify_d10_cyclic_fierz(py: Python<'_>) -> PyResult<()> {
    py.detach(verify_d10_fundamental_fierz).map_err(symrs_error)
}

/// Check the D=11 M2 Fierz identity component by component.
#[pyfunction]
fn verify_d11_m2_fierz(py: Python<'_>) -> PyResult<()> {
    py.detach(native_verify_d11_m2_fierz).map_err(symrs_error)
}

/// D10 pure-spinor Hilbert dimensions for degrees zero through `max_degree`.
#[pyfunction]
fn pure_spinor_hilbert_dimensions(py: Python<'_>, max_degree: usize) -> PyResult<Vec<BigUint>> {
    Ok(py.detach(|| {
        (0..=max_degree)
            .map(d10_pure_spinor_hilbert_dimension)
            .collect()
    }))
}

/// `t8 F^4` for four exact antisymmetric field strengths in a chosen frame.
#[pyfunction]
fn t8_f4(
    py: Python<'_>,
    signature: Vec<PyMetricSign>,
    forms: Vec<Vec<Vec<Scalar>>>,
) -> PyResult<Py<PyAny>> {
    if forms.len() != 4 {
        return Err(PyValueError::new_err(
            "t8_f4 requires exactly four field strengths",
        ));
    }
    let forms = forms
        .into_iter()
        .map(rational_matrix)
        .collect::<PyResult<Vec<_>>>()?;
    let dimension = square_dimension(&forms[0], "field strength")?;
    for form in &forms {
        if square_dimension(form, "field strength")? != dimension {
            return Err(PyValueError::new_err(
                "all field strengths must have the same dimension",
            ));
        }
    }
    check_signature(&signature, dimension)?;
    let value = py.detach(|| dispatch_dimension!(dimension, t8_f4_at, &signature, &forms))?;
    fraction(py, &value)
}

/// `t8 t8 R^4` for four linearized curvature modes `(momentum, polarization)`.
#[pyfunction]
fn t8_t8_r4(
    py: Python<'_>,
    signature: Vec<PyMetricSign>,
    modes: Vec<(Vec<Scalar>, Vec<Vec<Scalar>>)>,
) -> PyResult<Py<PyAny>> {
    if modes.len() != 4 {
        return Err(PyValueError::new_err(
            "t8_t8_r4 requires exactly four curvature modes",
        ));
    }
    let mut parsed = Vec::with_capacity(4);
    for (momentum, polarization) in modes {
        let momentum = rational_vector(&momentum)?;
        let polarization = rational_matrix(polarization)?;
        let dimension = square_dimension(&polarization, "polarization")?;
        if momentum.len() != dimension {
            return Err(PyValueError::new_err(
                "each momentum length must equal the polarization dimension",
            ));
        }
        parsed.push((momentum, polarization));
    }
    let dimension = parsed[0].0.len();
    if parsed
        .iter()
        .any(|(momentum, _)| momentum.len() != dimension)
    {
        return Err(PyValueError::new_err(
            "all curvature modes must have the same dimension",
        ));
    }
    check_signature(&signature, dimension)?;
    let value = py.detach(|| dispatch_dimension!(dimension, t8_t8_r4_at, &signature, &parsed))?;
    fraction(py, &value)
}

/// Apply one exact Buscher T-duality to a string-frame NS-NS background.
#[pyfunction]
fn buscher_t_duality(
    py: Python<'_>,
    metric: Vec<Vec<Scalar>>,
    two_form: Vec<Vec<Scalar>>,
    dilaton: Scalar,
    axis: usize,
) -> PyResult<PyNsNsBackground> {
    py.detach(|| {
        let background = build_background(metric, two_form, dilaton)?;
        background
            .buscher(axis)
            .map(PyNsNsBackground)
            .map_err(symrs_error)
    })
}

/// Apply an exact constant real `SL(2, R)` element to the IIB axiodilaton.
#[pyfunction]
fn iib_sl2_transform(
    py: Python<'_>,
    matrix: Vec<Vec<Scalar>>,
    tau: (Scalar, Scalar),
) -> PyResult<(PyExpr, PyExpr)> {
    if matrix.len() != 2 || matrix.iter().any(|row| row.len() != 2) {
        return Err(PyValueError::new_err("the SL(2, R) matrix must be 2 by 2"));
    }
    let a = matrix[0][0].0.clone();
    let b = matrix[0][1].0.clone();
    let c = matrix[1][0].0.clone();
    let d = matrix[1][1].0.clone();
    let (real, imaginary) = tau;
    py.detach(|| {
        let transform = IibSl2::new(a, b, c, d).map_err(symrs_error)?;
        let tau = IibAxiodilaton::new(real.0, imaginary.0).map_err(symrs_error)?;
        let transformed = transform.transform_axiodilaton(&tau).map_err(symrs_error)?;
        let (real, imaginary) = transformed.parts();
        Ok((
            PyExpr::from_expr(real.clone()),
            PyExpr::from_expr(imaginary.clone()),
        ))
    })
}

/// A Python index argument: either a `symrs.tensor.Index` or a contravariant name.
#[derive(Clone)]
struct IndexInput(Index);

impl<'a, 'py> FromPyObject<'a, 'py> for IndexInput {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(index) = value.cast::<PyIndex>() {
            let native: Index = PyIndex::clone(index.get()).into();
            return Ok(Self(native));
        }
        if let Ok(name) = value.extract::<String>() {
            return Ok(Self(Index::contravariant(name)));
        }
        Err(type_error(&value, "symrs.tensor.Index or str"))
    }
}

fn indices(values: Vec<IndexInput>) -> Vec<Index> {
    values.into_iter().map(|value| value.0).collect()
}

fn sign_value(sign: Sign) -> i8 {
    match sign {
        Sign::Positive => 1,
        Sign::Negative => -1,
    }
}

fn build_background(
    metric: Vec<Vec<Scalar>>,
    two_form: Vec<Vec<Scalar>>,
    dilaton: Scalar,
) -> PyResult<NsNsBackground> {
    let metric = matrix(metric)?;
    let two_form = matrix(two_form)?;
    NsNsBackground::new(metric, two_form, dilaton.0).map_err(symrs_error)
}

fn rational_vector(values: &[Scalar]) -> PyResult<Vec<BigRational>> {
    values.iter().map(|value| expr_rational(&value.0)).collect()
}

fn rational_matrix(rows: Vec<Vec<Scalar>>) -> PyResult<Vec<Vec<BigRational>>> {
    rows.iter()
        .map(|row| row.iter().map(|value| expr_rational(&value.0)).collect())
        .collect()
}

fn square_dimension(rows: &[Vec<BigRational>], label: &str) -> PyResult<usize> {
    let dimension = rows.len();
    if dimension == 0 || rows.iter().any(|row| row.len() != dimension) {
        return Err(PyValueError::new_err(format!(
            "{label} must be a nonempty square matrix",
        )));
    }
    Ok(dimension)
}

fn check_signature(signature: &[PyMetricSign], dimension: usize) -> PyResult<()> {
    if signature.len() != dimension {
        return Err(PyValueError::new_err(format!(
            "signature length {} does not match dimension {dimension}",
            signature.len(),
        )));
    }
    Ok(())
}

fn metric_signature<const D: usize>(signature: &[PyMetricSign]) -> [MetricSign; D] {
    array::from_fn(|i| signature[i].into())
}

fn t8_f4_at<const D: usize>(
    signature: &[PyMetricSign],
    forms: &[Vec<Vec<BigRational>>],
) -> PyResult<BigRational> {
    if forms.len() != 4 {
        return Err(PyValueError::new_err(
            "t8_f4 requires exactly four field strengths",
        ));
    }
    let signature = metric_signature::<D>(signature);
    let mut native = Vec::with_capacity(4);
    for form in forms {
        let components = array::from_fn(|i| array::from_fn(|j| form[i][j].clone()));
        native.push(TwoForm::try_from_components(components).map_err(symrs_error)?);
    }
    let forms: [&TwoForm<D>; 4] = [&native[0], &native[1], &native[2], &native[3]];
    Ok(t8_contract(&signature, forms))
}

fn t8_t8_r4_at<const D: usize>(
    signature: &[PyMetricSign],
    modes: &[(Vec<BigRational>, Vec<Vec<BigRational>>)],
) -> PyResult<BigRational> {
    if modes.len() != 4 {
        return Err(PyValueError::new_err(
            "t8_t8_r4 requires exactly four curvature modes",
        ));
    }
    let signature = metric_signature::<D>(signature);
    let mut native = Vec::with_capacity(4);
    for (momentum, polarization) in modes {
        let momentum: [BigRational; D] = array::from_fn(|i| momentum[i].clone());
        let polarization: [[BigRational; D]; D] =
            array::from_fn(|i| array::from_fn(|j| polarization[i][j].clone()));
        native.push(linearized_riemann(&momentum, polarization).map_err(symrs_error)?);
    }
    let curvatures: [&DoubleTwoForm<D>; 4] = [&native[0], &native[1], &native[2], &native[3]];
    Ok(native_t8_t8_r4(&signature, curvatures))
}

fn gamma_sum_latex<'a>(
    mut terms: impl ExactSizeIterator<Item = (GammaPhase, &'a BigRational, &'a GammaMonomial)>,
    blade: &str,
) -> String {
    let mut body: Vec<_> = terms
        .by_ref()
        .take(12)
        .map(|(phase, coefficient, monomial)| {
            let coefficient = match phase {
                GammaPhase::One => rational_latex(coefficient),
                GammaPhase::MinusOne => rational_latex(&-coefficient),
                GammaPhase::I => format!("{}i", rational_latex(coefficient)),
                GammaPhase::MinusI => format!("{}i", rational_latex(&-coefficient)),
            };
            let factors = gamma_monomial_latex(monomial, blade);
            format!(r"\left({coefficient}\right){factors}")
        })
        .collect();
    if terms.len() > 0 {
        body.push(r"\cdots".to_owned());
    }
    if body.is_empty() {
        "0".to_owned()
    } else {
        body.join("+")
    }
}

fn gamma_monomial_latex(monomial: &GammaMonomial, blade: &str) -> String {
    let mut factors = Vec::new();
    for [left, right] in monomial.metrics() {
        let metric = if left.variance() == right.variance() {
            "g"
        } else {
            r"\delta"
        };
        factors.push(format!(
            "{metric}{}{}",
            gamma_index_latex(left),
            gamma_index_latex(right)
        ));
    }
    if !monomial.blade().is_empty() {
        let indices = monomial
            .blade()
            .iter()
            .map(gamma_index_latex)
            .collect::<String>();
        factors.push(format!("{blade}{indices}"));
    }
    factors.join(r"\,")
}

fn gamma_index_latex(index: &Index) -> String {
    let name = index.name().map_or_else(
        || {
            format!(
                r"\widehat{{d}}_{{{}}}",
                index.dummy_id().expect("an unnamed index is canonical")
            )
        },
        symbol_latex,
    );
    match index.variance() {
        Variance::Covariant => format!("{{}}_{{{name}}}"),
        Variance::Contravariant => format!("{{}}^{{{name}}}"),
    }
}
