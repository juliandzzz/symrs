//! Exact equilibrium binding, dose response, and combination models.

use num_rational::BigRational;
use pyo3::{Borrowed, prelude::*};
use symrs::{Expr, Symbol, UniPolynomial};
use symrs_bio::pharmacology::allostery::{
    self, AllosteryLimits as Limits, BindingCertificate, BindingPolynomial, BlissCertificate,
    CompetitiveLigand, CompetitiveOccupancy, DoseInversionCertificate, DoseResponse,
    HillCertificate, LoeweCertificate, LoeweIsobole,
};

use crate::coerce::{Scalar, expressions, fraction, items, rational};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::html;
use crate::math::real_geometry::PyRealAlgebraic;
use crate::support::symrs_error;

macro_rules! fraction_fields {
    ($class:ident, $($field:ident),+ $(,)?) => {
        #[pymethods]
        impl $class {
            $(
                #[getter]
                fn $field(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                    fraction(py, &self.0.$field)
                }
            )+
        }
    };
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBindingPolynomial>()?;
    module.add_class::<PyBindingCertificate>()?;
    module.add_class::<PyHillCertificate>()?;
    module.add_class::<PyCompetitiveOccupancy>()?;
    module.add_class::<PyDoseResponse>()?;
    module.add_class::<PyDoseInversionCertificate>()?;
    module.add_class::<PyBlissCertificate>()?;
    module.add_class::<PyLoeweIsobole>()?;
    module.add_class::<PyLoeweCertificate>()?;
    module.add_function(wrap_pyfunction!(competitive_occupancy, module)?)?;
    module.add_function(wrap_pyfunction!(bliss_independence, module)?)
}

/// Equilibrium partition polynomial for a fixed number of equivalent binding sites.
#[pyclass(frozen, name = "BindingPolynomial", module = "symrs.bio.pharmacology")]
struct PyBindingPolynomial(BindingPolynomial);

#[pymethods]
impl PyBindingPolynomial {
    /// Concerted two-state model with the specified unliganded tense-to-relaxed weight ratio.
    #[staticmethod]
    #[pyo3(signature = (sites, relaxed_kd, tense_kd, unliganded_ratio, *, max_degree=None))]
    fn mwc(
        py: Python<'_>,
        sites: usize,
        relaxed_kd: Rational,
        tense_kd: Rational,
        unliganded_ratio: Rational,
        max_degree: Option<usize>,
    ) -> PyResult<Self> {
        py.detach(|| {
            BindingPolynomial::mwc(
                sites,
                &relaxed_kd.0,
                &tense_kd.0,
                &unliganded_ratio.0,
                construction_limits(max_degree),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Sequential model with one microscopic dissociation constant per binding step.
    #[staticmethod]
    #[pyo3(signature = (step_kd, *, max_degree=None))]
    fn knf(
        py: Python<'_>,
        step_kd: &Bound<'_, PyAny>,
        max_degree: Option<usize>,
    ) -> PyResult<Self> {
        let step_kd = items(step_kd)?
            .map(|value| rational(&value?))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| BindingPolynomial::knf(&step_kd, construction_limits(max_degree)))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn sites(&self) -> usize {
        self.0.sites()
    }

    /// Partition polynomial in the concentration variable `x`.
    #[getter]
    fn partition(&self, py: Python<'_>) -> PyExpr {
        PyExpr::from_expr(py.detach(|| polynomial_expr(self.0.partition())))
    }

    /// Fractional occupancy, retaining the nonnegative concentration guard.
    fn occupancy_expr(&self, py: Python<'_>, concentration: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.occupancy_expr(&concentration.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Local Hill slope, retaining the positive concentration guard.
    fn hill_expr(&self, py: Python<'_>, concentration: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.hill_expr(&concentration.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn certify(&self, py: Python<'_>, concentration: Rational) -> PyResult<PyBindingCertificate> {
        py.detach(|| self.0.certify(&concentration.0))
            .map(PyBindingCertificate)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| inline_math(&latex(&polynomial_expr(self.0.partition()))))
    }
}

/// Exact occupancy and bound-ligand fluctuation measurements at one concentration.
#[pyclass(frozen, name = "BindingCertificate", module = "symrs.bio.pharmacology")]
struct PyBindingCertificate(BindingCertificate);

fraction_fields!(
    PyBindingCertificate,
    concentration,
    partition,
    mean_bound,
    variance_bound,
    fractional_occupancy
);

#[pymethods]
impl PyBindingCertificate {
    /// No local Hill slope is defined at zero concentration.
    #[getter]
    fn hill(&self) -> Option<PyHillCertificate> {
        self.0.hill.clone().map(PyHillCertificate)
    }
    fn verify(&self, py: Python<'_>, model: &PyBindingPolynomial) -> PyResult<()> {
        py.detach(|| self.0.verify(&model.0)).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let rows = [
            ("Concentration", self.0.concentration.to_string()),
            ("Partition", self.0.partition.to_string()),
            ("Mean bound", self.0.mean_bound.to_string()),
            ("Variance bound", self.0.variance_bound.to_string()),
            (
                "Fractional occupancy",
                self.0.fractional_occupancy.to_string(),
            ),
        ];
        html::card("BindingCertificate", "Fixed-concentration occupancy", &rows)
    }
}

/// Local Hill slope and its comparison with independent binding.
#[pyclass(frozen, name = "HillCertificate", module = "symrs.bio.pharmacology")]
struct PyHillCertificate(HillCertificate);

fraction_fields!(PyHillCertificate, slope);

#[pymethods]
impl PyHillCertificate {
    /// Returns -1, 0, or 1 for slope below, equal to, or above one.
    #[getter]
    fn versus_independent(&self) -> i8 {
        self.0.versus_independent as i8
    }

    fn _repr_html_(&self) -> String {
        let rows = [
            ("Slope", self.0.slope.to_string()),
            ("Versus independent", self.versus_independent().to_string()),
        ];
        html::card("HillCertificate", "Local slope vs. one", &rows)
    }
}

/// Partitions one binding site among competing (concentration, dissociation constant) pairs.
#[pyfunction]
fn competitive_occupancy(
    py: Python<'_>,
    ligands: Vec<(Scalar, Scalar)>,
) -> PyResult<PyCompetitiveOccupancy> {
    py.detach(|| {
        let ligands: Vec<_> = ligands
            .iter()
            .map(|(concentration, kd)| CompetitiveLigand {
                concentration: &concentration.0,
                dissociation_constant: &kd.0,
            })
            .collect();
        allostery::competitive_occupancy(&ligands)
    })
    .map(PyCompetitiveOccupancy)
    .map_err(symrs_error)
}

/// Symbolic unbound fraction and one bound fraction per competing ligand.
#[pyclass(
    frozen,
    name = "CompetitiveOccupancy",
    module = "symrs.bio.pharmacology"
)]
struct PyCompetitiveOccupancy(CompetitiveOccupancy);

#[pymethods]
impl PyCompetitiveOccupancy {
    #[getter]
    fn unbound(&self) -> PyExpr {
        PyExpr::from_expr(self.0.unbound.clone())
    }
    #[getter]
    fn bound(&self) -> Vec<PyExpr> {
        expressions(self.0.bound.iter().cloned())
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = std::iter::once(&self.0.unbound)
                .chain(&self.0.bound)
                .map(|value| [latex(value)]);
            inline_math(&bmatrix(rows))
        })
    }
}

/// Rational fractional effect, strictly increasing toward `emax` on nonnegative doses.
#[pyclass(frozen, name = "DoseResponse", module = "symrs.bio.pharmacology")]
struct PyDoseResponse(DoseResponse);

#[pymethods]
impl PyDoseResponse {
    #[staticmethod]
    #[pyo3(signature = (emax, ec50, exponent, *, max_degree=None))]
    fn hill(
        py: Python<'_>,
        emax: Rational,
        ec50: Rational,
        exponent: usize,
        max_degree: Option<usize>,
    ) -> PyResult<Self> {
        py.detach(|| {
            DoseResponse::hill(&emax.0, &ec50.0, exponent, construction_limits(max_degree))
        })
        .map(Self)
        .map_err(symrs_error)
    }
    /// Uses the binding model's fractional occupancy scaled by `emax`.
    #[staticmethod]
    fn from_binding(py: Python<'_>, model: &PyBindingPolynomial, emax: Rational) -> PyResult<Self> {
        py.detach(|| DoseResponse::from_binding(&model.0, &emax.0))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn emax(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.emax())
    }
    fn evaluate(&self, py: Python<'_>, dose: Rational) -> PyResult<Py<PyAny>> {
        let effect = py
            .detach(|| self.0.evaluate(&dose.0))
            .map_err(symrs_error)?;
        fraction(py, &effect)
    }
    /// Certifies the unique nonnegative finite dose attaining the effect.
    fn invert(&self, py: Python<'_>, effect: Rational) -> PyResult<PyDoseInversionCertificate> {
        py.detach(|| self.0.invert(&effect.0, Limits::default()))
            .map(PyDoseInversionCertificate)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "DoseResponse",
            "Monotone fractional effect at nonnegative doses",
            &[("Asymptotic effect", self.0.emax().to_string())],
        )
    }
}

/// Exact inversion of a dose response, with the selected real algebraic root.
#[pyclass(
    frozen,
    name = "DoseInversionCertificate",
    module = "symrs.bio.pharmacology"
)]
struct PyDoseInversionCertificate(DoseInversionCertificate);

#[pymethods]
impl PyDoseInversionCertificate {
    #[getter]
    fn effect(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.effect())
    }
    #[getter]
    fn dose(&self) -> PyRealAlgebraic {
        self.0.dose().clone().into()
    }
    /// Residual polynomial in the dose variable `x`, before square-free reduction.
    #[getter]
    fn equation(&self, py: Python<'_>) -> PyExpr {
        PyExpr::from_expr(py.detach(|| polynomial_expr(self.0.equation())))
    }
    fn verify(&self, py: Python<'_>, model: &PyDoseResponse) -> PyResult<()> {
        py.detach(|| self.0.verify(&model.0, Limits::default()))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = [
                ("Effect", self.0.effect().to_string()),
                ("Dose", self.0.dose().to_string()),
            ];
            html::card(
                "DoseInversionCertificate",
                "Unique dose attaining the effect",
                &rows,
            )
        })
    }
}

/// Exact Bliss expectation under independence of the two monotherapy non-responses.
#[pyfunction]
fn bliss_independence(py: Python<'_>, effects: [Rational; 2]) -> PyResult<Py<PyAny>> {
    let expected = py
        .detach(|| allostery::bliss_independence(effects.each_ref().map(|value| &value.0)))
        .map_err(symrs_error)?;
    fraction(py, &expected)
}

/// Bliss expectation and the signed observed-minus-expected contrast.
#[pyclass(frozen, name = "BlissCertificate", module = "symrs.bio.pharmacology")]
struct PyBlissCertificate(BlissCertificate);

fraction_fields!(PyBlissCertificate, observed, expected, excess);

#[pymethods]
impl PyBlissCertificate {
    #[new]
    fn new(py: Python<'_>, effects: [Rational; 2], observed: Rational) -> PyResult<Self> {
        py.detach(|| BlissCertificate::new(effects.each_ref().map(|value| &value.0), &observed.0))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn monotherapy_effects(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        fraction_pair(py, &self.0.monotherapy_effects)
    }
    fn verify(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.0.verify()).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let rows = [
            ("Observed", self.0.observed.to_string()),
            ("Expected", self.0.expected.to_string()),
            ("Excess", self.0.excess.to_string()),
        ];
        html::card("BlissCertificate", "Independence contrast", &rows)
    }
}

/// Additive dose pairs for two monotherapies attaining a fixed positive effect.
#[pyclass(frozen, name = "LoeweIsobole", module = "symrs.bio.pharmacology")]
struct PyLoeweIsobole(LoeweIsobole);

#[pymethods]
impl PyLoeweIsobole {
    #[new]
    fn new(py: Python<'_>, models: [Py<PyDoseResponse>; 2], effect: Rational) -> PyResult<Self> {
        let models = models.each_ref().map(|model| &model.get().0);
        py.detach(|| LoeweIsobole::new(models, &effect.0, Limits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn effect(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.effect())
    }
    /// Monotherapy dose certificates in axis order.
    #[getter]
    fn intercepts(&self) -> (PyDoseInversionCertificate, PyDoseInversionCertificate) {
        let [first, second] = self.0.intercepts();
        (
            PyDoseInversionCertificate(first.clone()),
            PyDoseInversionCertificate(second.clone()),
        )
    }
    fn second_dose_at(&self, py: Python<'_>, first_dose: Rational) -> PyResult<PyRealAlgebraic> {
        py.detach(|| self.0.second_dose_at(&first_dose.0, Limits::default()))
            .map(PyRealAlgebraic::from)
            .map_err(symrs_error)
    }
    fn certify(&self, py: Python<'_>, doses: [Rational; 2]) -> PyResult<PyLoeweCertificate> {
        py.detach(|| {
            self.0
                .certify(doses.each_ref().map(|value| &value.0), Limits::default())
        })
        .map(PyLoeweCertificate)
        .map_err(symrs_error)
    }
    fn verify(&self, py: Python<'_>, models: [Py<PyDoseResponse>; 2]) -> PyResult<()> {
        let models = models.each_ref().map(|model| &model.get().0);
        py.detach(|| self.0.verify(models, Limits::default()))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let [first, second] = self.0.intercepts();
            let rows = [
                ("Effect", self.0.effect().to_string()),
                ("First intercept", first.dose().to_string()),
                ("Second intercept", second.dose().to_string()),
            ];
            html::card("LoeweIsobole", "Fixed-effect additivity", &rows)
        })
    }
}

/// Algebraic combination index and its exact comparison with additivity.
#[pyclass(frozen, name = "LoeweCertificate", module = "symrs.bio.pharmacology")]
struct PyLoeweCertificate(LoeweCertificate);

#[pymethods]
impl PyLoeweCertificate {
    #[getter]
    fn doses(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        fraction_pair(py, &self.0.doses)
    }
    #[getter]
    fn combination_index(&self) -> PyRealAlgebraic {
        self.0.combination_index.clone().into()
    }
    /// Returns -1, 0, or 1 for index below, equal to, or above one.
    #[getter]
    fn versus_additivity(&self) -> i8 {
        self.0.versus_additivity as i8
    }
    fn verify(&self, py: Python<'_>, isobole: &PyLoeweIsobole) -> PyResult<()> {
        py.detach(|| self.0.verify(&isobole.0, Limits::default()))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = [
                ("Combination index", self.0.combination_index.to_string()),
                ("Versus additivity", self.versus_additivity().to_string()),
            ];
            html::card("LoeweCertificate", "Fixed-effect comparison", &rows)
        })
    }
}

fn construction_limits(max_degree: Option<usize>) -> Limits {
    let limits = Limits::default();
    max_degree.map_or(limits, |degree| limits.with_max_degree(degree))
}

fn polynomial_expr(polynomial: &UniPolynomial) -> Expr {
    polynomial.to_polynomial(&Symbol::new("x")).to_expr()
}

/// An unconditional exact rational, extracted before native computation.
struct Rational(BigRational);

impl<'a, 'py> FromPyObject<'a, 'py> for Rational {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        rational(&value).map(Self)
    }
}

fn fraction_pair(
    py: Python<'_>,
    [first, second]: &[BigRational; 2],
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    Ok((fraction(py, first)?, fraction(py, second)?))
}
