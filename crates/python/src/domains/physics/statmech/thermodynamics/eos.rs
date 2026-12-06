//! Cubic EOS, exact compressibility roots, and strict Gibbs ordering.

use pyo3::prelude::*;
use symrs_statmech::thermodynamics::{eos, phase_stability as phase};

use crate::coerce::{Scalar, scalars, wrap_exprs};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::numerics::PyRealBall;
use crate::solvers::roots::RealRoot;
use crate::support::symrs_error;

use super::interval_text;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CubicEos>()?;
    module.add_class::<CubicParameters>()?;
    module.add_class::<CriticalConstants>()?;
    module.add_class::<CubicMixture>()?;
    module.add_class::<GibbsRoot>()?;
    module.add_class::<GibbsRootCertificate>()?;
    module.add_function(wrap_pyfunction!(isolate_compressibility_roots, module)?)?;
    module.add_function(wrap_pyfunction!(select_minimum_gibbs_root, module)?)
}

/// Models in the convention P = RT/(v - b) - a/(v² + u b v + w b²).
#[pyclass(eq, from_py_object, frozen, module = "symrs.statmech.thermodynamics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum CubicEos {
    VanDerWaals,
    RedlichKwong,
    SoaveRedlichKwong,
    PengRobinson,
}

#[pymethods]
impl CubicEos {
    /// Integer coefficients (u, w) of the attraction denominator.
    #[getter]
    fn shape(&self) -> (i32, i32) {
        self.native().shape()
    }

    /// Monic polynomial in compressibility Z at reduced A and B.
    fn compressibility_polynomial(
        &self,
        py: Python<'_>,
        z: Scalar,
        a: Scalar,
        b: Scalar,
    ) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.native().compressibility_polynomial(&z.0, &a.0, &b.0)))
    }

    /// Exact dimensionless pure-fluid constants.
    fn critical_constants(&self, py: Python<'_>) -> CriticalConstants {
        py.detach(|| CriticalConstants(self.native().critical_constants()))
    }

    /// Isothermal attraction and covolume from pure-fluid critical data.
    fn pure_parameters(
        &self,
        py: Python<'_>,
        temperature: Scalar,
        critical_temperature: Scalar,
        critical_pressure: Scalar,
        acentric_factor: Scalar,
        gas_constant: Scalar,
    ) -> PyResult<CubicParameters> {
        py.detach(|| {
            self.native().pure_parameters(
                &temperature.0,
                &critical_temperature.0,
                &critical_pressure.0,
                &acentric_factor.0,
                &gas_constant.0,
            )
        })
        .map(CubicParameters)
        .map_err(symrs_error)
    }

    /// EOS pressure at molar volume v and thermal energy rt.
    fn pressure(
        &self,
        py: Python<'_>,
        parameters: &CubicParameters,
        v: Scalar,
        rt: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| self.native().pressure(&parameters.0, &v.0, &rt.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// First isothermal molar-volume derivative.
    fn pressure_derivative(
        &self,
        py: Python<'_>,
        parameters: &CubicParameters,
        v: Scalar,
        rt: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            self.native()
                .pressure_derivative(&parameters.0, &v.0, &rt.0)
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    /// Second isothermal molar-volume derivative.
    fn pressure_second_derivative(
        &self,
        py: Python<'_>,
        parameters: &CubicParameters,
        v: Scalar,
        rt: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            self.native()
                .pressure_second_derivative(&parameters.0, &v.0, &rt.0)
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    /// Numerator of the pressure derivative on v > b.
    fn spinodal(
        &self,
        py: Python<'_>,
        parameters: &CubicParameters,
        v: Scalar,
        rt: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| self.native().spinodal(&parameters.0, &v.0, &rt.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Molar residual Helmholtz energy divided by RT at equal T, v, x.
    fn residual_helmholtz_over_rt(
        &self,
        py: Python<'_>,
        parameters: &CubicParameters,
        v: Scalar,
        rt: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            self.native()
                .residual_helmholtz_over_rt(&parameters.0, &v.0, &rt.0)
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    /// Integrate the reciprocal attraction denominator from v to infinity.
    fn attraction_integral(&self, py: Python<'_>, v: Scalar, b: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.native().attraction_integral(&v.0, &b.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Partial molar residual Helmholtz departures at equal T, v, x.
    fn residual_chemical_potentials(
        &self,
        py: Python<'_>,
        mixture: &CubicMixture,
        v: Scalar,
        rt: Scalar,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.native()
                .residual_chemical_potentials(&mixture.0, &v.0, &rt.0)
        })
        .map(wrap_exprs)
        .map_err(symrs_error)
    }

    /// Natural log fugacity coefficients at the positive EOS pressure.
    fn ln_fugacity_coefficients(
        &self,
        py: Python<'_>,
        mixture: &CubicMixture,
        v: Scalar,
        rt: Scalar,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.native()
                .ln_fugacity_coefficients(&mixture.0, &v.0, &rt.0)
        })
        .map(wrap_exprs)
        .map_err(symrs_error)
    }

    /// Dimensionless residual Gibbs energy for the supplied Z, A and B.
    fn reduced_residual_gibbs(
        &self,
        py: Python<'_>,
        z: Scalar,
        a: Scalar,
        b: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| self.native().reduced_residual_gibbs(&z.0, &a.0, &b.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let denominator = match self {
            Self::VanDerWaals => "v^2",
            Self::RedlichKwong | Self::SoaveRedlichKwong => "v^2+bv",
            Self::PengRobinson => "v^2+2bv-b^2",
        };
        inline_math(&format!(
            r"P=\frac{{RT}}{{v-b}}-\frac{{a(T)}}{{{denominator}}}"
        ))
    }
}

impl CubicEos {
    const fn native(self) -> eos::CubicEos {
        match self {
            Self::VanDerWaals => eos::CubicEos::VanDerWaals,
            Self::RedlichKwong => eos::CubicEos::RedlichKwong,
            Self::SoaveRedlichKwong => eos::CubicEos::SoaveRedlichKwong,
            Self::PengRobinson => eos::CubicEos::PengRobinson,
        }
    }
}

/// Isothermal attraction a(T) and covolume b, for a pure or mixed fluid.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct CubicParameters(eos::CubicParameters);

#[pymethods]
impl CubicParameters {
    #[new]
    fn new(a: Scalar, b: Scalar) -> Self {
        Self(eos::CubicParameters { a: a.0, b: b.0 })
    }

    #[getter]
    fn a(&self) -> PyExpr {
        PyExpr::from_expr(self.0.a.clone())
    }

    #[getter]
    fn b(&self) -> PyExpr {
        PyExpr::from_expr(self.0.b.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&parameter_latex(&self.0))
    }
}

/// Exact dimensionless pure-fluid constants at the critical point.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct CriticalConstants(eos::CriticalConstants);

#[pymethods]
impl CriticalConstants {
    #[getter]
    fn omega_a(&self) -> PyExpr {
        PyExpr::from_expr(self.0.omega_a.clone())
    }

    #[getter]
    fn omega_b(&self) -> PyExpr {
        PyExpr::from_expr(self.0.omega_b.clone())
    }

    #[getter]
    fn volume_over_b(&self) -> PyExpr {
        PyExpr::from_expr(self.0.volume_over_b.clone())
    }

    #[getter]
    fn z(&self) -> PyExpr {
        PyExpr::from_expr(self.0.z.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\Omega_a={},\quad\Omega_b={},\quad v_c/b={},\quad Z_c={}",
            latex(&self.0.omega_a),
            latex(&self.0.omega_b),
            latex(&self.0.volume_over_b),
            latex(&self.0.z),
        ))
    }
}

/// One-fluid mixture with classical quadratic attraction mixing.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct CubicMixture(eos::CubicMixture);

#[pymethods]
impl CubicMixture {
    #[new]
    #[pyo3(signature = (components, fractions, kij=None))]
    fn new(
        py: Python<'_>,
        components: Vec<PyRef<'_, CubicParameters>>,
        fractions: Vec<Scalar>,
        kij: Option<Vec<Vec<Scalar>>>,
    ) -> PyResult<Self> {
        let components: Vec<_> = components
            .into_iter()
            .map(|parameters| parameters.0.clone())
            .collect();
        let fractions = scalars(fractions);
        let kij = kij.map(|matrix| matrix.into_iter().map(scalars).collect::<Vec<_>>());
        py.detach(|| eos::CubicMixture::new(&components, &fractions, kij.as_deref()))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn parameters(&self) -> CubicParameters {
        CubicParameters(self.0.parameters().clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&parameter_latex(self.0.parameters()))
    }
}

/// Isolate all distinct real roots in ascending order, including unphysical ones.
#[pyfunction]
fn isolate_compressibility_roots(
    py: Python<'_>,
    eos: CubicEos,
    a: Scalar,
    b: Scalar,
) -> PyResult<Vec<RealRoot>> {
    let roots = py
        .detach(|| phase::isolate_compressibility_roots(eos.native(), &a.0, &b.0))
        .map_err(symrs_error)?;
    Ok(roots.iter().map(python_root).collect())
}

/// Certify a strict Gibbs minimum among physical roots Z > B.
#[pyfunction]
#[pyo3(signature = (eos, a, b, *, precision_bits=None, max_refinements=None))]
fn select_minimum_gibbs_root(
    py: Python<'_>,
    eos: CubicEos,
    a: Scalar,
    b: Scalar,
    precision_bits: Option<u32>,
    max_refinements: Option<usize>,
) -> PyResult<GibbsRootCertificate> {
    let mut limits = phase::CompressibilityLimits::default();
    if let Some(bits) = precision_bits {
        limits = limits.with_precision_bits(bits);
    }
    if let Some(refinements) = max_refinements {
        limits = limits.with_max_refinements(refinements);
    }
    py.detach(|| phase::select_minimum_gibbs_root(eos.native(), &a.0, &b.0, limits))
        .map(GibbsRootCertificate)
        .map_err(symrs_error)
}

/// A physical compressibility root and its Gibbs enclosure.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct GibbsRoot(phase::GibbsRoot);

#[pymethods]
impl GibbsRoot {
    #[getter]
    fn root(&self) -> RealRoot {
        python_root(self.0.root())
    }

    #[getter]
    fn gibbs_over_rt(&self) -> PyRealBall {
        self.0.gibbs_over_rt().clone().into()
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| html::table(&["Z isolator", "Gibbs / RT"], &[gibbs_row(&self.0)]))
    }
}

/// Strict Gibbs ordering certificate with a unique minimizing root.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct GibbsRootCertificate(phase::GibbsRootCertificate);

#[pymethods]
impl GibbsRootCertificate {
    #[getter]
    fn minimum(&self) -> GibbsRoot {
        GibbsRoot(self.0.minimum().clone())
    }

    #[getter]
    fn alternatives(&self) -> Vec<GibbsRoot> {
        self.0
            .alternatives()
            .iter()
            .cloned()
            .map(GibbsRoot)
            .collect()
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows: Vec<_> = std::iter::once(self.0.minimum())
                .zip(std::iter::once("Minimum"))
                .chain(
                    self.0
                        .alternatives()
                        .iter()
                        .zip(std::iter::repeat("Alternative")),
                )
                .map(|(root, label)| {
                    let mut row = vec![label.to_owned()];
                    row.extend(gibbs_row(root));
                    row
                })
                .collect();
            html::table(&["Phase branch", "Z isolator", "Gibbs / RT"], &rows)
        })
    }
}

fn parameter_latex(parameters: &eos::CubicParameters) -> String {
    format!(
        r"a = {},\quad b = {}",
        latex(&parameters.a),
        latex(&parameters.b)
    )
}

fn python_root(root: &phase::CompressibilityRoot) -> RealRoot {
    RealRoot {
        value: root.value().clone(),
        multiplicity: Some(root.multiplicity()),
    }
}

fn gibbs_row(root: &phase::GibbsRoot) -> Vec<String> {
    let interval = root.root().value().isolating_interval();
    vec![
        format!("({}, {})", interval.lower(), interval.upper()),
        interval_text(root.gibbs_over_rt()),
    ]
}
