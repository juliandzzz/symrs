//! Tangent-plane stability, binary solid–liquid equilibrium, and cocrystals.

use pyo3::prelude::*;
use symrs_statmech::thermodynamics::phase_stability as phase;

use crate::coerce::{Scalar, Variable, fraction, items, rational, variables};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex, rational_latex},
};
use crate::display::html;
use crate::numerics::PyRealBall;
use crate::support::symrs_error;

use super::{TpdLimits, interval_text};

type BinaryFusion<'py> = (PyRef<'py, FusionProperties>, PyRef<'py, FusionProperties>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<TpdCertificate>()?;
    module.add_class::<FusionProperties>()?;
    module.add_class::<SolidLiquidEquilibrium>()?;
    module.add_class::<EutecticCertificate>()?;
    module.add_class::<CocrystalProperties>()?;
    module.add_class::<BinaryEndmember>()?;
    module.add_class::<CocrystalEutecticCertificate>()?;
    module.add_function(wrap_pyfunction!(certify_tangent_plane_distance, module)?)?;
    module.add_function(wrap_pyfunction!(certify_binary_tpd, module)?)?;
    module.add_function(wrap_pyfunction!(binary_solid_liquid_equilibrium, module)?)?;
    module.add_function(wrap_pyfunction!(certify_binary_eutectic, module)?)?;
    module.add_function(wrap_pyfunction!(cocrystal_saturation_residual, module)?)?;
    module.add_function(wrap_pyfunction!(certify_cocrystal_eutectic, module)?)
}

/// Nonnegative tangent-plane distance on the simplex or a strict negative witness.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct TpdCertificate(phase::TpdCertificate);

#[pymethods]
impl TpdCertificate {
    #[getter]
    fn is_stable(&self) -> bool {
        matches!(self.0, phase::TpdCertificate::Stable { .. })
    }

    #[getter]
    fn certified_cells(&self) -> Option<usize> {
        match &self.0 {
            phase::TpdCertificate::Stable { certified_cells } => Some(*certified_cells),
            phase::TpdCertificate::Unstable { .. } => None,
        }
    }

    #[getter]
    fn composition(&self, py: Python<'_>) -> PyResult<Option<Vec<Py<PyAny>>>> {
        match &self.0 {
            phase::TpdCertificate::Stable { .. } => Ok(None),
            phase::TpdCertificate::Unstable { composition, .. } => {
                super::super::fractions(py, composition).map(Some)
            }
        }
    }

    #[getter]
    fn tpd(&self) -> Option<PyRealBall> {
        match &self.0 {
            phase::TpdCertificate::Stable { .. } => None,
            phase::TpdCertificate::Unstable { tpd, .. } => Some(tpd.clone().into()),
        }
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| match &self.0 {
            phase::TpdCertificate::Stable { certified_cells } => html::card(
                "Tangent-plane distance",
                "Stable on the closed simplex",
                &[("Certified cells", certified_cells.to_string())],
            ),
            phase::TpdCertificate::Unstable { composition, tpd } => html::card(
                "Tangent-plane distance",
                "Unstable: strict negative witness",
                &[
                    (
                        "Trial composition",
                        composition
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", "),
                    ),
                    ("TPD enclosure", interval_text(tpd)),
                ],
            ),
        })
    }
}

/// Certify TPD on the closed simplex using N−1 independent coordinates.
#[pyfunction]
#[pyo3(signature = (excess, coordinates, reference, *, limits=None))]
fn certify_tangent_plane_distance(
    py: Python<'_>,
    excess: Scalar,
    coordinates: Vec<Variable>,
    reference: &Bound<'_, PyAny>,
    limits: Option<&TpdLimits>,
) -> PyResult<TpdCertificate> {
    let coordinates = variables(coordinates);
    let reference = items(reference)?
        .map(|value| rational(&value?))
        .collect::<PyResult<Vec<_>>>()?;
    let limits = limits.map_or_else(phase::TpdLimits::default, |value| value.0);
    py.detach(|| phase::certify_tangent_plane_distance(&excess.0, &coordinates, &reference, limits))
        .map(TpdCertificate)
        .map_err(symrs_error)
}

/// Certify TPD for the binary composition (x, 1−x).
#[pyfunction]
#[pyo3(signature = (excess, composition, reference, *, limits=None))]
fn certify_binary_tpd(
    py: Python<'_>,
    excess: Scalar,
    composition: Variable,
    reference: &Bound<'_, PyAny>,
    limits: Option<&TpdLimits>,
) -> PyResult<TpdCertificate> {
    let reference = rational(reference)?;
    let limits = limits.map_or_else(phase::TpdLimits::default, |value| value.0);
    py.detach(|| phase::certify_binary_tpd(&excess.0, &composition.0, &reference, limits))
        .map(TpdCertificate)
        .map_err(symrs_error)
}

/// Pure-solid melting temperature and constant fusion enthalpy divided by R.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct FusionProperties(phase::FusionProperties);

#[pymethods]
impl FusionProperties {
    #[new]
    fn new(
        melting_temperature: &Bound<'_, PyAny>,
        fusion_enthalpy_over_r: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        phase::FusionProperties::new(
            rational(melting_temperature)?,
            rational(fusion_enthalpy_over_r)?,
        )
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn melting_temperature(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.melting_temperature())
    }

    #[getter]
    fn fusion_enthalpy_over_r(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.fusion_enthalpy_over_r())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"T_m={}\,\mathrm{{K}},\qquad \Delta H_{{\mathrm{{fus}}}}/R={}\,\mathrm{{K}}",
            rational_latex(self.0.melting_temperature()),
            rational_latex(self.0.fusion_enthalpy_over_r())
        ))
    }
}

/// Exact liquid log activities and pure-solid saturation equations.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct SolidLiquidEquilibrium(phase::SolidLiquidEquilibrium);

#[pymethods]
impl SolidLiquidEquilibrium {
    #[getter]
    fn log_activities(&self) -> (PyExpr, PyExpr) {
        let [first, second] = self.0.log_activities.clone().map(PyExpr::from_expr);
        (first, second)
    }

    #[getter]
    fn residuals(&self) -> (PyExpr, PyExpr) {
        let [first, second] = self.0.residuals.clone().map(PyExpr::from_expr);
        (first, second)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let [first, second] = &self.0.residuals;
            inline_math(&format!(
                r"\begin{{gathered}}{} = 0 \\ {} = 0\end{{gathered}}",
                latex(first),
                latex(second)
            ))
        })
    }
}

/// Construct exact Schröder–van Laar saturation equations.
#[pyfunction]
fn binary_solid_liquid_equilibrium(
    py: Python<'_>,
    fusion: BinaryFusion<'_>,
    composition: Variable,
    temperature: Scalar,
    excess: Scalar,
) -> PyResult<SolidLiquidEquilibrium> {
    let fusion = fusion_data(fusion);
    py.detach(|| {
        phase::binary_solid_liquid_equilibrium(&fusion, &composition.0, &temperature.0, &excess.0)
    })
    .map(SolidLiquidEquilibrium)
    .map_err(symrs_error)
}

/// Outward enclosures and strict sign witnesses for a binary eutectic.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct EutecticCertificate(phase::EutecticCertificate);

#[pymethods]
impl EutecticCertificate {
    #[getter]
    fn isolator(&self) -> PyRealBall {
        self.0.isolator().clone().into()
    }

    #[getter]
    fn mole_fraction(&self) -> PyRealBall {
        self.0.mole_fraction().clone().into()
    }

    #[getter]
    fn temperature(&self) -> PyRealBall {
        self.0.temperature().clone().into()
    }

    #[getter]
    fn residual_derivative(&self) -> PyRealBall {
        self.0.residual_derivative().clone().into()
    }

    #[getter]
    fn endpoint_residuals(&self) -> (PyRealBall, PyRealBall) {
        let [lower, upper] = self.0.endpoint_residuals();
        (lower.clone().into(), upper.clone().into())
    }

    #[getter]
    fn liquid_curvature_lower_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.liquid_curvature_lower_bound())
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            html::card(
                "Binary eutectic",
                "Unique stable liquid with both pure solids",
                &[
                    ("Mole fraction", interval_text(self.0.mole_fraction())),
                    ("Temperature (K)", interval_text(self.0.temperature())),
                    (
                        "Liquid curvature lower bound",
                        self.0.liquid_curvature_lower_bound().to_string(),
                    ),
                ],
            )
        })
    }
}

/// Certify the unique stable eutectic for a dimensionless, temperature-independent excess model.
#[pyfunction]
fn certify_binary_eutectic(
    py: Python<'_>,
    fusion: BinaryFusion<'_>,
    composition: Variable,
    excess: Scalar,
    isolator: &PyRealBall,
) -> PyResult<EutecticCertificate> {
    let fusion = fusion_data(fusion);
    py.detach(|| {
        phase::certify_binary_eutectic(&fusion, &composition.0, &excess.0, isolator.as_ball())
    })
    .map(EutecticCertificate)
    .map_err(symrs_error)
}

/// Cocrystal stoichiometry and a van't Hoff solubility product.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct CocrystalProperties(phase::CocrystalProperties);

#[pymethods]
impl CocrystalProperties {
    #[new]
    fn new(
        stoichiometry: (u32, u32),
        log_k_intercept: Scalar,
        dissolution_enthalpy_over_r: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        phase::CocrystalProperties::new(
            [stoichiometry.0, stoichiometry.1],
            log_k_intercept.0,
            rational(dissolution_enthalpy_over_r)?,
        )
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn stoichiometry(&self) -> (u32, u32) {
        let [first, second] = self.0.stoichiometry();
        (first, second)
    }

    #[getter]
    fn log_k_intercept(&self) -> PyExpr {
        PyExpr::from_expr(self.0.log_k_intercept().clone())
    }

    #[getter]
    fn dissolution_enthalpy_over_r(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.dissolution_enthalpy_over_r())
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let [m, n] = self.0.stoichiometry();
            inline_math(&format!(
                r"A_{{{m}}}B_{{{n}}}:\quad \ln K_{{\mathrm{{sp}}}}(T) = {} - \frac{{{}}}{{T}}",
                latex(self.0.log_k_intercept()),
                rational_latex(self.0.dissolution_enthalpy_over_r()),
            ))
        })
    }
}

/// Pure solid coexisting with the cocrystal and liquid.
#[pyclass(eq, from_py_object, frozen, module = "symrs.statmech.thermodynamics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum BinaryEndmember {
    First,
    Second,
}

#[pymethods]
impl BinaryEndmember {
    fn _repr_latex_(&self) -> String {
        inline_math(match self {
            Self::First => "x_1=1",
            Self::Second => "x_1=0",
        })
    }
}

/// Exact cocrystal saturation residual; positive means supersaturation.
#[pyfunction]
fn cocrystal_saturation_residual(
    py: Python<'_>,
    cocrystal: &CocrystalProperties,
    composition: Variable,
    temperature: Scalar,
    excess: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| {
        phase::cocrystal_saturation_residual(
            &cocrystal.0,
            &composition.0,
            &temperature.0,
            &excess.0,
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Certify one cocrystal–pure solid eutectic and exclude the competing endmember.
#[pyfunction]
fn certify_cocrystal_eutectic(
    py: Python<'_>,
    fusion: BinaryFusion<'_>,
    cocrystal: &CocrystalProperties,
    endmember: BinaryEndmember,
    composition: Variable,
    excess: Scalar,
    isolator: &PyRealBall,
) -> PyResult<CocrystalEutecticCertificate> {
    let fusion = fusion_data(fusion);
    py.detach(|| {
        phase::certify_cocrystal_eutectic(
            &fusion,
            &cocrystal.0,
            endmember.into(),
            &composition.0,
            &excess.0,
            isolator.as_ball(),
        )
    })
    .map(CocrystalEutecticCertificate)
    .map_err(symrs_error)
}

/// Certified cocrystal–liquid–endmember equilibrium with strict sign bounds.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct CocrystalEutecticCertificate(phase::CocrystalEutecticCertificate);

#[pymethods]
impl CocrystalEutecticCertificate {
    #[getter]
    fn endmember(&self) -> BinaryEndmember {
        match self.0.endmember() {
            phase::BinaryEndmember::First => BinaryEndmember::First,
            phase::BinaryEndmember::Second => BinaryEndmember::Second,
        }
    }

    #[getter]
    fn mole_fraction(&self) -> PyRealBall {
        self.0.mole_fraction().clone().into()
    }

    #[getter]
    fn temperature(&self) -> PyRealBall {
        self.0.temperature().clone().into()
    }

    #[getter]
    fn other_solid_residual(&self) -> PyRealBall {
        self.0.other_solid_residual().clone().into()
    }

    #[getter]
    fn oriented_derivative(&self) -> PyRealBall {
        self.0.oriented_derivative().clone().into()
    }

    #[getter]
    fn endpoint_residuals(&self) -> (PyRealBall, PyRealBall) {
        let [lower, upper] = self.0.endpoint_residuals();
        (lower.clone().into(), upper.clone().into())
    }

    #[getter]
    fn liquid_curvature_lower_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.liquid_curvature_lower_bound())
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            html::card(
                "Cocrystal eutectic",
                "Competing pure solid certified undersaturated",
                &[
                    ("Endmember", format!("{:?}", self.0.endmember())),
                    ("Mole fraction", interval_text(self.0.mole_fraction())),
                    ("Temperature (K)", interval_text(self.0.temperature())),
                    (
                        "Other solid residual",
                        interval_text(self.0.other_solid_residual()),
                    ),
                ],
            )
        })
    }
}

impl From<BinaryEndmember> for phase::BinaryEndmember {
    fn from(endmember: BinaryEndmember) -> Self {
        match endmember {
            BinaryEndmember::First => Self::First,
            BinaryEndmember::Second => Self::Second,
        }
    }
}

fn fusion_data((first, second): BinaryFusion<'_>) -> [phase::FusionProperties; 2] {
    [first.0.clone(), second.0.clone()]
}
