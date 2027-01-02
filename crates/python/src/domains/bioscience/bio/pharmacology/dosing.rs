//! Certified steady-state windows and finite-horizon symbolic bolus schedules.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_algebra::ball::RealBall;
use symrs_bio::pharmacology::dosing::{
    schedule::{BolusInterval, BolusSchedule, BolusStage},
    window::{
        self, ConcentrationExtrema, DoseParameterBox, DosingRegimen, DosingRoute,
        RationalDosePoint, TherapeuticWindow, WindowInconclusive, WindowLimits, WindowOutcome,
        WindowViolation, WindowWitness,
    },
};

use crate::coerce::{Scalar, Variable, fraction, rational, variables};
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html;
use crate::numerics::NlpProblem;
use crate::numerics::PyRealBall;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTherapeuticWindow>()?;
    module.add_class::<PyDosingRoute>()?;
    module.add_class::<PyDoseParameterBox>()?;
    module.add_class::<PyWindowOutcome>()?;
    module.add_class::<PyConcentrationExtrema>()?;
    module.add_class::<PyWindowWitness>()?;
    module.add_class::<PyRationalDosePoint>()?;
    module.add_function(wrap_pyfunction!(certify_therapeutic_window, module)?)?;
    module.add_class::<PyBolusInterval>()?;
    module.add_class::<PyBolusStage>()?;
    module.add_class::<PyBolusSchedule>()
}

/// Closed concentration target with exact rational endpoints.
#[pyclass(frozen, name = "TherapeuticWindow", module = "symrs.bio.pharmacology")]
struct PyTherapeuticWindow(TherapeuticWindow);

#[pymethods]
impl PyTherapeuticWindow {
    #[new]
    fn new(minimum: &Bound<'_, PyAny>, maximum: &Bound<'_, PyAny>) -> PyResult<Self> {
        TherapeuticWindow::new(rational(minimum)?, rational(maximum)?)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn minimum(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.minimum())
    }
    #[getter]
    fn maximum(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.maximum())
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let lower = rational_latex(self.0.minimum());
            let upper = rational_latex(self.0.maximum());
            inline_math(&format!("[{lower}, {upper}]"))
        })
    }
}

/// Route-specific interval parameters for a repeated one-compartment dose.
#[pyclass(frozen, name = "DosingRoute", module = "symrs.bio.pharmacology")]
struct PyDosingRoute(DosingRoute<RealBall>);

#[pymethods]
impl PyDosingRoute {
    #[staticmethod]
    fn iv_bolus() -> Self {
        Self(DosingRoute::IvBolus)
    }
    #[staticmethod]
    fn iv_infusion(duration: &PyRealBall) -> Self {
        Self(DosingRoute::IvInfusion {
            duration: duration.as_ball().clone(),
        })
    }
    #[staticmethod]
    fn oral(absorption_rate: &PyRealBall, bioavailability: &PyRealBall) -> Self {
        Self(DosingRoute::Oral {
            absorption_rate: absorption_rate.as_ball().clone(),
            bioavailability: bioavailability.as_ball().clone(),
        })
    }
    #[getter]
    fn kind(&self) -> &'static str {
        route_kind(&self.0)
    }
    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| html::card("DosingRoute", self.kind(), &route_rows(&self.0, ball_text)))
    }
}

/// Independent intervals for a periodic steady-state one-compartment regimen.
#[pyclass(frozen, name = "DoseParameterBox", module = "symrs.bio.pharmacology")]
struct PyDoseParameterBox(DoseParameterBox);

#[pymethods]
impl PyDoseParameterBox {
    #[new]
    fn new(
        amount: &PyRealBall,
        volume: &PyRealBall,
        elimination_rate: &PyRealBall,
        interval: &PyRealBall,
        route: &PyDosingRoute,
    ) -> Self {
        Self(DoseParameterBox {
            amount: amount.as_ball().clone(),
            volume: volume.as_ball().clone(),
            elimination_rate: elimination_rate.as_ball().clone(),
            interval: interval.as_ball().clone(),
            route: route.0.clone(),
        })
    }
    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| regimen_card(&self.0, "DoseParameterBox", ball_text))
    }
}

/// Checks the closed window over every parameter point and the whole steady-state cycle.
#[pyfunction]
#[pyo3(signature = (parameters, window, *, max_boxes=None, max_depth=None))]
fn certify_therapeutic_window(
    py: Python<'_>,
    parameters: &PyDoseParameterBox,
    window: &PyTherapeuticWindow,
    max_boxes: Option<usize>,
    max_depth: Option<u32>,
) -> PyResult<PyWindowOutcome> {
    let mut limits = WindowLimits::default();
    if let Some(max_boxes) = max_boxes {
        limits = limits.with_max_boxes(max_boxes);
    }
    if let Some(max_depth) = max_depth {
        limits = limits.with_max_depth(max_depth);
    }
    py.detach(|| window::certify_therapeutic_window(&parameters.0, &window.0, limits))
        .map(PyWindowOutcome)
        .map_err(symrs_error)
}

/// A universal certificate, a strict counterexample, or an inconclusive search.
#[pyclass(frozen, name = "WindowOutcome", module = "symrs.bio.pharmacology")]
struct PyWindowOutcome(WindowOutcome);

#[pymethods]
impl PyWindowOutcome {
    #[getter]
    fn status(&self) -> &'static str {
        match self.0 {
            WindowOutcome::Certified(_) => "certified",
            WindowOutcome::Violated(_) => "violated",
            WindowOutcome::Inconclusive(_) => "inconclusive",
        }
    }
    /// Enclosures over the whole input box, available only for certified outcomes.
    #[getter]
    fn extrema(&self) -> Option<PyConcentrationExtrema> {
        match &self.0 {
            WindowOutcome::Certified(value) => Some(PyConcentrationExtrema(value.as_ref().clone())),
            _ => None,
        }
    }
    #[getter]
    fn witness(&self) -> Option<PyWindowWitness> {
        match &self.0 {
            WindowOutcome::Violated(value) => Some(PyWindowWitness(value.as_ref().clone())),
            _ => None,
        }
    }
    #[getter]
    fn reason(&self) -> Option<&'static str> {
        let WindowOutcome::Inconclusive(reason) = &self.0 else {
            return None;
        };
        Some(match reason {
            WindowInconclusive::BoxLimit => "box_limit",
            WindowInconclusive::DepthLimit => "depth_limit",
            WindowInconclusive::UnresolvedPoint => "unresolved_point",
            WindowInconclusive::Arithmetic(_) => "arithmetic",
        })
    }
    #[getter]
    fn arithmetic_error(&self) -> Option<String> {
        match &self.0 {
            WindowOutcome::Inconclusive(WindowInconclusive::Arithmetic(error)) => {
                Some(error.to_string())
            }
            _ => None,
        }
    }
    fn _repr_html_(&self) -> String {
        let mut rows = Vec::new();
        if let Some(reason) = self.reason() {
            rows.push(("Reason", reason.to_owned()));
        }
        if let Some(error) = self.arithmetic_error() {
            rows.push(("Arithmetic error", error));
        }
        html::card("WindowOutcome", self.status(), &rows)
    }
}

/// Rigorous enclosures of the cycle minimum and cycle maximum.
#[pyclass(
    frozen,
    name = "ConcentrationExtrema",
    module = "symrs.bio.pharmacology"
)]
struct PyConcentrationExtrema(ConcentrationExtrema);

#[pymethods]
impl PyConcentrationExtrema {
    #[getter]
    fn trough(&self) -> PyRealBall {
        self.0.trough.clone().into()
    }
    #[getter]
    fn peak(&self) -> PyRealBall {
        self.0.peak.clone().into()
    }
    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| extrema_card(&self.0, "ConcentrationExtrema", "Certified enclosures"))
    }
}

/// Strict violation at one exact rational parameter point in the search box.
#[pyclass(frozen, name = "WindowWitness", module = "symrs.bio.pharmacology")]
struct PyWindowWitness(WindowWitness);

#[pymethods]
impl PyWindowWitness {
    #[getter]
    fn point(&self) -> PyRationalDosePoint {
        PyRationalDosePoint(self.0.point.clone())
    }
    #[getter]
    fn extrema(&self) -> PyConcentrationExtrema {
        PyConcentrationExtrema(self.0.extrema.clone())
    }
    #[getter]
    fn violation(&self) -> &'static str {
        match self.0.violation {
            WindowViolation::TroughBelowMinimum => "trough_below_minimum",
            WindowViolation::PeakAboveMaximum => "peak_above_maximum",
        }
    }
    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| extrema_card(&self.0.extrema, "WindowWitness", self.violation()))
    }
}

/// Exact witness coordinates, including only the applicable route parameters.
#[pyclass(frozen, name = "RationalDosePoint", module = "symrs.bio.pharmacology")]
struct PyRationalDosePoint(RationalDosePoint);

#[pymethods]
impl PyRationalDosePoint {
    #[getter]
    fn amount(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.amount)
    }
    #[getter]
    fn volume(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.volume)
    }
    #[getter]
    fn elimination_rate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.elimination_rate)
    }
    #[getter]
    fn interval(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.interval)
    }
    #[getter]
    fn route(&self) -> &'static str {
        route_kind(&self.0.route)
    }
    #[getter]
    fn duration(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0.route {
            DosingRoute::IvInfusion { duration } => fraction(py, duration).map(Some),
            _ => Ok(None),
        }
    }
    #[getter]
    fn absorption_rate(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0.route {
            DosingRoute::Oral {
                absorption_rate, ..
            } => fraction(py, absorption_rate).map(Some),
            _ => Ok(None),
        }
    }
    #[getter]
    fn bioavailability(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0.route {
            DosingRoute::Oral {
                bioavailability, ..
            } => fraction(py, bioavailability).map(Some),
            _ => Ok(None),
        }
    }
    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| regimen_card(&self.0, "RationalDosePoint", ToString::to_string))
    }
}

/// Fixed positive duration or a decision variable with a positive rational lower bound.
#[pyclass(frozen, name = "BolusInterval", module = "symrs.bio.pharmacology")]
struct PyBolusInterval(BolusInterval);

#[pymethods]
impl PyBolusInterval {
    #[staticmethod]
    fn fixed(duration: Scalar) -> Self {
        Self(BolusInterval::Fixed(duration.0))
    }
    #[staticmethod]
    fn decision(time: Variable, minimum: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(BolusInterval::Decision {
            time: time.0,
            minimum: rational(minimum)?,
        }))
    }
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            BolusInterval::Fixed(_) => "fixed",
            BolusInterval::Decision { .. } => "decision",
        }
    }
    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            inline_math(&match &self.0 {
                BolusInterval::Fixed(duration) => latex(duration),
                BolusInterval::Decision { time, minimum } => format!(
                    r"{} \ge {}",
                    latex(&Expr::from(time)),
                    rational_latex(minimum)
                ),
            })
        })
    }
}

/// One bolus and the subsequent elimination interval in a finite schedule.
#[pyclass(
    frozen,
    from_py_object,
    name = "BolusStage",
    module = "symrs.bio.pharmacology"
)]
#[derive(Clone)]
struct PyBolusStage(BolusStage);

#[pymethods]
impl PyBolusStage {
    #[new]
    #[pyo3(signature = (dose, interval, next_trough, cost=None, feedback=None))]
    fn new(
        dose: Variable,
        interval: &PyBolusInterval,
        next_trough: Variable,
        cost: Option<Scalar>,
        feedback: Option<Scalar>,
    ) -> Self {
        Self(BolusStage {
            dose: dose.0,
            interval: interval.0.clone(),
            next_trough: next_trough.0,
            cost: cost_or_zero(cost),
            feedback: feedback.map(|value| value.0),
        })
    }
    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut rows = vec![
                ("Dose", self.0.dose.name().to_owned()),
                ("Next trough", self.0.next_trough.name().to_owned()),
                ("Cost", inline_math(&latex(&self.0.cost))),
            ];
            if let Some(rule) = &self.0.feedback {
                rows.push(("Feedback", inline_math(&latex(rule))));
            }
            html::card("BolusStage", "One bolus and elimination interval", &rows)
        })
    }
}

/// Finite schedule whose whole-cycle inequalities are enforced by sparse NLP transcription.
#[pyclass(frozen, name = "BolusSchedule", module = "symrs.bio.pharmacology")]
struct PyBolusSchedule(BolusSchedule);

#[pymethods]
impl PyBolusSchedule {
    #[new]
    #[pyo3(signature = (initial_trough, initial_concentration, volume, elimination_rate, stages, *, fixed_parameters=Vec::new(), policy_parameters=Vec::new(), terminal_cost=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        initial_trough: Variable,
        initial_concentration: Scalar,
        volume: Scalar,
        elimination_rate: Scalar,
        stages: Vec<PyBolusStage>,
        fixed_parameters: Vec<Variable>,
        policy_parameters: Vec<Variable>,
        terminal_cost: Option<Scalar>,
    ) -> Self {
        Self(BolusSchedule {
            initial_trough: initial_trough.0,
            initial_concentration: initial_concentration.0,
            volume: volume.0,
            elimination_rate: elimination_rate.0,
            fixed_parameters: variables(fixed_parameters),
            policy_parameters: variables(policy_parameters),
            stages: stages.into_iter().map(|stage| stage.0).collect(),
            terminal_cost: cost_or_zero(terminal_cost),
        })
    }
    /// Returns the native sparse NLP; use its kkt_system method for necessary KKT conditions.
    fn nlp(&self, py: Python<'_>, window: &PyTherapeuticWindow) -> PyResult<NlpProblem> {
        py.detach(|| self.0.nlp(&window.0))
            .map(NlpProblem::from)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self, py: Python<'_>) -> String {
        let terminal_cost = py.detach(|| inline_math(&latex(&self.0.terminal_cost)));
        let rows = [
            ("Stages", self.0.stages.len().to_string()),
            ("Terminal cost", terminal_cost),
        ];
        html::card("BolusSchedule", "Finite IV bolus schedule", &rows)
    }
}

fn route_kind<T>(route: &DosingRoute<T>) -> &'static str {
    match route {
        DosingRoute::IvBolus => "iv_bolus",
        DosingRoute::IvInfusion { .. } => "iv_infusion",
        DosingRoute::Oral { .. } => "oral",
    }
}

fn ball_text(ball: &RealBall) -> String {
    format!("[{}, {}]", ball.lower(), ball.upper())
}

fn extrema_card(extrema: &ConcentrationExtrema, title: &str, subtitle: &str) -> String {
    let rows = [
        ("Trough", ball_text(&extrema.trough)),
        ("Peak", ball_text(&extrema.peak)),
    ];
    html::card(title, subtitle, &rows)
}

fn regimen_card<T>(regimen: &DosingRegimen<T>, title: &str, text: impl Fn(&T) -> String) -> String {
    let mut rows = vec![
        ("Amount per cycle", text(&regimen.amount)),
        ("Volume", text(&regimen.volume)),
        ("Elimination rate", text(&regimen.elimination_rate)),
        ("Interval", text(&regimen.interval)),
    ];
    rows.extend(route_rows(&regimen.route, text));
    html::card(title, route_kind(&regimen.route), &rows)
}

fn route_rows<T>(
    route: &DosingRoute<T>,
    text: impl Fn(&T) -> String,
) -> Vec<(&'static str, String)> {
    match route {
        DosingRoute::IvBolus => vec![],
        DosingRoute::IvInfusion { duration } => vec![("Duration", text(duration))],
        DosingRoute::Oral {
            absorption_rate,
            bioavailability,
        } => vec![
            ("Absorption rate", text(absorption_rate)),
            ("Bioavailability", text(bioavailability)),
        ],
    }
}

fn cost_or_zero(cost: Option<Scalar>) -> Expr {
    cost.map_or_else(|| Expr::integer(0), |value| value.0)
}
