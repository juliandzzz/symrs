//! Markov jump chains, entropy production, and winding-current large deviations.

use pyo3::prelude::*;
use symrs_statmech::noneq::markov;

use crate::coerce::{Rows, Scalar, expressions, guarded_matrix_rows, scalars};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html::{card, table};
use crate::display::svg::{Arrow, directed_graph_svg};
use crate::solvers::roots::RealRoot;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<JumpChannel>()?;
    module.add_class::<MarkovChain>()?;
    module.add_class::<DetailedBalance>()?;
    module.add_class::<FundamentalCycle>()?;
    module.add_class::<SchnakenbergTerm>()?;
    module.add_class::<EntropyProduction>()?;
    module.add_class::<MarkovRing>()?;
    module.add_class::<RingSpectralValue>()?;
    module.add_class::<RingRate>()
}

/// A physical pair of rates; different channels may share the same endpoints.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct JumpChannel(markov::JumpChannel);

#[pymethods]
impl JumpChannel {
    #[new]
    fn new(source: usize, destination: usize, forward: Scalar, reverse: Scalar) -> PyResult<Self> {
        markov::JumpChannel::new(source, destination, forward.0, reverse.0)
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn endpoints(&self) -> (usize, usize) {
        self.0.endpoints()
    }
    #[getter]
    fn rates(&self) -> (PyExpr, PyExpr) {
        let (forward, reverse) = self.0.rates();
        (
            PyExpr::from_expr(forward.clone()),
            PyExpr::from_expr(reverse.clone()),
        )
    }
    fn _repr_latex_(&self) -> String {
        let (source, destination) = self.0.endpoints();
        let (forward, reverse) = self.0.rates();
        inline_math(&format!(
            r"{}\;\substack{{\xrightarrow{{{}}}\\ \xleftarrow{{{}}}}}\;{}",
            source,
            latex(forward),
            latex(reverse),
            destination
        ))
    }

    fn __repr__(&self) -> String {
        let (source, destination) = self.0.endpoints();
        let (forward, reverse) = self.0.rates();
        format!("JumpChannel({source}, {destination}, {forward}, {reverse})")
    }
}

/// Finite continuous-time Markov chain with row generator Q and one closed class.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct MarkovChain(markov::MarkovChain);

#[pymethods]
impl MarkovChain {
    #[new]
    fn new(py: Python<'_>, states: usize, channels: Vec<Py<JumpChannel>>) -> PyResult<Self> {
        let channels = channels
            .iter()
            .map(|channel| channel.get().0.clone())
            .collect();
        py.detach(|| {
            markov::MarkovChain::new(states, channels)
                .map(Self)
                .map_err(symrs_error)
        })
    }
    #[getter]
    fn states(&self) -> usize {
        self.0.states()
    }
    #[getter]
    fn channels(&self) -> Vec<JumpChannel> {
        self.0.channels().iter().cloned().map(JumpChannel).collect()
    }
    /// Q acts on column observables; a row probability law evolves as dp/dt = pQ.
    fn generator(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.generator().map_err(symrs_error)?))
    }
    /// One pair (forward, reverse) per input channel, plus optional sojourn weights.
    #[pyo3(signature = (field, increments, *, sojourn = None))]
    fn tilted_generator(
        &self,
        py: Python<'_>,
        field: Scalar,
        increments: Vec<(Scalar, Scalar)>,
        sojourn: Option<Vec<Scalar>>,
    ) -> PyResult<Rows> {
        py.detach(|| {
            let increments: Vec<_> = increments
                .into_iter()
                .map(|(forward, reverse)| [forward.0, reverse.0])
                .collect();
            let sojourn = sojourn.map(scalars);
            guarded_matrix_rows(
                &self
                    .0
                    .tilted_generator(&field.0, &increments, sojourn.as_deref())
                    .map_err(symrs_error)?,
            )
        })
    }
    /// Unique stationary law in state order, with zero mass on transient states.
    fn stationary_distribution(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .stationary_distribution()
                .map(expressions)
                .map_err(symrs_error)
        })
    }
    /// Test channel balance by exact normalization on the positive-rate support.
    fn detailed_balance(&self, py: Python<'_>) -> DetailedBalance {
        py.detach(|| match self.0.detailed_balance() {
            markov::DetailedBalance::Satisfied => DetailedBalance::Satisfied,
            markov::DetailedBalance::Violated => DetailedBalance::Violated,
            markov::DetailedBalance::Undetermined => DetailedBalance::Undetermined,
        })
    }
    fn cycle_basis(&self, py: Python<'_>) -> Vec<FundamentalCycle> {
        py.detach(|| {
            self.0
                .cycle_basis()
                .into_iter()
                .map(FundamentalCycle)
                .collect()
        })
    }
    fn schnakenberg(&self, py: Python<'_>) -> PyResult<Vec<SchnakenbergTerm>> {
        py.detach(|| {
            self.0
                .schnakenberg()
                .map(|terms| terms.into_iter().map(SchnakenbergTerm).collect())
                .map_err(symrs_error)
        })
    }
    fn entropy_production(
        &self,
        py: Python<'_>,
        probabilities: Vec<Scalar>,
    ) -> PyResult<EntropyProduction> {
        py.detach(|| {
            self.0
                .entropy_production(&scalars(probabilities))
                .map(EntropyProduction)
                .map_err(symrs_error)
        })
    }
    fn stationary_entropy_production(&self, py: Python<'_>) -> PyResult<EntropyProduction> {
        py.detach(|| {
            self.0
                .stationary_entropy_production()
                .map(EntropyProduction)
                .map_err(symrs_error)
        })
    }
    fn _repr_svg_(&self) -> String {
        markov_graph_svg(&self.0)
    }

    fn __repr__(&self) -> String {
        format!(
            "MarkovChain(states={}, channels={})",
            self.0.states(),
            self.0.channels().len()
        )
    }
}

fn markov_graph_svg(chain: &markov::MarkovChain) -> String {
    let nodes: Vec<_> = (0..chain.states()).map(|i| i.to_string()).collect();
    let mut edges = Vec::new();
    for channel in chain.channels() {
        let (source, destination) = channel.endpoints();
        let (forward, reverse) = channel.rates();
        if !forward.is_zero() {
            edges.push((source, destination, forward.to_string(), Arrow::Directed));
        }
        if !reverse.is_zero() {
            edges.push((destination, source, reverse.to_string(), Arrow::Directed));
        }
    }
    directed_graph_svg("Markov chain", &nodes, &edges, &[])
}

#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.statmech.noneq")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DetailedBalance {
    Satisfied,
    Violated,
    Undetermined,
}

#[pymethods]
impl DetailedBalance {
    fn _repr_html_(&self) -> String {
        let status = match self {
            Self::Satisfied => "Satisfied",
            Self::Violated => "Violated",
            Self::Undetermined => "Undetermined",
        };
        card(
            "Detailed balance",
            "Stationary reversibility test",
            &[("Status", status.to_owned())],
        )
    }
}

#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct FundamentalCycle(markov::FundamentalCycle);

#[pymethods]
impl FundamentalCycle {
    /// Ordered (channel index, follows forward orientation) pairs.
    #[getter]
    fn steps(&self) -> Vec<(usize, bool)> {
        self.0
            .steps()
            .iter()
            .map(|step| (step.channel(), step.is_forward()))
            .collect()
    }
    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .0
            .steps()
            .iter()
            .map(|step| {
                vec![
                    step.channel().to_string(),
                    if step.is_forward() {
                        "Forward"
                    } else {
                        "Reverse"
                    }
                    .to_owned(),
                ]
            })
            .collect();
        table(&["Channel index", "Orientation"], &rows)
    }

    fn __repr__(&self) -> String {
        format!("FundamentalCycle(steps={:?})", self.steps())
    }
}

#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct SchnakenbergTerm(markov::SchnakenbergTerm);

#[pymethods]
impl SchnakenbergTerm {
    #[getter]
    fn cycle(&self) -> FundamentalCycle {
        FundamentalCycle(self.0.cycle().clone())
    }
    #[getter]
    fn current(&self) -> PyExpr {
        PyExpr::from_expr(self.0.current().clone())
    }
    #[getter]
    fn affinity(&self) -> PyExpr {
        PyExpr::from_expr(self.0.affinity().clone())
    }
    #[getter]
    fn contribution(&self) -> PyExpr {
        PyExpr::from_expr(self.0.contribution())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}J &={}\\ \mathcal{{A}} &={}\\ J\mathcal{{A}} &={}\end{{aligned}}",
            latex(self.0.current()),
            latex(self.0.affinity()),
            latex(&self.0.contribution())
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "SchnakenbergTerm(current={}, affinity={})",
            self.0.current(),
            self.0.affinity()
        )
    }
}

/// Entropy rates, with total = system + medium = adiabatic + nonadiabatic.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct EntropyProduction(markov::EntropyProduction);

#[pymethods]
impl EntropyProduction {
    #[getter]
    fn total(&self) -> PyExpr {
        PyExpr::from_expr(self.0.total().clone())
    }
    #[getter]
    fn system(&self) -> PyExpr {
        PyExpr::from_expr(self.0.system().clone())
    }
    #[getter]
    fn medium(&self) -> PyExpr {
        PyExpr::from_expr(self.0.medium().clone())
    }
    #[getter]
    fn adiabatic(&self) -> PyExpr {
        PyExpr::from_expr(self.0.adiabatic().clone())
    }
    #[getter]
    fn nonadiabatic(&self) -> PyExpr {
        PyExpr::from_expr(self.0.nonadiabatic().clone())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\dot{{S}}_\mathrm{{tot}} &={}\\ \dot{{S}}_\mathrm{{sys}} &={}\\ \dot{{S}}_\mathrm{{med}} &={}\\ \dot{{S}}_\mathrm{{a}} &={}\\ \dot{{S}}_\mathrm{{na}} &={}\end{{aligned}}",
            latex(self.0.total()),
            latex(self.0.system()),
            latex(self.0.medium()),
            latex(self.0.adiabatic()),
            latex(self.0.nonadiabatic())
        ))
    }

    fn __repr__(&self) -> String {
        format!("EntropyProduction(total={})", self.0.total())
    }
}

/// A bidirectional two- or three-state ring with strictly positive rates.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct MarkovRing(markov::MarkovRing);

#[pymethods]
impl MarkovRing {
    #[new]
    fn new(py: Python<'_>, rates: Vec<(Scalar, Scalar)>) -> PyResult<Self> {
        py.detach(|| {
            markov::MarkovRing::new(
                rates
                    .into_iter()
                    .map(|(forward, reverse)| [forward.0, reverse.0])
                    .collect(),
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }
    #[getter]
    fn chain(&self) -> MarkovChain {
        MarkovChain(self.0.chain().clone())
    }
    #[getter]
    fn affinity(&self) -> PyResult<PyExpr> {
        self.0
            .affinity()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn reflected_fugacity(&self, fugacity: Scalar) -> PyResult<PyExpr> {
        self.0
            .reflected_fugacity(&fugacity.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn tilted_generator(&self, py: Python<'_>, field: Scalar) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.tilted_generator(&field.0).map_err(symrs_error)?))
    }
    fn characteristic_polynomial(&self, py: Python<'_>, fugacity: Scalar) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .characteristic_polynomial(&fugacity.0)
                .map(expressions)
                .map_err(symrs_error)
        })
    }
    /// Exact winding-current SCGF; `log(x)` at positive rational `x` uses fugacity `x`.
    fn scgf(&self, py: Python<'_>, field: Scalar) -> PyResult<RingSpectralValue> {
        py.detach(|| {
            self.0
                .scgf(&field.0)
                .map(RingSpectralValue)
                .map_err(symrs_error)
        })
    }
    fn scgf_at_fugacity(&self, py: Python<'_>, fugacity: Scalar) -> PyResult<RingSpectralValue> {
        py.detach(|| {
            self.0
                .scgf_at_fugacity(&fugacity.0)
                .map(RingSpectralValue)
                .map_err(symrs_error)
        })
    }
    /// Express the Legendre rate and optimal fugacity in terms of the saddle SCGF ell.
    /// Supply a fresh symbol for ell to read the formulas, or the selected saddle value.
    fn legendre_rate(&self, py: Python<'_>, current: Scalar, ell: Scalar) -> PyResult<RingRate> {
        py.detach(|| {
            let rate = self.0.legendre_rate(&current.0).map_err(symrs_error)?;
            Ok(RingRate {
                saddle_scgf: rate.saddle_scgf().clone(),
                closed_form: rate.closed_form().map_err(symrs_error)?,
                fugacity_expression: rate.fugacity_expression(&ell.0).map_err(symrs_error)?,
                rate_expression: rate.rate_expression(&ell.0).map_err(symrs_error)?,
            })
        })
    }
    fn _repr_svg_(&self) -> String {
        markov_graph_svg(self.0.chain())
    }

    fn __repr__(&self) -> String {
        format!("MarkovRing(states={})", self.0.chain().states())
    }
}

/// A closed-form value or the largest real root of its ascending polynomial.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct RingSpectralValue(markov::RingSpectralValue);

#[pymethods]
impl RingSpectralValue {
    #[getter]
    fn closed_form(&self) -> Option<PyExpr> {
        match &self.0 {
            markov::RingSpectralValue::ClosedForm(value) => Some(PyExpr::from_expr(value.clone())),
            markov::RingSpectralValue::LargestRealRoot(_) => None,
        }
    }
    #[getter]
    fn coefficients(&self) -> Option<Vec<PyExpr>> {
        match &self.0 {
            markov::RingSpectralValue::ClosedForm(_) => None,
            markov::RingSpectralValue::LargestRealRoot(root) => {
                Some(expressions(root.coefficients().iter().cloned()))
            }
        }
    }
    /// Isolate the selected branch if its coefficients are exact rationals.
    fn isolate(&self, py: Python<'_>) -> PyResult<RealRoot> {
        match &self.0 {
            markov::RingSpectralValue::ClosedForm(_) => {
                Err(symrs_error("spectral value is already in closed form"))
            }
            markov::RingSpectralValue::LargestRealRoot(root) => py.detach(|| {
                root.isolate()
                    .map(|value| RealRoot {
                        value,
                        multiplicity: None,
                    })
                    .map_err(symrs_error)
            }),
        }
    }
    fn _repr_html_(&self) -> String {
        match &self.0 {
            markov::RingSpectralValue::ClosedForm(value) => card(
                "Ring spectral value",
                "Closed form",
                &[("Eigenvalue", value.to_string())],
            ),
            markov::RingSpectralValue::LargestRealRoot(root) => card(
                "Ring spectral value",
                "Largest real root",
                &[(
                    "Polynomial degree",
                    (root.coefficients().len() - 1).to_string(),
                )],
            ),
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            markov::RingSpectralValue::ClosedForm(value) => {
                format!("RingSpectralValue(closed_form={value})")
            }
            markov::RingSpectralValue::LargestRealRoot(root) => format!(
                "RingSpectralValue(largest_real_root_degree={})",
                root.coefficients().len() - 1
            ),
        }
    }
}

/// Saddle-selected exact Legendre rate and fugacity expressions.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct RingRate {
    saddle_scgf: markov::RingSpectralValue,
    closed_form: Option<symrs::Expr>,
    fugacity_expression: symrs::Expr,
    rate_expression: symrs::Expr,
}

#[pymethods]
impl RingRate {
    #[getter]
    fn saddle_scgf(&self) -> RingSpectralValue {
        RingSpectralValue(self.saddle_scgf.clone())
    }
    #[getter]
    fn closed_form(&self) -> Option<PyExpr> {
        self.closed_form.clone().map(PyExpr::from_expr)
    }
    #[getter]
    fn fugacity_expression(&self) -> PyExpr {
        PyExpr::from_expr(self.fugacity_expression.clone())
    }
    #[getter]
    fn rate_expression(&self) -> PyExpr {
        PyExpr::from_expr(self.rate_expression.clone())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}z_\ast &={}\\ I &={}\end{{aligned}}",
            latex(&self.fugacity_expression),
            latex(&self.rate_expression)
        ))
    }

    fn __repr__(&self) -> String {
        format!("RingRate(saddle_scgf={})", self.saddle_scgf().__repr__())
    }
}
