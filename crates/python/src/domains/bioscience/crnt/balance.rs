//! Exact molecular equation balances and minimum net reaction pathways.

use std::collections::BTreeMap;

use num_traits::{One, Signed, Zero};
use pyo3::prelude::*;
use symrs_crnt::stoichiometry_balance::{self as native, StoichiometricInteger};

use super::ReactionNetwork;
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MolecularFormula>()?;
    module.add_class::<BalancedEquation>()?;
    module.add_class::<NetPathway>()?;
    module.add_class::<PathwayResult>()?;
    module.add_function(wrap_pyfunction!(balance_equation, module)?)?;
    module.add_function(wrap_pyfunction!(minimum_net_pathway, module)?)
}

#[pymethods]
impl ReactionNetwork {
    /// Minimize directed reaction uses subject to the given net species change.
    #[pyo3(signature = (target, *, max_reaction_uses=None))]
    fn minimum_net_pathway(
        &self,
        py: Python<'_>,
        target: Vec<StoichiometricInteger>,
        max_reaction_uses: Option<u64>,
    ) -> PyResult<PathwayResult> {
        minimum_net_pathway(py, self, target, max_reaction_uses)
    }
}

/// Find a minimum-sum positive integer balance that conserves atoms and charge.
#[pyfunction]
fn balance_equation(
    py: Python<'_>,
    reactants: Vec<String>,
    products: Vec<String>,
) -> PyResult<Option<BalancedEquation>> {
    py.detach(|| {
        let lhs: Vec<_> = reactants.iter().map(String::as_str).collect();
        let rhs: Vec<_> = products.iter().map(String::as_str).collect();
        match native::balance_equation(&lhs, &rhs).map_err(symrs_error)? {
            native::BalanceOutcome::Balanced(inner) => Ok(Some(BalancedEquation {
                inner,
                reactants,
                products,
            })),
            native::BalanceOutcome::Infeasible => Ok(None),
        }
    })
}

/// Minimize directed reaction uses subject to the given net species change.
#[pyfunction(signature = (network, target, *, max_reaction_uses=None))]
fn minimum_net_pathway(
    py: Python<'_>,
    network: &ReactionNetwork,
    target: Vec<StoichiometricInteger>,
    max_reaction_uses: Option<u64>,
) -> PyResult<PathwayResult> {
    py.detach(|| {
        let limits = native::PathwayLimits::default().with_max_reaction_uses(max_reaction_uses);
        native::minimum_net_pathway_with_limits(network.as_native(), &target, limits)
            .map(PathwayResult)
            .map_err(symrs_error)
    })
}

/// Element counts and signed electric charge of an exact molecular formula.
#[pyclass(frozen, module = "symrs.crnt")]
struct MolecularFormula {
    inner: native::MolecularFormula,
    source: String,
}

#[pymethods]
impl MolecularFormula {
    #[new]
    fn new(py: Python<'_>, formula: String) -> PyResult<Self> {
        py.detach(|| {
            let inner = formula.parse().map_err(symrs_error)?;
            Ok(Self {
                inner,
                source: formula,
            })
        })
    }

    #[getter]
    fn elements(&self) -> BTreeMap<String, StoichiometricInteger> {
        self.inner.elements().clone()
    }

    #[getter]
    fn charge(&self) -> StoichiometricInteger {
        self.inner.charge().clone()
    }

    fn __str__(&self) -> &str {
        &self.source
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut formula = self
                .inner
                .elements()
                .iter()
                .map(|(element, count)| {
                    if count.is_one() {
                        format!(r"\mathrm{{{element}}}")
                    } else {
                        format!(r"\mathrm{{{element}}}_{{{count}}}")
                    }
                })
                .collect::<Vec<_>>()
                .join("");
            if formula.is_empty() {
                formula.push_str(r"\mathrm{e}");
            }
            let charge = self.inner.charge();
            if !charge.is_zero() {
                let sign = if charge.is_positive() { "+" } else { "-" };
                let magnitude = charge.abs();
                if magnitude.is_one() {
                    formula.push_str(&format!("^{{{sign}}}"));
                } else {
                    formula.push_str(&format!("^{{{magnitude}{sign}}}"));
                }
            }
            inline_math(&formula)
        })
    }
}

/// Positive balancing coefficients in input order on each side.
#[pyclass(frozen, module = "symrs.crnt")]
struct BalancedEquation {
    inner: native::BalancedEquation,
    reactants: Vec<String>,
    products: Vec<String>,
}

#[pymethods]
impl BalancedEquation {
    #[getter]
    fn reactants(&self) -> Vec<StoichiometricInteger> {
        self.inner.reactants().to_vec()
    }

    #[getter]
    fn products(&self) -> Vec<StoichiometricInteger> {
        self.inner.products().to_vec()
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = self
                .reactants
                .iter()
                .zip(self.inner.reactants())
                .map(|(formula, count)| ("Reactant", formula, count))
                .chain(
                    self.products
                        .iter()
                        .zip(self.inner.products())
                        .map(|(formula, count)| ("Product", formula, count)),
                )
                .map(|(side, formula, count)| {
                    vec![side.to_owned(), formula.clone(), count.to_string()]
                })
                .collect::<Vec<_>>();
            let card = html::card("Balanced equation", "Minimum coefficient sum", &[]);
            format!(
                "{card}{}",
                html::table(&["Side", "Formula", "Coefficient"], &rows)
            )
        })
    }
}

/// Reaction counts attaining a target with the fewest total uses.
#[pyclass(frozen, module = "symrs.crnt")]
struct NetPathway(native::NetPathway);

#[pymethods]
impl NetPathway {
    #[getter]
    fn reaction_uses(&self) -> Vec<StoichiometricInteger> {
        self.0.reaction_uses().to_vec()
    }

    #[getter]
    fn total_uses(&self) -> StoichiometricInteger {
        self.0.total_uses().clone()
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let card = html::card(
                "Net pathway",
                "Minimum directed reaction uses",
                &[("Total uses", self.0.total_uses().to_string())],
            );
            let rows = self
                .0
                .reaction_uses()
                .iter()
                .enumerate()
                .map(|(index, count)| vec![index.to_string(), count.to_string()])
                .collect::<Vec<_>>();
            format!("{card}{}", html::table(&["Reaction index", "Uses"], &rows))
        })
    }
}

/// Exact result of minimum net pathway search.
#[pyclass(frozen, module = "symrs.crnt")]
struct PathwayResult(native::PathwayOutcome);

#[pymethods]
impl PathwayResult {
    #[getter]
    fn status(&self) -> &'static str {
        match &self.0 {
            native::PathwayOutcome::Minimum(_) => "minimum",
            native::PathwayOutcome::Infeasible => "infeasible",
            native::PathwayOutcome::InfeasibleWithinLimit { .. } => "infeasible_within_limit",
        }
    }

    #[getter]
    fn pathway(&self) -> Option<NetPathway> {
        match &self.0 {
            native::PathwayOutcome::Minimum(path) => Some(NetPathway(path.clone())),
            _ => None,
        }
    }

    #[getter]
    fn max_reaction_uses(&self) -> Option<u64> {
        match &self.0 {
            native::PathwayOutcome::InfeasibleWithinLimit { max_reaction_uses } => {
                Some(*max_reaction_uses)
            }
            _ => None,
        }
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![("Status", self.status().to_owned())];
        match &self.0 {
            native::PathwayOutcome::Minimum(path) => {
                rows.push(("Total uses", path.total_uses().to_string()))
            }
            native::PathwayOutcome::InfeasibleWithinLimit { max_reaction_uses } => {
                rows.push(("Use cap", max_reaction_uses.to_string()));
            }
            native::PathwayOutcome::Infeasible => {}
        }
        html::card("Pathway search", "Exact net stoichiometry", &rows)
    }
}
