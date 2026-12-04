//! Exact mass-action networks, deficiency analysis, and spectral Hopf conditions.

use std::collections::BTreeMap;
use std::fmt::Write;

use pyo3::prelude::*;
use symrs::real_geometry::{CadLimits, formula::RealFormula};
use symrs::{Polynomial, RealAlgebraic, Symbol, SymbolicMatrixLimits};
use symrs_crnt::{deficiency as d, dynamics, network as n};

use crate::coerce::{
    Rows, Scalar, Variable, expr_rational as rational, expressions, matrix_rows, scalars,
};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::{html, svg};
use crate::math::real_geometry::PyRealDecision;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ReactionNetwork>()?;
    module.add_class::<DeficiencyAnalysis>()?;
    module.add_class::<HurwitzAnalysis>()?;
    Ok(())
}

/// Mass-action reaction network. Supply (reaction text, positive rate) pairs.
#[pyclass(frozen, module = "symrs.systems")]
pub(super) struct ReactionNetwork(n::ReactionNetwork);

impl ReactionNetwork {
    pub(super) fn as_native(&self) -> &n::ReactionNetwork {
        &self.0
    }
}

#[pymethods]
impl ReactionNetwork {
    #[new]
    fn new(py: Python<'_>, reactions: Vec<(String, Scalar)>) -> PyResult<Self> {
        py.detach(|| {
            let reactions = reactions
                .into_iter()
                .map(|(arrow, rate)| n::Reaction::parse(&arrow, rate.0))
                .collect::<Result<Vec<_>, _>>()
                .map_err(symrs_error)?;
            n::ReactionNetwork::new(reactions)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Species names in the row order of stoichiometric matrices and ODEs.
    #[getter]
    fn species(&self) -> Vec<String> {
        self.0
            .species()
            .map(|species| species.symbol().name().to_owned())
            .collect()
    }

    fn mass_action_odes(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .mass_action_odes()
                .map(expressions)
                .map_err(symrs_error)
        })
    }

    fn stoichiometric_matrix(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| {
            matrix_rows(
                &self
                    .0
                    .stoichiometric_matrix(SymbolicMatrixLimits::default())
                    .map_err(symrs_error)?,
            )
        })
    }

    /// Number of complexes minus linkage classes minus stoichiometric rank.
    fn deficiency(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.0.deficiency().map_err(symrs_error))
    }

    fn deficiency_analysis(&self, py: Python<'_>) -> PyResult<DeficiencyAnalysis> {
        py.detach(|| {
            d::DeficiencyAnalysis::new(&self.0, SymbolicMatrixLimits::default())
                .map(DeficiencyAnalysis)
                .map_err(symrs_error)
        })
    }

    /// A basis of conservation laws as linear forms in the concentrations.
    fn conservation_laws(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            let laws = self.0.conservation_laws().map_err(symrs_error)?;
            Ok(expressions(laws.iter().map(|law| law.linear_form())))
        })
    }

    /// Full mass-action Jacobian; rows and columns both follow species order.
    fn jacobian(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.jacobian().map_err(symrs_error)?))
    }

    fn reduced_jacobian(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| {
            matrix_rows(
                &dynamics::reduced_jacobian(&self.0, SymbolicMatrixLimits::default())
                    .map_err(symrs_error)?,
            )
        })
    }

    /// Return the polynomials to set equal to zero at steady state, in species order.
    fn steady_state_equations(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            let polynomials = self.0.mass_action_polynomials().map_err(symrs_error)?;
            Ok(expressions(polynomials.iter().map(Polynomial::to_expr)))
        })
    }

    /// Enumerate minimal siphons. The limit bounds candidate subsets, not the result size.
    /// If omitted, use the native default budget (4096 candidates).
    /// An exhausted budget raises ValueError rather than returning a partial list.
    #[pyo3(signature = (max_siphons=None))]
    fn minimal_siphons(
        &self,
        py: Python<'_>,
        max_siphons: Option<usize>,
    ) -> PyResult<Vec<Vec<String>>> {
        py.detach(|| {
            let siphons = match max_siphons {
                Some(limit) => self.0.minimal_siphons_with_limit(limit),
                None => self.0.minimal_siphons(),
            }
            .map_err(symrs_error)?;
            Ok(siphons
                .iter()
                .map(|siphon| {
                    siphon
                        .iter()
                        .map(|species| species.symbol().name().to_owned())
                        .collect()
                })
                .collect())
        })
    }

    /// Decide whether an equilibrium has exactly the given species at zero and
    /// shares a compatibility class with a strictly positive point. Supply one
    /// total per conservation law, in the order returned by conservation_laws().
    /// Exact rational totals are fixed; independent symbolic totals are existential.
    fn decide_boundary_equilibria(
        &self,
        py: Python<'_>,
        totals: Vec<Scalar>,
        zero_species: Vec<String>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let zero_species = zero_species
                .iter()
                .map(|name| n::Species::new(name))
                .collect::<Result<Vec<_>, _>>()
                .map_err(symrs_error)?;
            self.0
                .decide_boundary_equilibria(&scalars(totals), &zero_species)
                .map_err(symrs_error)
        })
    }

    /// Decide whether a positive compatibility class has distinct positive equilibria
    /// at the same rates. Symbolic rates are existentially quantified over positive values.
    fn decide_multistationarity(&self, py: Python<'_>) -> PyResult<PyRealDecision> {
        py.detach(|| {
            self.0
                .decide_multistationarity()
                .map(PyRealDecision::from)
                .map_err(symrs_error)
        })
    }

    fn is_complex_balanced(
        &self,
        py: Python<'_>,
        point: BTreeMap<String, Scalar>,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .is_complex_balanced(&rational_point(point)?)
                .map_err(symrs_error)
        })
    }

    #[pyo3(signature = (lambda_=None))]
    fn hurwitz_hopf_analysis(
        &self,
        py: Python<'_>,
        lambda_: Option<Variable>,
    ) -> PyResult<HurwitzAnalysis> {
        let lambda = lambda_.map_or_else(|| Symbol::new("lambda"), |x| x.0);
        py.detach(|| {
            let limits = SymbolicMatrixLimits::default();
            let jacobian = dynamics::reduced_jacobian(&self.0, limits).map_err(symrs_error)?;
            dynamics::HurwitzAnalysis::from_jacobian(&jacobian, &lambda, limits)
                .map(HurwitzAnalysis)
                .map_err(symrs_error)
        })
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut indices = BTreeMap::new();
            let mut nodes = Vec::with_capacity(self.0.complex_count());
            for index in 0..self.0.complex_count() {
                let complex = self.0.complex(index).expect("index within complex count");
                indices.insert(complex, index);
                nodes.push(complex_label(&self.0, complex));
            }
            let edges: Vec<_> = self
                .0
                .reactions()
                .enumerate()
                .map(|(index, reaction)| {
                    let (reactant, product) = reaction.endpoints();
                    (
                        indices[reactant],
                        indices[product],
                        format!("r{index}"),
                        svg::Arrow::Directed,
                    )
                })
                .collect();
            svg::directed_graph_svg("ReactionNetwork", &nodes, &edges, &[])
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut out = html::card(
                "ReactionNetwork",
                "Mass-action reactions",
                &[
                    ("Species", self.0.species().len().to_string()),
                    ("Complexes", self.0.complex_count().to_string()),
                    ("Reactions", self.0.reactions().len().to_string()),
                ],
            );
            let rows: Vec<_> = self
                .0
                .reactions()
                .enumerate()
                .map(|(index, reaction)| {
                    let (reactant, product) = reaction.endpoints();
                    vec![
                        format!("r{index}"),
                        complex_label(&self.0, reactant),
                        complex_label(&self.0, product),
                        inline_math(&latex(reaction.rate_constant())),
                    ]
                })
                .collect();
            out.push_str(&html::table(
                &["Reaction", "Reactant", "Product", "Rate constant"],
                &rows,
            ));
            out
        })
    }
}

#[pyclass(frozen, module = "symrs.systems")]
struct DeficiencyAnalysis(d::DeficiencyAnalysis);

#[pymethods]
impl DeficiencyAnalysis {
    #[getter]
    fn deficiency(&self) -> usize {
        self.0.deficiency()
    }

    #[getter]
    fn stoichiometric_rank(&self) -> usize {
        self.0.stoichiometric_rank()
    }

    #[getter]
    fn terminal_class_count(&self) -> usize {
        self.0.terminal_class_count()
    }

    #[getter]
    fn weakly_reversible(&self) -> bool {
        self.0.is_weakly_reversible()
    }

    #[getter]
    fn conservation_laws(&self) -> Vec<PyExpr> {
        expressions(
            self.0
                .conservation_laws()
                .iter()
                .map(d::ConservationLaw::linear_form),
        )
    }

    fn classify_deficiency_theorems(&self) -> &'static str {
        match d::classify_deficiency_theorems(&self.0) {
            d::DeficiencyTheorem::DeficiencyZeroComplexBalanced => {
                "deficiency_zero_complex_balanced"
            }
            d::DeficiencyTheorem::DeficiencyZeroNoPositiveSteadyState => {
                "deficiency_zero_no_positive_steady_state"
            }
            d::DeficiencyTheorem::DeficiencyOneUnique => "deficiency_one_unique",
            d::DeficiencyTheorem::DeficiencyOneConditional => "deficiency_one_conditional",
            d::DeficiencyTheorem::Inconclusive => "inconclusive",
        }
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut out = html::card(
                "DeficiencyAnalysis",
                "Reaction network invariants",
                &[
                    ("Deficiency", self.deficiency().to_string()),
                    (
                        "Stoichiometric rank",
                        self.stoichiometric_rank().to_string(),
                    ),
                    (
                        "Linkage classes",
                        self.0.linkage_classes().len().to_string(),
                    ),
                    ("Terminal classes", self.terminal_class_count().to_string()),
                    ("Weakly reversible", self.weakly_reversible().to_string()),
                    (
                        "Deficiency theorem classification",
                        self.classify_deficiency_theorems().to_owned(),
                    ),
                ],
            );
            let laws = self.0.conservation_laws();
            if !laws.is_empty() {
                let rows: Vec<_> = laws
                    .iter()
                    .map(|law| vec![inline_math(&latex(&law.linear_form()))])
                    .collect();
                out.push_str(&html::details(
                    "Conservation laws",
                    &html::table(&["Conserved linear form"], &rows),
                ));
            }
            out
        })
    }
}

/// Characteristic polynomials and Hurwitz determinants on the stoichiometric subspace.
#[pyclass(frozen, module = "symrs.systems")]
struct HurwitzAnalysis(dynamics::HurwitzAnalysis);

#[pymethods]
impl HurwitzAnalysis {
    #[getter]
    fn characteristic_polynomial(&self) -> PyExpr {
        PyExpr::from_expr(self.0.characteristic_polynomial().to_expr())
    }

    #[getter]
    fn coefficients(&self) -> Vec<PyExpr> {
        expressions(self.0.coefficients().map(Polynomial::to_expr))
    }

    #[getter]
    fn determinants(&self) -> Vec<PyExpr> {
        expressions(self.0.determinants().map(Polynomial::to_expr))
    }

    /// Checks the spectral conditions, not nonlinear nondegeneracy or transversality.
    fn is_spectral_hopf(&self, py: Python<'_>, point: BTreeMap<String, Scalar>) -> PyResult<bool> {
        py.detach(|| {
            let formula: RealFormula = self.0.spectral_hopf_conditions().map_err(symrs_error)?;
            let point = rational_point(point)?
                .into_iter()
                .map(|(name, value)| {
                    RealAlgebraic::from_rational(value)
                        .map(|value| (name, value))
                        .map_err(symrs_error)
                })
                .collect::<PyResult<Vec<_>>>()?;
            formula
                .evaluate(&point, CadLimits::default())
                .map_err(symrs_error)
        })
    }
}

fn complex_label(network: &n::ReactionNetwork, complex: &n::Complex) -> String {
    let mut label = String::new();
    for species in network.species() {
        let multiplicity = complex.coefficient(species);
        if multiplicity == 0 {
            continue;
        }
        if !label.is_empty() {
            label.push_str(" + ");
        }
        if multiplicity > 1 {
            write!(label, "{multiplicity} ").unwrap();
        }
        label.push_str(species.symbol().name());
    }
    if label.is_empty() {
        label.push('∅');
    }
    label
}

fn rational_point(
    point: BTreeMap<String, Scalar>,
) -> PyResult<BTreeMap<Symbol, num_rational::BigRational>> {
    point
        .into_iter()
        .map(|(name, value)| Ok((Symbol::new(name), rational(&value.0)?)))
        .collect()
}
