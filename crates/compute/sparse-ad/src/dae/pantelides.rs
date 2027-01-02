//! Structural index reduction by matching the tight edges of a sparse signature matrix.

#![allow(clippy::mutable_key_type)] // Expr equality and hashing ignore its derived caches.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use symrs::math::{
    DifferentiationError, PolynomialConstraint, PolynomialRelation, PolynomialUtilityOutcome,
    RationalInequalityError, RationalInequalityLimits, SymbolicMatrixError, SymbolicMatrixLimits,
    polynomial_in_variable, solve_rational_inequalities_with_limits,
};
use symrs::{
    Expr, ExprError, Polynomial, PolynomialError, RealAlgebraic, Symbol, SymbolicExprMatrix,
    differentiate, substitute,
};
use thiserror::Error;

use super::affine::solve_regular_affine;
use super::blt::{BltDecomposition, IncidenceGraph, StructuralError, StructuralLimits};

#[derive(Clone, Copy, Debug)]
pub struct PantelidesLimits {
    graph: StructuralLimits,
    derivative_steps: usize,
    expression_nodes: usize,
}

impl PantelidesLimits {
    pub const fn new(
        graph: StructuralLimits,
        derivative_steps: usize,
        expression_nodes: usize,
    ) -> Self {
        Self {
            graph,
            derivative_steps,
            expression_nodes,
        }
    }

    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(StructuralLimits::unbounded(), usize::MAX, usize::MAX)
    }

    #[must_use]
    pub const fn with_graph(mut self, graph: StructuralLimits) -> Self {
        self.graph = graph;
        self
    }

    #[must_use]
    pub const fn with_derivative_steps(mut self, derivative_steps: usize) -> Self {
        self.derivative_steps = derivative_steps;
        self
    }

    #[must_use]
    pub const fn with_expression_nodes(mut self, expression_nodes: usize) -> Self {
        self.expression_nodes = expression_nodes;
        self
    }

    fn check_problem_size(self, equations: usize, jets: usize) -> Result<(), StructuralError> {
        self.graph.check_vertices(equations, jets)
    }

    pub(super) fn incidence_graph(
        self,
        equations: usize,
        variables: usize,
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<IncidenceGraph, StructuralError> {
        IncidenceGraph::new(equations, variables, edges, self.graph)
    }

    fn charge_derivatives(self, used: &mut usize, next: usize) -> Result<(), PantelidesError> {
        if next > self.derivative_steps - *used {
            return Err(PantelidesError::StepLimit(self.derivative_steps));
        }
        *used += next;
        Ok(())
    }

    pub(super) fn check_expression(self, expression: &Expr) -> Result<(), PantelidesError> {
        if expression.node_count() > self.expression_nodes {
            return Err(PantelidesError::ExpressionLimit(self.expression_nodes));
        }
        Ok(())
    }
}

impl Default for PantelidesLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum PantelidesError {
    #[error("expected a nonempty square DAE, got {equations} equations and {variables} jet chains")]
    NotSquare { equations: usize, variables: usize },
    #[error("jet chain {0} is empty")]
    EmptyChain(usize),
    #[error("a jet symbol is repeated or equals time: {0:?}")]
    DuplicateJet(Symbol),
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error(transparent)]
    SparseAd(#[from] crate::ad::SparseAdError),
    #[error("no full-rank dummy derivative chart at level {0} for this point")]
    SingularChart(usize),
    #[error("missing or non-finite value for {0:?}")]
    InvalidValue(Symbol),
    #[error("residual tolerance must be finite and positive")]
    InvalidTolerance,
    #[error("no representable damped Newton step decreases the tear residual in block {0}")]
    NoDescent(usize),
    #[error("numeric DAE evaluation failed: {0}")]
    Numeric(String),
    #[error("no transversal of the equation/chain incidence graph covers equation {0}")]
    StructurallySingular(usize),
    #[error("index reduction exceeded {0} equation differentiations")]
    StepLimit(usize),
    #[error("residual exceeded {0} expression nodes")]
    ExpressionLimit(usize),
    #[error("reduced residual {0} is not affine over the highest jet symbols and their domains")]
    NonAffine(usize),
    #[error("regular scalar solve requires one residual in one highest jet")]
    NotScalar,
    #[error("specialize all lower jets and parameters before solving a scalar residual")]
    NotSpecialized,
    #[error("regular scalar solve requires a plain rational polynomial residual")]
    NonPolynomial,
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    RationalInequality(#[from] RationalInequalityError),
    #[error(transparent)]
    Structure(#[from] StructuralError),
    #[error(transparent)]
    Differentiate(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// Residuals are expressions equal to zero; unspecified symbols are constant parameters.
#[derive(Clone, Debug)]
pub struct DaeSystem {
    residuals: Vec<Expr>,
    chains: Vec<Vec<Symbol>>,
    time: Symbol,
    jet_slots: BTreeMap<Symbol, (usize, usize)>,
    reserved: BTreeSet<Symbol>,
}

/// Highest-jet system and the lower-order equations required for consistent initialization.
#[derive(Clone, Debug)]
pub struct ReducedDae {
    top: Vec<Expr>,
    history: Vec<Vec<Expr>>,
    chains: Vec<Vec<Symbol>>,
    index: usize,
    blt: BltDecomposition,
    limits: PantelidesLimits,
}

impl DaeSystem {
    /// Each chain starts with a variable and proceeds in derivative order.
    /// Higher jets needed by prolongation are generated hygienically unless supplied.
    pub fn new(
        residuals: Vec<Expr>,
        chains: Vec<Vec<Symbol>>,
        time: Symbol,
    ) -> Result<Self, PantelidesError> {
        if residuals.is_empty() || residuals.len() != chains.len() {
            return Err(PantelidesError::NotSquare {
                equations: residuals.len(),
                variables: chains.len(),
            });
        }
        let mut jet_slots = BTreeMap::new();
        for (variable, chain) in chains.iter().enumerate() {
            if chain.is_empty() {
                return Err(PantelidesError::EmptyChain(variable));
            }
            for (order, jet) in chain.iter().enumerate() {
                if *jet == time || jet_slots.insert(jet.clone(), (variable, order)).is_some() {
                    return Err(PantelidesError::DuplicateJet(jet.clone()));
                }
            }
        }
        let reserved = residuals
            .iter()
            .flat_map(Expr::free_symbols_iter)
            .chain(jet_slots.keys())
            .chain([&time])
            .cloned()
            .collect();
        Ok(Self {
            residuals,
            chains,
            time,
            reserved,
            jet_slots,
        })
    }

    pub(super) fn reduce(&self, limits: PantelidesLimits) -> Result<ReducedDae, PantelidesError> {
        let n = self.residuals.len();
        limits.check_problem_size(n, self.jet_slots.len())?;
        let signature = self.signature(limits)?;
        let mut offsets = vec![0usize; n];
        let mut steps = 0;
        loop {
            symrs::check_cancelled()?;
            let mut highest = vec![0; n];
            for (row, &offset) in signature.iter().zip(&offsets) {
                for &(variable, order) in row {
                    let lifted = order.checked_add(offset).ok_or(StructuralError::Capacity)?;
                    highest[variable] = highest[variable].max(lifted);
                }
            }
            let edges = signature.iter().enumerate().flat_map(|(i, row)| {
                let offset = offsets[i];
                let highest = &highest;
                row.iter()
                    .filter_map(move |&(j, order)| (order + offset == highest[j]).then_some((i, j)))
            });
            let graph = limits.incidence_graph(n, n, edges)?;
            let matching = graph.try_matching()?;
            if matching.cardinality() == n {
                let blt = graph.partition(&matching, |_| false, symrs::check_cancelled)?;
                return self.clone().prolong(&offsets, &highest, blt, limits);
            }
            let marked = graph.overdetermined_equations(&matching);
            limits.charge_derivatives(&mut steps, marked.len())?;
            for i in marked {
                offsets[i] += 1;
            }
        }
    }

    // Differentiation cannot introduce a new chain into a row. Check Hall on
    // all orders first; otherwise a deficient component could prolong forever.
    fn signature(
        &self,
        limits: PantelidesLimits,
    ) -> Result<Vec<Vec<(usize, usize)>>, PantelidesError> {
        let mut rows = Vec::new();
        for residual in &self.residuals {
            symrs::check_cancelled()?;
            limits.check_expression(residual)?;
            let mut orders = BTreeMap::new();
            for symbol in value_symbols(residual) {
                if let Some(&(j, k)) = self.jet_slots.get(&symbol) {
                    let order = orders.entry(j).or_insert(k);
                    *order = (*order).max(k);
                }
            }
            rows.push(orders.into_iter().collect::<Vec<_>>());
        }
        let edges = rows
            .iter()
            .enumerate()
            .flat_map(|(i, row)| row.iter().map(move |&(j, _)| (i, j)));
        let matched = limits
            .incidence_graph(rows.len(), rows.len(), edges)?
            .try_matching()?;
        if let Some(i) = (0..rows.len()).find(|&i| matched.variable_for(i).is_none()) {
            return Err(PantelidesError::StructurallySingular(i));
        }
        Ok(rows)
    }

    fn prolong(
        &mut self,
        offsets: &[usize],
        highest: &[usize],
        blt: BltDecomposition,
        limits: PantelidesLimits,
    ) -> Result<ReducedDae, PantelidesError> {
        for (variable, &order) in highest.iter().enumerate() {
            self.ensure_order(variable, order, limits)?;
        }
        let mut history = vec![Vec::new(); offsets.len()];
        let mut top = std::mem::take(&mut self.residuals);
        for ((residual, prior), &offset) in top.iter_mut().zip(&mut history).zip(offsets) {
            for _ in 0..offset {
                symrs::check_cancelled()?;
                let next = self.total_derivative(residual, &value_symbols(residual), limits)?;
                prior.push(std::mem::replace(residual, next));
            }
        }
        let index = offsets
            .iter()
            .copied()
            .max()
            .expect("nonempty DAE")
            .checked_add(usize::from(highest.contains(&0)))
            .ok_or(StructuralError::Capacity)?;
        let mut chains = std::mem::take(&mut self.chains);
        for (chain, &order) in chains.iter_mut().zip(highest) {
            chain.truncate(order + 1);
        }
        Ok(ReducedDae {
            top,
            history,
            chains,
            index,
            blt,
            limits,
        })
    }

    fn ensure_order(
        &mut self,
        variable: usize,
        order: usize,
        limits: PantelidesLimits,
    ) -> Result<(), PantelidesError> {
        let chain = &mut self.chains[variable];
        while chain.len() <= order {
            symrs::check_cancelled()?;
            limits.check_problem_size(
                self.residuals.len(),
                self.jet_slots
                    .len()
                    .checked_add(1)
                    .ok_or(StructuralError::Capacity)?,
            )?;
            let mut name = format!("__dae_{variable}_{}", chain.len());
            while self.reserved.contains(&Symbol::new(&name)) {
                symrs::check_cancelled()?;
                name.push('_');
            }
            let jet = Symbol::new(name);
            self.reserved.insert(jet.clone());
            self.jet_slots.insert(jet.clone(), (variable, chain.len()));
            chain.push(jet);
        }
        Ok(())
    }

    fn total_derivative(
        &self,
        residual: &Expr,
        symbols: &BTreeSet<Symbol>,
        limits: PantelidesLimits,
    ) -> Result<Expr, PantelidesError> {
        let explicit = differentiate(residual, &self.time)?;
        let mut terms = vec![explicit];
        for symbol in symbols {
            if let Some(&(variable, order)) = self.jet_slots.get(symbol) {
                let partial = differentiate(residual, symbol)?;
                limits.check_expression(&partial)?;
                if !is_zero(&partial) {
                    let next = &self.chains[variable][order + 1];
                    terms.push(partial * Expr::from(next));
                }
            }
        }
        let result = Expr::add(terms);
        limits.check_expression(&result)?;
        Ok(result)
    }
}

impl ReducedDae {
    pub(super) fn chains(&self) -> &[Vec<Symbol>] {
        &self.chains
    }

    /// Structural differentiation index of the input, conditional on generic regularity.
    pub fn structural_index(&self) -> usize {
        self.index
    }

    /// Index of the matched highest-jet system; analytic regularity is not implied.
    pub fn reduced_index(&self) -> usize {
        usize::from(self.chains.iter().any(|chain| chain.len() == 1))
    }

    pub fn residuals(&self) -> &[Expr] {
        &self.top
    }

    /// Earlier members of an equation's differentiation chain, from original upward.
    pub fn consistency_residuals(&self, equation: usize) -> Option<&[Expr]> {
        self.history.get(equation).map(Vec::as_slice)
    }

    pub fn highest_jets(&self) -> impl ExactSizeIterator<Item = &Symbol> {
        self.chains
            .iter()
            .map(|chain| chain.last().expect("jet chains are nonempty"))
    }

    /// The `(state, derivative)` pairs used with the solved highest-jet expressions.
    pub fn state_derivatives(&self) -> impl Iterator<Item = (&Symbol, &Symbol)> {
        self.chains
            .iter()
            .flat_map(|chain| chain.iter().zip(chain.iter().skip(1)))
    }

    pub fn blt(&self) -> &BltDecomposition {
        &self.blt
    }

    /// Explicit highest-jet solution for affine residuals, including symbolic scalar coefficients.
    /// Rows match `highest_jets`; matrix conditions retain the nonsingularity restrictions.
    pub fn solve_affine(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, PantelidesError> {
        let unknowns: BTreeSet<_> = self.highest_jets().cloned().collect();
        let zero = Expr::integer(0);
        let at_zero: HashMap<_, _> = unknowns
            .iter()
            .map(|jet| (Expr::symbol(jet.name()), zero.clone()))
            .collect();
        let mut matrix = Vec::new();
        let mut rhs = Vec::new();
        for (equation, residual) in self.top.iter().enumerate() {
            let mut row = Vec::new();
            for jet in self.highest_jets() {
                let coefficient = differentiate(residual, jet)?;
                self.limits.check_expression(&coefficient)?;
                if coefficient
                    .free_symbols_iter()
                    .any(|symbol| unknowns.contains(symbol))
                {
                    return Err(PantelidesError::NonAffine(equation));
                }
                row.push(coefficient);
            }
            rhs.push(Expr::mul([
                Expr::integer(-1),
                substitute(residual, &at_zero)?,
            ]));
            matrix.push(row);
        }
        solve_regular_affine(matrix, rhs, limits)
    }

    /// Finds every isolated regular real root of a specialized scalar polynomial residual.
    /// The nonvanishing jet derivative certifies local regularity by the implicit function theorem.
    /// Lower-order consistency equations are not solved. Domain-restricted residuals are rejected.
    pub fn solve_regular_scalar(
        &self,
        limits: RationalInequalityLimits,
    ) -> Result<Vec<RealAlgebraic>, PantelidesError> {
        let [residual] = self.top.as_slice() else {
            return Err(PantelidesError::NotScalar);
        };
        let jet = self
            .highest_jets()
            .next()
            .expect("one residual has one jet");
        if !residual.domain_conditions().is_empty() {
            return Err(PolynomialError::DomainRestricted.into());
        }
        if residual.free_symbols_iter().any(|symbol| symbol != jet) {
            return Err(PantelidesError::NotSpecialized);
        }
        let PolynomialUtilityOutcome::Value(degree) = polynomial_in_variable(residual, jet) else {
            return Err(PantelidesError::NonPolynomial);
        };
        if degree.is_some_and(|degree| degree as usize > limits.max_degree) {
            return Err(RationalInequalityError::ResourceLimit("degree").into());
        }
        let polynomial = Polynomial::from_expr(residual)?;
        let derivative = differentiate(&polynomial.to_expr(), jet)?;
        let solutions = solve_rational_inequalities_with_limits(
            &[
                PolynomialConstraint {
                    polynomial,
                    relation: PolynomialRelation::Equal,
                },
                PolynomialConstraint {
                    polynomial: Polynomial::from_expr(&derivative)?,
                    relation: PolynomialRelation::NotEqual,
                },
            ],
            limits,
        )?;
        debug_assert!(solutions.intervals.is_empty());
        Ok(solutions.points)
    }
}

/// Prolongs only equations reached from unmatched equations along alternating paths.
/// Assumes generic structural regularity: incidence is not a numerical rank certificate.
pub fn pantelides_reduce(
    system: &DaeSystem,
    limits: PantelidesLimits,
) -> Result<ReducedDae, PantelidesError> {
    system.reduce(limits)
}

fn value_symbols(expression: &Expr) -> BTreeSet<Symbol> {
    let mut symbols = BTreeSet::new();
    let mut seen = HashSet::new();
    let mut pending = vec![expression];
    while let Some(node) = pending.pop() {
        if seen.insert(node) {
            symbols.extend(node.as_symbol().cloned());
            pending.extend(node.children());
        }
    }
    symbols
}

fn is_zero(expression: &Expr) -> bool {
    expression
        .as_rational()
        .is_some_and(num_traits::Zero::is_zero)
}
