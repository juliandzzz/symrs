//! Structural index reduction over explicitly declared finite chains of derivative symbols.

#![allow(clippy::mutable_key_type)] // Expr equality and hashing ignore its derived caches.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use symrs::{
    DifferentiationError, Expr, ExprError, Polynomial, PolynomialConstraint, PolynomialError,
    PolynomialRelation, PolynomialUtilityOutcome, RationalInequalityError,
    RationalInequalityLimits, RealAlgebraic, Symbol, SymbolicExprMatrix, SymbolicMatrixError,
    SymbolicMatrixLimits, differentiate, polynomial_in_variable,
    solve_rational_inequalities_with_limits, substitute,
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

    fn check_problem_size(self, equations: usize, jets: usize) -> Result<(), StructuralError> {
        self.graph.check_vertices(equations, jets)
    }

    fn incidence_graph(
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

    fn check_expression(self, expression: &Expr) -> Result<(), PantelidesError> {
        if expression.node_count() > self.expression_nodes {
            return Err(PantelidesError::ExpressionLimit(self.expression_nodes));
        }
        Ok(())
    }
}

impl Default for PantelidesLimits {
    fn default() -> Self {
        Self::new(StructuralLimits::default(), 128, 4_096)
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
    #[error("no derivative symbol was provided for {0:?}")]
    MissingJet(Symbol),
    #[error("alternating search reached a residual independent of all jet values: equation {0}")]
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
    /// Include unused higher jets if reduction may need them. A singleton may be algebraic.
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
        Ok(Self {
            residuals,
            chains,
            time,
            jet_slots,
        })
    }

    fn reduce(&self, limits: PantelidesLimits) -> Result<ReducedDae, PantelidesError> {
        let dimension = self.residuals.len();
        limits.check_problem_size(dimension, self.jet_slots.len())?;
        let mut top = self.residuals.clone();
        let mut history = vec![vec![]; dimension];
        let mut steps = 0;
        loop {
            for residual in &top {
                limits.check_expression(residual)?;
            }
            let symbols: Vec<_> = top.iter().map(value_symbols).collect();
            let (graph, highest) = self.incidence(&symbols, limits)?;
            let matching = graph.maximum_matching();
            if matching.cardinality() == dimension {
                let index = history.iter().map(Vec::len).max().expect("nonempty DAE")
                    + usize::from(highest.contains(&0));
                let chains = self
                    .chains
                    .iter()
                    .zip(highest)
                    .map(|(chain, order)| chain[..=order].to_vec())
                    .collect();
                return Ok(ReducedDae {
                    top,
                    history,
                    chains,
                    index,
                    blt: graph.decompose_matching(&matching),
                    limits,
                });
            }
            let marked = graph.overdetermined_equations(&matching);
            limits.charge_derivatives(&mut steps, marked.len())?;
            for equation in marked {
                if !symbols[equation]
                    .iter()
                    .any(|symbol| self.jet_slots.contains_key(symbol))
                {
                    return Err(PantelidesError::StructurallySingular(equation));
                }
                let next = self.total_derivative(&top[equation], &symbols[equation], limits)?;
                history[equation].push(std::mem::replace(&mut top[equation], next));
            }
        }
    }

    fn incidence(
        &self,
        symbols: &[BTreeSet<Symbol>],
        limits: PantelidesLimits,
    ) -> Result<(IncidenceGraph, Vec<usize>), StructuralError> {
        let slots = |row: &BTreeSet<Symbol>| {
            row.iter()
                .filter_map(|symbol| self.jet_slots.get(symbol).copied())
                .collect::<Vec<_>>()
        };
        let mut highest = vec![0; self.chains.len()];
        let rows: Vec<_> = symbols.iter().map(slots).collect();
        for &(variable, order) in rows.iter().flatten() {
            highest[variable] = highest[variable].max(order);
        }
        let edges = rows.iter().enumerate().flat_map(|(i, row)| {
            row.iter()
                .filter(|&&(variable, order)| highest[variable] == order)
                .map(move |&(variable, _)| (i, variable))
        });
        Ok((
            limits.incidence_graph(symbols.len(), highest.len(), edges)?,
            highest,
        ))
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
                    let next = self.chains[variable]
                        .get(order + 1)
                        .ok_or_else(|| PantelidesError::MissingJet(symbol.clone()))?;
                    terms.push(Expr::mul([partial, Expr::symbol(next.name())]));
                }
            }
        }
        let result = Expr::add(terms);
        limits.check_expression(&result)?;
        Ok(result)
    }
}

impl ReducedDae {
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
