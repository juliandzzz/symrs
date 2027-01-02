//! Exact polynomial solutions with explicit restrictions on each family.

use crate::{DomainCondition, Expr, Polynomial, RealAlgebraic, Symbol};
use std::collections::{BTreeSet, HashMap};
use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, PolynomialIdeal, Qqbar, RationalFunction, Zp64,
};
use symrs_core::check_cancelled;

use super::{SolveError, SolveResult};

mod families;
mod integer;
mod points;
mod prime;

/// Coordinate domain for both assignments and unbound solution coordinates.
#[derive(Clone, Debug)]
pub enum SolveDomain {
    Integers,
    Rationals,
    Reals,
    Complexes,
    FiniteField(Zp64),
    AlgebraicExtension(AlgebraicExtension),
}

/// Exact coordinate, without coercing algebraic numbers to approximations.
#[derive(Clone, Debug)]
pub enum SolutionValue {
    Expression(Expr),
    Real(RealAlgebraic),
    Complex(Qqbar),
    Algebraic(AlgExtElem),
}

/// Coverage of the original problem, not an assertion of rational points.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Completeness {
    Complete,
    Generic,
    Partial,
}

/// A conjunction: assignments, remaining polynomial equations and guards.
/// All coordinates, including free parameters introduced for integer lattices,
/// range over the requested domain.
#[derive(Clone, Debug)]
pub struct SolutionBranch {
    pub assignments: Vec<(Symbol, SolutionValue)>,
    pub free_parameters: Vec<Symbol>,
    pub equations: Vec<Polynomial>,
    pub conditions: Vec<DomainCondition>,
    /// Geometric dimension, before restricting the coordinates to the domain.
    pub dimension: usize,
    pub completeness: Completeness,
}

impl SolutionBranch {
    fn point(assignments: Vec<(Symbol, SolutionValue)>) -> Self {
        Self {
            assignments,
            free_parameters: Vec::new(),
            equations: Vec::new(),
            conditions: Vec::new(),
            dimension: 0,
            completeness: Completeness::Complete,
        }
    }
}

/// Union of solution branches. An empty complete union has no solutions.
#[derive(Clone, Debug)]
pub struct SolutionSet {
    pub domain: SolveDomain,
    pub branches: Vec<SolutionBranch>,
    pub completeness: Completeness,
}

impl SolutionSet {
    /// Maximum branch dimension; the empty set has no dimension.
    pub fn dimension(&self) -> Option<usize> {
        self.branches.iter().map(|branch| branch.dimension).max()
    }

    pub fn is_zero_dimensional(&self) -> bool {
        self.dimension() == Some(0)
    }
}

/// Solve zero-valued rational expressions exactly. Symbols outside `variables`
/// are parameters, except for the distinguished number-field generator.
/// A complete union may contain guarded triangular equations: completeness
/// describes the represented set, not solvability by radicals or nonemptiness.
pub fn solve_in_domain(
    expressions: &[Expr],
    variables: &[Symbol],
    domain: SolveDomain,
) -> SolveResult<SolutionSet> {
    check_cancelled()?;
    if matches!(domain, SolveDomain::Reals)
        && expressions
            .iter()
            .flat_map(Expr::free_symbols_iter)
            .all(|s| variables.contains(s))
        && let Some(rows) = super::roots::algebraic_real_system(expressions, variables)?
    {
        let branches = rows
            .into_iter()
            .map(|row| {
                SolutionBranch::point(
                    variables
                        .iter()
                        .cloned()
                        .zip(row.into_iter().map(SolutionValue::Real))
                        .collect(),
                )
            })
            .collect();
        return Ok(SolutionSet {
            domain,
            branches,
            completeness: Completeness::Complete,
        });
    }
    let problem = Problem::lower(expressions, variables, &domain)?;
    let mut branches = solve(&problem, &domain)?;
    for branch in &mut branches {
        check_cancelled()?;
        branch.conditions.extend_from_slice(&problem.predicates);
        branch.conditions.sort_unstable();
        branch.conditions.dedup();
    }
    let completeness = branches
        .iter()
        .map(|b| b.completeness)
        .max()
        .unwrap_or(Completeness::Complete);
    Ok(SolutionSet {
        domain,
        branches,
        completeness,
    })
}

struct Problem {
    variables: Vec<Symbol>,
    parameters: Vec<Symbol>,
    equations: Vec<Polynomial>,
    inequations: Vec<Polynomial>,
    predicates: Vec<DomainCondition>,
    generator: Option<Symbol>,
}

impl Problem {
    fn lower(
        expressions: &[Expr],
        variables: &[Symbol],
        domain: &SolveDomain,
    ) -> SolveResult<Self> {
        let mut occupied = variables.iter().cloned().collect::<BTreeSet<_>>();
        if occupied.len() != variables.len() {
            return Err(SolveError::invalid("duplicate solution variable"));
        }

        let mut replacements = HashMap::new();
        let mut generator = None;
        if let SolveDomain::AlgebraicExtension(field) = domain {
            occupied.extend(expressions.iter().flat_map(symrs_core::free_symbols));
            let alpha = field.generator_expr();
            if let Some(symbol) = alpha.as_symbol() {
                if variables.contains(symbol) {
                    return Err(SolveError::invalid(
                        "field generator cannot be a solution variable",
                    ));
                }
                if occupied.contains(symbol) {
                    generator = Some(symbol.clone());
                }
            } else if alpha.as_rational().is_none()
                && expressions
                    .iter()
                    .any(|e| e.subexprs().any(|node| node == alpha))
            {
                let symbol = fresh_symbols(&occupied, "alpha")
                    .next()
                    .expect("infinite symbol stream");
                replacements.insert(alpha.clone(), Expr::symbol(symbol.name()));
                generator = Some(symbol);
            }
        }
        let mut problem = Self {
            variables: variables.to_vec(),
            parameters: Vec::new(),
            equations: Vec::new(),
            inequations: Vec::new(),
            predicates: Vec::new(),
            generator,
        };
        let mut symbols = BTreeSet::new();
        for expression in expressions {
            check_cancelled()?;
            let value = symrs_core::substitute(expression, &replacements).map_err(failure)?;
            symbols.extend(symrs_core::free_symbols(&value));
            for guard in value.domain_conditions() {
                match guard {
                    DomainCondition::NonZero(factor) => problem.add_relation(factor, false)?,
                    DomainCondition::Predicate { .. } => problem.predicates.push(guard.clone()),
                }
            }
            problem.add_relation(&value, true)?;
        }
        if let (Some(symbol), SolveDomain::AlgebraicExtension(field)) = (&problem.generator, domain)
        {
            let variable = Expr::symbol(symbol.name());
            let modulus = field
                .minimal_polynomial()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .fold(Expr::integer(0), |value, c| {
                    Expr::add([
                        Expr::mul([value, variable.clone()]),
                        Expr::from_normalized_rational(c),
                    ])
                });
            problem
                .equations
                .push(Polynomial::from_expr(&modulus).map_err(failure)?);
            problem.variables.push(symbol.clone());
        }
        problem.parameters = symbols
            .into_iter()
            .filter(|s| !problem.variables.contains(s))
            .collect();
        Ok(problem)
    }

    fn add_relation(&mut self, expr: &Expr, zero: bool) -> SolveResult<()> {
        let value = RationalFunction::from_expr_algebraic(expr).map_err(failure)?;
        if zero {
            if !value.is_zero() {
                self.equations.push(value.numerator().clone());
            }
        } else {
            self.inequations.push(value.numerator().clone());
        }
        if value.denominator() != &Polynomial::one() {
            self.inequations.push(value.denominator().clone());
        }
        Ok(())
    }
}

fn solve(problem: &Problem, domain: &SolveDomain) -> SolveResult<Vec<SolutionBranch>> {
    if problem.inequations.iter().any(Polynomial::is_zero) {
        return Ok(Vec::new());
    }
    if let SolveDomain::FiniteField(field) = domain {
        let mut coordinates = problem.variables.clone();
        coordinates.extend_from_slice(&problem.parameters);
        return prime::solve(
            &problem.equations,
            &problem.inequations,
            &coordinates,
            *field,
        );
    }
    if problem.equations.is_empty() {
        let mut branch = SolutionBranch::point(Vec::new());
        branch.free_parameters = problem.variables.clone();
        branch
            .free_parameters
            .extend_from_slice(&problem.parameters);
        branch.dimension = branch.free_parameters.len();
        branch.conditions = problem
            .inequations
            .iter()
            .map(|p| DomainCondition::NonZero(p.to_expr()))
            .collect();
        return Ok(vec![branch]);
    }
    if problem.equations.iter().any(|p| p.variables().is_empty()) {
        return Ok(Vec::new());
    }
    if !problem.parameters.is_empty() {
        return families::parametric(problem, domain);
    }
    if matches!(domain, SolveDomain::Integers) && integer::is_affine(&problem.equations) {
        return integer::solve(problem);
    }
    // Every nonzero univariate system is finite. The point solver uses a
    // primitive gcd, avoiding both Gröbner completion and a quotient table.
    if problem.variables.len() == 1 && problem.inequations.is_empty() {
        return points::solve(
            &problem.equations,
            &problem.variables,
            domain,
            problem.generator.as_ref(),
        );
    }
    let mut ideal = PolynomialIdeal::new(problem.equations.clone(), problem.variables.clone())
        .map_err(failure)?;
    // For finite varieties saturation removes exactly the forbidden points.
    // On families its closure can put points back, so keep the open guards.
    for factor in &problem.inequations {
        ideal = ideal.saturate(factor).map_err(failure)?;
    }
    if ideal.is_unit_ideal() {
        return Ok(Vec::new());
    }
    if ideal.basis().is_zero_dimensional(&problem.variables) {
        return points::solve(
            &ideal.generators(),
            &problem.variables,
            domain,
            problem.generator.as_ref(),
        );
    }
    families::triangular(problem, domain, &ideal.generators(), &problem.inequations)
}

fn fresh_symbols<'a>(
    occupied: &'a BTreeSet<Symbol>,
    prefix: &'a str,
) -> impl Iterator<Item = Symbol> + 'a {
    (0usize..)
        .map(move |index| Symbol::new(format!("_{prefix}{index}")))
        .filter(|s| !occupied.contains(s))
}

fn failure(error: impl std::fmt::Display) -> SolveError {
    match check_cancelled() {
        Ok(()) => SolveError::invalid(error),
        Err(cancelled) => SolveError::Cancelled(cancelled),
    }
}
