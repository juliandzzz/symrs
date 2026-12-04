//! Bounded real equation-set classification over exact polynomial/rational input.
//!
//! Finite roots are delegated to the A13 exact real-system solver. A06
//! resultants/discriminants and the existing real-root API are reused for
//! safe elimination and multiplicity checks; this module adds no root-finder.

use std::collections::{BTreeSet, HashSet};

use thiserror::Error;

use crate::{
    DomainCondition, Expr, ExprError, Polynomial, PolynomialError, RationalFunction,
    RationalFunctionError, Symbol,
};

use crate::math::{
    Assumptions, DifferentiationError, EliminationError, EliminationLimits, EliminationResource,
    EquationResidualCertificate, Predicate, RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits,
    ZeroDimensionalResourceError, ZeroDimensionalSolveOutcome, ZeroDimensionalSolverError,
    ZeroDimensionalSolverLimits, ZeroDimensionalUnsupported, discriminant_with_limits,
    solve_zero_dimensional_real_system_with_limits,
};

mod elimination;
mod parametric;
mod roots;
mod validation;

use elimination::{
    EliminationPreflight, elimination_preflight, filter_domain_exclusions, univariate_multiplicity,
};
use parametric::classify_parametric_linear;
use roots::{
    classify_zero_variable, filter_defined_when, filter_domain_conditions, root_conditions,
};
use validation::{
    assumptions_as_conditions, check_input_rationals, check_polynomial_bounds, conservative_degree,
    contains_function, contains_rational_power, insert_unique, polynomial_is_one, push_unique,
    source_domain_conditions, source_domain_expressions, variable_degree,
};

/// Maximum equations accepted by default.
pub const MAX_SOLVE_SET_EQUATIONS: usize = 32;
/// Maximum combined unknown and parameter symbols accepted by default.
pub const MAX_SOLVE_SET_SYMBOLS: usize = 4;
/// Maximum aggregate expression nodes accepted by default.
pub const MAX_SOLVE_SET_EXPRESSION_NODES: usize = 512;
/// Maximum conservative expression and polynomial degree accepted by default.
pub const MAX_SOLVE_SET_DEGREE: usize = 12;
/// Maximum sparse terms in a converted polynomial by default.
pub const MAX_SOLVE_SET_TERMS: usize = 2_048;
/// Maximum input or output rational coefficient bit length by default.
pub const MAX_SOLVE_SET_COEFFICIENT_BITS: u64 = 2_048;
/// Maximum finite points returned by default.
pub const MAX_SOLVE_SET_ROOTS: usize = 10_000;
/// Maximum exact domain-guard checks by default.
pub const MAX_SOLVE_SET_DOMAIN_CHECKS: usize = 256;
/// Maximum A06 resultant preflights by default.
pub const MAX_SOLVE_SET_ELIMINATION_CHECKS: usize = 32;

/// Relation of an input expression pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EquationRelation {
    /// Equality.
    Equal,
    /// Inequality relation.
    NotEqual,
    /// Strict less-than relation.
    LessThan,
    /// Less-than-or-equal relation.
    LessOrEqual,
    /// Strict greater-than relation.
    GreaterThan,
    /// Greater-than-or-equal relation.
    GreaterOrEqual,
}

/// One exact relation between two expressions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Equation {
    left: Expr,
    relation: EquationRelation,
    right: Expr,
}

impl Equation {
    /// Constructs an equality, left = right.
    #[must_use]
    pub fn equal(left: Expr, right: Expr) -> Self {
        Self {
            left,
            relation: EquationRelation::Equal,
            right,
        }
    }

    /// Constructs any relation. Inequalities are typed but refused by this stage.
    #[must_use]
    pub fn new(left: Expr, relation: EquationRelation, right: Expr) -> Self {
        Self {
            left,
            relation,
            right,
        }
    }

    #[must_use]
    pub fn left(&self) -> &Expr {
        &self.left
    }
    #[must_use]
    pub fn relation(&self) -> EquationRelation {
        self.relation
    }
    #[must_use]
    pub fn right(&self) -> &Expr {
        &self.right
    }

    fn residual(&self) -> Expr {
        Expr::add([
            self.left.clone(),
            Expr::mul([Expr::integer(-1), self.right.clone()]),
        ])
    }
}

/// Finite work limits for the classifier and its delegated exact backends.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SolveSetLimits {
    /// Maximum input equation count.
    pub max_equations: usize,
    /// Maximum combined unknown and parameter symbol count.
    pub max_symbols: usize,
    /// Maximum aggregate expression-node count.
    pub max_expression_nodes: usize,
    /// Maximum conservative degree in inputs and converted polynomials.
    pub max_degree: usize,
    /// Maximum sparse term count in each converted polynomial.
    pub max_terms: usize,
    /// Maximum numerator or denominator bit length for coefficients.
    pub max_coefficient_bits: u64,
    /// Maximum number of finite roots returned.
    pub max_roots: usize,
    /// Maximum root/guard combinations checked exactly.
    pub max_domain_checks: usize,
    /// Maximum exact resultants computed as a preflight.
    pub max_elimination_checks: usize,
    /// Limits for the existing A13 real-system solver.
    pub zero_dimensional: ZeroDimensionalSolverLimits,
    /// Limits for the existing A06 elimination routines.
    pub elimination: EliminationLimits,
    /// Limits for exact real-algebraic comparisons.
    pub algebraic: RealAlgebraicLimits,
}

impl Default for SolveSetLimits {
    fn default() -> Self {
        Self {
            max_equations: MAX_SOLVE_SET_EQUATIONS,
            max_symbols: MAX_SOLVE_SET_SYMBOLS,
            max_expression_nodes: MAX_SOLVE_SET_EXPRESSION_NODES,
            max_degree: MAX_SOLVE_SET_DEGREE,
            max_terms: MAX_SOLVE_SET_TERMS,
            max_coefficient_bits: MAX_SOLVE_SET_COEFFICIENT_BITS,
            max_roots: MAX_SOLVE_SET_ROOTS,
            max_domain_checks: MAX_SOLVE_SET_DOMAIN_CHECKS,
            max_elimination_checks: MAX_SOLVE_SET_ELIMINATION_CHECKS,
            zero_dimensional: ZeroDimensionalSolverLimits::default(),
            elimination: EliminationLimits::default(),
            algebraic: RealAlgebraicLimits::default(),
        }
    }
}

/// Why an equation class is explicitly refused.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SolveSetUnsupported {
    #[error("inequalities are handled by a separate solver stage")]
    Inequality,
    #[error("transcendental equations are not attempted by this stage")]
    Transcendental,
    #[error("parameters are supported only for one linear equation in one unknown")]
    ParameterizedSystem,
    #[error("opaque domain predicates are outside the supported rational domain class")]
    OpaqueDomainCondition,
    #[error("expression is outside the supported exact polynomial/rational fragment")]
    UnsupportedExpression,
    #[error("real locus of this positive-dimensional ideal is not classified")]
    RealLocusUndetermined,
    #[error("zero-dimensional real solver does not support this system")]
    ZeroDimensionalSolver(ZeroDimensionalUnsupported),
}

/// A finite work bound reached; no partial roots are returned.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SolveSetResource {
    #[error("equation count limit ({limit})")]
    Equations { limit: usize },
    #[error("symbol count limit ({limit})")]
    Symbols { limit: usize },
    #[error("expression-node count limit ({limit})")]
    ExpressionNodes { limit: usize },
    #[error("polynomial degree limit ({limit})")]
    Degree { limit: usize },
    #[error("polynomial term-count limit ({limit})")]
    Terms { limit: usize },
    #[error("coefficient bit-length limit ({limit})")]
    CoefficientBits { limit: u64 },
    #[error("root count limit ({limit})")]
    Roots { limit: usize },
    #[error("domain-check count limit ({limit})")]
    DomainChecks { limit: usize },
    #[error("elimination resource limit: {resource} ({limit})")]
    Elimination {
        resource: EliminationResource,
        limit: usize,
    },
    #[error("zero-dimensional solver resource: {0}")]
    ZeroDimensional(ZeroDimensionalResourceError),
    #[error("real-algebraic resource: {0}")]
    Algebraic(RealAlgebraicError),
}

/// Exact non-resource errors from validation or delegated arithmetic.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum SolveSetError {
    #[error("unknown {0} was declared more than once")]
    DuplicateVariable(String),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    ZeroDimensional(#[from] ZeroDimensionalSolverError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Elimination(#[from] EliminationError),
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    #[error("solve-set invariant failed: {0}")]
    Invariant(&'static str),
}

/// Exact multiplicity for a univariate equation or set multiplicity otherwise.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RootMultiplicity {
    /// Exact algebraic multiplicity in a single univariate equation.
    Exact(usize),
    /// A distinct point of a multivariate or multi-equation set; local
    /// intersection multiplicity is not computed in that case.
    DistinctPoint,
}

/// One exactly certified finite real point.
#[derive(Clone, Debug)]
pub struct FiniteRoot {
    coordinates: Vec<RealAlgebraic>,
    multiplicity: RootMultiplicity,
    residual_certificates: Vec<EquationResidualCertificate>,
    conditions: Vec<Predicate>,
    domain_conditions: Vec<DomainCondition>,
}

impl FiniteRoot {
    #[must_use]
    pub fn coordinates(&self) -> &[RealAlgebraic] {
        &self.coordinates
    }
    #[must_use]
    pub fn multiplicity(&self) -> RootMultiplicity {
        self.multiplicity
    }
    #[must_use]
    pub fn residual_certificates(&self) -> &[EquationResidualCertificate] {
        &self.residual_certificates
    }
    /// Returns assumption predicates that remain conditional at this root.
    pub fn conditions(&self) -> &[Predicate] {
        &self.conditions
    }
    /// Returns source-domain guards not decided at this root.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }
}

/// Result of one exact parameter branch for a linear equation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ParametricBranchResult {
    /// The unique solution expressed exactly in parameters.
    Root(Expr),
    /// Every real value of the unknown is a solution.
    AllReals,
    /// No real value of the unknown is a solution.
    Empty,
}

/// One branch with exact conditions under which its result applies.
///
/// Conditions may also restrict the unknown itself when a branch denotes all
/// real values; root branches substitute the exact parametric root into such
/// predicates before retaining them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricBranch {
    conditions: Vec<Predicate>,
    domain_conditions: Vec<DomainCondition>,
    result: ParametricBranchResult,
}

impl ParametricBranch {
    #[must_use]
    pub fn conditions(&self) -> &[Predicate] {
        &self.conditions
    }
    /// Returns source-domain guards that remain conditional on this branch.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }
    #[must_use]
    pub fn result(&self) -> &ParametricBranchResult {
        &self.result
    }
}

/// Complete conditional result for one linear equation in one unknown.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricSolutionSet {
    variable: Symbol,
    parameters: Vec<Symbol>,
    branches: Vec<ParametricBranch>,
}

impl ParametricSolutionSet {
    #[must_use]
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }
    #[must_use]
    pub fn parameters(&self) -> &[Symbol] {
        &self.parameters
    }
    #[must_use]
    pub fn branches(&self) -> &[ParametricBranch] {
        &self.branches
    }
}

/// A supported real positive-dimensional set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PositiveDimensionalSet {
    variables: Vec<Symbol>,
    dimension: usize,
    defined_when: Vec<Predicate>,
    domain_conditions: Vec<DomainCondition>,
    description: &'static str,
}

impl PositiveDimensionalSet {
    #[must_use]
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    #[must_use]
    pub fn defined_when(&self) -> &[Predicate] {
        &self.defined_when
    }
    /// Returns source-domain guards not discharged by the supplied assumptions.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }
    #[must_use]
    pub fn description(&self) -> &'static str {
        self.description
    }
}

/// Typed classification over the real unknowns.
#[derive(Clone, Debug)]
pub enum SolveSet {
    /// Complete distinct finite real roots with exact residual certificates.
    Finite {
        /// Unknown order shared by each coordinate tuple.
        variables: Vec<Symbol>,
        /// Exact roots and their multiplicity information.
        roots: Vec<FiniteRoot>,
    },
    /// No real tuple satisfies the equations and their domains.
    Empty,
    /// Exact conditional cases for a parameterized linear equation.
    Parametric(ParametricSolutionSet),
    /// A positive-dimensional real set whose dimension is established.
    PositiveDimensional(PositiveDimensionalSet),
    /// The input class is refused without guessing a solution set.
    Unsupported(SolveSetUnsupported),
    /// A finite work bound stopped classification; no partial roots are returned.
    ResourceLimit(SolveSetResource),
}

/// Classifies equations over the reals using default finite work limits.
/// Symbols not listed as unknowns are parameters. Only one linear equation in
/// one unknown is parameterized. Every other supported equation is polynomial
/// or rational over Q. Transcendentals and inequalities are refused.
pub fn solve_equation_set(
    equations: &[Equation],
    variables: &[Symbol],
) -> Result<SolveSet, SolveSetError> {
    solve_equation_set_with_assumptions(equations, variables, &Assumptions::new())
}

/// Classifies equations over the reals using caller-selected finite limits.
pub fn solve_equation_set_with_limits(
    equations: &[Equation],
    variables: &[Symbol],
    limits: SolveSetLimits,
) -> Result<SolveSet, SolveSetError> {
    solve_equation_set_with_assumptions_and_limits(
        equations,
        variables,
        &Assumptions::new(),
        limits,
    )
}

/// Classifies equations over the reals under a conservative assumption context.
///
/// Provably false roots and guards are removed, provably true guards are
/// discharged, and undecided predicates are retained on the corresponding
/// conditional result. Unknown is never treated as True.
pub fn solve_equation_set_with_assumptions(
    equations: &[Equation],
    variables: &[Symbol],
    assumptions: &Assumptions,
) -> Result<SolveSet, SolveSetError> {
    solve_equation_set_with_assumptions_and_limits(
        equations,
        variables,
        assumptions,
        SolveSetLimits::default(),
    )
}

/// Classifies equations under assumptions and caller-selected finite limits.
pub fn solve_equation_set_with_assumptions_and_limits(
    equations: &[Equation],
    variables: &[Symbol],
    assumptions: &Assumptions,
    limits: SolveSetLimits,
) -> Result<SolveSet, SolveSetError> {
    if equations.len() > limits.max_equations {
        return Ok(SolveSet::ResourceLimit(SolveSetResource::Equations {
            limit: limits.max_equations,
        }));
    }
    let mut declared = HashSet::with_capacity(variables.len());
    for variable in variables {
        if !declared.insert(variable.clone()) {
            return Err(SolveSetError::DuplicateVariable(variable.name().to_owned()));
        }
    }
    if variables.len() > limits.max_symbols {
        return Ok(SolveSet::ResourceLimit(SolveSetResource::Symbols {
            limit: limits.max_symbols,
        }));
    }
    if equations
        .iter()
        .any(|equation| equation.relation != EquationRelation::Equal)
    {
        return Ok(SolveSet::Unsupported(SolveSetUnsupported::Inequality));
    }
    if equations.is_empty() {
        return Ok(if variables.is_empty() {
            SolveSet::Finite {
                variables: Vec::new(),
                roots: vec![FiniteRoot {
                    coordinates: Vec::new(),
                    multiplicity: RootMultiplicity::DistinctPoint,
                    residual_certificates: Vec::new(),
                    conditions: Vec::new(),
                    domain_conditions: Vec::new(),
                }],
            }
        } else {
            SolveSet::PositiveDimensional(PositiveDimensionalSet {
                variables: variables.to_vec(),
                dimension: variables.len(),
                defined_when: assumptions_as_conditions(assumptions),
                domain_conditions: Vec::new(),
                description: "all real tuples satisfy the empty equation set",
            })
        });
    }
    let residuals = equations.iter().map(Equation::residual).collect::<Vec<_>>();
    if residuals.iter().any(contains_function) {
        return Ok(SolveSet::Unsupported(SolveSetUnsupported::Transcendental));
    }
    let mut nodes = 0usize;
    let mut symbols = BTreeSet::new();
    for expression in &residuals {
        nodes = nodes.saturating_add(expression.node_count());
        if nodes > limits.max_expression_nodes {
            return Ok(SolveSet::ResourceLimit(SolveSetResource::ExpressionNodes {
                limit: limits.max_expression_nodes,
            }));
        }
        if let Some(resource) = check_input_rationals(expression, limits) {
            return Ok(SolveSet::ResourceLimit(resource));
        }
        if contains_rational_power(expression) {
            return Ok(SolveSet::Unsupported(
                SolveSetUnsupported::UnsupportedExpression,
            ));
        }
        if let Err(resource) = conservative_degree(expression, limits.max_degree) {
            return Ok(SolveSet::ResourceLimit(resource));
        }
        symbols.extend(expression.free_symbols_iter().cloned());
    }
    symbols.extend(variables.iter().cloned());
    if symbols.len() > limits.max_symbols {
        return Ok(SolveSet::ResourceLimit(SolveSetResource::Symbols {
            limit: limits.max_symbols,
        }));
    }
    let parameters = symbols
        .iter()
        .filter(|symbol| !declared.contains(*symbol))
        .cloned()
        .collect::<Vec<_>>();
    let source_conditions = source_domain_conditions(&residuals);
    let domain_expressions = match source_domain_expressions(&residuals) {
        Ok(expressions) => expressions,
        Err(reason) => return Ok(SolveSet::Unsupported(reason)),
    };
    if !parameters.is_empty() {
        return classify_parametric_linear(
            &residuals,
            variables,
            &parameters,
            &domain_expressions,
            &source_conditions,
            assumptions,
            limits,
        );
    }
    let mut generators = Vec::with_capacity(residuals.len());
    let mut guards = Vec::new();
    for expression in &residuals {
        let rational = match RationalFunction::from_expr_algebraic(expression) {
            Ok(value) => value,
            Err(RationalFunctionError::UnsupportedExpression(_)) => {
                return Ok(SolveSet::Unsupported(
                    SolveSetUnsupported::UnsupportedExpression,
                ));
            }
            Err(error) => return Err(error.into()),
        };
        for polynomial in [rational.numerator(), rational.denominator()] {
            if let Some(resource) = check_polynomial_bounds(polynomial, limits) {
                return Ok(SolveSet::ResourceLimit(resource));
            }
        }
        generators.push(rational.numerator().clone());
        if !polynomial_is_one(rational.denominator()) {
            insert_unique(&mut guards, rational.denominator().clone());
        }
    }
    for expression in domain_expressions {
        let rational = match RationalFunction::from_expr_algebraic(&expression) {
            Ok(value) => value,
            Err(RationalFunctionError::UnsupportedExpression(_)) => {
                return Ok(SolveSet::Unsupported(
                    SolveSetUnsupported::UnsupportedExpression,
                ));
            }
            Err(error) => return Err(error.into()),
        };
        if let Some(resource) = check_polynomial_bounds(rational.numerator(), limits) {
            return Ok(SolveSet::ResourceLimit(resource));
        }
        if !polynomial_is_one(rational.denominator()) {
            insert_unique(&mut guards, rational.denominator().clone());
        }
        insert_unique(&mut guards, rational.numerator().clone());
    }
    if guards.iter().any(Polynomial::is_zero) {
        return Ok(SolveSet::Empty);
    }
    if variables.is_empty() {
        return classify_zero_variable(
            &generators,
            &guards,
            &source_conditions,
            assumptions,
            limits,
        );
    }
    if generators.iter().all(Polynomial::is_zero) {
        let Some(domain_conditions) = filter_domain_conditions(&source_conditions, assumptions)
        else {
            return Ok(SolveSet::Empty);
        };
        let Some(mut defined_when) = filter_defined_when(&guards, assumptions) else {
            return Ok(SolveSet::Empty);
        };
        for condition in assumptions_as_conditions(assumptions) {
            push_unique(&mut defined_when, condition);
        }
        return Ok(SolveSet::PositiveDimensional(PositiveDimensionalSet {
            variables: variables.to_vec(),
            dimension: variables.len(),
            defined_when,
            domain_conditions,
            description: "all real tuples outside the exact rational domain exclusions",
        }));
    }
    match elimination_preflight(&generators, variables, limits)? {
        EliminationPreflight::NoCommonZero => return Ok(SolveSet::Empty),
        EliminationPreflight::Resource(resource) => return Ok(SolveSet::ResourceLimit(resource)),
        EliminationPreflight::Continue => {}
    }
    let solved = match solve_zero_dimensional_real_system_with_limits(
        &generators,
        variables,
        limits.zero_dimensional,
    )? {
        ZeroDimensionalSolveOutcome::Complete(solution) => solution,
        ZeroDimensionalSolveOutcome::PositiveDimensional => {
            if generators.iter().all(Polynomial::is_zero) {
                unreachable!("the all-zero case was handled above");
            }
            return Ok(SolveSet::Unsupported(
                SolveSetUnsupported::RealLocusUndetermined,
            ));
        }
        ZeroDimensionalSolveOutcome::Unsupported(reason) => {
            return Ok(SolveSet::Unsupported(
                SolveSetUnsupported::ZeroDimensionalSolver(reason),
            ));
        }
        ZeroDimensionalSolveOutcome::ResourceError(error) => {
            return Ok(SolveSet::ResourceLimit(SolveSetResource::ZeroDimensional(
                error,
            )));
        }
    };
    if solved.is_unit_ideal() || solved.solutions().is_empty() {
        return Ok(SolveSet::Empty);
    }
    let filtered = match filter_domain_exclusions(
        solved.solutions(),
        &generators,
        &guards,
        variables,
        limits,
    )? {
        Ok(values) => values,
        Err(resource) => return Ok(SolveSet::ResourceLimit(resource)),
    };
    if filtered.is_empty() {
        return Ok(SolveSet::Empty);
    }
    if filtered.len() > limits.max_roots {
        return Ok(SolveSet::ResourceLimit(SolveSetResource::Roots {
            limit: limits.max_roots,
        }));
    }
    let repeated_univariate_roots = if variables.len() == 1
        && equations.len() == 1
        && variable_degree(&generators[0], &variables[0]) > 1
    {
        match discriminant_with_limits(&generators[0], &variables[0], &limits.elimination) {
            Ok(discriminant) => discriminant.is_zero(),
            Err(EliminationError::ResourceLimit { resource, limit }) => {
                return Ok(SolveSet::ResourceLimit(SolveSetResource::Elimination {
                    resource,
                    limit,
                }));
            }
            Err(error) => return Err(error.into()),
        }
    } else {
        false
    };
    let mut roots = Vec::with_capacity(filtered.len());
    for solution in filtered {
        let Some((conditions, domain_conditions)) =
            root_conditions(assumptions, variables, &solution, &source_conditions)?
        else {
            continue;
        };
        let multiplicity = if variables.len() == 1 && equations.len() == 1 {
            match univariate_multiplicity(
                &generators[0],
                &variables[0],
                &solution.coordinates()[0],
                limits,
                repeated_univariate_roots,
            )? {
                Ok(value) => RootMultiplicity::Exact(value),
                Err(resource) => return Ok(SolveSet::ResourceLimit(resource)),
            }
        } else {
            RootMultiplicity::DistinctPoint
        };
        roots.push(FiniteRoot {
            coordinates: solution.coordinates().to_vec(),
            multiplicity,
            residual_certificates: solution.residual_certificates().to_vec(),
            conditions,
            domain_conditions,
        });
    }
    if roots.is_empty() {
        return Ok(SolveSet::Empty);
    }
    Ok(SolveSet::Finite {
        variables: variables.to_vec(),
        roots,
    })
}

#[cfg(test)]
mod tests;
