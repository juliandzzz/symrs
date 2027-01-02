//! Guarded real and complex solution sets and certified fewnomial isolation.

#![allow(clippy::mutable_key_type)] // Expr keys are immutable; the interior hash cache is derived.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};

use num_traits::Zero;
use symrs_core::{
    DomainCondition, Expr, ExprError, ExprView, Symbol, WorkGuard, free_symbols, substitute,
};
use thiserror::Error;

use crate::math::{Assumptions, REAL_POSITIVE_DOMAIN_PREDICATE, radical_roots};

mod branches;
mod exact;
pub mod fewnomials;
mod inverses;
mod lambert;
mod polynomial;
mod radical;
mod sets;
pub mod system;

pub use crate::math::primitives::domain_predicates::{
    LAMBERT_BRANCH, LOG_RANGE, SQRT_RANGE, ZERO_VALUE,
};
pub use sets::{SetDomain, SymbolicSet};

use exact::{condition_truth, exp, is_zero, negate, sign, subtract};
use polynomial::{Affine, Polynomial};

/// Work budgets for exact real transcendental solving.
/// The recursive grammar and quartic closed-form solver retain their structural guards.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TranscendentalLimits {
    max_nodes: usize,
    max_rational_bits: u64,
    max_exponent: u64,
    max_squaring_rounds: usize,
    max_expansion_terms: usize,
}

impl Default for TranscendentalLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl TranscendentalLimits {
    /// Removes configurable work limits while retaining recursion safety.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_nodes: usize::MAX,
            max_rational_bits: u64::MAX,
            max_exponent: u64::MAX,
            max_squaring_rounds: usize::MAX,
            max_expansion_terms: usize::MAX,
        }
    }

    /// Bounds the number of distinct input and intermediate nodes.
    #[must_use]
    pub const fn with_max_nodes(mut self, maximum: usize) -> Self {
        self.max_nodes = maximum;
        self
    }

    /// Bounds the bit length of rational numerators and denominators.
    #[must_use]
    pub const fn with_max_rational_bits(mut self, maximum: u64) -> Self {
        self.max_rational_bits = maximum;
        self
    }

    /// Bounds the magnitude of each exponent numerator and denominator.
    #[must_use]
    pub const fn with_max_exponent(mut self, maximum: u64) -> Self {
        self.max_exponent = maximum;
        self
    }

    /// Bounds the number of radical-isolation squarings.
    #[must_use]
    pub const fn with_max_squaring_rounds(mut self, maximum: usize) -> Self {
        self.max_squaring_rounds = maximum;
        self
    }

    /// Bounds the terms produced by one distributive product or square.
    #[must_use]
    pub const fn with_max_expansion_terms(mut self, maximum: usize) -> Self {
        self.max_expansion_terms = maximum;
        self
    }
}

/// Real sign assumptions and work budgets for [`solve_transcendental_with`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TranscendentalSolveOptions<'a> {
    pub assumptions: Option<&'a Assumptions>,
    pub limits: TranscendentalLimits,
}

impl<'a> TranscendentalSolveOptions<'a> {
    /// Start with no assumptions and unbounded work limits.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            assumptions: None,
            limits: TranscendentalLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_assumptions(self, assumptions: &'a Assumptions) -> Self {
        Self {
            assumptions: Some(assumptions),
            ..self
        }
    }

    #[must_use]
    pub const fn with_limits(self, limits: TranscendentalLimits) -> Self {
        Self { limits, ..self }
    }
}

/// The solver distinguishes proved emptiness from expressions it cannot solve.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum TranscendentalSolveError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("unsupported transcendental equation form")]
    UnsupportedEquation,
    #[error("a domain or degree condition requires an unresolved case split")]
    UndeterminedDomain,
    #[error("the substitution polynomial could not be solved by radicals")]
    UnsupportedPolynomial,
    #[error("the equation exceeds a transcendental solver resource limit")]
    ResourceLimit,
}

/// Solves an equation over the requested scalar domain.
///
/// Complex `log` takes its boundary value at +π; `sqrt` is the principal
/// square root. Variable-exponent `Power` denotes exp(exponent * Log(base))
/// for nonzero base. Integer images bind distinct indices at each inverse
/// step. Conditions on a returned expression restrict its specializations.
///
/// # Errors
/// Returns an error for unsupported equations or unresolved case splits.
pub fn solveset(equation: &Expr, var: &Symbol, domain: SetDomain) -> SolveResult {
    match domain {
        SetDomain::Reals => solve_transcendental(equation, var),
        SetDomain::Integers => {
            Ok(solve_transcendental(equation, var)?.intersection(SymbolicSet::Domain(domain)))
        }
        SetDomain::Complex => solve_in(
            equation,
            var,
            &Assumptions::new(),
            TranscendentalLimits::unbounded(),
            domain,
        ),
    }
}

/// Solves an expression equal to zero, or a binary `Eq`/`Equal` application.
///
/// The unknown and other scalar symbols are real. Variable-exponent `Power`,
/// `pow`, and `real_power` use the positive-base real branch. Unresolved root
/// domain predicates remain on individual elements or images; parameter
/// degeneracies that need a separate case split are rejected.
///
/// # Errors
/// Returns an error for unsupported forms, unresolved case splits or exceeded
/// resource bounds. Polynomial substitutions are limited to degree four.
pub fn solve_transcendental(
    equation: &Expr,
    var: &Symbol,
) -> Result<SymbolicSet, TranscendentalSolveError> {
    solve_transcendental_with(equation, var, TranscendentalSolveOptions::default())
}

/// Solves an equation over the reals with optional sign assumptions and work budgets.
pub fn solve_transcendental_with(
    equation: &Expr,
    var: &Symbol,
    options: TranscendentalSolveOptions<'_>,
) -> Result<SymbolicSet, TranscendentalSolveError> {
    solve_in(
        equation,
        var,
        options.assumptions.unwrap_or(&Assumptions::new()),
        options.limits,
        SetDomain::Reals,
    )
}

fn solve_in(
    equation: &Expr,
    var: &Symbol,
    assumptions: &Assumptions,
    limits: TranscendentalLimits,
    domain: SetDomain,
) -> SolveResult {
    symrs_core::check_cancelled()?;
    let (residual, source_domains) = match equation.view() {
        ExprView::Function {
            function,
            args: [left, right],
        } if matches!(function.name(), "Eq" | "Equal") => {
            let domains = checked_domains(&[left, right], limits, domain, var)?;
            (subtract(left.clone(), right.clone()), Some(domains))
        }
        _ => (equation.clone(), None),
    };
    let residual_domains = checked_domains(&[&residual], limits, domain, var)?;
    let source_domains = source_domains.as_ref().unwrap_or(&residual_domains);
    let conditions = equation
        .domain_conditions()
        .iter()
        .chain(source_domains.iter().filter(|condition| {
            !condition_depends_on(condition, var) || !residual_domains.contains(*condition)
        }))
        .cloned()
        .collect::<BTreeSet<_>>();
    if conditions
        .iter()
        .any(|condition| condition_truth(condition) == Some(false))
    {
        return Ok(SymbolicSet::Empty);
    }
    if domain == SetDomain::Complex {
        let result = branches::solve(&residual.without_conditions(), var, domain, equation)?;
        return restrict(result, var, &conditions);
    }
    let parameter = fresh_parameter(equation, var);
    let terms = Terms::split(&residual, var)?;
    let result = if terms.dependent.is_empty() {
        constant_solution(&terms.constant)?
    } else if let Some(result) = lambert::solve(&terms, var) {
        result?
    } else if let Some(result) = solve_log_sum(&terms, var) {
        result?
    } else if let Some(result) = inverses::solve_trigonometric_combination(&terms, var, &parameter)
    {
        result?
    } else if let Some(result) = inverses::solve_exponential_equality(&terms, var) {
        result?
    } else if let Some(result) = inverses::solve_atom_polynomial(&residual, var, &parameter) {
        result?
    } else if let Some(result) = radical::solve(&residual, var, assumptions, limits) {
        result?
    } else if let Some(affine) = Affine::parse(&residual, var) {
        solve_affine(&affine)?
    } else {
        branches::solve(&residual.without_conditions(), var, domain, equation)?
    };
    restrict(result, var, &conditions)
}

fn solve_log_sum(terms: &Terms<'_>, var: &Symbol) -> Option<SolveResult> {
    let [first, second] = terms.dependent.as_slice() else {
        return None;
    };
    if first.coefficient != second.coefficient {
        return None;
    }
    let left = first.unary(Head::Log)?;
    let right = second.unary(Head::Log)?;
    let left_poly = Polynomial::in_variable(left, var)?;
    let right_poly = Polynomial::in_variable(right, var)?;
    let result = (|| {
        require_nonzero(&first.coefficient)?;
        let value = exp(exact::divide(
            negate(terms.constant.clone()),
            &first.coefficient,
        ));
        let polynomial = left_poly
            .multiply(&right_poly)
            .ok_or(TranscendentalSolveError::UnsupportedPolynomial)?
            .subtract_constant(value);
        let conditions = [left, right]
            .into_iter()
            .map(|operand| {
                DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [operand.clone()])
            })
            .collect();
        match polynomial.coefficients() {
            [] => restrict(REALS, var, &conditions),
            [constant] => restrict(constant_solution(constant)?, var, &conditions),
            _ => restrict(
                SymbolicSet::finite(real_radicals(&polynomial)?),
                var,
                &conditions,
            ),
        }
    })();
    Some(result)
}

fn solve_affine(line: &Affine) -> SolveResult {
    match sign(&line.slope) {
        Some(Ordering::Equal) => constant_solution(&line.offset),
        Some(_) => Ok(SymbolicSet::finite([line.preimage(Expr::integer(0))])),
        None => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

fn constant_solution(value: &Expr) -> SolveResult {
    match sign(value) {
        Some(Ordering::Equal) => Ok(REALS),
        Some(_) => Ok(SymbolicSet::Empty),
        None => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

fn real_radicals(polynomial: &Polynomial) -> Result<Vec<Expr>, TranscendentalSolveError> {
    let coefficients = polynomial.coefficients();
    assert!(
        coefficients.len() > 1,
        "radicals require nonconstant polynomial"
    );
    require_nonzero(coefficients.last().expect("nonconstant polynomial"))?;
    let roots =
        radical_roots(coefficients).ok_or(TranscendentalSolveError::UnsupportedPolynomial)?;
    Ok(roots
        .into_iter()
        .filter_map(|(root, _)| match exact::reality(&root) {
            Some(false) => None,
            Some(true) => Some(root),
            None => with_guards(
                root.clone(),
                [DomainCondition::predicate(REAL_VALUE_PREDICATE, [root])],
            ),
        })
        .collect())
}

fn restrict(set: SymbolicSet, var: &Symbol, conditions: &BTreeSet<DomainCondition>) -> SolveResult {
    symrs_core::check_cancelled()?;
    if conditions
        .iter()
        .all(|condition| condition_truth(condition) == Some(true))
    {
        return Ok(set);
    }
    let holder = Expr::integer(0).with_conditions(conditions.iter().cloned());
    let guard = |value: &Expr| -> Result<Option<Expr>, TranscendentalSolveError> {
        symrs_core::check_cancelled()?;
        match substitute_value(&holder, var, value) {
            Ok(substituted) => Ok(with_guards(
                value.clone(),
                substituted.domain_conditions().iter().cloned(),
            )),
            Err(ExprError::Cancelled(e)) => Err(e.into()),
            Err(
                ExprError::ZeroDenominator
                | ExprError::NegativeBaseEvenDenominator
                | ExprError::UndefinedZeroPower,
            ) => Ok(None),
        }
    };
    match set {
        SymbolicSet::Empty => Ok(SymbolicSet::Empty),
        SymbolicSet::Finite(values) => {
            let mut retained = Vec::new();
            for value in values {
                if let Some(point) = guard(&value)? {
                    retained.push(point);
                }
            }
            Ok(SymbolicSet::finite(retained))
        }
        SymbolicSet::ImageSet {
            param,
            expr,
            domain,
        } => Ok(
            guard(&expr)?.map_or(SymbolicSet::Empty, |expr| SymbolicSet::ImageSet {
                param,
                expr,
                domain,
            }),
        ),
        SymbolicSet::MultiImageSet { params, expr } => Ok(guard(&expr)?
            .map_or(SymbolicSet::Empty, |expr| {
                SymbolicSet::integer_image(params, expr)
            })),
        SymbolicSet::Domain(SetDomain::Complex) => {
            let param = fresh_parameter(&holder, var);
            Ok(
                guard(&Expr::symbol(param.name()))?.map_or(SymbolicSet::Empty, |expr| {
                    SymbolicSet::ImageSet {
                        param,
                        expr,
                        domain: SetDomain::Complex,
                    }
                }),
            )
        }
        SymbolicSet::Union(sets) => sets
            .into_iter()
            .try_fold(SymbolicSet::Empty, |union, part| {
                Ok(union.union(restrict(part, var, conditions)?))
            }),
        set => conditions.iter().try_fold(set, |set, condition| {
            symrs_core::check_cancelled()?;
            match condition_truth(condition) {
                Some(true) => return Ok(set),
                Some(false) => return Ok(SymbolicSet::Empty),
                None => {}
            }
            Ok(set.intersection(domain_of_condition(condition, var)?))
        }),
    }
}

fn domain_of_condition(condition: &DomainCondition, var: &Symbol) -> SolveResult {
    let (operand, positive) = match condition {
        DomainCondition::NonZero(operand) => (operand, false),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [operand]) => (operand, true),
            _ => return Err(TranscendentalSolveError::UndeterminedDomain),
        },
    };
    if !positive && let Some((Head::Cos, argument)) = Head::application(operand) {
        let line =
            Affine::parse(argument, var).ok_or(TranscendentalSolveError::UndeterminedDomain)?;
        require_nonzero(&line.slope)?;
        return Ok(inverses::tangent_domain(
            &line,
            &fresh_parameter(operand, var),
        ));
    }
    let affine = Affine::parse(operand, var).ok_or(TranscendentalSolveError::UndeterminedDomain)?;
    let positive_slope = match sign(&affine.slope) {
        Some(Ordering::Greater) => true,
        Some(Ordering::Less) => false,
        _ => return Err(TranscendentalSolveError::UndeterminedDomain),
    };
    let bound = affine.preimage(Expr::integer(0));
    if !positive {
        return Ok(REALS.complement(SymbolicSet::finite([bound])));
    }
    let (lower, upper) = if positive_slope {
        (Some(bound), None)
    } else {
        (None, Some(bound))
    };
    Ok(SymbolicSet::Interval {
        lower,
        upper,
        left_open: true,
        right_open: true,
    })
}

fn with_guards(value: Expr, conditions: impl IntoIterator<Item = DomainCondition>) -> Option<Expr> {
    if value
        .domain_conditions()
        .iter()
        .any(|condition| condition_truth(condition) == Some(false))
    {
        return None;
    }
    let mut unknown = Vec::new();
    for condition in conditions {
        match condition_truth(&condition) {
            Some(false) => return None,
            Some(true) => {}
            None => unknown.push(condition),
        }
    }
    Some(value.with_conditions(unknown))
}

fn substitute_value(value: &Expr, var: &Symbol, replacement: &Expr) -> Result<Expr, ExprError> {
    substitute(
        value,
        &HashMap::from([(Expr::symbol(var.name()), replacement.clone())]),
    )
}

fn checked_domains(
    inputs: &[&Expr],
    limits: TranscendentalLimits,
    domain: SetDomain,
    var: &Symbol,
) -> Result<BTreeSet<DomainCondition>, TranscendentalSolveError> {
    let mut budget = ExpressionBudget::new(limits);
    for input in inputs {
        budget.check(input, 0, true)?;
    }
    let mut stack = inputs.to_vec();
    let mut seen = HashSet::new();
    let mut conditions = BTreeSet::new();
    while let Some(node) = stack.pop() {
        symrs_core::check_cancelled()?;
        if node.shared_node_id().is_some_and(|id| !seen.insert(id)) {
            continue;
        }
        match node.view() {
            ExprView::Function { function, args } => match (function.name(), args) {
                ("E" | "Pi", []) => {}
                ("I", []) if domain == SetDomain::Complex => {}
                ("sqrt", [argument]) => {
                    if domain == SetDomain::Reals {
                        conditions.insert(DomainCondition::predicate(
                            "real.nonnegative",
                            [argument.clone()],
                        ));
                    }
                }
                (
                    "ArcSin" | "ArcCos" | "ArcTan" | "ArcSinh" | "ArcCosh" | "ArcTanh"
                    | "ProductLog" | "principal_power",
                    _,
                ) if !depends_on(node, var) => {}
                (_, [argument]) => match Head::from_name(function.name()) {
                    Some(Head::Log) if domain == SetDomain::Complex => {
                        conditions.insert(DomainCondition::NonZero(argument.clone()));
                    }
                    Some(Head::Tanh) if domain == SetDomain::Complex => {
                        conditions.insert(DomainCondition::NonZero(Expr::apply(
                            "cosh",
                            [argument.clone()],
                        )));
                    }
                    Some(Head::Log) => {
                        conditions.insert(DomainCondition::predicate(
                            REAL_POSITIVE_DOMAIN_PREDICATE,
                            [argument.clone()],
                        ));
                    }
                    Some(Head::Tan) => {
                        conditions.insert(DomainCondition::NonZero(Expr::apply(
                            "cos",
                            [argument.clone()],
                        )));
                    }
                    Some(_) => {}
                    None => return Err(TranscendentalSolveError::UnsupportedEquation),
                },
                ("Power" | "pow", [base, _]) if domain == SetDomain::Complex => {
                    conditions.insert(DomainCondition::NonZero(base.clone()));
                }
                ("Power" | "pow" | "real_power", [base, _]) if domain == SetDomain::Reals => {
                    conditions.insert(DomainCondition::predicate(
                        REAL_POSITIVE_DOMAIN_PREDICATE,
                        [base.clone()],
                    ));
                }
                _ => return Err(TranscendentalSolveError::UnsupportedEquation),
            },
            ExprView::RationalPow { base, exponent } if (exponent.denom() % 2_i32).is_zero() => {
                conditions.insert(DomainCondition::predicate(
                    "real.nonnegative",
                    [base.clone()],
                ));
            }
            _ => {}
        }
        stack.extend(node.children());
    }
    Ok(conditions)
}

struct ExpressionBudget {
    limits: TranscendentalLimits,
    nodes: WorkGuard,
    heights: HashMap<usize, Heights>,
}

#[derive(Clone, Copy)]
struct Heights {
    value: usize,
    with_guards: Option<usize>,
}

impl ExpressionBudget {
    fn new(limits: TranscendentalLimits) -> Self {
        Self {
            limits,
            nodes: WorkGuard::with_limit(Some(limits.max_nodes)),
            heights: HashMap::new(),
        }
    }

    fn check(
        &mut self,
        node: &Expr,
        depth: usize,
        visit_guards: bool,
    ) -> Result<usize, TranscendentalSolveError> {
        // Affine recognition and radical rewriting recurse over these paths.
        const MAX_DEPTH: usize = 64;
        if depth > MAX_DEPTH {
            return Err(TranscendentalSolveError::ResourceLimit);
        }
        let shared = node.shared_node_id();
        let mut heights = if let Some(cached) = shared.and_then(|id| self.heights.get(&id)) {
            symrs_core::check_cancelled()?;
            *cached
        } else {
            self.nodes
                .tick()
                .map_err(|error| error.into_error(|_| TranscendentalSolveError::ResourceLimit))?;
            let oversized = match node.view() {
                ExprView::Rational(r) => {
                    r.numer().bits().max(r.denom().bits()) > self.limits.max_rational_bits
                }
                ExprView::Pow { exponent, .. } => {
                    exponent.magnitude() > &self.limits.max_exponent.into()
                }
                ExprView::RationalPow { exponent, .. } => {
                    exponent.numer().magnitude() > &self.limits.max_exponent.into()
                        || exponent.denom().magnitude() > &self.limits.max_exponent.into()
                }
                _ => false,
            };
            if oversized {
                return Err(TranscendentalSolveError::ResourceLimit);
            }
            let mut value = 0;
            for child in node.children() {
                value = value.max(1 + self.check(child, depth + 1, false)?);
            }
            Heights {
                value,
                with_guards: None,
            }
        };
        // Root metadata includes inherited guards. A node visited first as a value
        // child may later be a guard operand or the other side of the equation.
        let mut height = heights.value;
        if visit_guards {
            if let Some(guarded) = heights.with_guards {
                height = guarded;
            } else {
                for operand in node.domain_conditions().iter().flat_map(condition_operands) {
                    height = height.max(1 + self.check(operand, depth + 1, true)?);
                }
                heights.with_guards = Some(height);
            }
        }
        if depth + height > MAX_DEPTH {
            return Err(TranscendentalSolveError::ResourceLimit);
        }
        if let Some(id) = shared {
            self.heights.insert(id, heights);
        }
        Ok(height)
    }
}

fn fresh_parameter(input: &Expr, var: &Symbol) -> Symbol {
    let used = free_symbols(input);
    (0..)
        .map(|i| Symbol::new(format!("_n{i}")))
        .find(|candidate| candidate != var && !used.contains(candidate))
        .expect("a finite expression cannot exhaust the parameter namespace")
}

fn condition_operands(condition: &DomainCondition) -> &[Expr] {
    match condition {
        DomainCondition::NonZero(operand) => std::slice::from_ref(operand),
        DomainCondition::Predicate { args, .. } => args,
    }
}

fn condition_depends_on(condition: &DomainCondition, var: &Symbol) -> bool {
    condition_operands(condition)
        .iter()
        .any(|operand| operand.contains_symbol(var))
}

fn depends_on(value: &Expr, var: &Symbol) -> bool {
    // Source guards are handled separately by restrict, not by coefficient splitting.
    value.without_conditions().contains_symbol(var)
}

fn require_nonzero(value: &Expr) -> Result<(), TranscendentalSolveError> {
    match sign(value) {
        Some(Ordering::Less | Ordering::Greater) => Ok(()),
        _ => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

fn general_power(value: &Expr) -> Option<(&Expr, &Expr)> {
    let ExprView::Function {
        function,
        args: [base, exponent],
    } = value.view()
    else {
        return None;
    };
    matches!(function.name(), "Power" | "pow" | "real_power").then_some((base, exponent))
}

type SolveResult = Result<SymbolicSet, TranscendentalSolveError>;
const REALS: SymbolicSet = SymbolicSet::Domain(SetDomain::Reals);

pub use crate::math::primitives::domain_predicates::REAL_VALUE_PREDICATE;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Head {
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
}

impl Head {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "exp" | "Exp" => Self::Exp,
            "log" | "Log" | "ln" | "Ln" => Self::Log,
            "sin" | "Sin" => Self::Sin,
            "cos" | "Cos" => Self::Cos,
            "tan" | "Tan" => Self::Tan,
            "sinh" | "Sinh" => Self::Sinh,
            "cosh" | "Cosh" => Self::Cosh,
            "tanh" | "Tanh" => Self::Tanh,
            _ => return None,
        })
    }

    fn application(value: &Expr) -> Option<(Self, &Expr)> {
        let ExprView::Function {
            function,
            args: [arg],
        } = value.view()
        else {
            return None;
        };
        Some((Self::from_name(function.name())?, arg))
    }
}

struct Terms<'a> {
    constant: Expr,
    dependent: Vec<Term<'a>>,
}

struct Term<'a> {
    coefficient: Expr,
    factors: Vec<&'a Expr>,
}

impl<'a> Terms<'a> {
    fn split(residual: &'a Expr, variable: &Symbol) -> Result<Self, TranscendentalSolveError> {
        let terms = match residual.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(residual),
        };
        let mut constants = Vec::new();
        let mut dependent = Vec::new();
        let mut dependencies = HashMap::new();
        let mut dependent_factor = |node: &&Expr| match node.shared_node_id() {
            Some(id) => *dependencies
                .entry(id)
                .or_insert_with(|| depends_on(node, variable)),
            None => depends_on(node, variable),
        };
        for term in terms {
            symrs_core::check_cancelled()?;
            let factors = match term.view() {
                ExprView::Mul(factors) => factors,
                _ => std::slice::from_ref(term),
            };
            let (factors, coefficients): (Vec<_>, Vec<_>) =
                factors.iter().partition(&mut dependent_factor);
            let coefficient = Expr::mul(coefficients.into_iter().cloned());
            if factors.is_empty() {
                constants.push(coefficient);
            } else {
                dependent.push(Term {
                    coefficient,
                    factors,
                });
            }
        }
        Ok(Self {
            constant: Expr::add(constants),
            dependent,
        })
    }
}

impl<'a> Term<'a> {
    fn unary(&self, head: Head) -> Option<&'a Expr> {
        let [factor] = self.factors.as_slice() else {
            return None;
        };
        let (actual, argument) = Head::application(factor)?;
        (head == actual).then_some(argument)
    }

    fn exponential_exponent(
        &self,
        var: &Symbol,
    ) -> Option<Result<Polynomial, TranscendentalSolveError>> {
        let [factor] = self.factors.as_slice() else {
            return None;
        };
        if let Some((Head::Exp, argument)) = Head::application(factor) {
            return Some(Ok(Polynomial::in_variable(argument, var)?));
        }
        let (base, exponent) = general_power(factor)?;
        if depends_on(base, var) {
            return None;
        }
        let polynomial = Polynomial::in_variable(exponent, var)?;
        Some(match sign(base) {
            Some(Ordering::Greater) => Ok(polynomial.scaled(exact::log(base.clone()))),
            Some(_) => Err(TranscendentalSolveError::UnsupportedEquation),
            None => Err(TranscendentalSolveError::UndeterminedDomain),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_traits::ToPrimitive;
    use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, Symbol};

    use crate::math::{eval_product_log_f64, real_power};

    use super::{
        SetDomain, SymbolicSet, Terms, TranscendentalLimits, TranscendentalSolveError,
        TranscendentalSolveOptions, depends_on, solve_transcendental, solve_transcendental_with,
    };

    #[test]
    fn public_solver_accepts_shared_offsets_and_cancellation_across_equation_sides() {
        let y = Symbol::new("y");
        let mut offset = Expr::symbol("x");
        for depth in 1..=30 {
            offset = call("sin", offset.clone()) + call("cos", offset);
            if matches!(depth, 15 | 20 | 30) {
                let common = call("sin", offset.clone());
                let left = &common + call("exp", Expr::symbol("y")) - Expr::integer(1);
                let source = equation(left, common);
                assert_eq!(
                    solve_transcendental(&source, &y).unwrap(),
                    SymbolicSet::finite([Expr::integer(0)])
                );
                let shifted = call("exp", Expr::symbol("y") + &offset) - Expr::integer(1);
                let result = solve_transcendental(&shifted, &y).unwrap();
                assert!(result == SymbolicSet::finite([super::negate(offset.clone())]));
            }
        }
    }

    #[test]
    fn shared_dependent_factors_retain_their_multiplicities_in_an_atom_polynomial() {
        let y = Symbol::new("y");
        let x = Expr::symbol("x");
        let complement = Expr::integer(1) - &x;
        let mut p = call("exp", Expr::symbol("y")) + Expr::integer(1);
        for depth in 1..=28 {
            // x*p + (1-x)*p is still p. Both factors must contribute to the slope.
            p = &x * &p + &complement * &p;
            if matches!(depth, 8 | 16 | 28) {
                let source = equation(p.clone(), Expr::integer(2));
                let result = solve_transcendental(&source, &y).unwrap();
                assert!(result == SymbolicSet::finite([Expr::integer(0)]));
            }
        }
    }

    #[test]
    fn dag_preflight_checks_longer_paths_guard_operands_and_distinct_nodes() {
        let y = Symbol::new("y");
        let wrap = |arg, count| (0..count).fold(arg, |node, _| call("sin", node));
        let shared = wrap(Expr::symbol("x"), 32);
        let deeper = wrap(shared.clone(), 33);
        let too_deep = equation(shared, deeper);
        let oversized = Expr::pow(Expr::symbol("x"), 257).unwrap() + 1;
        let guarded = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(oversized));
        let too_wide = Expr::add((0..4096).map(|i| Expr::symbol(format!("x{i}"))));
        for input in [too_deep, guarded, too_wide] {
            assert_eq!(
                solve_transcendental_with(
                    &input,
                    &y,
                    TranscendentalSolveOptions::new().with_limits(
                        TranscendentalLimits::default()
                            .with_max_nodes(4096)
                            .with_max_exponent(256)
                    )
                ),
                Err(TranscendentalSolveError::ResourceLimit)
            );
        }
    }

    #[test]
    fn wide_equations_respect_the_requested_budget_and_cancellation() {
        const OPEN: TranscendentalLimits = TranscendentalLimits::unbounded();
        let y = Symbol::new("y");
        let common = Expr::add((0..4097).map(|i| Expr::symbol(format!("a{i}"))));
        let common = call("sin", common);
        let source = equation(&common + Expr::symbol("y"), common);
        for limits in [TranscendentalLimits::default(), OPEN] {
            assert_eq!(
                solve_transcendental_with(
                    &source,
                    &y,
                    TranscendentalSolveOptions::new().with_limits(limits)
                )
                .unwrap(),
                SymbolicSet::finite([Expr::integer(0)])
            );
        }
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                solve_transcendental_with(
                    &source,
                    &y,
                    TranscendentalSolveOptions::new().with_limits(OPEN)
                ),
                Err(TranscendentalSolveError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn shared_trigonometric_coefficients_stay_constant_in_the_other_variable() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let mut coefficient = Expr::symbol("x");
        for depth in 1..=40 {
            coefficient = call("sin", coefficient.clone()) + call("cos", coefficient);
            if matches!(depth, 10 | 20 | 40) {
                assert!(depends_on(&coefficient, &x));
                assert!(!depends_on(&coefficient, &y));
                let residual = &coefficient * call("exp", Expr::symbol("y"));
                let terms = Terms::split(&residual, &y).unwrap();
                assert_eq!(terms.dependent.len(), 1);
                assert_eq!(terms.dependent[0].coefficient, coefficient);
                assert_eq!(terms.dependent[0].factors.len(), 1);
            }
        }
    }

    #[test]
    fn guard_symbols_restrict_solutions_without_changing_value_dependence() {
        let x = Symbol::new("x");
        let guard = DomainCondition::NonZero(Expr::symbol("x"));
        let constant = Expr::integer(0).with_domain_condition(guard);
        assert!(constant.contains_symbol(&x));
        assert!(!depends_on(&constant, &x));
        assert!(!depends_on(&call("sin", constant.clone()), &x));
        let solution = solve_transcendental(&constant, &x).unwrap();
        assert_eq!(solution.contains(&Expr::integer(0)), Some(false));
        assert_eq!(solution.contains(&Expr::integer(1)), Some(true));
    }

    #[test]
    fn lambert_real_branches_and_branch_point() {
        let x = Expr::symbol("x");
        let exponential_product = Expr::mul([x.clone(), call("exp", x.clone())]);
        let two = equation(exponential_product.clone(), rational(-1, 4));
        assert_roots(&two, 2, |x| x * x.exp() + 0.25);
        let impossible = equation(exponential_product.clone(), rational(-2, 5));
        assert_eq!(solve(&impossible), SymbolicSet::Empty);
        let branch_point = Expr::mul([Expr::integer(-1), call("exp", Expr::integer(-1))]);
        assert_eq!(
            solve(&equation(exponential_product, branch_point)),
            SymbolicSet::finite([Expr::integer(-1)])
        );

        let mixed = equation(
            Expr::add([
                call("exp", x.clone()),
                Expr::mul([Expr::integer(-3), x.clone()]),
            ]),
            Expr::integer(0),
        );
        assert_roots(&mixed, 2, |x| x.exp() - 3.0 * x);
        let shifted = equation(
            Expr::add([
                call("ln", Expr::add([x.clone(), Expr::integer(2)])),
                Expr::mul([Expr::integer(-1), x.clone()]),
            ]),
            Expr::integer(2),
        );
        assert_roots(&shifted, 0, |_| unreachable!());
        let shifted = equation(
            Expr::add([
                call("ln", Expr::add([x.clone(), Expr::integer(2)])),
                Expr::mul([Expr::integer(-1), x.clone()]),
            ]),
            Expr::integer(0),
        );
        assert_roots(&shifted, 2, |x| (x + 2.0).ln() - x);
        let logarithm_product = equation(
            Expr::mul([x.clone(), call("log", x.clone())]),
            rational(-1, 4),
        );
        assert_roots(&logarithm_product, 2, |x| x * x.ln() + 0.25);
        let power = Expr::apply("Power", [x.clone(), x]);
        assert_roots(&equation(power.clone(), rational(3, 4)), 2, |x| {
            x.powf(x) - 0.75
        });
        assert_eq!(solve(&equation(power, rational(1, 2))), SymbolicSet::Empty);
    }

    #[test]
    fn quadratic_exponential_keeps_both_signs_and_real_lambert_branches() {
        let x = Expr::symbol("x");
        let a = call("log", Expr::integer(2));
        let problem = equation(real_power(Expr::integer(2), x.clone()), power(x.clone(), 2));
        let exponential_product = Expr::mul([
            x.clone(),
            call("exp", Expr::mul([rational(-1, 2), a, x.clone()])),
        ]);
        let negative = solve(&equation(exponential_product.clone(), Expr::integer(-1)));
        let positive = solve(&equation(exponential_product, Expr::integer(1)));
        assert_eq!(solve(&problem), negative.union(positive));
        assert_roots(&problem, 3, |x| 2.0_f64.powf(x) - x * x);

        let no_positive = equation(
            call("exp", Expr::mul([Expr::integer(2), x.clone()])),
            power(x.clone(), 2),
        );
        assert_roots(&no_positive, 1, |x| (2.0 * x).exp() - x * x);
        let same_sign = Expr::add([call("exp", x.clone()), power(x.clone(), 2)]);
        assert_eq!(solve(&same_sign), SymbolicSet::Empty);

        let unknown_sign = equation(
            call("exp", x.clone()),
            Expr::mul([Expr::symbol("a"), power(x.clone(), 2)]),
        );
        assert_eq!(
            solve_transcendental(&unknown_sign, &Symbol::new("x")),
            Err(TranscendentalSolveError::UndeterminedDomain),
        );
        assert_eq!(
            solve(&equation(
                real_power(Expr::integer(1), x.clone()),
                power(x, 2)
            )),
            SymbolicSet::finite([Expr::integer(-1), Expr::integer(1)]),
        );
    }

    #[test]
    fn affine_square_merges_the_lambert_branch_point_and_retains_source_guards() {
        let x = Expr::symbol("x");
        let exponent = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(-6)]);
        let line = Expr::add([Expr::integer(2), Expr::mul([Expr::integer(-1), x.clone()])]);
        let problem = equation(call("exp", exponent), power(line, 2));
        assert_roots(&problem, 2, |x| (2.0 * x - 6.0).exp() - (2.0 - x).powi(2));
        let branch_point = Expr::integer(3);
        assert_eq!(solve(&problem).contains(&branch_point), Some(true));
        let guarded = problem
            .with_domain_condition(DomainCondition::NonZero(Expr::add([x, Expr::integer(-3)])));
        let SymbolicSet::Finite(roots) = solve(&guarded) else {
            panic!("expected one remaining root");
        };
        assert_eq!(roots.len(), 1);
    }

    #[test]
    fn a_negative_trigonometric_target_has_no_real_exponential_preimage() {
        let exponential = call("exp", Expr::symbol("x"));
        let target = call("sin", Expr::integer(4));
        assert_eq!(solve(&equation(exponential, target)), SymbolicSet::Empty);
    }

    #[test]
    fn exponential_and_logarithm_substitutions_keep_only_real_domain() {
        let x = Expr::symbol("x");
        let exponential = Expr::add([
            call("exp", Expr::mul([Expr::integer(2), x.clone()])),
            Expr::mul([Expr::integer(-5), call("exp", x.clone())]),
            Expr::integer(6),
        ]);
        assert_roots(&exponential, 2, |x| (2.0 * x).exp() - 5.0 * x.exp() + 6.0);
        let no_real = Expr::add([power(call("exp", x.clone()), 2), Expr::integer(2)]);
        assert_eq!(solve(&no_real), SymbolicSet::Empty);
        let no_positive = Expr::add([power(call("exp", x.clone()), 2), call("exp", x.clone())]);
        assert_eq!(solve(&no_positive), SymbolicSet::Empty);
        let logarithm = power(call("log", Expr::add([Expr::integer(2), x.clone()])), 2);
        assert_roots(&equation(logarithm, Expr::integer(4)), 2, |x| {
            (x + 2.0).ln().powi(2) - 4.0
        });
        let log_sum = Expr::add([
            call("ln", x.clone()),
            call("ln", Expr::add([x.clone(), Expr::integer(1)])),
        ]);
        assert_roots(&log_sum, 1, |x| x.ln() + (x + 1.0).ln());
        assert_roots(&equation(log_sum, Expr::integer(1)), 1, |x| {
            x.ln() + (x + 1.0).ln() - 1.0
        });
        let exponential_equality = equation(
            Expr::apply(
                "Power",
                [Expr::integer(2), Expr::add([x.clone(), Expr::integer(1)])],
            ),
            Expr::apply("Power", [Expr::integer(3), x]),
        );
        assert_roots(&exponential_equality, 1, |x| {
            2.0_f64.powf(x + 1.0) - 3.0_f64.powf(x)
        });
    }

    #[test]
    fn positive_base_powers_support_quartic_exponents() {
        let x = Expr::symbol("x");
        let exponent = Expr::mul([Expr::integer(4), power(x.clone(), 2)]);
        let equation = equation(
            Expr::apply("Power", [Expr::integer(2), power(x, 4)]),
            Expr::apply("Power", [Expr::integer(2), exponent]),
        );
        assert_roots(&equation, 3, |x| {
            2.0_f64.powf(x.powi(4)) - 2.0_f64.powf(4.0 * x.powi(2))
        });
    }

    #[test]
    fn integer_images_cover_linear_phase_and_polynomial_families() {
        let x = Expr::symbol("x");
        let line = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(1)]);
        let sine = equation(call("sin", line.clone()), rational(1, 2));
        assert_images(&sine, 2, |x| (2.0 * x + 1.0).sin() - 0.5);
        let cosine = equation(call("cos", line.clone()), Expr::integer(-1));
        assert_images(&cosine, 1, |x| (2.0 * x + 1.0).cos() + 1.0);
        let tangent = equation(call("tan", line), Expr::integer(2));
        assert_images(&tangent, 1, |x| (2.0 * x + 1.0).tan() - 2.0);
        let phase = equation(
            Expr::add([call("sin", x.clone()), call("cos", x.clone())]),
            Expr::integer(1),
        );
        assert_images(&phase, 2, |x| x.sin() + x.cos() - 1.0);
        let trig_polynomial = equation(power(call("sin", x.clone()), 2), rational(1, 4));
        assert_images(&trig_polynomial, 4, |x| x.sin().powi(2) - 0.25);
        assert_eq!(
            solve(&equation(call("cos", x), Expr::integer(2))),
            SymbolicSet::Empty
        );
    }

    #[test]
    fn double_angle_keeps_the_cosine_zero_family_and_both_sine_families() {
        let x = Expr::symbol("x");
        let double = call("sin", Expr::mul([Expr::integer(2), x.clone()]));
        let problem = equation(double.clone(), call("cos", x.clone()));
        let cosine_zero = solve(&call("cos", x.clone()));
        let sine_half = solve(&equation(call("sin", x.clone()), rational(1, 2)));
        assert_eq!(solve(&problem), cosine_zero.union(sine_half));
        assert_images(&problem, 3, |x| (2.0 * x).sin() - x.cos());

        let symbolic = equation(
            double.clone(),
            Expr::mul([Expr::symbol("a"), call("cos", x.clone())]),
        );
        let SymbolicSet::Union(images) = solve(&symbolic) else {
            panic!("expected one unconditional cosine image and two guarded sine images");
        };
        assert_eq!(images.len(), 3);
        let guarded_count = images
            .iter()
            .filter(|image| {
                matches!(image, SymbolicSet::ImageSet { expr, .. } if !expr.domain_conditions().is_empty())
            })
            .count();
        assert_eq!(guarded_count, 2);

        let line = Expr::add([Expr::integer(2), Expr::mul([Expr::integer(-3), x.clone()])]);
        let double_line = Expr::add([Expr::integer(4), Expr::mul([Expr::integer(-6), x.clone()])]);
        let only_cosine_zero = equation(
            call("sin", double_line),
            Expr::mul([Expr::integer(3), call("cos", line.clone())]),
        );
        assert_eq!(solve(&only_cosine_zero), solve(&call("cos", line)));

        let offset_mismatch = equation(
            double.clone(),
            call("cos", Expr::add([x.clone(), Expr::integer(1)])),
        );
        let nonzero_constant = equation(Expr::add([double, call("cos", x)]), Expr::integer(1));
        for unsupported in [offset_mismatch, nonzero_constant] {
            assert_eq!(
                solve_transcendental(&unsupported, &Symbol::new("x")),
                Err(TranscendentalSolveError::UnsupportedEquation),
            );
        }
    }

    #[test]
    fn hyperbolic_ranges_and_inversion() {
        let x = Expr::symbol("x");
        assert_roots(
            &equation(call("sinh", x.clone()), Expr::integer(-2)),
            1,
            |x| x.sinh() + 2.0,
        );
        assert_roots(
            &equation(call("cosh", x.clone()), Expr::integer(2)),
            2,
            |x| x.cosh() - 2.0,
        );
        assert_roots(&equation(call("tanh", x.clone()), rational(1, 2)), 1, |x| {
            x.tanh() - 0.5
        });
        assert_eq!(
            solve(&equation(call("cosh", x.clone()), Expr::integer(0))),
            SymbolicSet::Empty
        );
        assert_eq!(
            solve(&equation(call("tanh", x), Expr::integer(1))),
            SymbolicSet::Empty
        );
    }

    #[test]
    fn domain_guards_survive_equation_cancellation() {
        let x = Expr::symbol("x");
        let zero = Expr::integer(0);
        let positive_domain = solve(&equation(call("ln", x.clone()), call("ln", x.clone())));
        assert_eq!(positive_domain.contains(&zero), Some(false));
        assert_eq!(positive_domain.contains(&Expr::integer(1)), Some(true));
        let tangent = call("tan", x.clone());
        let tangent_domain = solve(&equation(tangent.clone(), tangent));
        assert_eq!(tangent_domain.contains(&zero), Some(true));
        let pole = Expr::mul([rational(1, 2), Expr::exact_constant(ExactConstant::Pi)]);
        assert_eq!(tangent_domain.contains(&pole), Some(false));
        let forbidden = x
            .clone()
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert_eq!(solve(&forbidden), SymbolicSet::Empty);
        assert_eq!(
            solve(&equation(
                Expr::add([call("ln", x.clone()), x.clone()]),
                call("ln", x)
            )),
            SymbolicSet::Empty
        );
        assert_eq!(
            solve_transcendental(&Expr::apply("unknown", [zero]), &Symbol::new("x")),
            Err(TranscendentalSolveError::UnsupportedEquation)
        );
    }

    #[test]
    fn set_operations_decide_exact_rational_and_integer_membership() {
        let x = Expr::symbol("x");
        let n = Symbol::new("n");
        let image = SymbolicSet::ImageSet {
            param: n,
            expr: Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(2), Expr::symbol("n")]),
            ]),
            domain: SetDomain::Integers,
        };
        assert_eq!(image.contains(&Expr::integer(3)), Some(true));
        assert_eq!(image.contains(&Expr::integer(2)), Some(false));
        assert_eq!(image.contains(&x), None);
        let interval = SymbolicSet::Interval {
            lower: Some(Expr::integer(1)),
            upper: Some(Expr::integer(3)),
            left_open: false,
            right_open: true,
        };
        let points = SymbolicSet::finite([Expr::integer(0), Expr::integer(2), Expr::integer(3)]);
        assert_eq!(
            interval.clone().intersection(points.clone()),
            SymbolicSet::finite([Expr::integer(2)])
        );
        assert_eq!(
            interval
                .clone()
                .union(points.clone())
                .contains(&Expr::integer(3)),
            Some(true)
        );
        assert_eq!(
            interval.complement(points).contains(&Expr::integer(2)),
            Some(false)
        );
        assert_eq!(
            solve(&call("sin", x)).contains(&Expr::exact_constant(ExactConstant::Pi)),
            Some(true)
        );
    }

    fn solve(expr: &Expr) -> SymbolicSet {
        solve_transcendental(expr, &Symbol::new("x"))
            .unwrap_or_else(|error| panic!("{expr}: {error}"))
    }

    fn assert_roots(equation: &Expr, expected_count: usize, residual: impl Fn(f64) -> f64) {
        let solution = solve(equation);
        if expected_count == 0 {
            assert_eq!(solution, SymbolicSet::Empty);
            return;
        }
        let SymbolicSet::Finite(roots) = solution else {
            panic!("expected finite set: {solution:?}");
        };
        assert_eq!(roots.len(), expected_count, "{equation}");
        for root in roots {
            let value = eval(&root, &BTreeMap::new());
            assert!(
                residual(value).abs() < 1e-10,
                "{equation}: {root} evaluated to {value}"
            );
        }
    }

    fn assert_images(equation: &Expr, expected_count: usize, residual: impl Fn(f64) -> f64) {
        let solution = solve(equation);
        let images = if let SymbolicSet::Union(images) = solution {
            images
        } else {
            vec![solution]
        };
        assert_eq!(images.len(), expected_count, "{equation}");
        for image in images {
            let SymbolicSet::ImageSet {
                param,
                expr,
                domain: SetDomain::Integers,
            } = image
            else {
                panic!("expected integer image: {image:?}");
            };
            for n in -2..=2 {
                let value = eval(&expr, &BTreeMap::from([(param.clone(), f64::from(n))]));
                assert!(
                    residual(value).abs() < 1e-10,
                    "{equation}: {expr} evaluated to {value}"
                );
            }
        }
    }

    fn call(name: &str, arg: Expr) -> Expr {
        Expr::apply(name, [arg])
    }
    fn equation(left: Expr, right: Expr) -> Expr {
        Expr::apply("Eq", [left, right])
    }
    fn power(base: Expr, exponent: u32) -> Expr {
        Expr::pow(base, exponent).unwrap()
    }
    fn rational(numerator: i32, denominator: i32) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn eval(expr: &Expr, values: &BTreeMap<Symbol, f64>) -> f64 {
        let evaluate = |expr| eval(expr, values);
        match expr.view() {
            ExprView::Rational(r) => r.to_f64().unwrap(),
            ExprView::Symbol(s) => values[s],
            ExprView::Add(terms) => terms.iter().map(evaluate).sum(),
            ExprView::Mul(factors) => factors.iter().map(evaluate).product(),
            ExprView::Pow { base, exponent } => evaluate(base).powi(exponent.to_i32().unwrap()),
            ExprView::RationalPow { base, exponent } => {
                evaluate(base).powf(exponent.to_f64().unwrap())
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Pi", []) => std::f64::consts::PI,
                ("exp", [x]) => evaluate(x).exp(),
                ("log", [x]) => evaluate(x).ln(),
                ("ArcSin", [x]) => evaluate(x).asin(),
                ("ArcCos", [x]) => evaluate(x).acos(),
                ("ArcTan", [x]) => evaluate(x).atan(),
                ("atan2", [y, x]) => evaluate(y).atan2(evaluate(x)),
                ("ArcSinh", [x]) => evaluate(x).asinh(),
                ("ArcCosh", [x]) => evaluate(x).acosh(),
                ("principal_power", [base, exponent]) => evaluate(base).powf(evaluate(exponent)),
                ("ProductLog", [x]) => eval_product_log_f64(evaluate(x)).unwrap(),
                ("ProductLog", [_branch, x]) => {
                    let target = evaluate(x);
                    let (mut lo, mut hi) = (-1024.0_f64, -1.0_f64);
                    for _ in 0..96 {
                        let mid = f64::midpoint(lo, hi);
                        if mid * mid.exp() > target {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    f64::midpoint(lo, hi)
                }
                _ => panic!("unrecognized result: {expr}"),
            },
        }
    }

    #[test]
    fn solves_parametric_and_concrete_radical_equations_with_domain_filtering() {
        let x = Expr::symbol("x");
        let d = Expr::symbol("D");
        let lam = Expr::symbol("lam");
        let alpha = Expr::symbol("alpha");
        let s = Expr::symbol("s");
        let x_sym = Symbol::new("x");

        // Parametric: (lam/alpha) * x / sqrt(1 - x^2 / D^2) = s
        let inner = Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(x.clone(), 2).unwrap(),
                Expr::pow(d.clone(), -2).unwrap(),
            ]),
        ]);
        let lhs = Expr::mul([
            lam.clone(),
            Expr::pow(alpha.clone(), -1).unwrap(),
            x.clone(),
            Expr::pow_rational(inner, num_rational::BigRational::new((-1).into(), 2.into()))
                .unwrap(),
        ]);
        let eq = Expr::apply("Eq", [lhs, s.clone()]);
        let SymbolicSet::Finite(roots) = solve_transcendental(&eq, &x_sym).unwrap() else {
            panic!("expected finite parametric roots");
        };
        assert_eq!(roots.len(), 2);

        // With positive parameter assumptions, only the positive root survives.
        let mut positive_params = crate::math::Assumptions::new();
        for sym in [&d, &lam, &alpha, &s] {
            positive_params
                .assume(crate::math::Predicate::positive(sym.clone()), true)
                .unwrap();
        }
        let SymbolicSet::Finite(pos_roots) = solve_transcendental_with(
            &eq,
            &x_sym,
            TranscendentalSolveOptions::new().with_assumptions(&positive_params),
        )
        .unwrap() else {
            panic!("expected single positive root under positive assumptions");
        };
        assert_eq!(pos_roots.len(), 1, "pos_roots = {pos_roots:?}");

        // Concrete radical equations: valid vs extraneous roots.
        let sqrt_x_plus_1 = Expr::pow_rational(
            Expr::add([x.clone(), Expr::integer(1)]),
            num_rational::BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        assert_eq!(
            solve_transcendental(
                &Expr::add([sqrt_x_plus_1.clone(), Expr::integer(-2)]),
                &x_sym
            )
            .unwrap(),
            SymbolicSet::finite([Expr::integer(3)]),
        );
        assert_eq!(
            solve_transcendental(&Expr::add([sqrt_x_plus_1, Expr::integer(1)]), &x_sym).unwrap(),
            SymbolicSet::Empty,
        );

        // Two square roots: sqrt(x) + sqrt(x + 3) = 3 -> x = 1; = 1 -> empty.
        let half = num_rational::BigRational::new(1.into(), 2.into());
        let sum_roots = Expr::add([
            Expr::pow_rational(x.clone(), half.clone()).unwrap(),
            Expr::pow_rational(Expr::add([x, Expr::integer(3)]), half).unwrap(),
        ]);
        assert_eq!(
            solve_transcendental(&Expr::add([sum_roots.clone(), Expr::integer(-3)]), &x_sym)
                .unwrap(),
            SymbolicSet::finite([Expr::integer(1)]),
        );
        assert_eq!(
            solve_transcendental(&Expr::add([sum_roots, Expr::integer(-1)]), &x_sym).unwrap(),
            SymbolicSet::Empty,
        );
    }

    #[test]
    fn solves_nested_reciprocal_sqrt_form_directly() {
        let x = Expr::symbol("x");
        let d = Expr::symbol("D");
        let lam = Expr::symbol("lam");
        let alpha = Expr::symbol("alpha");
        let s = Expr::symbol("s");
        let inner = Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(x.clone(), 2).unwrap(),
                Expr::pow(Expr::pow(d, 2).unwrap(), -1).unwrap(),
            ]),
        ]);
        let sqrt_inner =
            Expr::pow_rational(inner, num_rational::BigRational::new(1.into(), 2.into())).unwrap();
        let lhs = Expr::mul([
            lam,
            Expr::pow(alpha, -1).unwrap(),
            x,
            Expr::pow(sqrt_inner, -1).unwrap(),
        ]);
        let residual = Expr::add([lhs, Expr::mul([Expr::integer(-1), s])]);
        let res = solve_transcendental(&residual, &Symbol::new("x"));
        assert!(res.is_ok(), "failed on nested reciprocal sqrt: {res:?}");
    }
}
