//! Exact Euclidean parametric integration and graph periods.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::{Expr, ExprError, ExprView, Symbol, substitute};

use crate::graph::{ExternalLeg, FeynmanGraph, SymanzikPolynomials};

use super::algebra::HyperlogWord;
use super::boundary::{Boundary, Endpoint};
pub use super::convergence::HyperlogLimits;
use super::convergence::PositiveSectorCertificate;
use super::fibration::{
    FibrationTerm, change_fibration_basis_with_alphabet, change_unit_endpoint_sum_basis,
};
use super::fubini::{LinearOrder, LinearReducibilityOptions};
use super::rational::{
    Kernel, decompose, integer, integrate_positive_quadratic_reciprocal, log_factors,
};

pub use super::rational::RationalKernelError;

mod chart;
mod contract;
mod residue;
pub mod tropical;

pub use contract::{
    GraphPeriodOptions, IntegrationError, IntegrationSettings, ParametricIntegrateOptions,
};

/// Integrates a rational-function linear combination of hyperlogarithms over `[0, ∞)`.
///
/// Use `G(a1, ..., aw, x)` for a word at the current variable `x`, and `Log` for
/// logs of positive rational functions with linear factors. The rational
/// coefficient denominators must split linearly over the remaining parameters.
/// This uses rational-function algebra, so removable point singularities are
/// canceled and expression-level domain predicates are not carried through.
/// Symbolic parameters are treated generically; callers must stay on the
/// Euclidean branch (off-path letters and poles, with nonzero leading factors).
pub fn integrate_zero_to_infinity(
    integrand: &Expr,
    variable: &Symbol,
) -> Result<Expr, IntegrationError> {
    integrate_zero_to_infinity_with(integrand, variable, &IntegrationSettings::default())
}

/// Like [`integrate_zero_to_infinity`], with configurable integration limits.
pub fn integrate_zero_to_infinity_with(
    integrand: &Expr,
    variable: &Symbol,
    settings: &IntegrationSettings,
) -> Result<Expr, IntegrationError> {
    let stage = Stage::bare(variable, settings.max_weight);
    Ok(classicalize(&integrate_stage(
        integrand,
        stage,
        settings.rationalize,
        settings.into(),
    )?))
}

/// Sets the last variable to one and integrates the preceding variables, in order.
///
/// Cheng–Wu projection is a projective gauge choice when the original integrand
/// is homogeneous of degree minus the number of variables. This function performs
/// the substitution but does not check homogeneity. Each stage uses moving-letter
/// fibration on the Euclidean branch; symbolic parameters are treated generically.
pub fn integrate_parametric(
    integrand: &Expr,
    variables: &[Symbol],
) -> Result<Expr, IntegrationError> {
    integrate_parametric_with(integrand, variables, &ParametricIntegrateOptions::default())
}

/// Like [`integrate_parametric`], with configurable integration settings and optional order search.
pub fn integrate_parametric_with(
    integrand: &Expr,
    variables: &[Symbol],
    options: &ParametricIntegrateOptions,
) -> Result<Expr, IntegrationError> {
    let (projected, variables) = project(integrand, variables)?;
    let settings = &options.settings;
    if let Some(search) = &options.search {
        return integrate_auto_projected(projected, variables, settings, search);
    }
    let stages = variables
        .iter()
        .map(|variable| Stage::bare(variable, settings.max_weight));
    integrate_ordered(projected, stages, settings.rationalize, settings.into())
}

/// Integrates a scalar graph with unit propagator powers and measure
/// `d^Dk/π^(D/2)` per loop. Multi-leg cut invariants are kept symbolic.
///
/// For `n` edges and `l` loops, integrates `Γ(a) U^(a−D/2)/F^a`, where
/// `a = n−l D/2 > 0`. If `a = 0`, returns the projective logarithmic residue
/// `∫ Ω/U^(D/2)` instead of the divergent overall Schwinger scale integral.
/// Graph integration tries the last edge as the Cheng–Wu gauge, then the
/// other edges if the polynomial alphabet obstructs that chart. Search limits
/// apply separately to each chart. A one-dimensional reciprocal quadratic
/// can also be integrated when its denominator is certified positive on the contour.
/// Absolute convergence, when needed, is proved independently by positive
/// sector bounds rather than by assuming unresolved endpoint identities.
/// In D=4, certified wheel and zig-zag residues use their all-loop zeta formulas.
pub fn integrate_graph_period(graph: &FeynmanGraph) -> Result<Expr, IntegrationError> {
    integrate_graph_period_with(graph, &GraphPeriodOptions::default())
}

/// Like [`integrate_graph_period`], with explicit graph controls and optional cut kinematics.
pub fn integrate_graph_period_with(
    graph: &FeynmanGraph,
    options: &GraphPeriodOptions<impl Fn(&[&ExternalLeg]) -> Expr>,
) -> Result<Expr, IntegrationError> {
    symrs_core::check_cancelled()?;
    let symanzik = graph.symanzik(&options.kinematics)?;
    if let Some(period) = residue::family_period(graph, &symanzik, options)? {
        return Ok(period);
    }
    integrate_projective_graph_period_with(graph, &symanzik, options)
}

/// Integrates a Euclidean graph period directly from precomputed Symanzik polynomials.
pub fn integrate_projective_graph_period(
    graph: &FeynmanGraph,
    symanzik: &SymanzikPolynomials,
) -> Result<Expr, IntegrationError> {
    integrate_projective_graph_period_with(graph, symanzik, &GraphPeriodOptions::default())
}

/// Like [`integrate_projective_graph_period`], with explicit integration and search controls.
/// The supplied polynomials already encode the kinematics, so the cut callback is not used.
pub fn integrate_projective_graph_period_with<K>(
    graph: &FeynmanGraph,
    symanzik: &SymanzikPolynomials,
    options: &GraphPeriodOptions<K>,
) -> Result<Expr, IntegrationError> {
    let dimension = options.dimension;
    let settings = &options.integration;
    let search = &options.linear_reducibility;
    let limits = options.limits;
    symrs_core::check_cancelled()?;
    if dimension == 0 || !dimension.is_multiple_of(2) {
        return Err(IntegrationError::UnsupportedGraphDimension);
    }
    if symanzik.parameters().len() != graph.internal_edge_count() {
        return Err(IntegrationError::InvalidProjection);
    }
    let half_dimension = (dimension / 2) as usize;
    let scale_power = graph
        .loop_number()
        .checked_mul(half_dimension)
        .and_then(|power| graph.internal_edge_count().checked_sub(power))
        .ok_or(IntegrationError::UnsupportedGraphDimension)?;
    let scale = BigInt::from(scale_power);
    let exponents = [&scale - BigInt::from(half_dimension), -scale];
    let (report, components) = symanzik.reduce_hyperlog_charts(Some(&exponents), search)?;
    let variables = match &report.order {
        LinearOrder::Reducible { .. } => Vec::new(),
        LinearOrder::Obstructed {
            best_prefix,
            remaining_variables,
            ..
        } => best_prefix
            .iter()
            .chain(remaining_variables)
            .cloned()
            .collect(),
    };
    if let [variable] = variables.as_slice()
        && exponents[0].is_zero()
        && exponents[1] == -BigInt::one()
        && let Some(period) = integrate_positive_quadratic_reciprocal(&components[1], variable)
    {
        return if settings.max_weight == 0 {
            Err(IntegrationError::WeightLimit)
        } else {
            Ok(period)
        };
    }
    let mut gamma = BigInt::one();
    for factor in 1..scale_power {
        symrs_core::check_cancelled()?;
        gamma *= factor;
    }
    let mut factors = vec![Expr::integer(gamma)];
    for (component, exponent) in components.into_iter().zip(&exponents) {
        if !exponent.is_zero() {
            factors.push(Expr::pow(component.to_expr(), exponent.clone())?);
        }
    }
    let integrand = Expr::mul(factors);
    if exponents[1].is_zero() {
        // Certify once up front: replaying a weight-seven reduction costs much more
        // than the subset transform, whether or not an endpoint identity is unresolved.
        let certificate = if settings.check_divergences {
            symanzik.graph_period_convergence(&exponents, limits)?
        } else {
            None
        };
        let validation = certificate
            .as_ref()
            .map_or_else(|| settings.into(), EndpointValidation::Certified);
        return integrate_search_result(
            integrand,
            Ok(report.order),
            &variables,
            settings,
            search,
            validation,
        );
    }
    let result = integrate_search_result(
        integrand.clone(),
        Ok(report.order.clone()),
        &variables,
        settings,
        search,
        settings.into(),
    );
    let Err(error @ IntegrationError::Divergence { .. }) = result else {
        return result;
    };
    // The series can contain unreduced dilog constants. If convergence has
    // a separate exact proof, their net divergent coefficients must vanish.
    let certificate = symanzik
        .graph_period_convergence(&exponents, limits)?
        .ok_or(error)?;
    integrate_search_result(
        integrand,
        Ok(report.order),
        &variables,
        settings,
        search,
        EndpointValidation::Certified(&certificate),
    )
}

fn project<'a>(
    integrand: &Expr,
    variables: &'a [Symbol],
) -> Result<(Expr, &'a [Symbol]), IntegrationError> {
    symrs_core::check_cancelled()?;
    let Some((projective, variables)) = variables.split_last() else {
        return Err(IntegrationError::InvalidProjection);
    };
    let mut distinct = BTreeSet::from([projective]);
    if !variables.iter().all(|variable| distinct.insert(variable)) {
        return Err(IntegrationError::InvalidProjection);
    }
    Ok((set_gauge(integrand, projective)?, variables))
}

fn set_gauge(integrand: &Expr, projective: &Symbol) -> Result<Expr, ExprError> {
    substitute(
        integrand,
        &HashMap::from([(Expr::symbol(projective.name()), Expr::integer(1))]),
    )
}

fn integrate_auto_projected(
    projected: Expr,
    variables: &[Symbol],
    settings: &IntegrationSettings,
    search: &LinearReducibilityOptions,
) -> Result<Expr, IntegrationError> {
    if variables.is_empty() {
        return Ok(classicalize(&projected));
    }
    let order = chart::search_order(&projected, variables, search);
    integrate_search_result(
        projected,
        order,
        variables,
        settings,
        search,
        settings.into(),
    )
}

fn integrate_search_result(
    projected: Expr,
    order: Result<LinearOrder, IntegrationError>,
    variables: &[Symbol],
    settings: &IntegrationSettings,
    search: &LinearReducibilityOptions,
    validation: EndpointValidation<'_>,
) -> Result<Expr, IntegrationError> {
    let error = match order {
        Ok(order @ LinearOrder::Reducible { .. }) => {
            return integrate_certified(projected, order, settings, validation);
        }
        Ok(obstruction) => IntegrationError::ObstructedOrder(obstruction),
        Err(error) => error,
    };
    if !settings.rationalize {
        return Err(error);
    }
    let single_trial = IntegrationSettings {
        rationalize: false,
        ..*settings
    };
    chart::retry(
        &projected,
        variables,
        error,
        |candidate, chart_variables| {
            let order = chart::search_order(&candidate, chart_variables, search)?;
            integrate_certified(candidate, order, &single_trial, validation)
        },
    )
}

fn integrate_certified(
    projected: Expr,
    order: LinearOrder,
    settings: &IntegrationSettings,
    validation: EndpointValidation<'_>,
) -> Result<Expr, IntegrationError> {
    match order {
        LinearOrder::Reducible {
            order,
            stage_alphabets,
        } => {
            let stages = order
                .iter()
                .zip(&stage_alphabets)
                .map(|(variable, alphabet)| Stage {
                    variable,
                    alphabet,
                    max_weight: settings.max_weight,
                });
            integrate_ordered(projected, stages, settings.rationalize, validation)
        }
        obstruction @ LinearOrder::Obstructed { .. } => {
            Err(IntegrationError::ObstructedOrder(obstruction))
        }
    }
}

fn integrate_ordered<'a>(
    mut integrand: Expr,
    stages: impl IntoIterator<Item = Stage<'a>>,
    rationalize: bool,
    validation: EndpointValidation<'_>,
) -> Result<Expr, IntegrationError> {
    for stage in stages {
        integrand = integrate_stage(&integrand, stage, rationalize, validation)?;
    }
    Ok(classicalize(&integrand))
}

fn integrate_stage(
    integrand: &Expr,
    stage: Stage<'_>,
    rationalize: bool,
    validation: EndpointValidation<'_>,
) -> Result<Expr, IntegrationError> {
    match integrate_one(integrand, stage, validation) {
        Err(error) if rationalize => chart::retry(
            integrand,
            std::slice::from_ref(stage.variable),
            error,
            |candidate, variables| {
                integrate_one(
                    &candidate,
                    Stage::bare(&variables[0], stage.max_weight),
                    validation,
                )
            },
        ),
        result => result,
    }
}

#[derive(Clone, Copy)]
enum EndpointValidation<'a> {
    Check,
    Regularize,
    Certified(&'a PositiveSectorCertificate),
}

impl From<&IntegrationSettings> for EndpointValidation<'_> {
    fn from(settings: &IntegrationSettings) -> Self {
        if settings.check_divergences {
            Self::Check
        } else {
            Self::Regularize
        }
    }
}

impl EndpointValidation<'_> {
    fn requires_series_proof(self) -> bool {
        match self {
            Self::Check => true,
            Self::Regularize => false,
            Self::Certified(_certificate) => false,
        }
    }
}

#[derive(Clone, Copy)]
struct Stage<'a> {
    variable: &'a Symbol,
    alphabet: &'a [Polynomial],
    max_weight: usize,
}

impl<'a> Stage<'a> {
    fn bare(variable: &'a Symbol, max_weight: usize) -> Self {
        Self {
            variable,
            alphabet: &[],
            max_weight,
        }
    }

    fn check_weight(self, weight: usize) -> Result<(), IntegrationError> {
        if weight != 0 && weight >= self.max_weight {
            Err(IntegrationError::WeightLimit)
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Basis {
    constants: Vec<Expr>,
    letters: Vec<Expr>,
}

type LinearCombination = BTreeMap<Basis, RationalFunction>;

fn integrate_one(
    integrand: &Expr,
    stage: Stage<'_>,
    validation: EndpointValidation<'_>,
) -> Result<Expr, IntegrationError> {
    symrs_core::check_cancelled()?;
    let mut zero = Boundary::new(Endpoint::Zero);
    let mut infinity = Boundary::new(Endpoint::Infinity);
    for (basis, coefficient) in parse_integrand(integrand, stage)? {
        symrs_core::check_cancelled()?;
        stage.check_weight(basis.letters.len())?;
        let letters = basis
            .letters
            .iter()
            .map(RationalFunction::from_expr_algebraic)
            .collect::<Result<Vec<_>, _>>()?;
        for letter in &letters {
            reject_positive_root(letter)?;
        }
        integrate_terms(
            &coefficient,
            &letters,
            stage,
            &mut |coefficient, kernel, letters| {
                zero.accumulate(coefficient, &basis.constants, kernel, letters)?;
                infinity.accumulate(coefficient, &basis.constants, kernel, letters)?;
                Ok(())
            },
        )?;
    }
    zero.consolidate_logs()?;
    infinity.consolidate_logs()?;
    if validation.requires_series_proof() {
        for (endpoint, boundary) in [("zero", &zero), ("infinity", &infinity)] {
            if let Some((power, log_power)) = boundary.divergence()? {
                return Err(IntegrationError::Divergence {
                    variable: stage.variable.clone(),
                    endpoint,
                    power,
                    log_power,
                });
            }
        }
    }
    Ok(Expr::add([
        infinity.finite_part()?,
        Expr::mul([Expr::integer(-1), zero.finite_part()?]),
    ]))
}

fn parse_integrand(
    expression: &Expr,
    stage: Stage<'_>,
) -> Result<LinearCombination, IntegrationError> {
    symrs_core::check_cancelled()?;
    match RationalFunction::from_expr_algebraic(expression) {
        Ok(coefficient) => {
            let mut result = LinearCombination::new();
            add_term(&mut result, Basis::default(), coefficient)?;
            return Ok(result);
        }
        Err(RationalFunctionError::UnsupportedExpression(_)) => (),
        Err(error) => return Err(error.into()),
    }
    match expression.view() {
        ExprView::Add(terms) => parse_sum(terms, stage),
        ExprView::Mul(factors) => {
            let mut result = scalar_one();
            for factor in factors {
                result = multiply_words(&result, &parse_integrand(factor, stage)?, stage)?;
            }
            Ok(result)
        }
        ExprView::Pow { base, exponent } if exponent.is_positive() => {
            let n = exponent
                .to_usize()
                .filter(|n| *n <= stage.max_weight)
                .ok_or(IntegrationError::WeightLimit)?;
            let base = parse_integrand(base, stage)?;
            let mut result = scalar_one();
            for _ in 0..n {
                symrs_core::check_cancelled()?;
                result = multiply_words(&result, &base, stage)?;
            }
            Ok(result)
        }
        _ if !expression.contains_symbol(stage.variable) => Ok(BTreeMap::from([(
            Basis {
                constants: vec![expression.clone()],
                letters: Vec::new(),
            },
            RationalFunction::one(),
        )])),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("G", _) => parse_word(expression, args, stage),
            ("Log", [argument]) => {
                rebase_log(&RationalFunction::from_expr_algebraic(argument)?, stage)
            }
            _ => Err(IntegrationError::unsupported(expression, stage.variable)),
        },
        _ => Err(IntegrationError::unsupported(expression, stage.variable)),
    }
}

type UnitEndpointGroups =
    BTreeMap<(Expr, Vec<Expr>), (RationalFunction, Vec<(HyperlogWord, RationalFunction)>)>;

fn parse_sum(terms: &[Expr], stage: Stage<'_>) -> Result<LinearCombination, IntegrationError> {
    let mut result = LinearCombination::new();
    let mut groups = UnitEndpointGroups::new();
    for term in terms {
        symrs_core::check_cancelled()?;
        if let Some((word, constants, coefficient)) = unit_endpoint_term(term, stage)? {
            // A spurious dlog divisor can cancel between different words after
            // their rational prefactors are expressed in the same kernels.
            for (kernel, scale) in decompose(&coefficient, stage.variable, stage.alphabet)? {
                let rational = kernel.to_rational(stage.variable)?;
                groups
                    .entry((rational.to_expr()?, constants.clone()))
                    .or_insert_with(|| (rational, Vec::new()))
                    .1
                    .push((word.clone(), scale));
            }
        } else {
            for (basis, coefficient) in parse_integrand(term, stage)? {
                add_term(&mut result, basis, coefficient)?;
            }
        }
    }
    for ((_, constants), (kernel, words)) in groups {
        symrs_core::check_cancelled()?;
        let rebased = change_unit_endpoint_sum_basis(&words, stage.variable, stage.alphabet)?;
        add_fibration(&mut result, rebased, &kernel, &constants)?;
    }
    Ok(result)
}

type UnitEndpointTerm = (HyperlogWord, Vec<Expr>, RationalFunction);

fn unit_endpoint_term(
    expression: &Expr,
    stage: Stage<'_>,
) -> Result<Option<UnitEndpointTerm>, IntegrationError> {
    let variable = stage.variable;
    let factors = match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expression),
    };
    let mut word = None;
    let mut constants = Vec::new();
    let mut coefficient = RationalFunction::one();
    for factor in factors {
        if let ExprView::Function { function, args } = factor.view()
            && function.name() == "G"
            && let Some((argument, letters)) = args.split_last()
            && argument.as_rational().is_some_and(|point| point.is_one())
            && factor.contains_symbol(variable)
        {
            if word.is_some() {
                return Ok(None);
            }
            stage.check_weight(letters.len())?;
            word = Some(HyperlogWord::new(letters.iter().cloned()));
            continue;
        }
        match RationalFunction::from_expr_algebraic(factor) {
            Ok(value) => coefficient = coefficient.mul(&value)?,
            Err(RationalFunctionError::UnsupportedExpression(_))
                if !factor.contains_symbol(variable) =>
            {
                constants.push(factor.clone());
            }
            Err(RationalFunctionError::UnsupportedExpression(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(word.map(|word| {
        constants.sort_unstable();
        (word, constants, coefficient)
    }))
}

fn add_fibration(
    output: &mut LinearCombination,
    rebased: Vec<FibrationTerm>,
    kernel: &RationalFunction,
    constants: &[Expr],
) -> Result<(), RationalFunctionError> {
    for term in rebased {
        let mut constants = constants
            .iter()
            .cloned()
            .chain(term.constants)
            .collect::<Vec<_>>();
        constants.sort_unstable();
        let basis = Basis {
            constants,
            letters: term.word.letters().to_vec(),
        };
        add_term(output, basis, term.coefficient.mul(kernel)?)?;
    }
    Ok(())
}

fn parse_word(
    expression: &Expr,
    args: &[Expr],
    stage: Stage<'_>,
) -> Result<LinearCombination, IntegrationError> {
    let Some((argument, letters)) = args.split_last() else {
        return Err(IntegrationError::unsupported(expression, stage.variable));
    };
    stage.check_weight(letters.len())?;
    if argument.as_symbol() == Some(stage.variable)
        && letters
            .iter()
            .all(|letter| !letter.contains_symbol(stage.variable))
    {
        let letters = letters
            .iter()
            .map(|letter| RationalFunction::from_expr_algebraic(letter)?.to_expr())
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(BTreeMap::from([(
            Basis {
                constants: Vec::new(),
                letters,
            },
            RationalFunction::one(),
        )]));
    }
    let word = HyperlogWord::new(letters.iter().cloned());
    let rebased =
        change_fibration_basis_with_alphabet(&word, argument, stage.variable, stage.alphabet)?;
    let mut result = LinearCombination::new();
    add_fibration(&mut result, rebased, &RationalFunction::one(), &[])?;
    Ok(result)
}

fn rebase_log(
    log_argument: &RationalFunction,
    stage: Stage<'_>,
) -> Result<LinearCombination, IntegrationError> {
    if log_argument.is_zero() {
        return Err(IntegrationError::NonpositiveLogarithm(Expr::integer(0)));
    }
    let (leading, roots) = log_factors(log_argument, stage.variable, stage.alphabet)?;
    if leading
        .as_rational()
        .is_some_and(|value| !value.is_positive())
    {
        return Err(IntegrationError::NonpositiveLogarithm(
            log_argument.to_expr()?,
        ));
    }
    let mut result = LinearCombination::new();
    if !leading.is_one() {
        add_term(
            &mut result,
            Basis {
                constants: vec![Expr::apply("Log", [leading.to_expr()?])],
                letters: Vec::new(),
            },
            RationalFunction::one(),
        )?;
    }
    for (root, order) in roots {
        reject_positive_root(&root)?;
        add_term(
            &mut result,
            Basis {
                constants: Vec::new(),
                letters: vec![root.to_expr()?],
            },
            integer(order),
        )?;
    }
    Ok(result)
}

fn multiply_words(
    left: &LinearCombination,
    right: &LinearCombination,
    stage: Stage<'_>,
) -> Result<LinearCombination, IntegrationError> {
    let mut result = LinearCombination::new();
    for (lhs, left_coefficient) in left {
        let left_word = HyperlogWord::new(lhs.letters.iter().cloned());
        for (rhs, right_coefficient) in right {
            stage.check_weight(lhs.letters.len().saturating_add(rhs.letters.len()))?;
            let coefficient = left_coefficient.mul(right_coefficient)?;
            let mut constants = lhs
                .constants
                .iter()
                .chain(&rhs.constants)
                .cloned()
                .collect::<Vec<_>>();
            constants.sort_unstable();
            let right_word = HyperlogWord::new(rhs.letters.iter().cloned());
            for word in left_word.shuffle(&right_word) {
                symrs_core::check_cancelled()?;
                add_term(
                    &mut result,
                    Basis {
                        constants: constants.clone(),
                        letters: word.letters().to_vec(),
                    },
                    coefficient.clone(),
                )?;
            }
        }
    }
    Ok(result)
}

fn add_term(
    combination: &mut LinearCombination,
    basis: Basis,
    coefficient: RationalFunction,
) -> Result<(), RationalFunctionError> {
    use std::collections::btree_map::Entry;
    if !coefficient.is_zero() {
        match combination.entry(basis) {
            Entry::Vacant(entry) => {
                entry.insert(coefficient);
            }
            Entry::Occupied(mut entry) => {
                let sum = entry.get().add(&coefficient)?;
                if sum.is_zero() {
                    entry.remove();
                } else {
                    entry.insert(sum);
                }
            }
        }
    }
    Ok(())
}

fn scalar_one() -> LinearCombination {
    BTreeMap::from([(Basis::default(), RationalFunction::one())])
}

fn integrate_terms(
    coefficient: &RationalFunction,
    letters: &[RationalFunction],
    stage: Stage<'_>,
    emit: &mut impl FnMut(
        &RationalFunction,
        &Kernel,
        &[RationalFunction],
    ) -> Result<(), IntegrationError>,
) -> Result<(), IntegrationError> {
    symrs_core::check_cancelled()?;
    for (kernel, coefficient) in decompose(coefficient, stage.variable, stage.alphabet)? {
        let (factor, primitive) = match kernel {
            Kernel::Power(-1) => {
                if stage.max_weight == 0 {
                    return Err(IntegrationError::WeightLimit);
                }
                emit_word(&coefficient, RationalFunction::zero(), letters, emit)?;
                continue;
            }
            Kernel::Power(power) => (integer(i64::from(power) + 1), Kernel::Power(power + 1)),
            Kernel::Pole { root, order } => {
                reject_positive_root(&root)?;
                if order == 1 {
                    if stage.max_weight == 0 {
                        return Err(IntegrationError::WeightLimit);
                    }
                    emit_word(&coefficient, root, letters, emit)?;
                    continue;
                }
                (
                    integer(1 - i64::from(order)),
                    Kernel::Pole {
                        root,
                        order: order - 1,
                    },
                )
            }
        };
        let coefficient = coefficient.div(&factor)?;
        emit(&coefficient, &primitive, letters)?;
        if let Some((head, tail)) = letters.split_first() {
            // Repeated poles and polynomials have a rational primitive; integration
            // by parts then removes one letter from the word in the next integral.
            let next = primitive
                .to_rational(stage.variable)?
                .mul(&Kernel::pole(head.clone(), 1).to_rational(stage.variable)?)?
                .mul(&coefficient.neg())?;
            integrate_terms(&next, tail, stage, emit)?;
        }
    }
    Ok(())
}

fn emit_word(
    coefficient: &RationalFunction,
    root: RationalFunction,
    letters: &[RationalFunction],
    emit: &mut impl FnMut(
        &RationalFunction,
        &Kernel,
        &[RationalFunction],
    ) -> Result<(), IntegrationError>,
) -> Result<(), IntegrationError> {
    let word = std::iter::once(root)
        .chain(letters.iter().cloned())
        .collect::<Vec<_>>();
    emit(coefficient, &Kernel::Power(0), &word)
}

fn reject_positive_root(root: &RationalFunction) -> Result<(), IntegrationError> {
    if root
        .as_rational()
        .is_some_and(|rational| rational.is_positive())
    {
        return Err(IntegrationError::InteriorPole(root.to_expr()?));
    }
    Ok(())
}

fn classicalize(expression: &Expr) -> Expr {
    match expression.view() {
        ExprView::Function { function, args } if function.name() == "G" => {
            match args.split_last() {
                Some((argument, letters)) => {
                    HyperlogWord::new(letters.iter().cloned()).to_expr(argument)
                }
                None => expression.clone(),
            }
        }
        ExprView::Add(terms) => Expr::add(terms.iter().map(classicalize)),
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(classicalize)),
        _ => expression.clone(),
    }
}
