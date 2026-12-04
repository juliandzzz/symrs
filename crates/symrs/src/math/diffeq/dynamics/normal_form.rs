//! Poincaré–Dulac normal forms of exact vector-field jets in a diagonal eigenbasis.

use thiserror::Error;

use crate::math::multivariate_series::MultivariateTaylorError;
use crate::{Expr, ExprError, PredicateDecision, Symbol, complex_expand};

use jet::{Jet, Work, compose, jacobian_product, prove_zero, zero_decision};

/// Bounds shared by the finite-jet dynamics algorithms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JetLimits {
    max_dimension: usize,
    max_order: u32,
    max_monomials: usize,
    max_work: usize,
}

impl Default for JetLimits {
    fn default() -> Self {
        Self {
            max_dimension: 8,
            max_order: 12,
            max_monomials: 1_024,
            max_work: 1_000_000,
        }
    }
}

impl JetLimits {
    /// Maximum number of state variables.
    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: usize) -> Self {
        self.max_dimension = max_dimension;
        self
    }

    /// Maximum retained degree.
    #[must_use]
    pub const fn with_max_order(mut self, max_order: u32) -> Self {
        self.max_order = max_order;
        self
    }

    /// Maximum number of monomials of all retained degrees in a scalar jet.
    #[must_use]
    pub const fn with_max_monomials(mut self, max_monomials: usize) -> Self {
        self.max_monomials = max_monomials;
        self
    }

    /// Maximum number of sparse jet work steps in one computation.
    #[must_use]
    pub const fn with_max_work(mut self, max_work: usize) -> Self {
        self.max_work = max_work;
        self
    }
}

/// Shared validation and certification failures of the finite-jet algorithms.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum JetError {
    #[error("state variables must be nonempty and distinct")]
    InvalidVariables,
    #[error("expected {expected} field components, got {actual}")]
    FieldDimension { expected: usize, actual: usize },
    #[error("jet order {order} is outside 1..={max}")]
    InvalidOrder { order: u32, max: u32 },
    #[error("jet {resource} exceeds limit {limit}")]
    WorkLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("could not certify that component {component} vanishes at the origin: {constant}")]
    UncertifiedEquilibrium { component: usize, constant: Expr },
    #[error("could not take a local Taylor jet of component {component}: {source}")]
    Taylor {
        component: usize,
        #[source]
        source: MultivariateTaylorError,
    },
    #[error("a Taylor expression was not polynomial in the state variables: {0}")]
    NonPolynomial(Expr),
    #[error(
        "could not verify component {component} of the degree-{degree} residual: {coefficient}"
    )]
    UnverifiedResidual {
        component: usize,
        degree: u32,
        coefficient: Expr,
    },
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Failure to compute a certified diagonal Poincaré–Dulac jet.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PoincareDulacError {
    #[error(transparent)]
    Jet(#[from] JetError),
    #[error("expected {expected} eigenvalues, got {actual}")]
    EigenvalueDimension { expected: usize, actual: usize },
    #[error("eigenvalue {component} depends on a state variable or an uncertified domain guard")]
    InvalidEigenvalue { component: usize },
    #[error("the linear part at ({row}, {column}) is not certified to equal the supplied diagonal")]
    LinearPartMismatch { row: usize, column: usize },
    #[error("homological indices do not specify a component and a monomial of degree at least two")]
    InvalidMonomial,
    #[error("the divisor for component {component}, powers {powers:?}, is undecidable: {divisor}")]
    UndecidableDivisor {
        component: usize,
        powers: Box<[u32]>,
        divisor: Expr,
    },
}

/// A nonzero resonant term retained in the normalized field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResonantTerm {
    pub component: usize,
    /// Exponents in the caller's state-variable order.
    pub powers: Box<[u32]>,
    pub coefficient: Expr,
}

/// Truncated conjugacy from normalized to input coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PoincareDulacForm {
    pub order: u32,
    /// The new vector field, with only resonant nonlinear terms.
    pub vector_field: Vec<Expr>,
    /// `x = H(z)` with `H(z) = z + O(|z|²)`; uses the supplied symbols for `z`.
    pub coordinate_map: Vec<Expr>,
    pub resonant_terms: Vec<ResonantTerm>,
    /// The verified residual `F(H) - DH · G` through `order` (all zeros).
    pub conjugacy_residual: Vec<Expr>,
}

/// Computes the Poincaré–Dulac jet through `order` at the origin.
///
/// The field must already be in a diagonal eigenbasis with the supplied
/// eigenvalues. Polynomial fields and the local smooth fragment supported by
/// [`crate::math::multivariate_series::multivariate_taylor`] are accepted.
/// State-independent polynomial coefficients are formal scalars and must be defined.
/// Free parameter symbols are real; complex spectral values must be expressed explicitly.
/// Retained resonant coordinates of each generator are set to zero.
/// This is a finite-order conjugacy, not a convergence claim.
///
/// # Errors
/// Returns an error for an invalid or uncertified equilibrium, an invalid
/// diagonal model (including a nontrivial Jordan block), exhausted work limits,
/// or a homological divisor whose zero status cannot be established exactly.
pub fn poincare_dulac(
    variables: &[Symbol],
    field: &[Expr],
    eigenvalues: &[Expr],
    order: u32,
    limits: JetLimits,
) -> Result<PoincareDulacForm, PoincareDulacError> {
    let mut work = Work::new(variables, field, order, limits)?;
    let eigenvalues = validate_eigenvalues(variables, eigenvalues)?;
    let original = work.field(variables, field, order)?;
    certify_diagonal(&original, &eigenvalues)?;
    let identity = Jet::identity(variables.len());
    let mut vector_field = original.clone();
    let mut coordinate_map = identity.clone();
    for degree in 2..=order {
        work.charge(1)?;
        let correction = homological_correction(&vector_field, &eigenvalues, degree)?;
        if correction.iter().all(Jet::is_zero) {
            continue;
        }
        let substitution: Vec<_> = identity
            .iter()
            .zip(&correction)
            .map(|(linear, nonlinear)| linear.plus(nonlinear, &mut work))
            .collect::<Result<_, _>>()?;
        vector_field = pull_back(
            &vector_field,
            &substitution,
            &correction,
            degree,
            order,
            &mut work,
        )?;
        coordinate_map = compose(&coordinate_map, &substitution, order, &mut work)?;
    }
    vector_field
        .iter_mut()
        .for_each(Jet::remove_certified_zeros);
    let resonant_terms = collect_resonances(&vector_field, &eigenvalues)?;
    let original_in_new = compose(&original, &coordinate_map, order, &mut work)?;
    let transformed = jacobian_product(&coordinate_map, &vector_field, order, &mut work)?;
    let conjugacy_residual = jet::verify_residual(&original_in_new, &transformed, &mut work)?;
    Ok(PoincareDulacForm {
        order,
        vector_field: jet::expressions(&vector_field, variables),
        coordinate_map: jet::expressions(&coordinate_map, variables),
        resonant_terms,
        conjugacy_residual,
    })
}

/// The action of `[A z, ·]` on the basis monomial `z^powers e_component`:
/// `sum_i powers[i] * eigenvalues[i] - eigenvalues[component]`.
/// A zero multiplier means that the monomial is resonant.
///
/// # Errors
/// Returns an error for a mismatched dimension, invalid component, or degree
/// outside the supported nonlinear range.
pub fn diagonal_homological_divisor(
    eigenvalues: &[Expr],
    component: usize,
    powers: &[u32],
    limits: JetLimits,
) -> Result<Expr, PoincareDulacError> {
    if powers.len() != eigenvalues.len() || component >= powers.len() {
        return Err(PoincareDulacError::InvalidMonomial);
    }
    let degree = powers
        .iter()
        .try_fold(0u32, |degree, power| degree.checked_add(*power))
        .filter(|&degree| degree >= 2)
        .ok_or(PoincareDulacError::InvalidMonomial)?;
    jet::check_limits(powers.len(), degree, limits)?;
    Ok(divisor(eigenvalues, component, powers))
}

fn validate_eigenvalues(
    variables: &[Symbol],
    eigenvalues: &[Expr],
) -> Result<Vec<Expr>, PoincareDulacError> {
    if eigenvalues.len() != variables.len() {
        return Err(PoincareDulacError::EigenvalueDimension {
            expected: variables.len(),
            actual: eigenvalues.len(),
        });
    }
    eigenvalues
        .iter()
        .enumerate()
        .map(|(component, value)| {
            if variables
                .iter()
                .any(|variable| value.contains_symbol(variable))
                || !jet::certified_guards(value.domain_conditions())
            {
                return Err(PoincareDulacError::InvalidEigenvalue { component });
            }
            Ok(value.without_conditions())
        })
        .collect()
}

fn certify_diagonal(field: &[Jet], eigenvalues: &[Expr]) -> Result<(), PoincareDulacError> {
    for (row, components) in field.iter().enumerate() {
        for column in 0..field.len() {
            let entry = components.linear_coefficient(field.len(), column);
            let expected = if row == column {
                eigenvalues[row].clone()
            } else {
                Expr::integer(0)
            };
            if !prove_zero(&Expr::add([entry, jet::neg(expected)])) {
                return Err(PoincareDulacError::LinearPartMismatch { row, column });
            }
        }
    }
    Ok(())
}

fn homological_correction(
    field: &[Jet],
    eigenvalues: &[Expr],
    degree: u32,
) -> Result<Vec<Jet>, PoincareDulacError> {
    field
        .iter()
        .enumerate()
        .map(|(component, field)| {
            let mut correction = Jet::default();
            for (powers, coefficient) in field.homogeneous(degree) {
                if prove_zero(coefficient) {
                    continue;
                }
                let Some(divisor) = nonresonant_divisor(eigenvalues, component, &powers.0)? else {
                    continue;
                };
                let reciprocal = Expr::pow(divisor.clone(), -1).map_err(JetError::from)?;
                if !jet::certified_guards(reciprocal.domain_conditions()) {
                    return Err(undecidable_divisor(component, &powers.0, divisor));
                }
                let reciprocal = reciprocal.without_conditions();
                let reciprocal = if jet::contains_i(&divisor) {
                    complex_expand(&reciprocal, None)
                } else {
                    reciprocal
                };
                correction.insert(powers.clone(), Expr::mul([coefficient.clone(), reciprocal]));
            }
            Ok(correction)
        })
        .collect()
}

fn pull_back(
    field: &[Jet],
    substitution: &[Jet],
    correction: &[Jet],
    degree: u32,
    order: u32,
    work: &mut Work,
) -> Result<Vec<Jet>, JetError> {
    // The operator Dh raises valuation by degree - 1. Its Neumann series terminates in the jet.
    let mut term = compose(field, substitution, order, work)?;
    let mut result = term.clone();
    for _ in 0..(order - 1) / (degree - 1) {
        term = jacobian_product(correction, &term, order, work)?;
        if term.iter().all(Jet::is_zero) {
            break;
        }
        for (sum, next) in result.iter_mut().zip(&mut term) {
            *next = next.negated();
            *sum = sum.plus(next, work)?;
        }
    }
    Ok(result)
}

fn collect_resonances(
    field: &[Jet],
    eigenvalues: &[Expr],
) -> Result<Vec<ResonantTerm>, PoincareDulacError> {
    let mut terms = Vec::new();
    for (component, jet) in field.iter().enumerate() {
        for (powers, coefficient) in jet.terms() {
            let degree = jet::degree(powers);
            if degree < 2 {
                continue;
            }
            if nonresonant_divisor(eigenvalues, component, &powers.0)?.is_some() {
                return Err(JetError::UnverifiedResidual {
                    component,
                    degree,
                    coefficient: coefficient.clone(),
                }
                .into());
            }
            terms.push(ResonantTerm {
                component,
                powers: powers.0.clone(),
                coefficient: coefficient.clone(),
            });
        }
    }
    Ok(terms)
}

fn nonresonant_divisor(
    eigenvalues: &[Expr],
    component: usize,
    powers: &[u32],
) -> Result<Option<Expr>, PoincareDulacError> {
    let divisor = divisor(eigenvalues, component, powers);
    match zero_decision(&divisor) {
        PredicateDecision::True => Ok(None),
        PredicateDecision::False => Ok(Some(divisor)),
        PredicateDecision::Unknown => Err(undecidable_divisor(component, powers, divisor)),
    }
}

fn divisor(eigenvalues: &[Expr], component: usize, powers: &[u32]) -> Expr {
    Expr::add(
        powers
            .iter()
            .zip(eigenvalues)
            .filter(|(power, _)| **power != 0)
            .map(|(&power, eigenvalue)| Expr::mul([Expr::integer(power), eigenvalue.clone()]))
            .chain([jet::neg(eigenvalues[component].clone())]),
    )
}

fn undecidable_divisor(component: usize, powers: &[u32], divisor: Expr) -> PoincareDulacError {
    PoincareDulacError::UndecidableDivisor {
        component,
        powers: powers.into(),
        divisor,
    }
}

pub(super) mod jet {
    use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

    use num_traits::Signed;
    use symrs_algebra::polynomial::Monomial;

    use crate::math::MAX_TAYLOR_SERIES_POWER_EXPONENT;
    use crate::math::multivariate_series::multivariate_taylor;
    use crate::{
        DomainCondition, ExactConstant, Expr, ExprView, PredicateDecision, Symbol, complex_expand,
        exact_equal, is_exact_negative, is_exact_positive,
    };

    use super::{JetError, JetLimits};

    #[derive(Clone, Debug, Default)]
    pub(in super::super) struct Jet(BTreeMap<Monomial, Expr>);

    pub(in super::super) struct Work {
        remaining: usize,
        max_work: usize,
    }

    impl Work {
        pub(in super::super) fn new(
            variables: &[Symbol],
            field: &[Expr],
            order: u32,
            limits: JetLimits,
        ) -> Result<Self, JetError> {
            if variables.is_empty()
                || variables.iter().collect::<BTreeSet<_>>().len() != variables.len()
            {
                return Err(JetError::InvalidVariables);
            }
            if field.len() != variables.len() {
                return Err(JetError::FieldDimension {
                    expected: variables.len(),
                    actual: field.len(),
                });
            }
            check_limits(variables.len(), order, limits)?;
            Ok(Self {
                remaining: limits.max_work,
                max_work: limits.max_work,
            })
        }

        pub(in super::super) fn field(
            &mut self,
            variables: &[Symbol],
            field: &[Expr],
            order: u32,
        ) -> Result<Vec<Jet>, JetError> {
            let point = variables
                .iter()
                .cloned()
                .map(|x| (x, Expr::integer(0)))
                .collect::<Vec<_>>();
            field
                .iter()
                .enumerate()
                .map(|(component, expression)| {
                    self.charge(expression.node_count())?;
                    let mut jet =
                        match certified_guards(expression.domain_conditions()).then(|| {
                            self.polynomial(&expression.without_conditions(), variables, order)
                        }) {
                            Some(Ok(polynomial)) => polynomial,
                            Some(Err(error)) if !matches!(error, JetError::NonPolynomial(_)) => {
                                return Err(error);
                            }
                            _ => {
                                let series =
                                    multivariate_taylor(expression, &point, order as usize)
                                        .map_err(|source| JetError::Taylor { component, source })?;
                                // Taylor has certified the original guards in a neighborhood of zero.
                                self.polynomial(
                                    &series.to_expr().without_conditions(),
                                    variables,
                                    order,
                                )?
                            }
                        };
                    let origin = Monomial(vec![0; variables.len()].into_boxed_slice());
                    if let Some(constant) = jet.0.remove(&origin)
                        && !prove_zero(&constant)
                    {
                        return Err(JetError::UncertifiedEquilibrium {
                            component,
                            constant,
                        });
                    }
                    Ok(jet)
                })
                .collect()
        }

        fn polynomial(
            &mut self,
            expr: &Expr,
            variables: &[Symbol],
            order: u32,
        ) -> Result<Jet, JetError> {
            self.charge(1)?;
            if !expr
                .free_symbols_iter()
                .any(|symbol| variables.contains(symbol))
            {
                return Ok(Jet::constant(variables.len(), expr.clone()));
            }
            match expr.view() {
                ExprView::Symbol(symbol) => Ok(Jet::variable(
                    variables.len(),
                    variables
                        .iter()
                        .position(|v| v == symbol)
                        .expect("state symbol"),
                )),
                ExprView::Add(terms) => {
                    let mut sum = Jet::default();
                    for term in terms {
                        sum = sum.plus(&self.polynomial(term, variables, order)?, self)?;
                    }
                    Ok(sum)
                }
                ExprView::Mul(factors) => {
                    let mut product = Jet::constant(variables.len(), Expr::integer(1));
                    for factor in factors {
                        product = product.multiply(
                            &self.polynomial(factor, variables, order)?,
                            order,
                            self,
                        )?;
                    }
                    Ok(product)
                }
                ExprView::Pow { base, exponent } if exponent.is_positive() => {
                    let exponent = u32::try_from(exponent)
                        .ok()
                        .filter(|&exponent| exponent <= MAX_TAYLOR_SERIES_POWER_EXPONENT)
                        .ok_or(JetError::WorkLimit {
                            resource: "polynomial exponent",
                            limit: MAX_TAYLOR_SERIES_POWER_EXPONENT as usize,
                        })?;
                    self.polynomial(base, variables, order)?.power(
                        variables.len(),
                        exponent,
                        order,
                        self,
                    )
                }
                _ => Err(JetError::NonPolynomial(expr.clone())),
            }
        }

        pub(in super::super) fn charge(&mut self, cost: usize) -> Result<(), JetError> {
            self.remaining = self
                .remaining
                .checked_sub(cost)
                .ok_or(JetError::WorkLimit {
                    resource: "work steps",
                    limit: self.max_work,
                })?;
            Ok(())
        }
    }

    impl Jet {
        pub(in super::super) fn identity(dimension: usize) -> Vec<Self> {
            (0..dimension)
                .map(|component| Self::variable(dimension, component))
                .collect()
        }

        pub(in super::super) fn linear_coefficient(
            &self,
            dimension: usize,
            component: usize,
        ) -> Expr {
            let mut powers = vec![0; dimension];
            powers[component] = 1;
            self.coefficient(&Monomial(powers.into_boxed_slice()))
        }

        pub(in super::super) fn coefficient(&self, powers: &Monomial) -> Expr {
            self.0
                .get(powers)
                .cloned()
                .unwrap_or_else(|| Expr::integer(0))
        }

        pub(super) fn remove_certified_zeros(&mut self) {
            self.0.retain(|_, coefficient| !prove_zero(coefficient));
        }

        pub(in super::super) fn is_zero(&self) -> bool {
            self.0.is_empty()
        }

        pub(in super::super) fn terms(&self) -> impl Iterator<Item = (&Monomial, &Expr)> {
            self.0.iter()
        }

        pub(in super::super) fn homogeneous(
            &self,
            n: u32,
        ) -> impl Iterator<Item = (&Monomial, &Expr)> {
            self.terms().filter(move |(powers, _)| degree(powers) == n)
        }

        pub(in super::super) fn insert(&mut self, powers: Monomial, coefficient: Expr) {
            let coefficient = normalize_gaussian(coefficient);
            if coefficient.is_zero() {
                return;
            }
            match self.0.entry(powers) {
                Entry::Vacant(slot) => {
                    slot.insert(coefficient);
                }
                Entry::Occupied(mut slot) => {
                    let sum = normalize_gaussian(Expr::add([slot.get().clone(), coefficient]));
                    if sum.is_zero() {
                        slot.remove();
                    } else {
                        slot.insert(sum);
                    }
                }
            }
        }

        pub(in super::super) fn plus(
            &self,
            other: &Self,
            work: &mut Work,
        ) -> Result<Self, JetError> {
            work.charge(self.0.len().saturating_add(other.0.len()))?;
            let mut sum = self.clone();
            for (p, a) in other.terms() {
                sum.insert(p.clone(), a.clone());
            }
            Ok(sum)
        }

        pub(in super::super) fn scaled(&self, factor: &Expr) -> Self {
            Self(
                self.terms()
                    .filter_map(|(p, a)| {
                        let coefficient = Expr::mul([a.clone(), factor.clone()]);
                        (!coefficient.is_zero()).then(|| (p.clone(), coefficient))
                    })
                    .collect(),
            )
        }

        pub(in super::super) fn negated(&self) -> Self {
            self.scaled(&Expr::integer(-1))
        }

        fn constant(dimension: usize, coefficient: Expr) -> Self {
            let mut result = Self::default();
            result.insert(Monomial(vec![0; dimension].into_boxed_slice()), coefficient);
            result
        }

        fn variable(dimension: usize, component: usize) -> Self {
            let mut powers = vec![0; dimension];
            powers[component] = 1;
            Self(BTreeMap::from([(
                Monomial(powers.into_boxed_slice()),
                Expr::integer(1),
            )]))
        }

        fn multiply(&self, other: &Self, order: u32, work: &mut Work) -> Result<Self, JetError> {
            work.charge(self.0.len().saturating_mul(other.0.len()))?;
            let mut result = Self::default();
            for (p, a) in self.terms() {
                for (q, b) in other.terms() {
                    if degree(q) > order || degree(p) > order - degree(q) {
                        continue;
                    }
                    let powers = p.0.iter().zip(&q.0).map(|(x, y)| x + y).collect();
                    result.insert(Monomial(powers), Expr::mul([a.clone(), b.clone()]));
                }
            }
            Ok(result)
        }

        fn power(
            &self,
            dimension: usize,
            mut exponent: u32,
            order: u32,
            work: &mut Work,
        ) -> Result<Self, JetError> {
            let mut result = Self::constant(dimension, Expr::integer(1));
            let mut base = self.clone();
            while exponent != 0 {
                if exponent & 1 == 1 {
                    result = result.multiply(&base, order, work)?;
                }
                exponent >>= 1;
                if exponent != 0 {
                    base = base.multiply(&base, order, work)?;
                }
            }
            Ok(result)
        }

        fn derivative(&self, variable: usize) -> Self {
            Self(
                self.terms()
                    .filter_map(|(p, a)| {
                        let exponent = p.0[variable];
                        if exponent == 0 {
                            return None;
                        }
                        let mut p = p.clone();
                        p.0[variable] -= 1;
                        Some((p, Expr::mul([Expr::integer(exponent), a.clone()])))
                    })
                    .collect(),
            )
        }

        fn expression(&self, variables: &[Symbol]) -> Expr {
            Expr::add(self.terms().map(|(p, a)| {
                Expr::mul(
                    std::iter::once(a.clone()).chain(
                        p.0.iter()
                            .zip(variables)
                            .filter(|(power, _)| **power > 0)
                            .map(|(&power, variable)| {
                                Expr::pow(Expr::from(variable), power).expect("positive power")
                            }),
                    ),
                )
            }))
        }
    }

    pub(in super::super) fn check_limits(
        dimension: usize,
        order: u32,
        limits: JetLimits,
    ) -> Result<(), JetError> {
        if dimension > limits.max_dimension {
            return Err(JetError::WorkLimit {
                resource: "dimension",
                limit: limits.max_dimension,
            });
        }
        if order == 0 || order > limits.max_order {
            return Err(JetError::InvalidOrder {
                order,
                max: limits.max_order,
            });
        }
        // Number of total-degree monomials is binomial(dimension + order, dimension).
        let mut count = 1u128;
        for i in 1..=dimension.min(order as usize) as u128 {
            let n = dimension as u128 + u128::from(order);
            count = count
                .checked_mul(n - i + 1)
                .map_or(u128::MAX, |product| product / i);
            if count > limits.max_monomials as u128 {
                return Err(JetError::WorkLimit {
                    resource: "monomials",
                    limit: limits.max_monomials,
                });
            }
        }
        Ok(())
    }

    pub(in super::super) fn compose(
        map: &[Jet],
        substitution: &[Jet],
        order: u32,
        work: &mut Work,
    ) -> Result<Vec<Jet>, JetError> {
        debug_assert!(
            map.iter()
                .flat_map(Jet::terms)
                .all(|(p, _)| p.0.len() == substitution.len())
        );
        let dimension = substitution
            .iter()
            .flat_map(Jet::terms)
            .next()
            .map(|(p, _)| p.0.len())
            .expect("substitutions include at least one nonzero coordinate");
        map.iter()
            .map(|component| {
                let mut result = Jet::default();
                for (p, a) in component.terms() {
                    if degree(p) > order {
                        continue;
                    }
                    let mut term = Jet::constant(dimension, a.clone());
                    for (&exponent, coordinate) in
                        p.0.iter().zip(substitution).filter(|(e, _)| **e != 0)
                    {
                        term = term.multiply(
                            &coordinate.power(dimension, exponent, order, work)?,
                            order,
                            work,
                        )?;
                    }
                    result = result.plus(&term, work)?;
                }
                Ok(result)
            })
            .collect()
    }

    pub(in super::super) fn jacobian_product(
        map: &[Jet],
        field: &[Jet],
        order: u32,
        work: &mut Work,
    ) -> Result<Vec<Jet>, JetError> {
        map.iter()
            .map(|component| {
                let mut result = Jet::default();
                for (variable, velocity) in field.iter().enumerate() {
                    result = result.plus(
                        &component
                            .derivative(variable)
                            .multiply(velocity, order, work)?,
                        work,
                    )?;
                }
                Ok(result)
            })
            .collect()
    }

    pub(in super::super) fn verify_residual(
        left: &[Jet],
        right: &[Jet],
        work: &mut Work,
    ) -> Result<Vec<Expr>, JetError> {
        debug_assert_eq!(left.len(), right.len());
        left.iter()
            .zip(right)
            .enumerate()
            .map(|(component, (left, right))| {
                let diff = left.plus(&right.negated(), work)?;
                for (powers, coefficient) in diff.terms() {
                    if !prove_zero(coefficient) {
                        return Err(JetError::UnverifiedResidual {
                            component,
                            degree: degree(powers),
                            coefficient: coefficient.clone(),
                        });
                    }
                }
                Ok(Expr::integer(0))
            })
            .collect()
    }

    pub(in super::super) fn expressions(jets: &[Jet], variables: &[Symbol]) -> Vec<Expr> {
        jets.iter().map(|jet| jet.expression(variables)).collect()
    }

    pub(in super::super) fn degree(powers: &Monomial) -> u32 {
        powers.0.iter().sum()
    }

    pub(in super::super) fn neg(value: Expr) -> Expr {
        Expr::mul([Expr::integer(-1), value])
    }

    pub(in super::super) fn zero_decision(value: &Expr) -> PredicateDecision {
        let equality = exact_equal(value, &Expr::integer(0));
        if equality == PredicateDecision::Unknown
            && (is_exact_positive(value).or(is_exact_negative(value)) == PredicateDecision::True)
        {
            PredicateDecision::False
        } else {
            equality
        }
    }

    pub(in super::super) fn prove_zero(value: &Expr) -> bool {
        match zero_decision(value) {
            PredicateDecision::True => true,
            PredicateDecision::False => false,
            PredicateDecision::Unknown => {
                if prove_opaque_identity(value) {
                    return true;
                }
                if !contains_i(value) {
                    return false;
                }
                let cartesian = complex_expand(value, None);
                cartesian != *value
                    && (exact_equal(&cartesian, &Expr::integer(0)) == PredicateDecision::True
                        || prove_opaque_identity(&cartesian))
            }
        }
    }

    #[allow(clippy::mutable_key_type)] // Expr caches do not affect its structural hash.
    fn prove_opaque_identity(value: &Expr) -> bool {
        // It is sufficient to prove the rational identity with each opaque coefficient
        // treated as an independent indeterminate.
        const MAX_PROOF_NODES: usize = 512;
        if value.subexprs().take(MAX_PROOF_NODES + 1).count() > MAX_PROOF_NODES {
            return false;
        }
        let value = value.without_conditions();
        let mut occupied: BTreeSet<_> = value.free_symbols_iter().cloned().collect();
        let mut candidates = (0..).map(|i| Symbol::new(format!("__dynamics_coefficient_{i}")));
        let mut atoms = std::collections::HashMap::new();
        for node in value.subexprs() {
            if matches!(
                node.view(),
                ExprView::Function { .. } | ExprView::RationalPow { .. }
            ) {
                atoms.entry(node.clone()).or_insert_with(|| {
                    let fresh = candidates
                        .find(|symbol| occupied.insert(symbol.clone()))
                        .expect("finite occupied symbol set");
                    Expr::from(fresh)
                });
            }
        }
        !atoms.is_empty()
            && crate::substitute(&value, &atoms).is_ok_and(|algebraic| {
                exact_equal(&algebraic, &Expr::integer(0)) == PredicateDecision::True
            })
    }

    pub(in super::super) fn contains_i(expr: &Expr) -> bool {
        expr.subexprs().any(is_imaginary_unit)
    }

    fn normalize_gaussian(value: Expr) -> Expr {
        if contains_i(&value)
            && value.subexprs().all(|node| {
                matches!(
                    node.view(),
                    ExprView::Rational(_)
                        | ExprView::Add(_)
                        | ExprView::Mul(_)
                        | ExprView::Pow { .. }
                ) || is_imaginary_unit(node)
            })
        {
            complex_expand(&value, None)
        } else {
            value
        }
    }

    fn is_imaginary_unit(node: &Expr) -> bool {
        matches!(node.view(), ExprView::Function { function, args: [] }
            if function.name() == ExactConstant::ImaginaryUnit.name())
    }

    pub(in super::super) fn certified_guards(conditions: &[DomainCondition]) -> bool {
        conditions.iter().all(|condition| match condition {
            DomainCondition::NonZero(operand) => {
                certified_guards(operand.domain_conditions())
                    && zero_decision(&operand.without_conditions()) == PredicateDecision::False
            }
            DomainCondition::Predicate { .. } => false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExactConstant, parse_expr};

    fn expr(text: &str) -> Expr {
        parse_expr(text).unwrap()
    }

    #[test]
    fn exact_conjugacy_includes_changes_generated_at_higher_orders() {
        let form = poincare_dulac(
            &[Symbol::new("x")],
            &[expr("x+x^2")],
            &[Expr::integer(1)],
            5,
            JetLimits::default(),
        )
        .unwrap();
        assert_eq!(form.vector_field, [expr("x")]);
        assert_eq!(form.coordinate_map, [expr("x+x^2+x^3+x^4+x^5")]);
        assert_eq!(form.conjugacy_residual, [Expr::integer(0)]);
        assert!(form.resonant_terms.is_empty());
    }

    #[test]
    fn retains_the_true_resonance_while_removing_generated_nonresonant_terms() {
        let values = [Expr::integer(1), Expr::integer(2)];
        let limits = JetLimits::default();
        let form = poincare_dulac(
            &[Symbol::new("x"), Symbol::new("y")],
            &[expr("x+x^2"), expr("2*y+3*x^2")],
            &values,
            3,
            limits,
        )
        .unwrap();
        assert_eq!(form.vector_field, [expr("x"), expr("2*y+3*x^2")]);
        assert_eq!(form.coordinate_map, [expr("x+x^2+x^3"), expr("y+6*x^3")]);
        assert_eq!(
            form.resonant_terms,
            [ResonantTerm {
                component: 1,
                powers: Box::new([2, 0]),
                coefficient: Expr::integer(3)
            }]
        );
        assert_eq!(
            form.conjugacy_residual,
            [Expr::integer(0), Expr::integer(0)]
        );
        assert_eq!(
            diagonal_homological_divisor(&values, 1, &[2, 0], limits).unwrap(),
            Expr::integer(0)
        );
        assert_eq!(
            diagonal_homological_divisor(&values, 1, &[3, 0], limits).unwrap(),
            Expr::integer(1)
        );
    }

    #[test]
    fn exact_gaussian_eigenvalues_are_not_approximated() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let minus_i = jet::neg(i.clone());
        let linear = Expr::mul([i.clone(), x.clone()]);
        let other_linear = Expr::mul([minus_i.clone(), y]);
        let field = [
            Expr::add([linear.clone(), expr("x^2")]),
            other_linear.clone(),
        ];
        let form = poincare_dulac(
            &[Symbol::new("x"), Symbol::new("y")],
            &field,
            &[i, minus_i.clone()],
            3,
            JetLimits::default(),
        )
        .unwrap();
        assert_eq!(form.vector_field, [linear, other_linear]);
        assert_eq!(
            form.coordinate_map[0],
            Expr::add([x, Expr::mul([minus_i, expr("x^2")]), expr("-x^3")])
        );
        assert_eq!(
            form.conjugacy_residual,
            [Expr::integer(0), Expr::integer(0)]
        );
    }

    #[test]
    fn certifies_a_symbolic_nonlinearity_with_a_gaussian_divisor() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let linear = Expr::mul([i.clone(), expr("x")]);
        let field = Expr::add([linear.clone(), expr("a*x^2")]);
        let form = poincare_dulac(
            &[Symbol::new("x")],
            &[field],
            std::slice::from_ref(&i),
            2,
            JetLimits::default(),
        )
        .unwrap();
        assert_eq!(form.vector_field, [linear]);
        assert_eq!(
            form.coordinate_map,
            [Expr::add([
                expr("x"),
                Expr::mul([jet::neg(i), expr("a*x^2")])
            ])]
        );
        assert_eq!(form.conjugacy_residual, [Expr::integer(0)]);
    }

    #[test]
    fn normalizes_a_smooth_taylor_jet() {
        let form = poincare_dulac(
            &[Symbol::new("x")],
            &[Expr::apply("sin", [Expr::symbol("x")])],
            &[Expr::integer(1)],
            3,
            JetLimits::default(),
        )
        .unwrap();
        assert_eq!(form.vector_field, [expr("x")]);
        assert_eq!(
            form.coordinate_map,
            [Expr::add([
                expr("x"),
                Expr::mul([Expr::rational(-1, 12).unwrap(), expr("x^3")])
            ])]
        );
    }

    #[test]
    fn rejects_unknown_divisors_jordan_models_and_invalid_public_inputs() {
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let limits = JetLimits::default();
        assert!(matches!(
            poincare_dulac(&variables[..1], &[expr("a*x+x^2")], &[expr("a")], 2, limits),
            Err(PoincareDulacError::UndecidableDivisor { component: 0, .. })
        ));
        assert!(matches!(
            poincare_dulac(
                &variables,
                &[expr("x+y"), expr("y")],
                &[expr("1"), expr("1")],
                2,
                limits
            ),
            Err(PoincareDulacError::LinearPartMismatch { row: 0, column: 1 })
        ));
        assert!(matches!(
            poincare_dulac(&variables[..1], &[expr("x+1")], &[expr("1")], 2, limits),
            Err(PoincareDulacError::Jet(JetError::UncertifiedEquilibrium {
                component: 0,
                ..
            }))
        ));
        assert!(matches!(
            poincare_dulac(&variables[..1], &[expr("x")], &[expr("1")], 0, limits),
            Err(PoincareDulacError::Jet(JetError::InvalidOrder {
                order: 0,
                ..
            }))
        ));
        assert!(matches!(
            poincare_dulac(&variables[..1], &[expr("x")], &[], 2, limits),
            Err(PoincareDulacError::EigenvalueDimension {
                expected: 1,
                actual: 0
            })
        ));
        assert!(matches!(
            poincare_dulac(
                &variables[..1],
                &[expr("x^2")],
                &[expr("0")],
                2,
                limits.with_max_monomials(2)
            ),
            Err(PoincareDulacError::Jet(JetError::WorkLimit {
                resource: "monomials",
                ..
            }))
        ));
    }
}
