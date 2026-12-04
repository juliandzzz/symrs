//! Formal regular perturbation, weighted Newton balances, and Fredholm pairings.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::Polynomial;
use symrs_core::{Expr, Symbol, substitute};

use crate::math::{
    Assumptions, DefiniteIntegralOutcome, EquivalenceOutcome, GuardResult, Predicate,
    PredicateDecision, decide_equivalence, definite_integral,
};

use super::{AsymptoticsError, Result, at, check_order, derivative, jet, normalize};

/// Maximum perturbation degree for the substitution-based Taylor recurrence.
pub const MAX_PERTURBATION_ORDER: usize = 16;

/// Scalar ODE residual and initial data, expressed in independent jet coordinates.
#[derive(Clone, Copy, Debug)]
pub struct RegularOdeProblem<'a> {
    /// The equation is `residual = 0`.
    pub residual: &'a Expr,
    /// Independent variable of the ODE.
    pub independent: &'a Symbol,
    /// Perturbation parameter, expanded at zero.
    pub epsilon: &'a Symbol,
    /// Distinct placeholders for `y, y', ..., y^(m)` in ascending order, with `m >= 1`.
    pub coordinates: &'a [Symbol],
    /// Initial point, independent of the perturbation parameter.
    pub initial_point: &'a Expr,
    /// Values of `y, ..., y^(m-1)` at the initial point, possibly depending on epsilon.
    pub initial_values: &'a [Expr],
}

/// A symbol scales as `epsilon^(offset + slope * alpha)` times an order-one amplitude.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NewtonWeight {
    pub offset: BigRational,
    pub slope: BigRational,
}

/// A lower Newton face at an isolated, finite scaling exponent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DominantBalance {
    /// The value of `alpha`, i.e. the negative geometric slope of the face.
    pub scale_power: BigRational,
    /// Minimum epsilon exponent, shared by every term on the face.
    pub epsilon_power: BigRational,
    /// Leading polynomial in the order-one amplitudes (the original symbols).
    pub leading: Expr,
}

/// Returns ordinary Taylor coefficients `y_0, ..., y_order` for `residual = 0`.
///
/// The supplied zeroth term must be a verified simple root at `epsilon = 0`.
/// This computes a formal expansion in the supported differentiation grammar; it
/// does not assert convergence. Domain guards on the evaluated jets must hold.
pub fn regular_algebraic_perturbation(
    residual: &Expr,
    dependent: &Symbol,
    epsilon: &Symbol,
    root: &Expr,
    order: usize,
) -> Result<Vec<Expr>> {
    check_order(order, MAX_PERTURBATION_ORDER)?;
    if dependent == epsilon || root.contains_symbol(dependent) || root.contains_symbol(epsilon) {
        return Err(AsymptoticsError::InvalidInput(
            "the root must be independent of both distinct expansion variables",
        ));
    }
    let zero = Expr::integer(0);
    let reduced = at(residual, epsilon, &zero)?;
    let root_residual = at(&reduced, dependent, root)?;
    certify_defined(&root_residual)?;
    require_zero(
        &root_residual,
        "supplied zeroth term is not a verified root",
    )?;
    let slope = at(&derivative(&reduced, dependent)?, dependent, root)?;
    require_nonzero(&slope, "zeroth-order root slope")?;
    let inverse_slope = Expr::pow(slope, -1)?;

    let mut coefficients = vec![root.clone()];
    let mut approximation = root.clone();
    for n in 1..=order {
        let composed = substitute(
            residual,
            &[(Expr::from(dependent), approximation.clone())].into(),
        )?;
        let source = &jet(&composed, epsilon, &zero, n)?[n];
        certify_defined(source)?;
        // Only the zeroth-order slope multiplies the as-yet absent y_n.
        let coefficient = normalize(&(-source * &inverse_slope));
        approximation += &coefficient * Expr::pow(Expr::from(epsilon), n)?;
        coefficients.push(coefficient);
    }
    Ok(coefficients)
}

/// Computes regular ODE perturbation coefficients about a supplied zeroth solution.
///
/// `solve(operator, forcing, data)` must return a candidate for `L_0 y_n = forcing`
/// with ascending derivative values `data` at `problem.initial_point`. This method
/// verifies the base residual, regularity of the leading coefficient at the initial
/// point, and each subsequent differential residual and initial jet. Its result is
/// formal; it does not assert convergence or global existence.
pub fn regular_ode_perturbation(
    problem: &RegularOdeProblem<'_>,
    base: &Expr,
    order: usize,
    mut solve: impl FnMut(&[Expr], &Expr, &[Expr]) -> Result<Expr>,
) -> Result<Vec<Expr>> {
    check_order(order, MAX_PERTURBATION_ORDER)?;
    let zero = Expr::integer(0);
    let initial_jets = problem.initial_jets(order)?;
    let reduced = at(problem.residual, problem.epsilon, &zero)?;
    let mut approximation = problem.solution_jet(base, &initial_jets, 0)?;
    let base_residual = problem.compose(&reduced, &approximation)?;
    problem.verify_residual(&base_residual)?;
    let operator: Vec<_> = problem
        .coordinates
        .iter()
        .map(|coordinate| problem.compose(&derivative(&reduced, coordinate)?, &approximation))
        .collect::<Result<_>>()?;
    let leading = at(
        &operator[operator.len() - 1],
        problem.independent,
        problem.initial_point,
    )?;
    require_nonzero(
        &leading,
        "zeroth-order ODE leading coefficient at the initial point",
    )?;

    let mut coefficients = vec![base.clone()];
    for n in 1..=order {
        let composed = problem.compose(problem.residual, &approximation)?;
        let forcing = -&jet(&composed, problem.epsilon, &zero, n)?[n];
        let data: Vec<_> = initial_jets.iter().map(|jet| jet[n].clone()).collect();
        let candidate = solve(&operator, &forcing, &data)?;
        let candidate_jet = problem.solution_jet(&candidate, &initial_jets, n)?;
        let applied = Expr::add(operator.iter().zip(&candidate_jet).map(|(a, y)| a * y));
        problem.verify_residual(&(applied - forcing))?;
        let power = Expr::pow(Expr::from(problem.epsilon), n)?;
        for (sum, coefficient) in approximation.iter_mut().zip(candidate_jet) {
            *sum += coefficient * &power;
        }
        coefficients.push(candidate);
    }
    Ok(coefficients)
}

/// Finds candidate scalings `dependent ~ amplitude * epsilon^alpha` as epsilon tends to zero.
///
/// Unlike the general weighted Newton API, epsilon has unit amplitude here,
/// so each leading polynomial is independent of epsilon.
pub fn algebraic_dominant_balances(
    residual: &Expr,
    dependent: &Symbol,
    epsilon: &Symbol,
) -> Result<Vec<DominantBalance>> {
    if dependent == epsilon {
        return Err(AsymptoticsError::InvalidInput(
            "expected distinct Newton variables",
        ));
    }
    let one = BigRational::from_integer(1.into());
    let weights = BTreeMap::from([
        (
            epsilon.clone(),
            NewtonWeight {
                offset: one.clone(),
                ..NewtonWeight::default()
            },
        ),
        (
            dependent.clone(),
            NewtonWeight {
                slope: one,
                ..NewtonWeight::default()
            },
        ),
    ]);
    let mut balances = dominant_balances(residual, &weights)?;
    for balance in &mut balances {
        balance.leading = at(&balance.leading, epsilon, &Expr::integer(1))?;
    }
    Ok(balances)
}

/// Finds every isolated value of `alpha` where distinct affine weights attain the minimum.
///
/// Takes a polynomial residual with rational coefficients and returns its lower
/// Newton faces in increasing `scale_power` order, including negative and zero
/// values. Symbols absent from `weights` have zero weight. For example, assign
/// epsilon weight `(1, 0)` and `y` weight `(0, 1)` for `y ~ epsilon^alpha`; in a
/// spatial layer of width `epsilon^alpha`, a derivative of order `k` of an
/// order-one field has weight `(0, -k)`. The results are candidates only: they
/// do not assert that a leading polynomial has a physically admissible root.
pub fn dominant_balances(
    residual: &Expr,
    weights: &BTreeMap<Symbol, NewtonWeight>,
) -> Result<Vec<DominantBalance>> {
    let polynomial = Polynomial::from_expr(residual).map_err(|_| {
        AsymptoticsError::Unsupported("Newton balance requires a polynomial without domain guards")
    })?;
    if polynomial.is_zero() {
        return Err(AsymptoticsError::Degenerate("zero Newton residual"));
    }
    let mut support = BTreeMap::<_, Vec<Expr>>::new();
    for (degrees, coefficient) in polynomial.terms() {
        let mut point = (BigRational::zero(), BigRational::zero());
        let mut factors = vec![Expr::from(coefficient.clone())];
        for (variable, degree) in polynomial.variables().iter().zip(degrees) {
            if *degree != 0 {
                if let Some(weight) = weights.get(variable) {
                    let degree = BigRational::from_integer((*degree).into());
                    point.0 += &weight.slope * &degree;
                    point.1 += &weight.offset * degree;
                }
                factors.push(Expr::pow(Expr::from(variable), *degree)?);
            }
        }
        support.entry(point).or_default().push(Expr::mul(factors));
    }
    Ok(newton_faces(support.into_iter().map(
        |((slope, offset), terms)| NewtonPoint {
            slope,
            offset,
            terms,
        },
    )))
}

/// Computes the exact real pairings `integral(adjoint_mode * forcing)` per order.
///
/// Rows match `forcings`, columns match `adjoint_modes`. Each entry is an
/// expression that must vanish. Only pairings accepted by the certified proper
/// definite integrator are returned. Kernel membership, completeness, and the
/// Fredholm hypotheses of a particular problem are not inferred from the modes.
pub fn fredholm_pairings(
    forcings: &[Expr],
    adjoint_modes: &[Expr],
    variable: &Symbol,
    (lower, upper): (&BigRational, &BigRational),
) -> Result<Vec<Vec<Expr>>> {
    if lower >= upper {
        return Err(AsymptoticsError::InvalidInput(
            "Fredholm interval must be increasing",
        ));
    }
    forcings
        .iter()
        .map(|forcing| {
            adjoint_modes
                .iter()
                .map(|mode| {
                    match definite_integral(
                        &normalize(&(mode * forcing)),
                        variable,
                        lower.clone(),
                        upper.clone(),
                    ) {
                        DefiniteIntegralOutcome::Finite(integral) => {
                            Ok(normalize(integral.value()))
                        }
                        _ => Err(AsymptoticsError::IntegrationFailed),
                    }
                })
                .collect()
        })
        .collect()
}

impl RegularOdeProblem<'_> {
    fn initial_jets(&self, order: usize) -> Result<Vec<Vec<Expr>>> {
        check_order(self.initial_values.len(), MAX_PERTURBATION_ORDER)?;
        let distinct = self
            .coordinates
            .iter()
            .chain([self.independent, self.epsilon])
            .collect::<BTreeSet<_>>();
        if self.initial_values.is_empty()
            || self.coordinates.len() != self.initial_values.len() + 1
            || distinct.len() != self.coordinates.len() + 2
        {
            return Err(AsymptoticsError::InvalidInput(
                "expected distinct ODE coordinates and one initial value per derivative below the ODE order",
            ));
        }
        if distinct
            .iter()
            .any(|symbol| self.initial_point.contains_symbol(symbol))
            || self.initial_values.iter().any(|value| {
                distinct
                    .iter()
                    .any(|&symbol| symbol != self.epsilon && value.contains_symbol(symbol))
            })
        {
            return Err(AsymptoticsError::InvalidInput(
                "initial point and initial data must be independent of the ODE coordinates",
            ));
        }
        certify_defined(self.initial_point)?;
        self.initial_values
            .iter()
            .map(|value| jet(value, self.epsilon, &Expr::integer(0), order))
            .collect()
    }

    fn solution_jet(
        &self,
        candidate: &Expr,
        initial: &[Vec<Expr>],
        order: usize,
    ) -> Result<Vec<Expr>> {
        if candidate.contains_symbol(self.epsilon)
            || self
                .coordinates
                .iter()
                .any(|symbol| candidate.contains_symbol(symbol))
        {
            return Err(AsymptoticsError::InvalidInput(
                "ODE coefficients cannot depend on epsilon or placeholder jets",
            ));
        }
        let mut derivatives = vec![candidate.clone()];
        let mut current = candidate.clone();
        for values in initial {
            let residual = at(&current, self.independent, self.initial_point)? - &values[order];
            certify_defined(&residual)?;
            require_zero(
                &residual,
                "ODE coefficient does not satisfy its initial jet",
            )?;
            current = derivative(&current, self.independent)?;
            derivatives.push(current.clone());
        }
        Ok(derivatives)
    }

    fn compose(&self, residual: &Expr, jets: &[Expr]) -> Result<Expr> {
        let replacements = self
            .coordinates
            .iter()
            .map(Expr::from)
            .zip(jets.iter().cloned())
            .collect();
        Ok(substitute(residual, &replacements)?)
    }

    fn verify_residual(&self, residual: &Expr) -> Result<()> {
        certify_defined(&at(residual, self.independent, self.initial_point)?)?;
        require_zero(residual, "ODE coefficient residual could not be verified")
    }
}

fn certify_defined(value: &Expr) -> Result<()> {
    let assumptions = Assumptions::new();
    if value
        .domain_conditions()
        .iter()
        .any(|condition| assumptions.decide_domain_condition(condition) != PredicateDecision::True)
    {
        return Err(AsymptoticsError::Unverified(
            "domain conditions at the expansion point",
        ));
    }
    Ok(())
}

fn require_zero(value: &Expr, context: &'static str) -> Result<()> {
    match decide_equivalence(&normalize(value), &Expr::integer(0)) {
        EquivalenceOutcome::Equivalent => Ok(()),
        _ => Err(AsymptoticsError::Unverified(context)),
    }
}

fn require_nonzero(value: &Expr, context: &'static str) -> Result<()> {
    match Assumptions::new().decide_guard(&Predicate::not_equal(value.clone(), Expr::integer(0))) {
        GuardResult::True => Ok(()),
        GuardResult::False => Err(AsymptoticsError::Degenerate(context)),
        GuardResult::Unknown => Err(AsymptoticsError::Unverified(context)),
    }
}

struct NewtonPoint {
    slope: BigRational,
    offset: BigRational,
    terms: Vec<Expr>,
}

impl NewtonPoint {
    fn balance_with(&self, right: &Self) -> BigRational {
        (&self.offset - &right.offset) / (&right.slope - &self.slope)
    }

    fn exponent(&self, alpha: &BigRational) -> BigRational {
        &self.offset + &self.slope * alpha
    }
}

fn newton_faces(points: impl Iterator<Item = NewtonPoint>) -> Vec<DominantBalance> {
    let mut hull: Vec<NewtonPoint> = Vec::new();
    for point in points {
        if hull.last().is_some_and(|last| last.slope == point.slope) {
            continue; // At fixed slope, only the lowest offset can be minimal.
        }
        while let [.., left, right] = hull.as_slice() {
            let alpha = left.balance_with(&point);
            if right.exponent(&alpha) <= left.exponent(&alpha) {
                break;
            }
            hull.pop();
        }
        hull.push(point);
    }
    let mut balances = Vec::new();
    let mut start = 0;
    while let Some(right) = hull.get(start + 1) {
        let alpha = hull[start].balance_with(right);
        let exponent = right.exponent(&alpha);
        let end = start
            + 2
            + hull[start + 2..]
                .iter()
                .take_while(|point| point.exponent(&alpha) == exponent)
                .count();
        balances.push(DominantBalance {
            scale_power: alpha,
            epsilon_power: exponent,
            leading: Expr::add(
                hull[start..end]
                    .iter()
                    .flat_map(|point| point.terms.iter().cloned()),
            ),
        });
        start = end - 1;
    }
    balances.reverse();
    balances
}

#[cfg(test)]
#[path = "perturbation_tests.rs"]
mod tests;
