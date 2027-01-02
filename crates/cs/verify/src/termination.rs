//! Ranking proofs over a real-valued pre-state domain and polynomial updates.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::Polynomial;
use symrs::math::real_geometry::GeometryError;
use symrs::math::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
};
use thiserror::Error;

use crate::polynomial::{ExpansionError, PolynomialLimits, Work};
use crate::smt::{Formula, Model, RelationOp, SmtLimits, SmtResult, SmtUnknown, solve_under};
use crate::transition::{Transition, TransitionError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankingObligation {
    Nonnegative,
    UnitDecrease,
}

#[derive(Debug)]
pub enum RankingResult {
    Verified,
    Counterexample {
        obligation: RankingObligation,
        model: Model,
    },
    Unknown {
        obligation: RankingObligation,
        reason: SmtUnknown,
    },
}

#[derive(Debug, Error)]
pub enum RankingError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(
        "linear ranking synthesis requires a conjunction of affine equalities and inequalities"
    )]
    NonAffineDomain,
    #[error("linear ranking synthesis requires affine updates")]
    NonAffineUpdate,
    #[error("ranking linear program violated its certificate contract")]
    Certificate,
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
    #[error(transparent)]
    Transition(#[from] TransitionError),
    #[error(transparent)]
    LinearProgram(#[from] LinearProgramError),
}

impl Transition {
    /// Checks nonnegativity and unit decrease of a ranking on the given domain.
    pub fn verify_ranking(
        &self,
        domain: &Formula,
        ranking: &Polynomial,
    ) -> Result<RankingResult, RankingError> {
        self.verify_ranking_with_limits(
            domain,
            ranking,
            PolynomialLimits::default(),
            SmtLimits::default(),
        )
    }

    /// Proves `R >= 0` and `R ∘ F <= R - 1` wherever `domain` (typically guard
    /// conjoined with a separately verified invariant) holds.
    pub fn verify_ranking_with_limits(
        &self,
        domain: &Formula,
        ranking: &Polynomial,
        polynomial_limits: PolynomialLimits,
        smt_limits: SmtLimits,
    ) -> Result<RankingResult, RankingError> {
        symrs_core::check_cancelled()?;
        let mut work = Work::new(polynomial_limits);
        let image = self.compose(ranking, &mut work)?;
        let decrease = work.sub(ranking, &image)?;
        let margin = work.sub(&decrease, &Polynomial::one())?;
        let tests = [
            (RankingObligation::Nonnegative, ranking.clone()),
            (RankingObligation::UnitDecrease, margin),
        ];
        let mut unknown = None;
        for (obligation, polynomial) in tests {
            let violation = Formula::atom(polynomial, RelationOp::Lt);
            match solve_under(domain, &violation, smt_limits) {
                SmtResult::Sat(model) => {
                    return Ok(RankingResult::Counterexample { obligation, model });
                }
                SmtResult::Unsat => {}
                SmtResult::Unknown(SmtUnknown::Theory(GeometryError::Cancelled(error))) => {
                    return Err(RankingError::Cancelled(error));
                }
                SmtResult::Unknown(reason) => {
                    unknown.get_or_insert(RankingResult::Unknown { obligation, reason });
                }
            }
        }
        Ok(unknown.unwrap_or(RankingResult::Verified))
    }

    /// Finds an affine ranking on a domain given by a conjunction of affine comparisons.
    pub fn synthesize_linear_ranking(
        &self,
        domain: &Formula,
    ) -> Result<Option<Polynomial>, RankingError> {
        self.synthesize_linear_ranking_with_limits(
            domain,
            PolynomialLimits::default(),
            LinearProgramLimits::default(),
        )
    }

    /// Finds an affine ranking by exact Farkas certificates, or returns `None`
    /// when no affine ranking with unit decrease exists on the given domain.
    /// The domain must be a conjunction of affine comparisons (not disequality).
    /// An empty domain admits the zero ranking. Nonempty strict domains use the
    /// closure for affine, non-strict ranking obligations.
    pub fn synthesize_linear_ranking_with_limits(
        &self,
        domain: &Formula,
        polynomial_limits: PolynomialLimits,
        lp_limits: LinearProgramLimits,
    ) -> Result<Option<Polynomial>, RankingError> {
        symrs_core::check_cancelled()?;
        let mut work = Work::new(polynomial_limits);
        if !self.is_affine(&mut work)? {
            return Err(RankingError::NonAffineUpdate);
        }
        let mut halfspaces = Vec::new();
        self.collect_ranking_halfspaces(domain, &mut work, &mut halfspaces)?;
        if !halfspaces.is_empty() {
            let columns = self
                .dimension()
                .saturating_mul(2)
                .saturating_add(halfspaces.len())
                .saturating_add(2);
            lp_limits.check_dimensions(columns, halfspaces.len() + 1)?;
        }
        work.charge(halfspaces.len().saturating_mul(self.dimension() + 1))?;
        let rows = halfspaces
            .iter()
            .map(|(p, _)| {
                symrs_core::check_cancelled()?;
                self.affine_coefficients(p)
                    .ok_or(RankingError::NonAffineDomain)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !has_points(&halfspaces, &rows, self.dimension(), lp_limits, &mut work)? {
            return Ok(Some(Polynomial::zero()));
        }
        let Some(point) = self.farkas_multipliers(&halfspaces, &rows, lp_limits, &mut work)? else {
            return Ok(None);
        };
        let mut ranking = Polynomial::zero();
        for ((halfspace, _), multiplier) in halfspaces.iter().zip(point) {
            symrs_core::check_cancelled()?;
            if !multiplier.is_zero() {
                let term = work.scale(halfspace, multiplier)?;
                ranking = work.add(&ranking, &term)?;
            }
        }
        Ok(Some(ranking))
    }

    fn collect_ranking_halfspaces(
        &self,
        formula: &Formula,
        work: &mut Work,
        out: &mut Vec<(Polynomial, bool)>,
    ) -> Result<(), RankingError> {
        let mut pending = vec![formula];
        while let Some(formula) = pending.pop() {
            work.charge(1)?;
            match formula {
                Formula::True => {}
                Formula::False => {
                    out.push((work.scale(&Polynomial::one(), -BigRational::one())?, false))
                }
                Formula::And(children) => {
                    pending.extend(children.iter().rev());
                }
                Formula::Atom(p, relation) => {
                    self.validate_ring(p.variables())?;
                    work.validate(p)?;
                    match relation {
                        RelationOp::Ge | RelationOp::Gt => {
                            out.push((p.clone(), *relation == RelationOp::Gt))
                        }
                        RelationOp::Le | RelationOp::Lt => out.push((
                            work.scale(p, -BigRational::one())?,
                            *relation == RelationOp::Lt,
                        )),
                        RelationOp::Eq => {
                            out.push((p.clone(), false));
                            out.push((work.scale(p, -BigRational::one())?, false));
                        }
                        RelationOp::Ne => return Err(RankingError::NonAffineDomain),
                    }
                }
                _ => return Err(RankingError::NonAffineDomain),
            }
        }
        Ok(())
    }

    fn farkas_multipliers(
        &self,
        halfspaces: &[(Polynomial, bool)],
        rows: &[Vec<BigRational>],
        limits: LinearProgramLimits,
        work: &mut Work,
    ) -> Result<Option<Vec<BigRational>>, RankingError> {
        let m = halfspaces.len();
        let columns = m.saturating_mul(2).saturating_add(1);
        limits.check_dimensions(columns, self.dimension() + 1)?;
        work.charge((self.dimension() + 1).saturating_mul(columns))?;
        // R = μ·g, R - R∘F - 1 = ν·g + ν₀ with all multipliers nonnegative.
        let mut matrix = vec![vec![BigRational::zero(); columns]; self.dimension() + 1];
        for (j, ((p, _), pre)) in halfspaces.iter().zip(rows).enumerate() {
            symrs_core::check_cancelled()?;
            let image = self.compose(p, work)?;
            let post = self
                .affine_coefficients(&image)
                .ok_or(RankingError::NonAffineUpdate)?;
            for (i, row) in matrix.iter_mut().enumerate() {
                row[j] = &pre[i] - &post[i];
                row[j + m] = -&pre[i];
            }
        }
        matrix[0][columns - 1] = -BigRational::one();
        let mut rhs = vec![BigRational::zero(); matrix.len()];
        rhs[0] = BigRational::one();
        certified_lp(matrix, rhs, vec![BigRational::zero(); columns], limits)
    }
}

/// Proves `R >= 0` and `R ∘ F <= R - 1` wherever `domain` (typically guard
/// conjoined with a separately verified invariant) holds.
pub fn verify_ranking_function(
    domain: &Formula,
    transition: &Transition,
    ranking: &Polynomial,
    polynomial_limits: PolynomialLimits,
    smt_limits: SmtLimits,
) -> Result<RankingResult, RankingError> {
    transition.verify_ranking_with_limits(domain, ranking, polynomial_limits, smt_limits)
}

/// Finds an affine ranking by exact Farkas certificates, or returns `None`
/// when no affine ranking with unit decrease exists on the given domain.
/// The domain must be a conjunction of affine comparisons (not disequality).
/// An empty domain admits the zero ranking. Nonempty strict domains use the
/// closure for affine, non-strict ranking obligations.
pub fn synthesize_linear_ranking(
    domain: &Formula,
    transition: &Transition,
    polynomial_limits: PolynomialLimits,
    lp_limits: LinearProgramLimits,
) -> Result<Option<Polynomial>, RankingError> {
    transition.synthesize_linear_ranking_with_limits(domain, polynomial_limits, lp_limits)
}

fn has_points(
    halfspaces: &[(Polynomial, bool)],
    rows: &[Vec<BigRational>],
    state_variables: usize,
    limits: LinearProgramLimits,
    work: &mut Work,
) -> Result<bool, RankingError> {
    if halfspaces.is_empty() {
        return Ok(true);
    }
    // Strict feasibility uses a common positive slack t, capped at one.
    let t = state_variables.saturating_mul(2);
    let columns = t.saturating_add(halfspaces.len()).saturating_add(2);
    work.charge((rows.len() + 1).saturating_mul(columns))?;
    let mut matrix = Vec::new();
    let mut rhs = Vec::new();
    for (i, (coefficients, (_, strict))) in rows.iter().zip(halfspaces).enumerate() {
        symrs_core::check_cancelled()?;
        let mut row = vec![BigRational::zero(); columns];
        for (j, value) in coefficients[1..].iter().enumerate() {
            row[j] = value.clone();
            row[state_variables + j] = -value;
        }
        if *strict {
            row[t] = -BigRational::one();
        }
        row[t + 1 + i] = -BigRational::one();
        matrix.push(row);
        rhs.push(-&coefficients[0]);
    }
    let mut cap = vec![BigRational::zero(); columns];
    cap[t] = BigRational::one();
    cap[columns - 1] = BigRational::one();
    matrix.push(cap);
    rhs.push(BigRational::one());
    let mut objective = vec![BigRational::zero(); columns];
    objective[t] = BigRational::one();
    let outcome = certified_lp(matrix, rhs, objective, limits)?;
    Ok(outcome.is_some_and(|point| !point[t].is_zero()))
}

fn certified_lp(
    matrix: Vec<Vec<BigRational>>,
    rhs: Vec<BigRational>,
    objective: Vec<BigRational>,
    limits: LinearProgramLimits,
) -> Result<Option<Vec<BigRational>>, RankingError> {
    symrs_core::check_cancelled()?;
    let lp = StandardFormLinearProgram::new(matrix, rhs, objective)?;
    let outcome = lp.solve_with_limits(limits)?;
    if !lp.verify_outcome_with_limits(&outcome, limits)? {
        return Err(RankingError::Certificate);
    }
    match outcome {
        LinearProgramOutcome::Optimal(certificate) => Ok(Some(certificate.primal)),
        LinearProgramOutcome::Infeasible(_) => Ok(None),
        LinearProgramOutcome::Unbounded(_) => Err(RankingError::Certificate),
    }
}

#[cfg(test)]
mod tests {
    use symrs::Expr;

    use super::*;
    use crate::test_support::{n, names, p, pow, sub, v};

    #[test]
    fn ranking_search_checks_dimensions_and_cancellation_before_allocating() {
        let [x] = names(["x"]);
        let transition = Transition::new([x.clone()], [(x, p(sub(v("x"), n(1))))]).unwrap();
        let domain = (0..160).fold(Formula::atom(p(v("x")), RelationOp::Ge), |node, _| {
            Formula::And(vec![node])
        });
        let synthesize = |limits| {
            transition.synthesize_linear_ranking_with_limits(
                &domain,
                PolynomialLimits::unbounded(),
                limits,
            )
        };
        let limits = LinearProgramLimits::unbounded();
        assert!(matches!(
            synthesize(limits.with_max_variables(1)),
            Err(RankingError::LinearProgram(_))
        ));
        assert!(synthesize(limits).unwrap().is_some());
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                synthesize(limits),
                Err(RankingError::Cancelled(_))
            ))
        });
    }

    #[test]
    fn farkas_synthesizes_and_smt_certifies_a_parameterized_linear_ranking() {
        let [x, y] = names(["x", "y"]);
        let transition = Transition::new([x.clone(), y], [(x, p(sub(v("x"), v("y"))))]).unwrap();
        let domain = Formula::And(vec![
            Formula::atom(p(v("x")), RelationOp::Gt),
            Formula::atom(p(sub(v("y"), n(1))), RelationOp::Ge),
        ]);
        let ranking = transition
            .synthesize_linear_ranking(&domain)
            .unwrap()
            .unwrap();
        let result = transition.verify_ranking(&domain, &ranking).unwrap();
        assert!(matches!(result, RankingResult::Verified), "{result:?}");
    }

    #[test]
    fn synthesis_distinguishes_empty_strict_guards_from_no_uniform_ranking() {
        let [x] = names(["x"]);
        let halves = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
        let transition =
            Transition::new([x.clone()], [(x, p(Expr::mul([v("x"), halves])))]).unwrap();
        let positive = Formula::atom(p(v("x")), RelationOp::Gt);
        let empty = Formula::And(vec![
            positive.clone(),
            Formula::atom(p(v("x")), RelationOp::Le),
        ]);
        let polynomial = PolynomialLimits::default();
        let lp = LinearProgramLimits::default();
        assert!(
            synthesize_linear_ranking(&positive, &transition, polynomial, lp)
                .unwrap()
                .is_none()
        );
        let rank = synthesize_linear_ranking(&empty, &transition, polynomial, lp)
            .unwrap()
            .unwrap();
        assert!(rank.is_zero());
    }

    #[test]
    fn verifies_nonlinear_rank_on_a_nonlinear_polynomial_update() {
        let [x] = names(["x"]);
        let square = pow(v("x"), 2);
        let transition = Transition::new([x.clone()], [(x, p(sub(square.clone(), n(2))))]).unwrap();
        let domain = Formula::And(vec![
            Formula::atom(p(sub(square.clone(), n(2))), RelationOp::Ge),
            Formula::atom(p(sub(square.clone(), n(3))), RelationOp::Le),
        ]);
        let polynomial = PolynomialLimits::default();
        let smt = SmtLimits::default();
        let valid =
            verify_ranking_function(&domain, &transition, &p(square), polynomial, smt).unwrap();
        assert!(matches!(valid, RankingResult::Verified), "{valid:?}");
        let invalid =
            verify_ranking_function(&domain, &transition, &p(v("x")), polynomial, smt).unwrap();
        let RankingResult::Counterexample {
            obligation: RankingObligation::Nonnegative,
            model,
        } = invalid
        else {
            panic!("{invalid:?}");
        };
        assert!(model.satisfies(&domain, smt).unwrap());
        assert!(
            model
                .satisfies(&Formula::atom(p(v("x")), RelationOp::Lt), smt)
                .unwrap()
        );
    }
}
