//! Exact linear and metric inequality provers for spectral geometry.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
};
use symrs::{Expr, Polynomial, Symbol};
use symrs_verify::certificates::{
    PositivstellensatzSosCertificate, ProofCertificate, verify_certificate,
};
use symrs_verify::smt::{
    Model, RelationOp, SmtBackend, SmtFormula, SmtLimits, SmtResult, SmtSolver,
};

use super::ir::{
    AxiomId, AxiomProfile, LinearSpectralExpr, MAX_SUPPORTED_SITES, SpectralGeomLimits, full_mask,
    mask_vertices, pair_mask, subset_symbol, subsets_ge2,
};
use crate::{Result, TcsError};

/// A named premise `lhs <= rhs` or `lhs == rhs`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearConstraintMeta {
    pub axiom: AxiomId,
    pub label: String,
    pub lhs: LinearSpectralExpr,
    pub rhs: BigRational,
    pub is_equality: bool,
}

/// Exact Farkas proof on the recorded premises and nonnegative subset values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DualLpCertificate {
    pub site_count: usize,
    pub axiom_profile: AxiomProfile,
    pub target: LinearSpectralExpr,
    pub claimed_upper_bound: BigRational,
    pub tight_lp_bound: BigRational,
    pub multipliers: Vec<(LinearConstraintMeta, BigRational)>,
    pub slack_weights: BTreeMap<u16, BigRational>,
    claim_gap: BigRational,
    extra_constraints: Vec<LinearConstraintMeta>,
}

impl DualLpCertificate {
    /// Caller-supplied premises, recorded separately from generated profile axioms.
    pub fn extra_constraints(&self) -> &[LinearConstraintMeta] {
        &self.extra_constraints
    }

    /// Replays `tight - target = sum y_i (rhs_i - lhs_i) + sum s_S delta_S`.
    pub fn verify(&self) -> Result<()> {
        let invalid = TcsError::InvalidCertificate("spectral Farkas identity");
        if self.site_count != self.target.site_count()
            || self.claim_gap.is_negative()
            || &self.claimed_upper_bound - &self.tight_lp_bound != self.claim_gap
        {
            return Err(invalid);
        }
        let masks = subsets_ge2(self.site_count);
        if self
            .slack_weights
            .iter()
            .any(|(mask, weight)| weight.is_negative() || masks.binary_search(mask).is_err())
        {
            return Err(invalid);
        }
        let premises = linear_axiom_rows(self.site_count, &self.axiom_profile)?;
        let mut coefficients = self.target.coefficients().clone();
        for (&mask, weight) in &self.slack_weights {
            *coefficients.entry(mask).or_default() += weight;
        }
        let mut bound = self.target.constant().clone();
        for (row, multiplier) in &self.multipliers {
            if multiplier.is_zero()
                || (!row.is_equality && multiplier.is_negative())
                || (!premises.contains(row) && !self.extra_constraints.contains(row))
            {
                return Err(invalid);
            }
            bound += multiplier * (&row.rhs - row.lhs.constant());
            for (&mask, coefficient) in row.lhs.coefficients() {
                *coefficients.entry(mask).or_default() -= multiplier * coefficient;
            }
        }
        if bound != self.tight_lp_bound || coefficients.values().any(|c| !c.is_zero()) {
            return Err(invalid);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LpExtremalWitness {
    pub values: BTreeMap<u16, BigRational>,
    pub objective_value: BigRational,
    pub violated_nonlinear_axioms: Vec<NonlinearViolation>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NonlinearViolation {
    pub axiom: AxiomId,
    pub label: String,
    pub deficit: BigRational,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LinearProofOutcome {
    Proved(Box<DualLpCertificate>),
    NotImpliedByLinearRelaxation(LpExtremalWitness),
}

/// Proves an upper bound or finds a violating point of the linear relaxation.
/// Extra rows are explicit additional hypotheses, not consequences of the profile.
pub fn prove_linear_bound_lp(
    target: &LinearSpectralExpr,
    upper_bound: BigRational,
    profile: &AxiomProfile,
    extra_constraints: &[LinearConstraintMeta],
    limits: SpectralGeomLimits,
) -> Result<LinearProofOutcome> {
    let site_count = target.site_count();
    limits.validate_sites(site_count)?;
    if extra_constraints
        .iter()
        .any(|row| row.lhs.site_count() != site_count)
    {
        return Err(TcsError::InvalidInput(
            "LP premise has a different site count",
        ));
    }
    let masks = subsets_ge2(site_count);
    let rows = linear_axiom_rows(site_count, profile)?;
    let rows = rows
        .into_iter()
        .chain(extra_constraints.iter().cloned())
        .collect::<Vec<_>>();
    let cols = masks.len() + rows.iter().filter(|row| !row.is_equality).count();
    let lp_limits = simplex_limits(rows.len(), cols, limits.max_lp_pivots)?;
    let objective = linear_coefficients(target, &masks);
    let mut slack = masks.len();
    let matrix = rows
        .iter()
        .map(|row| {
            symrs_core::check_cancelled()?;
            let mut coefficients = linear_coefficients(&row.lhs, &masks);
            coefficients.resize(cols, BigRational::zero());
            if !row.is_equality {
                coefficients[slack] = BigRational::one();
                slack += 1;
            }
            Ok(coefficients)
        })
        .collect::<Result<Vec<_>>>()?;
    let rhs = rows
        .iter()
        .map(|row| &row.rhs - row.lhs.constant())
        .collect();
    let mut costs = objective.clone();
    costs.resize(cols, BigRational::zero());
    let lp = StandardFormLinearProgram::new(matrix, rhs, costs)?;
    match verified_simplex(&lp, lp_limits)? {
        LinearProgramOutcome::Optimal(proof) => {
            let tight = &proof.objective_value + target.constant();
            if tight > upper_bound {
                return lp_witness(masks, proof.primal, tight, site_count, profile);
            }
            let multipliers = rows
                .into_iter()
                .zip(proof.boundedness.dual_multipliers)
                .filter(|(_, multiplier)| !multiplier.is_zero())
                .collect::<Vec<_>>();
            let slack_weights = masks
                .into_iter()
                .zip(objective)
                .filter_map(|(mask, cost)| {
                    let slack = multipliers
                        .iter()
                        .filter_map(|(row, y)| row.lhs.coefficients().get(&mask).map(|a| a * y))
                        .sum::<BigRational>()
                        - cost;
                    (!slack.is_zero()).then_some((mask, slack))
                })
                .collect();
            let certificate = DualLpCertificate {
                site_count,
                axiom_profile: profile.clone(),
                target: target.clone(),
                claim_gap: &upper_bound - &tight,
                claimed_upper_bound: upper_bound,
                tight_lp_bound: tight,
                multipliers,
                slack_weights,
                extra_constraints: extra_constraints.to_vec(),
            };
            certificate.verify()?;
            Ok(LinearProofOutcome::Proved(Box::new(certificate)))
        }
        LinearProgramOutcome::Infeasible(_) => Err(TcsError::InvalidInput(
            "infeasible spectral linear premises",
        )),
        LinearProgramOutcome::Unbounded(ray) => {
            let initial = ray.initial_objective + target.constant();
            let step = ((upper_bound - &initial) / &ray.objective_improvement)
                .max(BigRational::zero())
                + BigRational::one();
            let point = ray
                .feasible_point
                .into_iter()
                .zip(ray.improving_ray)
                .map(|(value, direction)| value + &step * direction)
                .collect();
            lp_witness(
                masks,
                point,
                initial + step * ray.objective_improvement,
                site_count,
                profile,
            )
        }
    }
}

fn linear_coefficients(expr: &LinearSpectralExpr, masks: &[u16]) -> Vec<BigRational> {
    masks
        .iter()
        .map(|mask| expr.coefficients().get(mask).cloned().unwrap_or_default())
        .collect()
}

fn simplex_limits(rows: usize, cols: usize, max_pivots: usize) -> Result<LinearProgramLimits> {
    // The tableau includes one artificial column per row during phase I.
    let cells = rows
        .checked_add(1)
        .and_then(|r| cols.checked_add(r).and_then(|c| r.checked_mul(c)))
        .filter(|&cells| std::alloc::Layout::array::<BigRational>(cells).is_ok())
        .ok_or(TcsError::LimitExceeded("spectral LP tableau"))?;
    Ok(LinearProgramLimits {
        max_variables: cols,
        max_constraints: rows,
        max_pivots,
        max_tableau_cells: cells,
        ..LinearProgramLimits::default()
    })
}

fn verified_simplex(
    lp: &StandardFormLinearProgram,
    limits: LinearProgramLimits,
) -> Result<LinearProgramOutcome> {
    let outcome = lp.solve_with_limits(limits)?;
    if !lp.verify_outcome_with_limits(&outcome, limits)? {
        return Err(TcsError::InvalidCertificate("spectral simplex outcome"));
    }
    Ok(outcome)
}

fn linear_axiom_rows(
    site_count: usize,
    profile: &AxiomProfile,
) -> Result<Vec<LinearConstraintMeta>> {
    let mut rows = Vec::new();
    let subsets = subsets_ge2(site_count);
    let full = full_mask(site_count);
    let mut push = |axiom, label, terms: &[(u16, i64)], rhs, is_equality| -> Result<()> {
        symrs_core::check_cancelled()?;
        let lhs = LinearSpectralExpr::new(
            site_count,
            terms
                .iter()
                .map(|&(mask, c)| (mask_vertices(mask), rational(c))),
            BigRational::zero(),
        )
        .expect("generated spectral row uses valid subsets");
        rows.push(LinearConstraintMeta {
            axiom,
            label,
            lhs,
            rhs,
            is_equality,
        });
        Ok(())
    };
    use AxiomId::*;
    if profile.contains(Normalization) {
        push(
            Normalization,
            format!("norm({}=1)", subset_label(full)),
            &[(full, 1)],
            rational(1),
            true,
        )?;
    }
    if profile.contains(SubsetMonotonicity) {
        for &lower in &subsets {
            for vertex in mask_vertices(full ^ lower) {
                let upper = lower | 1 << vertex;
                push(
                    SubsetMonotonicity,
                    format!("mono({} <= {})", subset_label(lower), subset_label(upper)),
                    &[(lower, 1), (upper, -1)],
                    rational(0),
                    false,
                )?;
            }
        }
    }
    for triple in subsets.iter().filter(|m| m.count_ones() == 3) {
        let vertices = mask_vertices(*triple);
        let [a, b, c] = vertices.as_slice() else {
            unreachable!("three-site mask")
        };
        if profile.contains(WireTriangleInequality) {
            for (&i, &j, &k) in [(a, b, c), (a, c, b), (b, a, c)] {
                push(
                    WireTriangleInequality,
                    format!("triangle({i},{j},{k})"),
                    &[
                        (pair_mask(i, k), 1),
                        (pair_mask(i, j), -1),
                        (pair_mask(j, k), -1),
                    ],
                    rational(0),
                    false,
                )?;
            }
        }
        if profile.contains(Subadditivity) {
            push(
                Subadditivity,
                format!("strassen_behrend({a},{b},{c})"),
                &[
                    (*triple, 2),
                    (pair_mask(*a, *b), -1),
                    (pair_mask(*b, *c), -1),
                    (pair_mask(*a, *c), -1),
                ],
                rational(0),
                false,
            )?;
        }
        if profile.contains(EuclideanTrianglePerimeter) {
            push(
                EuclideanTrianglePerimeter,
                format!("euclid_tri({a},{b},{c})"),
                &[
                    (*triple, 2),
                    (pair_mask(*a, *b), -1),
                    (pair_mask(*b, *c), -1),
                    (pair_mask(*a, *c), -1),
                ],
                rational(0),
                true,
            )?;
        }
    }
    if profile.contains(Subadditivity) {
        for (i, &a) in subsets.iter().enumerate() {
            symrs_core::check_cancelled()?;
            for &b in &subsets[i + 1..] {
                let overlap = a & b;
                if overlap == 0 || overlap == a || overlap == b {
                    continue;
                }
                // Elementary uncrossings imply the full intersecting inequality by diminishing returns.
                if site_count >= 6
                    && (!(a ^ overlap).is_power_of_two() || !(b ^ overlap).is_power_of_two())
                {
                    continue;
                }
                let mut terms = vec![(a | b, 1), (a, -1), (b, -1)];
                if overlap.count_ones() >= 2 {
                    terms.push((overlap, 1));
                }
                push(
                    Subadditivity,
                    format!("submod({},{})", subset_label(a), subset_label(b)),
                    &terms,
                    rational(0),
                    false,
                )?;
            }
        }
    }
    if profile.contains(FlatteningCutBound) {
        for &mask in subsets.iter().filter(|m| m.count_ones() >= 3) {
            let vertices = mask_vertices(mask);
            for &center in &vertices {
                let mut terms = vec![(mask, 1)];
                terms.extend(
                    vertices
                        .iter()
                        .copied()
                        .filter(|&v| v != center)
                        .map(|v| (pair_mask(center, v), -1)),
                );
                push(
                    FlatteningCutBound,
                    format!("star({center};{})", subset_label(mask)),
                    &terms,
                    rational(0),
                    false,
                )?;
            }
        }
    }
    if site_count == 3 && profile.contains(CalibratedTripod) {
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            push(
                CalibratedTripod,
                format!("tripod({i},{j})"),
                &[(pair_mask(i, j), 1)],
                BigRational::new(3.into(), 4.into()),
                true,
            )?;
        }
    }
    Ok(rows)
}

fn lp_witness(
    masks: Vec<u16>,
    point: Vec<BigRational>,
    objective_value: BigRational,
    site_count: usize,
    profile: &AxiomProfile,
) -> Result<LinearProofOutcome> {
    let values = masks.into_iter().zip(point).collect::<BTreeMap<_, _>>();
    let violated_nonlinear_axioms = nonlinear_violations(site_count, profile, &values)?;
    Ok(LinearProofOutcome::NotImpliedByLinearRelaxation(
        LpExtremalWitness {
            values,
            objective_value,
            violated_nonlinear_axioms,
        },
    ))
}

fn nonlinear_violations(
    site_count: usize,
    profile: &AxiomProfile,
    values: &BTreeMap<u16, BigRational>,
) -> Result<Vec<NonlinearViolation>> {
    if !profile.has_nonlinear_axioms() {
        return Ok(Vec::new());
    }
    let distances = pair_masks(site_count)
        .map(|mask| (subset_symbol(mask), values[&mask].clone()))
        .collect();
    Ok(build_metric_polynomial_axioms(site_count, profile, None)?
        .into_iter()
        .filter(|(id, ..)| id.is_nonlinear())
        .filter_map(|(axiom, label, polynomial, relation)| {
            let value = evaluate_rational(&polynomial, &distances);
            (!relation.holds(value.cmp(&BigRational::zero()))).then(|| NonlinearViolation {
                axiom,
                label,
                deficit: value.abs(),
            })
        })
        .collect())
}

fn subset_label(mask: u16) -> String {
    let vertices = mask_vertices(mask)
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!("{{{vertices}}}")
}

fn rational(number: i64) -> BigRational {
    BigRational::from_integer(number.into())
}

/// A named metric premise whose polynomial is compared to zero.
pub type MetricAxiom = (AxiomId, String, Polynomial, RelationOp);

#[derive(Clone, Debug)]
pub enum NonlinearProofMethod {
    SmtNra(SmtBackend),
    QuadraticLpSos(Vec<(String, BigRational)>),
    PositivstellensatzSos(Box<ProofCertificate>),
}

#[derive(Clone, Debug)]
pub struct NonlinearMetricCertificate {
    pub site_count: usize,
    pub axiom_profile: AxiomProfile,
    pub target_nonnegative: Polynomial,
    pub used_axioms: Vec<(AxiomId, String)>,
    pub method: NonlinearProofMethod,
    pub normalize_edge: Option<(usize, usize)>,
    pub extra_constraints: Vec<(String, Polynomial, RelationOp)>,
    theory_check_limit: usize,
}

impl NonlinearMetricCertificate {
    /// Checks the claim and its premises. An SMT-only result is replayed with the selected backend.
    pub fn verify(&self) -> Result<()> {
        let invalid = TcsError::InvalidCertificate("nonlinear metric proof");
        validate_metric_polynomial(self.site_count, &self.target_nonnegative)
            .map_err(|_| invalid.clone())?;
        validate_gram_dimension(&self.axiom_profile).map_err(|_| invalid.clone())?;
        validate_metric_assumptions(
            self.site_count,
            self.normalize_edge,
            &self.extra_constraints,
        )
        .map_err(|_| invalid.clone())?;
        let replay_error = |error| match error {
            symrs_verify::certificates::CertificateError::Cancelled(e) => TcsError::Cancelled(e),
            _ => invalid.clone(),
        };
        match &self.method {
            NonlinearProofMethod::SmtNra(backend) => {
                let premises = self.premises()?;
                if self.used_axioms != axiom_tags(&premises)
                    || !matches!(
                        solve_metric_query(
                            &self.target_nonnegative,
                            &premises,
                            *backend,
                            self.theory_check_limit
                        )?,
                        SmtResult::Unsat
                    )
                {
                    return Err(invalid);
                }
            }
            NonlinearProofMethod::QuadraticLpSos(weights) => {
                let generators = quadratic_generators(self.site_count, &self.axiom_profile)?;
                let (proof, used) =
                    quadratic_identity(&self.target_nonnegative, &generators, weights)?;
                if self.used_axioms != used {
                    return Err(invalid);
                }
                verify_certificate(&proof).map_err(replay_error)?;
            }
            NonlinearProofMethod::PositivstellensatzSos(proof) => {
                verify_certificate(proof).map_err(replay_error)?;
                let ProofCertificate::PositivstellensatzSos(sos) = proof.as_ref() else {
                    return Err(invalid);
                };
                let used_profile = AxiomProfile::custom(
                    self.axiom_profile.name(),
                    self.used_axioms
                        .iter()
                        .map(|(id, _)| *id)
                        .filter(|id| self.axiom_profile.contains(*id)),
                );
                let premises = metric_premises(
                    self.site_count,
                    &used_profile,
                    self.normalize_edge,
                    &self.extra_constraints,
                )?;
                if !(&sos.target - &self.target_nonnegative).is_zero()
                    || self.used_axioms
                        != sos_assumptions(sos, &premises).ok_or_else(|| invalid.clone())?
                {
                    return Err(invalid);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn premises(&self) -> Result<MetricPremises<'_>> {
        metric_premises(
            self.site_count,
            &self.axiom_profile,
            self.normalize_edge,
            &self.extra_constraints,
        )
    }

    pub(crate) fn quadratic_proof(
        &self,
        weights: &[(String, BigRational)],
    ) -> Result<ProofCertificate> {
        let generators = quadratic_generators(self.site_count, &self.axiom_profile)?;
        quadratic_identity(&self.target_nonnegative, &generators, weights).map(|(proof, _)| proof)
    }
}

#[derive(Clone, Debug)]
pub struct MetricCounterexample {
    /// Exact rationals or isolating-interval RootOf descriptors, indexed by edge mask.
    pub distances: BTreeMap<u16, String>,
    /// Exact target value, possibly expressed in the algebraic distance values.
    pub target_value: String,
}

#[derive(Clone, Debug)]
pub enum MetricProofOutcome {
    Proved(NonlinearMetricCertificate),
    Counterexample(MetricCounterexample),
    Unknown(String),
}

/// Tries the exact quadratic cone before an exact SMT satisfiability query for `target < 0`.
pub fn prove_metric_inequality_smt(
    site_count: usize,
    target_nonnegative: &Polynomial,
    profile: &AxiomProfile,
    normalize_edge: Option<(usize, usize)>,
    extra_constraints: &[(String, Polynomial, RelationOp)],
    backend: SmtBackend,
    limits: SpectralGeomLimits,
) -> Result<MetricProofOutcome> {
    limits.validate_sites(site_count)?;
    validate_metric_polynomial(site_count, target_nonnegative)?;
    validate_gram_dimension(profile)?;
    validate_metric_assumptions(site_count, normalize_edge, extra_constraints)?;
    let certificate = |method, used_axioms| NonlinearMetricCertificate {
        site_count,
        axiom_profile: profile.clone(),
        target_nonnegative: target_nonnegative.clone(),
        used_axioms,
        method,
        normalize_edge,
        extra_constraints: extra_constraints.to_vec(),
        theory_check_limit: limits.max_smt_theory_checks,
    };
    match quadratic_cone(site_count, target_nonnegative, profile, limits) {
        Ok(Some((proof, used))) => {
            let cert = certificate(
                NonlinearProofMethod::PositivstellensatzSos(Box::new(proof)),
                used,
            );
            cert.verify()?;
            return Ok(MetricProofOutcome::Proved(cert));
        }
        Ok(None)
        | Err(
            TcsError::LimitExceeded(_)
            | TcsError::LinearProgram(LinearProgramError::ResourceLimit { .. }),
        ) => {}
        Err(error) => return Err(error),
    }
    let premises = metric_premises(site_count, profile, normalize_edge, extra_constraints)?;
    let outcome = match solve_metric_query(
        target_nonnegative,
        &premises,
        backend,
        limits.max_smt_theory_checks,
    )? {
        SmtResult::Unsat => MetricProofOutcome::Proved(certificate(
            NonlinearProofMethod::SmtNra(backend),
            axiom_tags(&premises),
        )),
        SmtResult::Sat(model) => MetricProofOutcome::Counterexample(metric_counterexample(
            site_count,
            target_nonnegative,
            &model,
        )?),
        SmtResult::Unknown(reason) => MetricProofOutcome::Unknown(reason.to_string()),
    };
    Ok(outcome)
}

/// Finds an independently replayable SOS proof in the cone of quadrilateral axioms and squares.
pub fn prove_quadratic_cat0_inequality_sos(
    site_count: usize,
    target_nonnegative: &Polynomial,
    profile: &AxiomProfile,
    limits: SpectralGeomLimits,
) -> Result<Option<NonlinearMetricCertificate>> {
    limits.validate_sites(site_count)?;
    validate_gram_dimension(profile)?;
    validate_metric_polynomial(site_count, target_nonnegative)?;
    let Some((proof, used_axioms)) =
        quadratic_cone(site_count, target_nonnegative, profile, limits)?
    else {
        return Ok(None);
    };
    let certificate = NonlinearMetricCertificate {
        site_count,
        axiom_profile: profile.clone(),
        target_nonnegative: target_nonnegative.clone(),
        used_axioms,
        method: NonlinearProofMethod::PositivstellensatzSos(Box::new(proof)),
        normalize_edge: None,
        extra_constraints: Vec::new(),
        theory_check_limit: limits.max_smt_theory_checks,
    };
    certificate.verify()?;
    Ok(Some(certificate))
}

pub(crate) type MetricPremises<'a> = (Vec<MetricAxiom>, &'a [(String, Polynomial, RelationOp)]);

fn metric_premises<'a>(
    site_count: usize,
    profile: &AxiomProfile,
    normalize_edge: Option<(usize, usize)>,
    extra_constraints: &'a [(String, Polynomial, RelationOp)],
) -> Result<MetricPremises<'a>> {
    let axioms = build_metric_polynomial_axioms(site_count, profile, normalize_edge)?;
    Ok((axioms, extra_constraints))
}

fn validate_metric_assumptions(
    site_count: usize,
    normalize_edge: Option<(usize, usize)>,
    extra_constraints: &[(String, Polynomial, RelationOp)],
) -> Result<()> {
    validate_normalize_edge(site_count, normalize_edge)?;
    for (_, polynomial, _) in extra_constraints {
        validate_metric_polynomial(site_count, polynomial)?;
    }
    Ok(())
}

fn validate_gram_dimension(profile: &AxiomProfile) -> Result<()> {
    if profile.contains(AxiomId::EuclideanGramPsd(0)) {
        return Err(TcsError::InvalidInput(
            "Euclidean Gram dimension must be positive",
        ));
    }
    Ok(())
}

fn validate_normalize_edge(site_count: usize, edge: Option<(usize, usize)>) -> Result<()> {
    if edge.is_some_and(|(i, j)| i >= site_count || j >= site_count || i == j) {
        return Err(TcsError::InvalidInput("invalid normalizing metric edge"));
    }
    Ok(())
}

fn axiom_tags((axioms, _): &MetricPremises) -> Vec<(AxiomId, String)> {
    axioms
        .iter()
        .map(|(axiom, label, ..)| (*axiom, label.clone()))
        .collect()
}

fn solve_metric_query(
    target: &Polynomial,
    (axioms, extras): &MetricPremises,
    backend: SmtBackend,
    max_theory_checks: usize,
) -> Result<SmtResult> {
    let formula = SmtFormula::and_all(
        axioms
            .iter()
            .map(|(_, _, p, r)| (p, r))
            .chain(extras.iter().map(|(_, p, r)| (p, r)))
            .map(|(p, &r)| SmtFormula::atom(p.clone(), r))
            .chain([SmtFormula::atom(target.clone(), RelationOp::Lt)]),
    );
    let limits = SmtLimits::default().with_max_theory_checks(max_theory_checks);
    let outcome = SmtSolver::new(limits)
        .with_backend(backend)
        .solve(&formula)
        .unwrap_or_else(SmtResult::Unknown);
    match outcome {
        SmtResult::Unknown(symrs_verify::smt::SmtUnknown::Theory(
            symrs::math::real_geometry::GeometryError::Cancelled(e),
        )) => Err(e.into()),
        other => Ok(other),
    }
}

fn metric_counterexample(
    site_count: usize,
    target: &Polynomial,
    model: &Model,
) -> Result<MetricCounterexample> {
    let mut distances = BTreeMap::new();
    let mut rationals = BTreeMap::new();
    let mut exact = BTreeMap::new();
    for mask in pair_masks(site_count) {
        let symbol = subset_symbol(mask);
        let root = model
            .real(&symbol)
            .ok_or(TcsError::InvalidCertificate("SMT model omitted a distance"))?;
        let polynomial = root.defining_polynomial();
        let value = if polynomial.terms().all(|(m, _)| m[0] <= 1) {
            let mut coefficient = [BigRational::zero(), BigRational::zero()];
            for (m, c) in polynomial {
                coefficient[m[0] as usize] = c.clone();
            }
            let value = -&coefficient[0] / &coefficient[1];
            rationals.insert(symbol.clone(), value.clone());
            value.to_string()
        } else {
            root.to_string()
        };
        distances.insert(mask, value.clone());
        exact.insert(symbol, value);
    }
    let target_value = if target.variables().iter().all(|v| rationals.contains_key(v)) {
        evaluate_rational(target, &rationals).to_string()
    } else {
        target
            .terms()
            .map(|(monomial, coefficient)| {
                let powers = target
                    .variables()
                    .iter()
                    .zip(monomial)
                    .filter(|&(_, &p)| p != 0)
                    .map(|(v, p)| format!(" * ({})^{p}", exact[v]))
                    .collect::<String>();
                format!("({coefficient}){powers}")
            })
            .collect::<Vec<_>>()
            .join(" + ")
    };
    Ok(MetricCounterexample {
        distances,
        target_value,
    })
}

fn evaluate_rational(
    polynomial: &Polynomial,
    values: &BTreeMap<Symbol, BigRational>,
) -> BigRational {
    polynomial
        .terms()
        .map(|(monomial, coefficient)| {
            polynomial
                .variables()
                .iter()
                .zip(monomial)
                .filter(|&(_, &exponent)| exponent > 0)
                .fold(coefficient.clone(), |term, (symbol, &exponent)| {
                    let value = &values[symbol];
                    term * BigRational::new(
                        value.numer().pow(exponent),
                        value.denom().pow(exponent),
                    )
                })
        })
        .sum()
}

fn validate_metric_polynomial(site_count: usize, polynomial: &Polynomial) -> Result<()> {
    if !(2..=MAX_SUPPORTED_SITES).contains(&site_count) {
        return Err(TcsError::InvalidInput("invalid metric site count"));
    }
    let symbols = pair_masks(site_count)
        .map(subset_symbol)
        .collect::<BTreeSet<_>>();
    let variables = polynomial.variables();
    if !variables.is_sorted()
        || variables.windows(2).any(|w| w[0] == w[1])
        || variables.iter().any(|v| !symbols.contains(v))
        || polynomial
            .terms()
            .any(|(m, c)| m.len() != variables.len() || c.is_zero() || !c.denom().is_positive())
    {
        return Err(TcsError::InvalidInput(
            "expected a canonical polynomial in site distances",
        ));
    }
    Ok(())
}

/// Builds exact distance axioms; spectral conditions involving higher subsets are not metric premises.
pub fn build_metric_polynomial_axioms(
    site_count: usize,
    profile: &AxiomProfile,
    normalize_edge: Option<(usize, usize)>,
) -> Result<Vec<MetricAxiom>> {
    if !(2..=MAX_SUPPORTED_SITES).contains(&site_count) {
        return Err(TcsError::InvalidInput("invalid metric site count"));
    }
    validate_gram_dimension(profile)?;
    validate_normalize_edge(site_count, normalize_edge)?;
    let distances = pair_masks(site_count)
        .map(|mask| (mask, distance_polynomial(mask)))
        .collect::<BTreeMap<_, _>>();
    let d = |i, j| &distances[&pair_mask(i, j)];
    let squares = distances
        .iter()
        .map(|(&mask, p)| (mask, multiply(p, p)))
        .collect::<BTreeMap<_, _>>();
    let square = |i, j| &squares[&pair_mask(i, j)];
    use AxiomId::*;
    use RelationOp::{Eq, Ge};
    let mut axioms = distances
        .iter()
        .map(|(&mask, p)| {
            (
                NonNegativity,
                format!("nonneg({})", subset_label(mask)),
                p.clone(),
                Ge,
            )
        })
        .collect::<Vec<_>>();
    if let Some((i, j)) = normalize_edge {
        let mask = pair_mask(i, j);
        axioms.push((
            Normalization,
            format!("norm({}=1)", subset_label(mask)),
            &distances[&mask] - Polynomial::one(),
            Eq,
        ));
    }
    let subsets = subsets_ge2(site_count);
    for &mask in &subsets {
        symrs_core::check_cancelled()?;
        match mask.count_ones() {
            3 if profile.contains(WireTriangleInequality) => {
                let vertices = mask_vertices(mask);
                let [a, b, c] = vertices.as_slice() else {
                    unreachable!("three-site mask")
                };
                for (&i, &j, &k) in [(a, b, c), (a, c, b), (b, a, c)] {
                    axioms.push((
                        WireTriangleInequality,
                        format!("triangle({i},{j},{k})"),
                        d(i, j) + d(j, k) - d(i, k),
                        Ge,
                    ));
                }
            }
            4 if profile.contains(Cat0Ptolemy) || profile.contains(Cat0Quad) => {
                let vertices = mask_vertices(mask);
                let [a, b, c, e] = vertices.as_slice() else {
                    unreachable!("four-site mask")
                };
                for (&i, &j, &k, &l) in [(a, b, c, e), (a, b, e, c), (a, c, b, e)] {
                    let cycle = format!("{i},{j},{k},{l}");
                    if profile.contains(Cat0Ptolemy) {
                        let p = multiply(d(i, j), d(k, l)) + multiply(d(i, l), d(j, k))
                            - multiply(d(i, k), d(j, l));
                        axioms.push((Cat0Ptolemy, format!("ptolemy({cycle})"), p, Ge));
                    }
                    if profile.contains(Cat0Quad) {
                        let p = square(i, j) + square(j, k) + square(k, l) + square(l, i)
                            - square(i, k)
                            - square(j, l);
                        axioms.push((Cat0Quad, format!("quad({cycle})"), p, Ge));
                    }
                }
            }
            _ => {}
        }
    }
    let dimensions = profile
        .axioms()
        .iter()
        .filter_map(|&axiom| match axiom {
            EuclideanGramPsd(dim) => Some(dim),
            _ => None,
        })
        .collect::<Vec<_>>();
    if !dimensions.is_empty() {
        let gram = (1..site_count)
            .map(|i| {
                (1..site_count)
                    .map(|j| {
                        let sum = square(0, i) + square(0, j);
                        if i == j { sum } else { sum - square(i, j) }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        append_gram_axioms(&mut axioms, &gram, &dimensions)?;
    }
    Ok(axioms)
}

fn append_gram_axioms(
    axioms: &mut Vec<MetricAxiom>,
    matrix: &[Vec<Polynomial>],
    dimensions: &[usize],
) -> Result<()> {
    // Rank d needs both d+1 and d+2 minors: a zero Schur diagonal alone does not force zero off-diagonals.
    for mask in 1_u16..(1 << matrix.len()) {
        let order = mask.count_ones() as usize;
        let ranks = dimensions
            .iter()
            .copied()
            .filter(|&dim| order <= dim.saturating_add(2))
            .collect::<Vec<_>>();
        if ranks.is_empty() {
            continue;
        }
        let indices = mask_vertices(mask);
        let determinant = principal_determinant(matrix, &indices)?;
        for dim in ranks {
            let relation = if order <= dim {
                RelationOp::Ge
            } else {
                RelationOp::Eq
            };
            axioms.push((
                AxiomId::EuclideanGramPsd(dim),
                format!("gram_{dim}({})", subset_label(mask << 1)),
                determinant.clone(),
                relation,
            ));
        }
    }
    Ok(())
}

fn principal_determinant(matrix: &[Vec<Polynomial>], indices: &[usize]) -> Result<Polynomial> {
    let mut minors = vec![Polynomial::one()];
    for mask in 1_u16..(1 << indices.len()) {
        let cols = mask_vertices(mask);
        let last = cols.len() - 1;
        let mut determinant = Polynomial::zero();
        for (position, col) in cols.into_iter().enumerate() {
            let sub = &minors[usize::from(mask ^ (1 << col))];
            let entry = &matrix[indices[last]][indices[col]];
            symrs_core::check_cancelled()?;
            let term = multiply(sub, entry);
            if (position + last).is_multiple_of(2) {
                determinant += term;
            } else {
                determinant -= term;
            }
        }
        minors.push(determinant);
    }
    Ok(minors.pop().expect("at least the empty minor"))
}

fn pair_masks(site_count: usize) -> impl Iterator<Item = u16> {
    (0..site_count).flat_map(move |i| (i + 1..site_count).map(move |j| pair_mask(i, j)))
}

fn distance_polynomial(mask: u16) -> Polynomial {
    Polynomial::from_expr(&Expr::symbol(subset_symbol(mask))).expect("symbol is polynomial")
}

fn multiply(a: &Polynomial, b: &Polynomial) -> Polynomial {
    a.mul(b).expect("bounded-degree metric product")
}

enum QuadraticGenerator {
    Axiom(String, Polynomial),
    Square(String, Polynomial),
}

impl QuadraticGenerator {
    fn label(&self) -> &str {
        match self {
            Self::Axiom(label, _) | Self::Square(label, _) => label,
        }
    }
}

fn quadratic_generators(
    site_count: usize,
    profile: &AxiomProfile,
) -> Result<Vec<QuadraticGenerator>> {
    let quad = AxiomId::Cat0Quad;
    let quad_profile =
        AxiomProfile::custom("quadratic cone", profile.contains(quad).then_some(quad));
    let axioms = build_metric_polynomial_axioms(site_count, &quad_profile, None)?;
    Ok(axioms
        .into_iter()
        .filter(|(id, ..)| *id == quad)
        .map(|(_, label, poly, _)| QuadraticGenerator::Axiom(label, poly))
        .chain(pair_masks(site_count).map(|mask| {
            QuadraticGenerator::Square(
                format!("square({})", subset_symbol(mask).name()),
                distance_polynomial(mask),
            )
        }))
        .collect())
}

type MetricSosProof = (ProofCertificate, Vec<(AxiomId, String)>);

fn quadratic_cone(
    site_count: usize,
    target: &Polynomial,
    profile: &AxiomProfile,
    limits: SpectralGeomLimits,
) -> Result<Option<MetricSosProof>> {
    let Some(target_coefficients) = square_coefficients(target) else {
        return Ok(None);
    };
    let generators = quadratic_generators(site_count, profile)?;
    let symbols = pair_masks(site_count)
        .map(subset_symbol)
        .collect::<Vec<_>>();
    let rows = symbols.len();
    let cols = generators.len();
    let lp_limits = simplex_limits(rows, cols, limits.max_lp_pivots)?;
    let mut matrix = vec![vec![BigRational::zero(); cols]; rows];
    for (col, generator) in generators.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let coefficients = match generator {
            QuadraticGenerator::Axiom(_, p) => {
                square_coefficients(p).expect("quadrilateral is diagonal quadratic")
            }
            QuadraticGenerator::Square(_, p) => {
                BTreeMap::from([(p.variables()[0].clone(), BigRational::one())])
            }
        };
        for (row, symbol) in symbols.iter().enumerate() {
            if let Some(c) = coefficients.get(symbol) {
                matrix[row][col] = c.clone();
            }
        }
    }
    let rhs = symbols
        .iter()
        .map(|symbol| target_coefficients.get(symbol).cloned().unwrap_or_default())
        .collect();
    let lp = StandardFormLinearProgram::new(matrix, rhs, vec![BigRational::zero(); cols])?;
    let weights = match verified_simplex(&lp, lp_limits)? {
        LinearProgramOutcome::Optimal(proof) => proof.primal,
        LinearProgramOutcome::Infeasible(_) => return Ok(None),
        LinearProgramOutcome::Unbounded(_) => {
            return Err(TcsError::InvalidCertificate(
                "zero-objective cone LP unbounded",
            ));
        }
    };
    let weights = generators
        .iter()
        .zip(weights)
        .filter(|(_, c)| c.is_positive())
        .map(|(generator, c)| (generator.label().to_owned(), c))
        .collect::<Vec<_>>();
    quadratic_identity(target, &generators, &weights).map(Some)
}

fn square_coefficients(polynomial: &Polynomial) -> Option<BTreeMap<Symbol, BigRational>> {
    polynomial
        .terms()
        .map(|(monomial, coefficient)| {
            let mut support = polynomial
                .variables()
                .iter()
                .zip(monomial)
                .filter(|&(_, &p)| p != 0);
            let (symbol, &2) = support.next()? else {
                return None;
            };
            support
                .next()
                .is_none()
                .then(|| (symbol.clone(), coefficient.clone()))
        })
        .collect()
}

fn quadratic_identity(
    target: &Polynomial,
    generators: &[QuadraticGenerator],
    weights: &[(String, BigRational)],
) -> Result<MetricSosProof> {
    let invalid = TcsError::InvalidCertificate("quadratic cone multiplier");
    let candidates = generators
        .iter()
        .map(|generator| (generator.label(), generator))
        .collect::<BTreeMap<_, _>>();
    let mut used = Vec::new();
    let mut proof = PositivstellensatzSosCertificate {
        target: target.clone(),
        squares: Vec::new(),
        inequalities: Vec::new(),
        products: Vec::new(),
        equalities: Vec::new(),
    };
    for (label, weight) in weights {
        if !weight.is_positive() {
            return Err(invalid);
        }
        match candidates
            .get(label.as_str())
            .ok_or_else(|| invalid.clone())?
        {
            QuadraticGenerator::Axiom(_, p) => {
                proof
                    .inequalities
                    .push((p.clone(), vec![(weight.clone(), Polynomial::one())]));
                used.push((AxiomId::Cat0Quad, label.clone()));
            }
            QuadraticGenerator::Square(_, p) => proof.squares.push((weight.clone(), p.clone())),
        }
    }
    Ok((ProofCertificate::PositivstellensatzSos(proof), used))
}

fn sos_assumptions(
    proof: &PositivstellensatzSosCertificate,
    (axioms, extras): &MetricPremises,
) -> Option<Vec<(AxiomId, String)>> {
    let constraints = proof
        .inequalities
        .iter()
        .map(|(p, _)| (p, RelationOp::Ge))
        .chain(proof.equalities.iter().map(|(p, _)| (p, RelationOp::Eq)));
    let mut used = Vec::new();
    for (p, relation) in constraints {
        if let Some((id, label, ..)) = axioms
            .iter()
            .find(|(_, _, q, r)| *r == relation && (p - q).is_zero())
        {
            used.push((*id, label.clone()));
        } else if !extras
            .iter()
            .any(|(_, q, r)| *r == relation && (p - q).is_zero())
        {
            return None;
        }
    }
    Some(used)
}

#[derive(Clone, Debug)]
pub enum CegarOutcome {
    Proved(Box<DualLpCertificate>),
    Separated {
        witness: LpExtremalWitness,
        /// An SMT result for the distance-only projection, not a reconstruction of omitted subset values.
        metric_outcome: Option<Box<MetricProofOutcome>>,
    },
}

/// Separates an LP extremum with exact nonlinear deficits; distance-only goals can escalate to SMT.
pub fn prove_linear_or_separate_cegar(
    target: &LinearSpectralExpr,
    upper_bound: BigRational,
    profile: &AxiomProfile,
    limits: SpectralGeomLimits,
) -> Result<CegarOutcome> {
    let outcome = prove_linear_bound_lp(target, upper_bound.clone(), profile, &[], limits)?;
    let mut witness = match outcome {
        LinearProofOutcome::Proved(certificate) => return Ok(CegarOutcome::Proved(certificate)),
        LinearProofOutcome::NotImpliedByLinearRelaxation(witness) => witness,
    };
    if profile.has_nonlinear_axioms() && witness.violated_nonlinear_axioms.is_empty() {
        separate_symmetric_midpoints(target, profile, &mut witness)?;
    }
    // A violated polynomial does not generally define a sound tangent half-space.
    let metric_outcome = if witness.violated_nonlinear_axioms.is_empty()
        || target
            .coefficients()
            .keys()
            .any(|mask| mask.count_ones() != 2)
    {
        None
    } else {
        let site_count = target.site_count();
        let bound = Expr::from_normalized_rational(upper_bound) - target.to_expr();
        let bound =
            Polynomial::from_expr(&bound).expect("distance-only linear target is polynomial");
        let extras = metric_projection(site_count, profile)?;
        Some(Box::new(prove_metric_inequality_smt(
            site_count,
            &bound,
            profile,
            None,
            &extras,
            SmtBackend::Nlsat,
            limits,
        )?))
    };
    Ok(CegarOutcome::Separated {
        witness,
        metric_outcome,
    })
}

fn separate_symmetric_midpoints(
    target: &LinearSpectralExpr,
    profile: &AxiomProfile,
    witness: &mut LpExtremalWitness,
) -> Result<()> {
    // A site transposition preserving the target also preserves its LP face. Its midpoint
    // can expose a nonlinear violation even if both endpoints satisfy the metric axioms.
    let site_count = target.site_count();
    for i in 0..site_count {
        for j in i + 1..site_count {
            let exchange = pair_mask(i, j);
            let transpose = |mask: u16| {
                if (mask & exchange).is_power_of_two() {
                    mask ^ exchange
                } else {
                    mask
                }
            };
            let coefficients = target.coefficients();
            if coefficients
                .iter()
                .any(|(&mask, c)| coefficients.get(&transpose(mask)) != Some(c))
            {
                continue;
            }
            let midpoint = witness
                .values
                .iter()
                .map(|(&mask, value)| {
                    (
                        mask,
                        (value + &witness.values[&transpose(mask)]) / rational(2),
                    )
                })
                .collect();
            let violations = nonlinear_violations(site_count, profile, &midpoint)?;
            if !violations.is_empty() {
                witness.values = midpoint;
                witness.violated_nonlinear_axioms = violations;
                return Ok(());
            }
        }
    }
    Ok(())
}

fn metric_projection(
    site_count: usize,
    profile: &AxiomProfile,
) -> Result<Vec<(String, Polynomial, RelationOp)>> {
    let full = full_mask(site_count);
    let fix_full = profile.contains(AxiomId::Normalization);
    let mut premises = Vec::new();
    for row in linear_axiom_rows(site_count, profile)? {
        if row.axiom == AxiomId::WireTriangleInequality {
            continue;
        }
        if row
            .lhs
            .coefficients()
            .keys()
            .any(|&mask| mask.count_ones() != 2 && !(fix_full && mask == full))
        {
            continue;
        }
        let mut expr = Expr::from_normalized_rational(&row.rhs - row.lhs.constant());
        for (&mask, c) in row.lhs.coefficients() {
            let coefficient = Expr::from_normalized_rational(c.clone());
            expr = if mask.count_ones() == 2 {
                expr - coefficient * Expr::symbol(subset_symbol(mask))
            } else {
                expr - coefficient
            };
        }
        let polynomial =
            Polynomial::from_expr(&expr).expect("projected spectral row is polynomial");
        let relation = if row.is_equality {
            RelationOp::Eq
        } else {
            RelationOp::Ge
        };
        premises.push((row.label, polynomial, relation));
    }
    if site_count > 2 && fix_full && profile.contains(AxiomId::SubsetMonotonicity) {
        premises.extend(pair_masks(site_count).map(|mask| {
            (
                format!("normalized_mono({})", subset_label(mask)),
                Polynomial::one() - distance_polynomial(mask),
                RelationOp::Ge,
            )
        }));
    }
    Ok(premises)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral_geom::WeightedHypergraphTensor;

    fn linear_outcome(
        target: &LinearSpectralExpr,
        bound: BigRational,
        profile: &AxiomProfile,
    ) -> LinearProofOutcome {
        prove_linear_bound_lp(target, bound, profile, &[], SpectralGeomLimits::default()).unwrap()
    }

    #[test]
    fn spectral_lp_preflight_accepts_large_representable_tableaux() {
        let rows = linear_axiom_rows(8, &AxiomProfile::base_spectral()).unwrap();
        assert!(rows.len() > 1024);
        let limits = simplex_limits(rows.len(), rows.len(), 123).unwrap();
        assert!(limits.max_tableau_cells > 1 << 21);
        assert_eq!(limits.max_pivots, 123);
        assert!(simplex_limits(usize::MAX, 1, 0).is_err());
    }

    #[test]
    fn triangle_locks_at_two_only_in_euclidean_profile() {
        let target = WeightedHypergraphTensor::triangle().to_linear_expr();
        let LinearProofOutcome::NotImpliedByLinearRelaxation(witness) =
            linear_outcome(&target, rational(2), &AxiomProfile::base_spectral())
        else {
            panic!("base triangle LP must not prove 2");
        };
        assert_eq!(witness.objective_value, rational(3));
        for (profile, bound) in [
            (AxiomProfile::euclidean_triangle(), rational(2)),
            (
                AxiomProfile::calibrated_tripod(),
                BigRational::new(9.into(), 4.into()),
            ),
        ] {
            let LinearProofOutcome::Proved(cert) = linear_outcome(&target, bound.clone(), &profile)
            else {
                panic!("missing exact bound");
            };
            assert_eq!(cert.tight_lp_bound, bound);
            cert.verify().unwrap();
        }
    }

    #[test]
    fn rejects_tampered_farkas_identity_and_premises() {
        let target = WeightedHypergraphTensor::triangle().to_linear_expr();
        let LinearProofOutcome::Proved(cert) =
            linear_outcome(&target, rational(2), &AxiomProfile::euclidean_triangle())
        else {
            panic!("missing Euclidean Farkas proof");
        };
        let invalid = |cert: &DualLpCertificate| {
            assert!(matches!(
                cert.verify(),
                Err(TcsError::InvalidCertificate(_))
            ))
        };
        for i in 0..cert.multipliers.len() {
            let mut changed = cert.clone();
            changed.multipliers[i].1 += rational(1);
            invalid(&changed);
        }
        let mut changed = cert.clone();
        changed.tight_lp_bound += rational(1);
        invalid(&changed);
        changed = cert.clone();
        changed.claimed_upper_bound -= rational(1);
        invalid(&changed);
        changed = cert.clone();
        changed.claimed_upper_bound += rational(1);
        invalid(&changed);
        changed = cert.clone();
        changed.slack_weights.insert(pair_mask(0, 1), -rational(1));
        invalid(&changed);
        changed = cert;
        changed.axiom_profile = AxiomProfile::base_spectral();
        invalid(&changed);
    }

    #[test]
    fn five_site_linear_relaxation_exceeds_default_simplex_dimensions() {
        let target = LinearSpectralExpr::new(5, [(vec![0, 1], rational(1))], rational(3)).unwrap();
        let LinearProofOutcome::Proved(proof) =
            linear_outcome(&target, rational(4), &AxiomProfile::base_spectral())
        else {
            panic!("missing bounded five-site LP proof");
        };
        assert_eq!(proof.tight_lp_bound, rational(4));
        proof.verify().unwrap();
    }

    #[test]
    fn cat0_quadrilateral_has_exact_sos_and_non_cat0_counterexample() {
        let profile = AxiomProfile::cat0_metric();
        let target = build_metric_polynomial_axioms(4, &profile, None)
            .unwrap()
            .into_iter()
            .find(|(_, label, ..)| label == "quad(0,1,2,3)")
            .unwrap()
            .2;
        let limits = SpectralGeomLimits::default();
        let MetricProofOutcome::Proved(certificate) =
            prove_metric_inequality_smt(4, &target, &profile, None, &[], SmtBackend::Nlsat, limits)
                .unwrap()
        else {
            panic!("missing quadrilateral proof");
        };
        certificate.verify().unwrap();
        let mut quadratic = certificate.clone();
        quadratic.method =
            NonlinearProofMethod::QuadraticLpSos(vec![("quad(0,1,2,3)".to_owned(), rational(1))]);
        quadratic.verify().unwrap();
        quadratic.method =
            NonlinearProofMethod::QuadraticLpSos(vec![("quad(0,1,2,3)".to_owned(), rational(2))]);
        assert!(matches!(
            quadratic.verify(),
            Err(TcsError::InvalidCertificate(_))
        ));
        let distances = pair_masks(4)
            .map(|mask| {
                let value = if mask == pair_mask(0, 2) || mask == pair_mask(1, 3) {
                    2
                } else {
                    1
                };
                (
                    format!("fixed_{mask}"),
                    distance_polynomial(mask) - constant(rational(value)),
                    RelationOp::Eq,
                )
            })
            .collect::<Vec<_>>();
        let MetricProofOutcome::Counterexample(witness) = prove_metric_inequality_smt(
            4,
            &target,
            &AxiomProfile::base_spectral(),
            None,
            &distances,
            SmtBackend::Nlsat,
            limits,
        )
        .unwrap() else {
            panic!("the four-cycle metric must violate the quadrilateral axiom");
        };
        assert_eq!(witness.target_value, "-4");
        assert_eq!(witness.distances[&pair_mask(0, 2)], "2");
    }

    #[test]
    fn cegar_separates_a_non_cat0_point_of_the_optimal_face() {
        let terms = pair_masks(4)
            .map(|mask| {
                let coefficient = if mask == pair_mask(0, 2) || mask == pair_mask(1, 3) {
                    2
                } else {
                    -1
                };
                (mask_vertices(mask), rational(coefficient))
            })
            .chain([(vec![0, 1, 2, 3], rational(1))]);
        let target = LinearSpectralExpr::new(4, terms, rational(0)).unwrap();
        let CegarOutcome::Separated {
            witness,
            metric_outcome: None,
        } = prove_linear_or_separate_cegar(
            &target,
            rational(2),
            &AxiomProfile::cat0_metric(),
            SpectralGeomLimits::default(),
        )
        .unwrap()
        else {
            panic!("expected a linear-relaxation separation");
        };
        assert_eq!(witness.objective_value, rational(3));
        let deficits = witness
            .violated_nonlinear_axioms
            .iter()
            .map(|violation| (violation.axiom, violation.deficit.clone()))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(deficits[&AxiomId::Cat0Quad], rational(1));
        assert_eq!(
            deficits[&AxiomId::Cat0Ptolemy],
            BigRational::new(1.into(), 2.into())
        );
    }

    #[test]
    fn quadratic_prepass_uses_only_loaded_quadrilateral_axioms() {
        let mut profile = AxiomProfile::cat0_metric();
        let (_, _, target, _) = build_metric_polynomial_axioms(4, &profile, None)
            .unwrap()
            .into_iter()
            .find(|(_, label, ..)| label == "quad(0,1,2,3)")
            .unwrap();
        profile = profile.with_axiom(AxiomId::EuclideanGramPsd(7));
        let cert = prove_quadratic_cat0_inequality_sos(
            8,
            &target,
            &profile,
            SpectralGeomLimits::default(),
        )
        .unwrap()
        .unwrap();
        cert.verify().unwrap();
        let mut forged = cert;
        forged.axiom_profile = profile.without_axiom(AxiomId::Cat0Quad);
        assert!(matches!(
            forged.verify(),
            Err(TcsError::InvalidCertificate(_))
        ));
    }

    #[test]
    fn gram_requires_rank_compatibility_beyond_first_vanishing_order() {
        let profile = AxiomProfile::euclidean_chart(1).unwrap();
        let premises = build_metric_polynomial_axioms(4, &profile, None).unwrap();
        let distances = pair_masks(4)
            .map(|mask| {
                (
                    subset_symbol(mask),
                    rational(if mask & 1 != 0 { 1 } else { 2 }),
                )
            })
            .collect();
        let determinant = |label| {
            premises
                .iter()
                .find(|(_, tag, ..)| tag == label)
                .map(|(_, _, poly, _)| evaluate_rational(poly, &distances))
                .unwrap()
        };
        assert_eq!(determinant("gram_1({1,2})"), rational(0));
        assert_eq!(determinant("gram_1({1,2,3})"), rational(-32));
    }

    fn constant(value: BigRational) -> Polynomial {
        Polynomial::from_expr(&Expr::from_normalized_rational(value)).unwrap()
    }
}
