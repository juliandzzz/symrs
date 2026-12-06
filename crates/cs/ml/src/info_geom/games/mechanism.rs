//! Finite VCG pivot transfers and pointwise Myerson virtual valuation.

use num_rational::BigRational;
use num_traits::Signed;

use super::domain::{GameError, matrix_shape, validate_rationals};

/// Finite public alternatives with additive, private quasilinear valuations.
/// Each agent values every alternative, and removing an agent leaves the same
/// alternative set (its valuation is omitted from the welfare sum).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VcgProfile {
    reports: Vec<Vec<BigRational>>,
}

/// The welfare-maximizing choice and exact Clarke pivot payments.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VcgOutcome {
    alternative: usize,
    payments: Vec<BigRational>,
}

impl VcgOutcome {
    /// Returns the index of the chosen alternative.
    pub fn alternative(&self) -> usize {
        self.alternative
    }

    /// Returns the payments charged to agents, in input order.
    pub fn payments(&self) -> &[BigRational] {
        &self.payments
    }
}

impl VcgProfile {
    /// Builds a profile with one row per agent and one column per alternative.
    ///
    /// # Errors
    /// Rejects empty or ragged profiles and invalid ratios.
    pub fn new(reports: Vec<Vec<BigRational>>) -> Result<Self, GameError> {
        matrix_shape(&reports)?;
        Ok(Self { reports })
    }

    /// Selects the alternative maximizing reported welfare, breaking ties by
    /// smallest index. Each payment is the best welfare attainable by the other
    /// agents minus their welfare at the chosen alternative.
    pub fn pivot(&self) -> VcgOutcome {
        let welfare = self.welfare();
        let alternative = welfare_maximizer(&welfare);
        let payments = self
            .reports
            .iter()
            .map(|report| {
                let others_at_choice = &welfare[alternative] - &report[alternative];
                let best_for_others = welfare
                    .iter()
                    .zip(report)
                    .map(|(total, value)| total - value)
                    .max()
                    .expect("nonempty alternative set");
                best_for_others - others_at_choice
            })
            .collect();
        VcgOutcome {
            alternative,
            payments,
        }
    }

    /// Audits one unilateral report by returning truthful utility minus
    /// deviating utility, evaluated with the indexed agent’s stored valuations
    /// as truth and all other reports held fixed. The same pivot constant
    /// appears in both utilities, so the exact margin equals the welfare
    /// loss (using the truthful profile) at the deviating choice.
    ///
    /// This compares only the supplied deviation, not coalitional incentives
    /// or individual rationality.
    ///
    /// # Errors
    /// Rejects an unknown agent, a report of the wrong length, or invalid ratios.
    pub fn unilateral_incentive_margin(
        &self,
        agent: usize,
        deviation: &[BigRational],
    ) -> Result<BigRational, GameError> {
        let truth = self
            .reports
            .get(agent)
            .ok_or(GameError::UnknownAgent(agent))?;
        if deviation.len() != truth.len() {
            return Err(GameError::InvalidReportLength);
        }
        validate_rationals(deviation)?;
        let truthful_welfare = self.welfare();
        let deviating_welfare: Vec<_> = truthful_welfare
            .iter()
            .zip(truth)
            .zip(deviation)
            .map(|((welfare, true_value), report)| welfare - true_value + report)
            .collect();
        Ok(&truthful_welfare[welfare_maximizer(&truthful_welfare)]
            - &truthful_welfare[welfare_maximizer(&deviating_welfare)])
    }

    fn welfare(&self) -> Vec<BigRational> {
        let mut welfare = vec![BigRational::ZERO; self.reports[0].len()];
        for report in &self.reports {
            for (total, value) in welfare.iter_mut().zip(report) {
                *total += value;
            }
        }
        welfare
    }
}

/// Computes the pointwise virtual value `v - (1 - F(v)) / f(v)`.
///
/// Accepts supplied CDF and density evaluations, without inferring a law,
/// checking global regularity, or performing ironing.
///
/// # Errors
/// Rejects invalid ratios, CDF evaluations outside `[0, 1]`, or density at most zero.
pub fn myerson_virtual_value(
    value: &BigRational,
    cdf: &BigRational,
    density: &BigRational,
) -> Result<BigRational, GameError> {
    validate_rationals([value, cdf, density])?;
    if cdf.is_negative() || cdf > &BigRational::ONE {
        return Err(GameError::InvalidCdf);
    }
    if !density.is_positive() {
        return Err(GameError::NonpositiveDensity);
    }
    Ok(value - (BigRational::ONE - cdf) / density)
}

fn welfare_maximizer(welfare: &[BigRational]) -> usize {
    welfare
        .iter()
        .enumerate()
        .rev()
        .max_by(|(_, a), (_, b)| a.cmp(b))
        .expect("nonempty alternative set")
        .0
}
