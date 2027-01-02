//! Finite IV bolus schedules with exact defects, constraints, and sparse KKT systems.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::Signed;
use symrs::{Expr, ExprError, Symbol, exp};
use symrs_sparse_ad::kkt::{
    KktError, MAX_KKT_DIMENSION, MultipleShooting, NlpProblem, ShootingStage,
};
use thiserror::Error;

use crate::ScalarDomain;

use super::{normalized_rational, window::TherapeuticWindow};

/// The time between the bolus and the next pre-dose measurement.
#[derive(Clone, Debug)]
pub enum BolusInterval {
    /// A positive expression in fixed parameters only.
    Fixed(Expr),
    /// A decision variable with a strictly positive rational lower bound.
    Decision { time: Symbol, minimum: BigRational },
}

/// One bolus followed by one elimination interval.
#[derive(Clone, Debug)]
pub struct BolusStage {
    pub dose: Symbol,
    pub interval: BolusInterval,
    pub next_trough: Symbol,
    /// Cost in the current trough, stage controls, and declared parameters.
    pub cost: Expr,
    /// `Some(rule)` enforces `dose = rule(current_trough, parameters)`.
    /// The rule may use shared policy parameters but not other state or control symbols.
    pub feedback: Option<Expr>,
}

/// Finite-horizon concentration dynamics of a one-compartment IV bolus regimen.
/// Each cycle includes the post-bolus peak and the following pre-dose trough,
/// so the closed constraints bound the entire cycle, not just sampled times.
#[derive(Clone, Debug)]
pub struct BolusSchedule {
    pub initial_trough: Symbol,
    pub initial_concentration: Expr,
    pub volume: Expr,
    pub elimination_rate: Expr,
    pub fixed_parameters: Vec<Symbol>,
    /// Shared decision variables, e.g. tunable gains of a feedback rule.
    pub policy_parameters: Vec<Symbol>,
    pub stages: Vec<BolusStage>,
    /// Cost in the last trough and declared parameters only.
    pub terminal_cost: Expr,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ScheduleError {
    #[error("a bolus schedule must have at least one stage")]
    EmptySchedule,
    #[error("inadmissible schedule parameter: {0}")]
    InvalidParameter(&'static str),
    #[error(transparent)]
    Kkt(#[from] KktError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl BolusSchedule {
    /// Builds the exact sparse-AD NLP transcription.
    ///
    /// For stage `i`, `peak = trough_i + dose_i / volume` and
    /// `trough_(i+1) = peak * exp(-elimination_rate * interval_i)`.
    /// Inequalities are ordered per stage as nonnegative dose, peak ceiling,
    /// trough floor, and (if variable) interval floor. Initial and transition
    /// defects precede the feedback equalities. Primal columns are in shooting
    /// order, then shared policy parameters in declaration order.
    ///
    /// Use [`NlpProblem::kkt`] for exact stationarity and complementarity.
    /// Its sign requirements and all expression guards still apply. KKT
    /// conditions are necessary under a constraint qualification, not a proof
    /// of optimality or of a feedback policy outside this modeled trajectory.
    ///
    /// # Errors
    /// Returns an error for invalid domains, symbol declarations, nonlocal
    /// dependence, or exhausted sparse transcription resources.
    pub fn nlp(&self, window: &TherapeuticWindow) -> Result<NlpProblem, ScheduleError> {
        self.check_size()?;
        let fixed: BTreeSet<_> = self.fixed_parameters.iter().cloned().collect();
        let parameters: Vec<_> = self
            .fixed_parameters
            .iter()
            .chain(&self.policy_parameters)
            .cloned()
            .collect();
        let allowed: BTreeSet<_> = parameters.iter().cloned().collect();
        let initial = restrict_fixed(
            &self.initial_concentration,
            ScalarDomain::Nonnegative,
            "initial concentration",
            &fixed,
        )?;
        let volume = restrict_fixed(&self.volume, ScalarDomain::Positive, "volume", &fixed)?;
        let rate = restrict_fixed(
            &self.elimination_rate,
            ScalarDomain::Positive,
            "elimination rate",
            &fixed,
        )?;
        let mut shooting =
            MultipleShooting::new(vec![self.initial_trough.clone()], vec![initial], parameters)?;
        let mut equalities = Vec::new();
        let mut inequalities = Vec::new();
        let mut current = &self.initial_trough;
        for stage in &self.stages {
            let (time, controls, time_floor) = stage.controls(&fixed)?;
            let dose = Expr::from(&stage.dose);
            let peak = Expr::from(current) + dose.div(&volume)?;
            let next = &peak * exp(-&rate * time);
            shooting.push_stage(ShootingStage::new(
                controls,
                vec![stage.next_trough.clone()],
                vec![next],
                stage.cost.clone(),
            ))?;
            inequalities.extend([
                -&dose,
                peak - Expr::from(window.maximum().clone()),
                Expr::from(window.minimum().clone()) - Expr::from(&stage.next_trough),
            ]);
            inequalities.extend(time_floor);
            if let Some(rule) = &stage.feedback {
                require_local(rule, "feedback rule", |symbol| {
                    symbol == current || allowed.contains(symbol)
                })?;
                equalities.push(dose - rule);
            }
            current = &stage.next_trough;
        }
        let shooting = shooting.build(self.terminal_cost.clone())?;
        Ok(NlpProblem::new(
            shooting
                .variables()
                .iter()
                .chain(&self.policy_parameters)
                .cloned()
                .collect(),
            shooting.objective().clone(),
            shooting
                .equalities()
                .iter()
                .cloned()
                .chain(equalities)
                .collect(),
            inequalities,
        )?)
    }

    fn check_size(&self) -> Result<(), ScheduleError> {
        if self.stages.is_empty() {
            return Err(ScheduleError::EmptySchedule);
        }
        // Initial state and its multiplier, plus per-stage primal and multiplier columns.
        let mut size = self.policy_parameters.len().saturating_add(2);
        for stage in &self.stages {
            size = size.saturating_add(
                6 + usize::from(stage.feedback.is_some())
                    + 2 * usize::from(matches!(stage.interval, BolusInterval::Decision { .. })),
            );
            if size > MAX_KKT_DIMENSION {
                return Err(KktError::ResourceLimit {
                    resource: "bolus schedule KKT dimension",
                    limit: MAX_KKT_DIMENSION,
                }
                .into());
            }
        }
        Ok(())
    }
}

impl BolusStage {
    fn controls(
        &self,
        fixed: &BTreeSet<Symbol>,
    ) -> Result<(Expr, Vec<Symbol>, Option<Expr>), ScheduleError> {
        match &self.interval {
            BolusInterval::Fixed(time) => Ok((
                restrict_fixed(time, ScalarDomain::Positive, "dosing interval", fixed)?,
                vec![self.dose.clone()],
                None,
            )),
            BolusInterval::Decision { time, minimum } => {
                let minimum = normalized_rational(minimum)
                    .filter(Signed::is_positive)
                    .ok_or(ScheduleError::InvalidParameter("minimum decision interval"))?;
                let floor = Expr::from(minimum) - Expr::from(time);
                Ok((
                    Expr::from(time),
                    vec![self.dose.clone(), time.clone()],
                    Some(floor),
                ))
            }
        }
    }
}

fn restrict_fixed(
    value: &Expr,
    domain: ScalarDomain,
    quantity: &'static str,
    fixed: &BTreeSet<Symbol>,
) -> Result<Expr, ScheduleError> {
    require_local(value, quantity, |symbol| fixed.contains(symbol))?;
    domain
        .restrict(value)
        .ok_or(ScheduleError::InvalidParameter(quantity))
}

fn require_local(
    value: &Expr,
    quantity: &'static str,
    allowed: impl Fn(&Symbol) -> bool,
) -> Result<(), KktError> {
    if let Some(symbol) = value.free_symbols_iter().find(|symbol| !allowed(symbol)) {
        return Err(KktError::NonlocalSymbol {
            quantity,
            symbol: symbol.clone(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
