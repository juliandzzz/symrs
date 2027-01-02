//! Exact Dynkin moment equations for state-polynomial generators.

use symrs::math::PolynomialUtilityUnsupported;
use symrs::math::parametric::symbolic::ExpansionError;
use symrs::{DomainCondition, Expr, ExprError, Symbol, check_cancelled};
use thiserror::Error;

use super::calculus::{SdeError, checked_simplify};
use super::polynomial::{Generator, Terms, within_order};

/// Failure to derive a closed system of exact moment equations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum MomentError {
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error("moment {resource} exceeds the limit of {limit}")]
    Limit {
        resource: &'static str,
        limit: usize,
    },
    #[error("drift and covariance must be polynomial in the state coordinates")]
    NotPolynomial,
    #[error(transparent)]
    Unsupported(#[from] PolynomialUtilityUnsupported),
    #[error("moment {requested:?} requires out-of-basis moment {required:?}")]
    NotClosed {
        requested: Vec<u32>,
        required: Vec<u32>,
    },
    #[error(transparent)]
    Sde(#[from] SdeError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl From<ExpansionError> for MomentError {
    fn from(error: ExpansionError) -> Self {
        match error {
            ExpansionError::Cancelled(e) => Self::Cancelled(e),
            ExpansionError::DegreeOverflow => PolynomialUtilityUnsupported::DegreeOverflow.into(),
            ExpansionError::Limit => Self::Limit {
                resource: "projection work",
                limit: usize::MAX,
            },
            ExpansionError::NotPolynomial | ExpansionError::ZeroDivisor => Self::NotPolynomial,
        }
    }
}

/// Dynkin ODEs on all raw moments with total degree at most the requested order.
/// The process is assumed to have these moments and satisfy Dynkin's formula.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MomentSystem {
    time: Symbol,
    dimension: usize,
    order: u32,
    equation_count: usize,
    generator: Generator,
}

impl MomentSystem {
    pub(super) fn from_ito(
        states: &[Symbol],
        time: &Symbol,
        drift: &[Expr],
        covariance: &symrs::SymbolicExprMatrix,
        order: u32,
    ) -> Result<Self, MomentError> {
        check_cancelled()?;
        let dimension = states.len();
        // Stars and bars: C(d + n, n). Each intermediate product of two
        // machine words fits in u128 on 32- and 64-bit targets.
        let mut equation_count = 1usize;
        for i in 1..=dimension.min(order as usize) {
            check_cancelled()?;
            let factor = dimension.max(order as usize) as u128 + i as u128;
            equation_count = usize::try_from((equation_count as u128 * factor) / i as u128)
                .map_err(|_| MomentError::Limit {
                    resource: "basis size",
                    limit: usize::MAX,
                })?;
        }
        let generator = Generator::project(states, drift, covariance, None)?;
        let system = Self {
            time: time.clone(),
            dimension,
            order,
            equation_count,
            generator,
        };
        system.check_closure()?;
        Ok(system)
    }

    /// Number of raw-moment equations, including the constant moment.
    pub fn equation_count(&self) -> usize {
        self.equation_count
    }

    /// Independent time coordinate.
    pub fn time(&self) -> &Symbol {
        &self.time
    }

    /// Domain premises on the process, kept separate from moment expressions:
    /// a restriction on a state coordinate is not a restriction on its mean.
    pub fn process_domain(&self) -> &[DomainCondition] {
        self.generator.domain()
    }

    /// Returns the raw-moment value and its time derivative for powers in state order.
    /// The zero multi-index is the constant `1`.
    pub fn equation(&self, powers: &[u32]) -> Result<Option<(Expr, Expr)>, MomentError> {
        check_cancelled()?;
        if powers.len() != self.dimension || !within_order(powers, self.order) {
            return Ok(None);
        }
        let row = self.row(powers)?;
        Ok(Some((
            self.raw_moment(powers),
            evaluate(&row, |needed| self.raw_moment(needed))?,
        )))
    }

    /// Returns the marginal variance and its ODE, rewrites `E[Xᵢ²]` as `Var[Xᵢ] + E[Xᵢ]²`.
    /// Other raw moments (e.g. mixed moments) are retained when needed.
    pub fn variance_equation(
        &self,
        coordinate: usize,
    ) -> Result<Option<(Expr, Expr)>, MomentError> {
        check_cancelled()?;
        if coordinate >= self.dimension || self.order < 2 {
            return Ok(None);
        }
        let mut mean_powers = vec![0; self.dimension];
        mean_powers[coordinate] = 1;
        let mut second_powers = mean_powers.clone();
        second_powers[coordinate] = 2;
        let mean_row = self.row(&mean_powers)?;
        let second_row = self.row(&second_powers)?;
        let mean = self.raw_moment(&mean_powers);
        let variance = Expr::apply(
            "symrs::systems::sde::variance",
            [Expr::symbol(self.time.name()), Expr::integer(coordinate)],
        );
        let second = Expr::add([variance.clone(), Expr::pow(mean.clone(), 2)?]);
        let centralize = |powers: &[u32]| {
            if powers == second_powers {
                second.clone()
            } else {
                self.raw_moment(powers)
            }
        };
        let mean_derivative = evaluate(&mean_row, centralize)?;
        let second_derivative = evaluate(&second_row, centralize)?;
        let derivative = checked_simplify(Expr::add([
            second_derivative,
            Expr::mul([Expr::integer(-2), mean, mean_derivative]),
        ]))?;
        Ok(Some((variance, derivative)))
    }

    // For each exponent shift the multiplier is a quadratic in p with
    // zero constant term. On |p|=n, vertices and one interior point per
    // edge determine it. A shift raising degree by >=2 must vanish on the
    // previous vertices too; these force the remaining linear factor to zero.
    fn check_closure(&self) -> Result<(), MomentError> {
        if self.order == 0 || !self.generator.raises_degree() {
            return Ok(());
        }
        let mut powers = vec![0; self.dimension];
        for i in 0..self.dimension {
            powers[i] = self.order;
            self.row(&powers)?;
            if self.order >= 2 {
                powers[i] -= 1;
                self.row(&powers)?;
                for j in i + 1..self.dimension {
                    powers[j] = 1;
                    self.row(&powers)?;
                    powers[j] = 0;
                }
            }
            powers[i] = 0;
        }
        Ok(())
    }

    fn row(&self, powers: &[u32]) -> Result<Terms, MomentError> {
        let mut row = Terms::new();
        self.generator
            .accumulate(powers, &Expr::integer(1), &mut row)?;
        for (required, coefficient) in &mut row {
            check_cancelled()?;
            if !within_order(required, self.order) {
                *coefficient = checked_simplify(coefficient.clone())?;
                if !coefficient.is_zero() {
                    return Err(MomentError::NotClosed {
                        requested: powers.to_vec(),
                        required: required.clone(),
                    });
                }
            }
        }
        row.retain(|_, value| !value.is_zero());
        Ok(row)
    }

    fn raw_moment(&self, powers: &[u32]) -> Expr {
        if powers.iter().all(|power| *power == 0) {
            return Expr::integer(1);
        }
        Expr::apply(
            "symrs::systems::sde::moment",
            std::iter::once(Expr::symbol(self.time.name()))
                .chain(powers.iter().copied().map(Expr::integer)),
        )
    }
}

fn evaluate(row: &Terms, substitute: impl Fn(&[u32]) -> Expr) -> Result<Expr, MomentError> {
    let mut terms = Vec::with_capacity(row.len());
    for (powers, coefficient) in row {
        check_cancelled()?;
        terms.push(coefficient * substitute(powers));
    }
    Ok(Expr::add(terms))
}
