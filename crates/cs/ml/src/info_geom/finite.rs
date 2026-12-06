//! Divergences and proper losses for exactly normalized probability vectors.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{real_arccos, real_power};
use symrs::{Expr, ExprError, pi};
use symrs_stats::info::shannon_entropy;

use super::{InformationGeometryError, ln_positive, normalize};

/// A normalized rational law on a finite, ordered alphabet.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteLaw(Vec<BigRational>);

/// Directed divergences take the law first and the reference law second.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Divergence {
    KullbackLeibler,
    ReverseKullbackLeibler,
    /// Equal-weight Jensen–Shannon divergence in nats.
    JensenShannon,
    /// Pearson χ², with the reference mass in the denominator.
    ChiSquared,
    /// Hellinger distance with range [0, 1].
    Hellinger,
    SquaredHellinger,
    /// Finite nonnegative order; zero uses support mass, one is the KL limit.
    Renyi(BigRational),
    /// Finite positive order; order one is the KL limit.
    Tsallis(BigRational),
}

/// An exact finite scalar or a positive infinity due to loss of support.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExtendedValue {
    Finite(Expr),
    PositiveInfinity,
}

/// Strictly proper losses (smaller is better) for the full finite simplex.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoringRule {
    /// Negative natural logarithm of the predicted mass at the outcome.
    Logarithmic,
    /// Brier loss, ∑ᵢ (qᵢ − 1{i = outcome})².
    Brier,
}

impl FiniteLaw {
    pub fn new(
        masses: impl IntoIterator<Item = BigRational>,
    ) -> Result<Self, InformationGeometryError> {
        let masses = masses
            .into_iter()
            .map(|mass| normalize(&mass))
            .collect::<Result<Vec<_>, _>>()?;
        if masses.iter().any(Signed::is_negative) || !masses.iter().sum::<BigRational>().is_one() {
            return Err(InformationGeometryError::InvalidInput(
                "finite-law masses must be nonnegative and sum to one",
            ));
        }
        Ok(Self(masses))
    }

    pub fn masses(&self) -> &[BigRational] {
        &self.0
    }

    /// Shannon entropy in nats, with the exact statistics backend's term limit.
    pub fn entropy(&self) -> Result<Expr, InformationGeometryError> {
        let masses: Vec<_> = self
            .0
            .iter()
            .cloned()
            .map(Expr::from_normalized_rational)
            .collect();
        Ok(shannon_entropy(&masses)?)
    }

    pub fn divergence(
        &self,
        reference: &Self,
        divergence: Divergence,
    ) -> Result<ExtendedValue, InformationGeometryError> {
        let pairs = self.pairs(reference)?;
        let value = match divergence {
            Divergence::KullbackLeibler => relative_entropy(pairs),
            Divergence::ReverseKullbackLeibler => relative_entropy(pairs.map(|(p, q)| (q, p))),
            Divergence::JensenShannon => {
                let two = BigInt::from(2);
                let terms = pairs.flat_map(|(p, q)| {
                    let midpoint = (p + q) / &two;
                    [p, q]
                        .into_iter()
                        .filter(|x| !x.is_zero())
                        .map(move |x| kl_term(x, &midpoint))
                });
                ExtendedValue::Finite(Expr::add(terms) * Expr::rational(1, 2)?)
            }
            Divergence::ChiSquared => chi_squared(pairs),
            Divergence::Hellinger | Divergence::SquaredHellinger => {
                let squared = 1 - affinity(pairs)?;
                let value = if divergence == Divergence::Hellinger {
                    square_root(squared)?
                } else {
                    squared
                };
                ExtendedValue::Finite(value)
            }
            Divergence::Renyi(ref order) | Divergence::Tsallis(ref order) => {
                let order = normalize(order)?;
                let renyi = matches!(divergence, Divergence::Renyi(_));
                if order.is_zero() && renyi {
                    return Ok(renyi_order_zero(pairs));
                }
                if !order.is_positive() {
                    return Err(InformationGeometryError::InvalidInput(
                        "divergence order must be positive",
                    ));
                }
                if order.is_one() {
                    relative_entropy(pairs)
                } else {
                    power_divergence(pairs, order, renyi)?
                }
            }
        };
        Ok(value)
    }

    /// Ambient Fisher–Rao distance on the full categorical simplex, continuously
    /// extended to its boundary. It is not the intrinsic distance of a subfamily.
    pub fn fisher_rao_distance(&self, other: &Self) -> Result<Expr, InformationGeometryError> {
        let coefficient = affinity(self.pairs(other)?)?;
        match coefficient.as_rational() {
            Some(x) if x.is_one() => Ok(Expr::integer(0)),
            Some(x) if x.is_zero() => Ok(pi()),
            _ => Ok(2 * real_arccos(coefficient)),
        }
    }

    /// Loss of this prediction at one outcome index.
    pub fn loss(
        &self,
        rule: ScoringRule,
        outcome: usize,
    ) -> Result<ExtendedValue, InformationGeometryError> {
        let predicted = self
            .0
            .get(outcome)
            .ok_or(InformationGeometryError::InvalidInput(
                "outcome index is outside the prediction alphabet",
            ))?;
        Ok(match rule {
            ScoringRule::Logarithmic if predicted.is_zero() => ExtendedValue::PositiveInfinity,
            ScoringRule::Logarithmic => ExtendedValue::Finite(-ln_positive(
                Expr::from_normalized_rational(predicted.clone()),
            )),
            ScoringRule::Brier => {
                let squared_norm = self.0.iter().map(|q| q * q).sum::<BigRational>();
                ExtendedValue::Finite(Expr::from_normalized_rational(
                    squared_norm + BigRational::one() - predicted * BigInt::from(2),
                ))
            }
        })
    }

    /// Expected loss of this prediction under `truth`; zero truth masses do not contribute.
    pub fn expected_loss(
        &self,
        truth: &Self,
        rule: ScoringRule,
    ) -> Result<ExtendedValue, InformationGeometryError> {
        let pairs = truth.pairs(self)?;
        Ok(match rule {
            ScoringRule::Logarithmic if loses_support(pairs.clone()) => {
                ExtendedValue::PositiveInfinity
            }
            ScoringRule::Logarithmic => ExtendedValue::Finite(-Expr::add(
                pairs.filter(|(p, _)| !p.is_zero()).map(|(p, q)| {
                    Expr::from_normalized_rational(p.clone())
                        * ln_positive(Expr::from_normalized_rational(q.clone()))
                }),
            )),
            ScoringRule::Brier => {
                let terms = pairs.map(|(p, q)| q * (q - p * BigInt::from(2)));
                ExtendedValue::Finite(Expr::from_normalized_rational(
                    BigRational::one() + terms.sum::<BigRational>(),
                ))
            }
        })
    }

    fn pairs<'a>(
        &'a self,
        other: &'a Self,
    ) -> Result<impl Iterator<Item = MassPair<'a>> + Clone, InformationGeometryError> {
        if self.0.len() != other.0.len() {
            return Err(InformationGeometryError::InvalidInput(
                "finite laws must share the same ordered alphabet",
            ));
        }
        Ok(self.0.iter().zip(&other.0))
    }
}

type MassPair<'a> = (&'a BigRational, &'a BigRational);

fn relative_entropy<'a>(pairs: impl Iterator<Item = MassPair<'a>> + Clone) -> ExtendedValue {
    if loses_support(pairs.clone()) {
        ExtendedValue::PositiveInfinity
    } else {
        ExtendedValue::Finite(Expr::add(
            pairs
                .filter(|(p, _)| !p.is_zero())
                .map(|(p, q)| kl_term(p, q)),
        ))
    }
}

fn loses_support<'a>(mut pairs: impl Iterator<Item = MassPair<'a>>) -> bool {
    pairs.any(|(p, q)| !p.is_zero() && q.is_zero())
}

pub(super) fn kl_term(p: &BigRational, q: &BigRational) -> Expr {
    Expr::from_normalized_rational(p.clone()) * ln_positive(Expr::from_normalized_rational(p / q))
}

fn chi_squared<'a>(pairs: impl Iterator<Item = MassPair<'a>> + Clone) -> ExtendedValue {
    if loses_support(pairs.clone()) {
        return ExtendedValue::PositiveInfinity;
    }
    let sum = pairs
        .filter(|(_, q)| !q.is_zero())
        .map(|(p, q)| {
            let delta = p - q;
            &delta * &delta / q
        })
        .sum();
    ExtendedValue::Finite(Expr::from_normalized_rational(sum))
}

fn affinity<'a>(pairs: impl Iterator<Item = MassPair<'a>>) -> Result<Expr, ExprError> {
    pairs
        .map(|(p, q)| square_root(Expr::from_normalized_rational(p * q)))
        .sum()
}

fn square_root(value: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
}

fn renyi_order_zero<'a>(pairs: impl Iterator<Item = MassPair<'a>>) -> ExtendedValue {
    let mass: BigRational = pairs.filter(|(p, _)| !p.is_zero()).map(|(_, q)| q).sum();
    if mass.is_zero() {
        ExtendedValue::PositiveInfinity
    } else {
        ExtendedValue::Finite(ln_positive(Expr::from_normalized_rational(mass.recip())))
    }
}

fn power_divergence<'a>(
    pairs: impl Iterator<Item = MassPair<'a>> + Clone,
    order: BigRational,
    logarithmic: bool,
) -> Result<ExtendedValue, ExprError> {
    if order > BigRational::one() && loses_support(pairs.clone()) {
        return Ok(ExtendedValue::PositiveInfinity);
    }
    // The core eagerly materializes small rational powers; keep large orders symbolic.
    let (numerator, denominator) = order.clone().into_raw();
    let limit = BigInt::from(4096);
    let expand_power = numerator <= limit && denominator <= limit;
    let terms = pairs
        .filter(|(p, q)| !p.is_zero() && !q.is_zero())
        .map(|(p, q)| {
            let ratio = p / q;
            let factor = if ratio.is_one() {
                Expr::integer(1)
            } else if expand_power {
                Expr::pow_rational(Expr::from_normalized_rational(ratio), order.clone())?
            } else {
                real_power(
                    Expr::from_normalized_rational(ratio),
                    Expr::from_normalized_rational(order.clone()),
                )
            };
            Ok(Expr::from_normalized_rational(q.clone()) * factor)
        })
        .collect::<Result<Vec<_>, ExprError>>()?;
    let sum = Expr::add(terms);
    let value = if logarithmic {
        if sum.as_rational().is_some_and(Zero::is_zero) {
            return Ok(ExtendedValue::PositiveInfinity);
        }
        ln_positive(sum)
    } else {
        sum - 1
    };
    Ok(ExtendedValue::Finite(value.div(
        &Expr::from_normalized_rational(order - BigRational::one()),
    )?))
}
