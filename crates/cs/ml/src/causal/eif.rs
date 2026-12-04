//! Exact influence functions and Neyman orthogonality on finite supports.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{DifferentiationError, differentiate};
use symrs::{Expr, ExprError, ExprExt, Symbol};
use thiserror::Error;

/// An invalid finite law, nuisance input, or unsupported symbolic operation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum EifError {
    #[error("the finite support must not be empty")]
    EmptySupport,
    #[error("mass symbol {0:?} occurs more than once")]
    DuplicateMassSymbol(Symbol),
    #[error("atom {0} does not have strictly positive mass")]
    NonpositiveMass(usize),
    #[error("atom masses must sum to one")]
    UnnormalizedMass,
    #[error("stratum {0} lacks one of the treatment arms")]
    NoOverlap(usize),
    #[error("the propensity must lie strictly between zero and one")]
    InvalidPropensity,
    #[error("the nuisance direction mentions unobserved stratum {0}")]
    UnknownStratum(usize),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

/// One row of an exact observational law for `(stratum, treatment, outcome)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AteAtom {
    pub stratum: usize,
    pub treated: bool,
    pub outcome: BigRational,
    pub mass: BigRational,
}

/// Propensity and arm-specific conditional outcome means at one stratum.
///
/// `BigRational` represents exact nuisance values; `Expr` can represent
/// directions in those three coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AipwNuisance<T> {
    pub propensity: T,
    pub control_mean: T,
    pub treated_mean: T,
}

/// An exact finite observational law with treatment overlap in every stratum.
///
/// The standardized outcome contrast identifies a causal ATE when consistency
/// and conditional exchangeability given the recorded stratum also hold.
/// Those causal assumptions are not tested by this type.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AteLaw {
    atoms: Vec<AteAtom>,
    strata: BTreeMap<usize, Vec<usize>>,
}

/// Derives the nonparametric EIF of a scalar functional on a fixed finite support.
///
/// Supply one distinct mass symbol per atom, in the desired output order. For
/// atom `i`, this forms `T((1-e)P + e*δ_i)` symbolically and differentiates at
/// `e = 0`. Symbols not listed are held fixed. The resulting expressions are
/// evaluated on the open probability simplex: every mass is strictly positive
/// and the masses sum to one. The caller must supply a smooth functional there
/// and respect any expression domain conditions; this is not a smoothness or
/// identification test.
///
/// At an interior law the point-contamination scores `δ_i/P - 1` span the
/// mean-zero space `L²₀(P)`, and their `P`-weighted sum is zero. Thus the
/// outputs give the centered gradient representing the derivative against every
/// score in that space. They need not be efficient in a restricted model.
///
/// # Errors
/// Rejects empty or repeated mass coordinates, and propagates CAS construction
/// or differentiation errors (including functions without derivative rules).
pub fn finite_support_eif(
    functional: &Expr,
    mass_symbols: &[Symbol],
) -> Result<Vec<Expr>, EifError> {
    if mass_symbols.is_empty() {
        return Err(EifError::EmptySupport);
    }
    let mut occupied = BTreeSet::new();
    for symbol in mass_symbols {
        if !occupied.insert(symbol.clone()) {
            return Err(EifError::DuplicateMassSymbol(symbol.clone()));
        }
    }
    occupied.extend(functional.free_symbols_iter().cloned());
    let epsilon = fresh_path_symbol(&occupied);
    let e = Expr::symbol(epsilon.name());
    let remaining = 1 - &e;
    let scaled: Vec<_> = mass_symbols
        .iter()
        .map(|symbol| {
            let mass = Expr::symbol(symbol.name());
            let value = &remaining * &mass;
            (mass, value)
        })
        .collect();
    (0..mass_symbols.len())
        .map(|atom| {
            let mut path = scaled.clone();
            path[atom].1 = &path[atom].1 + &e;
            derivative_at_zero(&functional.subs(path)?, &epsilon)
        })
        .collect()
}

/// Computes the centered binary-treatment AIPW score for one observation.
///
/// The target is subtracted from the augmented inverse-probability weighted
/// pseudo-outcome. At the true nuisances and adjusted ATE, this is the EIF in
/// the nonparametric observational model.
///
/// # Errors
/// Rejects a propensity outside `(0, 1)` or a raw ratio with zero denominator.
pub fn aipw_score(
    treated: bool,
    outcome: &BigRational,
    nuisance: &AipwNuisance<BigRational>,
    target: &BigRational,
) -> Result<Expr, EifError> {
    let propensity = Expr::from_rational(nuisance.propensity.clone())?;
    let p = propensity
        .as_rational()
        .expect("a rational constructor returns a rational");
    if !p.is_positive() || p >= &BigRational::one() {
        return Err(EifError::InvalidPropensity);
    }
    let arm = usize::from(treated);
    let mut totals = ArmTotals {
        mass: std::array::from_fn(|_| Expr::integer(0)),
        outcome: std::array::from_fn(|_| Expr::integer(0)),
    };
    totals.mass[arm] = Expr::integer(1);
    totals.outcome[arm] = Expr::from_rational(outcome.clone())?;
    let nuisance = AipwNuisance {
        propensity,
        control_mean: Expr::from_rational(nuisance.control_mean.clone())?,
        treated_mean: Expr::from_rational(nuisance.treated_mean.clone())?,
    };
    let pseudo_outcome = totals.aipw_contribution(&nuisance)?;
    Ok(pseudo_outcome - Expr::from_rational(target.clone())?)
}

impl AteLaw {
    /// Builds a law from positive exact masses on the observed support.
    /// Repeated rows are allowed; their masses contribute additively. EIF
    /// evaluation preserves input row order.
    ///
    /// # Errors
    /// Rejects empty support, nonpositive masses, masses not summing to one,
    /// raw ratios with zero denominator, and strata without mass in both arms.
    pub fn new(mut atoms: Vec<AteAtom>) -> Result<Self, EifError> {
        if atoms.is_empty() {
            return Err(EifError::EmptySupport);
        }
        let mut strata = BTreeMap::<_, Vec<_>>::new();
        let mut total_mass = BigRational::zero();
        for (index, atom) in atoms.iter_mut().enumerate() {
            if atom.mass.denom().is_zero() || atom.outcome.denom().is_zero() {
                return Err(ExprError::ZeroDenominator.into());
            }
            atom.mass = atom.mass.reduced();
            atom.outcome = atom.outcome.reduced();
            if !atom.mass.is_positive() {
                return Err(EifError::NonpositiveMass(index));
            }
            total_mass += &atom.mass;
            strata.entry(atom.stratum).or_default().push(index);
        }
        if !total_mass.is_one() {
            return Err(EifError::UnnormalizedMass);
        }
        for (&stratum, rows) in &strata {
            let first_arm = atoms[rows[0]].treated;
            if rows.iter().all(|&row| atoms[row].treated == first_arm) {
                return Err(EifError::NoOverlap(stratum));
            }
        }
        Ok(Self { atoms, strata })
    }

    /// Returns the exact standardized contrast `E[E[Y|A=1,X]-E[Y|A=0,X]]`.
    #[must_use]
    pub fn ate(&self) -> BigRational {
        let value = self
            .adjusted_ate(&self.exact_weights())
            .expect("overlap ensures both arm masses are nonzero");
        rational_value(&value)
    }

    /// Returns the propensity and outcome regressions under this law.
    #[must_use]
    pub fn true_nuisances(&self) -> BTreeMap<usize, AipwNuisance<BigRational>> {
        self.stratum_totals(&self.exact_weights())
            .map(|(stratum, totals)| {
                let nuisance = totals.true_nuisance();
                (
                    stratum,
                    AipwNuisance {
                        propensity: rational_value(&nuisance.propensity),
                        control_mean: rational_value(&nuisance.control_mean),
                        treated_mean: rational_value(&nuisance.treated_mean),
                    },
                )
            })
            .collect()
    }

    /// Derives the adjusted ATE's EIF by symbolic point contamination and
    /// substitutes this law's exact masses into each component.
    ///
    /// # Errors
    /// Propagates errors from expression construction, differentiation, or
    /// substitution.
    pub fn efficient_influence(&self) -> Result<Vec<Expr>, EifError> {
        let masses: Vec<_> = (0..self.atoms.len())
            .map(|index| Symbol::new(format!("__symrs_ate_mass_{index}")))
            .collect();
        let variables: Vec<_> = masses
            .iter()
            .map(|symbol| Expr::symbol(symbol.name()))
            .collect();
        let functional = self.adjusted_ate(&variables)?;
        let replacements: Vec<_> = variables.into_iter().zip(self.exact_weights()).collect();
        finite_support_eif(&functional, &masses)?
            .iter()
            .map(|value| Ok(value.subs(replacements.iter().map(|(key, value)| (key, value)))?))
            .collect()
    }

    /// Differentiates the population AIPW moment with the law and target fixed:
    /// `d/de E_P[score(O; ATE(P), eta(P) + e*h)]` at `e = 0`.
    ///
    /// Missing stratum directions are zero; supplied directions may be symbolic
    /// and are held fixed in the differentiation. The result is zero for every
    /// finite, real direction at the true nuisances, on the domain of the supplied
    /// expressions. This is population Neyman orthogonality, not an estimator
    /// or a guarantee about empirical scores or fitted nuisances.
    ///
    /// # Errors
    /// Rejects directions at unobserved strata and propagates CAS errors.
    pub fn aipw_nuisance_derivative(
        &self,
        direction: &BTreeMap<usize, AipwNuisance<Expr>>,
    ) -> Result<Expr, EifError> {
        for &stratum in direction.keys() {
            if !self.strata.contains_key(&stratum) {
                return Err(EifError::UnknownStratum(stratum));
            }
        }
        let weights = self.exact_weights();
        let contributions = self
            .stratum_totals(&weights)
            .filter_map(|(stratum, totals)| {
                let h = direction.get(&stratum)?;
                Some(totals.aipw_derivative(h))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Expr::add(contributions))
    }

    fn adjusted_ate(&self, weights: &[Expr]) -> Result<Expr, ExprError> {
        let weighted_contrasts = self
            .stratum_totals(weights)
            .map(|(_, totals)| {
                let contrast = totals.arm_mean(1)? - totals.arm_mean(0)?;
                Ok(totals.stratum_mass() * contrast)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Expr::add(weighted_contrasts))
    }

    fn exact_weights(&self) -> Vec<Expr> {
        self.atoms.iter().map(|atom| exact(&atom.mass)).collect()
    }

    fn stratum_totals<'a>(
        &'a self,
        weights: &'a [Expr],
    ) -> impl Iterator<Item = (usize, ArmTotals)> + 'a {
        self.strata.iter().map(move |(&stratum, rows)| {
            let mut mass: [Vec<Expr>; 2] = Default::default();
            let mut outcome: [Vec<Expr>; 2] = Default::default();
            for &row in rows {
                let atom = &self.atoms[row];
                let arm = usize::from(atom.treated);
                mass[arm].push(weights[row].clone());
                outcome[arm].push(&weights[row] * exact(&atom.outcome));
            }
            (
                stratum,
                ArmTotals {
                    mass: mass.map(Expr::add),
                    outcome: outcome.map(Expr::add),
                },
            )
        })
    }
}

struct ArmTotals {
    mass: [Expr; 2],
    outcome: [Expr; 2],
}

impl ArmTotals {
    fn aipw_contribution(&self, nuisance: &AipwNuisance<Expr>) -> Result<Expr, ExprError> {
        let contrast = &nuisance.treated_mean - &nuisance.control_mean;
        let residual = |arm: usize, mean: &Expr| &self.outcome[arm] - &self.mass[arm] * mean;
        let treated = residual(1, &nuisance.treated_mean).div(&nuisance.propensity)?;
        let control = residual(0, &nuisance.control_mean).div(&(1 - &nuisance.propensity))?;
        Ok(Expr::add([
            self.stratum_mass() * contrast,
            treated,
            -control,
        ]))
    }

    fn aipw_derivative(&self, h: &AipwNuisance<Expr>) -> Result<Expr, EifError> {
        // Differentiate in slope coordinates before substituting the fixed direction.
        let epsilon = Symbol::new("__symrs_aipw_epsilon");
        let e = Expr::symbol(epsilon.name());
        let slopes = [
            "__symrs_aipw_propensity",
            "__symrs_aipw_control",
            "__symrs_aipw_treated",
        ]
        .map(Expr::symbol);
        let path = |base: Expr, slope: &Expr| base + &e * slope;
        let truth = self.true_nuisance();
        let contribution = self.aipw_contribution(&AipwNuisance {
            propensity: path(truth.propensity, &slopes[0]),
            control_mean: path(truth.control_mean, &slopes[1]),
            treated_mean: path(truth.treated_mean, &slopes[2]),
        })?;
        let direction = [&h.propensity, &h.control_mean, &h.treated_mean];
        let guards = direction
            .into_iter()
            .flat_map(|component| component.domain_conditions().iter().cloned());
        Ok(derivative_at_zero(&contribution, &epsilon)?
            .expand()?
            .subs(slopes.iter().zip(direction))?
            .with_conditions(guards))
    }

    fn true_nuisance(&self) -> AipwNuisance<Expr> {
        AipwNuisance {
            propensity: self.mass[1]
                .div(&self.stratum_mass())
                .expect("a stratum in a validated law has positive mass"),
            control_mean: self
                .arm_mean(0)
                .expect("overlap ensures positive control mass"),
            treated_mean: self
                .arm_mean(1)
                .expect("overlap ensures positive treated mass"),
        }
    }

    fn arm_mean(&self, arm: usize) -> Result<Expr, ExprError> {
        self.outcome[arm].div(&self.mass[arm])
    }

    fn stratum_mass(&self) -> Expr {
        Expr::add(self.mass.clone())
    }
}

fn fresh_path_symbol(occupied: &BTreeSet<Symbol>) -> Symbol {
    (0..=occupied.len())
        .map(|index| Symbol::new(format!("__symrs_eif_epsilon_{index}")))
        .find(|candidate| !occupied.contains(candidate))
        .expect("n occupied symbols cannot include n+1 distinct candidates")
}

fn derivative_at_zero(path: &Expr, epsilon: &Symbol) -> Result<Expr, EifError> {
    let derivative = differentiate(path, epsilon)?;
    Ok(derivative.subs([(Expr::symbol(epsilon.name()), 0)])?)
}

fn exact(value: &BigRational) -> Expr {
    Expr::from_normalized_rational(value.clone())
}

fn rational_value(value: &Expr) -> BigRational {
    value
        .as_rational()
        .expect("arithmetic on rational masses and outcomes stays rational")
        .clone()
}

#[cfg(test)]
#[path = "eif/tests.rs"]
mod tests;
