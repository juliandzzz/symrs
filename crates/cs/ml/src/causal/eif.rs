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
mod tests {
    use super::*;
    use symrs::math::PredicateDecision;
    use symrs::{Assumptions, DomainCondition};

    #[test]
    fn conditional_mean_gradient_is_centered_and_represents_a_tangent() {
        let symbols = ["p0", "p1", "p2"].map(Symbol::new);
        let [p0, p1, p2] = ["p0", "p1", "p2"].map(Expr::symbol);
        let functional = Expr::mul([
            p1.clone(),
            Expr::pow(Expr::add([p0.clone(), p1.clone()]), -1).unwrap(),
        ]);
        let extension = Expr::add([
            functional.clone(),
            Expr::mul([
                p2.clone(),
                Expr::add([p0.clone(), p1.clone(), p2.clone(), Expr::integer(-1)]),
            ]),
        ]);
        let law = [r(1, 5), r(3, 10), r(1, 2)];
        let mut at_law = Vec::new();
        for parameter in [functional, extension] {
            let formulas = finite_support_eif(&parameter, &symbols).unwrap();
            assert!(
                formulas
                    .iter()
                    .flat_map(Expr::free_symbols_iter)
                    .all(|symbol| symbols.contains(symbol))
            );
            let values = formulas
                .iter()
                .map(|formula| {
                    let value = formula
                        .subs([
                            (&p0, exact(&law[0])),
                            (&p1, exact(&law[1])),
                            (&p2, exact(&law[2])),
                        ])
                        .unwrap();
                    assert_satisfied_guards(&value);
                    rational_value(&value)
                })
                .collect::<Vec<_>>();
            assert_eq!(values, [r(-6, 5), r(4, 5), r(0, 1)]);
            at_law = values;
        }
        assert!((&at_law[0] * &law[0] + &at_law[1] * &law[1] + &at_law[2] * &law[2]).is_zero());

        let h = [r(1, 10), r(-1, 5), r(1, 10)];
        let represented: BigRational = at_law
            .iter()
            .zip(&h)
            .map(|(value, mass_shift)| value * mass_shift)
            .sum();
        let quotient_rate = (&h[1] * &law[0] - &h[0] * &law[1]) / (&law[0] + &law[1]).pow(2);
        assert_eq!(represented, quotient_rate);
        assert_eq!(represented, r(-7, 25));
    }

    #[test]
    fn contamination_coordinate_does_not_capture_symbols_in_values_or_conditions() {
        let p0 = Expr::symbol("p0");
        let p1 = Expr::symbol("p1");
        let passive = Expr::symbol("__symrs_eif_epsilon_0");
        let guard_symbol = Expr::symbol("__symrs_eif_epsilon_1");
        let functional = Expr::mul([passive.clone(), p0.clone()])
            .with_domain_condition(DomainCondition::NonZero(guard_symbol.clone()));
        let results =
            finite_support_eif(&functional, &[Symbol::new("p0"), Symbol::new("p1")]).unwrap();
        for (result, coefficient) in results.iter().zip([r(3, 4), r(-1, 4)]) {
            let value = result
                .subs([(&p0, exact(&r(1, 4))), (&p1, exact(&r(3, 4)))])
                .unwrap();
            let expected = Expr::mul([exact(&coefficient), passive.clone()])
                .with_domain_condition(DomainCondition::NonZero(guard_symbol.clone()));
            assert_eq!(value, expected);
        }
    }

    #[test]
    fn invalid_or_unsupported_general_functionals_report_cause() {
        let p = Symbol::new("p");
        let value = Expr::symbol("p");
        assert_eq!(finite_support_eif(&value, &[]), Err(EifError::EmptySupport));
        assert_eq!(
            finite_support_eif(&value, &[p.clone(), p.clone()]),
            Err(EifError::DuplicateMassSymbol(p.clone()))
        );
        let unsupported = Expr::apply("unknown_smooth_head", [value]);
        assert!(matches!(
            finite_support_eif(&unsupported, &[p]),
            Err(EifError::Differentiation(
                DifferentiationError::UnsupportedFunction { .. }
            ))
        ));
    }

    #[test]
    fn exact_ate_eif_matches_pointwise_aipw_in_original_row_order() {
        let atoms = observational_atoms();
        let law = AteLaw::new(atoms.clone()).unwrap();
        let theta = law.ate();
        assert_eq!(theta, r(5, 2));
        let eta = law.true_nuisances();
        assert_eq!(
            eta[&3],
            AipwNuisance {
                propensity: r(1, 3),
                control_mean: r(2, 1),
                treated_mean: r(2, 1)
            }
        );
        assert_eq!(
            eta[&9],
            AipwNuisance {
                propensity: r(1, 2),
                control_mean: r(1, 1),
                treated_mean: r(6, 1)
            }
        );
        let values = law.efficient_influence().unwrap();
        assert_eq!(values.len(), atoms.len());
        let expected = [13, 1, 1, -3, -11, 9, -11, 1].map(|n| r(n, 2));
        let mut mean = BigRational::zero();
        for ((atom, eif), expected) in atoms.iter().zip(values).zip(expected) {
            assert_satisfied_guards(&eif);
            let score =
                aipw_score(atom.treated, &atom.outcome, &eta[&atom.stratum], &theta).unwrap();
            assert_eq!(score, exact(&expected));
            assert_eq!(rational_value(&eif), expected);
            mean += &atom.mass * expected;
        }
        assert!(mean.is_zero());
    }

    #[test]
    fn aipw_population_derivative_vanishes_for_symbolic_and_exact_directions() {
        let atoms = observational_atoms();
        let law = AteLaw::new(atoms.clone()).unwrap();
        let directions = BTreeMap::from([
            (
                3,
                AipwNuisance {
                    propensity: Expr::symbol("__symrs_eif_epsilon_0"),
                    control_mean: Expr::add([Expr::symbol("u"), Expr::integer(2)]),
                    treated_mean: Expr::apply(
                        "opaque_direction",
                        [Expr::symbol("__symrs_aipw_epsilon")],
                    ),
                },
            ),
            (
                9,
                AipwNuisance {
                    propensity: Expr::symbol("s"),
                    control_mean: Expr::symbol("h0"),
                    treated_mean: Expr::symbol("h1"),
                },
            ),
        ]);
        let symbolic = law.aipw_nuisance_derivative(&directions).unwrap();
        assert!(symbolic.is_zero(), "{symbolic:?}");
        assert_satisfied_guards(&symbolic);

        let directions = BTreeMap::from([(3, [-1, -2, 3]), (9, [1, 1, -1])]);
        let exact_directions = directions
            .iter()
            .map(|(&stratum, &[p, m0, m1])| {
                (
                    stratum,
                    AipwNuisance {
                        propensity: Expr::integer(p),
                        control_mean: Expr::integer(m0),
                        treated_mean: Expr::integer(m1),
                    },
                )
            })
            .collect();
        let derivative = law.aipw_nuisance_derivative(&exact_directions).unwrap();
        assert!(derivative.is_zero());
        assert_satisfied_guards(&derivative);

        let truth = law.true_nuisances();
        let theta = law.ate();
        let shifted_mean: BigRational = atoms
            .iter()
            .map(|atom| {
                let [p, m0, m1] = directions[&atom.stratum];
                let base = &truth[&atom.stratum];
                let shifted = AipwNuisance {
                    propensity: &base.propensity + r(p, 12),
                    control_mean: &base.control_mean + r(m0, 12),
                    treated_mean: &base.treated_mean + r(m1, 12),
                };
                &atom.mass
                    * rational_value(
                        &aipw_score(atom.treated, &atom.outcome, &shifted, &theta).unwrap(),
                    )
            })
            .sum();
        assert_eq!(shifted_mean, r(-227, 7560));
    }

    #[test]
    fn positivity_normalization_and_direction_support_are_validated() {
        assert_eq!(AteLaw::new(Vec::new()), Err(EifError::EmptySupport));
        let mut atoms = observational_atoms();
        atoms[0].mass = r(0, 1);
        assert_eq!(AteLaw::new(atoms), Err(EifError::NonpositiveMass(0)));
        let mut atoms = observational_atoms();
        atoms[0].mass = r(1, 13);
        assert_eq!(AteLaw::new(atoms), Err(EifError::UnnormalizedMass));
        let mut atoms = observational_atoms();
        atoms
            .iter_mut()
            .filter(|atom| atom.stratum == 3)
            .for_each(|atom| atom.treated = true);
        assert_eq!(AteLaw::new(atoms), Err(EifError::NoOverlap(3)));

        let law = AteLaw::new(observational_atoms()).unwrap();
        let direction = AipwNuisance {
            propensity: Expr::integer(1),
            control_mean: Expr::integer(-1),
            treated_mean: Expr::integer(2),
        };
        assert!(
            law.aipw_nuisance_derivative(&BTreeMap::from([(3, direction.clone())]))
                .unwrap()
                .is_zero()
        );
        assert!(
            law.aipw_nuisance_derivative(&BTreeMap::new())
                .unwrap()
                .is_zero()
        );
        assert_eq!(
            law.aipw_nuisance_derivative(&BTreeMap::from([(0, direction)])),
            Err(EifError::UnknownStratum(0))
        );
        for propensity in [r(-1, 2), r(0, 1), r(1, 1), r(3, 2)] {
            let nuisance = AipwNuisance {
                propensity,
                control_mean: r(0, 1),
                treated_mean: r(0, 1),
            };
            assert_eq!(
                aipw_score(true, &r(1, 1), &nuisance, &r(0, 1)),
                Err(EifError::InvalidPropensity)
            );
        }
    }

    #[test]
    fn raw_rational_inputs_are_reduced_or_rejected() {
        let mut atoms = observational_atoms();
        atoms[0].mass = BigRational::new_raw((-2).into(), (-24).into());
        atoms[0].outcome = BigRational::new_raw(2.into(), (-2).into());
        let law = AteLaw::new(atoms.clone()).unwrap();
        assert_eq!(law.ate(), r(5, 2));
        atoms[0].outcome = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            AteLaw::new(atoms),
            Err(EifError::Expression(ExprError::ZeroDenominator))
        );
        let eta = AipwNuisance {
            propensity: r(1, 2),
            control_mean: r(1, 1),
            treated_mean: r(6, 1),
        };
        let invalid = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            aipw_score(false, &invalid, &eta, &r(5, 2)),
            Err(EifError::Expression(ExprError::ZeroDenominator))
        );
    }

    #[test]
    fn orthogonality_keeps_direction_definedness() {
        let law = AteLaw::new(observational_atoms()).unwrap();
        let d = Expr::symbol("d");
        let direction = AipwNuisance {
            propensity: Expr::pow(d.clone(), -1).unwrap(),
            control_mean: Expr::integer(0),
            treated_mean: Expr::integer(0),
        };
        let derivative = law
            .aipw_nuisance_derivative(&BTreeMap::from([(9, direction)]))
            .unwrap();
        assert!(derivative.is_zero());
        assert!(
            derivative
                .domain_conditions()
                .contains(&DomainCondition::NonZero(d))
        );
    }

    fn observational_atoms() -> Vec<AteAtom> {
        [
            (9, false, -1, 1),
            (3, false, 0, 2),
            (9, false, 2, 2),
            (9, true, 4, 1),
            (3, false, 4, 2),
            (9, true, 7, 2),
            (3, true, 1, 1),
            (3, true, 3, 1),
        ]
        .into_iter()
        .map(|(stratum, treated, y, mass)| AteAtom {
            stratum,
            treated,
            outcome: r(y, 1),
            mass: r(mass, 12),
        })
        .collect()
    }

    fn assert_satisfied_guards(expr: &Expr) {
        let assumptions = Assumptions::new();
        for condition in expr.domain_conditions() {
            assert_eq!(
                assumptions.decide_domain_condition(condition),
                PredicateDecision::True,
                "{condition:?}"
            );
        }
    }

    fn r(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
