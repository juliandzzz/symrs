//! Molar excess Gibbs energies and activity coefficients at fixed temperature and pressure.

use std::collections::BTreeSet;

use num_traits::One;
use symrs::{DifferentiationError, ExprExt, REAL_POSITIVE_DOMAIN_PREDICATE, diff, exp, ln};
use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::{DomainCondition, Expr, ExprError, ExprView, Symbol, expand};
use thiserror::Error;

/// Dimensionless excess Gibbs models for a single liquid phase.
///
/// Compositions satisfy `x_i > 0` and `sum_i x_i = 1`. Model parameters are real
/// and composition-independent at fixed temperature and pressure. The formulas
/// also give ambient extensions for formal differentiation before imposing the
/// normalization. Positivity, normalization, and parameter conventions are
/// caller premises; symbolic construction does not establish them.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ActivityModel {
    /// Ideal solution, with zero excess Gibbs energy.
    Ideal,
    /// Binary symmetric Margules, `a x_1 x_2` (two suffixes).
    MargulesTwoSuffix { a: Expr },
    /// Binary asymmetric Margules, `x_1 x_2 (a12 x_2 + a21 x_1)` (three suffixes).
    MargulesThreeSuffix { a12: Expr, a21: Expr },
    /// Binary van Laar; `a12 x_1 + a21 x_2` must be nonzero.
    VanLaar { a12: Expr, a21: Expr },
    /// Wilson, with positive `lambda[i][j]` and unit diagonal. Uses row averages
    /// `sum_j x_j lambda[i][j]` in the logarithms.
    Wilson { lambda: Vec<Vec<Expr>> },
    /// NRTL, with `tau[i][i] = 0` and `G[i][j] = exp(-alpha[i][j] tau[i][j])`.
    /// Each component `i` uses the `i`-th columns of `tau` and `G`.
    Nrtl {
        tau: Vec<Vec<Expr>>,
        alpha: Vec<Vec<Expr>>,
    },
    /// UNIQUAC, with positive volume and surface parameters `r` and `q`, positive
    /// interaction factors `tau[i][j]` with unit diagonal, and coordination number `z`
    /// (conventionally 10). `tau` here is a Boltzmann factor, not the NRTL parameter.
    /// The residual term uses column averages of `tau` under surface fractions.
    Uniquac {
        r: Vec<Expr>,
        q: Vec<Expr>,
        tau: Vec<Vec<Expr>>,
        z: Expr,
    },
}

/// Failures in constructing or checking activity expressions.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ActivityError {
    #[error("composition must contain at least one component")]
    EmptyComposition,
    #[error("binary model requires two components, found {found}")]
    BinaryComposition { found: usize },
    #[error("parameter {parameter} does not match the {components}-component composition")]
    ParameterShape {
        parameter: &'static str,
        components: usize,
    },
    #[error("mole fraction symbol {0} is repeated")]
    DuplicateMoleFraction(Symbol),
    #[error("expected {expected} log activity coefficients, found {found}")]
    LogActivityCount { expected: usize, found: usize },
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
}

impl ActivityModel {
    /// Constructs `f = g^E/(RT)`, where `g^E` is the molar excess Gibbs energy.
    /// Each row and column of a parameter matrix follows the order of `x`.
    /// This does not renormalize the inputs or add the ideal mixing term.
    ///
    /// # Errors
    /// Returns an error for an empty composition, mismatched model dimensions,
    /// or an expression operation such as division by exact zero.
    pub fn excess_gibbs_over_rt(&self, x: &[Expr]) -> Result<Expr, ActivityError> {
        if x.is_empty() {
            return Err(ActivityError::EmptyComposition);
        }
        match self {
            Self::Ideal => Ok(Expr::integer(0)),
            Self::MargulesTwoSuffix { a } => {
                let [x1, x2] = binary(x)?;
                Ok(a * x1 * x2)
            }
            Self::MargulesThreeSuffix { a12, a21 } => {
                let [x1, x2] = binary(x)?;
                Ok(x1 * x2 * (a12 * x2 + a21 * x1))
            }
            Self::VanLaar { a12, a21 } => {
                let [x1, x2] = binary(x)?;
                Ok((x1 * x2 * a12 * a21).div(&(a12 * x1 + a21 * x2))?)
            }
            Self::Wilson { lambda } => {
                require_square(lambda, "lambda", x.len())?;
                Ok(-x
                    .iter()
                    .zip(lambda)
                    .map(|(x_i, row)| x_i * positive_log(weighted_sum(x, row)))
                    .sum::<Expr>())
            }
            Self::Nrtl { tau, alpha } => {
                require_square(tau, "tau", x.len())?;
                require_square(alpha, "alpha", x.len())?;
                Ok(nrtl(x, tau, alpha)?)
            }
            Self::Uniquac { r, q, tau, z } => {
                require_length(r.len(), "r", x.len())?;
                require_length(q.len(), "q", x.len())?;
                require_square(tau, "tau", x.len())?;
                Ok(uniquac(x, r, q, tau, z)?)
            }
        }
    }
}

/// Derives `ln(gamma_i)` as the partial molar excess Gibbs energy divided by `RT`.
///
/// From `n = sum_j n_j` and `x_j = n_j/n`, the normalization chain rule gives
/// `d(n f)/d n_i = f + partial_i f - sum_j x_j partial_j f`. Supply all `N`
/// distinct ambient mole-fraction symbols, not an already substituted `N-1`
/// coordinate list. The result is physical on the simplex and independent there
/// of which smooth ambient extension of `f` was chosen.
///
/// # Errors
/// Returns an error for empty or repeated coordinates, or unsupported derivatives.
pub fn ln_activity_coefficients(
    excess_gibbs_over_rt: &Expr,
    mole_fractions: &[Symbol],
) -> Result<Vec<Expr>, ActivityError> {
    validate_mole_fractions(mole_fractions)?;
    let gradient = mole_fractions
        .iter()
        .map(|x_i| diff(excess_gibbs_over_rt, x_i))
        .collect::<Result<Vec<_>, _>>()?;
    let radial = mole_fractions
        .iter()
        .zip(&gradient)
        .map(|(x_i, derivative)| Expr::from(x_i) * derivative)
        .sum::<Expr>();
    let common = excess_gibbs_over_rt - radial;
    Ok(gradient
        .into_iter()
        .map(|partial| &common + partial)
        .collect())
}

/// Verifies `sum_i x_i d ln(gamma_i) = 0` on the simplex at fixed `T,P`.
///
/// Contracts the supplied expressions' Jacobian with `x` on every tangent
/// basis vector `e_k - e_last`, then sets `x_last = 1 - sum_{k<last} x_k`.
/// A `true` result is an exact algebraic identity where the input expressions
/// and their derivatives are defined. A `false` result means the identity was
/// not established: structurally distinct nonrational terms are treated as
/// independent atoms, so special-function identities need not be recognized.
///
/// # Errors
/// Returns an error for invalid coordinates, mismatched expression count,
/// unsupported derivatives, or failed exact algebraic operations.
pub fn verify_gibbs_duhem(
    ln_gamma: &[Expr],
    mole_fractions: &[Symbol],
) -> Result<bool, ActivityError> {
    let (last, independent) = validate_mole_fractions(mole_fractions)?;
    if ln_gamma.len() != mole_fractions.len() {
        return Err(ActivityError::LogActivityCount {
            expected: mole_fractions.len(),
            found: ln_gamma.len(),
        });
    }
    if independent.is_empty() {
        return Ok(true);
    }
    let dependent = 1 - independent.iter().map(Expr::from).sum::<Expr>();
    let d_last = ln_gamma
        .iter()
        .map(|value| diff(value, last))
        .collect::<Result<Vec<_>, _>>()?;
    for coordinate in independent {
        let terms = ln_gamma
            .iter()
            .zip(mole_fractions)
            .zip(&d_last)
            .map(|((value, x_i), d_last)| Ok(Expr::from(x_i) * (diff(value, coordinate)? - d_last)))
            .collect::<Result<Vec<_>, DifferentiationError>>()?;
        let residual = Expr::add(terms).subs([(last, &dependent)])?;
        if !exact_zero(&residual)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn binary(x: &[Expr]) -> Result<&[Expr; 2], ActivityError> {
    x.try_into()
        .map_err(|_| ActivityError::BinaryComposition { found: x.len() })
}

fn require_square(
    matrix: &[Vec<Expr>],
    parameter: &'static str,
    components: usize,
) -> Result<(), ActivityError> {
    require_length(matrix.len(), parameter, components)?;
    matrix
        .iter()
        .try_for_each(|row| require_length(row.len(), parameter, components))
}

fn require_length(
    length: usize,
    parameter: &'static str,
    components: usize,
) -> Result<(), ActivityError> {
    if length != components {
        return Err(ActivityError::ParameterShape {
            parameter,
            components,
        });
    }
    Ok(())
}

fn nrtl(x: &[Expr], tau: &[Vec<Expr>], alpha: &[Vec<Expr>]) -> Result<Expr, ExprError> {
    let terms = (0..x.len())
        .map(|i| {
            let weights: Vec<_> = x
                .iter()
                .enumerate()
                .map(|(j, x_j)| {
                    let exponent = -(&alpha[j][i] * &tau[j][i]);
                    let weight = if exponent.is_zero() {
                        Expr::integer(1)
                            .with_conditions(exponent.domain_conditions().iter().cloned())
                    } else {
                        exp(exponent)
                    };
                    x_j * weight
                })
                .collect();
            let mean =
                weighted_sum(&weights, tau.iter().map(|row| &row[i])).div(&weights.iter().sum())?;
            Ok(&x[i] * mean)
        })
        .collect::<Result<Vec<_>, ExprError>>()?;
    Ok(Expr::add(terms))
}

fn uniquac(
    x: &[Expr],
    r: &[Expr],
    q: &[Expr],
    tau: &[Vec<Expr>],
    z: &Expr,
) -> Result<Expr, ExprError> {
    let qx: Vec<_> = x.iter().zip(q).map(|(x_i, q_i)| x_i * q_i).collect();
    let volume_sum = weighted_sum(x, r);
    let surface_sum = qx.iter().sum::<Expr>();
    let half_z = z.div(&Expr::integer(2))?;
    let terms = (0..x.len())
        .map(|i| {
            let volume_ratio = r[i].div(&volume_sum)?;
            let surface_to_volume_ratio = (&q[i] * &volume_sum).div(&(&r[i] * &surface_sum))?;
            let local_surface_mean =
                weighted_sum(&qx, tau.iter().map(|row| &row[i])).div(&surface_sum)?;
            Ok(&x[i] * positive_log(volume_ratio)
                + &qx[i]
                    * (&half_z * positive_log(surface_to_volume_ratio)
                        - positive_log(local_surface_mean)))
        })
        .collect::<Result<Vec<_>, ExprError>>()?;
    Ok(Expr::add(terms))
}

fn weighted_sum<'a>(weights: &[Expr], values: impl IntoIterator<Item = &'a Expr>) -> Expr {
    weights.iter().zip(values).map(|(x, value)| x * value).sum()
}

fn positive_log(argument: Expr) -> Expr {
    if argument.as_rational().is_some_and(One::is_one) {
        return Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned());
    }
    ln(&argument).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [argument],
    ))
}

fn validate_mole_fractions(
    mole_fractions: &[Symbol],
) -> Result<(&Symbol, &[Symbol]), ActivityError> {
    let split = mole_fractions
        .split_last()
        .ok_or(ActivityError::EmptyComposition)?;
    let mut seen = BTreeSet::new();
    for symbol in mole_fractions {
        if !seen.insert(symbol) {
            return Err(ActivityError::DuplicateMoleFraction(symbol.clone()));
        }
    }
    Ok(split)
}

fn exact_zero(expression: &Expr) -> Result<bool, ActivityError> {
    let expanded = expand(&expression.without_conditions())?.without_conditions();
    if expanded.is_zero() {
        return Ok(true);
    }
    // Rename every atom simultaneously, including the original symbols, so no
    // placeholder can alias an input symbol. The proof uses no relations between atoms.
    let mut atoms = Vec::new();
    expanded.visit_unique(|node| {
        if matches!(
            node.view(),
            ExprView::Symbol(_) | ExprView::Function { .. } | ExprView::RationalPow { .. }
        ) {
            atoms.push((node.clone(), Expr::symbol(format!("a{}", atoms.len()))));
        }
    });
    Ok(RationalFunction::from_expr_algebraic(&expanded.subs(atoms)?)?.is_zero())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_margules_forms_match_closed_form_partial_molar_results() -> Result<(), ActivityError> {
        let x = binary_symbols();
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let cases = [
            (
                ActivityModel::MargulesTwoSuffix { a: a.clone() },
                [&a * frac(4, 9), &a * frac(1, 9)],
            ),
            (
                ActivityModel::MargulesThreeSuffix {
                    a12: a.clone(),
                    a21: b.clone(),
                },
                [(4 * &a + 8 * &b) * frac(1, 27), (4 * a - b) * frac(1, 27)],
            ),
        ];
        for (model, expected) in cases {
            let ln_gamma = checked_activities(&model, &x)?;
            for (value, expected) in ln_gamma.iter().zip(expected) {
                let actual = value.subs([(&x[0], frac(1, 3)), (&x[1], frac(2, 3))])?;
                assert!(exact_zero(&(actual - expected))?);
            }
        }
        Ok(())
    }

    #[test]
    fn van_laar_matches_known_partial_molar_values() -> Result<(), ActivityError> {
        let x = binary_symbols();
        let model = ActivityModel::VanLaar {
            a12: 2.into(),
            a21: 3.into(),
        };
        let ln_gamma = checked_activities(&model, &x)?;
        for (value, expected) in ln_gamma.iter().zip([frac(9, 8), frac(3, 16)]) {
            let actual = value.subs([(&x[0], frac(1, 3)), (&x[1], frac(2, 3))])?;
            assert!(exact_zero(&(actual - expected))?);
        }
        Ok(())
    }

    #[test]
    fn wilson_uses_row_averages_and_satisfies_both_ternary_tangents() -> Result<(), ActivityError> {
        let model = ActivityModel::Wilson {
            lambda: matrix([[1, 4, 1], [1, 1, 1], [2, 1, 1]]),
        };
        checked_activities(
            &model,
            &[Symbol::new("x1"), Symbol::new("x2"), Symbol::new("x3")],
        )?;
        let f = model.excess_gibbs_over_rt(&[frac(1, 3), frac(1, 3), frac(1, 3)])?;
        let expected = -frac(1, 3) * (ln(Expr::integer(2)) + ln(frac(4, 3)));
        assert!(exact_zero(&(f - expected))?);
        Ok(())
    }

    #[test]
    fn nrtl_uses_column_tau_and_weighted_normalization() -> Result<(), ActivityError> {
        let model = ActivityModel::Nrtl {
            tau: matrix([[0, 2], [3, 0]]),
            alpha: matrix([[0, 0], [1, 0]]),
        };
        checked_activities(&model, &binary_symbols())?;
        let f = model.excess_gibbs_over_rt(&[frac(1, 3), frac(2, 3)])?;
        let weight = exp(Expr::integer(-3));
        let expected = (2 * &weight).div(&(1 + 2 * &weight))? + frac(4, 9);
        assert!(exact_zero(&(f - expected))?);
        Ok(())
    }

    #[test]
    fn uniquac_includes_combinatorial_and_asymmetric_residual_terms() -> Result<(), ActivityError> {
        let model = ActivityModel::Uniquac {
            r: vec![1.into(), 2.into()],
            q: vec![2.into(), 1.into()],
            tau: matrix([[1, 4], [2, 1]]),
            z: 10.into(),
        };
        checked_activities(&model, &binary_symbols())?;
        let f = model.excess_gibbs_over_rt(&[frac(1, 3), frac(2, 3)])?;
        let expected = frac(1, 3) * ln(frac(3, 5))
            + frac(2, 3) * ln(frac(6, 5))
            + frac(10, 3) * (ln(frac(5, 2)) + ln(frac(5, 8)))
            - frac(2, 3) * (ln(frac(3, 2)) + ln(frac(5, 2)));
        assert!(exact_zero(&(f - expected))?);
        Ok(())
    }

    #[test]
    fn gibbs_duhem_accepts_ideal_but_rejects_an_inconsistent_vector() -> Result<(), ActivityError> {
        let x = binary_symbols();
        let ideal = checked_activities(&ActivityModel::Ideal, &x)?;
        assert!(ideal.iter().all(Expr::is_zero));
        assert!(!verify_gibbs_duhem(&[Expr::from(&x[0]), 0.into()], &x)?);
        Ok(())
    }

    #[test]
    fn partial_molar_results_are_independent_of_the_ambient_extension() -> Result<(), ActivityError>
    {
        let x = binary_symbols();
        let [x1, x2] = x.each_ref().map(Expr::from);
        let base = &x1 * &x2;
        let extension = &base + (&x1 + &x2 - 1) * &x1 * &x1;
        let from_base = ln_activity_coefficients(&base, &x)?;
        let from_extension = ln_activity_coefficients(&extension, &x)?;
        for (lhs, rhs) in from_base.into_iter().zip(from_extension) {
            assert!(exact_zero(&(lhs - rhs).subs([(&x[1], 1 - &x1)])?)?);
        }
        Ok(())
    }

    fn checked_activities(model: &ActivityModel, x: &[Symbol]) -> Result<Vec<Expr>, ActivityError> {
        let ambient: Vec<_> = x.iter().map(Expr::from).collect();
        let f = model.excess_gibbs_over_rt(&ambient)?;
        let ln_gamma = ln_activity_coefficients(&f, x)?;
        assert!(verify_gibbs_duhem(&ln_gamma, x)?, "{model:?}");
        Ok(ln_gamma)
    }

    fn binary_symbols() -> [Symbol; 2] {
        [Symbol::new("x1"), Symbol::new("x2")]
    }

    fn matrix<const N: usize>(values: [[i64; N]; N]) -> Vec<Vec<Expr>> {
        values
            .into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect()
    }

    fn frac(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }
}
