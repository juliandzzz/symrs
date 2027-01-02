//! Recover symbolic physical constants by matching dimension vectors over Q.

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::exact_field::{FieldError, rref_augmented_with};
use symrs_algebra::linear::{CanonicalField, DenseMatrix};
use symrs_core::{TryFold, check_cancelled};

use super::constants::constant_dimension;
use super::inference::Inference;
use super::{AnalysisError, Dimension, DimensionEnv, dimension_matrix};
use crate::{Expr, ExprView};

/// Restores powers of constants set to one in a natural-unit expression.
///
/// Supply physical dimensions for the variables in `env` and the symbols of
/// the suppressed CODATA constants in `constants`. Each top-level summand is
/// restored to `target` independently, without expanding products. Constants
/// already present are recognized locally; their names and symbolic powers
/// are retained rather than replaced by numerical approximations.
///
/// # Errors
/// Returns [`AnalysisError::UnknownConstant`] for unknown names,
/// [`AnalysisError::Inconsistent`] for incompatible bindings or unreachable
/// targets, and [`AnalysisError::Underdetermined`] for non-unique powers.
/// Also propagates dimension inference, expression and cancellation errors.
pub fn restore_natural_units(
    expr: &Expr,
    target: Dimension,
    env: &DimensionEnv,
    constants: &[&str],
) -> Result<Expr, AnalysisError> {
    check_cancelled()?;
    let mut local = env.clone();
    let mut columns = Vec::new();
    for &name in constants {
        check_cancelled()?;
        let dimension = constant_dimension(name)
            .ok_or_else(|| AnalysisError::UnknownConstant(name.to_owned()))?;
        if local.get(name).is_some_and(|bound| bound != dimension) {
            return Err(AnalysisError::Inconsistent);
        }
        local.insert(name, dimension);
        columns.push(dimension);
    }

    let terms = match expr.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expr),
    };
    let basis = constants.len();
    columns.push(target);
    // A constraint on a symbol in one summand applies to all of them.
    let mut inference = Inference::new(&local);
    let dimensions = terms
        .iter()
        .map(|term| inference.try_fold(term))
        .collect::<Result<Vec<_>, _>>()?;
    let custom = target.custom_exponents();
    for dimension in dimensions {
        check_cancelled()?;
        let source = inference.resolve(dimension)?;
        // No CODATA constant can change a named axis. Reject mismatches
        // before allocating rows for potentially many unrelated names.
        if source.custom_exponents() != custom {
            return Err(AnalysisError::Inconsistent);
        }
        columns.push(source);
    }
    let matrix = solve_powers(&columns, basis)?;

    let mut restored = Vec::with_capacity(terms.len());
    for (term, col) in terms.iter().zip(basis + 1..) {
        check_cancelled()?;
        let mut factors = vec![term.clone()];
        for (row, &name) in constants.iter().enumerate() {
            let power = &matrix[(row, basis)] - &matrix[(row, col)];
            if !power.is_zero() {
                factors.push(Expr::pow_rational(Expr::symbol(name), power)?);
            }
        }
        restored.push(Expr::mul(factors));
    }
    Ok(Expr::add(restored).with_conditions(expr.domain_conditions().iter().cloned()))
}

fn solve_powers(
    columns: &[Dimension],
    basis: usize,
) -> Result<DenseMatrix<BigRational>, AnalysisError> {
    // Reduce [constants | target, terms...] once, subtracting only after
    // promotion to rationals so even opposite i32 extremes are representable.
    let matrix = dimension_matrix(columns)?;
    let reduced =
        rref_augmented_with(&CanonicalField::new(), matrix, basis).map_err(
            |error| match error {
                FieldError::Cancelled(reason) => AnalysisError::from(reason),
                other => AnalysisError::Algebra(other.to_string()),
            },
        )?;
    let rank = reduced.pivots.len();
    let matrix = reduced.matrix;
    for row in rank..matrix.rows() {
        check_cancelled()?;
        if (basis + 1..matrix.cols()).any(|col| matrix[(row, col)] != matrix[(row, basis)]) {
            return Err(AnalysisError::Inconsistent);
        }
    }
    if rank != basis {
        return Err(AnalysisError::Underdetermined);
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use symrs_core::{CancellationToken, with_cancellation};

    use super::super::infer_dimension;
    use super::*;
    use crate::{DomainCondition, pi};

    const NATURAL: &[&str] = &["hbar", "c", "G", "k_B"];
    const LENGTH: Dimension = Dimension::new([1, 0, 0, 0, 0, 0, 0]);
    const MASS: Dimension = Dimension::new([0, 1, 0, 0, 0, 0, 0]);
    const TIME: Dimension = Dimension::new([0, 0, 1, 0, 0, 0, 0]);
    const TEMPERATURE: Dimension = Dimension::new([0, 0, 0, 0, 1, 0, 0]);

    fn power(name: &str, exponent: i32) -> Expr {
        Expr::pow(Expr::symbol(name), exponent).unwrap()
    }

    fn check_formula(input: Expr, target: Dimension, env: &DimensionEnv, factors: &[Expr]) {
        let actual = restore_natural_units(&input, target, env, NATURAL).unwrap();
        let expected = Expr::mul(std::iter::once(input).chain(factors.iter().cloned()));
        assert_eq!(actual, expected);
        let mut si = env.clone();
        for &name in NATURAL {
            si.insert(name, constant_dimension(name).unwrap());
        }
        assert_eq!(
            infer_dimension(&actual, &si).unwrap().resolved().unwrap(),
            target
        );
    }

    #[test]
    fn schwarzschild_radius_hawking_temperature_and_black_hole_entropy() {
        let mut env = DimensionEnv::new();
        env.insert("M", MASS);
        env.insert("A", LENGTH.checked_scale(2).unwrap());
        check_formula(
            Expr::mul([Expr::integer(2), Expr::symbol("M")]),
            LENGTH,
            &env,
            &[Expr::symbol("G"), power("c", -2)],
        );
        check_formula(
            Expr::pow(Expr::mul([Expr::integer(8), pi(), Expr::symbol("M")]), -1).unwrap(),
            TEMPERATURE,
            &env,
            &[
                Expr::symbol("hbar"),
                power("c", 3),
                power("G", -1),
                power("k_B", -1),
            ],
        );
        check_formula(
            Expr::mul([Expr::symbol("A"), Expr::rational(1, 4).unwrap()]),
            Dimension::new([2, 1, -2, 0, -1, 0, 0]),
            &env,
            &[
                Expr::symbol("k_B"),
                power("c", 3),
                power("hbar", -1),
                power("G", -1),
            ],
        );
    }

    #[test]
    fn reduced_compton_wavelength_and_stefan_boltzmann_flux() {
        let mut env = DimensionEnv::new();
        env.insert("m", MASS);
        env.insert("T", TEMPERATURE);
        check_formula(
            power("m", -1),
            LENGTH,
            &env,
            &[Expr::symbol("hbar"), power("c", -1)],
        );
        check_formula(
            Expr::mul([
                Expr::pow(pi(), 2).unwrap(),
                Expr::rational(1, 60).unwrap(),
                power("T", 4),
            ]),
            Dimension::new([0, 1, -3, 0, 0, 0, 0]),
            &env,
            &[power("k_B", 4), power("hbar", -3), power("c", -2)],
        );
    }

    #[test]
    fn planck_length_mass_and_time_use_exact_half_powers() {
        for (target, numerators) in [(LENGTH, [1, -3, 1]), (MASS, [1, 1, -1]), (TIME, [1, -5, 1])] {
            let factors: Vec<_> = NATURAL
                .iter()
                .zip(numerators)
                .map(|(name, n)| {
                    Expr::pow_rational(Expr::symbol(name), BigRational::new(n.into(), 2.into()))
                        .unwrap()
                })
                .collect();
            check_formula(Expr::integer(1), target, &DimensionEnv::new(), &factors);
        }
    }

    #[test]
    fn sums_restore_each_term_and_retain_parent_guards() {
        let mut env = DimensionEnv::new();
        env.insert("p", Dimension::new([1, 1, -1, 0, 0, 0, 0]));
        env.insert("m", MASS);
        let energy_squared = Dimension::new([4, 2, -4, 0, 0, 0, 0]);
        let guard = DomainCondition::NonZero(Expr::symbol("m"));
        let input = Expr::add([power("p", 2), power("m", 2)]).with_domain_condition(guard.clone());
        let result = restore_natural_units(&input, energy_squared, &env, &["c"]).unwrap();
        let expected = Expr::add([
            Expr::mul([power("p", 2), power("c", 2)]),
            Expr::mul([power("m", 2), power("c", 4)]),
        ])
        .with_domain_condition(guard);
        assert_eq!(result, expected);
        assert_eq!(
            restore_natural_units(&result, energy_squared, &env, &["c"]).unwrap(),
            result
        );
        assert!(env.get("c").is_none());
    }

    #[test]
    fn summands_share_constraints_on_unknown_symbols() {
        let mut env = DimensionEnv::new();
        env.insert("m", MASS);
        let x = Expr::symbol("x");
        let sine = Expr::apply("sin", [x.clone()]);
        let consistent = Expr::add([sine.clone(), x.clone()]);
        let scalar = Dimension::dimensionless();
        assert_eq!(
            restore_natural_units(&consistent, scalar, &env, NATURAL).unwrap(),
            consistent
        );
        let product = Expr::mul([x, Expr::symbol("m")]);
        let conflict = Expr::add([sine, Expr::apply("exp", [product])]);
        assert!(matches!(
            restore_natural_units(&conflict, scalar, &env, NATURAL),
            Err(AnalysisError::Mismatch(_))
        ));
    }

    #[test]
    fn unknown_impossible_and_ambiguous_choices_are_distinct() {
        let mut env = DimensionEnv::new();
        let one = Expr::integer(1);
        assert_eq!(
            restore_natural_units(&one, LENGTH, &env, &["missing"]),
            Err(AnalysisError::UnknownConstant("missing".into()))
        );
        assert_eq!(
            restore_natural_units(&one, LENGTH, &env, &["h", "hbar"]),
            Err(AnalysisError::Inconsistent)
        );
        assert_eq!(
            restore_natural_units(&one, Dimension::dimensionless(), &env, &["h", "hbar"]),
            Err(AnalysisError::Underdetermined)
        );
        assert_eq!(
            restore_natural_units(&one, Dimension::custom("currency"), &env, NATURAL),
            Err(AnalysisError::Inconsistent)
        );
        assert_eq!(
            restore_natural_units(&one, Dimension::dimensionless(), &env, &[]).unwrap(),
            one
        );
        env.insert("c", MASS);
        assert_eq!(
            restore_natural_units(&one, LENGTH, &env, NATURAL),
            Err(AnalysisError::Inconsistent)
        );
    }

    #[test]
    fn differences_of_inline_exponents_can_exceed_i32() {
        let mut env = DimensionEnv::new();
        env.insert("x", Dimension::new([-i32::MAX, 0, i32::MAX, 0, 0, 0, 0]));
        let target = Dimension::new([i32::MAX, 0, -i32::MAX, 0, 0, 0, 0]);
        let result = restore_natural_units(&Expr::symbol("x"), target, &env, &["c"]).unwrap();
        let correction = Expr::pow(Expr::symbol("c"), 2 * i64::from(i32::MAX)).unwrap();
        assert_eq!(result, Expr::mul([Expr::symbol("x"), correction]));
    }

    #[test]
    fn cancelled_restoration_propagates_the_reason() {
        let token = CancellationToken::new();
        token.cancel();
        let result = with_cancellation(&token, || {
            restore_natural_units(&Expr::integer(1), LENGTH, &DimensionEnv::new(), NATURAL)
        });
        assert!(matches!(result, Err(AnalysisError::Cancelled(_))));
    }
}
