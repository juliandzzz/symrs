use symrs::math::DifferentiationError;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError, Symbol, sym};

use super::{
    LaxPair, Matrix, mkdv_lax_pair, nls_lax_pair, sine_gordon_lax_pair, toda_lax_pair,
    toda_time_matrix,
};
use crate::integrable_pde::{EvolutionJet, IntegrableError};
use crate::symbolic::{diff, integer, is_zero, ratio};

#[test]
fn continuous_curvature_differentiates_and_multiplies_in_order() -> Result<(), DifferentiationError>
{
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let (zero, one) = (integer(0), integer(1));
    let pair = LaxPair {
        space: [
            [sym("t"), one.clone(), zero.clone()],
            [zero.clone(), zero.clone(), zero.clone()],
            [zero.clone(), zero.clone(), zero.clone()],
        ],
        time: [
            [2 * sym("x"), zero.clone(), zero.clone()],
            [zero.clone(), zero.clone(), one.clone()],
            [zero.clone(), zero.clone(), zero.clone()],
        ],
    };
    let residual = pair.residual(|entry| diff(entry, &x), |entry| diff(entry, &t))?;
    assert_matrix_eq(
        &residual,
        &[
            [integer(-1), -2 * sym("x"), one],
            [zero.clone(), zero.clone(), zero.clone()],
            [zero.clone(), zero.clone(), zero],
        ],
    );
    Ok(())
}

#[test]
fn residuals_propagate_differentiation_errors() {
    let pair = LaxPair {
        space: [[integer(0)]],
        time: [[integer(0)]],
    };
    assert!(matches!(
        pair.residual(|_| Err("dx"), |_| Ok(integer(0))),
        Err("dx")
    ));
    assert!(matches!(
        pair.residual(|_| Ok(integer(0)), |_| Err("dt")),
        Err("dt")
    ));
    assert!(matches!(
        pair.lattice_residual(&pair.time, |_| Err("dt")),
        Err("dt")
    ));
}

#[test]
fn nls_compatibility_imposes_both_coupled_equations() -> Result<(), IntegrableError> {
    let z = sym("z");
    let (q, r) = (EvolutionJet::new("q"), EvolutionJet::new("r"));
    let (q0, r0) = (q.at(0), r.at(0));
    let pair = nls_lax_pair(&z, &q0, &r0, &q.at(1), &r.at(1));
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let q_rhs = &i * (q.at(2) - 2 * &q0 * &q0 * &r0);
    let r_rhs = -&i * (r.at(2) - 2 * &q0 * &r0 * &r0);
    let residual = |q_t: &Expr, r_t: &Expr| {
        pair.residual(
            |entry| Ok::<_, IntegrableError>(q.dx(entry)? + r.dx(entry)?),
            |entry| Ok(q.dt(entry, q_t)? + r.dt(entry, r_t)?),
        )
    };
    for row in residual(&q_rhs, &r_rhs)? {
        for entry in row {
            assert!(is_zero(&entry), "nonzero NLS curvature: {entry}");
        }
    }
    let q_t = sym("q_t");
    let r_t = sym("r_t");
    assert_matrix_eq(
        &residual(&q_t, &r_t)?,
        &[[integer(0), q_t - q_rhs], [r_t - r_rhs, integer(0)]],
    );
    Ok(())
}

#[test]
fn mkdv_compatibility_has_the_defocusing_sign() -> Result<(), IntegrableError> {
    let u = EvolutionJet::new("u");
    let (u0, ux) = (u.at(0), u.at(1));
    let pair = mkdv_lax_pair(&sym("z"), &u0, &ux, &u.at(2));
    let nonlinearity = 6 * &u0 * &u0 * &ux;
    let rhs = -u.at(3) + &nonlinearity;
    let residual = |u_t: &Expr| pair.residual(|entry| u.dx(entry), |entry| u.dt(entry, u_t));
    assert_matrix_eq(&residual(&rhs)?, &zero_matrix());
    let wrong_sign_rhs = -u.at(3) - &nonlinearity;
    let defect = -2 * nonlinearity;
    assert_matrix_eq(
        &residual(&wrong_sign_rhs)?,
        &[[integer(0), defect.clone()], [defect, integer(0)]],
    );
    Ok(())
}

#[test]
fn sine_gordon_compatibility_and_spectral_domain() -> Result<(), IntegrableError> {
    let (z, u, ux) = (sym("z"), sym("u"), sym("u_x"));
    let (u_symbol, ux_symbol) = (Symbol::new("u"), Symbol::new("u_x"));
    let pair = sine_gordon_lax_pair(&z, &u, &ux)?;
    let sine = Expr::apply("sin", [u.clone()]);
    let residual = |mixed: &Expr| {
        pair.residual(
            |entry| Ok::<_, DifferentiationError>(diff(entry, &u_symbol)? * &ux),
            |entry| Ok(diff(entry, &ux_symbol)? * mixed),
        )
    };
    let curvature = residual(&sine)?;
    assert_matrix_eq(&curvature, &zero_matrix());
    assert!(
        curvature[0][1]
            .domain_conditions()
            .contains(&DomainCondition::NonZero(z))
    );
    let half_defect = ratio(1, 2) * (sym("u_xt") - &sine);
    assert_matrix_eq(
        &residual(&sym("u_xt"))?,
        &[[integer(0), -&half_defect], [half_defect, integer(0)]],
    );
    assert!(matches!(
        sine_gordon_lax_pair(&integer(0), &u, &ux),
        Err(ExprError::UndefinedZeroPower)
    ));
    Ok(())
}

#[test]
fn toda_curvature_uses_shifted_time_and_exponential_bonds() -> Result<(), DifferentiationError> {
    let (z, p_previous, p) = (sym("z"), sym("p_previous"), sym("p"));
    let (q_previous, q, q_next) = (sym("q_previous"), sym("q"), sym("q_next"));
    let incoming_bond = Expr::apply("exp", [&q_previous - &q]);
    let outgoing_bond = Expr::apply("exp", [&q - &q_next]);
    let pair = toda_lax_pair(&z, &p, &p_previous, &incoming_bond);
    let next_time = toda_time_matrix(&z, &p, &outgoing_bond);
    let force = &incoming_bond - &outgoing_bond;
    let dt = |entry: &Expr| -> Result<Expr, DifferentiationError> {
        Ok(diff(entry, &Symbol::new("q_previous"))? * &p_previous
            + diff(entry, &Symbol::new("q"))? * &p
            + diff(entry, &Symbol::new("p"))? * &force)
    };
    assert_matrix_eq(&pair.lattice_residual(&next_time, dt)?, &zero_matrix());
    let unshifted = pair.lattice_residual(&pair.time, dt)?;
    assert!(is_zero(&(&unshifted[0][0] + &force)));
    assert!(
        !is_zero(&unshifted[0][0]),
        "unshifted Toda time matrix passed"
    );
    Ok(())
}

fn zero_matrix() -> Matrix<2> {
    std::array::from_fn(|_| std::array::from_fn(|_| integer(0)))
}

fn assert_matrix_eq<const N: usize>(actual: &Matrix<N>, expected: &Matrix<N>) {
    for (i, (actual_row, expected_row)) in actual.iter().zip(expected).enumerate() {
        for (j, (a, e)) in actual_row.iter().zip(expected_row).enumerate() {
            assert!(is_zero(&(a - e)), "entry ({i}, {j}): expected {e}, got {a}");
        }
    }
}
