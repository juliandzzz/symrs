//! Exact minimal-subtraction RG functions for the Gross–Neveu and Landau–Potts models.
//! The finite polynomials are formal loop truncations, not convergence estimates.

use symrs_core::{Expr, ExprError};
use thiserror::Error;

mod gross_neveu;
mod potts;

pub use gross_neveu::{GrossNeveuRg, gross_neveu};
pub use potts::{PottsRg, potts};

/// Highest loop order to retain, not the highest power of the coupling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoopOrder {
    One = 1,
    Two,
    Three,
    Four,
}

/// Errors in constructing a critical model’s loop truncation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum CriticalRgError {
    #[error("the general-q Landau–Potts functions are implemented through three loops only")]
    UnsupportedPottsOrder,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

fn coupling_terms<const N: usize>(
    g: &Expr,
    order: LoopOrder,
    first_power: u32,
    stride: usize,
    coefficients: [Expr; N],
) -> Result<Expr, ExprError> {
    let terms = (first_power..)
        .step_by(stride)
        .zip(coefficients.into_iter().take(order as usize))
        .map(|(power, coefficient)| Ok(Expr::mul([coefficient, Expr::pow(g.clone(), power)?])))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(terms))
}

fn scaled(expr: Expr, numerator: i64, denominator: i64) -> Result<Expr, ExprError> {
    Ok(Expr::mul([Expr::rational(numerator, denominator)?, expr]))
}

fn parameter_poly(parameter: &Expr, coefficients: &[i64]) -> Expr {
    coefficients
        .iter()
        .rev()
        .fold(Expr::integer(0), |sum, &c| parameter * sum + c)
}

fn zeta3() -> Expr {
    Expr::apply("zeta", [Expr::integer(3)])
}

#[cfg(test)]
mod tests {
    use symrs::math::calculus::differentiate;
    use symrs_algebra::Polynomial;
    use symrs_core::{Expr, Symbol, substitute};

    use super::{CriticalRgError, LoopOrder, gross_neveu, potts};

    #[test]
    fn gross_neveu_reproduces_four_loop_chiral_ising_exponents() {
        let g = Expr::symbol("g");
        let eps = Expr::symbol("eps");
        let rg = gross_neveu(&Expr::integer(4), &g, &eps, LoopOrder::Four).unwrap();

        // Gracey–Luthe–Schröder, Eqs. (5.1)–(5.3), for tr(1) = 2.
        let fixed = series(
            &eps,
            [
                (1, ratio(1, 3)),
                (2, ratio(1, 18)),
                (3, ratio(1, 48)),
                (4, zeta_linear((-31, 2592), (-1, 24))),
            ],
        );
        let at_fixed = |expression: &Expr| replace(expression, g.clone(), fixed.clone());
        assert_through(at_fixed(rg.beta()), Expr::integer(0), "eps", 5);
        assert_through(
            at_fixed(rg.gamma_psi()),
            series(
                &eps,
                [
                    (2, ratio(7, 72)),
                    (3, ratio(-7, 432)),
                    (4, ratio(7, 10_368)),
                ],
            ),
            "eps",
            4,
        );
        let eta_phi = Expr::add([
            Expr::integer(2),
            eps.clone(),
            times(2, at_fixed(rg.gamma_phi())),
        ]);
        assert_eq!(rg.gamma_phi(), rg.gamma_mass());
        assert_through(
            eta_phi,
            series(
                &eps,
                [
                    (0, Expr::integer(2)),
                    (1, ratio(-4, 3)),
                    (2, ratio(-7, 36)),
                    (3, ratio(7, 54)),
                    (4, zeta_linear((91, 5184), (91, 432))),
                ],
            ),
            "eps",
            4,
        );
        // The calculus backend recognizes unary ζ(3) as a binary Hurwitz head; lift the constant.
        let z = Expr::symbol("zeta3");
        let lifted_beta = replace(rg.beta(), zeta3(), z.clone());
        let slope = differentiate(&lifted_beta, &Symbol::new("g")).unwrap();
        let slope = replace(&slope, z, zeta3());
        assert_through(
            times(-1, at_fixed(&slope)),
            series(
                &eps,
                [
                    (1, Expr::integer(1)),
                    (2, ratio(-1, 6)),
                    (3, ratio(-5, 72)),
                    (4, zeta_linear((35, 216), (3, 8))),
                ],
            ),
            "eps",
            4,
        );
    }

    #[test]
    fn potts_reproduces_three_loop_percolation_exponents() {
        // Eqs. (33), (36), (38) of arXiv:2103.16224, after transforming the
        // paper’s percolation coupling by an imaginary unit to the real Potts convention.
        assert_potts_fixed_point(
            1,
            [
                ratio(7, 2),
                ratio(-671, 72),
                zeta_linear((414_031, 10_368), (93, 4)),
            ],
            [
                ratio(-1, 21),
                ratio(-206, 9261),
                zeta_linear((-93_619, 8_168_202), (256, 7203)),
            ],
            [
                ratio(-5, 21),
                ratio(-653, 18_522),
                zeta_linear((-332_009, 32_672_808), (356, 7203)),
            ],
        );
    }

    #[test]
    fn potts_reproduces_spanning_forest_and_three_state_exponents() {
        // Safari–Vacca–Zanusso, Eqs. (19), (22) and ancillary coupling beta.
        assert_potts_fixed_point(
            0,
            [
                Expr::integer(5),
                ratio(-335, 18),
                zeta_linear((144_889, 1296), (53, 1)),
            ],
            [
                ratio(-1, 15),
                ratio(-7, 225),
                zeta_linear((-269, 16_875), (26, 625)),
            ],
            [
                ratio(-1, 3),
                ratio(-1, 30),
                zeta_linear((-173, 27_000), (4, 125)),
            ],
        );
        assert_potts_fixed_point(
            3,
            [
                ratio(1, 2),
                ratio(-83, 72),
                zeta_linear((-10_627, 10_368), (-1, 4)),
            ],
            [ratio(1, 3), ratio(4, 3), ratio(443, 27)],
            [
                ratio(5, 3),
                ratio(139, 18),
                zeta_linear((20_309, 216), (4, 1)),
            ],
        );
    }

    #[test]
    fn two_loop_truncations_use_model_specific_coupling_powers() {
        let g = Expr::symbol("g");
        let eps = Expr::symbol("eps");
        let gn = gross_neveu(&Expr::integer(4), &g, &eps, LoopOrder::Two).unwrap();
        let potts = potts(&Expr::integer(1), &g, &eps, LoopOrder::Two).unwrap();
        for (actual, expected) in [
            (
                gn.beta(),
                series(
                    &g,
                    [(1, eps.clone()), (2, Expr::integer(-3)), (3, ratio(3, 2))],
                ),
            ),
            (gn.gamma_psi(), series(&g, [(2, ratio(7, 8))])),
            (
                gn.gamma_mass(),
                series(&g, [(1, ratio(-7, 2)), (2, ratio(7, 8))]),
            ),
            (
                potts.beta(),
                series(
                    &g,
                    [
                        (1, Expr::mul([ratio(-1, 2), eps])),
                        (3, ratio(7, 4)),
                        (5, ratio(-671, 144)),
                    ],
                ),
            ),
            (
                potts.gamma_phi(),
                series(&g, [(2, ratio(-1, 12)), (4, ratio(37, 432))]),
            ),
            (
                potts.gamma_mass_squared(),
                series(&g, [(2, ratio(-5, 6)), (4, ratio(193, 108))]),
            ),
        ] {
            assert_through(actual.clone(), expected, "g", u32::MAX);
        }
    }

    #[test]
    fn degenerate_flavor_and_state_counts_have_the_documented_limits() {
        let g = Expr::symbol("g");
        let eps = Expr::symbol("eps");
        let zero = Expr::integer(0);
        let thirring = gross_neveu(&Expr::integer(1), &g, &eps, LoopOrder::Four).unwrap();
        assert_eq!(thirring.beta(), &Expr::mul([eps.clone(), g.clone()]));
        let one_majorana = gross_neveu(&ratio(1, 2), &g, &eps, LoopOrder::Four).unwrap();
        assert_eq!(one_majorana.gamma_psi(), &zero);
        assert_eq!(one_majorana.gamma_mass(), &zero);

        let q = Expr::symbol("q");
        let formal = potts(&q, &g, &eps, LoopOrder::Three).unwrap();
        assert_eq!(
            replace(formal.gamma_phi(), q.clone(), Expr::integer(2)),
            zero
        );
        assert_eq!(
            replace(formal.gamma_mass_squared(), q, Expr::integer(2)),
            zero
        );
        let leading_degenerate = potts(&ratio(10, 3), &g, &eps, LoopOrder::One).unwrap();
        assert_eq!(
            leading_degenerate.beta(),
            &Expr::mul([ratio(-1, 2), eps.clone(), g.clone()])
        );
        assert_eq!(
            potts(&Expr::integer(1), &g, &eps, LoopOrder::Four),
            Err(CriticalRgError::UnsupportedPottsOrder),
        );
    }

    fn assert_potts_fixed_point(
        q: i64,
        eps_coeff: [Expr; 3],
        eta_coeff: [Expr; 3],
        thermal_coeff: [Expr; 3],
    ) {
        // Parametrize the formal fixed point by g and compose ε(g), avoiding √ε and any branch choice.
        let g = Expr::symbol("g");
        let eps_at_fixed = series(&g, [2, 4, 6].into_iter().zip(eps_coeff));
        let rg = potts(&Expr::integer(q), &g, &eps_at_fixed, LoopOrder::Three).unwrap();
        assert_through(rg.beta().clone(), Expr::integer(0), "g", 7);
        assert_through(
            times(2, rg.gamma_phi().clone()),
            series(&eps_at_fixed, (1..=3).zip(eta_coeff)),
            "g",
            6,
        );
        assert_through(
            rg.gamma_mass_squared().clone(),
            series(&eps_at_fixed, (1..=3).zip(thermal_coeff)),
            "g",
            6,
        );
    }

    fn assert_through(actual: Expr, expected: Expr, variable: &str, order: u32) {
        let residual = Expr::add([actual, times(-1, expected)]);
        // Treat ζ(3) as an independent formal generator: compare its coefficient exactly.
        let residual = replace(&residual, zeta3(), Expr::symbol("zeta3"));
        let polynomial = Polynomial::from_expr(&residual).expect("exact polynomial residual");
        let index = polynomial
            .variables()
            .iter()
            .position(|v| v.name() == variable);
        for (powers, coefficient) in polynomial.terms() {
            assert!(
                index.map_or(0, |i| powers[i]) > order,
                "unexpected difference {coefficient} at monomial {powers:?} in {residual}",
            );
        }
    }

    fn replace(expression: &Expr, from: Expr, to: Expr) -> Expr {
        substitute(expression, &[(from, to)].into_iter().collect()).unwrap()
    }

    fn series(variable: &Expr, terms: impl IntoIterator<Item = (u32, Expr)>) -> Expr {
        Expr::add(terms.into_iter().map(|(power, coefficient)| {
            if power == 0 {
                coefficient
            } else {
                Expr::mul([coefficient, Expr::pow(variable.clone(), power).unwrap()])
            }
        }))
    }

    fn times(integer: i64, expression: Expr) -> Expr {
        Expr::mul([Expr::integer(integer), expression])
    }

    fn ratio(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn zeta_linear(rational: (i64, i64), irrational: (i64, i64)) -> Expr {
        Expr::add([
            ratio(rational.0, rational.1),
            Expr::mul([ratio(irrational.0, irrational.1), zeta3()]),
        ])
    }

    fn zeta3() -> Expr {
        Expr::apply("zeta", [Expr::integer(3)])
    }
}
