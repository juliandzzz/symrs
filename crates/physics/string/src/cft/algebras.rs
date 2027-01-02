//! Standard free-field and conformal vertex superalgebras.

use num_rational::BigRational;
use num_traits::One;
use symrs_core::{Expr, int, rat};

use super::scalar::normalize;
use super::{CftError, Field, Generator, OpeAlgebra, Parity};

/// Installs a weight-one Heisenberg current with `J(z)J(w) ~ (z-w)^-2`.
pub fn install_free_boson(
    algebra: &mut OpeAlgebra,
    name: impl Into<String>,
) -> Result<Generator, CftError> {
    let current = Generator::new(name, Parity::Bosonic, BigRational::one());
    algebra.register(&current, &current, [(2, Field::one())])?;
    Ok(current)
}

/// Returns the Heisenberg stress tensor `1/2 :JJ:` (central charge 1).
pub fn free_boson_stress(algebra: &OpeAlgebra, current: &Generator) -> Field {
    let current = current.field();
    algebra.normal(&current, &current).scale(rational(1, 2))
}

/// Installs a weight-1/2 Majorana fermion with `psi(z)psi(w) ~ (z-w)^-1`.
pub fn install_free_fermion(
    algebra: &mut OpeAlgebra,
    name: impl Into<String>,
) -> Result<Generator, CftError> {
    let fermion = Generator::new(
        name,
        Parity::Fermionic,
        BigRational::new(1.into(), 2.into()),
    );
    algebra.register(&fermion, &fermion, [(1, Field::one())])?;
    Ok(fermion)
}

/// Returns the Majorana stress tensor `1/2 :(d psi) psi:` (central charge 1/2).
pub fn free_fermion_stress(algebra: &OpeAlgebra, fermion: &Generator) -> Field {
    let fermion = fermion.field();
    algebra
        .normal(&algebra.derivative(&fermion, 1), &fermion)
        .scale(rational(1, 2))
}

/// Installs a fermionic pair `(b, c)` of weights `(lambda, 1-lambda)`.
/// Both ordered cross OPEs have a unit simple pole.
pub fn install_bc(
    algebra: &mut OpeAlgebra,
    b_name: impl Into<String>,
    c_name: impl Into<String>,
    b_weight: BigRational,
) -> Result<(Generator, Generator), CftError> {
    install_first_order(algebra, b_name, c_name, b_weight, Parity::Fermionic)
}

/// Returns `-lambda :b (d c): + (1-lambda) :(d b) c:` for an installed `bc` pair.
/// Its central charge is `-2(6 lambda^2 - 6 lambda + 1)`.
pub fn bc_stress(algebra: &OpeAlgebra, b: &Generator, c: &Generator) -> Field {
    first_order_stress_with_weight(
        algebra,
        b,
        c,
        Expr::from_normalized_rational(b.weight().clone()),
    )
}

/// Installs a bosonic pair `(beta, gamma)` of weights `(lambda, 1-lambda)`.
/// The `beta(z)gamma(w)` simple pole is +1; the reverse simple pole is -1.
pub fn install_beta_gamma(
    algebra: &mut OpeAlgebra,
    beta_name: impl Into<String>,
    gamma_name: impl Into<String>,
    beta_weight: BigRational,
) -> Result<(Generator, Generator), CftError> {
    install_first_order(algebra, beta_name, gamma_name, beta_weight, Parity::Bosonic)
}

/// Returns `lambda :beta (d gamma): + (lambda-1) :(d beta) gamma:` for an
/// installed `beta-gamma` pair.
/// Its central charge is `2(6 lambda^2 - 6 lambda + 1)`.
pub fn beta_gamma_stress(algebra: &OpeAlgebra, beta: &Generator, gamma: &Generator) -> Field {
    first_order_stress_with_weight(
        algebra,
        beta,
        gamma,
        Expr::from_normalized_rational(beta.weight().clone()),
    )
}

/// Returns the stress family of an installed `bc` or `beta-gamma` pair.
/// The first generator has weight `first_weight` under this stress tensor;
/// the second has weight `1 - first_weight`. The installed rational grading
/// metadata is unchanged. The coefficient may be a formal scalar expression.
pub fn first_order_stress_with_weight(
    algebra: &OpeAlgebra,
    first: &Generator,
    second: &Generator,
    first_weight: Expr,
) -> Field {
    let sign = match first.parity() {
        Parity::Fermionic => -1,
        Parity::Bosonic => 1,
    };
    let first_coefficient = Expr::mul([int(sign), first_weight]);
    let second_coefficient = Expr::add([first_coefficient.clone(), int(-sign)]);
    let first = first.field();
    let second = second.field();
    algebra
        .normal(&first, &algebra.derivative(&second, 1))
        .scale(first_coefficient)
        .plus(
            &algebra
                .normal(&algebra.derivative(&first, 1), &second)
                .scale(second_coefficient),
        )
}

/// Installs a Virasoro generator of the given exact central charge.
pub fn install_virasoro(
    algebra: &mut OpeAlgebra,
    name: impl Into<String>,
    central_charge: Expr,
) -> Result<Generator, CftError> {
    let t = Generator::new(name, Parity::Bosonic, BigRational::from_integer(2.into()));
    let central = Field::scalar(Expr::mul([rational(1, 2), central_charge]));
    algebra.register(
        &t,
        &t,
        primary_poles(algebra, &t).into_iter().chain([(4, central)]),
    )?;
    Ok(t)
}

/// Installs the N=1 super-Virasoro pair `(T, G)` with
/// `G(z)G(w) ~ (2c/3)(z-w)^-3 + 2T(w)(z-w)^-1`.
/// Registration is atomic.
pub fn install_super_virasoro(
    algebra: &mut OpeAlgebra,
    t_name: impl Into<String>,
    g_name: impl Into<String>,
    central_charge: Expr,
) -> Result<(Generator, Generator), CftError> {
    let (t_name, g_name) = distinct_names(t_name, g_name)?;
    let mut staged = algebra.clone();
    let t = install_virasoro(&mut staged, t_name, central_charge.clone())?;
    let g = Generator::new(
        g_name,
        Parity::Fermionic,
        BigRational::new(3.into(), 2.into()),
    );
    staged.register(&t, &g, primary_poles(&staged, &g))?;
    staged.register(
        &g,
        &g,
        [
            (
                3,
                Field::scalar(Expr::mul([rational(2, 3), central_charge])),
            ),
            (1, t.field().scale(int(2))),
        ],
    )?;
    *algebra = staged;
    Ok((t, g))
}

/// Installs the Zamolodchikov W3 generators `(T, W)`, with `W` of weight 3
/// and `W(z)W(w) ~ (c/3)(z-w)^-6 + ...`.
///
/// The coefficient of `Lambda = :TT: - (3/10) d^2 T` in the double pole is
/// `32/(22 + 5c)`. Registration is atomic and returns
/// [`CftError::SingularCentralCharge`] at `c = -22/5`.
pub fn install_w3(
    algebra: &mut OpeAlgebra,
    t_name: impl Into<String>,
    w_name: impl Into<String>,
    central_charge: Expr,
) -> Result<(Generator, Generator), CftError> {
    let denominator = normalize(Expr::add([
        int(22),
        Expr::mul([int(5), central_charge.clone()]),
    ]));
    if denominator.is_zero() {
        return Err(CftError::SingularCentralCharge);
    }
    let nonlinear = Expr::mul([int(32), Expr::pow(denominator, -1)?]);

    let (t_name, w_name) = distinct_names(t_name, w_name)?;
    let mut staged = algebra.clone();
    let t = install_virasoro(&mut staged, t_name, central_charge.clone())?;
    let w = Generator::new(w_name, Parity::Bosonic, BigRational::from_integer(3.into()));
    staged.register(&t, &w, primary_poles(&staged, &w))?;
    staged.register(
        &w,
        &w,
        w3_self_poles(&staged, &t, central_charge, nonlinear),
    )?;
    *algebra = staged;
    Ok((t, w))
}

fn install_first_order(
    algebra: &mut OpeAlgebra,
    first_name: impl Into<String>,
    second_name: impl Into<String>,
    weight: BigRational,
    parity: Parity,
) -> Result<(Generator, Generator), CftError> {
    let (first_name, second_name) = distinct_names(first_name, second_name)?;
    let complement = BigRational::one() - &weight;
    let first = Generator::new(first_name, parity, weight);
    let second = Generator::new(second_name, parity, complement);
    algebra.register(&first, &second, [(1, Field::one())])?;
    Ok((first, second))
}

fn primary_poles(algebra: &OpeAlgebra, generator: &Generator) -> [(usize, Field); 2] {
    let field = generator.field();
    [
        (
            2,
            field.scale(Expr::from_normalized_rational(generator.weight().clone())),
        ),
        (1, algebra.derivative(&field, 1)),
    ]
}

fn w3_self_poles(
    algebra: &OpeAlgebra,
    t: &Generator,
    central_charge: Expr,
    nonlinear: Expr,
) -> [(usize, Field); 5] {
    let t = t.field();
    let d2t = algebra.derivative(&t, 2);
    let descendant = d2t.scale(rational(3, 10));
    let lambda = algebra.normal(&t, &t).minus(&descendant);
    let quadratic = lambda.scale(nonlinear);
    let d3t = algebra.derivative(&d2t, 1);
    [
        (
            6,
            Field::scalar(Expr::mul([rational(1, 3), central_charge])),
        ),
        (4, t.scale(int(2))),
        (3, algebra.derivative(&t, 1)),
        (2, quadratic.plus(&descendant)),
        (
            1,
            algebra
                .derivative(&quadratic, 1)
                .scale(rational(1, 2))
                .plus(&d3t.scale(rational(1, 15))),
        ),
    ]
}

fn distinct_names(
    first: impl Into<String>,
    second: impl Into<String>,
) -> Result<(String, String), CftError> {
    let first = first.into();
    let second = second.into();
    if first == second {
        return Err(CftError::DuplicateGeneratorName(first));
    }
    Ok((first, second))
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    rat(numerator, denominator).expect("fixed nonzero denominator")
}

#[cfg(test)]
mod tests {
    use symrs_core::sym;

    use super::*;
    use crate::cft::{Jet, Poles};

    #[test]
    fn free_fields_realize_super_virasoro_at_c_three_halves() {
        let mut algebra = OpeAlgebra::default();
        let j = install_free_boson(&mut algebra, "J").unwrap();
        let psi = install_free_fermion(&mut algebra, "psi").unwrap();
        let boson_t = free_boson_stress(&algebra, &j);
        let fermion_t = free_fermion_stress(&algebra, &psi);
        let (j, psi) = (j.field(), psi.field());

        assert_eq!(algebra.ope(&j, &j), Poles::from([(2, Field::one())]));
        assert_eq!(algebra.ope(&psi, &psi), Poles::from([(1, Field::one())]));
        assert!(algebra.ope(&j, &psi).is_empty());
        assert!(algebra.normal(&psi, &psi).is_zero());
        assert_virasoro(&algebra, &boson_t, int(1));
        assert_virasoro(&algebra, &fermion_t, rational(1, 2));
        assert_primary(&algebra, &boson_t, &j, int(1));
        assert_primary(&algebra, &fermion_t, &psi, rational(1, 2));

        let total_t = boson_t.plus(&fermion_t);
        let g = algebra.normal(&j, &psi);
        assert_virasoro(&algebra, &total_t, rational(3, 2));
        assert_primary(&algebra, &total_t, &g, rational(3, 2));
        assert_eq!(
            algebra.ope(&g, &g),
            Poles::from([(3, Field::one()), (1, total_t.scale(int(2)))])
        );
    }

    #[test]
    fn bc_stress_intertwines_both_weights_and_has_fermionic_central_charge() {
        for (weight, complement, central_charge) in
            [((2, 1), (-1, 1), (-26, 1)), ((-2, 3), (5, 3), (-46, 3))]
        {
            let mut algebra = OpeAlgebra::default();
            let (b, c) = install_bc(&mut algebra, "b", "c", as_weight(weight)).unwrap();
            let stress = bc_stress(&algebra, &b, &c);
            let (b, c) = (b.field(), c.field());

            assert_eq!(algebra.ope(&b, &c), Poles::from([(1, Field::one())]));
            assert_eq!(algebra.ope(&c, &b), Poles::from([(1, Field::one())]));
            assert!(algebra.ope(&b, &b).is_empty());
            assert!(algebra.ope(&c, &c).is_empty());
            assert_primary(&algebra, &stress, &b, rational(weight.0, weight.1));
            assert_primary(&algebra, &stress, &c, rational(complement.0, complement.1));
            assert_virasoro(
                &algebra,
                &stress,
                rational(central_charge.0, central_charge.1),
            );
        }
    }

    #[test]
    fn beta_gamma_stress_intertwines_both_weights_and_has_bosonic_central_charge() {
        for (weight, complement, central_charge) in
            [((3, 2), (-1, 2), (11, 1)), ((7, 5), (-2, 5), (218, 25))]
        {
            let mut algebra = OpeAlgebra::default();
            let (beta, gamma) =
                install_beta_gamma(&mut algebra, "z-beta", "a-gamma", as_weight(weight)).unwrap();
            let stress = beta_gamma_stress(&algebra, &beta, &gamma);
            let (beta, gamma) = (beta.field(), gamma.field());

            assert_eq!(algebra.ope(&beta, &gamma), Poles::from([(1, Field::one())]));
            assert_eq!(
                algebra.ope(&gamma, &beta),
                Poles::from([(1, Field::scalar(int(-1)))])
            );
            assert!(algebra.ope(&beta, &beta).is_empty());
            assert!(algebra.ope(&gamma, &gamma).is_empty());
            assert_primary(&algebra, &stress, &beta, rational(weight.0, weight.1));
            assert_primary(
                &algebra,
                &stress,
                &gamma,
                rational(complement.0, complement.1),
            );
            assert_virasoro(
                &algebra,
                &stress,
                rational(central_charge.0, central_charge.1),
            );
        }
    }

    #[test]
    fn symbolic_ghost_stresses_have_the_exact_central_polynomial_and_shifted_weights() {
        let mut algebra = OpeAlgebra::default();
        let systems = [
            (
                install_bc(&mut algebra, "b", "c", as_weight((2, 1))).unwrap(),
                -2,
            ),
            (
                install_beta_gamma(&mut algebra, "beta", "gamma", as_weight((3, 2))).unwrap(),
                2,
            ),
        ];
        let lambda = sym("lambda");
        let complement = Expr::add([int(1), -&lambda]);
        let central_polynomial = Expr::add([
            Expr::mul([int(6), Expr::pow(lambda.clone(), 2).unwrap()]),
            Expr::mul([int(-6), lambda.clone()]),
            int(1),
        ]);
        for ((first, second), central_sign) in systems {
            let stress = first_order_stress_with_weight(&algebra, &first, &second, lambda.clone());
            assert_primary(&algebra, &stress, &first.field(), lambda.clone());
            assert_primary(&algebra, &stress, &second.field(), complement.clone());
            let central_charge = Expr::mul([int(central_sign), central_polynomial.clone()]);
            assert_virasoro(&algebra, &stress, central_charge);
        }
    }

    #[test]
    fn first_order_systems_reject_a_single_name_for_both_generators() {
        let mut algebra = OpeAlgebra::default();
        assert!(matches!(
            install_bc(&mut algebra, "ghost", "ghost", as_weight((1, 2))),
            Err(CftError::DuplicateGeneratorName(name)) if name == "ghost"
        ));
        assert!(matches!(
            install_beta_gamma(&mut algebra, "ghost", "ghost", as_weight((1, 2))),
            Err(CftError::DuplicateGeneratorName(name)) if name == "ghost"
        ));
    }

    #[test]
    fn super_virasoro_satisfies_every_generator_jacobi_identity_at_symbolic_charge() {
        let mut algebra = OpeAlgebra::default();
        let central_charge = sym("c");
        let (t, g) =
            install_super_virasoro(&mut algebra, "T", "G", central_charge.clone()).unwrap();
        let (t_field, g_field) = (t.field(), g.field());
        assert_eq!(t.parity(), Parity::Bosonic);
        assert_eq!(g.parity(), Parity::Fermionic);
        assert_virasoro(&algebra, &t_field, central_charge.clone());
        assert_primary(&algebra, &t_field, &g_field, rational(3, 2));
        assert_eq!(
            algebra.ope(&g_field, &g_field),
            Poles::from([
                (
                    3,
                    Field::scalar(Expr::mul([rational(2, 3), central_charge]))
                ),
                (1, t_field.scale(int(2))),
            ])
        );
        assert_all_generator_jacobi(&algebra, &[t, g]);
    }

    #[test]
    fn w3_satisfies_every_generator_jacobi_identity_at_symbolic_charge() {
        let mut algebra = OpeAlgebra::default();
        let (t, w) = install_w3(&mut algebra, "T", "W", sym("c")).unwrap();
        assert_all_generator_jacobi(&algebra, &[t, w]);
    }

    #[test]
    fn w3_poles_at_c_four_match_the_ordered_mode_basis() {
        let mut algebra = OpeAlgebra::default();
        let (t, w) = install_w3(&mut algebra, "T", "W", int(4)).unwrap();
        let w = w.field();
        assert_virasoro(&algebra, &t.field(), int(4));
        assert_primary(&algebra, &t.field(), &w, int(3));
        assert_eq!(
            algebra.ope(&w, &w),
            Poles::from([
                (6, Field::scalar(rational(4, 3))),
                (4, t.field().scale(int(2))),
                (3, jets(&t, &[1])),
                (
                    2,
                    jets(&t, &[0, 0])
                        .scale(rational(16, 21))
                        .plus(&jets(&t, &[2]).scale(rational(1, 14)))
                ),
                (
                    1,
                    jets(&t, &[0, 1])
                        .scale(rational(16, 21))
                        .minus(&jets(&t, &[3]).scale(rational(1, 9)))
                ),
            ])
        );
    }

    #[test]
    fn w3_without_the_quasiprimary_has_a_nonzero_jacobi_residual() {
        let mut algebra = OpeAlgebra::default();
        let t = install_virasoro(&mut algebra, "T", int(4)).unwrap();
        let w = Generator::new("W", Parity::Bosonic, as_weight((3, 1)));
        algebra
            .register(&t, &w, [(2, w.field().scale(int(3))), (1, jets(&w, &[1]))])
            .unwrap();
        algebra
            .register(
                &w,
                &w,
                [
                    (6, Field::scalar(rational(4, 3))),
                    (4, t.field().scale(int(2))),
                    (3, jets(&t, &[1])),
                    (2, jets(&t, &[2]).scale(rational(3, 10))),
                    (1, jets(&t, &[3]).scale(rational(1, 15))),
                ],
            )
            .unwrap();

        let residual = algebra.jacobi(&t.field(), &w.field(), &w.field());
        // L_2 gives 18/5 T on the incomplete pole 2, whereas [L_2, W_-1] gives 10 T.
        assert_eq!(
            residual.get(&(4, 2)),
            Some(&t.field().scale(rational(-32, 5)))
        );
    }

    #[test]
    fn w3_rejects_an_algebraically_singular_charge_without_installing_t() {
        let mut algebra = OpeAlgebra::default();
        let x = sym("x");
        let equivalent_to_singular = Expr::add([
            Expr::mul([int(2), Expr::add([x.clone(), int(-1)])]),
            Expr::mul([int(-2), x]),
            rational(-12, 5),
        ]);
        for central_charge in [rational(-22, 5), equivalent_to_singular] {
            assert!(matches!(
                install_w3(&mut algebra, "T", "W", central_charge),
                Err(CftError::SingularCentralCharge)
            ));
        }
        assert!(install_virasoro(&mut algebra, "T", int(1)).is_ok());
    }

    #[test]
    fn failed_final_registration_never_leaves_a_partial_conformal_algebra() {
        let mut algebra = OpeAlgebra::default();
        let w = Generator::new("W", Parity::Bosonic, as_weight((3, 1)));
        let g = Generator::new("G", Parity::Fermionic, as_weight((3, 2)));
        algebra.register(&w, &w, [(6, Field::one())]).unwrap();
        algebra.register(&g, &g, [(3, Field::one())]).unwrap();

        assert!(matches!(
            install_w3(&mut algebra, "T", "W", int(4)),
            Err(CftError::DuplicatePair(left, right)) if left == "W" && right == "W"
        ));
        assert!(matches!(
            install_super_virasoro(&mut algebra, "T", "G", int(4)),
            Err(CftError::DuplicatePair(left, right)) if left == "G" && right == "G"
        ));
        assert!(install_virasoro(&mut algebra, "T", int(1)).is_ok());
    }

    fn assert_virasoro(algebra: &OpeAlgebra, stress: &Field, central_charge: Expr) {
        assert_eq!(
            algebra.ope(stress, stress),
            Poles::from([
                (
                    4,
                    Field::scalar(Expr::mul([rational(1, 2), central_charge]))
                ),
                (2, stress.scale(int(2))),
                (1, algebra.derivative(stress, 1)),
            ])
        );
    }

    fn assert_primary(algebra: &OpeAlgebra, stress: &Field, primary: &Field, weight: Expr) {
        assert_eq!(
            algebra.ope(stress, primary),
            Poles::from([
                (2, primary.scale(weight)),
                (1, algebra.derivative(primary, 1))
            ])
        );
    }

    fn assert_all_generator_jacobi(algebra: &OpeAlgebra, generators: &[Generator]) {
        for a in generators {
            for b in generators {
                for c in generators {
                    let residual = algebra.jacobi(&a.field(), &b.field(), &c.field());
                    assert!(
                        residual.is_empty(),
                        "Jacobi({}, {}, {}) residual: {residual:?}",
                        a.name(),
                        b.name(),
                        c.name(),
                    );
                }
            }
        }
    }

    fn as_weight((numerator, denominator): (i64, i64)) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn jets(generator: &Generator, orders: &[usize]) -> Field {
        Field::word(
            orders
                .iter()
                .map(|&order| Jet {
                    generator: generator.clone(),
                    order,
                })
                .collect(),
        )
    }
}
