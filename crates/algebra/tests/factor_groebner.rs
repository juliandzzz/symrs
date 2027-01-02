use num_bigint::BigInt;
use num_traits::One;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial,
};
use symrs_algebra::{
    Expr, FactorizationLimits, FactorizationOutcome, GcdLimits, GroebnerBasis, GroebnerLimits,
    Polynomial, Symbol, factor_univariate_polynomial,
};

#[path = "fixtures/factor_groebner.rs"]
mod fixtures;

use fixtures::{
    cyclic_4, degree_24_product, eisenstein, katsura, polynomial, power, three_variable_product, x,
};

#[test]
fn polynomial_work_budgets_are_opt_in() {
    assert_eq!(GcdLimits::default(), GcdLimits::unbounded());
    assert_eq!(
        FactorizationLimits::default(),
        FactorizationLimits::unbounded()
    );
    assert_eq!(GroebnerLimits::default(), GroebnerLimits::unbounded());
}

#[test]
fn univariate_factors_reconstruct_eisenstein_products() {
    let (input, expected) = degree_24_product();
    assert_univariate_factors(&input, &expected);

    let wide = Expr::add([
        power(x("x"), 2),
        Expr::mul([Expr::integer(BigInt::one() << 80usize), x("x")]),
        Expr::integer(2),
    ]);
    let expected = vec![(wide, 3), (eisenstein(3, 5), 1)];
    let input = polynomial(Expr::mul(
        [Expr::rational(-11, 13).unwrap()].into_iter().chain(
            expected
                .iter()
                .map(|(factor, exp)| power(factor.clone(), *exp)),
        ),
    ));
    assert_univariate_factors(&input, &expected);
}

fn assert_univariate_factors(input: &Polynomial, expected: &[(Expr, u32)]) {
    let outcome = factor_univariate_polynomial(input).unwrap();
    let FactorizationOutcome::Complete(result) = outcome else {
        panic!("expected a complete factorization: {outcome:?}");
    };
    assert_eq!(result.factors().len(), expected.len());
    for (expected, multiplicity) in expected {
        // These designated factors are independently irreducible by Eisenstein.
        let expected = polynomial(expected.clone());
        assert!(result.factors().iter().any(
            |factor| factor.polynomial() == &expected && factor.multiplicity() == *multiplicity
        ));
    }
    let rebuilt = Expr::mul(
        std::iter::once(
            Expr::rational(result.unit().numer().clone(), result.unit().denom().clone()).unwrap(),
        )
        .chain(
            result
                .factors()
                .iter()
                .map(|f| power(f.polynomial().to_expr(), f.multiplicity())),
        ),
    );
    assert_eq!(polynomial(rebuilt), *input);
}

#[test]
fn multivariate_factors_reconstruct_repeated_product() {
    let (input, expected) = three_variable_product();
    let outcome = factor_multivariate_polynomial(&input).unwrap();
    let MultivariateFactorizationOutcome::Complete(result) = outcome else {
        panic!("expected a complete factorization: {outcome:?}");
    };
    // The degree-two factor is primitive of degree one in y, with unit y-coefficient.
    assert_eq!(result.factors().len(), expected.len());
    for (expected, multiplicity) in expected {
        assert!(result.factors().iter().any(
            |factor| factor.polynomial() == &expected && factor.multiplicity() == multiplicity
        ));
    }
    let rebuilt = Expr::mul(
        std::iter::once(Expr::from_rational(result.unit().clone()).unwrap()).chain(
            result
                .factors()
                .iter()
                .map(|factor| power(factor.polynomial().to_expr(), factor.multiplicity())),
        ),
    );
    assert_eq!(polynomial(rebuilt), input);
}

fn basis_rows(basis: &GroebnerBasis) -> Vec<Polynomial> {
    basis.cloned_polynomials_where(|_| true)
}

fn aligned_terms(row: &Polynomial, vars: &[Symbol]) -> Vec<Vec<u32>> {
    row.terms()
        .map(|(powers, _)| {
            let mut aligned = vec![0; vars.len()];
            for (symbol, &power) in row.variables().iter().zip(powers) {
                aligned[vars.binary_search(symbol).unwrap()] = power;
            }
            aligned
        })
        .collect()
}

fn divides(divisor: &[u32], multiple: &[u32]) -> bool {
    divisor.iter().zip(multiple).all(|(d, m)| d <= m)
}

fn shifted(row: &Polynomial, vars: &[Symbol], lcm: &[u32], leading: &[u32]) -> Expr {
    Expr::mul(
        std::iter::once(row.to_expr()).chain(
            vars.iter()
                .zip(lcm.iter().zip(leading))
                .map(|(symbol, (target, present))| power(x(symbol.name()), target - present)),
        ),
    )
}

fn assert_reduced_buchberger_basis(generators: &[Polynomial]) -> GroebnerBasis {
    let (basis, stats) =
        GroebnerBasis::compute_with_stats(generators.iter().cloned(), GroebnerLimits::default())
            .unwrap();
    assert!(!basis.is_empty());
    assert!(stats.critical_pairs_processed <= stats.critical_pairs_created);
    assert!(stats.polynomial_reductions <= stats.reduction_steps);
    for generator in generators {
        assert!(basis.contains(generator).unwrap());
    }
    let rows = basis_rows(&basis);
    let mut vars = rows
        .iter()
        .flat_map(|p| p.variables().iter().cloned())
        .collect::<Vec<_>>();
    vars.sort_unstable();
    vars.dedup();
    let all_powers = rows
        .iter()
        .map(|p| aligned_terms(p, &vars))
        .collect::<Vec<_>>();
    let leading = all_powers
        .iter()
        .map(|terms| terms.last().unwrap().as_slice())
        .collect::<Vec<_>>();
    assert!(leading.windows(2).all(|pair| pair[0] < pair[1]));
    for (i, row) in rows.iter().enumerate() {
        assert!(row.terms().next_back().unwrap().1.is_one());
        for (j, lm) in leading.iter().enumerate() {
            if j != i {
                assert!(all_powers[i].iter().all(|term| !divides(lm, term)));
            } else {
                assert!(
                    all_powers[i]
                        .iter()
                        .rev()
                        .skip(1)
                        .all(|term| !divides(lm, term))
                );
            }
        }
        for j in i + 1..rows.len() {
            let lcm = leading[i]
                .iter()
                .zip(leading[j])
                .map(|(&a, &b)| a.max(b))
                .collect::<Vec<_>>();
            let s = polynomial(Expr::add([
                shifted(row, &vars, &lcm, leading[i]),
                Expr::mul([
                    Expr::integer(-1),
                    shifted(&rows[j], &vars, &lcm, leading[j]),
                ]),
            ]));
            assert!(
                basis.contains(&s).unwrap(),
                "S-polynomial of rows {i} and {j}"
            );
        }
    }
    basis
}

fn assert_reordering(generators: Vec<Polynomial>) {
    let basis = assert_reduced_buchberger_basis(&generators);
    assert!(basis.same_basis(&GroebnerBasis::compute(generators.into_iter().rev()).unwrap()));
}

#[test]
fn katsura_3_has_a_reduced_basis() {
    assert_reordering(katsura(3));
}

#[test]
fn katsura_4_has_a_reduced_basis() {
    assert_reordering(katsura(4));
}

#[test]
fn cyclic_4_has_a_reduced_basis() {
    assert_reordering(cyclic_4());
}

#[test]
fn twisted_cubic_and_rational_ideal_have_exact_canonical_bases() {
    let [a, b, c, d] = [x("a"), x("b"), x("c"), x("d")];
    let f = Expr::add([
        Expr::mul([a.clone(), c.clone()]),
        Expr::mul([Expr::integer(-1), power(b.clone(), 2)]),
    ]);
    let g = Expr::add([
        Expr::mul([a, d.clone()]),
        Expr::mul([Expr::integer(-1), b.clone(), c.clone()]),
    ]);
    let h = Expr::add([
        Expr::mul([b, d]),
        Expr::mul([Expr::integer(-1), power(c, 2)]),
    ]);
    let cubic = [polynomial(f), polynomial(g), polynomial(h)];
    assert_eq!(
        basis_rows(&assert_reduced_buchberger_basis(&cubic)),
        vec![cubic[2].clone(), cubic[1].clone(), cubic[0].clone()]
    );

    let y_square = polynomial(Expr::add([
        power(x("y"), 2),
        Expr::rational(-2, 3).unwrap(),
    ]));
    let rational_linear = |denom, constant| {
        polynomial(Expr::add([
            Expr::mul([Expr::integer(if denom == 5 { 2 } else { 1 }), x("x")]),
            Expr::mul([Expr::rational(3, denom).unwrap(), x("y")]),
            Expr::rational(-7, constant).unwrap(),
        ]))
    };
    let basis = assert_reduced_buchberger_basis(&[rational_linear(5, 11), y_square.clone()]);
    assert_eq!(basis_rows(&basis), vec![y_square, rational_linear(10, 22)]);
    assert!(basis.is_zero_dimensional(&[Symbol::new("x"), Symbol::new("y")]));

    // The irreducible a term moves first. Later cross-scaling must not alter it.
    let a_term = Expr::mul([Expr::rational(1, 7).unwrap(), x("a")]);
    let input = polynomial(Expr::add([a_term.clone(), x("x")]));
    assert_eq!(
        basis.normal_form(&input).unwrap(),
        polynomial(Expr::add([
            a_term,
            Expr::mul([Expr::rational(-3, 10).unwrap(), x("y")]),
            Expr::rational(7, 22).unwrap(),
        ]))
    );
}
