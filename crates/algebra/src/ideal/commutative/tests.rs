use num_bigint::BigInt;
use num_rational::BigRational;

use super::*;
use crate::{Expr, Polynomial, PolynomialIdeal, Symbol, ideal::ideals::ModuleIdealLimits};

fn monomial(coefficient: i64, exponents: &[(&str, u32)]) -> Expr {
    Expr::mul(
        std::iter::once(Expr::integer(coefficient)).chain(
            exponents
                .iter()
                .map(|&(var, power)| Expr::pow(Expr::symbol(var), power).unwrap()),
        ),
    )
}

fn p(terms: &[(i64, &[(&str, u32)])]) -> Polynomial {
    Polynomial::from_expr(&Expr::add(terms.iter().map(|(c, e)| monomial(*c, e)))).unwrap()
}

fn ideal(names: &[&str], generators: impl IntoIterator<Item = Polynomial>) -> PolynomialIdeal {
    PolynomialIdeal::new(generators, names.iter().map(Symbol::new)).unwrap()
}

#[test]
fn ideal_methods_compose_in_the_declared_ring() -> Result<(), CommutativeAlgebraError> {
    use crate::{GroebnerBasisError, GroebnerLimits, GroebnerResource, MonomialOrder};

    let [x, y] = [p(&[(1, &[("x", 1)])]), p(&[(1, &[("y", 1)])])];
    let xy = x.mul(&y)?;
    let vars = ["x", "y"];
    let i = ideal(&vars, [xy.mul(&x)?, xy.mul(&y)?]);
    let j = ideal(&vars, [x.clone(), y.clone()]);

    assert!(i.saturate(&x)?.contains(&y)?);
    assert!(i.quotient(&j)?.equals(&i.saturate_ideal(&j)?)?);
    assert!(i.eliminate(&[Symbol::new("x")])?.is_zero());
    assert!(i.radical_contains(&xy)?);
    assert!(i.radical()?.equals(&ideal(&vars, [xy]))?);
    assert!(!i.primary_decomposition()?.is_empty());
    assert_eq!(
        i.groebner_basis(MonomialOrder::Grevlex)?.order(),
        MonomialOrder::Grevlex
    );

    let limits = GroebnerLimits {
        max_variables: 1,
        ..GroebnerLimits::default()
    };
    assert!(matches!(
        i.groebner_basis_with_limits(MonomialOrder::Lex, limits),
        Err(crate::ModuleIdealError::Groebner(
            GroebnerBasisError::ResourceLimit {
                resource: GroebnerResource::Variables,
                ..
            }
        ))
    ));
    Ok(())
}

#[test]
fn ideal_methods_expose_hilbert_and_resolution_invariants() -> Result<(), CommutativeAlgebraError> {
    let i = ideal(
        &["x", "y"],
        [p(&[(1, &[("x", 2)])]), p(&[(1, &[("y", 2)])])],
    );
    let series = i.hilbert_series()?;
    assert_eq!(i.krull_dimension()?, Some(0));
    assert_eq!(i.hilbert_polynomial()?, series.hilbert_polynomial());
    assert_eq!(
        i.affine_hilbert_polynomial()?.evaluate(&BigInt::from(4)),
        BigRational::from_integer(BigInt::from(4))
    );

    let syzygies = i.syzygies()?;
    assert_eq!(syzygies.len(), 1);
    let relation = &syzygies[0];
    let generators = i.generators();
    assert!((relation[0].mul(&generators[0])? + relation[1].mul(&generators[1])?).is_zero());
    let betti = i.betti_table()?;
    assert_eq!(i.schreyer_resolution()?.betti_table(), Some(&betti));
    assert_eq!(betti.get(1, 2), 2);
    assert_eq!(betti.get(2, 4), 1);
    Ok(())
}

#[test]
fn quotient_and_saturation_distinguish_ideal_from_product() {
    let x = p(&[(1, &[("x", 1)])]);
    let y = p(&[(1, &[("y", 1)])]);
    let xy = x.mul(&y).unwrap();
    let vars = ["x", "y"];
    let i = ideal(&vars, [xy.mul(&x).unwrap(), xy.mul(&y).unwrap()]);
    let j = ideal(&vars, [x.clone(), y.clone()]);
    let expected = ideal(&vars, [xy.clone()]);
    assert!(ideal_quotient(&i, &j).unwrap().equals(&expected).unwrap());
    assert!(
        ideal_saturation_ideal(&i, &j)
            .unwrap()
            .equals(&expected)
            .unwrap()
    );
    assert!(
        ideal_saturation(&i, &x)
            .unwrap()
            .equals(&ideal(&vars, [y]))
            .unwrap()
    );
    assert!(ideal_saturation(&i, &xy).unwrap().is_unit_ideal());
    assert!(
        ideal_quotient(&i, &ideal(&vars, []))
            .unwrap()
            .is_unit_ideal()
    );
    assert!(
        ideal_saturation_ideal(&i, &ideal(&vars, []))
            .unwrap()
            .is_unit_ideal()
    );
    assert!(
        ideal_saturation(&i, &Polynomial::zero())
            .unwrap()
            .is_unit_ideal()
    );
    assert!(
        ideal_quotient(&i, &ideal(&vars, [Polynomial::one()]))
            .unwrap()
            .equals(&i)
            .unwrap()
    );
}

#[test]
fn quotient_divides_nonmonomial_intersection_generators() {
    let f = p(&[(1, &[("x", 1)]), (-1, &[("y", 1)])]);
    let g = p(&[(1, &[("x", 2)]), (2, &[("y", 1)])]);
    let vars = ["x", "y"];
    let i = ideal(&vars, [f.mul(&g).unwrap()]);
    assert!(
        ideal_quotient(&i, &ideal(&vars, [f]))
            .unwrap()
            .equals(&ideal(&vars, [g]))
            .unwrap()
    );
}

#[test]
fn elimination_reorders_arbitrary_symbols_and_contracts_the_ring() {
    let i = ideal(
        &["z", "x", "y"],
        [
            p(&[(1, &[("z", 1)]), (-1, &[("x", 2)])]),
            p(&[(1, &[("z", 2)]), (-1, &[("y", 1)])]),
        ],
    );
    let contraction = eliminate_variables(&i, &[Symbol::new("z")]).unwrap();
    assert!(
        contraction
            .equals(&ideal(
                &["x", "y"],
                [p(&[(1, &[("x", 4)]), (-1, &[("y", 1)])])]
            ))
            .unwrap()
    );
    assert!(eliminate_variables(&i, &[Symbol::new("missing")]).is_err());
    let user_var = "\0symrs::ideal::0";
    let f = p(&[(1, &[(user_var, 1)])]);
    let i = ideal(&[user_var], [f.mul(&f).unwrap()]);
    assert!(ideal_saturation(&i, &f).unwrap().is_unit_ideal());
    let scalars = eliminate_variables(&i, &[Symbol::new(user_var)]).unwrap();
    assert!(scalars.is_zero() && scalars.variables().is_empty());
}

#[test]
fn radical_certifies_membership_and_all_coordinate_eliminants() {
    let x2_minus_one = p(&[(1, &[("x", 2)]), (-1, &[])]);
    let y_minus_x = p(&[(1, &[("y", 1)]), (-1, &[("x", 1)])]);
    let i = ideal(
        &["x", "y"],
        [x2_minus_one.mul(&x2_minus_one).unwrap(), y_minus_x.clone()],
    );
    assert!(radical_contains(&i, &x2_minus_one).unwrap());
    assert!(!i.contains(&x2_minus_one).unwrap());
    assert!(!radical_contains(&i, &p(&[(1, &[("x", 1)]), (-1, &[])])).unwrap());
    let expected = ideal(&["x", "y"], [x2_minus_one, y_minus_x]);
    assert!(
        zero_dimensional_radical(&i)
            .unwrap()
            .equals(&expected)
            .unwrap()
    );
    assert!(matches!(
        zero_dimensional_radical(&ideal(&["x"], [])),
        Err(CommutativeAlgebraError::NotZeroDimensional)
    ));
}

#[test]
fn radical_eliminant_degree_is_bounded_independently() {
    let x3 = p(&[(1, &[("x", 3)])]);
    let i = ideal(&["x"], [x3]);
    let limits = RadicalLimits::new(ModuleIdealLimits::default(), 2);
    assert!(matches!(
        zero_dimensional_radical_with_limits(&i, limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "radical eliminant degree",
            limit: 2
        })
    ));
}

#[test]
fn twisted_cubic_hilbert_polynomial_and_leading_support_dimension() {
    let cubic = ideal(
        &["x", "y", "z", "w"],
        [
            p(&[(1, &[("x", 1), ("z", 1)]), (-1, &[("y", 2)])]),
            p(&[(1, &[("x", 1), ("w", 1)]), (-1, &[("y", 1), ("z", 1)])]),
            p(&[(1, &[("y", 1), ("w", 1)]), (-1, &[("z", 2)])]),
        ],
    );
    let h = hilbert_series(&cubic).unwrap();
    assert_eq!(h.numerator(), &[1, 0, -3, 2].map(BigInt::from));
    assert_eq!(h.denominator_exponent(), 4);
    assert_eq!(h.krull_dimension(), Some(2));
    assert_eq!(h.krull_dimension(), krull_dimension(&cubic).unwrap());
    assert_eq!(h.degree(), 3.into());
    assert_eq!(h.hilbert_polynomial().coefficients(), &[1, 3].map(q));
    assert_eq!(h.affine_hilbert_polynomial().evaluate(&4.into()), q(35));
}

#[test]
fn hilbert_polynomials_for_projective_space_and_filtered_hypersurface() {
    let space = ideal(&["x", "y", "z"], []);
    let h = hilbert_series(&space).unwrap();
    assert_eq!(h.hilbert_polynomial().evaluate(&5.into()), q(21));
    assert_eq!(h.affine_hilbert_polynomial().evaluate(&5.into()), q(56));
    let parabola = ideal(&["x", "y"], [p(&[(1, &[("x", 1)]), (-1, &[("y", 2)])])]);
    let h = hilbert_series(&parabola).unwrap();
    assert_eq!(h.numerator(), &[1, 0, -1].map(BigInt::from));
    assert_eq!(h.krull_dimension(), Some(1));
    assert_eq!(h.degree(), 2.into());
    assert_eq!(
        affine_hilbert_polynomial(&parabola).unwrap().coefficients(),
        &[1, 2].map(q)
    );
}

#[test]
fn larger_hilbert_numerators_and_radical_eliminants_respect_limits() {
    let high = ideal(&["x"], [p(&[(1, &[("x", 2049)])])]);
    assert_eq!(high.hilbert_series().unwrap().degree(), 2049.into());
    let limits = HilbertLimits::unbounded().with_max_numerator_degree(2048);
    assert!(matches!(
        high.hilbert_series_with_limits(limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "Hilbert numerator degree",
            limit: 2048
        })
    ));
    let power = ideal(&["x"], [p(&[(1, &[("x", 65)])])]);
    let expected = ideal(&["x"], [p(&[(1, &[("x", 1)])])]);
    for limits in [RadicalLimits::default(), RadicalLimits::unbounded()] {
        let radical = zero_dimensional_radical_with_limits(&power, limits).unwrap();
        assert!(radical.equals(&expected).unwrap());
    }
}

#[test]
fn explicit_depth_and_timeout_stop_search_without_partial_results() {
    let input = ideal(
        &["x", "y"],
        [p(&[(1, &[("x", 2)])]), p(&[(1, &[("y", 2)])])],
    );
    let limits = HilbertLimits::unbounded();
    assert_eq!(input.krull_dimension_with_limits(limits).unwrap(), Some(0));
    assert_eq!(
        input.krull_dimension_with_limits(limits.with_max_depth(0)),
        Err(CommutativeAlgebraError::Limit {
            resource: "Hilbert search depth",
            limit: 0
        })
    );
    symrs_core::with_timeout(std::time::Duration::ZERO, || {
        let timeout = CommutativeAlgebraError::Cancelled(symrs_core::Cancelled::timeout());
        assert_eq!(input.hilbert_series().unwrap_err(), timeout);
        assert_eq!(input.syzygies().unwrap_err(), timeout);
        assert_eq!(
            input
                .primary_decomposition_with_limits(PrimaryDecompositionLimits::unbounded())
                .unwrap_err(),
            timeout
        );
        assert_eq!(zero_dimensional_radical(&input).unwrap_err(), timeout);
    });
}

#[test]
fn hilbert_series_detects_length_and_budget_limits() {
    let artin = ideal(
        &["x", "y"],
        [p(&[(1, &[("x", 2)])]), p(&[(1, &[("y", 3)])])],
    );
    let h = hilbert_series(&artin).unwrap();
    assert_eq!(h.krull_dimension(), Some(0));
    assert_eq!(h.degree(), 6.into());
    assert_eq!(h.hilbert_polynomial().evaluate(&8.into()), q(0));
    assert_eq!(h.affine_hilbert_polynomial().evaluate(&8.into()), q(6));
    let tight = HilbertLimits::new(ModuleIdealLimits::default(), 0, 5, 5);
    assert!(matches!(
        hilbert_series_with_limits(&artin, tight),
        Err(CommutativeAlgebraError::Limit { .. })
    ));
    assert!(matches!(
        krull_dimension_with_limits(&artin, tight),
        Err(CommutativeAlgebraError::Limit { .. })
    ));
    let unit = ideal(&["x"], [Polynomial::one()]);
    assert_eq!(hilbert_series(&unit).unwrap().degree(), 0.into());
    assert_eq!(krull_dimension(&unit).unwrap(), None);
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

#[test]
fn localized_parameter_content_and_nonmonic_remainders() -> Result<(), CommutativeAlgebraError> {
    use crate::{GroebnerLimits, RationalFunction};
    let [x, k, t] = ["x", "k", "t"].map(Expr::symbol);
    let parameters = ["k", "t"].map(Symbol::new);
    let variables = [Symbol::new("x")];
    let input = Expr::add([Expr::mul([k.clone(), x.clone()]), Expr::integer(-1)]);
    let make = |generators: &[Expr]| {
        PolynomialIdeal::over_parameters(
            generators,
            &variables,
            &parameters,
            GroebnerLimits::default(),
        )
    };
    let ideal = make(std::slice::from_ref(&input))?;
    let inverse = Expr::pow(k.clone(), -1).unwrap();
    let monic = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), inverse.clone()])]);
    let value = RationalFunction::from_expr_algebraic;
    assert_eq!(ideal.generators()?.len(), 1);
    assert_eq!(value(&ideal.generators()?[0])?, value(&monic)?);
    assert!(ideal.normal_form(&input)?.is_zero());
    let scaled = Expr::mul([
        Expr::integer(7),
        x.clone(),
        Expr::pow(t.clone(), -1).unwrap(),
    ]);
    let expected = Expr::mul([Expr::integer(7), inverse, Expr::pow(t.clone(), -1).unwrap()]);
    assert_eq!(value(&ideal.normal_form(&scaled)?)?, value(&expected)?);
    let content = Expr::add([k.clone(), t.clone()]);
    assert!(ideal.same_basis(&make(&[Expr::mul([
        input,
        content.clone(),
        Expr::pow(t, -1).unwrap()
    ])])?));
    assert!(make(&[content])?.is_unit_ideal());
    assert!(make(&[])?.is_zero());
    let double = make(&[Expr::pow(monic.clone(), 2).unwrap()])?;
    assert!(double.quotient(&ideal)?.same_basis(&ideal));
    assert!(double.intersection(&ideal)?.same_basis(&double));
    assert!(double.saturate(&monic)?.is_unit_ideal());
    Ok(())
}

#[test]
fn localized_f4_preserves_parameter_field_and_outer_order() -> Result<(), CommutativeAlgebraError> {
    use crate::{GroebnerLimits, MonomialOrder, groebner::ParametricIdeal};
    let [x, y, k, t] = ["x", "y", "k", "t"].map(Expr::symbol);
    let parameters = ["k", "t"].map(Symbol::new);
    let variables = ["x", "y"].map(Symbol::new);
    let limits = GroebnerLimits::default();
    let generators = [
        Expr::add([
            Expr::mul([k.clone(), x.clone(), y.clone()]),
            Expr::integer(-1),
        ]),
        Expr::add([
            Expr::pow(y.clone(), 2).unwrap(),
            Expr::mul([t.clone(), x.clone()]),
        ]),
    ];
    let ideal = PolynomialIdeal::over_parameters(&generators, &variables, &parameters, limits)?;
    assert_eq!(
        ideal
            .hilbert_series_with_limits(HilbertLimits::default())?
            .degree(),
        BigInt::from(3)
    );
    // kxy = 1 and y² = −tx imply ky³ + t = 0.
    let eliminant = Expr::add([Expr::mul([k, Expr::pow(y.clone(), 3).unwrap()]), t]);
    let eliminated = ideal.eliminate(&variables[..1])?;
    assert_eq!(eliminated.variables(), &variables[1..]);
    assert!(!eliminated.is_unit_ideal());
    assert!(eliminated.normal_form(&eliminant)?.is_zero());
    for order in [
        MonomialOrder::Lex,
        MonomialOrder::Grlex,
        MonomialOrder::Grevlex,
    ] {
        let basis = ParametricIdeal::compute(&generators, None, &parameters, order, limits)?;
        assert_eq!(basis.variables(), variables);
        assert!(basis.same_basis(&ideal.groebner_basis_with_limits(order, limits)?));
        for g in &generators {
            assert!(basis.normal_form(g)?.is_zero());
        }
        assert!(!basis.normal_form(&x)?.is_zero());
    }
    let reverse = ParametricIdeal::compute(
        &generators,
        Some(&[Symbol::new("y"), Symbol::new("x")]),
        &parameters,
        MonomialOrder::Lex,
        limits,
    )?;
    assert_eq!(reverse.variables()[0].name(), "y");
    assert_eq!(reverse.initial_monomials(), vec![vec![0, 3], vec![1, 0]]);
    Ok(())
}

#[test]
fn localized_ring_and_work_bounds_fail_closed() {
    use crate::{
        GroebnerBasisError as Error, GroebnerLimits, GroebnerResource, MonomialOrder,
        groebner::ParametricIdeal,
    };
    let limits = GroebnerLimits::default();
    let x = Expr::symbol("x");
    let variables = [Symbol::new("x")];
    let parameters = [Symbol::new("k")];
    let compute = |g, p: &[Symbol], l| {
        ParametricIdeal::compute(&[g], Some(&variables), p, MonomialOrder::Lex, l)
    };
    assert!(matches!(
        compute(x.clone(), &variables, limits),
        Err(Error::DuplicateSymbol(_))
    ));
    assert!(matches!(
        compute(Expr::symbol("y"), &parameters, limits),
        Err(Error::UndeclaredSymbol(_))
    ));
    assert!(matches!(
        compute(Expr::pow(x.clone(), -1).unwrap(), &parameters, limits),
        Err(Error::VariableDenominator(_))
    ));
    for (limits, expected) in [
        (
            limits.with_max_total_basis_terms(0),
            GroebnerResource::BasisTerms,
        ),
        (
            limits.with_max_matrix_terms(0),
            GroebnerResource::MatrixTerms,
        ),
        (
            limits.with_max_reduction_steps(0),
            GroebnerResource::ReductionSteps,
        ),
    ] {
        assert!(
            matches!(compute(x.clone(), &parameters, limits), Err(Error::ResourceLimit { resource, .. }) if resource == expected)
        );
    }
}

#[test]
fn filtered_hilbert_uses_graded_input_without_extra_variables()
-> Result<(), CommutativeAlgebraError> {
    use crate::{GroebnerBasisError, GroebnerLimits, GroebnerResource};
    for d in [2, 4, 8, 16] {
        let generators = [
            p(&[(1, &[("x", 1)]), (-1, &[("y", d)])]),
            p(&[(1, &[("x", d)]), (-1, &[])]),
        ];
        let i = ideal(&["x", "y"], generators);
        let limits = GroebnerLimits::default()
            .with_max_variables(2)
            .with_max_critical_pairs(1);
        let series =
            i.hilbert_series_with_limits(HilbertLimits::default().with_groebner(limits))?;
        assert_eq!(series.degree(), BigInt::from(d * d));
        assert_eq!(series.krull_dimension(), Some(0));
        let tight = limits.with_max_critical_pairs(0);
        assert!(matches!(
            i.hilbert_series_with_limits(HilbertLimits::default().with_groebner(tight)),
            Err(CommutativeAlgebraError::Ideal(
                crate::ModuleIdealError::Groebner(GroebnerBasisError::ResourceLimit {
                    resource: GroebnerResource::CriticalPairs,
                    ..
                })
            ))
        ));
    }
    Ok(())
}

#[test]
fn graded_ideal_keeps_lex_work_off_the_filtered_path() -> Result<(), CommutativeAlgebraError> {
    use crate::{GroebnerLimits, MonomialOrder};
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let x = p(&[(1, &[("x", 1)])]);
    for d in [16, 32, 64] {
        let yd = p(&[(1, &[("y", d)])]);
        let relation = p(&[(1, &[("x", 1)]), (-1, &[("y", d)])]);
        let pure = p(&[(1, &[("x", d)]), (-1, &[])]);
        // The FGLM staircase has d² slots. Only a Lex request may need that budget.
        let limits = GroebnerLimits::default().with_max_reduction_steps(128);
        let i = PolynomialIdeal::new_with_limits(
            [relation.clone(), pure],
            vars.clone(),
            ModuleIdealLimits::default().with_groebner(limits),
        )?;
        assert_eq!(i.basis().order(), MonomialOrder::Grevlex);
        assert!(
            i.groebner_basis(MonomialOrder::Grevlex)?
                .same_basis(i.basis())
        );
        assert_eq!(i.normal_form(&yd)?, x);
        assert!(i.contains(&relation)?);
        assert_eq!(i.hilbert_series()?.degree(), BigInt::from(d * d));
        assert_eq!(i.krull_dimension()?, Some(0));
        assert!(i.hilbert_polynomial()?.coefficients().is_empty());
        assert!(matches!(
            i.groebner_basis(MonomialOrder::Lex),
            Err(crate::ModuleIdealError::Groebner(
                crate::GroebnerBasisError::ResourceLimit {
                    resource: crate::GroebnerResource::ReductionSteps,
                    ..
                }
            ))
        ));
    }
    Ok(())
}

#[test]
fn graded_ideal_eight_site_homogeneous_quintics() -> Result<(), CommutativeAlgebraError> {
    // The seven quintic equations of the three-magnon curve for sites -3..=3.
    // Each row is scaled to integers in ascending (a,b,c) exponent order,
    // with the last coordinate d homogenizing every monomial to degree five.
    let rows: [[i64; 56]; 7] = [
        [
            0, 2340, 0, -1500, 0, 160, 0, 965, 0, -395, 0, 0, 900, 0, -110, 0, 185, 0, 0, 10, 0,
            -1575, 0, -59, 0, 76, -2700, 0, 188, 0, -555, 0, -24, -30, 0, 0, 0, 56, 0, 6, 0, 57, 0,
            0, 0, 0, -15, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        [
            7140, 0, 4500, 0, -640, 0, -3920, 0, 680, 0, 160, -3535, 0, 45, 0, 160, 0, -110, 145,
            0, 10, 0, -2224, 0, 176, 0, 0, -676, 0, 76, 0, -46, 0, 0, -24, 0, -1700, 0, 204, 0,
            -430, 0, 6, -15, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        [
            0, 5500, 0, -500, 0, 0, 0, -800, 0, 200, 0, 0, -300, 0, 0, 0, 0, 0, 0, 0, 0, -2100, 0,
            -820, 0, 160, -3075, 0, 45, 0, 160, 0, -110, 145, 0, 10, 0, -492, 0, 76, 0, -86, 0, 0,
            -24, 0, -20, 0, 6, 5, 0, 0, 0, 0, 0, 0,
        ],
        [
            0, 0, 5500, 0, -500, 0, 0, 0, -800, 0, 200, 0, 0, -300, 0, 0, 0, 0, 0, 0, 0, 0, -4440,
            0, 680, 0, 0, -4040, 0, 440, 0, -740, 0, 0, -40, 0, 1575, 0, -433, 0, 2700, 0, -274,
            555, 0, 30, 0, -76, 0, 0, -52, 0, 15, 0, 0, 0,
        ],
        [
            0, 0, 0, 0, 0, 0, 0, 2750, 0, -250, 0, 0, -400, 0, 100, 0, -150, 0, 0, 0, 0, -3570, 0,
            -2250, 0, 320, 910, 0, -750, 0, 230, 0, 0, 0, 0, 0, 0, 1112, 0, -88, 0, 92, 0, 0, -20,
            0, 850, 0, -102, 205, 0, 10, 0, -9, 0, 0,
        ],
        [
            -12600, 0, -200, 0, -200, 0, 8400, 0, 280, 0, 80, 5250, 0, -810, 0, -900, 0, 180, -150,
            0, 0, 0, -6408, 0, -196, 0, 0, -3464, 0, 632, 0, -1262, 0, 0, -16, 0, 5520, 0, -562, 0,
            5670, 0, -532, 510, 0, 0, 0, 623, 0, 0, -40, 0, 180, 0, 15, 0,
        ],
        [
            0, -67800, 0, 26000, 0, -3200, 0, 11200, 0, 7400, 0, 0, -19900, 0, 2400, 0, -4900, 0,
            0, 0, 0, 10080, 0, -14540, 0, -880, 70170, 0, -5390, 0, 9750, 0, 820, -90, 0, 0, 0,
            9262, 0, -616, 0, -314, 0, 0, -656, 0, 6975, 0, 44, 1380, 0, 0, 0, 160, 0, 15,
        ],
    ];
    let ring = ["a", "b", "c", "d"].map(Symbol::new);
    let mut support = Vec::new();
    for a in 0..=5 {
        for b in 0..=5 - a {
            for c in 0..=5 - a - b {
                support.push(vec![a, b, c, 5 - a - b - c]);
            }
        }
    }
    let generators = rows
        .into_iter()
        .map(|row| {
            super::ring::polynomial(
                &ring,
                support
                    .iter()
                    .cloned()
                    .zip(row)
                    .filter(|(_, r)| *r != 0)
                    .map(|(powers, r)| (powers, BigRational::from_integer(r.into()))),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let i = PolynomialIdeal::new(generators, ring)?;
    assert_eq!(
        i.hilbert_polynomial()?.coefficients(),
        &[-21, 14].map(|n| BigRational::from_integer(n.into()))
    );
    assert_eq!(i.krull_dimension()?, Some(2));
    Ok(())
}

#[test]
fn graded_ideal_quintic_secant_saturation() -> Result<(), CommutativeAlgebraError> {
    use crate::{GroebnerLimits, MonomialOrder};
    // Coefficients in Q[B]/(B²-13), in ascending powers of t. The quintic
    // projection discriminant is t² * secant² * branch, up to scalar.
    let vars = ["B", "t"];
    let field = p(&[(1, &[("B", 2)]), (-13, &[])]);
    let t = p(&[(1, &[("t", 1)])]);
    let b = p(&[(1, &[("B", 1)])]);
    let lift = |row: &[(i64, i64)]| -> Result<Polynomial, CommutativeAlgebraError> {
        let mut value = Polynomial::zero();
        for &(r, s) in row.iter().rev() {
            value = value.mul(&t)? + p(&[(r, &[]), (s, &[("B", 1)])]);
        }
        Ok(value)
    };
    let secant = lift(&[
        (0, 0),
        (-20088, 5832),
        (5184, -1296),
        (-270, 126),
        (0, 0),
        (1, 0),
    ])?;
    let branch = lift(&[
        (193505570772221952, -53668794879442944),
        (-424319820861800448, 117685095833272320),
        (358066507455922176, -99309570065694720),
        (-139809186547236864, 38775868020228096),
        (5825456944644096, -1615429622366208),
        (22781227153489920, -6318655552880640),
        (-10946703435890688, 3036049253203968),
        (2176809615949824, -603802991001600),
        (-215854007058432, 59823069364224),
    ])?;
    let base = ideal(&vars, [field.clone()]);
    let disc = base.normal_form(&t.mul(&secant)?.pow(2).mul(&branch)?)?;
    let expected = ideal(&vars, [field.clone(), branch]);
    // A third inverse variable cannot fit; this must work over the original field.
    let limits =
        ModuleIdealLimits::default().with_groebner(GroebnerLimits::default().with_max_variables(2));
    let input = ideal(&vars, [field.clone(), disc]);
    let result = input.saturate_with_limits(&secant, limits)?;
    assert!(result.equals(&expected)?);
    assert_eq!(result.hilbert_series()?.degree(), BigInt::from(16));
    let lex = result.groebner_basis(MonomialOrder::Lex)?;
    assert!(lex.contains(&field)?);
    assert_eq!(lex.order(), MonomialOrder::Lex);
    assert!(lex.univariate_eliminant(&Symbol::new("t")).is_some());
    assert!(input.saturate(&field)?.is_unit_ideal());
    assert!(input.saturate(&b)?.equals(&input)?);
    Ok(())
}

#[test]
fn graded_ideal_field_saturation_removes_all_and_only_common_factors()
-> Result<(), CommutativeAlgebraError> {
    let vars = ["t", "z"];
    let m = p(&[(1, &[("z", 2)]), (-13, &[])]);
    let f = p(&[(1, &[("t", 1)]), (-1, &[("z", 1)])]);
    let leftover = p(&[(1, &[("t", 1)]), (1, &[])]).pow(3);
    let expected = ideal(&vars, [m.clone(), leftover.clone()]);
    let coefficient_ring = ideal(&vars, [m.clone()]);
    for exponent in [2, 5, 17] {
        let power = f.pow(exponent);
        let g = coefficient_ring.normal_form(&power.mul(&leftover)?)?;
        let input = ideal(&vars, [g, m.clone()]);
        assert!(input.saturate(&f)?.equals(&expected)?);
        let pure = ideal(&vars, [m.clone(), coefficient_ring.normal_form(&power)?]);
        assert!(pure.saturate(&f)?.is_unit_ideal());
    }
    let redundant = ideal(&vars, [m.clone(), m.mul(&f)?]);
    assert!(redundant.saturate(&f)?.equals(&coefficient_ring)?);
    assert!(redundant.saturate(&m)?.is_unit_ideal());
    Ok(())
}

#[test]
fn field_saturation_is_independent_of_the_presentation() -> Result<(), CommutativeAlgebraError> {
    let vars = ["a", "t"];
    let a = p(&[(1, &[("a", 1)])]);
    let m = p(&[(1, &[("a", 2)]), (-13, &[])]);
    let f = p(&[(1, &[("t", 1)]), (-1, &[("a", 1)])]);
    let linear = p(&[(1, &[("t", 1)]), (1, &[])]);
    let leftover = linear.pow(3);
    let expected = ideal(&vars, [m.clone(), leftover.clone()]);
    let limits = ModuleIdealLimits::default()
        .with_groebner(crate::GroebnerLimits::default().with_max_variables(2));
    let g = f.pow(32).mul(&leftover)?;
    let redundant = linear.mul(&g)? + a.mul(&m)?;
    for generators in [
        vec![m.clone(), m.clone(), g.clone()],
        vec![m.clone(), g.clone(), redundant],
        vec![g.clone(), m.clone()],
        vec![p(&[(3, &[])]).mul(&m)?, g.clone()],
        vec![m + g.clone(), g],
    ] {
        let input = ideal(&vars, generators);
        let result = input.saturate_with_limits(&f, limits)?;
        assert!(result.equals(&expected)?);
    }
    Ok(())
}

#[test]
fn field_saturation_takes_the_gcd_of_all_nonzero_images() -> Result<(), CommutativeAlgebraError> {
    let vars = ["t", "z"];
    let m = p(&[(1, &[("z", 2)]), (-13, &[])]);
    let f = p(&[(1, &[("t", 1)]), (-1, &[("z", 1)])]);
    let leftover = p(&[(1, &[("t", 1)]), (1, &[])]).pow(3);
    let h = ideal(&vars, [m.clone()]).normal_form(&f.pow(24).mul(&leftover)?)?;
    let input = ideal(
        &vars,
        [
            m.mul(&p(&[(1, &[("z", 1)]), (1, &[])]))?,
            m.mul(&p(&[(1, &[("z", 1)]), (-1, &[])]))?,
            h.mul(&p(&[(1, &[("t", 1)]), (2, &[])]))?,
            m.mul(&f)?,
            h.mul(&p(&[(1, &[("t", 1)]), (3, &[])]))?,
        ],
    );
    let expected = ideal(&vars, [m.clone(), leftover]);
    let limits = ModuleIdealLimits::default().with_groebner(
        crate::GroebnerLimits::default()
            .with_max_variables(2)
            .with_max_terms_per_polynomial(512)
            .with_max_coefficient_bits(4096)
            .with_max_reduction_steps(4096),
    );
    let result = field_saturation::saturate_over_field(input.graded(), &(f + m), limits)?
        .expect("a certified number field does not require inverse-variable elimination");
    assert!(result.equals(expected.graded())?);
    Ok(())
}

#[test]
fn field_saturation_meters_sparse_high_powers() -> Result<(), CommutativeAlgebraError> {
    let vars = ["t", "z"];
    let m = p(&[(1, &[("z", 2)]), (-13, &[])]);
    let t = p(&[(1, &[("t", 1)])]);
    let leftover = t.clone() + Polynomial::one();
    let expected = ideal(&vars, [m.clone(), leftover.clone()]);
    let work = crate::GroebnerLimits::default()
        .with_max_variables(2)
        .with_max_terms_per_polynomial(8)
        .with_max_coefficient_bits(256);
    for degree in [1024, 1_000_000_000] {
        let g = p(&[(1, &[("t", degree)])]).mul(&leftover)?;
        let input = ideal(&vars, [m.clone(), g]);
        let limits = ModuleIdealLimits::default().with_groebner(work.with_max_reduction_steps(256));
        assert!(input.saturate_with_limits(&t, limits)?.equals(&expected)?);
        let tight = limits.with_groebner(work.with_max_reduction_steps(8));
        assert!(matches!(
            input.saturate_with_limits(&t, tight),
            Err(CommutativeAlgebraError::Limit {
                resource: "field saturation reduction steps",
                limit: 8
            })
        ));
    }
    Ok(())
}

#[test]
fn field_saturation_checks_intermediate_coefficients_and_terms() {
    let m = p(&[(1, &[("a", 2)]), (-13, &[])]);
    let limits = ModuleIdealLimits::default().with_groebner(
        crate::GroebnerLimits::default()
            .with_max_variables(2)
            .with_max_terms_per_polynomial(4)
            .with_max_coefficient_bits(128),
    );
    let input = ideal(
        &["a", "t"],
        [
            m,
            p(&[
                (1, &[("t", 256)]),
                (1, &[("t", 2)]),
                (1, &[("t", 1)]),
                (1, &[]),
            ]),
        ],
    );
    let linear = p(&[(1, &[("t", 1)]), (-2, &[])]);
    let cubic = p(&[
        (1, &[("t", 3)]),
        (1, &[("t", 2)]),
        (1, &[("t", 1)]),
        (1, &[]),
    ]);
    assert!(matches!(
        input.saturate_with_limits(&linear, limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "field saturation coefficient bits",
            limit: 128
        })
    ));
    assert!(matches!(
        input.saturate_with_limits(&cubic, limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "field saturation terms",
            limit: 4
        })
    ));
}

#[test]
fn graded_ideal_saturation_keeps_reducible_coefficients_in_the_ring()
-> Result<(), CommutativeAlgebraError> {
    let vars = ["a", "t"];
    let m = p(&[(1, &[("a", 2)]), (-1, &[])]);
    let g = p(&[(1, &[("t", 1)]), (-1, &[("a", 1)])]);
    let f = p(&[(1, &[("a", 1)]), (-1, &[])]);
    let i = ideal(&vars, [m, g]);
    assert!(
        field_saturation::saturate_over_field(i.graded(), &f, ModuleIdealLimits::default())?
            .is_none()
    );
    // The zero divisor a - 1 removes the a = 1 component only.
    let expected = ideal(&vars, vars.map(|v| p(&[(1, &[(v, 1)]), (1, &[])])));
    assert!(i.saturate(&f)?.equals(&expected)?);
    Ok(())
}
