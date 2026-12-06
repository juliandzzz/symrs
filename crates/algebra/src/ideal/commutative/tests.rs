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
