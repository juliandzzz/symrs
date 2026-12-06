use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_core::{int, sym};

use super::*;

fn generator(name: &str, weight: i64) -> Generator {
    Generator::new(
        name,
        Parity::Bosonic,
        BigRational::from_integer(weight.into()),
    )
}

#[test]
fn sesquilinearity_and_translation_of_normal_products() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let (a, b, h) = (generator("a", 1), generator("b", 1), generator("h", 1));
    algebra.register(&a, &b, [(2, Field::scalar(sym("k"))), (1, h.field())])?;
    let (a, b, h) = (a.field(), b.field(), h.field());
    let da = algebra.derivative(&a, 1);
    let db = algebra.derivative(&b, 1);
    assert_eq!(
        algebra.ope(&da, &b),
        BTreeMap::from([(3, Field::scalar(-2 * sym("k"))), (2, h.scale(int(-1)))])
    );
    assert_eq!(
        algebra.ope(&a, &db),
        BTreeMap::from([
            (3, Field::scalar(2 * sym("k"))),
            (2, h.clone()),
            (1, algebra.derivative(&h, 1))
        ])
    );
    assert_eq!(
        algebra.ope(&b, &a),
        BTreeMap::from([(2, Field::scalar(sym("k"))), (1, h.scale(int(-1)))])
    );
    let ab = algebra.normal(&a, &b);
    assert_eq!(
        algebra.derivative(&ab, 1),
        algebra.normal(&da, &b).plus(&algebra.normal(&a, &db))
    );
    assert_eq!(algebra.normal(&Field::one(), &ab), ab);
    assert_eq!(algebra.normal(&ab, &Field::one()), ab);
    assert!(algebra.ope(&Field::one(), &ab).is_empty());
    Ok(())
}

#[test]
fn commutator_is_translation_but_products_are_not_associative() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let (a, b, h) = (generator("a", 1), generator("b", 1), generator("h", 1));
    algebra.register(&a, &b, [(1, h.field())])?;
    algebra.register(&h, &h, [(2, Field::one())])?;
    let (a, b, h) = (a.field(), b.field(), h.field());
    let comm = algebra.normal(&a, &b).minus(&algebra.normal(&b, &a));
    assert_eq!(comm, algebra.derivative(&h, 1));
    let hh = algebra.normal(&h, &h);
    let defect = algebra.normal(&hh, &h).minus(&algebra.normal(&h, &hh));
    assert!(!defect.is_zero());
    assert_eq!(defect, algebra.derivative(&h, 2));
    assert_eq!(defect, algebra.associator(&h, &h, &h));
    Ok(())
}

#[test]
fn odd_jets_have_contraction_corrections_not_exterior_squares() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let g = Generator::new("G", Parity::Fermionic, BigRational::new(3.into(), 2.into()));
    let t = generator("T", 2);
    algebra.register(
        &g,
        &g,
        [(3, Field::scalar(sym("k"))), (1, t.field().scale(int(2)))],
    )?;
    let square = algebra.normal(&g.field(), &g.field());
    assert_eq!(square, algebra.derivative(&t.field(), 1));
    let dg = algebra.derivative(&g.field(), 1);
    let d_square = algebra
        .normal(&dg, &g.field())
        .plus(&algebra.normal(&g.field(), &dg));
    assert_eq!(d_square, algebra.derivative(&t.field(), 2));
    Ok(())
}

#[test]
fn right_and_left_wick_include_double_contractions() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let h = generator("J", 1);
    algebra.register(&h, &h, [(2, Field::one())])?;
    let j = h.field();
    let square = algebra.normal(&j, &j);
    let t = square.scale(symrs_core::rat(1, 2)?);
    let product = algebra.ope(&t, &t);
    assert_eq!(
        product,
        BTreeMap::from([
            (4, Field::scalar(symrs_core::rat(1, 2)?)),
            (2, square),
            (1, algebra.derivative(&t, 1))
        ])
    );
    assert!(algebra.jacobi(&j, &t, &t).is_empty());
    Ok(())
}

#[test]
fn jacobi_finds_every_pole_and_preserves_a_nonzero_obstruction() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let (a, b, v, z) = (
        generator("a", 1),
        generator("b", 1),
        generator("v", 1),
        generator("z", 16),
    );
    algebra.register(&a, &b, [(1, v.field())])?;
    algebra.register(&v, &z, [(17, Field::one())])?;
    let obstruction = algebra.jacobi(&a.field(), &b.field(), &z.field());
    let expected = (1..=17)
        .map(|p| ((p, 18 - p), Field::scalar(int(-1))))
        .collect();
    assert_eq!(obstruction, expected);
    Ok(())
}

#[test]
fn registration_rejects_bad_grading_and_duplicate_rules_atomically() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let (a, b) = (generator("a", 1), generator("b", 1));
    assert!(matches!(
        algebra.register(&a, &b, [(0, Field::one())]),
        Err(CftError::RegularPole)
    ));
    assert!(matches!(
        algebra.register(&a, &b, [(1, Field::one())]),
        Err(CftError::Grading(1))
    ));
    assert!(matches!(
        algebra.register(&a, &b, [(2, Field::one()), (2, Field::zero())]),
        Err(CftError::DuplicatePole(2))
    ));
    algebra.register(&a, &b, [(2, Field::one())])?;
    assert!(matches!(
        algebra.register(&b, &a, []),
        Err(CftError::DuplicatePair(..))
    ));
    assert!(matches!(
        algebra.register(&generator("a", 3), &b, []),
        Err(CftError::DuplicateGeneratorName(_))
    ));
    assert_eq!(
        algebra.ope(&b.field(), &a.field()),
        BTreeMap::from([(2, Field::one())])
    );
    Ok(())
}

#[test]
fn cubic_heisenberg_fields_include_single_double_and_triple_contractions() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let j = generator("J", 1);
    algebra.register(&j, &j, [(2, Field::one())])?;
    let monomial = |orders: &[usize]| {
        Field::word(
            orders
                .iter()
                .map(|&order| Jet {
                    generator: j.clone(),
                    order,
                })
                .collect(),
        )
    };
    let cubic = monomial(&[0, 0, 0]);
    let expected = BTreeMap::from([
        (6, Field::scalar(int(6))),
        (4, monomial(&[0, 0]).scale(int(18))),
        (3, monomial(&[0, 1]).scale(int(18))),
        (
            2,
            monomial(&[0, 2])
                .plus(&monomial(&[0, 0, 0, 0]))
                .scale(int(9)),
        ),
        (
            1,
            monomial(&[0, 3])
                .scale(int(3))
                .plus(&monomial(&[0, 0, 0, 1]).scale(int(18))),
        ),
    ]);
    assert_eq!(algebra.ope(&cubic, &cubic), expected);
    assert!(algebra.skew_residual(&cubic, &cubic).is_empty());
    Ok(())
}

#[test]
fn skew_has_all_taylor_terms_and_detects_central_self_pole_obstructions() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let (a, b, h) = (generator("a", 1), generator("b", 3), generator("h", 1));
    algebra.register(&a, &b, [(3, h.field())])?;
    let (a, b, h) = (a.field(), b.field(), h.field());
    assert_eq!(
        algebra.ope(&b, &a),
        BTreeMap::from([
            (3, h.scale(int(-1))),
            (2, algebra.derivative(&h, 1).scale(int(-1))),
            (1, algebra.derivative(&h, 2).scale(symrs_core::rat(-1, 2)?)),
        ])
    );
    assert_eq!(
        algebra.normal(&a, &b).minus(&algebra.normal(&b, &a)),
        algebra.derivative(&h, 3).scale(symrs_core::rat(1, 6)?)
    );
    assert!(algebra.skew_residual(&a, &b).is_empty());
    let x = Generator::new("x", Parity::Bosonic, BigRational::new(1.into(), 2.into()));
    algebra.register(&x, &x, [(1, Field::one())])?;
    assert_eq!(
        algebra.skew_residual(&x.field(), &x.field()),
        BTreeMap::from([(1, Field::scalar(int(2)))])
    );
    assert!(
        algebra
            .jacobi(&x.field(), &x.field(), &x.field())
            .is_empty()
    );
    Ok(())
}
