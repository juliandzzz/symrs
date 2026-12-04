use super::*;
use crate::cft::Jet;
use symrs_core::{int, sym};

#[test]
fn su2_currents_and_sugawara_at_symbolic_level() {
    let k = sym("k");
    let aff = AffineAlgebra::su2(k.clone()).unwrap();
    let [e, f, h] = aff.currents() else {
        panic!("expected E, F, H")
    };
    let ope = aff.algebra();
    let identity = Field::scalar(k.clone());
    assert_eq!(
        ope.ope(&e.field(), &f.field()),
        BTreeMap::from([(1, h.field()), (2, identity.clone())])
    );
    assert_eq!(
        ope.ope(&f.field(), &e.field()),
        BTreeMap::from([(1, h.field().scale(int(-1))), (2, identity)])
    );
    assert_eq!(
        ope.ope(&h.field(), &h.field()),
        BTreeMap::from([(2, Field::scalar(int(2) * &k))])
    );
    assert!(ope.jacobi(&e.field(), &f.field(), &h.field()).is_empty());

    let shift = &k + int(2);
    let actual = aff.sugawara().unwrap();
    let undivided = Field::word(vec![jet(e, 0), jet(f, 0)])
        .scale(int(4))
        .plus(&Field::word(vec![jet(h, 0), jet(h, 0)]))
        .minus(&Field::word(vec![jet(h, 1)]).scale(int(2)));
    assert_eq!(
        actual,
        undivided.scale(int(1).div(&(int(4) * &shift)).unwrap())
    );
    assert_virasoro_and_primary_currents(&aff, &actual, (int(3) * &k).div(&shift).unwrap());
}

#[test]
fn split_form_nilpotent_sugawara_at_symbolic_level() {
    // The cotangent algebra of the Heisenberg Lie algebra, with commuting
    // dual generators P, Q, R and invariant pairings X:P, Y:Q, Z:R.
    let mut form = vec![vec![q(0); 6]; 6];
    for i in 0..3 {
        form[i][i + 3] = q(1);
        form[i + 3][i] = q(1);
    }
    let k = sym("k");
    let aff = AffineAlgebra::new(
        ["X", "Y", "Z", "P", "Q", "R"],
        form,
        [((0, 1, 2), q(1)), ((0, 5, 4), q(-1)), ((1, 5, 3), q(1))],
        q(0),
        k.clone(),
    )
    .unwrap();
    let [x, y, z, p, q_dual, r] = aff.currents() else {
        panic!("expected six currents")
    };
    let ope = aff.algebra();
    assert_eq!(
        ope.ope(&x.field(), &y.field()),
        BTreeMap::from([(1, z.field())])
    );
    assert_eq!(
        ope.ope(&x.field(), &r.field()),
        BTreeMap::from([(1, q_dual.field().scale(int(-1)))])
    );
    assert_eq!(
        ope.ope(&x.field(), &p.field()),
        BTreeMap::from([(2, Field::scalar(k))])
    );
    assert!(ope.jacobi(&x.field(), &y.field(), &r.field()).is_empty());
    assert_virasoro_and_primary_currents(&aff, &aff.sugawara().unwrap(), int(6));
}

#[test]
fn installs_sl2_with_central_currents_and_a_degenerate_form() {
    let k = sym("k");
    let spectator = Generator::new("spectator", Parity::Bosonic, q(1));
    let mut ope = OpeAlgebra::default();
    ope.register(&spectator, &spectator, [(2, Field::scalar(int(7)))])
        .unwrap();

    let currents = install_affine(
        &mut ope,
        ["E", "F", "H", "U", "R"],
        vec![
            vec![q(0), q(1), q(0), q(0), q(0)],
            vec![q(1), q(0), q(0), q(0), q(0)],
            vec![q(0), q(0), q(2), q(0), q(0)],
            vec![q(0), q(0), q(0), q(3), q(0)],
            vec![q(0), q(0), q(0), q(0), q(0)],
        ],
        [((0, 1, 2), q(1)), ((0, 2, 0), q(-2)), ((1, 2, 1), q(2))],
        k.clone(),
    )
    .unwrap();
    let [e, f, h, u, r] = currents.as_slice() else {
        panic!("expected five currents")
    };
    assert_eq!(
        ope.ope(&e.field(), &f.field()),
        BTreeMap::from([(1, h.field()), (2, Field::scalar(k.clone()))])
    );
    assert_eq!(
        ope.ope(&u.field(), &u.field()),
        BTreeMap::from([(2, Field::scalar(int(3) * &k))])
    );
    assert!(ope.ope(&u.field(), &h.field()).is_empty());
    assert!(ope.ope(&r.field(), &r.field()).is_empty());
    assert_eq!(
        ope.ope(&spectator.field(), &spectator.field()),
        BTreeMap::from([(2, Field::scalar(int(7)))])
    );
}

#[test]
fn installer_rolls_back_if_even_a_regular_pair_is_already_registered() {
    let a = Generator::new("A", Parity::Bosonic, q(1));
    let b = Generator::new("B", Parity::Bosonic, q(1));
    let mut ope = OpeAlgebra::default();
    ope.register(&b, &b, [(2, Field::scalar(int(7)))]).unwrap();

    let result = install_affine(
        &mut ope,
        ["A", "B"],
        vec![vec![q(1), q(0)], vec![q(0), q(0)]],
        [],
        int(1),
    );
    assert!(
        matches!(result, Err(AffineError::Ope(CftError::DuplicatePair(left, right))) if left == "B" && right == "B")
    );
    assert!(ope.ope(&a.field(), &a.field()).is_empty());
    assert_eq!(
        ope.ope(&b.field(), &b.field()),
        BTreeMap::from([(2, Field::scalar(int(7)))])
    );
}

#[test]
fn critical_level_keeps_currents_but_has_no_sugawara_tensor() {
    let aff = AffineAlgebra::su2(int(-2)).unwrap();
    let h = &aff.currents()[2].field();
    assert_eq!(
        aff.algebra().ope(h, h),
        BTreeMap::from([(2, Field::scalar(int(-4)))])
    );
    assert!(matches!(aff.sugawara(), Err(AffineError::CriticalLevel)));
    assert!(matches!(
        aff.central_charge(),
        Err(AffineError::CriticalLevel)
    ));
}

#[test]
fn rejects_non_lie_and_non_invariant_inputs_independently() {
    let non_lie = AffineAlgebra::new(
        ["A", "B", "C", "D", "E"],
        identity(5),
        [
            ((0, 1, 2), q(1)),
            ((0, 2, 1), q(-1)),
            ((1, 2, 0), q(1)),
            ((0, 3, 4), q(1)),
            ((0, 4, 3), q(-1)),
            ((3, 4, 0), q(1)),
        ],
        q(0),
        int(1),
    );
    assert!(matches!(non_lie, Err(AffineError::Jacobi(_))));

    let non_invariant = AffineAlgebra::new(
        ["X", "Y", "Z"],
        identity(3),
        [((0, 1, 2), q(1))],
        q(0),
        int(1),
    );
    assert!(matches!(
        non_invariant,
        Err(AffineError::NonInvariantForm(_))
    ));

    let wrong_shift = AffineAlgebra::new(["A"], identity(1), [], q(1), int(1));
    assert!(matches!(
        wrong_shift,
        Err(AffineError::KillingNormalization(0, 0))
    ));
}

#[test]
fn rejects_invalid_structure_indices_and_duplicate_coefficients() {
    let construct = |bin| AffineAlgebra::new(["A", "B"], identity(2), bin, q(0), int(1));
    assert!(matches!(
        construct([((1, 0, 0), q(1)), ((0, 1, 1), q(0))]),
        Err(AffineError::InvalidCoefficientIndex((1, 0, 0)))
    ));
    assert!(matches!(
        construct([((0, 1, 2), q(1)), ((0, 1, 1), q(0))]),
        Err(AffineError::InvalidCoefficientIndex((0, 1, 2)))
    ));
    assert!(matches!(
        construct([((0, 1, 0), q(0)), ((0, 1, 0), q(1))]),
        Err(AffineError::DuplicateCoefficient((0, 1, 0)))
    ));
}

#[test]
fn rejects_invalid_basis_and_form() {
    let construct = |names, form| AffineAlgebra::new(names, form, [], q(0), int(1));
    assert!(matches!(
        construct(["A", "A"], identity(2)),
        Err(AffineError::DuplicateCurrent(_))
    ));
    assert!(matches!(
        construct(["A", "B"], identity(1)),
        Err(AffineError::FormShape(2))
    ));
    assert!(matches!(
        construct(["A", "B"], vec![vec![q(1), q(1)], vec![q(0), q(1)]]),
        Err(AffineError::AsymmetricForm(0, 1))
    ));
    assert!(matches!(
        construct(["A", "B"], vec![vec![q(1), q(1)]; 2]),
        Err(AffineError::FormInversion(
            RationalFunctionMatrixError::Singular
        ))
    ));
    let raw = BigRational::new_raw(1.into(), 0.into());
    assert!(matches!(
        construct(["A", "B"], vec![vec![raw, q(0)], vec![q(0), q(1)]]),
        Err(AffineError::InvalidRational)
    ));
    assert!(matches!(
        AffineAlgebra::new(Vec::<String>::new(), vec![], [], q(0), int(1)),
        Err(AffineError::EmptyBasis)
    ));
}

fn assert_virasoro_and_primary_currents(aff: &AffineAlgebra, t: &Field, charge: Expr) {
    let ope = aff.algebra();
    assert_eq!(
        Field::scalar(aff.central_charge().unwrap()),
        Field::scalar(charge.clone())
    );
    assert_eq!(
        ope.ope(t, t),
        BTreeMap::from([
            (1, ope.derivative(t, 1)),
            (2, t.scale(int(2))),
            (4, Field::scalar(charge.div(&int(2)).unwrap())),
        ])
    );
    for j in aff.currents().iter().map(Generator::field) {
        assert_eq!(
            ope.ope(t, &j),
            BTreeMap::from([(1, ope.derivative(&j, 1)), (2, j)])
        );
    }
}

fn jet(generator: &Generator, order: usize) -> Jet {
    Jet {
        generator: generator.clone(),
        order,
    }
}

fn identity(dimension: usize) -> Vec<Vec<BigRational>> {
    (0..dimension)
        .map(|a| (0..dimension).map(|b| q(i64::from(a == b))).collect())
        .collect()
}

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}
