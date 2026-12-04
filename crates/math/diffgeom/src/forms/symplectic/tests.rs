use symrs::{DomainCondition, Expr, Symbol};

use super::*;

#[test]
fn canonical_hamiltonian_vector_field_satisfies_interior_equation_and_bracket_sign() {
    let coordinates = chart(["q", "p"]);
    let omega = SymplecticForm::canonical(coordinates.clone()).unwrap();
    let [q, p] = symbols(["q", "p"]);
    let h = scaled(Expr::add([power(q.clone(), 2), power(p.clone(), 2)]), 1, 2);
    let vector = omega.hamiltonian_vector_field(&h).unwrap();
    assert_eq!(vector, [p.clone(), negate(q.clone())]);
    let dh = DifferentialForm::new(coordinates.clone(), 0, [(vec![], h.clone())])
        .unwrap()
        .exterior_derivative()
        .unwrap();
    assert_eq!(omega.form().interior_product(&vector).unwrap(), dh);
    let poisson = PoissonBivector::canonical(coordinates).unwrap();
    assert_eq!(poisson.bracket(&q, &h).unwrap(), p);
    assert_eq!(poisson.bracket(&q, &q).unwrap(), Expr::integer(0));
}

#[test]
fn variable_symplectic_inverse_satisfies_hamiltonian_equation_on_regular_locus() {
    let coordinates = chart(["x", "y", "z", "w"]);
    let [x, _, z, w] = symbols(["x", "y", "z", "w"]);
    let omega = SymplecticForm::new(form(
        coordinates.clone(),
        2,
        [
            (vec![0, 1], Expr::integer(1)),
            (vec![0, 2], x.clone()),
            (vec![1, 3], Expr::integer(1)),
            (vec![2, 3], Expr::integer(1)),
        ],
    ))
    .unwrap();
    let h = Expr::mul([z, w]);
    let vector = omega.hamiltonian_vector_field(&h).unwrap();
    let contraction = omega.form().interior_product(&vector).unwrap();
    let dh = form(coordinates, 0, [(vec![], h)])
        .exterior_derivative()
        .unwrap();
    for i in 0..4 {
        assert_same_value(
            &contraction.coefficient(&[i]).unwrap(),
            &dh.coefficient(&[i]).unwrap(),
        );
    }
    let coefficient = omega.poisson_bivector().component(0, 1).unwrap();
    assert_same_value(
        &coefficient,
        &power(Expr::add([Expr::integer(1), negate(x)]), -1),
    );
    assert!(
        coefficient
            .domain_conditions()
            .iter()
            .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
    );
}

#[test]
fn six_dimensional_pfaffian_inverse_agrees_with_canonical_brackets() {
    let coordinates = chart(["q1", "q2", "q3", "p1", "p2", "p3"]);
    let canonical = SymplecticForm::canonical(coordinates).unwrap();
    let general = SymplecticForm::new(canonical.form().clone()).unwrap();
    for i in 0..6 {
        for j in 0..6 {
            assert_eq!(
                general.poisson_bivector().component(i, j).unwrap(),
                canonical.poisson_bivector().component(i, j).unwrap()
            );
        }
    }
}

#[test]
fn symplectic_constructor_rejects_wrong_degree_odd_dimension_nonclosure_and_degeneracy() {
    let coordinates = chart(["x", "y", "z", "w"]);
    let [z] = symbols(["z"]);
    assert!(matches!(
        SymplecticForm::new(form(coordinates.clone(), 2, [(vec![0, 1], z)])),
        Err(SymplecticError::NotClosed)
    ));
    assert!(matches!(
        SymplecticForm::new(form(
            coordinates.clone(),
            2,
            [(vec![0, 1], Expr::integer(1))]
        )),
        Err(SymplecticError::DegenerateSymplecticForm)
    ));
    assert!(matches!(
        SymplecticForm::new(DifferentialForm::zero(coordinates, 1)),
        Err(SymplecticError::FormDegree { .. })
    ));
    assert!(matches!(
        SymplecticForm::canonical(chart(["x", "y", "z"])),
        Err(SymplecticError::SymplecticDimension(3))
    ));
}

#[test]
fn so3_has_cyclic_brackets_and_quadratic_casimir() {
    let pi = PoissonBivector::so3(chart(["x", "y", "z"])).unwrap();
    let [x, y, z] = symbols(["x", "y", "z"]);
    let casimir = Expr::add([
        power(x.clone(), 2),
        power(y.clone(), 2),
        power(z.clone(), 2),
    ]);
    for (a, b, c) in [(&x, &y, &z), (&y, &z, &x), (&z, &x, &y)] {
        assert_eq!(pi.bracket(a, b).unwrap(), *c);
        assert_eq!(pi.bracket(&casimir, a).unwrap(), Expr::integer(0));
    }
}

#[test]
fn general_jacobi_normalizes_nontrivial_cancellation_and_rejects_a_non_poisson_tensor() {
    let coordinates = chart(["x", "y", "z"]);
    let [x, y, z] = symbols(["x", "y", "z"]);
    let factor = Expr::add([x.clone(), y.clone()]);
    let pi = PoissonBivector::new(
        coordinates.clone(),
        [
            ([0, 1], Expr::mul([z.clone(), factor.clone()])),
            ([1, 2], Expr::mul([x.clone(), factor.clone()])),
            ([2, 0], Expr::mul([y.clone(), factor.clone()])),
        ],
    )
    .unwrap();
    assert_same_value(&pi.bracket(&x, &y).unwrap(), &Expr::mul([z, factor]));
    assert!(matches!(
        PoissonBivector::new(coordinates.clone(), [([0, 1], x), ([0, 2], y)]),
        Err(SymplecticError::Jacobi(0, 1, 2))
    ));
    assert!(matches!(
        PoissonBivector::new(coordinates, [([0, 4], Expr::integer(1))]),
        Err(SymplecticError::Form(FormError::Geometry(
            GeometryError::Index { .. }
        )))
    ));
}

#[test]
fn nonlinear_darboux_pullback_preserves_the_chart_restriction() {
    let target = chart(["x", "y"]);
    let source = chart(["q", "p"]);
    let [x, q, p] = symbols(["x", "q", "p"]);
    let omega = SymplecticForm::new(form(target.clone(), 2, [(vec![0, 1], x)])).unwrap();
    let map = ChartMap::new(
        source.clone(),
        target.clone(),
        vec![q.clone(), Expr::mul([p.clone(), power(q.clone(), -1)])],
    )
    .unwrap();
    let pulled = map
        .certify_darboux(&omega)
        .unwrap()
        .coefficient(&[0, 1])
        .unwrap();
    assert!(
        pulled
            .domain_conditions()
            .contains(&DomainCondition::NonZero(q.clone()))
    );
    assert_eq!(
        pulled.as_rational().unwrap(),
        Expr::integer(1).as_rational().unwrap()
    );
    let wrong = ChartMap::new(source, target, vec![p, q]).unwrap();
    assert!(matches!(
        wrong.certify_darboux(&omega),
        Err(SymplecticError::PullbackMismatch)
    ));
}

#[test]
fn pullback_is_simultaneous_and_checks_roles_and_even_canceled_domain_restrictions() {
    let coordinates = chart(["x", "y"]);
    let [x, y, u] = symbols(["x", "y", "u"]);
    let swap = ChartMap::new(
        coordinates.clone(),
        coordinates.clone(),
        vec![y.clone(), x.clone()],
    )
    .unwrap();
    assert_eq!(swap.pullback_scalar(&x).unwrap(), y);
    let source = chart(["u"]);
    assert!(matches!(
        ChartMap::new(
            source.clone(),
            coordinates.clone(),
            vec![x.clone(), u.clone()]
        ),
        Err(SymplecticError::CoordinateCapture(_))
    ));
    let inclusion = ChartMap::new(
        source,
        coordinates.clone(),
        vec![Expr::integer(0), u.clone()],
    )
    .unwrap();
    assert!(matches!(
        inclusion.pullback_scalar(&u),
        Err(SymplecticError::CoordinateCapture(_))
    ));
    let zero = form(
        coordinates,
        2,
        [(
            vec![0, 1],
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x)),
        )],
    );
    assert!(zero.is_zero());
    assert!(matches!(
        inclusion.pullback(&zero),
        Err(SymplecticError::EmptyDomain)
    ));
}

#[test]
fn contact_reeb_is_exact_for_a_nonconstant_multiple_and_in_dimension_one() {
    let [x, y] = symbols(["x", "y"]);
    let contact = ContactForm::new(form(
        chart(["x", "y", "z"]),
        1,
        [
            (vec![2], x.clone()),
            (vec![0], negate(Expr::mul([x.clone(), y]))),
        ],
    ))
    .unwrap();
    let reeb = contact.reeb_vector_field();
    assert_same_value(&reeb[0], &Expr::integer(0));
    assert_same_value(&reeb[1], &negate(power(x.clone(), -2)));
    assert_same_value(&reeb[2], &power(x, -1));
    assert!(
        reeb.iter()
            .all(|entry| !entry.domain_conditions().is_empty())
    );
    let contraction = contact
        .form()
        .interior_product(reeb)
        .unwrap()
        .coefficient(&[])
        .unwrap();
    assert_same_value(&contraction, &Expr::integer(1));
    assert!(
        contact
            .form()
            .exterior_derivative()
            .unwrap()
            .interior_product(reeb)
            .unwrap()
            .is_zero()
    );
    let contact = ContactForm::new(form(chart(["t"]), 1, [(vec![0], Expr::integer(2))])).unwrap();
    assert_eq!(
        contact.reeb_vector_field(),
        &[Expr::rational(1, 2).unwrap()]
    );
}

#[test]
fn contact_rejects_noncontact_volume_and_even_dimension() {
    assert!(matches!(
        ContactForm::new(form(
            chart(["x", "y", "z"]),
            1,
            [(vec![2], Expr::integer(1))]
        )),
        Err(SymplecticError::DegenerateContactForm)
    ));
    assert!(matches!(
        ContactForm::new(form(chart(["x", "y"]), 1, [(vec![0], Expr::integer(1))])),
        Err(SymplecticError::ContactDimension(2))
    ));
}

#[test]
fn local_reduction_certifies_noncentral_level_of_affine_lie_poisson_target() {
    let ambient = chart(["q1", "q2", "p1", "p2"]);
    let [q1, p1, u, v] = symbols(["q1", "p1", "u", "v"]);
    let target = PoissonBivector::new(chart(["j1", "j2"]), [([0, 1], Expr::symbol("j2"))]).unwrap();
    let j = MomentMap::new(
        SymplecticForm::canonical(ambient.clone()).unwrap(),
        &target,
        vec![Expr::mul([q1, p1.clone()]), p1],
    )
    .unwrap();
    let level = chart(["u", "v"]);
    let inclusion = ChartMap::new(
        level.clone(),
        ambient,
        vec![Expr::integer(0), u.clone(), Expr::integer(1), v.clone()],
    )
    .unwrap();
    let reduced_chart = chart(["a", "b"]);
    let projection = ChartMap::new(level, reduced_chart.clone(), vec![u, v]).unwrap();
    let reduced_form = SymplecticForm::canonical(reduced_chart).unwrap();
    let result = j
        .reduce_local(
            &[Expr::integer(0), Expr::integer(1)],
            &inclusion,
            LocalQuotient::Chart {
                projection: &projection,
                reduced_form: &reduced_form,
            },
        )
        .unwrap();
    assert_eq!(
        result.level_form().coefficient(&[0, 1]).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(result.regular_minor(), &Expr::integer(1));
    assert_eq!(result.projection_minor(), Some(&Expr::integer(1)));
    assert!(matches!(
        j.reduce_local(
            &[Expr::integer(0), Expr::integer(1)],
            &inclusion,
            LocalQuotient::Point
        ),
        Err(SymplecticError::NoDescent)
    ));
}

#[test]
fn regular_level_and_descent_checks_reject_bad_inputs_and_keep_symbolic_pivots() {
    let ambient = chart(["q1", "q2", "p1", "p2"]);
    let level = chart(["t", "u", "v"]);
    let [t, u, v, k, p1] = symbols(["t", "u", "v", "k", "p1"]);
    let target = PoissonBivector::new(chart(["j"]), []).unwrap();
    let moment = MomentMap::new(
        SymplecticForm::canonical(ambient.clone()).unwrap(),
        &target,
        vec![power(p1, 2)],
    )
    .unwrap();
    let include = |first, momentum| {
        ChartMap::new(
            level.clone(),
            ambient.clone(),
            vec![first, u.clone(), momentum, v.clone()],
        )
        .unwrap()
    };
    let inclusion = include(t.clone(), k.clone());
    let quotient_chart = chart(["a", "b"]);
    let reduced_form = SymplecticForm::canonical(quotient_chart.clone()).unwrap();
    let quotient_map =
        |coordinates| ChartMap::new(level.clone(), quotient_chart.clone(), coordinates).unwrap();
    let good = quotient_map(vec![u.clone(), v.clone()]);
    let candidate = |projection| LocalQuotient::Chart {
        projection,
        reduced_form: &reduced_form,
    };
    let square = power(k.clone(), 2);
    let result = moment
        .reduce_local(std::slice::from_ref(&square), &inclusion, candidate(&good))
        .unwrap();
    let minor = scaled(k.clone(), 2, 1);
    assert_same_value(result.regular_minor(), &minor);
    assert!(
        result
            .domain_conditions()
            .any(|guard| guard == &DomainCondition::NonZero(minor.clone()))
    );
    assert_eq!(result.immersion_minor(), &Expr::integer(1));
    assert_same_value(
        &result.level_form().coefficient(&[1, 2]).unwrap(),
        &Expr::integer(1),
    );
    assert!(matches!(
        moment.reduce_local(&[Expr::integer(0)], &inclusion, candidate(&good)),
        Err(SymplecticError::LevelMismatch(0))
    ));
    assert!(matches!(
        moment.reduce_local(std::slice::from_ref(&t), &inclusion, candidate(&good)),
        Err(SymplecticError::CoordinateDependentLevel(_))
    ));
    assert!(matches!(
        moment.reduce_local(
            &[Expr::integer(0)],
            &include(t, Expr::integer(0)),
            candidate(&good)
        ),
        Err(SymplecticError::NonregularLevel)
    ));
    assert!(matches!(
        moment.reduce_local(
            std::slice::from_ref(&square),
            &include(Expr::integer(0), k),
            candidate(&good)
        ),
        Err(SymplecticError::NotImmersion)
    ));
    let bad_projection = quotient_map(vec![u.clone(), u.clone()]);
    assert!(matches!(
        moment.reduce_local(
            std::slice::from_ref(&square),
            &inclusion,
            candidate(&bad_projection)
        ),
        Err(SymplecticError::NotSubmersion)
    ));
    let reversed = quotient_map(vec![v, u]);
    assert!(matches!(
        moment.reduce_local(&[square], &inclusion, candidate(&reversed)),
        Err(SymplecticError::NoDescent)
    ));
}

#[test]
fn moment_map_rejects_wrong_equivariance_and_nonlinear_target_and_reduces_to_point() {
    let ambient = chart(["q", "p"]);
    let omega = SymplecticForm::canonical(ambient.clone()).unwrap();
    let [q, p, t] = symbols(["q", "p", "t"]);
    let abelian_two = PoissonBivector::new(chart(["a", "b"]), []).unwrap();
    assert!(matches!(
        MomentMap::new(omega.clone(), &abelian_two, vec![q, p.clone()]),
        Err(SymplecticError::NotEquivariant(0, 1))
    ));
    let nonlinear =
        PoissonBivector::new(chart(["a", "b"]), [([0, 1], power(Expr::symbol("b"), 2))]).unwrap();
    assert!(matches!(
        MomentMap::new(omega.clone(), &nonlinear, vec![p.clone(), p.clone()]),
        Err(SymplecticError::NotLiePoisson)
    ));
    let target = PoissonBivector::new(chart(["a"]), []).unwrap();
    let j = MomentMap::new(omega, &target, vec![p]).unwrap();
    let inclusion = ChartMap::new(chart(["t"]), ambient, vec![t, Expr::integer(7)]).unwrap();
    let result = j
        .reduce_local(&[Expr::integer(7)], &inclusion, LocalQuotient::Point)
        .unwrap();
    assert!(result.level_form().is_zero());
    assert_eq!(result.projection_minor(), None);
}

fn chart<const N: usize>(names: [&str; N]) -> Chart {
    Chart::new(names.into_iter().map(Symbol::new).collect()).unwrap()
}

fn symbols<const N: usize>(names: [&str; N]) -> [Expr; N] {
    names.map(Expr::symbol)
}

fn power(expr: Expr, exponent: i32) -> Expr {
    Expr::pow(expr, exponent).unwrap()
}

fn scaled(expr: Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::mul([expr, Expr::rational(numerator, denominator).unwrap()])
}

fn form<const N: usize>(
    chart: Chart,
    degree: isize,
    terms: [(Vec<usize>, Expr); N],
) -> DifferentialForm {
    DifferentialForm::new(chart, degree, terms).unwrap()
}

fn assert_same_value(left: &Expr, right: &Expr) {
    assert!(
        is_zero(&difference(left.clone(), right.clone()).unwrap()),
        "{left:?} != {right:?}"
    );
}
