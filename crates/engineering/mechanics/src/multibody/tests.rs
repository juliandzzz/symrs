use symrs::math::SymbolicMatrixLimits;
use symrs::{Expr, Symbol, SymbolicExprMatrix, differentiate, expr::ExactConstant};

use super::rotations::{dot, zeros};
use super::scalar::{half, neg, prove_zero, square, sub};
use super::*;

#[test]
fn default_limits_build_kinematic_and_hamiltonian_models() {
    let lagrangian = LagrangianSystem::from_lagrangian(
        half(square(&e("v"))),
        vec![coord("q", "v", "a")],
        s("t"),
    )
    .unwrap();
    let hamiltonian = lagrangian.to_hamiltonian(&[s("p")]).unwrap();
    assert_exact(hamiltonian.hamiltonian().clone(), half(square(&e("p"))));
    let joint = ScrewAxis::prismatic([n(1), n(0), n(0)], MechanicsLimits::default()).unwrap();
    let chain = KinematicChain::from_joints(vec![joint], RigidTransform::identity()).unwrap();
    assert_eq!(
        chain.forward(&[n(3)]).unwrap().apply_point(&zeros()),
        [n(3), n(0), n(0)]
    );
}

#[test]
fn mechanics_limits_are_opt_in_and_cancellation_survives_unbounded_work() {
    use symrs::{CancellationToken, with_cancellation};

    let count = 2048;
    let kinetic = Expr::add((0..count).map(|i| square(&Expr::symbol(format!("v{i}")))));
    let nodes = kinetic.node_count();
    assert!(nodes > 4096);
    let model = |limits| {
        let coords = (0..count)
            .map(|i| coord(&format!("q{i}"), &format!("v{i}"), &format!("a{i}")))
            .collect();
        LagrangianSystem::new(kinetic.clone(), coords, s("t"), limits)
    };
    let system = model(MechanicsLimits::default()).unwrap();
    let exact = MechanicsLimits::unbounded()
        .with_dimension(count)
        .with_expression_nodes(nodes);
    model(exact).unwrap();
    assert_eq!(
        model(exact.with_dimension(count - 1)).unwrap_err(),
        MechanicsError::DimensionLimit(count - 1)
    );
    assert_eq!(
        model(exact.with_expression_nodes(nodes - 1)).unwrap_err(),
        MechanicsError::ExpressionLimit(nodes - 1)
    );

    let token = CancellationToken::new();
    token.cancel();
    assert!(matches!(
        with_cancellation(&token, || system.generalized_efforts()),
        Err(MechanicsError::Cancelled(_))
    ));
}

#[test]
fn unit_axis_certification_honors_the_requested_identity_budget() {
    let q = e("q");
    let a = Expr::add((1..=96).map(|i| q.pow_i64(i).unwrap()));
    let b = Expr::add((97..=192).map(|i| q.pow_i64(i).unwrap()));
    let unit = 1 + (&a + &b) * (&a - &b) - square(&a) + square(&b);
    let axis = [unit, n(0), n(0)];
    let bounded = MechanicsLimits::unbounded().with_identity_steps(32_768);
    assert!(matches!(
        ScrewAxis::prismatic(axis.clone(), bounded),
        Err(MechanicsError::IdentityLimit(32_768))
    ));
    ScrewAxis::prismatic(axis, MechanicsLimits::default()).unwrap();
}

#[test]
fn double_pendulum_newton_euler_matches_euler_lagrange_and_christoffel_form() {
    let q = [e("q1"), e("q2")];
    let v = [e("v1"), e("v2")];
    let a = [e("a1"), e("a2")];
    let (l1, l2, m1, m2, i1, i2, g) =
        (e("l1"), e("l2"), e("m1"), e("m2"), e("I1"), e("I2"), e("g"));
    let sum_v = sum([v[0].clone(), v[1].clone()]);
    let t = half(sum([
        prod([m1.clone(), square(&l1), square(&v[0])]),
        prod([i1.clone(), square(&v[0])]),
        prod([m2.clone(), square(&l1), square(&v[0])]),
        prod([m2.clone(), square(&l2), square(&sum_v)]),
        prod([i2.clone(), square(&sum_v)]),
        prod([
            n(2),
            m2.clone(),
            l1.clone(),
            l2.clone(),
            cos(q[1].clone()),
            v[0].clone(),
            sum_v,
        ]),
    ]));
    let potential = sum([
        prod([
            sum([m1.clone(), m2.clone()]),
            g.clone(),
            l1.clone(),
            sin(q[0].clone()),
        ]),
        prod([m2.clone(), g.clone(), l2.clone(), sin(sum(q.clone()))]),
    ]);
    let lagrangian = LagrangianSystem::new(
        sub(t, potential),
        vec![coord("q1", "v1", "a1"), coord("q2", "v2", "a2")],
        s("t"),
        limits(),
    )
    .unwrap();
    let required = lagrangian.generalized_efforts().unwrap();
    let manipulator = lagrangian.manipulator_equations().unwrap();
    let form = manipulator
        .efforts(&v, &a, SymbolicMatrixLimits::default())
        .unwrap();
    let m = manipulator.mass_matrix();
    let c = manipulator.coriolis_matrix();
    let qs = [s("q1"), s("q2")];
    let skew = |i, j| {
        let mass = m.entry(i, j).unwrap();
        let rate = Expr::add(
            qs.iter()
                .zip(&v)
                .map(|(q, speed)| differentiate(&mass, q).unwrap() * speed),
        );
        rate - 2 * c.entry(i, j).unwrap()
    };
    for i in 0..2 {
        for j in i..2 {
            assert_exact(m.entry(i, j).unwrap(), m.entry(j, i).unwrap());
            assert_exact(sum([skew(i, j), skew(j, i)]), n(0));
        }
    }
    let body_links = [serial_link(l1, m1, i1), serial_link(l2, m2, i2)];
    let recursive = newton_euler_inverse_dynamics(
        &body_links,
        &q,
        &v,
        &a,
        &[n(0), neg(g), n(0)],
        &Wrench::zero(),
        limits(),
    )
    .unwrap();
    for (i, effort) in required.into_iter().enumerate() {
        assert_exact(form.entry(i, 0).unwrap(), effort.clone());
        assert_exact(recursive[i].clone(), effort);
    }
}

#[test]
fn symbolic_cart_pole_kane_equations_match_lagrange() {
    let (u, w, l, m, cart, g, motor, inertia) = (
        e("u"),
        e("w"),
        e("l"),
        e("m"),
        e("M"),
        e("g"),
        e("F"),
        e("I"),
    );
    let (sine, cosine) = (sin(e("theta")), cos(e("theta")));
    let pole_velocity = [
        sum([u.clone(), prod([l.clone(), cosine.clone(), w.clone()])]),
        prod([l.clone(), sine, w.clone()]),
        n(0),
    ];
    let pole_spin = [n(0), n(0), w.clone()];
    let mass_matrix = axis_inertia(inertia.clone());
    let bodies = [
        KaneBody::new(
            cart.clone(),
            axis_inertia(n(0)),
            [u.clone(), n(0), n(0)],
            zeros(),
            Wrench::new(zeros(), [motor.clone(), n(0), n(0)]),
        ),
        KaneBody::new(
            m.clone(),
            mass_matrix,
            pole_velocity,
            pole_spin,
            Wrench::new(zeros(), [n(0), neg(prod([m.clone(), g.clone()])), n(0)]),
        ),
    ];
    let kane = kane_equations(
        &[s("x"), s("theta")],
        &[u.clone(), w.clone()],
        &[
            GeneralizedSpeed::new(s("u"), s("du")),
            GeneralizedSpeed::new(s("w"), s("dw")),
        ],
        &bodies,
        &s("t"),
        limits(),
    )
    .unwrap();
    let kinetic = sum([
        half(prod([sum([cart, m.clone()]), square(&u)])),
        prod([m.clone(), l.clone(), cosine.clone(), u, w.clone()]),
        half(prod([
            sum([prod([m.clone(), square(&l)]), inertia]),
            square(&w),
        ])),
    ]);
    let lagrangian = LagrangianSystem::new(
        sum([kinetic, prod([m, g, l, cosine])]),
        vec![coord("x", "u", "du"), coord("theta", "w", "dw")],
        s("t"),
        limits(),
    )
    .unwrap();
    for (a, b) in kane
        .residuals()
        .zip(lagrangian.euler_lagrange(&[motor, n(0)]).unwrap())
    {
        assert_exact(a, neg(b));
    }
}

#[test]
fn hamiltonian_and_time_dependent_lagrange_equations() {
    let x = e("x");
    let v = e("v");
    let coeff = sum([n(2), cos(x.clone())]);
    let kinetic = half(prod([coeff.clone(), square(&v)]));
    let sys = LagrangianSystem::new(kinetic, vec![coord("x", "v", "a")], s("t"), limits()).unwrap();
    let h = sys
        .legendre_transform(&[s("p")], SymbolicMatrixLimits::default())
        .unwrap();
    assert!(!h.hamiltonian().domain_conditions().is_empty());
    let h_dot = h.equations().unwrap();
    let q_rate = h_dot.entry(0, 0).unwrap();
    assert_exact(prod([q_rate, coeff]), e("p"));

    let driven = sum([
        half(square(&v)),
        prod([e("t"), v.clone()]),
        neg(half(square(&x))),
    ]);
    let sys = LagrangianSystem::new(driven, vec![coord("x", "v", "a")], s("t"), limits()).unwrap();
    assert_exact(
        sys.generalized_efforts().unwrap()[0].clone(),
        sum([e("a"), n(1), x.clone()]),
    );
    assert!(matches!(
        sys.manipulator_equations(),
        Err(MechanicsError::Unverified(_))
    ));
    let canonical = sys
        .legendre_transform_with_inverse(&[s("p")], &[sub(e("p"), e("t"))])
        .unwrap();
    let rates = canonical.equations().unwrap();
    assert_exact(rates.entry(0, 0).unwrap(), sub(e("p"), e("t")));
    assert_exact(rates.entry(1, 0).unwrap(), neg(x));
    assert!(
        sys.legendre_transform_with_inverse(&[s("p")], &[n(0)])
            .is_err()
    );
}

#[test]
fn scalar_relativistic_legendre_transform_is_exact_and_domain_aware() {
    use super::scalar::sqrt;
    use symrs::{DomainCondition, parse_expr};

    let v = |text| parse_expr(text).unwrap();
    let transform = |lagrangian| {
        LagrangianSystem::new(lagrangian, vec![coord("q", "dq", "ddq")], s("t"), limits())
            .unwrap()
            .to_hamiltonian(&[s("p")])
    };
    let free = v("-sqrt(1-dq^2)");
    let result = transform(free.clone()).unwrap();
    let expected = sqrt(v("1+p^2")).unwrap();
    assert_eq!(*result.hamiltonian(), expected);
    let explicit_power = neg(sqrt(v("1-dq^2")).unwrap());
    assert_eq!(*transform(explicit_power).unwrap().hamiltonian(), expected);
    let shifted = transform(v("-2*sqrt(4-(dq-1)^2)")).unwrap();
    let expected = Expr::add([e("p"), sqrt(v("16+4*p^2")).unwrap()]);
    assert_eq!(*shifted.hamiltonian(), expected);
    assert!(matches!(
        transform(v("-sqrt(1+dq^2)")),
        Err(MechanicsError::NonQuadraticVelocity)
    ));
    assert!(matches!(
        transform(v("-sqrt(-1-dq^2)")),
        Err(MechanicsError::NonQuadraticVelocity)
    ));
    let guarded = free.with_domain_condition(DomainCondition::NonZero(e("dq")));
    assert!(matches!(
        transform(guarded),
        Err(MechanicsError::NonQuadraticVelocity)
    ));
}

#[test]
fn poe_forward_and_jacobians_match_analytic_planar_two_and_three_link_chains() {
    let lengths = [e("l1"), e("l2"), e("l3")];
    let vars = [s("q1"), s("q2"), s("q3")];
    let angles = [e("q1"), e("q2"), e("q3")];
    for dof in [2, 3] {
        let mut offset = n(0);
        let mut accumulated = n(0);
        let mut points = [n(0), n(0), n(0)];
        let mut screws = Vec::new();
        for (length, angle) in lengths[..dof].iter().zip(&angles) {
            screws.push(
                ScrewAxis::revolute(z_axis(), &[offset.clone(), n(0), n(0)], limits()).unwrap(),
            );
            offset = sum([offset, length.clone()]);
            accumulated = sum([accumulated, angle.clone()]);
            points[0] = sum([
                points[0].clone(),
                prod([length.clone(), cos(accumulated.clone())]),
            ]);
            points[1] = sum([
                points[1].clone(),
                prod([length.clone(), sin(accumulated.clone())]),
            ]);
        }
        let chain = KinematicChain::new(screws, home_offset(offset), limits()).unwrap();
        let fk = chain.forward(&angles[..dof]).unwrap();
        assert_vector(fk.apply_point(&zeros()), points.clone());
        let geometric = chain.geometric_jacobian(&angles[..dof]).unwrap();
        let spatial = chain.spatial_jacobian(&angles[..dof]).unwrap();
        let analytic = chain.analytic_spatial_jacobian(&vars[..dof]).unwrap();
        assert_matrix(&spatial, &analytic);
        for (col, q) in vars[..dof].iter().enumerate() {
            for (row, position) in points.iter().enumerate() {
                assert_exact(
                    geometric.entry(row + 3, col).unwrap(),
                    differentiate(position, q).unwrap(),
                );
            }
        }
        if dof == 2 {
            assert_matrix(
                &chain.body_jacobian(&angles[..dof]).unwrap(),
                &chain.analytic_body_jacobian(&vars[..dof]).unwrap(),
            );
        }
    }
}

#[test]
fn quaternion_rodrigues_and_adjoint_identities_are_exact() {
    let angle = prod([n(2), e("a")]);
    let axis = z_axis();
    let r = Rotation::rodrigues(&axis, angle.clone(), limits()).unwrap();
    let q = UnitQuaternion::from_axis_angle(&axis, angle, limits()).unwrap();
    assert_matrix(&r.matrix().unwrap(), &q.rotation().matrix().unwrap());
    let i = UnitQuaternion::try_new(n(0), [n(1), n(0), n(0)], limits()).unwrap();
    let j = UnitQuaternion::try_new(n(0), [n(0), n(1), n(0)], limits()).unwrap();
    let k = i.compose(&j, limits()).unwrap();
    assert_eq!(
        k.components().cloned().collect::<Vec<_>>(),
        vec![n(0), n(0), n(0), n(1)]
    );
    assert_matrix(
        &i.rotation().compose(&j.rotation()).matrix().unwrap(),
        &k.rotation().matrix().unwrap(),
    );
    let restored =
        UnitQuaternion::from_rotation(&k.rotation(), QuaternionChart::Z, limits()).unwrap();
    assert_matrix(
        &restored.rotation().matrix().unwrap(),
        &k.rotation().matrix().unwrap(),
    );
    let t = RigidTransform::new(r, [e("p1"), e("p2"), e("p3")]);
    let local = Twist::new([e("wx"), e("wy"), e("wz")], [e("vx"), e("vy"), e("vz")]);
    let wrench = Wrench::new([e("nx"), e("ny"), e("nz")], [e("fx"), e("fy"), e("fz")]);
    assert_exact(
        t.transform_wrench(&wrench)
            .power(&t.transform_twist(&local)),
        wrench.power(&local),
    );
    let ht = t.matrix().unwrap();
    let conjugated = ht
        .mul(&local.hat().unwrap())
        .unwrap()
        .mul(&t.inverse().matrix().unwrap())
        .unwrap();
    assert_matrix(&conjugated, &t.transform_twist(&local).hat().unwrap());
    let restored = Twist::vee(&local.hat().unwrap(), limits()).unwrap();
    for (a, b) in restored.components().zip(local.components()) {
        assert_exact(a.clone(), b.clone());
    }
    let product = t
        .adjoint()
        .unwrap()
        .mul(&t.inverse().adjoint().unwrap())
        .unwrap();
    assert_matrix(&product, &SymbolicExprMatrix::identity(6).unwrap());
}

#[test]
fn inverse_kinematics_known_branches_and_unreachable_targets() {
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let q2 = planar_2r_inverse_kinematics([n(1), n(1)], [n(1), n(1)], IkBranch::Positive, limits())
        .unwrap();
    assert_exact(q2[0].clone(), n(0));
    assert_exact(q2[1].clone(), half(pi.clone()));
    let q3 = planar_3r_inverse_kinematics(
        [n(2), n(1), n(0)],
        [n(1), n(1), n(1)],
        IkBranch::Positive,
        limits(),
    )
    .unwrap();
    assert_exact(q3[0].clone(), n(0));
    assert_exact(q3[1].clone(), half(pi.clone()));
    assert_exact(q3[2].clone(), neg(half(pi.clone())));
    let neg_branch =
        planar_2r_inverse_kinematics([n(1), n(1)], [n(1), n(1)], IkBranch::Negative, limits())
            .unwrap();
    assert_exact(neg_branch[0].clone(), half(pi.clone()));
    assert_exact(neg_branch[1].clone(), neg(half(pi.clone())));
    assert_eq!(
        planar_2r_inverse_kinematics([n(3), n(0)], [n(1), n(1)], IkBranch::Positive, limits())
            .unwrap_err(),
        MechanicsError::Unreachable
    );
    let known = SymbolicExprMatrix::from_rows(vec![
        vec![n(0), n(0), n(1)],
        vec![n(0), n(1), n(0)],
        vec![n(-1), n(0), n(0)],
    ])
    .unwrap();
    let wrist = Rotation::try_from_matrix(&known, limits()).unwrap();
    let wrist_angles =
        spherical_wrist_inverse_kinematics(&wrist, IkBranch::Positive, limits()).unwrap();
    assert_vector(wrist_angles, [n(0), half(pi), n(0)]);
}

#[test]
fn spherical_wrist_uses_exact_polar_charts() {
    let pi = Expr::exact_constant(ExactConstant::Pi);
    for branch in [IkBranch::Positive, IkBranch::Negative] {
        for (middle, first) in [
            (pi.clone(), n(0)),
            (pi.clone(), half(pi.clone())),
            (n(0), half(pi.clone())),
        ] {
            let rotation = Rotation::rz(first.clone()).compose(&Rotation::ry(middle.clone()));
            let angles = spherical_wrist_inverse_kinematics(&rotation, branch, limits()).unwrap();
            let expected_middle = if branch == IkBranch::Negative {
                neg(middle)
            } else {
                middle
            };
            assert_eq!(angles, [first, expected_middle, n(0)]);
            let [alpha, beta, gamma] = angles;
            let reconstructed = Rotation::rz(alpha)
                .compose(&Rotation::ry(beta))
                .compose(&Rotation::rz(gamma));
            assert_matrix(
                &reconstructed.matrix().unwrap(),
                &rotation.matrix().unwrap(),
            );
        }
    }
    let guard = symrs::DomainCondition::NonZero(e("k"));
    let half_turn = Rotation::ry(pi.clone().with_domain_condition(guard.clone()));
    let angles =
        spherical_wrist_inverse_kinematics(&half_turn, IkBranch::Positive, limits()).unwrap();
    assert_eq!(angles[0], n(0).with_domain_condition(guard.clone()));
    assert_eq!(angles[1], pi.with_domain_condition(guard));
}

#[test]
fn folded_planar_origin_selects_a_representative_and_keeps_link_domain() {
    let pi = Expr::exact_constant(ExactConstant::Pi);
    for (branch, elbow) in [
        (IkBranch::Positive, pi.clone()),
        (IkBranch::Negative, neg(pi.clone())),
    ] {
        let lengths = [n(1), n(1)];
        let [first, second] =
            planar_2r_inverse_kinematics([n(0), n(0)], lengths, branch, limits()).unwrap();
        assert_eq!([first.clone(), second.clone()], [n(0), elbow]);
        let tip = Rotation::rz(first.clone()).apply(&[n(1), n(0), n(0)]);
        let offset = Rotation::rz(Expr::add([first, second])).apply(&[n(1), n(0), n(0)]);
        assert_vector(super::rotations::plus(&tip, &offset), zeros());
    }
    assert!(matches!(
        planar_2r_inverse_kinematics([n(0), n(0)], [n(1), n(2)], IkBranch::Positive, limits()),
        Err(MechanicsError::Unreachable)
    ));
    let guarded = n(1).with_domain_condition(symrs::DomainCondition::NonZero(e("k")));
    let result =
        planar_2r_inverse_kinematics([n(0), n(0)], [n(1), guarded], IkBranch::Positive, limits())
            .unwrap();
    assert!(
        result
            .iter()
            .all(|angle| !angle.domain_conditions().is_empty())
    );
}

#[test]
fn prismatic_axis_effort_and_input_checks() {
    let axis = ScrewAxis::prismatic([n(1), n(0), n(0)], limits()).unwrap();
    let inertia = RigidBodyInertia::new(e("m"), zeros(), &axis_inertia(n(0)), limits()).unwrap();
    let link = SerialLink::new(axis, RigidTransform::identity(), inertia, limits()).unwrap();
    let load = Wrench::new(zeros(), [e("F"), n(0), n(0)]);
    let effort = newton_euler_inverse_dynamics(
        &[link],
        &[e("q")],
        &[e("v")],
        &[e("a")],
        &[e("g"), n(0), n(0)],
        &load,
        limits(),
    )
    .unwrap();
    assert_exact(
        effort[0].clone(),
        sum([prod([e("m"), sub(e("a"), e("g"))]), e("F")]),
    );
    assert!(ScrewAxis::prismatic(zeros(), limits()).is_err());
    assert_eq!(dot(&z_axis(), &z_axis()), n(1));
    assert_vector(
        so3_vee(&so3_hat(&z_axis()).unwrap(), limits()).unwrap(),
        z_axis(),
    );
}

fn serial_link(length: Expr, mass: Expr, inertia: Expr) -> SerialLink {
    let screw = ScrewAxis::revolute(z_axis(), &zeros(), limits()).unwrap();
    let inertia = RigidBodyInertia::new(mass, zeros(), &axis_inertia(inertia), limits()).unwrap();
    SerialLink::new(screw, home_offset(length), inertia, limits()).unwrap()
}
fn home_offset(x: Expr) -> RigidTransform {
    RigidTransform::new(Rotation::identity(), [x, n(0), n(0)])
}
fn axis_inertia(iz: Expr) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_triplets(3, 3, [(2, 2, iz)]).unwrap()
}
fn z_axis() -> Vector3 {
    [n(0), n(0), n(1)]
}
fn coord(q: &str, v: &str, a: &str) -> GeneralizedCoord {
    GeneralizedCoord::new(s(q), s(v), s(a))
}
fn limits() -> MechanicsLimits {
    MechanicsLimits::default()
}
fn e(name: &str) -> Expr {
    Expr::symbol(name)
}
fn s(name: &str) -> Symbol {
    Symbol::new(name)
}
fn n(value: i32) -> Expr {
    Expr::integer(value)
}
fn sum<const N: usize>(terms: [Expr; N]) -> Expr {
    Expr::add(terms)
}
fn prod<const N: usize>(terms: [Expr; N]) -> Expr {
    Expr::mul(terms)
}
fn sin(angle: Expr) -> Expr {
    Expr::apply("sin", [angle])
}
fn cos(angle: Expr) -> Expr {
    Expr::apply("cos", [angle])
}
fn assert_exact(a: Expr, b: Expr) {
    let residual = sub(a.clone(), b.clone());
    assert!(
        prove_zero(&residual, limits()).unwrap_or_else(|e| panic!("{e}: {residual}")),
        "{a} != {b}"
    );
}
fn assert_matrix(left: &SymbolicExprMatrix, right: &SymbolicExprMatrix) {
    assert_eq!(left.shape(), right.shape());
    for i in 0..left.rows() {
        for j in 0..left.columns() {
            assert_exact(left.entry(i, j).unwrap(), right.entry(i, j).unwrap());
        }
    }
}
fn assert_vector(left: Vector3, right: Vector3) {
    for (a, b) in left.into_iter().zip(right) {
        assert_exact(a, b);
    }
}
