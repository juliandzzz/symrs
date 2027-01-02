//! Exact finite-recoil velocity cuts and independent spectator pole charts.

use super::*;

#[test]
fn rank_one_residues_generate_a_full_cyclic_gauge() {
    // The divided residues have opposite regulator powers; the product
    // joins both directions, so there is no separate scalar block.
    let system = DifferentialEquationSystem::from_matrix(
        Symbol::new("x"),
        Symbol::new("e"),
        vec![vec![r("0"), r("e^2*x^-1")], vec![r("(x-1)^-1"), r("0")]],
    )
    .unwrap();
    let chart = system.canonicalize().unwrap();
    assert_eq!(chart.residues().len(), 2);
    check_dlog(&system, &chart);
}

#[test]
fn direct_sum_gauges_keep_permuted_cyclic_blocks_independent() {
    for (n, pair, other) in [
        (4, (0, 1), None),
        (6, (0, 1), None),
        (4, (0, 1), Some((2, 3))),
        (10, (7, 2), Some((1, 9))),
    ] {
        let mut matrix = vec![vec![r("0"); n]; n];
        let (i, j) = pair;
        matrix[i][j] = r("e^2*x^-1");
        matrix[j][i] = r("(x-1)^-1");
        if let Some((u, v)) = other {
            matrix[u][v] = r("2*e^3*x^-1");
            matrix[v][u] = r("e^-1*(x-2)^-1");
        }
        let system =
            DifferentialEquationSystem::from_matrix(Symbol::new("x"), Symbol::new("e"), matrix)
                .unwrap();
        let chart = system.canonicalize().unwrap();
        assert_eq!(chart.residues().len(), if other.is_some() { 3 } else { 2 });
        check_dlog(&system, &chart);
    }
}

#[test]
fn cyclic_orbit_splits_a_hidden_two_dimensional_complement() {
    let matrix = Matrix::from_rows(vec![
        vec![r("0"), r("e^2*x^-1"), r("0"), r("0")],
        vec![r("(x-1)^-1"), r("0"), r("0"), r("0")],
        vec![r("0"), r("0"), r("0"), r("e^2*(x-2)^-1")],
        vec![r("0"), r("0"), r("(x-3)^-1"), r("0")],
    ])
    .unwrap();
    let mix = Matrix::from_rows(vec![
        vec![r("1"), r("0"), r("1"), r("0")],
        vec![r("0"), r("1"), r("0"), r("1")],
        vec![r("1"), r("0"), r("-1"), r("0")],
        vec![r("0"), r("1"), r("0"), r("-1")],
    ])
    .unwrap();
    let mixed = mix
        .mul(&matrix)
        .unwrap()
        .mul(&mix.inverse().unwrap())
        .unwrap();
    let system =
        DifferentialEquationSystem::from_matrix(Symbol::new("x"), Symbol::new("e"), rows(&mixed))
            .unwrap();
    let chart = system.canonicalize().unwrap();
    assert_eq!(chart.residues().len(), 4);
    check_dlog(&system, &chart);
}

#[test]
fn cover_removes_apparent_poles_before_splitting_moving_ones() {
    // An apparent y=0 would pull back to nonsplit x²+1 if the cover restarted.
    let entry = r("(y^2-1)^-1+y^-1+e*(y-1+1/2*t)^-1");
    let system = DifferentialEquationSystem::from_matrix(
        Symbol::new("y"),
        Symbol::new("e"),
        vec![vec![entry]],
    )
    .unwrap();
    let chart = system.canonicalize().unwrap();
    let t = Symbol::new("t");
    let phi = chart.variable_map().unwrap().clone();
    let substitutions = HashMap::from([
        (system.parameter(), phi),
        (t.clone(), chart.spectator_map()[&t].clone()),
    ]);
    let pulled = pull_back(&system, &substitutions, &r("-1/2*(1-x^-2)"));
    assert_eq!(chart.residues().len(), 3);
    check_dlog(&pulled, &chart);
}

#[test]
fn signed_velocity_charts_have_the_same_five_logarithmic_letters() {
    let reduced = velocity_reduced();
    for (map, jacobian, moving) in [
        ("-1/2*(x+x^-1)", "-1/2*(1-x^-2)", ["-v", "-v^-1"]),
        ("1/2*(x+x^-1)", "1/2*(1-x^-2)", ["v", "v^-1"]),
    ] {
        let substitutions = HashMap::from([
            (Symbol::new("T"), r("1/4*(2-v-v^-1)")),
            (Symbol::new("y"), r(map)),
        ]);
        let pulled = pull_back(&reduced, &substitutions, &r(jacobian));
        let chart = pulled.canonicalize().unwrap();
        assert!(chart.variable_map().is_none());
        assert!(chart.spectator_map().is_empty());
        check_velocity_letters(&chart, moving);
        check_dlog(&pulled, &chart);
    }
}

#[test]
fn raw_velocity_splits_apparent_quadratic_before_the_threshold_cover() {
    let system = velocity_raw();
    let chart = system.canonicalize().unwrap();
    // T = −v²/(2v+1) splits y²+2Ty+T. Both apparent roots must
    // disappear before the quadratic flow cover; only 1−2T moves.
    assert_eq!(
        chart.spectator_map()[&Symbol::new("T")],
        r("-v^2*(2*v+1)^-1")
    );
    check_velocity_letters(&chart, ["-1-2*v", "-(1+2*v)^-1"]);
    check_velocity_gauge(&system, &chart);
}

#[test]
fn raw_velocity_removes_both_rational_apparent_poles() {
    // t = −1/2, i.e. T = −1/8; the apparent pair is −1/4 and 1/2.
    let system = velocity_raw()
        .substitute(&HashMap::from([(Symbol::new("T"), r("-1/8"))]))
        .unwrap();
    assert_eq!(
        system.singular_points().unwrap(),
        [r("-1"), r("-1/4"), r("1/2"), r("1"), r("5/4")]
    );
    let chart = system.canonicalize().unwrap();
    assert!(chart.spectator_map().is_empty());
    check_velocity_letters(&chart, ["-2", "-1/2"]);
    check_velocity_gauge(&system, &chart);
}

fn check_velocity_letters(chart: &CanonicalSystem, moving: [&str; 2]) {
    assert_eq!(chart.residues().len(), 5);
    for pole in ["0", "1", "-1", moving[0], moving[1]] {
        assert!(chart.residues().iter().any(|(p, _)| p == &r(pole)));
    }
}

#[test]
fn merged_threshold_carries_the_full_moser_gauge_through_ramification() {
    // Original moment basis at t=4. Its generic change of basis is singular
    // here, so substituting into the reduced connection would test a different system.
    let system = velocity_raw()
        .substitute(&HashMap::from([(Symbol::new("T"), r("1"))]))
        .unwrap();
    assert_eq!(system.singular_points().unwrap(), [r("-1"), r("1")]);
    let chart = system.canonicalize().unwrap();
    assert!(chart.spectator_map().is_empty());
    check_velocity_gauge(&system, &chart);
}

fn check_velocity_gauge(system: &DifferentialEquationSystem, chart: &CanonicalSystem) {
    assert_eq!(chart.variable_map(), Some(&r("-1/2*(x+x^-1)")));
    let mut substitutions: HashMap<_, _> = chart.spectator_map().clone().into_iter().collect();
    substitutions.insert(system.parameter(), r("-1/2*(x+x^-1)"));
    let pulled = pull_back(system, &substitutions, &r("-1/2*(1-x^-2)"));
    // Replay the public inverse gauge at a regular regulator value independently
    // of the production certificate over Q(x,e).
    let point = r("1/7");
    let fixed = HashMap::from([(system.epsilon(), point.clone())]);
    let at_point = |matrix: &[Vec<RationalFunction>]| {
        matrix
            .iter()
            .map(|row| row.iter().map(|f| f.substitute(&fixed).unwrap()).collect())
            .collect()
    };
    let specialized = DifferentialEquationSystem::from_matrix(
        pulled.parameter(),
        system.epsilon(),
        at_point(pulled.matrix()),
    )
    .unwrap();
    let transformed = specialized
        .gauge_transform(at_point(chart.gauge()))
        .unwrap();
    check_residues(&transformed, chart, &point);
}

#[test]
fn quadratic_spectators_scale_independently_without_capturing_inputs() {
    for size in [1, 2, 4] {
        let mut matrix = vec![vec![RationalFunction::zero(); size]; size];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = r(&format!("v*e*(y^2-t{i})^-1"));
        }
        let system =
            DifferentialEquationSystem::from_matrix(Symbol::new("y"), Symbol::new("e"), matrix)
                .unwrap();
        let chart = system.canonicalize().unwrap();
        assert_eq!(chart.spectator_symbols().unwrap().len(), size + 1);
        assert_eq!(chart.spectator_map().len(), size);
        assert_eq!(chart.residues().len(), 2 * size);
        let substitutions = chart.spectator_map().clone().into_iter().collect();
        check_dlog(&system.substitute(&substitutions).unwrap(), &chart);
    }
}

fn check_dlog(system: &DifferentialEquationSystem, chart: &CanonicalSystem) {
    let transformed = system.gauge_transform(chart.gauge().to_vec()).unwrap();
    assert!(transformed.is_epsilon_form().unwrap());
    check_residues(
        &transformed,
        chart,
        &RationalFunction::variable(system.epsilon()),
    );
}

fn check_residues(
    transformed: &DifferentialEquationSystem,
    chart: &CanonicalSystem,
    eps: &RationalFunction,
) {
    let points = transformed.singular_points().unwrap();
    assert_eq!(points.len(), chart.residues().len());
    for (point, residue) in chart.residues() {
        assert!(points.contains(point));
        let actual = transformed.residue_matrix(point).unwrap();
        for (a, b) in actual.iter().flatten().zip(residue.iter().flatten()) {
            assert_eq!(a, &b.mul(eps).unwrap());
        }
    }
}

fn pull_back(
    system: &DifferentialEquationSystem,
    substitutions: &HashMap<Symbol, RationalFunction>,
    jacobian: &RationalFunction,
) -> DifferentialEquationSystem {
    let rows = system
        .matrix()
        .iter()
        .map(|row| {
            row.iter()
                .map(|f| f.substitute(substitutions).unwrap().mul(jacobian).unwrap())
                .collect()
        })
        .collect();
    DifferentialEquationSystem::from_matrix(Symbol::new("x"), system.epsilon(), rows).unwrap()
}

fn r(input: &str) -> RationalFunction {
    RationalFunction::from_expr_algebraic(&symrs::parse_expr(input).unwrap()).unwrap()
}

// Four moment equations in the velocity y, with transfer T = t/4.
fn velocity_reduced() -> DifferentialEquationSystem {
    let mat = [
        [
            "-y*(y^2-1)^-1+2*e*(-y^2+(1-4*T)*y-2*T)*((y^2-1)*(y-1+2*T))^-1",
            "2*e*(2-3*T-y)*((y^2-1)*(y-1+2*T))^-1",
            "-2*e*T*(y+3*T-2)*((y^2-1)*(y-1+2*T))^-1",
            "2*e*(y^2-1)^-1",
        ],
        [
            "2*e*T*(y-1+2*T)^-1",
            "0",
            "2*e*T*(T-1)*((y+1)*(y-1+2*T))^-1",
            "0",
        ],
        [
            "2*e*(y-1+2*T)^-1",
            "2*e*(T-1)*(T*(y+1)*(y-1+2*T))^-1",
            "0",
            "0",
        ],
        [
            "-2*e*(y-1)*(y-1+2*T)^-1",
            "-2*e*(y-1+2*T)^-1",
            "-2*e*T*(y-1+2*T)^-1",
            "2*e*(y+T)*((y+1)*(y-1+2*T))^-1",
        ],
    ]
    .map(|row| row.map(r));
    DifferentialEquationSystem::from_matrix(
        Symbol::new("y"),
        Symbol::new("e"),
        mat.map(Vec::from).to_vec(),
    )
    .unwrap()
}

// Undo the moment gauge U=G K before specializing T; rows 3 and 4 follow
// successively from the two total derivatives of b^n F W for n=1,2.
fn velocity_raw() -> DifferentialEquationSystem {
    let third = [
        "-2*e*T*(y^2-1)",
        "(1-4*e)*T*(1+y)",
        "-2*e*T^2*(y+1)",
        "2*e*T*(T+y)",
    ]
    .map(|s| r(s).div(&r("(2*e-1)*(T-1)")).unwrap());
    let fourth = [
        "0",
        "(1-2*e)*T*(y^2-1)+2*e*T*y*(T+y)",
        "-2*e*T^2*(T+y)",
        "2*e*T^2*(2*T+y-1)",
    ]
    .into_iter()
    .zip(&third)
    .map(|(s, c)| {
        r(s).add(&r("(3-4*e)*T*(1+y)+2*e*T*(T+y)").mul(c).unwrap())
            .unwrap()
            .div(&r("(2*e-2)*(T-1)"))
            .unwrap()
    })
    .collect();
    let gauge = Matrix::from_rows(vec![
        vec![r("1"), r("0"), r("0"), r("0")],
        vec![r("0"), r("1"), r("0"), r("0")],
        third.to_vec(),
        fourth,
    ])
    .unwrap();
    velocity_reduced()
        .gauge_transform(rows(&gauge.inverse().unwrap()))
        .unwrap()
}
