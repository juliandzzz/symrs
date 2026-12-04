use super::*;

#[test]
fn wu_certifies_perpendicular_bisector_and_altitude_concurrency() {
    let eq_distance = p(sub(
        pow(sub(v("x"), v("a")), 2),
        pow(add([v("x"), v("a")]), 2),
    ));
    let result = wu_prove_theorem(&[eq_distance], &p(v("x")), &order(&["a", "x"])).unwrap();
    let WuProofResult::Proved {
        non_degeneracy_conditions,
        ..
    } = result
    else {
        panic!("expected a perpendicular bisector proof")
    };
    assert_eq!(non_degeneracy_conditions, [p(v("a"))]);
    let from_c = p(sub(v("x"), v("c")));
    let from_b = p(add([
        mul([sub(v("x"), v("b")), v("c")]),
        mul([v("y"), v("d")]),
    ]));
    let from_a = p(add([
        mul([v("x"), sub(v("c"), v("b"))]),
        mul([v("y"), v("d")]),
    ]));
    asserted_proved(&[from_c, from_b], &from_a, &["b", "c", "d", "x", "y"]);
}

#[test]
fn wu_proves_pappus_for_two_parallel_lines() {
    let intersection = |a, b, x, y| p(sub(sub(v(x), v(a)), mul([sub(v(b), v(a)), v(y)])));
    let hypotheses = [
        intersection("a0", "b1", "x0", "y0"),
        intersection("a1", "b0", "x0", "y0"),
        intersection("a0", "b2", "x1", "y1"),
        intersection("a2", "b0", "x1", "y1"),
        intersection("a1", "b2", "x2", "y2"),
        intersection("a2", "b1", "x2", "y2"),
    ];
    let collinear = p(sub(
        mul([sub(v("x1"), v("x0")), sub(v("y2"), v("y0"))]),
        mul([sub(v("x2"), v("x0")), sub(v("y1"), v("y0"))]),
    ));
    asserted_proved(
        &hypotheses,
        &collinear,
        &[
            "a0", "a1", "a2", "b0", "b1", "b2", "y0", "x0", "y1", "x1", "y2", "x2",
        ],
    );
}

#[test]
fn wu_distinguishes_disproof_from_failure_to_pseudo_reduce() {
    let x = p(v("x"));
    let y = p(v("y"));
    let result = wu_prove_theorem(&[x], &y, &order(&["x", "y"])).unwrap();
    let WuProofResult::Disproved { counterexample } = result else {
        panic!("expected a certified real counterexample")
    };
    assert!(counterexample[0].1.is_zero());
    assert!(!counterexample[1].1.is_zero());
    let hypothesis = p(add([pow(v("x"), 2), pow(v("y"), 2)]));
    assert!(matches!(
        wu_prove_theorem(&[hypothesis], &y, &order(&["x", "y"])).unwrap(),
        WuProofResult::Undetermined
    ));
}

#[test]
fn cad_resultant_projection_captures_cross_curve_tangency_and_open_lens() {
    let parabola = add([v("y"), mul([int(-1), pow(v("x"), 2)])]);
    let tangent = add([v("y"), mul([int(-2), v("x")]), int(1)]);
    let tangency = exists(
        "x",
        exists(
            "y",
            RealFormula::And(vec![
                atom(parabola.clone(), RelationOp::Eq),
                atom(tangent, RelationOp::Eq),
            ]),
        ),
    );
    let decision = decide_real_sentence(&tangency, CadLimits::default()).unwrap();
    assert!(decision.is_true());

    let secant = add([mul([int(4), v("y")]), mul([int(-8), v("x")]), int(3)]);
    let lens = exists(
        "x",
        exists(
            "y",
            RealFormula::And(vec![
                atom(parabola, RelationOp::Gt),
                atom(secant, RelationOp::Lt),
            ]),
        ),
    );
    assert!(
        decide_real_sentence(&lens, CadLimits::default())
            .unwrap()
            .is_true()
    );
}

#[test]
fn cad_projection_counts_on_three_variable_examples() {
    let x = v("x");
    let y = v("y");
    let z = v("z");
    let cases = [
        (
            sub(pow(x.clone(), 2), mul([pow(y.clone(), 2), z.clone()])),
            [1, 1, 1],
            [3, 9, 23],
            1,
        ),
        (
            sub(
                mul([z.clone(), add([pow(x.clone(), 2), pow(y.clone(), 2)])]),
                pow(x.clone(), 3),
            ),
            [1, 1, 1],
            [3, 5, 15],
            1,
        ),
        (
            add([
                pow(x.clone(), 2),
                pow(y.clone(), 2),
                pow(z.clone(), 2),
                int(-1),
            ]),
            [1, 1, 1],
            [5, 13, 25],
            0,
        ),
        (
            add([
                pow(y.clone(), 2),
                pow(sub(z.clone(), x.clone()), 2),
                int(-1),
            ]),
            [2, 2, 1],
            [7, 47, 151],
            0,
        ),
        (
            add([
                pow(z.clone(), 2),
                mul([y.clone(), z.clone()]),
                pow(x.clone(), 2),
                int(1),
            ]),
            [1, 1, 1],
            [1, 5, 17],
            0,
        ),
        (
            add([pow(z.clone(), 3), mul([y, z]), x]),
            [1, 1, 1],
            [3, 9, 43],
            0,
        ),
    ];
    for (expression, expected_basis, expected_cells, expected_nullifications) in cases {
        let polynomial = p(expression);
        let variables = order(&["x", "y", "z"]);
        let limits = CadLimits::default();
        let (tree, stats) = super::super::cad::cylindrical_algebraic_decomposition_with_stats(
            &[polynomial],
            &variables,
            limits,
        )
        .unwrap();
        let counts: Vec<_> = (1..=3).map(|d| tree.cells_at(d).count()).collect();
        assert_eq!(stats.polynomials_per_level, expected_basis);
        assert_eq!(counts, expected_cells);
        assert_eq!(stats.cells, expected_cells.into_iter().sum::<usize>());
        assert_eq!(stats.nullifications, expected_nullifications);
    }
}

#[test]
fn cad_lazard_valuation_uses_the_selected_dependent_algebraic_sections() {
    let x = v("x");
    let y = v("y");
    let z = v("z");
    let base = sub(pow(x.clone(), 2), int(2));
    let diagonal = sub(y, x);
    let fiber = add([mul([diagonal.clone(), sub(z, int(1))]), base.clone()]);
    let inputs = [p(base), p(diagonal), p(fiber)];
    let (tree, stats) = super::super::cad::cylindrical_algebraic_decomposition_with_stats(
        &inputs,
        &order(&["x", "y", "z"]),
        CadLimits::default(),
    )
    .unwrap();
    assert_eq!(stats.nullifications, 2);
    for lower in tree
        .cells_at(2)
        .filter(|c| c.sign_table()[..2] == [Some(Ordering::Equal); 2])
    {
        assert_eq!(lower.children().len(), 3);
        let [_, section, _] = lower.children() else {
            unreachable!()
        };
        let one = RealAlgebraic::from_rational(q(1)).unwrap();
        assert!(section.sample()[2].1.equals(&one).unwrap());
        assert!(
            lower
                .children()
                .iter()
                .all(|c| c.sign_table()[2] == Some(Ordering::Equal))
        );
    }
}

#[test]
fn cad_description_signs_separate_a_nullified_stack() {
    let input = p(sub(pow(v("x"), 2), mul([pow(v("y"), 2), v("z")])));
    let tree = super::super::cad::decompose(
        &[input],
        &order(&["x", "y", "z"]),
        3,
        &mut super::super::limits::Work::new(CadLimits::default()),
    )
    .unwrap();
    let origin = tree
        .cells_at(2)
        .find(|c| c.sample().iter().all(|(_, v)| v.is_zero()))
        .unwrap();
    let z = p(v("z"));
    let signature: Vec<_> = origin
        .children()
        .iter()
        .map(|cell| {
            assert_eq!(cell.sign_table(), [Some(Ordering::Equal)]);
            tree.signature(cell)
                .find(|(poly, _)| **poly == z)
                .unwrap()
                .1
        })
        .collect();
    assert_eq!(
        signature,
        [Ordering::Less, Ordering::Equal, Ordering::Greater]
    );
}

#[test]
fn cad_lazard_basis_preserves_contents_and_shared_factors() {
    let x = v("x");
    let y = v("y");
    let common = sub(y.clone(), x.clone());
    let below = add([y.clone(), int(1)]);
    let above = sub(y, int(1));
    let inputs = [
        p(mul([pow(common.clone(), 2), pow(below, 3)])),
        p(mul([common.clone(), above])),
        p(mul([pow(x, 2), common])),
    ];
    let (tree, stats) = super::super::cad::cylindrical_algebraic_decomposition_with_stats(
        &inputs,
        &order(&["x", "y"]),
        CadLimits::default(),
    )
    .unwrap();
    assert_eq!(stats.polynomials_per_level, [3, 3]);
    let lower = tree
        .cells_at(1)
        .find(|c| c.sample()[0].1.is_zero())
        .unwrap();
    assert_eq!(
        lower
            .children()
            .iter()
            .map(|c| c.sign_table().to_vec())
            .collect::<Vec<_>>(),
        [
            vec![
                Some(Ordering::Less),
                Some(Ordering::Greater),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Equal),
                Some(Ordering::Greater),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Greater),
                Some(Ordering::Greater),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Equal),
                Some(Ordering::Equal),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Greater),
                Some(Ordering::Less),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Greater),
                Some(Ordering::Equal),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Greater),
                Some(Ordering::Greater),
                Some(Ordering::Equal)
            ],
        ]
    );
}

#[test]
fn cad_parallel_projection_keeps_exact_output_order() {
    let inputs: Vec<_> = (0..5)
        .map(|slope| p(sub(v("y"), mul([int(slope), v("x")]))))
        .collect();
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let result = super::super::cad::cylindrical_algebraic_decomposition_with_stats(
                &inputs,
                &order(&["x", "y"]),
                CadLimits::default(),
            )
            .unwrap();
            format!("{result:?}")
        })
    };
    assert_eq!(run(1), run(4));
}
