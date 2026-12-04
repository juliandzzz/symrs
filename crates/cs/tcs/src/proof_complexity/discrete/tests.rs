use symrs::math::logic::BoolExpr;

use super::*;
use CuttingPlanesStep::{Axiom as LinearAxiom, Combine};
use ResolutionStep::{Axiom as ClauseAxiom, Resolve};

#[test]
fn resolution_refutes_the_four_sign_patterns() {
    let axioms = [
        vec![2, 1, 1],
        vec![1, -2],
        vec![-1, 2],
        vec![-1, -2],
        vec![1, 2, 3],
    ];
    let proof = [
        ClauseAxiom(0),
        ClauseAxiom(1),
        Resolve {
            left: 0,
            right: 1,
            pivot: 2,
        }, // x
        ClauseAxiom(2),
        ClauseAxiom(3),
        Resolve {
            left: 3,
            right: 4,
            pivot: 2,
        }, // ¬x
        Resolve {
            left: 5,
            right: 2,
            pivot: -1,
        },
    ];
    assert_eq!(
        verify_resolution_refutation(3, &axioms, &proof, &TcsLimits::default()),
        Ok(ResolutionStats { size: 7, width: 2 }),
    );
}

#[test]
fn resolution_accepts_symrs_tseitin_axioms_without_translation() {
    let cnf = BoolExpr::False.to_tseitin_cnf();
    assert_eq!(cnf.clauses(), &[vec![1], vec![-1]]);
    let proof = [
        ClauseAxiom(0),
        ClauseAxiom(1),
        Resolve {
            left: 0,
            right: 1,
            pivot: 1,
        },
    ];
    assert_eq!(
        verify_resolution_refutation(
            cnf.variable_count(),
            cnf.clauses(),
            &proof,
            &TcsLimits::default()
        ),
        Ok(ResolutionStats { size: 3, width: 1 }),
    );
}

#[test]
fn resolution_width_includes_derived_lines_and_preserves_unselected_literals() {
    let axioms = [
        vec![-1, 1, 2],
        vec![-1, 4, 5],
        vec![1],
        vec![-2],
        vec![-4],
        vec![-5],
    ];
    let proof = [
        ClauseAxiom(0),
        ClauseAxiom(1),
        Resolve {
            left: 0,
            right: 1,
            pivot: 1,
        }, // ¬x₁ ∨ x₂ ∨ x₄ ∨ x₅
        ClauseAxiom(2),
        Resolve {
            left: 2,
            right: 3,
            pivot: -1,
        },
        ClauseAxiom(3),
        Resolve {
            left: 4,
            right: 5,
            pivot: 2,
        },
        ClauseAxiom(4),
        Resolve {
            left: 6,
            right: 7,
            pivot: 4,
        },
        ClauseAxiom(5),
        Resolve {
            left: 8,
            right: 9,
            pivot: 5,
        },
    ];
    assert_eq!(
        verify_resolution_refutation(5, &axioms, &proof, &TcsLimits::default()),
        Ok(ResolutionStats { size: 11, width: 4 }),
    );
}

#[test]
fn resolution_rejects_invalid_axioms_pivots_and_references() {
    let limits = TcsLimits::default();
    for literal in [0, 3, -3, isize::MIN] {
        assert!(matches!(
            verify_resolution_refutation(2, &[vec![], vec![literal]], &[ClauseAxiom(0)], &limits),
            Err(TcsError::InvalidInput(_)),
        ));
    }
    let axioms = [vec![1], vec![-1]];
    for invalid in [
        ClauseAxiom(2),
        Resolve {
            left: 0,
            right: 2,
            pivot: 1,
        },
        Resolve {
            left: 2,
            right: 1,
            pivot: 1,
        },
        Resolve {
            left: 0,
            right: 0,
            pivot: 1,
        },
        Resolve {
            left: 0,
            right: 1,
            pivot: -1,
        },
        Resolve {
            left: 0,
            right: 1,
            pivot: 2,
        },
        Resolve {
            left: 0,
            right: 1,
            pivot: 0,
        },
        Resolve {
            left: 0,
            right: 1,
            pivot: isize::MIN,
        },
    ] {
        let proof = [ClauseAxiom(0), ClauseAxiom(1), invalid];
        assert!(
            matches!(
                verify_resolution_refutation(2, &axioms, &proof, &limits),
                Err(TcsError::InvalidInput(_))
            ),
            "{invalid:?}"
        );
    }
}

#[test]
fn resolution_rejects_removing_another_complementary_pair() {
    // x=true and y=false satisfy both axioms. The resolvent on x is y ∨ ¬y,
    // not the empty clause, even though the parents have two opposite pairs.
    let axioms = [vec![1, 2], vec![-1, -2]];
    let proof = [
        ClauseAxiom(0),
        ClauseAxiom(1),
        Resolve {
            left: 0,
            right: 1,
            pivot: 1,
        },
    ];
    assert!(matches!(
        verify_resolution_refutation(2, &axioms, &proof, &TcsLimits::default()),
        Err(TcsError::InvalidInput(_)),
    ));
}

#[test]
fn resolution_requires_the_empty_clause_at_the_end() {
    let limits = TcsLimits::default();
    let axioms = [vec![], vec![1]];
    assert_eq!(
        verify_resolution_refutation(1, &axioms, &[ClauseAxiom(0)], &limits),
        Ok(ResolutionStats { size: 1, width: 0 }),
    );
    for proof in [&[][..], &[ClauseAxiom(0), ClauseAxiom(1)][..]] {
        assert!(matches!(
            verify_resolution_refutation(1, &axioms, proof, &limits),
            Err(TcsError::InvalidInput(_))
        ));
    }
}

#[test]
fn resolution_budgets_include_derived_clauses() {
    let axioms = [vec![1, 2], vec![-1], vec![-2]];
    let proof = [
        ClauseAxiom(0),
        ClauseAxiom(1),
        Resolve {
            left: 0,
            right: 1,
            pivot: 1,
        },
        ClauseAxiom(2),
        Resolve {
            left: 2,
            right: 3,
            pivot: 2,
        },
    ];
    for (limits, resource) in [
        (
            TcsLimits {
                max_states: 7,
                ..TcsLimits::default()
            },
            "states",
        ),
        (
            TcsLimits {
                max_matrix_entries: 4,
                ..TcsLimits::default()
            },
            "matrix entries",
        ),
        (
            TcsLimits {
                max_work: 26,
                ..TcsLimits::default()
            },
            "operations",
        ),
    ] {
        assert_eq!(
            verify_resolution_refutation(2, &axioms, &proof, &limits),
            Err(TcsError::LimitExceeded(resource))
        );
    }
}

#[test]
fn cutting_planes_rounds_signed_bounds_and_counts_division_depth() {
    // The real solution x=1/4 is excluded by two cuts giving x >= 1 and
    // one giving -x >= 0. The final combination is 0 >= 3, of rank 2.
    let axioms = [inequality(&[4], 1), inequality(&[-4], -1)];
    let proof = [
        LinearAxiom(0),
        division(0, 2),
        division(1, 2),
        LinearAxiom(1),
        division(3, 4),
        combination(&[(2, 2), (4, 3), (2, 1)]),
    ];
    assert_eq!(
        verify_cutting_planes_refutation(1, &axioms, &proof, &TcsLimits::default()),
        Ok(CuttingPlanesStats { size: 6, rank: 2 }),
    );
}

#[test]
fn cutting_planes_accepts_large_integers_and_bounds_their_work() {
    let large = BigInt::from(1) << 256usize;
    let axioms = [
        CuttingPlanesInequality {
            coefficients: vec![large.clone()],
            rhs: 1.into(),
        },
        CuttingPlanesInequality {
            coefficients: vec![-&large],
            rhs: (-1).into(),
        },
    ];
    let proof = [
        LinearAxiom(0),
        CuttingPlanesStep::Divide {
            line: 0,
            divisor: large.clone(),
        },
        LinearAxiom(1),
        CuttingPlanesStep::Divide {
            line: 2,
            divisor: large.clone(),
        },
        Combine {
            terms: vec![(1, large.clone()), (3, large)],
        },
    ];
    assert_eq!(
        verify_cutting_planes_refutation(1, &axioms, &proof, &TcsLimits::default()),
        Ok(CuttingPlanesStats { size: 5, rank: 1 }),
    );
    let limits = TcsLimits {
        max_work: 50,
        ..TcsLimits::default()
    };
    assert_eq!(
        verify_cutting_planes_refutation(1, &axioms, &proof, &limits),
        Err(TcsError::LimitExceeded("operations"))
    );
}

#[test]
fn cutting_planes_rejects_steps_that_could_refute_satisfiable_inputs() {
    let limits = TcsLimits::default();
    // 0 >= -1 is always true, but multiplying by -1 without reversing >=
    // would produce the counterfeit contradiction 0 >= 1.
    assert!(matches!(
        verify_cutting_planes_refutation(
            0,
            &[inequality(&[], -1)],
            &[LinearAxiom(0), combination(&[(0, -1)])],
            &limits
        ),
        Err(TcsError::InvalidInput(_)),
    ));
    // x=1 satisfies x >= 1. Truncating the coefficient after dividing by 2
    // would turn this axiom into the same counterfeit contradiction.
    assert!(matches!(
        verify_cutting_planes_refutation(
            1,
            &[inequality(&[1], 1)],
            &[LinearAxiom(0), division(0, 2)],
            &limits
        ),
        Err(TcsError::InvalidInput(_)),
    ));
    // x=1 satisfies both; ceiling must not increment the exact quotient.
    let axioms = [inequality(&[2], 2), inequality(&[-1], -1)];
    let proof = [
        LinearAxiom(0),
        division(0, 2),
        LinearAxiom(1),
        combination(&[(1, 1), (2, 1)]),
    ];
    assert!(matches!(
        verify_cutting_planes_refutation(1, &axioms, &proof, &limits),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn cutting_planes_requires_cancellation_in_every_coordinate() {
    // The first two inequalities allow (x, y) = (-2, 1) and sum to y >= 1.
    // Only the third axiom (-y >= 0) lets the proof finish as 0 >= 1.
    let axioms = [
        inequality(&[1, 2], 0),
        inequality(&[-1, -1], 1),
        inequality(&[0, -1], 0),
    ];
    let proof = [
        LinearAxiom(0),
        LinearAxiom(1),
        combination(&[(0, 1), (1, 1)]),
        LinearAxiom(2),
        combination(&[(2, 1), (3, 1)]),
    ];
    let limits = TcsLimits::default();
    assert!(matches!(
        verify_cutting_planes_refutation(2, &axioms[..2], &proof[..3], &limits),
        Err(TcsError::InvalidInput(_))
    ));
    assert_eq!(
        verify_cutting_planes_refutation(2, &axioms, &proof, &limits),
        Ok(CuttingPlanesStats { size: 5, rank: 0 }),
    );
}

#[test]
fn cutting_planes_rejects_invalid_indices_divisors_and_axiom_shape() {
    let limits = TcsLimits::default();
    let axioms = [inequality(&[0], 1)];
    for invalid in [
        LinearAxiom(1),
        division(1, 2),
        division(0, 0),
        division(0, -2),
        combination(&[(1, 0)]),
    ] {
        let proof = [LinearAxiom(0), invalid.clone(), LinearAxiom(0)];
        assert!(
            matches!(
                verify_cutting_planes_refutation(1, &axioms, &proof, &limits),
                Err(TcsError::InvalidInput(_))
            ),
            "{invalid:?}"
        );
    }
    let malformed = [inequality(&[0], 1), inequality(&[], 1)];
    assert!(matches!(
        verify_cutting_planes_refutation(1, &malformed, &[LinearAxiom(0)], &limits),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        verify_cutting_planes_refutation(1, &axioms, &[], &limits),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        verify_cutting_planes_refutation(1, &axioms, &[LinearAxiom(0), combination(&[])], &limits),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn cutting_planes_counts_only_effective_premises_for_rank() {
    let axioms = [inequality(&[0, 0], 2), inequality(&[2, -2], 2)];
    let proof = [
        LinearAxiom(1),
        division(0, 2),
        LinearAxiom(0),
        combination(&[(1, 0), (2, 2)]),
    ];
    assert_eq!(
        verify_cutting_planes_refutation(2, &axioms, &proof, &TcsLimits::default()),
        Ok(CuttingPlanesStats { size: 4, rank: 0 }),
    );
    assert_eq!(
        verify_cutting_planes_refutation(
            2,
            &axioms,
            &[LinearAxiom(0), division(0, 2)],
            &TcsLimits::default()
        ),
        Ok(CuttingPlanesStats { size: 2, rank: 1 }),
    );
}

#[test]
fn cutting_planes_budgets_dense_rows_and_terminal_scans() {
    let axioms = [inequality(&[0, 0, 0], 1)];
    let proof = [LinearAxiom(0)];
    let entries = TcsLimits {
        max_matrix_entries: 7,
        ..TcsLimits::default()
    };
    let work = TcsLimits {
        max_work: 4,
        ..TcsLimits::default()
    };
    assert_eq!(
        verify_cutting_planes_refutation(3, &axioms, &proof, &entries),
        Err(TcsError::LimitExceeded("matrix entries"))
    );
    assert_eq!(
        verify_cutting_planes_refutation(3, &axioms, &proof, &work),
        Err(TcsError::LimitExceeded("operations"))
    );
    assert!(matches!(
        verify_cutting_planes_refutation(usize::MAX, &axioms, &proof, &TcsLimits::default()),
        Err(TcsError::LimitExceeded(_)),
    ));
}

fn inequality(coefficients: &[i64], rhs: i64) -> CuttingPlanesInequality {
    CuttingPlanesInequality {
        coefficients: coefficients.iter().copied().map(BigInt::from).collect(),
        rhs: rhs.into(),
    }
}

fn division(line: usize, divisor: i64) -> CuttingPlanesStep {
    CuttingPlanesStep::Divide {
        line,
        divisor: divisor.into(),
    }
}

fn combination(terms: &[(usize, i64)]) -> CuttingPlanesStep {
    Combine {
        terms: terms
            .iter()
            .map(|&(line, weight)| (line, weight.into()))
            .collect(),
    }
}
