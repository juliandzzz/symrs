use super::*;
use num_bigint::BigInt;

const LIMITS: LogicLimits = LogicLimits {
    max_steps: 20_000,
    max_nodes: 1_000,
    max_depth: 32,
};

#[test]
fn evaluates_epsilon_and_ordered_products_exactly() {
    let automaton = WeightedAutomaton::new(
        vec![q(1, 2), z(0)],
        BTreeMap::from([
            ('a', vec![vec![z(0), q(2, 3)], vec![z(0), z(0)]]),
            ('b', vec![vec![z(0), z(0)], vec![q(-9, 5), z(0)]]),
        ]),
        vec![q(1, 3), z(0)],
        &LIMITS,
    )
    .unwrap();
    assert_eq!(automaton.word_weight(&[], &LIMITS).unwrap(), q(1, 6));
    assert_eq!(
        automaton.word_weight(&['a', 'b'], &LIMITS).unwrap(),
        q(-1, 5)
    );
    assert_eq!(automaton.word_weight(&['b', 'a'], &LIMITS).unwrap(), z(0));
    assert_eq!(
        automaton.word_weight(&['a', 'β', 'b'], &LIMITS).unwrap(),
        z(0)
    );
}

#[test]
fn rejects_non_square_transitions_and_vector_mismatch() {
    for (transitions, final_weights) in [
        (BTreeMap::new(), vec![]),
        (BTreeMap::from([('a', vec![])]), vec![z(1)]),
        (BTreeMap::from([('a', vec![vec![]])]), vec![z(1)]),
    ] {
        assert!(matches!(
            WeightedAutomaton::new(vec![z(1)], transitions, final_weights, &LIMITS),
            Err(LogicError::InvalidInput(_)),
        ));
    }
}

#[test]
fn rejects_zero_denominator_and_reduces_uncanonical_coefficients() {
    assert!(matches!(
        WeightedAutomaton::new(
            vec![z(1)],
            BTreeMap::from([('a', vec![vec![BigRational::new_raw(1.into(), 0.into())]])]),
            vec![z(1)],
            &LIMITS,
        ),
        Err(LogicError::InvalidInput(_)),
    ));
    let automaton = WeightedAutomaton::new(
        vec![BigRational::new_raw(6.into(), (-8).into())],
        BTreeMap::new(),
        vec![z(1)],
        &LIMITS,
    )
    .unwrap();
    assert_eq!(automaton.initial()[0].numer(), &BigInt::from(-3));
    assert_eq!(automaton.initial()[0].denom(), &BigInt::from(4));
    assert_eq!(automaton.word_weight(&[], &LIMITS).unwrap(), q(-3, 4));
}

#[test]
fn minimization_discards_unreachable_and_unobservable_directions() {
    let automaton = WeightedAutomaton::new(
        vec![z(1), z(0), z(0), z(0)],
        BTreeMap::from([
            (
                'a',
                matrix([[0, 2, 1, 0], [3, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]]),
            ),
            (
                'b',
                matrix([[1, 0, 0, 0], [1, 1, 2, 0], [0, 0, 2, 0], [0, 0, 0, 3]]),
            ),
        ]),
        vec![z(1), z(0), z(0), z(1)],
        &LIMITS,
    )
    .unwrap();
    let minimal = automaton.minimize(&LIMITS).unwrap();
    let weight = |w: &[char]| automaton.word_weight(w, &LIMITS).unwrap();
    // The ε,a by ε,a Hankel minor certifies rank at least two.
    assert_eq!(
        weight(&[]) * weight(&['a', 'a']) - weight(&['a']).pow(2),
        z(6)
    );
    assert_eq!(minimal.dimension(), 2);
    assert!(automaton.equivalent(&minimal, &LIMITS).unwrap());
    assert_eq!(minimal.minimize(&LIMITS).unwrap().dimension(), 2);
    for word in words(&['a', 'b'], 5) {
        assert_eq!(
            minimal.word_weight(&word, &LIMITS).unwrap(),
            weight(&word),
            "{word:?}"
        );
    }
}

#[test]
fn minimizes_the_zero_series_to_dimension_zero_and_keeps_alphabet() {
    let hidden = WeightedAutomaton::new(
        vec![z(1), z(0)],
        BTreeMap::from([('x', matrix([[2, 0], [0, 3]]))]),
        vec![z(0), z(1)],
        &LIMITS,
    )
    .unwrap();
    let minimal = hidden.minimize(&LIMITS).unwrap();
    assert_eq!(minimal.dimension(), 0);
    assert_eq!(minimal.alphabet().collect::<Vec<_>>(), vec!['x']);
    assert!(minimal.transition('x').unwrap().is_empty());
    assert!(hidden.equivalent(&zero(), &LIMITS).unwrap());
    assert!(minimal.equivalent(&zero(), &LIMITS).unwrap());
}

#[test]
fn empty_alphabet_and_epsilon_witness_are_handled() {
    let weighted_epsilon = singleton(&[], q(-5, 17));
    assert_eq!(weighted_epsilon.minimize(&LIMITS).unwrap().dimension(), 1);
    assert_eq!(
        weighted_epsilon
            .distinguishing_word(&zero(), &LIMITS)
            .unwrap(),
        Some(vec![])
    );
    assert_eq!(weighted_epsilon.word_weight(&['x'], &LIMITS).unwrap(), z(0));
}

#[test]
fn distinguishes_on_the_union_of_alphabets_in_shortlex_order() {
    let left = singleton(&['β', 'a'], q(2, 7));
    let right = singleton(&['a', 'β'], q(2, 7));
    assert_eq!(
        left.distinguishing_word(&right, &LIMITS).unwrap(),
        Some(vec!['a', 'β'])
    );
    let disjoint = singleton(&['c'], z(-1));
    assert_eq!(
        left.distinguishing_word(&disjoint, &LIMITS).unwrap(),
        Some(vec!['c'])
    );
    assert!(!left.equivalent(&right, &LIMITS).unwrap());
}

#[test]
fn finds_a_late_witness_with_weight_below_binary64_range() {
    let word = ['z', 'a', 'z', 'b', 'a', 'b'];
    let tiny = BigRational::new(1.into(), BigInt::from(1) << 1100usize);
    let automaton = singleton(&word, tiny.clone());
    assert_eq!(automaton.word_weight(&word, &LIMITS).unwrap(), tiny);
    assert_eq!(
        automaton.distinguishing_word(&zero(), &LIMITS).unwrap(),
        Some(word.to_vec())
    );
    // Prefixes and complementary suffixes of the singleton exhibit a full-rank
    // diagonal Hankel submatrix of order word.len() + 1.
    assert_eq!(automaton.minimize(&LIMITS).unwrap().dimension(), 7);
}

#[test]
fn limits_refuse_to_equate_or_minimize_an_unfinished_search() {
    let automaton = singleton(&['a', 'b', 'a'], z(1));
    let depth = LogicLimits {
        max_depth: 3,
        ..LIMITS
    };
    assert!(matches!(
        automaton.equivalent(&zero(), &depth),
        Err(LogicError::LimitExceeded(_))
    ));
    assert!(matches!(
        automaton.minimize(&depth),
        Err(LogicError::LimitExceeded(_))
    ));
    assert!(matches!(
        automaton.word_weight(&['a', 'b', 'a'], &depth),
        Err(LogicError::LimitExceeded(_))
    ));
    let steps = LogicLimits {
        max_steps: 0,
        ..LIMITS
    };
    assert!(matches!(
        automaton.distinguishing_word(&zero(), &steps),
        Err(LogicError::LimitExceeded(_))
    ));
    let nodes = LogicLimits {
        max_nodes: 5,
        ..LIMITS
    };
    assert!(matches!(
        automaton.equivalent(&zero(), &nodes),
        Err(LogicError::LimitExceeded(_))
    ));
    assert!(matches!(
        automaton.minimize(&nodes),
        Err(LogicError::LimitExceeded(_))
    ));
    assert!(matches!(
        WeightedAutomaton::new(
            vec![z(1)],
            BTreeMap::from([('a', matrix([[1]]))]),
            vec![z(1)],
            &LogicLimits {
                max_nodes: 4,
                ..LIMITS
            }
        ),
        Err(LogicError::LimitExceeded(_)),
    ));
}

#[test]
fn iterative_word_evaluation_honors_a_depth_limit_above_128() {
    let automaton = WeightedAutomaton::new(
        vec![z(1)],
        BTreeMap::from([('a', matrix([[2]]))]),
        vec![z(1)],
        &LIMITS,
    )
    .unwrap();
    let word = ['a'; 130];
    let limits = LogicLimits {
        max_depth: word.len() + 1,
        ..LIMITS
    };
    assert_eq!(
        automaton.word_weight(&word, &limits).unwrap(),
        z(2).pow(130)
    );
    assert!(matches!(
        automaton.word_weight(&word, &LIMITS),
        Err(LogicError::LimitExceeded(_))
    ));
}

#[test]
fn span_witness_agrees_with_exhaustive_shortlex_on_small_automata() {
    for seed in 0..24 {
        let left = generated(seed, 2 + seed as usize % 2);
        let right = generated(97 + seed, 2 + (seed as usize + 1) % 2);
        let bound = left.dimension() + right.dimension() - 1;
        let shortest = words(&['a', 'b'], bound).into_iter().find(|word| {
            left.word_weight(word, &LIMITS).unwrap() != right.word_weight(word, &LIMITS).unwrap()
        });
        assert_eq!(
            left.distinguishing_word(&right, &LIMITS).unwrap(),
            shortest,
            "seed {seed}"
        );
        let min = left.minimize(&LIMITS).unwrap();
        assert!(left.equivalent(&min, &LIMITS).unwrap(), "seed {seed}");
        for word in words(&['a', 'b'], left.dimension() + min.dimension() - 1) {
            assert_eq!(
                left.word_weight(&word, &LIMITS).unwrap(),
                min.word_weight(&word, &LIMITS).unwrap(),
                "seed {seed}, word {word:?}"
            );
        }
    }
}

fn singleton(word: &[char], weight: BigRational) -> WeightedAutomaton {
    let dim = word.len() + 1;
    let mut transitions = BTreeMap::new();
    for (i, &symbol) in word.iter().enumerate() {
        let matrix = transitions
            .entry(symbol)
            .or_insert_with(|| vec![vec![z(0); dim]; dim]);
        matrix[i][i + 1] = z(1);
    }
    let mut initial = vec![z(0); dim];
    initial[0] = z(1);
    let mut final_weights = vec![z(0); dim];
    final_weights[dim - 1] = weight;
    WeightedAutomaton::new(initial, transitions, final_weights, &LIMITS).unwrap()
}

fn zero() -> WeightedAutomaton {
    WeightedAutomaton::new(Vec::new(), BTreeMap::new(), Vec::new(), &LIMITS).unwrap()
}

fn matrix<const N: usize>(rows: [[i64; N]; N]) -> Matrix {
    rows.into_iter()
        .map(|row| row.into_iter().map(z).collect())
        .collect()
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn z(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn words(alphabet: &[char], max_length: usize) -> Vec<Vec<char>> {
    let mut all = vec![vec![]];
    let mut first = 0;
    for _ in 0..max_length {
        let end = all.len();
        for i in first..end {
            for &symbol in alphabet {
                let mut next = all[i].clone();
                next.push(symbol);
                all.push(next);
            }
        }
        first = end;
    }
    all
}

fn generated(mut state: u32, n: usize) -> WeightedAutomaton {
    let mut vector = || {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                q(
                    i64::from((state >> 16) % 7) - 3,
                    i64::from((state >> 24) % 5) + 1,
                )
            })
            .collect::<Vector>()
    };
    // Start and finish on different coordinates so every pair agrees on ε.
    let mut initial = vec![z(0); n];
    initial[n - 1] = z(1);
    let mut final_weights = vec![z(0); n];
    final_weights[0] = z(-1);
    let transitions = ['a', 'b']
        .into_iter()
        .map(|symbol| (symbol, (0..n).map(|_| vector()).collect()))
        .collect();
    WeightedAutomaton::new(initial, transitions, final_weights, &LIMITS).unwrap()
}
