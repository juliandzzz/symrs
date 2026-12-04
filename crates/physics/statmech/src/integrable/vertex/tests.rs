use std::collections::HashMap;

use super::*;

const MODELS: [VertexModel; 2] = [VertexModel::Xxx, VertexModel::Xxz];

#[test]
fn yang_baxter_is_a_symbolic_three_site_identity() {
    for model in MODELS {
        assert!(model.verify_yang_baxter().unwrap(), "{model:?}");
    }
}

#[test]
fn finite_transfers_commute_at_independent_formal_parameters() {
    for model in MODELS {
        for sites in 2..=4 {
            assert!(
                model.verify_transfer_commutation(sites).unwrap(),
                "{model:?}, L={sites}"
            );
        }
    }
}

#[test]
fn physical_r_matrices_match_their_six_nonzero_weights() {
    // For XXZ at x=3 and q=2: sinh(u+η)=35/12, sinh(u)=4/3, sinh(η)=3/4.
    let cases = [
        (
            VertexModel::Xxx,
            [("u", rational(2, 1)), ("eta", rational(3, 1))],
            [rational(5, 1), rational(2, 1), rational(3, 1)],
        ),
        (
            VertexModel::Xxz,
            [("x", rational(3, 1)), ("q", rational(2, 1))],
            [rational(35, 12), rational(4, 3), rational(3, 4)],
        ),
    ];
    for (model, point, [a, b, c]) in cases {
        let z = rational(0, 1);
        let expected = [
            a.clone(),
            z.clone(),
            z.clone(),
            z.clone(),
            z.clone(),
            b.clone(),
            c.clone(),
            z.clone(),
            z.clone(),
            c,
            b,
            z.clone(),
            z.clone(),
            z.clone(),
            z,
            a,
        ];
        assert_eq!(
            evaluate(&model.r_matrix().unwrap(), point),
            expected,
            "{model:?}"
        );
    }
}

#[test]
fn regular_transfer_is_the_oriented_shift_with_physical_scalar() {
    for model in MODELS {
        let (point, scalar) = match model {
            VertexModel::Xxx => (
                [("u", rational(0, 1)), ("eta", rational(3, 1))],
                rational(3, 1),
            ),
            VertexModel::Xxz => (
                [("x", rational(1, 1)), ("q", rational(2, 1))],
                rational(3, 4),
            ),
        };
        for sites in 2..=4 {
            let matrix = model.transfer_matrix(sites).unwrap();
            let entries = evaluate(&matrix, point.clone());
            let dimension = 1 << sites;
            let scalings = scalar.pow(sites as i32);
            for column in 0..dimension {
                let spin_word = format!("{column:0sites$b}");
                let (prefix, last) = spin_word.split_at(sites - 1);
                let output = usize::from_str_radix(&format!("{last}{prefix}"), 2).unwrap();
                for row in 0..dimension {
                    let expected = if row == output {
                        scalings.clone()
                    } else {
                        rational(0, 1)
                    };
                    assert_eq!(
                        entries[row * dimension + column],
                        expected,
                        "{model:?}, L={sites}, ({row}, {column})"
                    );
                }
            }
        }
    }
}

#[test]
fn two_site_transfer_is_not_just_the_shift_or_an_identity() {
    // Independent contraction for two sites gives a²+b² on the vacuum,
    // 2ab on the mixed-state diagonal, and c² for the mixed-state exchange.
    let cases = [
        (
            VertexModel::Xxx,
            [("u", rational(2, 1)), ("eta", rational(3, 1))],
            [rational(29, 1), rational(20, 1), rational(9, 1)],
        ),
        (
            VertexModel::Xxz,
            [("x", rational(3, 1)), ("q", rational(2, 1))],
            [rational(1481, 144), rational(70, 9), rational(9, 16)],
        ),
    ];
    for (model, point, expected) in cases {
        let entries = evaluate(&model.transfer_matrix(2).unwrap(), point);
        assert_eq!(
            [entries[0].clone(), entries[5].clone(), entries[6].clone()],
            expected,
            "{model:?}"
        );
    }
}

#[test]
fn logarithmic_derivative_matches_an_independent_local_hamiltonian() {
    let eta = RationalFunction::variable(Symbol::new("eta"));
    let q = RationalFunction::variable(Symbol::new("q"));
    let q_squared = q.pow(2).unwrap();
    let twice_q = integer(2).mul(&q).unwrap();
    let one = RationalFunction::one();
    let cases = [
        (VertexModel::Xxx, one.clone(), eta),
        (
            VertexModel::Xxz,
            q_squared.add(&one).unwrap().div(&twice_q).unwrap(),
            q_squared.sub(&one).unwrap().div(&twice_q).unwrap(),
        ),
    ];
    for (model, delta, scale) in cases {
        for sites in 2..=4 {
            let h = model.hamiltonian(sites).unwrap();
            let d = model.logarithmic_derivative(sites).unwrap();
            let reference = local_hamiltonian(sites, &delta);
            let dimension = 1 << sites;
            let diagonal_shift = delta.mul(&integer(sites)).unwrap();
            assert_eq!(h.entries(), reference, "{model:?}, L={sites}");
            for (index, d_entry) in d.entries().iter().enumerate() {
                let expected = if index / dimension == index % dimension {
                    reference[index].add(&diagonal_shift).unwrap()
                } else {
                    reference[index].clone()
                };
                assert_eq!(
                    d_entry.mul(&scale).unwrap(),
                    expected,
                    "{model:?}, L={sites}, index={index}"
                );
            }
        }
    }
}

#[test]
fn hamiltonians_extend_to_singular_transfer_parameters() {
    let sites = 3;
    let points = [
        (VertexModel::Xxx, "eta", 0, 1),
        (VertexModel::Xxz, "q", -1, -1),
        (VertexModel::Xxz, "q", 1, 1),
    ];
    for (model, symbol, parameter, delta) in points {
        let h = model.hamiltonian(sites).unwrap();
        let raw = model.logarithmic_derivative(sites).unwrap();
        let point = [(symbol, rational(parameter, 1))];
        let delta = RationalFunction::from_rational(rational(delta, 1));
        let expected: Vec<_> = local_hamiltonian(sites, &delta)
            .iter()
            .map(|entry| entry.as_rational().unwrap())
            .collect();
        assert_eq!(
            evaluate(&h, point),
            expected,
            "{model:?} at {symbol}={parameter}"
        );
        let singular = raw.get(0, 0).unwrap().evaluate(&HashMap::from([(
            Symbol::new(symbol),
            rational(parameter, 1),
        )]));
        assert!(matches!(
            singular,
            Err(RationalFunctionError::UndefinedAtPoint)
        ));
    }
}

#[test]
fn invalid_lengths_are_rejected_before_allocating() {
    for sites in [0, 1, MAX_CHAIN_LENGTH + 1, usize::MAX] {
        let result = VertexModel::Xxx.transfer_matrix(sites);
        assert!(matches!(result, Err(VertexError::ChainLength { sites: given }) if given == sites));
    }
}

fn local_hamiltonian(sites: usize, delta: &RationalFunction) -> Vec<RationalFunction> {
    let dimension = 1 << sites;
    let mut h = vec![RationalFunction::zero(); dimension * dimension];
    for column in 0..dimension {
        let mut spins = format!("{column:0sites$b}").into_bytes();
        for site in 0..sites {
            let neighbor = (site + 1) % sites;
            if spins[site] != spins[neighbor] {
                spins.swap(site, neighbor);
                let output =
                    usize::from_str_radix(std::str::from_utf8(&spins).unwrap(), 2).unwrap();
                spins.swap(site, neighbor);
                let off_diagonal = output * dimension + column;
                let diagonal = column * dimension + column;
                h[off_diagonal] = h[off_diagonal].add(&RationalFunction::one()).unwrap();
                h[diagonal] = h[diagonal].sub(delta).unwrap();
            }
        }
    }
    h
}

fn evaluate<const N: usize>(
    matrix: &RationalFunctionMatrix,
    point: [(&str, BigRational); N],
) -> Vec<BigRational> {
    let point: HashMap<_, _> = point
        .into_iter()
        .map(|(name, value)| (Symbol::new(name), value))
        .collect();
    matrix
        .entries()
        .iter()
        .map(|entry| entry.evaluate(&point).unwrap())
        .collect()
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}
