//! Toric ideals and fiber moves for integer design matrices.

use num_bigint::{BigInt, Sign};
use num_traits::{One, ToPrimitive, Zero};
use symrs::math::SymbolicMatrixError;
use symrs::{Expr, GroebnerBasis, Polynomial, PolynomialIdeal, Symbol, SymbolicExprMatrix};

use super::polynomial::{LexBlocks, check_limit, monomial, rename, validate_symbols};
use super::{AlgebraicStatisticsError, AlgebraicStatisticsLimits, Result};

/// Computes the kernel of `x_j ↦ t^A_j` into a Laurent polynomial ring over Q.
///
/// Each row of `design` has one entry per symbol in `variables`, in the given
/// order. A zero-row design maps every variable to 1. Signed entries, including
/// arbitrary-precision integers, are allowed. The result retains the entire
/// declared polynomial ring.
///
/// # Errors
///
/// Returns an error for invalid symbols, inconsistent row widths, or if exact
/// lattice or Gröbner computation exhausts its bounds, including the polynomial
/// exponent representation.
pub fn toric_ideal<T: Clone + Into<BigInt>>(
    design: &[Vec<T>],
    variables: &[Symbol],
    limits: AlgebraicStatisticsLimits,
) -> Result<PolynomialIdeal> {
    validate_symbols(variables)?;
    if design.iter().any(|row| row.len() != variables.len()) {
        return Err(AlgebraicStatisticsError::InvalidInput(
            "every design row must have one entry per variable",
        ));
    }
    let limit = limits.ideal.groebner.max_variables;
    check_limit(variables.len() > limit, "toric ring variables", limit)?;

    let kernel = integer_kernel(design, variables.len())?;
    let generators = saturated_generators(&kernel, variables, limits)?;
    Ok(PolynomialIdeal::new_with_limits(
        generators,
        variables.iter().cloned(),
        limits.ideal,
    )?)
}

/// Returns integer moves connecting every nonnegative fiber `{u : Au = b}`.
///
/// Coordinates follow `variables`, not their lexicographic sort order. Moves
/// come from a reduced Gröbner basis of the toric ideal, so they need not be a
/// minimal Markov basis. Either sign of a move may be used in a fiber.
///
/// # Errors
///
/// Returns the errors of [`toric_ideal`] or an error if the computed basis
/// violates the binomial or exact integer-kernel invariant.
pub fn markov_basis<T: Clone + Into<BigInt>>(
    design: &[Vec<T>],
    variables: &[Symbol],
    limits: AlgebraicStatisticsLimits,
) -> Result<Vec<Vec<i64>>> {
    let ideal = toric_ideal(design, variables, limits)?;
    let mut moves = ideal.basis().map_polynomials(|polynomial| -> Result<_> {
        let movement = binomial_move(polynomial, variables)?;
        let exact: Vec<_> = movement.iter().copied().map(BigInt::from).collect();
        verify_kernel(design, &exact)?;
        Ok(movement)
    })?;
    moves.sort_unstable();
    Ok(moves)
}

fn integer_kernel<T: Clone + Into<BigInt>>(
    design: &[Vec<T>],
    columns: usize,
) -> Result<Vec<Vec<BigInt>>> {
    if columns == 0 {
        return Ok(Vec::new());
    }
    let entries = design.iter().enumerate().flat_map(|(i, row)| {
        row.iter()
            .cloned()
            .map(Into::<BigInt>::into)
            .enumerate()
            .filter(|(_, a)| !a.is_zero())
            .map(move |(j, a)| (i, j, Expr::integer(a)))
    });
    let matrix =
        SymbolicExprMatrix::from_triplets(design.len(), columns, entries).map_err(smith_error)?;
    let (_, smith, right) = matrix.smith_normal_form_int().map_err(smith_error)?;
    let rank = (0..design.len().min(columns))
        .take_while(|&i| !smith[(i, i)].is_zero())
        .count();
    // In U A V = D, the columns of the unimodular V over the zero part of D
    // span the integer kernel, not just its rational vector space.
    (rank..columns)
        .map(|column| {
            let vector = (0..columns)
                .map(|row| {
                    right[(row, column)]
                        .as_rational()
                        .filter(|value| value.is_integer())
                        .map(|value| value.to_integer())
                        .ok_or(AlgebraicStatisticsError::Invariant(
                            "Smith transformation has a nonintegral entry",
                        ))
                })
                .collect::<Result<Vec<_>>>()?;
            verify_kernel(design, &vector)?;
            Ok(vector)
        })
        .collect()
}

fn smith_error(error: SymbolicMatrixError) -> AlgebraicStatisticsError {
    match error {
        SymbolicMatrixError::Cancelled(error) => error.into(),
        SymbolicMatrixError::ResourceLimit { limit, .. } => {
            AlgebraicStatisticsError::ResourceLimit {
                resource: "integer Smith form",
                limit,
            }
        }
        _ => AlgebraicStatisticsError::Invariant("integer Smith form rejected integer input"),
    }
}

fn saturated_generators(
    kernel: &[Vec<BigInt>],
    variables: &[Symbol],
    limits: AlgebraicStatisticsLimits,
) -> Result<Vec<Polynomial>> {
    if kernel.is_empty() {
        return Ok(Vec::new());
    }
    let blocks = LexBlocks::new(1, variables.len(), 0);
    let auxiliary = &blocks.eliminated[0];
    let mut equations = kernel
        .iter()
        .map(|vector| lattice_binomial(vector, &blocks.fiber))
        .collect::<Result<Vec<_>>>()?;
    // Inverting the product makes each variable invertible. There the lattice
    // basis relations generate all lattice relations; contraction is saturation.
    let inverse_product = monomial(
        std::iter::once(auxiliary.clone())
            .chain(blocks.fiber.iter().cloned())
            .map(|symbol| (symbol, 1)),
    )?;
    equations.push(inverse_product - Polynomial::one());
    let basis = GroebnerBasis::compute_with_limits(equations, limits.ideal.groebner)?;
    basis
        .cloned_polynomials_where(|polynomial| !polynomial.variables().contains(auxiliary))
        .iter()
        .map(|polynomial| rename(polynomial, &blocks.fiber, variables))
        .collect()
}

fn lattice_binomial(vector: &[BigInt], variables: &[Symbol]) -> Result<Polynomial> {
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    for (symbol, coordinate) in variables.iter().zip(vector) {
        symrs_core::check_cancelled()?;
        let powers = match coordinate.sign() {
            Sign::Plus => &mut positive,
            Sign::Minus => &mut negative,
            Sign::NoSign => continue,
        };
        let exponent =
            coordinate
                .magnitude()
                .to_u32()
                .ok_or(AlgebraicStatisticsError::ResourceLimit {
                    resource: "toric monomial exponent",
                    limit: u32::MAX as usize,
                })?;
        powers.push((symbol.clone(), exponent));
    }
    Ok(monomial(positive)? - monomial(negative)?)
}

fn binomial_move(polynomial: &Polynomial, variables: &[Symbol]) -> Result<Vec<i64>> {
    let error = AlgebraicStatisticsError::Invariant("toric basis element is not a monic binomial");
    let mut terms = polynomial.terms().rev();
    let (Some((positive, first)), Some((negative, second)), None) =
        (terms.next(), terms.next(), terms.next())
    else {
        return Err(error);
    };
    let monic_binomial =
        (first.is_one() && (-second).is_one()) || ((-first).is_one() && second.is_one());
    if !monic_binomial {
        return Err(error);
    }
    let mut movement: Vec<_> = variables
        .iter()
        .map(
            |symbol| match polynomial.variables().binary_search(symbol) {
                Ok(index) => i64::from(positive[index]) - i64::from(negative[index]),
                Err(_) => 0,
            },
        )
        .collect();
    if movement.iter().find(|&&x| x != 0).is_some_and(|&x| x < 0) {
        movement.iter_mut().for_each(|x| *x = -*x);
    }
    Ok(movement)
}

fn verify_kernel<T: Clone + Into<BigInt>>(design: &[Vec<T>], vector: &[BigInt]) -> Result<()> {
    for row in design {
        symrs_core::check_cancelled()?;
        let value: BigInt = row
            .iter()
            .zip(vector)
            .filter(|(_, x)| !x.is_zero())
            .map(|(a, x)| x * a.clone().into())
            .sum();
        if !value.is_zero() {
            return Err(AlgebraicStatisticsError::Invariant(
                "toric move is not in the integer kernel",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    use super::*;

    #[test]
    fn independence_2_by_2_has_the_minor_move() {
        let design = independence_design(2, 2);
        let variables = ["z", "a", "x", "b"].map(Symbol::new);
        let limits = AlgebraicStatisticsLimits::default();
        let ideal = toric_ideal(&design, &variables, limits).unwrap();
        let minor = monomial([(variables[0].clone(), 1), (variables[3].clone(), 1)]).unwrap()
            - monomial([(variables[1].clone(), 1), (variables[2].clone(), 1)]).unwrap();
        assert_eq!(ideal.basis().len(), 1);
        assert!(ideal.contains(&minor).unwrap());
        let moves = markov_basis(&design, &variables, limits).unwrap();
        assert_eq!(moves, [vec![1, -1, -1, 1]]);
        assert_small_fibers_connected(&design, &moves, variables.len());
    }

    #[test]
    fn independence_2_by_3_connects_fibers() {
        let design = independence_design(2, 3);
        let variables = ["f", "e", "d", "c", "b", "a"].map(Symbol::new);
        let moves =
            markov_basis(&design, &variables, AlgebraicStatisticsLimits::default()).unwrap();
        assert_eq!(
            moves,
            [
                vec![0, 1, -1, 0, -1, 1],
                vec![1, -1, 0, -1, 1, 0],
                vec![1, 0, -1, -1, 0, 1],
            ]
        );
        assert_small_fibers_connected(&design, &moves, variables.len());
    }

    #[test]
    fn no_three_way_interaction_connects_fibers_with_a_quartic_move() {
        let design: Vec<Vec<i64>> = [(0, 1), (0, 2), (1, 2)]
            .into_iter()
            .flat_map(|(a, b)| {
                (0..4).map(move |margin| {
                    (0..8)
                        .map(|cell| i64::from(((cell >> a) & 1) * 2 + ((cell >> b) & 1) == margin))
                        .collect()
                })
            })
            .collect();
        let variables = [
            "p000", "p001", "p010", "p011", "p100", "p101", "p110", "p111",
        ]
        .map(Symbol::new);
        let moves =
            markov_basis(&design, &variables, AlgebraicStatisticsLimits::default()).unwrap();
        assert_eq!(moves, [vec![1, -1, -1, 1, -1, 1, 1, -1]]);
        let limits = AlgebraicStatisticsLimits::default();
        let model = toric_ideal(&design, &variables, limits).unwrap();
        assert_eq!(
            crate::algebraic::maximum_likelihood_degree(&model, limits).unwrap(),
            3
        );
        assert_small_fibers_connected(&design, &moves, variables.len());
    }

    #[test]
    fn signed_extreme_entries_and_zero_columns_give_inhomogeneous_moves() {
        let design = [vec![i64::MIN, 1_i64 << 62, 0]];
        let variables = ["z", "x", "y"].map(Symbol::new);
        let limits = AlgebraicStatisticsLimits::default();
        let ideal = toric_ideal(&design, &variables, limits).unwrap();
        let signed_relation = monomial([(variables[0].clone(), 1), (variables[1].clone(), 2)])
            .unwrap()
            - Polynomial::one();
        let zero_column = monomial([(variables[2].clone(), 1)]).unwrap() - Polynomial::one();
        assert!(ideal.contains(&signed_relation).unwrap());
        assert!(ideal.contains(&zero_column).unwrap());
        let moves = markov_basis(&design, &variables, limits).unwrap();
        assert_eq!(moves, [vec![0, 0, 1], vec![1, 2, 0]]);
        let from = vec![3, 6, 2];
        let path_states = BTreeSet::from([
            vec![0, 0, 0],
            vec![1, 2, 0],
            vec![2, 4, 0],
            vec![3, 6, 0],
            vec![3, 6, 1],
            from.clone(),
        ]);
        assert_eq!(reachable(&from, &path_states, &moves), path_states);
    }

    #[test]
    fn arbitrary_precision_design_entries_can_have_small_moves() {
        let large = BigInt::one() << 80_u32;
        let design = [
            vec![large.clone(), &large + 1, &large * 2 + 1],
            vec![BigInt::one(), BigInt::zero(), BigInt::one()],
        ];
        let variables = ["x", "y", "z"].map(Symbol::new);
        let moves =
            markov_basis(&design, &variables, AlgebraicStatisticsLimits::default()).unwrap();
        assert_eq!(moves, [vec![1, 1, -1]]);
    }

    #[test]
    fn declared_columns_are_retained_even_without_rows_or_relations() {
        let variables = ["x", "y"].map(Symbol::new);
        let limits = AlgebraicStatisticsLimits::default();
        let unconstrained = markov_basis::<i64>(&[], &variables, limits).unwrap();
        assert_eq!(unconstrained, [vec![0, 1], vec![1, 0]]);
        let identity = [vec![1, 0], vec![0, 1]];
        let ideal = toric_ideal(&identity, &variables, limits).unwrap();
        assert_eq!(ideal.variables(), variables);
        assert!(ideal.is_zero());
        assert!(
            toric_ideal::<i64>(&[vec![]], &[], limits)
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn rejects_bad_columns_and_unrepresentable_exponents() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let limits = AlgebraicStatisticsLimits::default();
        assert!(matches!(
            toric_ideal(&[vec![1], vec![]], std::slice::from_ref(&x), limits),
            Err(AlgebraicStatisticsError::InvalidInput(_))
        ));
        assert!(matches!(
            toric_ideal::<i64>(&[], &[x.clone(), x.clone()], limits),
            Err(AlgebraicStatisticsError::InvalidInput(_))
        ));
        assert!(matches!(
            toric_ideal(&[vec![i64::MAX, 1]], &[x, y], limits),
            Err(AlgebraicStatisticsError::ResourceLimit {
                resource: "toric monomial exponent",
                ..
            })
        ));
    }

    fn independence_design(rows: usize, columns: usize) -> Vec<Vec<i64>> {
        (0..rows)
            .map(|row| {
                (0..rows * columns)
                    .map(|cell| i64::from(cell / columns == row))
                    .collect()
            })
            .chain((0..columns).map(|column| {
                (0..rows * columns)
                    .map(|cell| i64::from(cell % columns == column))
                    .collect()
            }))
            .collect()
    }

    fn assert_small_fibers_connected(design: &[Vec<i64>], moves: &[Vec<i64>], columns: usize) {
        let mut fibers = BTreeMap::<_, BTreeSet<_>>::new();
        let mut table = vec![0; columns];
        for total in 0..=4 {
            enumerate_tables(&mut table, 0, total, &mut |table| {
                let margin = design
                    .iter()
                    .map(|row| row.iter().zip(table).map(|(a, x)| a * x).sum::<i64>())
                    .collect::<Vec<_>>();
                fibers.entry(margin).or_default().insert(table.to_vec());
            });
        }
        for fiber in fibers.values() {
            let first = fiber.first().unwrap();
            assert_eq!(reachable(first, fiber, moves), *fiber);
        }
    }

    fn enumerate_tables(
        table: &mut [i64],
        column: usize,
        total: i64,
        emit: &mut impl FnMut(&[i64]),
    ) {
        if column + 1 == table.len() {
            table[column] = total;
            emit(table);
        } else {
            for count in 0..=total {
                table[column] = count;
                enumerate_tables(table, column + 1, total - count, emit);
            }
        }
    }

    fn reachable(
        from: &[i64],
        fiber: &BTreeSet<Vec<i64>>,
        moves: &[Vec<i64>],
    ) -> BTreeSet<Vec<i64>> {
        let mut visited = BTreeSet::from([from.to_vec()]);
        let mut queue = VecDeque::from([from.to_vec()]);
        while let Some(table) = queue.pop_front() {
            for movement in moves {
                for sign in [-1, 1] {
                    let next: Vec<_> = table
                        .iter()
                        .zip(movement)
                        .map(|(x, d)| x + sign * d)
                        .collect();
                    if fiber.contains(&next) && visited.insert(next.clone()) {
                        queue.push_back(next);
                    }
                }
            }
        }
        visited
    }
}
