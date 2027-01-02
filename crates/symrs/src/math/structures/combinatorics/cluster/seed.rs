//! Skew-symmetrizable exchange matrices and labeled seeds.

use num_rational::BigRational;
use num_traits::One;

use super::{ClusterError, ClusterLimits, LaurentPolynomial, MAX_RANK};

/// A square integer exchange matrix admitting a positive diagonal symmetrizer.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ExchangeMatrix(Vec<Vec<i32>>);

impl ExchangeMatrix {
    /// Validates a row-major exchange matrix, allowing disconnected and rank-zero inputs.
    ///
    /// # Errors
    /// Returns an error for nonsquare data, rank above 64, or an incompatible symmetrizer.
    pub fn new(rows: Vec<Vec<i32>>) -> Result<Self, ClusterError> {
        let rank = rows.len();
        check_rank(rank)?;
        if rows.iter().any(|row| row.len() != rank) {
            return Err(ClusterError::NonSquareMatrix);
        }
        validate_symmetrizer(&rows)?;
        Ok(Self(rows))
    }

    /// Constructs the type `A_rank` chain with `b[i][i + 1] = 1`.
    ///
    /// # Errors
    /// Returns an error for rank above 64.
    pub fn type_a(rank: usize) -> Result<Self, ClusterError> {
        check_rank(rank)?;
        let mut rows = vec![vec![0; rank]; rank];
        for i in 1..rank {
            rows[i - 1][i] = 1;
            rows[i][i - 1] = -1;
        }
        Ok(Self(rows))
    }

    /// Returns the number of mutable variables.
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Returns the matrix in row-major order.
    pub fn rows(&self) -> &[Vec<i32>] {
        &self.0
    }

    /// Mutates the exchange matrix in a zero-based direction.
    ///
    /// # Errors
    /// Returns an error for a direction outside the rank or an overflowing entry.
    pub fn mutate(&self, direction: usize) -> Result<Self, ClusterError> {
        crate::check_cancelled()?;
        let rank = self.rank();
        if direction >= rank {
            return Err(ClusterError::InvalidDirection { direction, rank });
        }
        let pivot = &self.0[direction];
        let rows = self
            .0
            .iter()
            .enumerate()
            .map(|(i, row)| mutate_row(row, pivot, direction, i == direction))
            .collect::<Result<_, _>>()?;
        Ok(Self(rows))
    }
}

/// A cluster and its exchange data relative to fixed initial indeterminates.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ClusterSeed {
    exchange: ExchangeMatrix,
    variables: Vec<LaurentPolynomial>,
    frozen_rows: Option<Vec<Vec<i32>>>,
}

impl ClusterSeed {
    /// Starts a coefficient-free seed on the indeterminates `x_0, ..., x_(n-1)`.
    pub fn new(exchange: ExchangeMatrix) -> Self {
        let rank = exchange.rank();
        Self {
            exchange,
            variables: LaurentPolynomial::initial_variables(rank, rank),
            frozen_rows: None,
        }
    }

    /// Starts a seed with principal coefficients `y_0, ..., y_(n-1)`.
    pub fn principal(exchange: ExchangeMatrix) -> Self {
        let rank = exchange.rank();
        let frozen_rows = (0..rank)
            .map(|i| (0..rank).map(|j| i32::from(i == j)).collect())
            .collect();
        Self {
            exchange,
            variables: LaurentPolynomial::initial_variables(rank, 2 * rank),
            frozen_rows: Some(frozen_rows),
        }
    }

    /// Returns the number of mutable variables in this seed.
    pub fn rank(&self) -> usize {
        self.exchange.rank()
    }

    /// Returns the mutable part of the current exchange matrix.
    pub fn exchange_matrix(&self) -> &ExchangeMatrix {
        &self.exchange
    }

    /// Returns the Laurent variables in the current mutable coordinate order.
    pub fn variables(&self) -> &[LaurentPolynomial] {
        &self.variables
    }

    /// Returns column `direction` of the bottom exchange block, in initial `y` order.
    /// Returns `None` for coefficient-free seeds or an invalid direction.
    pub fn c_vector(&self, direction: usize) -> Option<Vec<i32>> {
        let rows = self.frozen_rows.as_ref()?;
        (direction < self.exchange.rank()).then(|| rows.iter().map(|row| row[direction]).collect())
    }

    /// Returns the principal `g`-vector in the fixed initial `x` coordinates.
    /// Returns `None` for coefficient-free seeds or an invalid direction.
    pub fn g_vector(&self, direction: usize) -> Option<&[i32]> {
        self.frozen_rows.as_ref()?;
        let rank = self.exchange.rank();
        let variable = self.variables.get(direction)?;
        // Separation of additions and F(0) = 1 give the unique y-free term x^g.
        let (exponents, _) = variable
            .terms()
            .find(|(exponents, _)| exponents[rank..].iter().all(|&e| e == 0))
            .expect("a principal cluster variable has a y-free term");
        Some(&exponents[..rank])
    }

    /// Specializes the variable at `x = 1`; exponent vectors are in initial `y` order.
    /// Returns `None` for coefficient-free seeds or an invalid direction.
    pub fn f_polynomial(&self, direction: usize) -> Option<LaurentPolynomial> {
        self.frozen_rows.as_ref()?;
        Some(
            self.variables
                .get(direction)?
                .specialize_principal(self.exchange.rank()),
        )
    }

    /// Mutates this labeled seed without changing the order of its coordinates.
    ///
    /// # Errors
    /// Returns an error for an invalid direction, a representation or computation
    /// limit, or an exchange quotient that is not an exact positive Laurent polynomial.
    pub fn mutate(&self, direction: usize, limits: ClusterLimits) -> Result<Self, ClusterError> {
        let exchange = self.exchange.mutate(direction)?;
        let frozen = self.frozen_rows.as_deref().unwrap_or_default();
        let column = self
            .exchange
            .0
            .iter()
            .chain(frozen)
            .map(|row| row[direction]);
        let replacement = LaurentPolynomial::exchange(&self.variables, column, direction, limits)?;
        let mut variables = self.variables.clone();
        variables[direction] = replacement;
        let frozen_rows = self
            .frozen_rows
            .as_ref()
            .map(|rows| {
                let pivot = &self.exchange.0[direction];
                rows.iter()
                    .map(|row| mutate_row(row, pivot, direction, false))
                    .collect::<Result<_, _>>()
            })
            .transpose()?;
        Ok(Self {
            exchange,
            variables,
            frozen_rows,
        })
    }

    pub(super) fn canonicalized(self) -> (Self, Vec<usize>) {
        let mut order: Vec<_> = (0..self.exchange.rank()).collect();
        // Variables in a cluster are algebraically independent, so each sort key is unique.
        order.sort_unstable_by(|&i, &j| self.variables[j].cmp(&self.variables[i]));
        let columns = |row: &[i32]| order.iter().map(|&j| row[j]).collect();
        let exchange = ExchangeMatrix(
            order
                .iter()
                .map(|&i| columns(&self.exchange.0[i]))
                .collect(),
        );
        let frozen_rows = self
            .frozen_rows
            .map(|rows| rows.iter().map(|row| columns(row)).collect());
        let variables = order.iter().map(|&i| self.variables[i].clone()).collect();
        let mut old_to_new = vec![0; order.len()];
        for (new, old) in order.into_iter().enumerate() {
            old_to_new[old] = new;
        }
        (
            Self {
                exchange,
                variables,
                frozen_rows,
            },
            old_to_new,
        )
    }
}

pub(super) fn check_rank(rank: usize) -> Result<(), ClusterError> {
    if rank > MAX_RANK {
        return Err(ClusterError::RankLimitExceeded { rank });
    }
    Ok(())
}

fn validate_symmetrizer(rows: &[Vec<i32>]) -> Result<(), ClusterError> {
    let rank = rows.len();
    let mut weights = vec![None; rank];
    let mut pending = Vec::new();
    for origin in 0..rank {
        if weights[origin].is_some() {
            continue;
        }
        weights[origin] = Some(BigRational::one());
        pending.push(origin);
        while let Some(i) = pending.pop() {
            crate::check_cancelled()?;
            if rows[i][i] != 0 {
                return Err(ClusterError::NotSkewSymmetrizable);
            }
            for j in 0..rank {
                let (forward, backward) = (rows[i][j], rows[j][i]);
                if forward == 0 && backward == 0 {
                    continue;
                }
                if forward.signum() != -backward.signum() {
                    return Err(ClusterError::NotSkewSymmetrizable);
                }
                let ratio = BigRational::new(
                    forward.unsigned_abs().into(),
                    backward.unsigned_abs().into(),
                );
                let weight = weights[i]
                    .as_ref()
                    .expect("pending coordinates have weights")
                    * ratio;
                match &weights[j] {
                    Some(assigned) if *assigned != weight => {
                        return Err(ClusterError::NotSkewSymmetrizable);
                    }
                    Some(_) => {}
                    None => {
                        weights[j] = Some(weight);
                        pending.push(j);
                    }
                }
            }
        }
    }
    Ok(())
}

fn mutate_row(
    row: &[i32],
    pivot: &[i32],
    direction: usize,
    is_pivot: bool,
) -> Result<Vec<i32>, ClusterError> {
    let entering = i64::from(row[direction]);
    row.iter()
        .zip(pivot)
        .enumerate()
        .map(|(j, (&entry, &leaving))| {
            let entry = i64::from(entry);
            let leaving = i64::from(leaving);
            let value = if is_pivot || j == direction {
                -entry
            } else if entering > 0 && leaving > 0 {
                entry + entering * leaving
            } else if entering < 0 && leaving < 0 {
                entry - entering * leaving
            } else {
                entry
            };
            i32::try_from(value).map_err(|_| ClusterError::IntegerOverflow)
        })
        .collect()
}
