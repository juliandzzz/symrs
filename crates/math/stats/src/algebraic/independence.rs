//! Determinantal ideals of categorical conditional-independence models.

use symrs::math::GroebnerLimits;
use symrs::math::commutative::PrimaryComponent;
use symrs::{Expr, Polynomial, PolynomialIdeal, Symbol};

use super::polynomial::{check_limit, validate_symbols};
use super::{AlgebraicStatisticsError, AlgebraicStatisticsLimits, Result};

/// The categorical statement `left` is independent of `right` given `given`.
///
/// Each slice contains table axis indices. The left and right blocks must be
/// nonempty, and no axis may occur more than once across the three blocks.
/// An empty conditioning block expresses marginal independence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConditionalIndependence<'a> {
    /// Axes defining the joint row state.
    pub left: &'a [usize],
    /// Axes defining the joint column state.
    pub right: &'a [usize],
    /// Axes defining the conditioning state.
    pub given: &'a [usize],
}

/// Generates all two-by-two minors for each statement and conditioning state.
///
/// `shape` must be nonempty with positive axis cardinalities. Supply one distinct symbol per
/// cell in row-major order (last axis fastest). For each statement, cells are
/// summed over all unlisted axes *before* taking the minors. Within each axis
/// block the last listed axis varies fastest.
///
/// # Errors
///
/// Returns an error for an invalid shape, cell symbols or axis blocks, or when
/// the cell, generator or terms-per-polynomial bound is exceeded.
pub fn conditional_independence_minors(
    shape: &[usize],
    cells: &[Symbol],
    statements: &[ConditionalIndependence<'_>],
    limits: AlgebraicStatisticsLimits,
) -> Result<Vec<Polynomial>> {
    let bounds = limits.ideal.groebner;
    let table = ContingencyTable::new(shape, cells, bounds.max_variables)?;
    let mut minors = Vec::new();
    for &statement in statements {
        table.add_minors(statement, bounds, &mut minors)?;
    }
    Ok(minors)
}

/// Constructs the ideal of a conjunction of categorical CI statements over Q.
///
/// The ring contains all supplied cells, even when no minors are generated.
/// This is the homogeneous CI ideal: normalization and positivity are not
/// imposed, nor are boundary components removed.
///
/// # Errors
///
/// Returns the errors of [`conditional_independence_minors`] or an error from
/// the bounded Gröbner basis computation.
pub fn conditional_independence_ideal(
    shape: &[usize],
    cells: &[Symbol],
    statements: &[ConditionalIndependence<'_>],
    limits: AlgebraicStatisticsLimits,
) -> Result<PolynomialIdeal> {
    let minors = conditional_independence_minors(shape, cells, statements, limits)?;
    Ok(PolynomialIdeal::new_with_limits(
        minors,
        cells.iter().cloned(),
        limits.ideal,
    )?)
}

/// Tests exact equality of CI ideals by mutual normal-form reduction.
///
/// This tests equality of ideals, not just of their radicals or their positive
/// real loci.
///
/// # Errors
///
/// Returns an error if the ambient rings differ or a reduction fails.
pub fn conditional_independence_ideals_equivalent(
    left: &PolynomialIdeal,
    right: &PolynomialIdeal,
) -> Result<bool> {
    left.require_same_ring(right)?;
    Ok(reduces_to_zero(left, right)? && reduces_to_zero(right, left)?)
}

/// Computes the primary ideals and their associated primes in the CI ring.
///
/// The exact decomposition retains boundary and embedded components.
///
/// # Errors
///
/// Returns an error if the exact decomposition fails or exceeds its work bounds.
pub fn conditional_independence_primary_components(
    ideal: &PolynomialIdeal,
    limits: AlgebraicStatisticsLimits,
) -> Result<Vec<PrimaryComponent>> {
    Ok(ideal.primary_decomposition_with_limits(limits.primary.with_ideal_limits(limits.ideal))?)
}

fn reduces_to_zero(source: &PolynomialIdeal, target: &PolynomialIdeal) -> Result<bool> {
    source
        .basis()
        .find_map_polynomial(|generator| match target.contains(generator) {
            Ok(true) => None,
            Ok(false) => Some(Ok(false)),
            Err(error) => Some(Err(error.into())),
        })
        .unwrap_or(Ok(true))
}

struct ContingencyTable<'a> {
    shape: &'a [usize],
    cells: &'a [Symbol],
    strides: Vec<usize>,
}

impl<'a> ContingencyTable<'a> {
    fn new(shape: &'a [usize], cells: &'a [Symbol], max_cells: usize) -> Result<Self> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(AlgebraicStatisticsError::InvalidInput(
                "contingency table shape must have positive axis cardinalities",
            ));
        }
        let mut size = 1usize;
        let mut strides = vec![0; shape.len()];
        for (&cardinality, stride) in shape.iter().zip(&mut strides).rev() {
            *stride = size;
            size = size
                .checked_mul(cardinality)
                .ok_or(AlgebraicStatisticsError::InvalidInput(
                    "contingency table shape overflows usize",
                ))?;
        }
        if cells.len() != size {
            return Err(AlgebraicStatisticsError::InvalidInput(
                "contingency table cell count does not match its shape",
            ));
        }
        check_limit(size > max_cells, "contingency table cells", max_cells)?;
        validate_symbols(cells)?;
        Ok(Self {
            shape,
            cells,
            strides,
        })
    }

    fn add_minors(
        &self,
        statement: ConditionalIndependence<'_>,
        bounds: GroebnerLimits,
        minors: &mut Vec<Polynomial>,
    ) -> Result<()> {
        let [rows, columns, strata] = self.block_sizes(statement)?;
        if rows == 1 || columns == 1 {
            return Ok(());
        }
        let minor_count = pair_count(rows)
            .zip(pair_count(columns))
            .and_then(|(r, c)| r.checked_mul(c))
            .and_then(|per_stratum| per_stratum.checked_mul(strata));
        check_limit(
            minor_count.is_none_or(|count| count > bounds.max_generators - minors.len()),
            "CI generators",
            bounds.max_generators,
        )?;
        let entries = strata * rows * columns;
        let marginal_width = self.cells.len() / entries;
        // Each determinant term multiplies disjoint groups of distinct cell symbols.
        let terms = marginal_width
            .checked_mul(marginal_width)
            .and_then(|product| product.checked_mul(2));
        check_limit(
            terms.is_none_or(|count| count > bounds.max_terms_per_polynomial),
            "terms per CI generator",
            bounds.max_terms_per_polynomial,
        )?;
        let marginal = self.marginal_entries(statement, rows, columns, entries)?;
        for matrix in marginal.chunks_exact(rows * columns) {
            let at = |row: usize, column: usize| &matrix[row * columns + column];
            for (i, j) in index_pairs(rows) {
                for (k, l) in index_pairs(columns) {
                    symrs_core::check_cancelled()?;
                    minors.push(at(i, k).mul(at(j, l))? - at(i, l).mul(at(j, k))?);
                }
            }
        }
        Ok(())
    }

    fn block_sizes(&self, statement: ConditionalIndependence<'_>) -> Result<[usize; 3]> {
        if statement.left.is_empty() || statement.right.is_empty() {
            return Err(AlgebraicStatisticsError::InvalidInput(
                "both CI sides must contain at least one axis",
            ));
        }
        let mut used = vec![false; self.shape.len()];
        let mut sizes = [1; 3];
        for (axes, size) in [statement.left, statement.right, statement.given]
            .into_iter()
            .zip(&mut sizes)
        {
            for &axis in axes {
                let seen = used
                    .get_mut(axis)
                    .ok_or(AlgebraicStatisticsError::InvalidInput(
                        "CI axis is outside the table shape",
                    ))?;
                if std::mem::replace(seen, true) {
                    return Err(AlgebraicStatisticsError::InvalidInput(
                        "CI blocks must have distinct, disjoint axes",
                    ));
                }
                *size *= self.shape[axis];
            }
        }
        Ok(sizes)
    }

    fn marginal_entries(
        &self,
        statement: ConditionalIndependence<'_>,
        rows: usize,
        columns: usize,
        entries: usize,
    ) -> Result<Vec<Polynomial>> {
        let mut groups = vec![Vec::new(); entries];
        for (flat, symbol) in self.cells.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let stratum = self.block_index(flat, statement.given);
            let row = self.block_index(flat, statement.left);
            let column = self.block_index(flat, statement.right);
            groups[(stratum * rows + row) * columns + column].push(Expr::from(symbol));
        }
        groups
            .into_iter()
            .map(|terms| Ok(Polynomial::from_expr(&Expr::add(terms))?))
            .collect()
    }

    fn block_index(&self, flat: usize, axes: &[usize]) -> usize {
        axes.iter().fold(0, |index, &axis| {
            let cardinality = self.shape[axis];
            index * cardinality + (flat / self.strides[axis]) % cardinality
        })
    }
}

fn index_pairs(count: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..count).flat_map(move |a| (a + 1..count).map(move |b| (a, b)))
}

fn pair_count(count: usize) -> Option<usize> {
    // Halve the even factor before multiplication to preserve the full range.
    if count.is_multiple_of(2) {
        (count / 2).checked_mul(count - 1)
    } else {
        count.checked_mul((count - 1) / 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebraic::polynomial::variable;

    #[test]
    fn cancelled_minor_expansion_returns_no_partial_ideal() {
        let cells = cells(24);
        let ci = statement(&[2, 0], &[1], &[3]);
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || {
            conditional_independence_minors(
                &[2, 3, 2, 2],
                &cells,
                &[ci],
                AlgebraicStatisticsLimits::unbounded(),
            )
        });
        assert!(matches!(
            result,
            Err(AlgebraicStatisticsError::Cancelled(_))
        ));
    }

    #[test]
    fn block_ci_emits_every_minor_in_each_stratum() -> Result<()> {
        let cells = cells(24);
        let ci = statement(&[2, 0], &[1], &[3]);
        let minors = conditional_independence_minors(&[2, 3, 2, 2], &cells, &[ci], limits())?;
        let p = |i: usize| Expr::from(&cells[i]);

        assert_eq!(minors.len(), 2 * 6 * 3);
        assert_eq!(
            minors[0],
            Polynomial::from_expr(&(p(0) * p(16) - p(4) * p(12)))?
        );
        assert_eq!(
            minors[18],
            Polynomial::from_expr(&(p(1) * p(17) - p(5) * p(13)))?
        );
        Ok(())
    }

    #[test]
    fn unlisted_axes_are_summed_before_taking_minors() -> Result<()> {
        let cells = cells(8);
        let ci = statement(&[0], &[1], &[]);
        let minors = conditional_independence_minors(&[2, 2, 2], &cells, &[ci], limits())?;
        let p = |i: usize| Expr::from(&cells[i]);
        let expected = (p(0) + p(1)) * (p(6) + p(7)) - (p(2) + p(3)) * (p(4) + p(5));

        assert_eq!(minors, [Polynomial::from_expr(&expected)?]);
        Ok(())
    }

    #[test]
    fn invalid_shapes_cells_and_axis_blocks_are_rejected() {
        let cells = cells(4);
        for shape in [&[][..], &[2, 0], &[1, 2], &[usize::MAX, 2]] {
            let result = conditional_independence_minors(shape, &cells, &[], limits());
            assert!(matches!(
                result,
                Err(AlgebraicStatisticsError::InvalidInput(_))
            ));
        }
        for ci in [
            statement(&[], &[1], &[]),
            statement(&[0], &[], &[]),
            statement(&[0, 0], &[1], &[]),
            statement(&[0], &[0], &[]),
            statement(&[0], &[1], &[0]),
            statement(&[0], &[2], &[]),
        ] {
            let result = conditional_independence_minors(&[2, 2], &cells, &[ci], limits());
            assert!(matches!(
                result,
                Err(AlgebraicStatisticsError::InvalidInput(_))
            ));
        }
        let duplicate_cells = vec![cells[0].clone(); 4];
        let result = conditional_independence_minors(&[2, 2], &duplicate_cells, &[], limits());
        assert!(matches!(
            result,
            Err(AlgebraicStatisticsError::InvalidInput(_))
        ));
    }

    #[test]
    fn singleton_block_preserves_the_ambient_ring_of_the_zero_ideal() -> Result<()> {
        let cells = cells(2);
        let ideal = conditional_independence_ideal(
            &[1, 2],
            &cells,
            &[statement(&[0], &[1], &[])],
            limits(),
        )?;

        assert!(ideal.is_zero());
        assert_eq!(ideal.variables(), cells);
        Ok(())
    }

    #[test]
    fn generator_bound_is_cumulative_and_term_bound_counts_marginal_products() {
        let cells = cells(8);
        let ci = statement(&[0], &[1], &[]);
        let mut bounds = limits().ideal;
        bounds.groebner.max_generators = 1;
        let result = conditional_independence_minors(
            &[2, 2, 2],
            &cells,
            &[ci, ci],
            limits().with_ideal_limits(bounds),
        );
        assert!(matches!(
            result,
            Err(AlgebraicStatisticsError::ResourceLimit { limit: 1, .. })
        ));

        bounds.groebner.max_terms_per_polynomial = 7;
        let result = conditional_independence_minors(
            &[2, 2, 2],
            &cells,
            &[ci],
            limits().with_ideal_limits(bounds),
        );
        assert!(matches!(
            result,
            Err(AlgebraicStatisticsError::ResourceLimit { limit: 7, .. })
        ));
    }

    #[test]
    fn binary_independence_is_prime_and_equivalence_is_not_radical_equality() -> Result<()> {
        let cells = cells(4);
        let ideal = conditional_independence_ideal(
            &[2, 2],
            &cells,
            &[statement(&[0], &[1], &[])],
            limits(),
        )?;
        let transposed = conditional_independence_ideal(
            &[2, 2],
            &cells,
            &[statement(&[1], &[0], &[])],
            limits(),
        )?;
        assert!(conditional_independence_ideals_equivalent(
            &ideal,
            &transposed
        )?);

        let components = conditional_independence_primary_components(&ideal, limits())?;
        assert_eq!(components.len(), 1);
        assert!(components[0].primary().equals(&ideal)?);
        assert!(components[0].associated_prime().equals(&ideal)?);

        let generator = ideal
            .basis()
            .principal_generator()
            .expect("binary determinant");
        let square = PolynomialIdeal::new([generator.mul(generator)?], cells)?;
        assert!(!conditional_independence_ideals_equivalent(
            &square, &ideal
        )?);
        assert!(!conditional_independence_ideals_equivalent(
            &ideal, &square
        )?);
        Ok(())
    }

    #[test]
    fn marginal_and_conditional_binary_independence_split_into_two_joint_models() -> Result<()> {
        let cells = cells(8);
        let shape = [2, 2, 2];
        let ideal = conditional_independence_ideal(
            &shape,
            &cells,
            &[statement(&[0], &[1], &[2]), statement(&[0], &[1], &[])],
            limits(),
        )?;
        let equivalent = conditional_independence_ideal(
            &shape,
            &cells,
            &[statement(&[1], &[0], &[]), statement(&[1], &[0], &[2])],
            limits(),
        )?;
        assert!(conditional_independence_ideals_equivalent(
            &ideal,
            &equivalent
        )?);

        let expected = [
            conditional_independence_ideal(
                &shape,
                &cells,
                &[statement(&[0], &[1, 2], &[])],
                limits(),
            )?,
            conditional_independence_ideal(
                &shape,
                &cells,
                &[statement(&[1], &[0, 2], &[])],
                limits(),
            )?,
        ];
        assert!(!conditional_independence_ideals_equivalent(
            &ideal,
            &expected[0]
        )?);

        assert!(expected[0].intersection(&expected[1])?.equals(&ideal)?);
        Ok(())
    }

    #[test]
    fn structural_zero_splits_binary_independence_into_two_coordinate_primes() -> Result<()> {
        let cells = cells(4);
        let independence = conditional_independence_ideal(
            &[2, 2],
            &cells,
            &[statement(&[0], &[1], &[])],
            limits(),
        )?;
        let coordinate_ideal = |fixed: &[usize]| -> Result<PolynomialIdeal> {
            let generators = fixed
                .iter()
                .map(|&i| variable(&cells[i]))
                .collect::<Result<Vec<_>>>()?;
            Ok(PolynomialIdeal::new(generators, cells.iter().cloned())?)
        };
        let ideal = independence.sum(&coordinate_ideal(&[0])?)?;
        let expected = [coordinate_ideal(&[0, 1])?, coordinate_ideal(&[0, 2])?];
        let components = conditional_independence_primary_components(&ideal, limits())?;
        assert_eq!(components.len(), 2);
        for prime in &expected {
            let matching = components
                .iter()
                .find(|component| {
                    component
                        .associated_prime()
                        .equals(prime)
                        .expect("component ring")
                })
                .expect("expected associated prime missing");
            assert!(matching.primary().equals(prime)?);
        }
        assert!(
            components[0]
                .primary()
                .intersection(components[1].primary())?
                .equals(&ideal)?
        );
        Ok(())
    }

    fn cells(count: usize) -> Vec<Symbol> {
        (0..count).map(|i| Symbol::new(format!("p{i}"))).collect()
    }

    fn statement<'a>(
        left: &'a [usize],
        right: &'a [usize],
        given: &'a [usize],
    ) -> ConditionalIndependence<'a> {
        ConditionalIndependence { left, right, given }
    }

    fn limits() -> AlgebraicStatisticsLimits {
        AlgebraicStatisticsLimits::default()
    }
}
