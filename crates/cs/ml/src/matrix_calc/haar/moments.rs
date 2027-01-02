use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs::Expr;
use symrs_algebra::UniPolynomial;
use symrs_qft::lattice::{
    BalancedLink, DimensionRational, LatticeError, MatrixEntry, orthogonal_haar_moment,
    orthogonal_weingarten,
};

use super::{HaarError, integer, require_nonnegative};

/// Haar integral of a product of entries of an orthogonal frame.
///
/// Entries are zero-based `(row, column)` pairs; restricting the column labels
/// to the columns of a frame gives the Stiefel moment. Odd moments vanish.
/// A fixed integer dimension uses the exact QFT moment (including low-rank
/// Gram degeneracies). Symbolic positive integer dimensions support moments
/// through degree four, with a bound ensuring that all entry labels exist.
pub fn orthogonal_frame_moment(
    dimension: &Expr,
    entries: &[MatrixEntry],
) -> Result<Expr, HaarError> {
    let dimension = integer(dimension, HaarError::InvalidExtent("group dimension"))?;
    if let Some(size) = fixed_dimension(dimension)? {
        let value = orthogonal_haar_moment(size, entries)?;
        return Ok(Expr::from_normalized_rational(value)
            .with_conditions(dimension.domain_conditions().iter().cloned()));
    }

    let guarded = symbolic_dimension(dimension, entries.iter())?;
    let value = match entries {
        [] => Expr::integer(1),
        [_] | [_, _, _] => Expr::integer(0),
        [a, b] if a == b => weingarten_expr(&orthogonal_weingarten(&[1])?, dimension)?,
        [_, _] => Expr::integer(0),
        [a, b, c, d] => orthogonal_fourth(&[*a, *b, *c, *d], dimension)?,
        _ => return Err(HaarError::SymbolicMomentOrder),
    };
    Ok(value.with_conditions(guarded.domain_conditions().iter().cloned()))
}

/// Haar integral of a product of unitary frame entries and conjugated entries.
///
/// The global U(1) phase makes unbalanced moments zero. For balanced inputs,
/// fixed dimensions use the exact QFT moment, while symbolic positive integer
/// dimensions use its generic moment through two entries per orientation.
/// Indices are zero-based `(row, column)` pairs and must exist for either kind
/// of dimension, including when a moment vanishes.
pub fn unitary_frame_moment(
    dimension: &Expr,
    entries: &[MatrixEntry],
    conjugates: &[MatrixEntry],
) -> Result<Expr, HaarError> {
    let dimension = integer(dimension, HaarError::InvalidExtent("group dimension"))?;
    let all_entries = entries.iter().chain(conjugates);
    let balanced = entries.len() == conjugates.len();
    if let Some(size) = fixed_dimension(dimension)? {
        let value = if balanced {
            Expr::from_normalized_rational(BalancedLink::new(entries, conjugates)?.moment(size)?)
        } else {
            if let Some(index) = largest_index(all_entries).filter(|i| *i >= size) {
                return Err(LatticeError::IndexOutOfBounds {
                    index,
                    dimension: size,
                }
                .into());
            }
            Expr::integer(0)
        };
        return Ok(value.with_conditions(dimension.domain_conditions().iter().cloned()));
    }

    let guarded = symbolic_dimension(dimension, all_entries)?;
    let value = if !balanced {
        Expr::integer(0)
    } else {
        if entries.len() > 2 {
            return Err(HaarError::SymbolicMomentOrder);
        }
        let moment = BalancedLink::new(entries, conjugates)?.symbolic_moment();
        weingarten_expr(&moment, dimension)?
    };
    Ok(value.with_conditions(guarded.domain_conditions().iter().cloned()))
}

fn fixed_dimension(dimension: &Expr) -> Result<Option<usize>, HaarError> {
    let Some(value) = dimension.as_rational() else {
        return Ok(None);
    };
    if !value.is_positive() {
        return Err(HaarError::InvalidExtent("group dimension"));
    }
    Ok(Some(
        value
            .numer()
            .to_usize()
            .ok_or(HaarError::DimensionOutOfRange)?,
    ))
}

fn symbolic_dimension<'a>(
    dimension: &Expr,
    entries: impl Iterator<Item = &'a MatrixEntry>,
) -> Result<Expr, HaarError> {
    let minimum = Expr::integer(largest_index(entries).unwrap_or(0)) + Expr::integer(1);
    require_nonnegative(
        dimension - minimum,
        HaarError::InvalidExtent("group dimension for entry labels"),
    )
}

fn largest_index<'a>(entries: impl Iterator<Item = &'a MatrixEntry>) -> Option<usize> {
    entries.map(|&(row, col)| row.max(col)).max()
}

fn orthogonal_fourth(entries: &[MatrixEntry; 4], dimension: &Expr) -> Result<Expr, HaarError> {
    // The pair of row and column matchings has coset type (1,1) if equal, (2) otherwise.
    let pairings = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)];
    let (row, col, equal) =
        pairings
            .into_iter()
            .fold((0, 0, 0), |(row, col, equal), (a, b, c, d)| {
                let r = entries[a].0 == entries[b].0 && entries[c].0 == entries[d].0;
                let c = entries[a].1 == entries[b].1 && entries[c].1 == entries[d].1;
                (
                    row + usize::from(r),
                    col + usize::from(c),
                    equal + usize::from(r && c),
                )
            });
    if row == 0 || col == 0 {
        return Ok(Expr::integer(0));
    }
    let unequal = row * col - equal;
    let (a, b) = weighted_weingarten(&[1, 1], equal)?;
    let (c, d) = weighted_weingarten(&[2], unequal)?;
    let numerator = &a * &d + &b * &c;
    let denominator = b * d;
    // Cancel Wg poles before forming Expr, so E[O₀₀⁴] also specializes at N=1.
    let common = numerator.gcd(&denominator);
    let numerator = numerator
        .exact_quotient(&common)
        .expect("polynomial gcd divides numerator");
    let denominator = denominator
        .exact_quotient(&common)
        .expect("polynomial gcd divides denominator");
    ratio_expr(
        numerator.coefficients(),
        denominator.coefficients(),
        dimension,
    )
}

fn weighted_weingarten(
    coset: &[usize],
    count: usize,
) -> Result<(UniPolynomial, UniPolynomial), HaarError> {
    let weig = orthogonal_weingarten(coset)?;
    let count = BigRational::from_integer(count.into());
    Ok((
        weig.numerator().iter().map(|n| n * &count).collect(),
        weig.denominator().iter().cloned().collect(),
    ))
}

fn weingarten_expr(value: &DimensionRational, dimension: &Expr) -> Result<Expr, HaarError> {
    ratio_expr(value.numerator(), value.denominator(), dimension)
}

fn ratio_expr(
    numerator: &[BigRational],
    denominator: &[BigRational],
    dimension: &Expr,
) -> Result<Expr, HaarError> {
    let horner = |terms: &[BigRational]| {
        terms.iter().rev().fold(Expr::integer(0), |acc, term| {
            acc * dimension + Expr::from_normalized_rational(term.clone())
        })
    };
    Ok(horner(numerator) * Expr::pow(horner(denominator), -1)?)
}
