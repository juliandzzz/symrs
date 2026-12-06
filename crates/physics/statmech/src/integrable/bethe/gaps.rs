use num_rational::BigRational;
use symrs_algebra::{AlgebraicNumber, AlgebraicNumberField};

use super::{BetheError, Momentum};

/// One six-site, three-magnon momentum block in cyclic gap coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GapSector {
    momentum: Momentum,
    gaps: Vec<[usize; 3]>,
    matching: Vec<Vec<AlgebraicNumber>>,
    energy: Vec<BigRational>,
}

impl GapSector {
    /// The coordinate momentum, fixing the multiplier `p` under site translation.
    pub fn momentum(&self) -> Momentum {
        self.momentum
    }

    /// The representative positive gaps, in the order of the matching rows and columns.
    /// For gaps `(a,b,c)`, translation covariance and cyclic relabeling are
    /// `ψ(x,x+a,x+a+b)=p^x v(a,b,c)` and `v(a,b,c)=p^a v(b,c,a)`.
    pub fn gap_basis(&self) -> &[[usize; 3]] {
        &self.gaps
    }

    /// The exact matrix in the contact-matching relation `E v = matching v`.
    /// Its number field generator is embedded as `exp(iπ/3)`, independently of the mode.
    pub fn matching_matrix(&self) -> &[Vec<AlgebraicNumber>] {
        &self.matching
    }

    /// Monic characteristic polynomial in the energy, in ascending degree order.
    /// Its roots give the energies with multiplicity; each wave is obtained
    /// from the nullspace of `E I − matching` at its energy.
    pub fn energy_polynomial(&self) -> &[BigRational] {
        &self.energy
    }
}

/// Solve the six-site, three-magnon sector at any rational XXZ anisotropy by
/// exact gap-coordinate matching. Returns all six momentum blocks.
///
/// An allowed hop transfers one unit between adjacent gaps. A unit gap forbids
/// a hop across it and changes the diagonal to `−2Δ` times the number of nonunit
/// gaps. Translation and cyclic relabeling close the recurrence on at most
/// four gap triples; their combined dimensions are `4+3+3+4+3+3 = 20`.
/// The fully alternating triple `(2,2,2)` occurs only when `p² = 1`.
/// This produces the full spectrum and exact coordinate eigenproblems, but
/// does **not** solve for individual rapidity roots of the Bethe equations.
///
/// # Errors
/// Returns an error on an exact algebraic field failure or if the resulting
/// characteristic polynomial violates the reflection/reality invariant.
pub fn six_site_gap_matching(delta: &BigRational) -> Result<Vec<GapSector>, BetheError> {
    let field = AlgebraicNumberField::new([1, -1, 1].map(Into::into).to_vec())?;
    let mut powers = vec![field.one()];
    let generator = field.generator();
    for i in 0..5 {
        powers.push(powers[i].multiply(&generator)?);
    }
    let diagonal = field.from_rational(delta * BigRational::from_integer((-2).into()));
    (0..6)
        .map(|mode| gap_sector(mode, &diagonal, &powers))
        .collect()
}

fn gap_sector(
    mode: usize,
    diagonal: &AlgebraicNumber,
    powers: &[AlgebraicNumber],
) -> Result<GapSector, BetheError> {
    let field = diagonal.field();
    let mut gaps = vec![[4, 1, 1], [3, 2, 1], [3, 1, 2]];
    if mode.is_multiple_of(3) {
        gaps.push([2, 2, 2]);
    }
    let mut matching = vec![vec![field.zero(); gaps.len()]; gaps.len()];
    for (row, &triple) in gaps.iter().enumerate() {
        let nonunit: i32 = triple.iter().map(|&gap| i32::from(gap > 1)).sum();
        matching[row][row] =
            diagonal.multiply(&field.from_rational(BigRational::from_integer(nonunit.into())))?;
        for particle in 0..3 {
            let before = (particle + 2) % 3;
            for (take, give, first_shift) in [(particle, before, 1), (before, particle, 5)] {
                if triple[take] == 1 {
                    continue;
                }
                let mut hopped = triple;
                hopped[take] -= 1;
                hopped[give] += 1;
                if let Some((column, offset)) = cyclic_representative(hopped, &gaps) {
                    let offset = offset + if particle == 0 { first_shift } else { 0 };
                    matching[row][column] =
                        matching[row][column].add(&powers[(mode * offset) % 6])?;
                }
            }
        }
    }
    // Reflection conjugates the momentum and the block, while the eigenvalues
    // are real by equivalence to a subspace of the Hermitian spin Hamiltonian.
    // The real subfield of Q(ζ₆) is Q.
    let energy = pencil_determinant(&matching, field, (1 << gaps.len()) - 1)?
        .into_iter()
        .map(|c| {
            c.as_rational()
                .cloned()
                .ok_or(BetheError::NonRationalGapCoefficient)
        })
        .collect::<Result<_, _>>()?;
    Ok(GapSector {
        momentum: Momentum::six_site(mode),
        gaps,
        matching,
        energy,
    })
}

fn cyclic_representative(mut gaps: [usize; 3], basis: &[[usize; 3]]) -> Option<(usize, usize)> {
    let mut offset = 0;
    for _ in 0..3 {
        if let Some(column) = basis.iter().position(|&triple| triple == gaps) {
            return Some((column, offset));
        }
        offset += gaps[0];
        gaps.rotate_left(1);
    }
    // Only the alternating orbit can be absent, when its amplitude is forced to zero.
    None
}

fn pencil_determinant(
    matrix: &[Vec<AlgebraicNumber>],
    field: &AlgebraicNumberField,
    columns: usize,
) -> Result<Vec<AlgebraicNumber>, BetheError> {
    if columns == 0 {
        return Ok(vec![field.one()]);
    }
    let remaining = columns.count_ones() as usize;
    let row = matrix.len() - remaining;
    let mut determinant = vec![field.zero(); remaining + 1];
    for (index, column) in (0..matrix.len())
        .filter(|&j| columns & (1 << j) != 0)
        .enumerate()
    {
        let minor = pencil_determinant(matrix, field, columns ^ (1 << column))?;
        let plus = index.is_multiple_of(2);
        for (i, c) in minor.iter().enumerate() {
            let constant = matrix[row][column].multiply(c)?;
            determinant[i] = if plus {
                determinant[i].subtract(&constant)?
            } else {
                determinant[i].add(&constant)?
            };
            if row == column {
                determinant[i + 1] = if plus {
                    determinant[i + 1].add(c)?
                } else {
                    determinant[i + 1].subtract(c)?
                };
            }
        }
    }
    Ok(determinant)
}
