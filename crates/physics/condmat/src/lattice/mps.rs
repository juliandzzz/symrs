//! Exact transfer contractions for a one-site uniform matrix product state.
//!
//! Physical operators use `(bra, ket)` matrix coordinates. Virtual pairs are
//! ordered `(ket, bra)`, so the ordinary transfer represents `X ↦ Σₛ Aˢ X Aˢ†`.
//! Periodic expectations are symbolic, including for states whose transfer
//! spectrum cannot be ordered. The thermodynamic limit requires an exactly
//! certified, simple, strictly dominant positive transfer eigenvalue.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::{
    GaussianRational, GaussianRationalError, SymbolicExprMatrix, SymbolicMatrixError,
    complex_conjugate, complex_expand, complex_im, complex_re,
};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError, ExprView, Symbol};
use thiserror::Error;

/// Invalid tensor network, unsupported spectral problem, or exact arithmetic failure.
#[derive(Debug, Error)]
pub enum MpsError {
    #[error("an MPS needs physical slices with the same nonzero square bond shape")]
    InvalidMpsShape,
    #[error(
        "an MPO site needs a nonempty rectangular grid of equally sized square physical operators"
    )]
    InvalidMpoShape,
    #[error("MPO physical dimension {actual} does not match the MPS dimension {expected}")]
    PhysicalDimension { expected: usize, actual: usize },
    #[error("the MPO needs matching adjacent virtual bonds and unit outer bonds")]
    MpoBondMismatch,
    #[error("a periodic chain of length {sites} cannot hold an MPO of length {support}")]
    PeriodicSupport { sites: usize, support: usize },
    #[error("two-point insertions need a positive site separation")]
    ZeroSeparation,
    #[error("tensor network dimension or span exceeds usize")]
    DimensionOverflow,
    #[error("the contraction has zero normalization")]
    ZeroNorm,
    #[error("cannot order transfer eigenvalue {0} exactly: it is not Gaussian rational")]
    UnorderedEigenvalue(Expr),
    #[error("the transfer does not have a simple, strictly dominant positive eigenvalue")]
    NoSimpleDominantEigenvalue,
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Gaussian(#[from] GaussianRationalError),
}

/// A uniform MPS specified by one square virtual matrix per physical basis state.
#[derive(Clone, Debug)]
pub struct UniformMps {
    ket: Vec<SymbolicExprMatrix>,
    bra: Vec<SymbolicExprMatrix>,
    transfer: SymbolicExprMatrix,
}

/// One MPO tensor, a grid of physical operators indexed by `(left bond, right bond)`.
#[derive(Clone, Debug)]
pub struct MpoSite {
    blocks: Vec<Vec<SymbolicExprMatrix>>,
}

/// The thermodynamic MPS with exact transfer fixed points.
#[derive(Clone, Debug)]
pub struct InfiniteMps<'a> {
    state: &'a UniformMps,
    left: SymbolicExprMatrix,
    right: SymbolicExprMatrix,
    overlap: Expr,
    leading: Expr,
    inverse_decay_squared: Option<BigRational>,
}

impl UniformMps {
    /// Builds the ordinary transfer from the physical slices and their entrywise conjugates.
    /// Unconstrained symbolic entries are not presumed real.
    pub fn new(ket: Vec<SymbolicExprMatrix>) -> Result<Self, MpsError> {
        let first = ket.first().ok_or(MpsError::InvalidMpsShape)?;
        let bond = first.rows();
        if bond == 0 || ket.iter().any(|slice| slice.shape() != (bond, bond)) {
            return Err(MpsError::InvalidMpsShape);
        }
        let bra = ket
            .iter()
            .map(|slice| {
                SymbolicExprMatrix::from_triplets(
                    bond,
                    bond,
                    slice
                        .iter_stored()
                        .map(|(i, j, value)| (i, j, complex_conjugate(value, None))),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let physical = (0..ket.len()).map(|s| (0, 0, s, s, Expr::integer(1)));
        let transfer = assemble_transfer(&ket, &bra, (1, 1), physical, [])?;
        Ok(Self { ket, bra, transfer })
    }

    /// Returns the ordinary double-layer transfer in the module's virtual-pair order.
    pub fn transfer_matrix(&self) -> &SymbolicExprMatrix {
        &self.transfer
    }

    /// Contracts the double-layer transfer with one MPO tensor, including its virtual bonds.
    pub fn mpo_transfer(&self, site: &MpoSite) -> Result<SymbolicExprMatrix, MpsError> {
        self.check_physical(&site.blocks[0][0])?;
        let blocks = site
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(a, row)| row.iter().enumerate().map(move |(b, op)| (a, b, op)));
        let physical = blocks.clone().flat_map(|(a, b, op)| {
            op.iter_stored()
                .map(move |(s, t, value)| (a, b, s, t, value.clone()))
        });
        let conditions = blocks.flat_map(|(_, _, op)| op.domain_conditions().iter().cloned());
        assemble_transfer(
            &self.ket,
            &self.bra,
            site.bond_shape(),
            physical,
            conditions,
        )
    }

    /// Evaluates a contiguous open-bond MPO on a periodic ring, divided by the ring norm.
    /// An empty MPO denotes the identity; symbolic denominators retain their nonzero guard.
    pub fn periodic_expectation(&self, sites: usize, mpo: &[MpoSite]) -> Result<Expr, MpsError> {
        if sites == 0 || mpo.len() > sites {
            return Err(MpsError::PeriodicSupport {
                sites,
                support: mpo.len(),
            });
        }
        let norm = self.transfer.pow(sites)?.trace()?;
        if mpo.is_empty() {
            return quotient(norm.clone(), norm);
        }
        let insertion = self.contract_mpo(mpo)?;
        let remainder = self.transfer.pow(sites - mpo.len())?;
        quotient(insertion.mul(&remainder)?.trace()?, norm)
    }

    /// Resolves the infinite-chain environment by exact eigenspectrum and nullspaces.
    ///
    /// The characteristic variable must not occur in the tensors. The matrix backend's
    /// default spectral limits apply, and its returned eigenvalues must be Gaussian rational.
    pub fn thermodynamic(&self, variable: &Symbol) -> Result<InfiniteMps<'_>, MpsError> {
        let (leading, inverse_decay_squared) = dominant_mode(&self.transfer, variable)?;
        let shifted = shift_diagonal(&self.transfer, &leading)?;
        let right = unique_nullvector(shifted.nullspace()?)?;
        let left = unique_nullvector(shifted.transpose()?.nullspace()?)?.transpose()?;
        let overlap = canonical_complex(left.mul(&right)?.trace()?);
        if overlap.is_zero() {
            return Err(MpsError::ZeroNorm);
        }
        Ok(InfiniteMps {
            state: self,
            left,
            right,
            overlap,
            leading,
            inverse_decay_squared,
        })
    }

    fn contract_mpo(&self, mpo: &[MpoSite]) -> Result<SymbolicExprMatrix, MpsError> {
        let Some((first, rest)) = mpo.split_first() else {
            return Ok(SymbolicExprMatrix::identity(self.transfer.rows())?);
        };
        if first.bond_shape().0 != 1
            || mpo.last().is_some_and(|last| last.bond_shape().1 != 1)
            || mpo
                .windows(2)
                .any(|sites| sites[0].bond_shape().1 != sites[1].bond_shape().0)
        {
            return Err(MpsError::MpoBondMismatch);
        }
        rest.iter()
            .try_fold(self.mpo_transfer(first)?, |product, site| {
                Ok(product.mul(&self.mpo_transfer(site)?)?)
            })
    }

    fn local_transfer(&self, op: &SymbolicExprMatrix) -> Result<SymbolicExprMatrix, MpsError> {
        self.check_physical(op)?;
        let physical = op
            .iter_stored()
            .map(|(s, t, value)| (0, 0, s, t, value.clone()));
        assemble_transfer(
            &self.ket,
            &self.bra,
            (1, 1),
            physical,
            op.domain_conditions().iter().cloned(),
        )
    }

    fn check_physical(&self, op: &SymbolicExprMatrix) -> Result<(), MpsError> {
        let expected = self.ket.len();
        let (rows, cols) = op.shape();
        if rows != cols {
            return Err(MpsError::InvalidMpoShape);
        }
        if rows != expected {
            return Err(MpsError::PhysicalDimension {
                expected,
                actual: rows,
            });
        }
        Ok(())
    }
}

impl MpoSite {
    /// Constructs a rectangular virtual grid of square, nonempty physical operators.
    pub fn new(blocks: Vec<Vec<SymbolicExprMatrix>>) -> Result<Self, MpsError> {
        let first = blocks.first().ok_or(MpsError::InvalidMpoShape)?;
        let physical = first.first().ok_or(MpsError::InvalidMpoShape)?.rows();
        if physical == 0
            || blocks.iter().any(|row| {
                row.len() != first.len()
                    || row
                        .iter()
                        .any(|block| block.shape() != (physical, physical))
            })
        {
            return Err(MpsError::InvalidMpoShape);
        }
        Ok(Self { blocks })
    }

    /// Number of left and right virtual bond indices, respectively.
    #[must_use]
    pub fn bond_shape(&self) -> (usize, usize) {
        (self.blocks.len(), self.blocks[0].len())
    }

    /// Number of physical basis states on the site.
    #[must_use]
    pub fn physical_dimension(&self) -> usize {
        self.blocks[0][0].rows()
    }
}

impl InfiniteMps<'_> {
    /// Evaluates a contiguous open-bond MPO in the thermodynamic limit.
    pub fn expectation(&self, mpo: &[MpoSite]) -> Result<Expr, MpsError> {
        self.expectation_transfer(&self.state.contract_mpo(mpo)?, mpo.len())
    }

    /// Evaluates `⟨left(0) right(separation)⟩`, without subtracting the disconnected part.
    pub fn two_point(
        &self,
        left: &SymbolicExprMatrix,
        right: &SymbolicExprMatrix,
        separation: usize,
    ) -> Result<Expr, MpsError> {
        let gap = separation.checked_sub(1).ok_or(MpsError::ZeroSeparation)?;
        let span = separation
            .checked_add(1)
            .ok_or(MpsError::DimensionOverflow)?;
        let left = self.state.local_transfer(left)?;
        let right = self.state.local_transfer(right)?;
        let insertion = left.mul(&self.state.transfer.pow(gap)?)?.mul(&right)?;
        self.expectation_transfer(&insertion, span)
    }

    /// Returns the longest transfer correlation length in site units, `1/log(λ₀/|λ₁|)`.
    /// Zero means all subleading eigenvalues vanish (including the bond-one case).
    /// Individual operators need not couple to the slowest decay mode.
    pub fn correlation_length(&self) -> Result<Expr, MpsError> {
        let conditions = self.leading.domain_conditions().iter().cloned();
        let Some(ratio) = &self.inverse_decay_squared else {
            return Ok(Expr::integer(0).with_conditions(conditions));
        };
        let ratio = Expr::from_normalized_rational(ratio.clone());
        let half = BigRational::new(1.into(), 2.into());
        let ratio = Expr::pow_rational(ratio, half)?;
        Ok(Expr::pow(symrs::ln(ratio), -1)?.with_conditions(conditions))
    }

    /// Returns the one-cut entanglement spectrum as squared Schmidt values with multiplicity.
    /// Values are the eigenvalues of `R L / tr(R L)`, including any zero modes.
    pub fn entanglement_spectrum(&self, variable: &Symbol) -> Result<Vec<(Expr, usize)>, MpsError> {
        let bond = self.state.ket[0].rows();
        let right = unvectorize(bond, &self.right, false)?;
        let left = unvectorize(bond, &self.left, true)?;
        let product = right.mul(&left)?;
        let inverse_overlap = Expr::pow(self.overlap.clone(), -1)?;
        Ok(scale_matrix(&product, &inverse_overlap)?.eigenvalues(variable)?)
    }

    fn expectation_transfer(
        &self,
        insertion: &SymbolicExprMatrix,
        span: usize,
    ) -> Result<Expr, MpsError> {
        let numerator = self.left.mul(insertion)?.mul(&self.right)?.trace()?;
        let denominator = Expr::mul([self.overlap.clone(), Expr::pow(self.leading.clone(), span)?]);
        quotient(numerator, denominator)
    }
}

/// The spin-1 AKLT state in the Cartesian basis `(x, y, z)`, with bond dimension two.
/// The three slices are `σˣ/√3`, `σʸ/√3`, `σᶻ/√3`.
pub fn aklt_mps() -> Result<UniformMps, MpsError> {
    let scale = Expr::pow_rational(Expr::integer(3), BigRational::new((-1).into(), 2.into()))?;
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let y = Expr::mul([scale.clone(), i]);
    UniformMps::new(vec![
        SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, scale.clone()), (1, 0, scale.clone())])?,
        SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, negate(y.clone())), (1, 0, y)])?,
        SymbolicExprMatrix::from_triplets(2, 2, [(0, 0, scale.clone()), (1, 1, negate(scale))])?,
    ])
}

/// The spin-1 `Sᶻ` operator in [`aklt_mps`]'s physical basis, with eigenvalues `-1, 0, 1`.
pub fn aklt_spin_z() -> Result<SymbolicExprMatrix, MpsError> {
    spin_one(2)
}

/// The two-site AKLT Hamiltonian `B + B²/3`, where `B = S₁·S₂` for spin-1 generators.
///
/// Its AKLT energy per bond is `-2/3`. The bare dot product has expectation
/// `-4/3` (per component `-4/9`), and the spin-2 projector `B/2 + B²/6 + I/3`
/// has zero AKLT energy. These are different Hamiltonian conventions.
pub fn aklt_bond_hamiltonian() -> Result<[MpoSite; 2], MpsError> {
    let spin = (0..3).map(spin_one).collect::<Result<Vec<_>, _>>()?;
    let third = Expr::rational(1, 3)?;
    let mut left = spin.clone();
    let mut right: Vec<_> = spin.iter().cloned().map(|op| vec![op]).collect();
    for a in &spin {
        for b in &spin {
            let product = a.mul(b)?;
            left.push(scale_matrix(&product, &third)?);
            right.push(vec![product]);
        }
    }
    Ok([MpoSite::new(vec![left])?, MpoSite::new(right)?])
}

fn spin_one(axis: usize) -> Result<SymbolicExprMatrix, MpsError> {
    let b = (axis + 1) % 3;
    let c = (axis + 2) % 3;
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    Ok(SymbolicExprMatrix::from_triplets(
        3,
        3,
        [(b, c, negate(i.clone())), (c, b, i)],
    )?)
}

fn scale_matrix(
    matrix: &SymbolicExprMatrix,
    scalar: &Expr,
) -> Result<SymbolicExprMatrix, MpsError> {
    let entries = matrix.iter_stored().map(|(i, j, entry)| {
        (
            i,
            j,
            canonical_complex(Expr::mul([scalar.clone(), entry.clone()])),
        )
    });
    let guards = matrix
        .domain_conditions()
        .iter()
        .chain(scalar.domain_conditions());
    Ok(SymbolicExprMatrix::from_triplets(
        matrix.rows(),
        matrix.columns(),
        entries.chain(guarded_zero(guards.cloned())),
    )?)
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn assemble_transfer(
    ket: &[SymbolicExprMatrix],
    bra: &[SymbolicExprMatrix],
    mpo_bonds: (usize, usize),
    physical: impl Iterator<Item = (usize, usize, usize, usize, Expr)>,
    operator_conditions: impl IntoIterator<Item = DomainCondition>,
) -> Result<SymbolicExprMatrix, MpsError> {
    let bond = ket[0].rows();
    let pair_dim = bond.checked_mul(bond).ok_or(MpsError::DimensionOverflow)?;
    let rows = mpo_bonds
        .0
        .checked_mul(pair_dim)
        .ok_or(MpsError::DimensionOverflow)?;
    let cols = mpo_bonds
        .1
        .checked_mul(pair_dim)
        .ok_or(MpsError::DimensionOverflow)?;
    let entries = physical.flat_map(|(a, b, s, t, op)| {
        ket[t].iter_stored().flat_map(move |(i, j, value)| {
            let op = op.clone();
            bra[s].iter_stored().map(move |(k, l, conjugated)| {
                let row = a * pair_dim + i * bond + k;
                let col = b * pair_dim + j * bond + l;
                let entry =
                    canonical_complex(Expr::mul([op.clone(), value.clone(), conjugated.clone()]));
                (row, col, entry)
            })
        })
    });
    let conditions = ket
        .iter()
        .chain(bra)
        .flat_map(|m| m.domain_conditions().iter().cloned());
    Ok(SymbolicExprMatrix::from_triplets(
        rows,
        cols,
        entries.chain(guarded_zero(conditions.chain(operator_conditions))),
    )?)
}

fn guarded_zero(
    conditions: impl IntoIterator<Item = DomainCondition>,
) -> Option<(usize, usize, Expr)> {
    let expr = Expr::integer(0).with_conditions(conditions);
    (!expr.domain_conditions().is_empty()).then_some((0, 0, expr))
}

fn canonical_complex(expr: Expr) -> Expr {
    if expr.subexprs().any(|node| {
        matches!(node.view(), ExprView::Function { function, args: [] } if function.name() == ExactConstant::ImaginaryUnit.name())
    }) {
        complex_expand(&expr, None)
    } else {
        expr
    }
}

fn quotient(numerator: Expr, denominator: Expr) -> Result<Expr, MpsError> {
    let equal_values = numerator == denominator;
    let denominator = canonical_complex(denominator);
    if denominator.is_zero() {
        return Err(MpsError::ZeroNorm);
    }
    if equal_values {
        return Ok(Expr::pow(denominator, 0)?);
    }
    Ok(canonical_complex(Expr::mul([
        numerator,
        Expr::pow(denominator, -1)?,
    ])))
}

fn dominant_mode(
    matrix: &SymbolicExprMatrix,
    variable: &Symbol,
) -> Result<(Expr, Option<BigRational>), MpsError> {
    let spectrum = matrix.eigenvalues(variable)?;
    let mut modes = spectrum
        .iter()
        .map(|(root, count)| {
            let value = gaussian_eigenvalue(root)?;
            Ok((value.norm_squared(), root, *count, value))
        })
        .collect::<Result<Vec<_>, MpsError>>()?;
    modes.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let Some((radius, root, 1, value)) = modes.first() else {
        return Err(MpsError::NoSimpleDominantEigenvalue);
    };
    let Some(leading) = value.as_rational().filter(|value| value.is_positive()) else {
        return Err(MpsError::NoSimpleDominantEigenvalue);
    };
    let subleading = modes.get(1).map(|mode| &mode.0);
    if subleading == Some(radius) {
        return Err(MpsError::NoSimpleDominantEigenvalue);
    }
    let ratio = subleading
        .filter(|value| !value.is_zero())
        .map(|value| radius / value);
    let leading = Expr::from_normalized_rational(leading.clone())
        .with_conditions(root.domain_conditions().iter().cloned());
    Ok((leading, ratio))
}

fn gaussian_eigenvalue(root: &Expr) -> Result<GaussianRational, MpsError> {
    let real = complex_re(root, None);
    let imaginary = complex_im(root, None);
    match (real.as_rational(), imaginary.as_rational()) {
        (Some(real), Some(imaginary)) => {
            Ok(GaussianRational::new(real.clone(), imaginary.clone())?)
        }
        _ => Err(MpsError::UnorderedEigenvalue(root.clone())),
    }
}

fn shift_diagonal(
    matrix: &SymbolicExprMatrix,
    eigenvalue: &Expr,
) -> Result<SymbolicExprMatrix, MpsError> {
    let negative = Expr::mul([Expr::integer(-1), eigenvalue.clone()]);
    let diagonal = (0..matrix.rows()).map(|i| (i, i, negative.clone()));
    let entries = matrix
        .iter_stored()
        .map(|(i, j, expr)| (i, j, expr.clone()));
    Ok(SymbolicExprMatrix::from_triplets(
        matrix.rows(),
        matrix.columns(),
        entries
            .chain(diagonal)
            .chain(guarded_zero(matrix.domain_conditions().iter().cloned())),
    )?)
}

fn unique_nullvector(mut basis: Vec<SymbolicExprMatrix>) -> Result<SymbolicExprMatrix, MpsError> {
    match basis.pop() {
        Some(vector) if basis.is_empty() => Ok(vector),
        _ => Err(MpsError::NoSimpleDominantEigenvalue),
    }
}

fn unvectorize(
    bond: usize,
    vector: &SymbolicExprMatrix,
    from_left: bool,
) -> Result<SymbolicExprMatrix, MpsError> {
    let entries = vector.iter_stored().map(|(row, col, value)| {
        // The left functional is tr(L X), so its coordinate pair stores L transposed.
        let (i, j) = if from_left {
            (col % bond, col / bond)
        } else {
            (row / bond, row % bond)
        };
        (i, j, value.clone())
    });
    Ok(SymbolicExprMatrix::from_triplets(
        bond,
        bond,
        entries.chain(guarded_zero(vector.domain_conditions().iter().cloned())),
    )?)
}

#[cfg(test)]
#[path = "mps_tests.rs"]
mod tests;
