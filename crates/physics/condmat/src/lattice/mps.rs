//! Exact transfer contractions for a one-site uniform matrix product state.
//!
//! Physical operators use `(bra, ket)` matrix coordinates. Virtual pairs are
//! ordered `(ket, bra)`, so the ordinary transfer represents `X ↦ Σₛ Aˢ X Aˢ†`.
//! Periodic expectations are symbolic, including for states whose transfer
//! spectrum cannot be ordered. The thermodynamic limit requires an exactly
//! certified, simple, strictly dominant positive transfer eigenvalue.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::{
    AlgebraicExpressionRootError, RealAlgebraicError, SymbolicMatrixError,
    evaluate_real_algebraic_expression,
};
use symrs::simplification::{complex_conjugate, complex_expand, complex_im, complex_re};
use symrs::{RealAlgebraic, SymbolicExprMatrix};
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
    #[error("cannot certify the modulus of transfer eigenvalue {0} exactly")]
    UnorderedEigenvalue(Expr, #[source] Box<AlgebraicExpressionRootError>),
    #[error("the transfer does not have a simple, strictly dominant positive eigenvalue")]
    NoSimpleDominantEigenvalue,
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    AlgebraicComparison(#[from] RealAlgebraicError),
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
    inverse_decay_squared: Option<Expr>,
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
    /// default spectral limits apply. Moduli must be certifiable from rational or
    /// closed radical Cartesian components; a nonrational leading mode also requires
    /// exact eigenspaces over its coefficient field.
    pub fn thermodynamic(&self, variable: &Symbol) -> Result<InfiniteMps<'_>, MpsError> {
        let (leading, inverse_decay_squared) = dominant_mode(&self.transfer, variable)?;
        let right = transfer_fixed_point(&self.transfer, &leading)?;
        let left = transfer_fixed_point(&self.transfer.transpose()?, &leading)?.transpose()?;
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
        let Some(ratio_squared) = &self.inverse_decay_squared else {
            return Ok(Expr::integer(0).with_conditions(conditions));
        };
        let half = BigRational::new(1.into(), 2.into());
        let ratio = Expr::pow_rational(ratio_squared.clone(), half)?;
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
        let mut result = Expr::integer(1);
        for condition in denominator.domain_conditions() {
            result = result.with_domain_condition(condition.clone());
        }
        if denominator.as_rational().is_none() {
            result = result
                .with_domain_condition(DomainCondition::NonZero(denominator.without_conditions()));
        }
        return Ok(result);
    }
    Ok(canonical_complex(Expr::mul([
        numerator,
        Expr::pow(denominator, -1)?,
    ])))
}

fn dominant_mode(
    matrix: &SymbolicExprMatrix,
    variable: &Symbol,
) -> Result<(Expr, Option<Expr>), MpsError> {
    let mut leading: Option<TransferMode> = None;
    let mut second: Option<TransferMode> = None;
    for (root, multiplicity) in matrix.eigenvalues(variable)? {
        let mode = TransferMode::new(root, multiplicity)?;
        if let Some(first) = &leading {
            if mode.squared_radius.compare(&first.squared_radius)? == Ordering::Greater {
                second = leading.replace(mode);
            } else if let Some(runner_up) = &second {
                if mode.squared_radius.compare(&runner_up.squared_radius)? == Ordering::Greater {
                    second = Some(mode);
                }
            } else {
                second = Some(mode);
            }
        } else {
            leading = Some(mode);
        }
    }
    let leading = leading.ok_or(MpsError::NoSimpleDominantEigenvalue)?;
    if leading.multiplicity != 1 || !complex_im(&leading.root, None).is_zero() {
        return Err(MpsError::NoSimpleDominantEigenvalue);
    }
    let leading_root = complex_re(&leading.root, None);
    let positive = if let Some(rational) = leading_root.as_rational() {
        rational.is_positive()
    } else {
        let real = ordered_algebraic(&leading_root, &leading.root)?;
        let zero = RealAlgebraic::from_rational(BigRational::zero())?;
        real.compare(&zero)? == Ordering::Greater
    };
    if !positive {
        return Err(MpsError::NoSimpleDominantEigenvalue);
    }
    let inverse_decay_squared = if let Some(second) = second {
        if leading.squared_radius.compare(&second.squared_radius)? == Ordering::Equal {
            return Err(MpsError::NoSimpleDominantEigenvalue);
        }
        if second.squared_radius.is_zero() {
            None
        } else {
            Some(leading.squared_modulus.div(&second.squared_modulus)?)
        }
    } else {
        None
    };
    Ok((leading_root, inverse_decay_squared))
}

struct TransferMode {
    root: Expr,
    multiplicity: usize,
    squared_modulus: Expr,
    squared_radius: RealAlgebraic,
}

impl TransferMode {
    fn new(root: Expr, multiplicity: usize) -> Result<Self, MpsError> {
        let real = complex_re(&root, None);
        let imaginary = complex_im(&root, None);
        let squared_modulus = &real * &real + &imaginary * &imaginary;
        let squared_radius = if let Some(rational) = squared_modulus.as_rational() {
            RealAlgebraic::from_rational(rational.clone())?
        } else {
            ordered_algebraic(&squared_modulus, &root)?
        };
        Ok(Self {
            root,
            multiplicity,
            squared_modulus,
            squared_radius,
        })
    }
}

fn ordered_algebraic(value: &Expr, eigenvalue: &Expr) -> Result<RealAlgebraic, MpsError> {
    evaluate_real_algebraic_expression(value)
        .map_err(|source| MpsError::UnorderedEigenvalue(eigenvalue.clone(), Box::new(source)))
}

fn transfer_fixed_point(
    matrix: &SymbolicExprMatrix,
    eigenvalue: &Expr,
) -> Result<SymbolicExprMatrix, MpsError> {
    if eigenvalue.as_rational().is_some() {
        return unique_nullvector(shift_diagonal(matrix, eigenvalue)?.nullspace()?);
    }
    let target = ordered_algebraic(eigenvalue, eigenvalue)?;
    for (root, _, basis) in matrix.eigenvectors()? {
        if complex_im(&root, None).is_zero() {
            let value = ordered_algebraic(&complex_re(&root, None), &root)?;
            if value.compare(&target)? == Ordering::Equal {
                return unique_nullvector(basis);
            }
        }
    }
    Err(MpsError::NoSimpleDominantEigenvalue)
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
mod tests {
    use super::*;

    #[test]
    fn aklt_transfer_has_one_fixed_point_and_three_equal_decay_modes() {
        let state = aklt_mps().unwrap();
        let lambda = Symbol::new("lambda");
        let spectrum = state.transfer_matrix().eigenvalues(&lambda).unwrap();
        assert_eq!(spectrum.len(), 2);
        assert!(spectrum.contains(&(Expr::integer(1), 1)));
        assert!(spectrum.contains(&(Expr::rational(-1, 3).unwrap(), 3)));
        let infinite = state.thermodynamic(&lambda).unwrap();
        assert_eq!(
            infinite.correlation_length().unwrap(),
            Expr::pow(symrs::ln(Expr::integer(3)), -1).unwrap(),
        );
        assert_eq!(
            infinite.entanglement_spectrum(&lambda).unwrap(),
            vec![(Expr::rational(1, 2).unwrap(), 2)],
        );
    }

    #[test]
    fn aklt_spin_correlations_follow_the_alternating_transfer_mode() {
        let state = aklt_mps().unwrap();
        let infinite = state.thermodynamic(&Symbol::new("lambda")).unwrap();
        let sz = aklt_spin_z().unwrap();
        let sz_mpo = MpoSite::new(vec![vec![sz.clone()]]).unwrap();
        assert_eq!(infinite.expectation(&[sz_mpo]).unwrap(), Expr::integer(0));
        for r in 1..=7 {
            let prefactor = Expr::rational(4, 3).unwrap();
            let decay = Expr::pow(Expr::rational(-1, 3).unwrap(), r).unwrap();
            assert_eq!(
                infinite.two_point(&sz, &sz, r).unwrap(),
                Expr::mul([prefactor, decay]),
                "separation {r}",
            );
        }
    }

    #[test]
    fn aklt_shifted_energy_is_not_the_bare_dot_product() {
        let state = aklt_mps().unwrap();
        let infinite = state.thermodynamic(&Symbol::new("lambda")).unwrap();
        let h = aklt_bond_hamiltonian().unwrap();
        assert_eq!(
            infinite.expectation(&h).unwrap(),
            Expr::rational(-2, 3).unwrap()
        );
        let dot = Expr::add((0..3).map(|axis| {
            let spin = spin_one(axis).unwrap();
            infinite.two_point(&spin, &spin, 1).unwrap()
        }));
        assert_eq!(dot, Expr::rational(-4, 3).unwrap());
        assert_eq!(
            state.periodic_expectation(5, &h).unwrap(),
            Expr::rational(-2, 3).unwrap()
        );
    }

    #[test]
    fn nonhermitian_insertion_preserves_the_physical_index_order() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let state = UniformMps::new(vec![scalar(Expr::integer(1)), scalar(i.clone())]).unwrap();
        let operator = SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, Expr::integer(1))]).unwrap();
        let mpo = [MpoSite::new(vec![vec![operator]]).unwrap()];
        let expected = Expr::mul([Expr::rational(1, 2).unwrap(), i]);
        assert_eq!(state.periodic_expectation(3, &mpo).unwrap(), expected);
        let infinite = state.thermodynamic(&Symbol::new("lambda")).unwrap();
        assert_eq!(infinite.expectation(&mpo).unwrap(), expected);
        assert_eq!(infinite.correlation_length().unwrap(), Expr::integer(0));
    }

    #[test]
    fn periodic_expectation_keeps_unknown_conjugates_and_denominator_guards() {
        let z = Expr::symbol("z");
        let state = UniformMps::new(vec![scalar(z.clone())]).unwrap();
        let norm = Expr::mul([z.clone(), Expr::apply("Conjugate", [z])]);
        assert_eq!(state.transfer_matrix().entry(0, 0).unwrap(), norm);
        assert_eq!(
            state.periodic_expectation(1, &[]).unwrap(),
            Expr::integer(1).with_domain_condition(DomainCondition::NonZero(norm)),
        );
        assert!(matches!(
            state.thermodynamic(&Symbol::new("lambda")),
            Err(MpsError::UnorderedEigenvalue(..)),
        ));
    }

    #[test]
    fn zero_matrix_entries_do_not_discard_source_domain_conditions() {
        let condition = DomainCondition::NonZero(Expr::symbol("a"));
        let state = UniformMps::new(vec![scalar(Expr::integer(1))]).unwrap();
        let operator = scalar(Expr::integer(0).with_domain_condition(condition.clone()));
        let mpo = [MpoSite::new(vec![vec![operator]]).unwrap()];
        assert_eq!(
            state.periodic_expectation(4, &mpo).unwrap(),
            Expr::integer(0).with_domain_condition(condition),
        );
    }

    #[test]
    fn rejects_nonprimitive_transfer_and_invalid_network_shapes() {
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let p0 = SymbolicExprMatrix::from_triplets(2, 2, [(0, 0, one.clone())]).unwrap();
        let p1 = SymbolicExprMatrix::from_triplets(2, 2, [(1, 1, one.clone())]).unwrap();
        let state = UniformMps::new(vec![p0.clone(), p1.clone()]).unwrap();
        assert!(matches!(
            state.thermodynamic(&Symbol::new("lambda")),
            Err(MpsError::NoSimpleDominantEigenvalue),
        ));
        assert!(matches!(
            UniformMps::new(vec![]),
            Err(MpsError::InvalidMpsShape)
        ));
        assert!(matches!(
            UniformMps::new(vec![p0.clone(), scalar(one.clone())]),
            Err(MpsError::InvalidMpsShape),
        ));
        assert!(matches!(
            MpoSite::new(vec![vec![]]),
            Err(MpsError::InvalidMpoShape)
        ));
        let open = MpoSite::new(vec![vec![p0, p1]]).unwrap();
        assert!(matches!(
            state.periodic_expectation(2, &[open]),
            Err(MpsError::MpoBondMismatch)
        ));
        let local = MpoSite::new(vec![vec![scalar(one)]]).unwrap();
        assert!(matches!(
            state.periodic_expectation(1, &[local]),
            Err(MpsError::PhysicalDimension { .. })
        ));
        assert!(matches!(
            state.periodic_expectation(0, &[]),
            Err(MpsError::PeriodicSupport { .. })
        ));
        let zero = UniformMps::new(vec![scalar(zero)]).unwrap();
        assert!(matches!(
            zero.periodic_expectation(1, &[]),
            Err(MpsError::ZeroNorm)
        ));
    }

    #[test]
    fn noncanonical_fixed_points_set_the_norm_and_schmidt_weights() {
        let ket = [(0, 0, 1), (0, 1, 2), (1, 0, 1), (1, 1, 2)]
            .into_iter()
            .map(|(i, j, value)| {
                SymbolicExprMatrix::from_triplets(2, 2, [(i, j, Expr::integer(value))]).unwrap()
            })
            .collect();
        let state = UniformMps::new(ket).unwrap();
        let variable = Symbol::new("lambda");
        let infinite = state.thermodynamic(&variable).unwrap();
        let spectrum = infinite.entanglement_spectrum(&variable).unwrap();
        assert_eq!(spectrum.len(), 2);
        assert!(spectrum.contains(&(Expr::rational(1, 5).unwrap(), 1)));
        assert!(spectrum.contains(&(Expr::rational(4, 5).unwrap(), 1)));
        assert_eq!(infinite.correlation_length().unwrap(), Expr::integer(0));
        let projector =
            SymbolicExprMatrix::from_triplets(4, 4, [(0, 0, Expr::integer(1))]).unwrap();
        let symbol = [MpoSite::new(vec![vec![projector]]).unwrap()];
        assert_eq!(
            infinite.expectation(&symbol).unwrap(),
            Expr::rational(1, 25).unwrap()
        );
        assert_eq!(
            state.periodic_expectation(5, &symbol).unwrap(),
            Expr::rational(1, 25).unwrap()
        );
    }

    #[test]
    fn oscillatory_subleading_modes_are_ordered_by_exact_modulus() {
        let mut ket: Vec<_> = (0..2)
            .flat_map(|i| (0..2).map(move |j| (i, j)))
            .map(|(i, j)| {
                SymbolicExprMatrix::from_triplets(2, 2, [(i, j, Expr::integer(1))]).unwrap()
            })
            .collect();
        let rotation = SymbolicExprMatrix::from_rows(vec![
            vec![Expr::integer(1), Expr::integer(-1)],
            vec![Expr::integer(1), Expr::integer(1)],
        ])
        .unwrap();
        ket.push(rotation);
        let state = UniformMps::new(ket).unwrap();
        let variable = Symbol::new("lambda");
        let spectrum = state.transfer_matrix().eigenvalues(&variable).unwrap();
        let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        assert!(spectrum.contains(&(Expr::mul([Expr::integer(2), imaginary.clone()]), 1)));
        assert!(spectrum.contains(&(Expr::mul([Expr::integer(-2), imaginary]), 1)));
        assert_eq!(
            state
                .thermodynamic(&variable)
                .unwrap()
                .correlation_length()
                .unwrap(),
            Expr::pow(symrs::ln(Expr::integer(2)), -1).unwrap(),
        );
    }

    #[test]
    fn algebraic_transfer_modes_certify_the_dominant_environment_and_decay() {
        let input = |entries: [[i64; 2]; 2]| {
            SymbolicExprMatrix::from_rows(
                entries.map(|row| row.map(Expr::integer).to_vec()).to_vec(),
            )
            .unwrap()
        };
        let state =
            UniformMps::new(vec![input([[1, 1], [0, 0]]), input([[0, 0], [1, 0]])]).unwrap();
        let infinite = state.thermodynamic(&Symbol::new("lambda")).unwrap();
        let length = infinite.correlation_length().unwrap();
        let ExprView::Pow { base, exponent } = length.view() else {
            panic!("expected reciprocal of the logarithm");
        };
        assert_eq!(*exponent, (-1).into());
        let ExprView::Function {
            function,
            args: [argument],
        } = base.view()
        else {
            panic!("expected a logarithm");
        };
        assert_eq!(function.name(), "log");
        let actual = evaluate_real_algebraic_expression(argument).unwrap();
        let half = BigRational::new(1.into(), 2.into());
        let sqrt5 = Expr::pow_rational(Expr::integer(5), half).unwrap();
        let phi = (Expr::integer(1) + sqrt5).div(&Expr::integer(2)).unwrap();
        let expected = evaluate_real_algebraic_expression(&(&phi * &phi)).unwrap();
        assert!(actual.equals(&expected).unwrap());

        let transfer = state.transfer_matrix();
        let applied = transfer.mul(&infinite.right).unwrap();
        let applied_left = infinite.left.mul(transfer).unwrap();
        for index in 0..transfer.rows() {
            for (computed, vector) in [
                (applied.entry(index, 0), infinite.right.entry(index, 0)),
                (applied_left.entry(0, index), infinite.left.entry(0, index)),
            ] {
                let residual = computed.unwrap() - &infinite.leading * vector.unwrap();
                assert!(
                    evaluate_real_algebraic_expression(&residual)
                        .unwrap()
                        .is_zero()
                );
            }
        }
    }

    fn scalar(value: Expr) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_triplets(1, 1, [(0, 0, value)]).unwrap()
    }
}
