//! Exact cubic rotation groups, momentum stabilizers, and isotypic subduction.
//! The double cover is the binary octahedral group times an independent inversion;
//! a moving little group is the stabilizer of the actual momentum, not its star.
//! At nonzero momentum the double-covered axis, face diagonal, and body diagonal
//! groups are Dic4, Dic2, and Dic3. With one mirror the stabilizer is C4 (C2 single),
//! and without a mirror only the central C2 (C1 single) remains.
//! The dicyclic convention uses a principal rotation lift `a` and the first improper lift `x`
//! in element order; `B1` and `B2` send `a` to -1 and `x` to ±1 (even n) or ±i
//! (odd n). For C4, `F1` and `F2` send the first improper lift to +i and -i.

mod characters;
mod exact;
mod geometry;
mod interpolator;

use std::collections::BTreeMap;

use symrs_core::Expr;
use thiserror::Error;

use characters::{Irrep, characters};
use exact::Exact;
use geometry::Quaternion;

pub use geometry::CubicElement;
pub use interpolator::{LatticeInterpolator, MAX_PROJECTOR_DIMENSION};

/// Invalid representation or group argument.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum IrrepError {
    #[error("intrinsic parity must be +1 or -1, got {0}")]
    InvalidParity(i8),
    #[error("half-integer spin needs the double cover")]
    HalfSpinOnSingleCover,
    #[error("{0:?} is not an irrep of this group")]
    UnknownIrrep(String),
    #[error("element index {index} is out of range for order {order}")]
    ElementIndex { index: usize, order: usize },
    #[error("interpolator dimension (twice_spin + 1) * 3^derivatives does not fit in u64")]
    DimensionOverflow,
    #[error(
        "dense action or projector dimension {dimension} exceeds the limit {MAX_PROJECTOR_DIMENSION}"
    )]
    DenseDimensionLimit { dimension: u64 },
}

/// The exact single or double cover of a cubic momentum stabilizer.
#[derive(Clone, Debug)]
pub struct CubicGroup {
    momentum: [i64; 3],
    double_cover: bool,
    name: &'static str,
    elements: Vec<CubicElement>,
    irreps: Vec<Irrep>,
}

impl CubicGroup {
    /// Fixes `momentum` in integer lattice units. Zero selects the full cubic group.
    pub fn new(momentum: [i64; 3], double_cover: bool) -> Self {
        let lifts = Quaternion::canonical_lifts();
        let mut elements = Vec::new();
        let p = momentum.map(i128::from);
        for inverted in [false, true] {
            for &q in &lifts {
                let element = CubicElement { q, inverted };
                let image = element.rotation().map(|row| {
                    row.into_iter()
                        .zip(p)
                        .map(|(r, v)| i128::from(r) * v)
                        .sum::<i128>()
                });
                if image == p {
                    elements.push(element);
                    if double_cover {
                        elements.push(CubicElement {
                            q: q.negated(),
                            inverted,
                        });
                    }
                }
            }
        }
        let (name, irreps) = characters(&elements, momentum == [0; 3], double_cover);
        Self {
            momentum,
            double_cover,
            name,
            elements,
            irreps,
        }
    }

    /// Name of the selected group, including the cover where it changes the name.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Incoming integer lattice momentum used to define the stabilizer.
    pub fn momentum(&self) -> [i64; 3] {
        self.momentum
    }

    /// Whether the central lift of the identity is retained.
    pub fn double_cover(&self) -> bool {
        self.double_cover
    }

    /// Number of group elements.
    pub fn order(&self) -> usize {
        self.elements.len()
    }

    /// Elements in character and projector coefficient order; index zero is the identity.
    pub fn elements(&self) -> &[CubicElement] {
        &self.elements
    }

    /// Product `left * right` of two zero-based element indices (right acts first).
    pub fn multiply(&self, left: usize, right: usize) -> Result<usize, IrrepError> {
        let mut product = self.element(left)?.multiply(self.element(right)?);
        if !self.double_cover {
            product.q = product.q.canonical();
        }
        Ok(self
            .elements
            .iter()
            .position(|&e| e == product)
            .expect("closed stabilizer"))
    }

    /// Exact character values, one column per element rather than per conjugacy class.
    /// Rest-frame labels use `g`/`u` for even/odd inversion. Moving labels do not encode parity.
    pub fn character_table(&self) -> BTreeMap<&'static str, Vec<Expr>> {
        self.irreps
            .iter()
            .map(|irrep| {
                (
                    irrep.name,
                    irrep.values.iter().cloned().map(Exact::into_expr).collect(),
                )
            })
            .collect()
    }

    /// Dimensions indexed by the same irrep names as the character table.
    pub fn irrep_dimensions(&self) -> BTreeMap<&'static str, u8> {
        self.irreps
            .iter()
            .map(|irrep| (irrep.name, irrep.dimension))
            .collect()
    }

    /// Coefficients of the central isotypic idempotent `(d / |G|) sum_g chi(g)* g`.
    /// Coefficients are in element order and star denotes complex conjugation.
    /// This does not select irrep rows or multiplicity copies and is not a CG table.
    pub fn projector(&self, irrep: &str) -> Result<Vec<Expr>, IrrepError> {
        Ok(self
            .projection_terms(irrep)?
            .map(|(_, weight)| weight.into_expr())
            .collect())
    }

    fn element(&self, index: usize) -> Result<CubicElement, IrrepError> {
        self.elements
            .get(index)
            .copied()
            .ok_or(IrrepError::ElementIndex {
                index,
                order: self.order(),
            })
    }

    fn validate_spin(&self, twice_spin: u32) -> Result<(), IrrepError> {
        if !self.double_cover && !twice_spin.is_multiple_of(2) {
            Err(IrrepError::HalfSpinOnSingleCover)
        } else {
            Ok(())
        }
    }

    fn decompose(
        &self,
        character: impl FnMut(CubicElement) -> Exact,
    ) -> BTreeMap<&'static str, u64> {
        let character = self
            .elements
            .iter()
            .copied()
            .map(character)
            .collect::<Vec<_>>();
        self.irreps
            .iter()
            .filter_map(|irrep| {
                let mut product = Exact::default();
                for (a, b) in irrep.values.iter().zip(&character) {
                    product += &a.conjugate() * b;
                }
                let multiplicity = product
                    .scale(1, self.order() as i64)
                    .as_u64()
                    .expect("character multiplicity is a nonnegative integer");
                (multiplicity != 0).then_some((irrep.name, multiplicity))
            })
            .collect()
    }

    fn projection_terms(
        &self,
        name: &str,
    ) -> Result<impl Iterator<Item = (CubicElement, Exact)>, IrrepError> {
        let irrep = self
            .irreps
            .iter()
            .find(|irrep| irrep.name == name)
            .ok_or_else(|| IrrepError::UnknownIrrep(name.to_owned()))?;
        Ok(self
            .elements
            .iter()
            .copied()
            .zip(irrep.values.iter().map(|value| {
                value
                    .conjugate()
                    .scale(irrep.dimension, self.order() as i64)
            })))
    }
}

/// Restrict continuum spin `twice_spin / 2` with intrinsic parity `+1` or `-1`.
/// At nonzero momentum parity only determines the extension to reflections, not an irrep label.
pub fn subduce_spin(
    group: &CubicGroup,
    twice_spin: u32,
    parity: i8,
) -> Result<BTreeMap<&'static str, u64>, IrrepError> {
    LatticeInterpolator::new(twice_spin, parity, 0)?.subduce(group)
}

/// Matrix of the isotypic projector on a continuum spin/parity seed.
/// The column basis is the unnormalized symmetric-power monomial basis.
pub fn spin_projector(
    group: &CubicGroup,
    irrep: &str,
    twice_spin: u32,
    parity: i8,
) -> Result<Vec<Vec<Expr>>, IrrepError> {
    LatticeInterpolator::new(twice_spin, parity, 0)?.projector(group, irrep)
}

#[cfg(test)]
mod tests;
