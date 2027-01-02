//! Built-in symbol attributes, namespace-aware symbol metadata, and
//! attribute-driven expression canonicalization.

mod canonicalize;
mod registry;

pub use canonicalize::canonicalize_attributes;
pub use registry::SymbolRegistry;

use std::{
    fmt,
    iter::{FromIterator, FusedIterator},
    ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign},
};

/// A built-in property attached to a registered symbol or function head.
///
/// The symmetry attributes ([`Self::Symmetric`], [`Self::Antisymmetric`], and
/// [`Self::Cyclesymmetric`]) are mutually exclusive in a well-formed symbol
/// declaration. [`SymbolAttributes`] is a plain set and preserves any
/// combination that is explicitly constructed; the registry does not silently
/// rewrite declarations.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SymbolAttribute {
    /// Function arguments are sorted into canonical order.
    Symmetric,
    /// Function arguments are sorted and a sign is recorded for each swap;
    /// repeated arguments make the application zero.
    Antisymmetric,
    /// Function arguments are canonicalized up to cyclic rotations.
    Cyclesymmetric,
    /// Nested applications of the same head are flattened.
    Flat,
    /// The function is multilinear in each argument.
    Linear,
    /// The symbol may be moved out of linear functions.
    Scalar,
    /// Expressions containing the symbol are assumed real.
    Real,
    /// Expressions containing the symbol are assumed integer.
    Integer,
    /// Expressions containing the symbol are assumed positive.
    Positive,
}

impl SymbolAttribute {
    /// Every attribute, in declaration order.
    pub const ALL: [Self; 9] = [
        Self::Symmetric,
        Self::Antisymmetric,
        Self::Cyclesymmetric,
        Self::Flat,
        Self::Linear,
        Self::Scalar,
        Self::Real,
        Self::Integer,
        Self::Positive,
    ];

    /// Returns the stable attribute name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Symmetric => "Symmetric",
            Self::Antisymmetric => "Antisymmetric",
            Self::Cyclesymmetric => "Cyclesymmetric",
            Self::Flat => "Flat",
            Self::Linear => "Linear",
            Self::Scalar => "Scalar",
            Self::Real => "Real",
            Self::Integer => "Integer",
            Self::Positive => "Positive",
        }
    }

    const fn mask(self) -> u16 {
        1u16 << (self as u16)
    }
}

impl fmt::Display for SymbolAttribute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A copyable set of [`SymbolAttribute`] flags.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SymbolAttributes(u16);

impl SymbolAttributes {
    /// The empty attribute set.
    pub const NONE: Self = Self(0);

    /// The set containing every attribute.
    pub const ALL: Self = Self((1u16 << 9) - 1);

    /// Creates an empty attribute set.
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// Returns true when `attribute` is present.
    pub const fn contains(self, attribute: SymbolAttribute) -> bool {
        self.0 & attribute.mask() != 0
    }

    /// Returns true when every attribute in `other` is present.
    pub const fn contains_all(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Adds `attribute` to the set.
    pub const fn insert(&mut self, attribute: SymbolAttribute) {
        self.0 |= attribute.mask();
    }

    /// Removes `attribute` from the set.
    pub const fn remove(&mut self, attribute: SymbolAttribute) {
        self.0 &= !attribute.mask();
    }

    /// Returns the union of both sets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of both sets.
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns true when no attribute is present.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether a function carrying these attributes may change its argument
    /// structure or order. Scalar flags alone only affect linear applications.
    pub const fn has_structural(&self) -> bool {
        self.contains(SymbolAttribute::Flat)
            || self.contains(SymbolAttribute::Linear)
            || self.contains(SymbolAttribute::Symmetric)
            || self.contains(SymbolAttribute::Antisymmetric)
            || self.contains(SymbolAttribute::Cyclesymmetric)
    }

    /// Iterates over the attributes present in declaration order.
    pub fn iter(self) -> SymbolAttributesIter {
        SymbolAttributesIter {
            bits: self.0,
            index: 0,
        }
    }
}

/// Exact-size iterator over the attributes present in a [`SymbolAttributes`] set.
#[derive(Clone, Debug)]
pub struct SymbolAttributesIter {
    bits: u16,
    index: usize,
}

impl Iterator for SymbolAttributesIter {
    type Item = SymbolAttribute;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(&attribute) = SymbolAttribute::ALL.get(self.index) {
            self.index += 1;
            let mask = attribute.mask();
            if self.bits & mask != 0 {
                self.bits &= !mask;
                return Some(attribute);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.bits.count_ones() as usize;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for SymbolAttributesIter {}
impl FusedIterator for SymbolAttributesIter {}

impl IntoIterator for SymbolAttributes {
    type Item = SymbolAttribute;
    type IntoIter = SymbolAttributesIter;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for &SymbolAttributes {
    type Item = SymbolAttribute;
    type IntoIter = SymbolAttributesIter;

    fn into_iter(self) -> Self::IntoIter {
        (*self).iter()
    }
}

impl From<SymbolAttribute> for SymbolAttributes {
    fn from(attribute: SymbolAttribute) -> Self {
        let mut attributes = Self::empty();
        attributes.insert(attribute);
        attributes
    }
}

impl<const N: usize> From<[SymbolAttribute; N]> for SymbolAttributes {
    fn from(attributes: [SymbolAttribute; N]) -> Self {
        attributes.into_iter().collect()
    }
}

impl From<&[SymbolAttribute]> for SymbolAttributes {
    fn from(attributes: &[SymbolAttribute]) -> Self {
        attributes.iter().copied().collect()
    }
}

impl From<Vec<SymbolAttribute>> for SymbolAttributes {
    fn from(attributes: Vec<SymbolAttribute>) -> Self {
        attributes.into_iter().collect()
    }
}

impl FromIterator<SymbolAttribute> for SymbolAttributes {
    fn from_iter<T: IntoIterator<Item = SymbolAttribute>>(iter: T) -> Self {
        let mut attributes = Self::empty();
        for attribute in iter {
            attributes.insert(attribute);
        }
        attributes
    }
}

impl Extend<SymbolAttribute> for SymbolAttributes {
    fn extend<T: IntoIterator<Item = SymbolAttribute>>(&mut self, iter: T) {
        for attribute in iter {
            self.insert(attribute);
        }
    }
}

impl BitOr for SymbolAttribute {
    type Output = SymbolAttributes;

    fn bitor(self, rhs: Self) -> SymbolAttributes {
        SymbolAttributes::from(self).union(SymbolAttributes::from(rhs))
    }
}

impl BitOr for SymbolAttributes {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl BitOr<SymbolAttribute> for SymbolAttributes {
    type Output = Self;

    fn bitor(self, rhs: SymbolAttribute) -> Self {
        self.union(SymbolAttributes::from(rhs))
    }
}

impl BitAnd for SymbolAttributes {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

impl BitAndAssign for SymbolAttributes {
    fn bitand_assign(&mut self, rhs: Self) {
        *self = self.intersection(rhs);
    }
}

impl BitAnd<SymbolAttribute> for SymbolAttributes {
    type Output = Self;

    fn bitand(self, rhs: SymbolAttribute) -> Self {
        self.intersection(SymbolAttributes::from(rhs))
    }
}

impl BitAndAssign<SymbolAttribute> for SymbolAttributes {
    fn bitand_assign(&mut self, rhs: SymbolAttribute) {
        *self = self.intersection(SymbolAttributes::from(rhs));
    }
}

impl BitOrAssign for SymbolAttributes {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.union(rhs);
    }
}

impl BitOrAssign<SymbolAttribute> for SymbolAttributes {
    fn bitor_assign(&mut self, rhs: SymbolAttribute) {
        self.insert(rhs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes_are_a_copyable_set_with_bit_or_composition() {
        let attributes = SymbolAttribute::Real | SymbolAttribute::Positive;
        assert!(attributes.contains(SymbolAttribute::Real));
        assert!(attributes.contains(SymbolAttribute::Positive));
        assert!(!attributes.contains(SymbolAttribute::Integer));

        let mut extended = attributes;
        extended |= SymbolAttribute::Scalar;
        assert_eq!(
            extended.iter().collect::<Vec<_>>(),
            vec![
                SymbolAttribute::Scalar,
                SymbolAttribute::Real,
                SymbolAttribute::Positive
            ]
        );
        assert_eq!(
            extended & SymbolAttributes::from(SymbolAttribute::Real),
            SymbolAttributes::from(SymbolAttribute::Real)
        );
        assert_eq!(
            extended & SymbolAttribute::Real,
            SymbolAttributes::from(SymbolAttribute::Real)
        );
    }

    #[test]
    fn attribute_sets_union_intersect_and_iterate_in_declaration_order() {
        let left: SymbolAttributes = [SymbolAttribute::Symmetric, SymbolAttribute::Linear].into();
        let right: SymbolAttributes = vec![SymbolAttribute::Linear, SymbolAttribute::Scalar]
            .as_slice()
            .into();
        assert_eq!(
            left.union(right).iter().collect::<Vec<_>>(),
            vec![
                SymbolAttribute::Symmetric,
                SymbolAttribute::Linear,
                SymbolAttribute::Scalar,
            ]
        );
        assert_eq!(
            left.intersection(right),
            SymbolAttributes::from(SymbolAttribute::Linear)
        );
        assert!(SymbolAttributes::ALL.contains_all(left));
    }

    #[test]
    fn into_iterator_tracks_exact_remaining_length() {
        let attrs = SymbolAttribute::Real | SymbolAttribute::Positive | SymbolAttribute::Scalar;
        let mut iter = attrs.into_iter();
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.next(), Some(SymbolAttribute::Scalar));
        assert_eq!(iter.len(), 2);
        let rest: Vec<_> = iter.collect();
        assert_eq!(rest, vec![SymbolAttribute::Real, SymbolAttribute::Positive]);
        let from_ref: Vec<_> = (&attrs).into_iter().collect();
        assert_eq!(from_ref, attrs.iter().collect::<Vec<_>>());
    }
}
