//! Validated index, tensor declaration, product, and sum types.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::sync::Arc;

use num_rational::BigRational;
use symrs::math::Permutation;

use super::budget::TensorError;
use super::coefficient::TensorCoefficient;

/// The variance of an abstract index or tensor slot.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Variance {
    /// A lower index in the dual space.
    Covariant,
    /// An upper index in the vector space.
    Contravariant,
}

impl Variance {
    pub(super) fn opposite(self) -> Self {
        match self {
            Self::Covariant => Self::Contravariant,
            Self::Contravariant => Self::Covariant,
        }
    }
}

/// An abstract index occurrence. A name appearing once in a product is free,
/// and a name appearing twice with opposite variances is bound.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Index {
    label: Label,
    variance: Variance,
}

impl Index {
    /// Creates a named index of the given variance.
    pub fn new(name: impl Into<Arc<str>>, variance: Variance) -> Self {
        Self {
            label: Label::Named(name.into()),
            variance,
        }
    }

    /// Creates a named lower index.
    pub fn covariant(name: impl Into<Arc<str>>) -> Self {
        Self::new(name, Variance::Covariant)
    }

    /// Creates a named upper index.
    pub fn contravariant(name: impl Into<Arc<str>>) -> Self {
        Self::new(name, Variance::Contravariant)
    }

    /// The caller-supplied name, or `None` for a canonical dummy.
    pub fn name(&self) -> Option<&str> {
        self.label.name()
    }

    /// Canonical dummy identifier, scoped to the containing product.
    pub fn dummy_id(&self) -> Option<usize> {
        match &self.label {
            Label::Dummy(id) => Some(*id),
            Label::Named(_) => None,
        }
    }

    /// The variance of this occurrence.
    pub fn variance(&self) -> Variance {
        self.variance
    }

    pub(super) fn label(&self) -> &Label {
        &self.label
    }

    pub(super) fn with_label(label: Label, variance: Variance) -> Self {
        Self { label, variance }
    }
}

/// The scalar sign of a slot symmetry.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Sign {
    /// The permutation preserves the tensor.
    Positive,
    /// The permutation negates the tensor.
    Negative,
}

impl Sign {
    pub(super) fn times(self, other: Self) -> Self {
        if self == other {
            Self::Positive
        } else {
            Self::Negative
        }
    }

    pub(super) fn apply(self, coefficient: BigRational) -> BigRational {
        match self {
            Self::Positive => coefficient,
            Self::Negative => -coefficient,
        }
    }
}

/// A signed permutation with one image per slot, in output-slot order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SignedPermutation {
    images: Box<[usize]>,
    sign: Sign,
}

impl SignedPermutation {
    /// Copies the input slot `images[i]` to output slot `i` and applies `sign`.
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidPermutation`] if the images are not a bijection.
    pub fn new(images: impl Into<Vec<usize>>, sign: Sign) -> Result<Self, TensorError> {
        let permutation = Permutation::new(images)?;
        Ok(Self {
            images: permutation.images().into(),
            sign,
        })
    }

    /// Returns the positive identity of the requested degree.
    pub fn identity(degree: usize) -> Self {
        Self::from_valid_images((0..degree).collect(), Sign::Positive)
    }

    /// Returns the images, with `images[i]` equal to the image of `i`.
    pub fn images(&self) -> &[usize] {
        &self.images
    }

    /// Returns the scalar sign.
    pub fn sign(&self) -> Sign {
        self.sign
    }

    /// Returns the two-sided inverse, which has the same scalar sign.
    pub fn inverse(&self) -> Self {
        let mut images = vec![0; self.images.len()];
        for (point, &image) in self.images.iter().enumerate() {
            images[image] = point;
        }
        Self::from_valid_images(images, self.sign)
    }

    /// Composes on the left: the image of `i` is `self.images()[rhs.images()[i]]`.
    ///
    /// # Panics
    /// Panics if the permutations have different degrees.
    pub fn compose(&self, rhs: &Self) -> Self {
        assert_eq!(
            self.images.len(),
            rhs.images.len(),
            "signed permutation composition requires equal degrees"
        );
        let images = rhs.images.iter().map(|&i| self.images[i]).collect();
        Self::from_valid_images(images, self.sign.times(rhs.sign))
    }

    /// Constructs a signed permutation from images already known to be bijective.
    pub(super) fn from_valid_images(images: Vec<usize>, sign: Sign) -> Self {
        Self {
            images: images.into_boxed_slice(),
            sign,
        }
    }

    pub(super) fn action(&self) -> (&[usize], Sign) {
        (self.images(), self.sign())
    }
}

impl Ord for SignedPermutation {
    fn cmp(&self, other: &Self) -> Ordering {
        self.action().cmp(&other.action())
    }
}

impl PartialOrd for SignedPermutation {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Parity of a homogeneous tensor or derivation in a supercommutative algebra.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum Grading {
    /// Even; commutes with both parities.
    #[default]
    Bosonic,
    /// Odd; anticommutes with other odd factors.
    Fermionic,
}

impl Grading {
    /// The Koszul sign for exchanging two homogeneous values.
    pub fn exchange_sign(self, other: Self) -> Sign {
        if self == Self::Fermionic && other == Self::Fermionic {
            Sign::Negative
        } else {
            Sign::Positive
        }
    }

    pub(super) fn combine(self, other: Self) -> Self {
        if self == other {
            Self::Bosonic
        } else {
            Self::Fermionic
        }
    }
}

/// Declaration of a homogeneous tensor species. Use the same declaration for
/// all occurrences; a name alone does not identify a species.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TensorHead(Arc<Head>);

impl TensorHead {
    /// Declares fixed slot variances and generators for an arbitrary signed
    /// slot action. Opposite signs on the same permutation make the tensor zero.
    ///
    /// # Errors
    /// A generator must have the declared rank and preserve slot variances.
    pub fn new(
        name: impl Into<Arc<str>>,
        slots: Vec<Variance>,
        mut generators: Vec<SignedPermutation>,
    ) -> Result<Self, TensorError> {
        for generator in &generators {
            let (images, _) = generator.action();
            if images.len() != slots.len() {
                return Err(TensorError::GeneratorRank {
                    expected: slots.len(),
                    actual: images.len(),
                });
            }
            if let Some(slot) = images
                .iter()
                .enumerate()
                .position(|(i, &j)| slots[i] != slots[j])
            {
                return Err(TensorError::GeneratorVariance { slot });
            }
        }
        generators.sort_unstable();
        generators.dedup();
        Ok(Self::declare(
            name.into(),
            Kind::Ordinary,
            slots,
            generators,
        ))
    }

    /// Declares a tensor without any prescribed slot symmetry.
    pub fn unsymmetric(name: impl Into<Arc<str>>, slots: Vec<Variance>) -> Self {
        Self::declare(name.into(), Kind::Ordinary, slots, Vec::new())
    }

    /// Declares an all-lowered algebraic curvature tensor `R_abcd`.
    /// The pairs `ab` and `cd` are skew, and exchanging the pairs is symmetric.
    /// Multi-term reduction additionally imposes `R_abcd + R_acdb + R_adbc = 0`.
    pub fn riemann(name: impl Into<Arc<str>>) -> Self {
        Self::declare_riemann(name.into(), Kind::Riemann)
    }

    pub(super) fn levi_civita_curvature(name: Arc<str>) -> Self {
        Self::declare_riemann(name, Kind::LeviCivitaCurvature)
    }

    pub(super) fn curvature_with_torsion(name: Arc<str>) -> Self {
        Self::declare(
            name,
            Kind::Ordinary,
            vec![Variance::Covariant; 4],
            vec![
                fixed_generator([0, 1, 3, 2], Sign::Negative),
                fixed_generator([1, 0, 2, 3], Sign::Negative),
            ],
        )
    }

    pub(super) fn torsion(name: Arc<str>) -> Self {
        Self::declare(
            name,
            Kind::Ordinary,
            vec![
                Variance::Contravariant,
                Variance::Covariant,
                Variance::Covariant,
            ],
            vec![fixed_generator([0, 2, 1], Sign::Negative)],
        )
    }

    /// Returns this declaration with the given parity. Constructors default to even.
    #[must_use]
    pub fn with_grading(mut self, grading: Grading) -> Self {
        Arc::make_mut(&mut self.0).grading = grading;
        self
    }

    /// The parity of this tensor species.
    pub fn grading(&self) -> Grading {
        self.0.grading
    }

    /// The display name of this tensor species.
    pub fn name(&self) -> &str {
        &self.0.name
    }

    pub(super) fn generators(&self) -> &[SignedPermutation] {
        &self.0.generators
    }

    pub(super) fn bianchi_offset(&self) -> Option<usize> {
        let (base, derivatives) = self.derivative_data();
        matches!(base.0.kind, Kind::Riemann | Kind::LeviCivitaCurvature)
            .then_some(derivatives.len())
    }

    pub(super) fn differential_bianchi_slot(&self) -> Option<usize> {
        let (base, derivatives) = self.derivative_data();
        let inner = derivatives.len().checked_sub(1)?;
        (base.0.kind == Kind::LeviCivitaCurvature
            && derivatives[inner] == Grading::Bosonic
            && self.0.slots[inner] == Variance::Covariant)
            .then_some(inner)
    }

    pub(super) fn derivative_data(&self) -> (&Self, &[Grading]) {
        match &self.0.kind {
            Kind::Derivative { base, gradings } => (base, gradings),
            _ => (self, &[]),
        }
    }

    fn differentiated(&self, derivatives: &[(Index, Grading)]) -> Self {
        let order = derivatives.len();
        let mut slots: Vec<_> = derivatives
            .iter()
            .map(|(index, _)| index.variance())
            .collect();
        slots.extend_from_slice(&self.0.slots);
        let gradings: Vec<_> = derivatives.iter().map(|(_, grading)| *grading).collect();
        let grading = gradings
            .iter()
            .copied()
            .fold(self.grading(), Grading::combine);
        let generators = self
            .generators()
            .iter()
            .map(|generator| {
                let images = (0..order).chain(generator.images().iter().map(|slot| order + slot));
                SignedPermutation::from_valid_images(images.collect(), generator.sign())
            })
            .collect();
        Self::declare(
            self.0.name.clone(),
            Kind::Derivative {
                base: self.clone(),
                gradings,
            },
            slots,
            generators,
        )
        .with_grading(grading)
    }

    pub(super) fn metric(name: Arc<str>, variance: Variance) -> Self {
        Self::declare(
            name,
            Kind::Metric(variance),
            vec![variance; 2],
            vec![fixed_generator([1, 0], Sign::Positive)],
        )
    }

    pub(super) fn identity() -> Self {
        Self::declare(
            "δ".into(),
            Kind::Identity,
            vec![Variance::Contravariant, Variance::Covariant],
            Vec::new(),
        )
    }

    pub(super) fn is_metric(&self) -> bool {
        self.grading() == Grading::Bosonic && matches!(self.0.kind, Kind::Metric(_))
    }

    pub(super) fn is_identity(&self) -> bool {
        self.grading() == Grading::Bosonic && self.0.kind == Kind::Identity
    }

    pub(super) fn is_covariant_inverse_of(&self, candidate: &Self) -> bool {
        self.0.kind == Kind::Metric(Variance::Covariant)
            && candidate.0.kind == Kind::Metric(Variance::Contravariant)
            && self.is_metric()
            && candidate.is_metric()
            && self.0.name == candidate.0.name
    }

    fn declare_riemann(name: Arc<str>, kind: Kind) -> Self {
        Self::declare(
            name,
            kind,
            vec![Variance::Covariant; 4],
            vec![
                fixed_generator([0, 1, 3, 2], Sign::Negative),
                fixed_generator([1, 0, 2, 3], Sign::Negative),
                fixed_generator([2, 3, 0, 1], Sign::Positive),
            ],
        )
    }

    fn declare(
        name: Arc<str>,
        kind: Kind,
        slots: Vec<Variance>,
        generators: Vec<SignedPermutation>,
    ) -> Self {
        Self(Arc::new(Head {
            name,
            kind,
            slots,
            generators,
            grading: Grading::Bosonic,
        }))
    }
}

/// One indexed occurrence of a tensor declaration.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TensorFactor {
    head: TensorHead,
    indices: Vec<Index>,
}

impl TensorFactor {
    /// Creates a factor whose index variances match the declaration.
    ///
    /// # Errors
    /// Returns an error when the count or variance of the indices is incorrect.
    pub fn new(head: TensorHead, indices: Vec<Index>) -> Result<Self, TensorError> {
        let slots = &head.0.slots;
        if slots.len() != indices.len() {
            return Err(TensorError::FactorRank {
                expected: slots.len(),
                actual: indices.len(),
            });
        }
        if let Some(slot) = slots
            .iter()
            .zip(&indices)
            .position(|(&v, i)| v != i.variance())
        {
            return Err(TensorError::FactorVariance { slot });
        }
        Ok(Self { head, indices })
    }

    /// The tensor declaration used by this occurrence.
    pub fn head(&self) -> &TensorHead {
        &self.head
    }

    /// Index occurrences in declared slot order.
    pub fn indices(&self) -> &[Index] {
        &self.indices
    }

    pub(super) fn with_derivative_slots(mut self, derivatives: Vec<(Index, Grading)>) -> Self {
        debug_assert!(self.head.derivative_data().1.is_empty());
        if !derivatives.is_empty() {
            self.head = self.head.differentiated(&derivatives);
            let mut indices: Vec<_> = derivatives.into_iter().map(|(index, _)| index).collect();
            indices.append(&mut self.indices);
            self.indices = indices;
        }
        self
    }

    pub(super) fn undifferentiated(&self) -> Self {
        let (head, gradings) = self.head.derivative_data();
        Self {
            head: head.clone(),
            indices: self.indices[gradings.len()..].to_vec(),
        }
    }

    pub(super) fn derivative_slots(&self) -> impl ExactSizeIterator<Item = (&Index, Grading)> {
        let (_, gradings) = self.head.derivative_data();
        self.indices.iter().zip(gradings.iter().copied())
    }

    pub(super) fn with_slot_label(&self, slot: usize, label: Label) -> Self {
        let mut changed = self.clone();
        changed.indices[slot].label = label;
        changed
    }

    pub(super) fn with_labels<const N: usize>(head: TensorHead, labels: [Label; N]) -> Self {
        assert_eq!(head.0.slots.len(), N);
        let indices = head
            .0
            .slots
            .iter()
            .copied()
            .zip(labels)
            .map(|(variance, label)| Index { label, variance })
            .collect();
        Self { head, indices }
    }

    pub(super) fn rename(&mut self, from: &Label, to: &Label) {
        for index in &mut self.indices {
            if index.label == *from {
                index.label = to.clone();
            }
        }
    }
}

/// An ordered monomial in homogeneous factors with Einstein index contractions.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TensorProduct(Vec<TensorFactor>);

impl TensorProduct {
    /// Constructs a product; the empty product is one. Canonical dummy pairs
    /// obtained from an existing product must be kept scoped to that product.
    ///
    /// # Errors
    /// Every repeated name must occur once up and once down. Anonymous dummy
    /// occurrences from a canonical result must remain paired.
    pub fn new(factors: Vec<TensorFactor>) -> Result<Self, TensorError> {
        let product = Self(factors);
        product.validate_contractions()?;
        Ok(product)
    }

    /// Multiplies two products without capturing either product’s dummy bindings.
    /// An equal free label on opposite-variance slots becomes a new contraction.
    ///
    /// # Errors
    /// An equal free label cannot occupy two slots of the same variance.
    pub fn multiply(&self, other: &Self) -> Result<Self, TensorError> {
        let mut next_dummy = 0;
        let mut factors = self.freshened_factors(&mut next_dummy);
        factors.extend(other.freshened_factors(&mut next_dummy));
        Self::new(factors)
    }

    /// The occurrences making up this product, in its current factor order.
    pub fn factors(&self) -> &[TensorFactor] {
        &self.0
    }

    /// The free index signature in name order.
    pub fn free_indices(&self) -> Vec<Index> {
        let mut free = BTreeMap::new();
        for index in self.indices() {
            match free.entry(index.label()) {
                Entry::Vacant(slot) => {
                    slot.insert(index);
                }
                Entry::Occupied(slot) => {
                    slot.remove();
                }
            }
        }
        free.into_values().cloned().collect()
    }

    pub(super) fn from_valid_factors(factors: Vec<TensorFactor>) -> Self {
        Self(factors)
    }

    pub(super) fn into_factors(self) -> Vec<TensorFactor> {
        self.0
    }

    pub(super) fn indices(&self) -> impl Iterator<Item = &Index> {
        self.0.iter().flat_map(TensorFactor::indices)
    }

    pub(super) fn relabeled(&self, labels: impl IntoIterator<Item = Label>) -> Self {
        let mut changed = self.clone();
        let mut labels = labels.into_iter();
        for index in changed.0.iter_mut().flat_map(|factor| &mut factor.indices) {
            index.label = labels.next().expect("one label per tensor slot");
        }
        assert!(labels.next().is_none());
        changed
    }

    pub(super) fn sort_heads(&mut self) -> Sign {
        self.sort_factors_by(|a, b| a.head().cmp(b.head()))
    }

    pub(super) fn sort_factors_by(
        &mut self,
        mut order: impl FnMut(&TensorFactor, &TensorFactor) -> Ordering,
    ) -> Sign {
        if self
            .0
            .iter()
            .all(|factor| factor.head().grading() == Grading::Bosonic)
        {
            self.0.sort_unstable_by(order);
            return Sign::Positive;
        }

        // The odd/odd inversions are exactly the odd crossings in stable insertion sort.
        let mut sign = Sign::Positive;
        for end in 1..self.0.len() {
            let mut j = end;
            while j > 0 && order(&self.0[j - 1], &self.0[j]).is_gt() {
                sign = sign.times(
                    self.0[j - 1]
                        .head()
                        .grading()
                        .exchange_sign(self.0[j].head().grading()),
                );
                self.0.swap(j - 1, j);
                j -= 1;
            }
        }
        sign
    }

    pub(super) fn freshened_factors(&self, next_dummy: &mut usize) -> Vec<TensorFactor> {
        let free = self.free_indices();
        let mut renamed = BTreeMap::new();
        let labels = self.indices().map(|index| {
            let label = index.label();
            if free.binary_search(index).is_ok() {
                label.clone()
            } else {
                Label::Dummy(*renamed.entry(label).or_insert_with(|| {
                    let id = *next_dummy;
                    *next_dummy += 1;
                    id
                }))
            }
        });
        self.relabeled(labels).into_factors()
    }

    fn validate_contractions(&self) -> Result<(), TensorError> {
        let mut occurrences = BTreeMap::new();
        for index in self.indices() {
            match occurrences.entry(index.label()) {
                Entry::Vacant(entry) => {
                    entry.insert(Some(index));
                }
                Entry::Occupied(mut entry) => match entry.get() {
                    Some(first) if first.variance() != index.variance() => {
                        entry.insert(None);
                    }
                    _ => return Err(index.label().invalid_contraction()),
                },
            }
        }
        for index in occurrences.into_values().flatten() {
            if index.name().is_none() {
                return Err(index.label().invalid_contraction());
            }
        }
        Ok(())
    }
}

impl Ord for TensorProduct {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .len()
            .cmp(&other.0.len())
            .then_with(|| self.0.cmp(&other.0))
    }
}

impl PartialOrd for TensorProduct {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// An exact linear combination whose products share a free signature.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorSum<C = BigRational> {
    free: Vec<Index>,
    terms: Vec<(C, TensorProduct)>,
}

impl<C> Default for TensorSum<C> {
    fn default() -> Self {
        Self {
            free: Vec::new(),
            terms: Vec::new(),
        }
    }
}

impl<C: TensorCoefficient> TensorSum<C> {
    /// Creates a sum and records its free signature, even if all supplied
    /// coefficients vanish. An empty input represents scalar zero.
    ///
    /// # Errors
    /// All input products must have identical free indices and variances, and
    /// coefficients must be valid unconditional scalars.
    pub fn new(terms: impl IntoIterator<Item = (C, TensorProduct)>) -> Result<Self, TensorError> {
        let terms: Vec<_> = terms.into_iter().collect();
        let mut products = terms.iter().map(|(_, p)| p.free_indices());
        let free = products.next().unwrap_or_default();
        if products.any(|signature| signature != free) {
            return Err(TensorError::FreeIndexMismatch);
        }
        let mut normalized = Vec::new();
        for (coefficient, product) in terms {
            let coefficient = coefficient.validate()?;
            if !coefficient.is_zero_coefficient() {
                normalized.push((coefficient, product));
            }
        }
        Ok(Self {
            free,
            terms: normalized,
        })
    }

    /// The free index signature, also retained on zero tensors.
    pub fn free_indices(&self) -> &[Index] {
        &self.free
    }

    pub(super) fn named_free_index(&self, name: &str) -> Option<&Index> {
        self.free
            .binary_search_by(|index| index.name().cmp(&Some(name)))
            .ok()
            .map(|position| &self.free[position])
    }

    /// Iterates over coefficients and their products.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&C, &TensorProduct)> {
        self.terms
            .iter()
            .map(|(coefficient, product)| (coefficient, product))
    }

    /// Whether there are no nonzero terms in this representation.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub(super) fn indexed_zero(&self, added: &[&Index]) -> Result<Self, TensorError> {
        let mut free = self.free.clone();
        let mut bound = BTreeSet::new();
        for index in added {
            let label = index.label();
            if index.name().is_none() || bound.contains(label) {
                return Err(label.invalid_contraction());
            }
            match free.binary_search_by(|other| other.label().cmp(label)) {
                Ok(slot) if free[slot].variance() != index.variance() => {
                    free.remove(slot);
                    bound.insert(label);
                }
                Ok(_) => return Err(label.invalid_contraction()),
                Err(slot) => free.insert(slot, (*index).clone()),
            }
        }
        Ok(Self {
            free,
            terms: Vec::new(),
        })
    }

    pub(super) fn is_scalar(&self) -> bool {
        self.free.is_empty()
    }

    pub(super) fn normal_form(&self, terms: TensorTerms<C>) -> Self {
        Self {
            free: self.free.clone(),
            terms: terms
                .into_iter()
                .map(|(product, coefficient)| (coefficient, product))
                .collect(),
        }
    }
}

pub(super) type TensorTerms<C = BigRational> = BTreeMap<TensorProduct, C>;
impl From<TensorSum<BigRational>> for TensorSum<symrs::Expr> {
    fn from(sum: TensorSum<BigRational>) -> Self {
        Self {
            free: sum.free,
            terms: sum
                .terms
                .into_iter()
                .map(|(coefficient, product)| {
                    (symrs::Expr::from_normalized_rational(coefficient), product)
                })
                .collect(),
        }
    }
}

pub(super) fn add_term<K: Ord, C: TensorCoefficient>(
    terms: &mut BTreeMap<K, C>,
    product: K,
    coefficient: C,
) {
    if coefficient.is_zero_coefficient() {
        return;
    }
    match terms.entry(product) {
        Entry::Vacant(entry) => {
            entry.insert(coefficient);
        }
        Entry::Occupied(mut entry) => {
            entry.get_mut().combine(coefficient);
            if entry.get().is_zero_coefficient() {
                entry.remove();
            }
        }
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Label {
    Named(Arc<str>),
    Dummy(usize),
}

impl Label {
    fn name(&self) -> Option<&str> {
        match self {
            Self::Named(name) => Some(name),
            Self::Dummy(_) => None,
        }
    }

    fn invalid_contraction(&self) -> TensorError {
        let label = match self {
            Self::Named(name) => name.to_string(),
            Self::Dummy(id) => format!("dummy {id}"),
        };
        TensorError::InvalidContraction { label }
    }
}

impl<'a, C> IntoIterator for &'a TensorSum<C> {
    type Item = &'a (C, TensorProduct);
    type IntoIter = std::slice::Iter<'a, (C, TensorProduct)>;

    fn into_iter(self) -> Self::IntoIter {
        self.terms.iter()
    }
}

impl<C> IntoIterator for TensorSum<C> {
    type Item = (C, TensorProduct);
    type IntoIter = std::vec::IntoIter<(C, TensorProduct)>;

    fn into_iter(self) -> Self::IntoIter {
        self.terms.into_iter()
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Head {
    name: Arc<str>,
    kind: Kind,
    slots: Vec<Variance>,
    generators: Vec<SignedPermutation>,
    grading: Grading,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Kind {
    Ordinary,
    Riemann,
    Metric(Variance),
    Identity,
    Derivative {
        base: TensorHead,
        gradings: Vec<Grading>,
    },
    LeviCivitaCurvature,
}

fn fixed_generator<const N: usize>(images: [usize; N], sign: Sign) -> SignedPermutation {
    SignedPermutation::new(images, sign).expect("fixed slot action is a permutation")
}
