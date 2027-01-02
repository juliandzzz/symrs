//! Formal linear combinations of right-nested normal-product words.

use std::collections::{BTreeMap, btree_map::Entry};
use std::sync::Arc;

use num_rational::BigRational;
use symrs_algebra::RationalFunctionError;
use symrs_core::{Expr, int};

use super::scalar::{COEFFICIENT_ERROR, try_normalize};

/// The parity of a generator and all of its derivatives.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Parity {
    Bosonic,
    Fermionic,
}

/// A generating field, ordered by name, parity, then conformal weight.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Generator(Arc<GeneratorData>);

#[derive(Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct GeneratorData {
    name: String,
    parity: Parity,
    weight: BigRational,
}

/// The `order`th derivative of a generator, with zero denoting the generator itself.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Jet {
    pub generator: Generator,
    pub order: usize,
}

/// A finite linear combination of words in generator jets.
///
/// The empty word is the vacuum. Coefficients are formal rational functions; removable
/// singularities and other pointwise domain conditions are not part of a field value.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[must_use]
pub struct Field(BTreeMap<Vec<Jet>, Expr>);

impl Generator {
    pub fn new(name: impl Into<String>, parity: Parity, weight: BigRational) -> Self {
        Self(Arc::new(GeneratorData {
            name: name.into(),
            parity,
            weight,
        }))
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    pub fn parity(&self) -> Parity {
        self.0.parity
    }

    pub fn weight(&self) -> &BigRational {
        &self.0.weight
    }

    pub fn field(&self) -> Field {
        Field::word(vec![Jet {
            generator: self.clone(),
            order: 0,
        }])
    }
}

impl Field {
    pub fn zero() -> Self {
        Self::default()
    }

    pub fn one() -> Self {
        Self::word(Vec::new())
    }

    /// Multiplies the vacuum by a scalar, panicking if the value cannot be represented.
    /// See [`Self::try_scalar`].
    pub fn scalar(coefficient: Expr) -> Self {
        Self::try_scalar(coefficient).expect(COEFFICIENT_ERROR)
    }

    /// Multiplies the vacuum by a formal scalar. Function calls and non-integer powers
    /// are opaque atoms during rational-function reduction. Reconstruction uses the
    /// usual `Expr` constructors; no additional identities between atoms are inferred.
    ///
    /// # Errors
    ///
    /// Returns an error if the coefficient has an identically zero denominator or an
    /// exponent (including an intermediate one) outside the rational-function backend’s range.
    pub fn try_scalar(coefficient: Expr) -> Result<Self, RationalFunctionError> {
        let mut field = Self::zero();
        field.try_accumulate(Vec::new(), coefficient)?;
        Ok(field)
    }

    /// Constructs a unit-coefficient word in the given order; no OPE relations are applied.
    pub fn word(jets: Vec<Jet>) -> Self {
        Self(BTreeMap::from([(jets, int(1))]))
    }

    pub fn terms(&self) -> impl Iterator<Item = (&[Jet], &Expr)> {
        self.0
            .iter()
            .map(|(jets, coefficient)| (jets.as_slice(), coefficient))
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// Adds two fields, panicking if the sum cannot be represented. See [`Self::try_plus`].
    pub fn plus(&self, other: &Self) -> Self {
        self.try_plus(other).expect(COEFFICIENT_ERROR)
    }

    /// Adds two fields coefficient by coefficient.
    ///
    /// # Errors
    ///
    /// Returns an error if the rational-function backend cannot represent a sum.
    pub fn try_plus(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        self.try_merge(other, Expr::clone)
    }

    /// Subtracts two fields, panicking if the difference cannot be represented.
    /// See [`Self::try_minus`].
    pub fn minus(&self, other: &Self) -> Self {
        self.try_minus(other).expect(COEFFICIENT_ERROR)
    }

    /// Subtracts two fields coefficient by coefficient.
    ///
    /// # Errors
    ///
    /// Returns an error if the rational-function backend cannot represent a difference.
    pub fn try_minus(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        self.try_merge(other, |coefficient| {
            Expr::mul([int(-1), coefficient.clone()])
        })
    }

    /// Multiplies every coefficient by a scalar, panicking if a product cannot be
    /// represented. See [`Self::try_scale`].
    pub fn scale(&self, factor: Expr) -> Self {
        self.try_scale(factor).expect(COEFFICIENT_ERROR)
    }

    /// Multiplies every coefficient by a formal scalar.
    ///
    /// # Errors
    ///
    /// Returns an error if the factor or a product of coefficients is not representable
    /// for the reasons given in [`Self::try_scalar`].
    pub fn try_scale(&self, factor: Expr) -> Result<Self, RationalFunctionError> {
        let factor = try_normalize(factor)?;
        let mut scaled = BTreeMap::new();
        for (word, coefficient) in &self.0 {
            let value = try_normalize(Expr::mul([factor.clone(), coefficient.clone()]))?;
            if !value.is_zero() {
                scaled.insert(word.clone(), value);
            }
        }
        Ok(Self(scaled))
    }

    pub(super) fn accumulate(&mut self, word: Vec<Jet>, coefficient: Expr) {
        self.try_accumulate(word, coefficient)
            .expect(COEFFICIENT_ERROR);
    }

    fn try_merge(
        &self,
        other: &Self,
        transform: impl Fn(&Expr) -> Expr,
    ) -> Result<Self, RationalFunctionError> {
        let mut field = self.clone();
        for (word, coefficient) in &other.0 {
            field.try_accumulate(word.clone(), transform(coefficient))?;
        }
        Ok(field)
    }

    pub(super) fn try_accumulate(
        &mut self,
        word: Vec<Jet>,
        coefficient: Expr,
    ) -> Result<(), RationalFunctionError> {
        match self.0.entry(word) {
            Entry::Occupied(mut entry) => {
                let total = try_normalize(Expr::add([entry.get().clone(), coefficient]))?;
                if total.is_zero() {
                    entry.remove();
                } else {
                    *entry.get_mut() = total;
                }
            }
            Entry::Vacant(entry) => {
                let value = try_normalize(coefficient)?;
                if !value.is_zero() {
                    entry.insert(value);
                }
            }
        }
        Ok(())
    }
}
