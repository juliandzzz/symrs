use std::convert::Infallible;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::linear::exact_field::FieldError;
use thiserror::Error;

use crate::math::permutation_group::Permutation;

use super::bsgs::{BsgsError, BsgsGroup};
use super::character_spectrum::{irreducibles, splitting_field};
use super::class_partition::{ClassPartition, ConjugacyClass};
use super::cyclotomic::{Cyclotomic, CyclotomicField};

/// Bounds the explicit group enumeration, class matrices, and modular spectrum search.
#[derive(Clone, Copy, Debug)]
pub struct CharacterTableLimits {
    max_order: usize,
    max_classes: usize,
    max_prime: u64,
}

impl Default for CharacterTableLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl CharacterTableLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_order: usize::MAX,
            max_classes: usize::MAX,
            max_prime: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_order(mut self, max_order: usize) -> Self {
        self.max_order = max_order;
        self
    }

    #[must_use]
    pub const fn with_max_classes(mut self, max_classes: usize) -> Self {
        self.max_classes = max_classes;
        self
    }

    #[must_use]
    pub const fn with_max_prime(mut self, max_prime: u64) -> Self {
        self.max_prime = max_prime;
        self
    }
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum CharacterTableError {
    #[error(transparent)]
    Elimination(#[from] FieldError<Infallible>),
    #[error(transparent)]
    Bsgs(#[from] BsgsError),
    #[error("character table has {classes} classes, exceeding the limit of {limit}")]
    ClassLimit { classes: usize, limit: usize },
    #[error(
        "no splitting prime p <= {limit} with p > {order} and p congruent to 1 modulo {exponent}"
    )]
    SplittingPrimeLimit {
        order: usize,
        exponent: usize,
        limit: u64,
    },
    #[error("class function has length {actual}, expected {expected}")]
    WrongClassCount { actual: usize, expected: usize },
    #[error("no irreducible character with index {0}")]
    CharacterIndex(usize),
    #[error("cyclotomic conductor {conductor} does not divide the common conductor {common}")]
    IncompatibleConductor { conductor: usize, common: usize },
    #[error("the supplied table is not for a subgroup in this permutation action")]
    NotSubgroup,
}

/// Exact irreducible characters of a bounded finite permutation group.
#[derive(Debug)]
pub struct CharacterTable {
    classes: ClassPartition,
    field: CyclotomicField,
    rows: Vec<Vec<Cyclotomic>>,
    squares: Vec<usize>,
}

impl CharacterTable {
    /// Computes the table using the default resource bounds.
    pub fn new(group: &BsgsGroup) -> Result<Self, CharacterTableError> {
        Self::with_limits(group, CharacterTableLimits::default())
    }

    /// Simultaneously diagonalizes the class-sum multiplication matrices over
    /// a splitting prime field. Inverse Fourier transforms recover the integer
    /// eigenvalue multiplicities of each representative before any arithmetic
    /// is done in characteristic zero; no numerical approximations are used.
    pub fn with_limits(
        group: &BsgsGroup,
        limits: CharacterTableLimits,
    ) -> Result<Self, CharacterTableError> {
        let classes = group.class_partition(limits.max_order)?;
        let class_count = classes.sizes().len();
        if class_count > limits.max_classes {
            return Err(CharacterTableError::ClassLimit {
                classes: class_count,
                limit: limits.max_classes,
            });
        }
        let powers = classes.power_maps();
        let order = classes.order();
        let exponent = powers.iter().map(Vec::len).fold(1, lcm);
        let modular = splitting_field(order, exponent, limits.max_prime).ok_or(
            CharacterTableError::SplittingPrimeLimit {
                order,
                exponent,
                limit: limits.max_prime,
            },
        )?;
        let field = CyclotomicField::new(exponent);
        let rows = irreducibles(&classes, &powers, modular, &field)?;
        let squares = powers.iter().map(|map| map[2 % map.len()]).collect();
        Ok(Self {
            classes,
            field,
            rows,
            squares,
        })
    }

    /// Table columns in representative order, starting with the identity.
    pub fn classes(&self) -> &[ConjugacyClass] {
        self.classes.classes()
    }

    /// Returns the column of a permutation belonging to the group.
    pub fn class_index(&self, element: &Permutation) -> Option<usize> {
        self.classes.class_index(element)
    }

    /// Table rows in nondecreasing degree order.
    pub fn irreducibles(&self) -> &[Vec<Cyclotomic>] {
        &self.rows
    }

    /// Computes the Hermitian inner product, linear in `left`.
    /// The largest of the input and table conductors must be a multiple of the others.
    pub fn inner_product(
        &self,
        left: &[Cyclotomic],
        right: &[Cyclotomic],
    ) -> Result<Cyclotomic, CharacterTableError> {
        self.check_width(left)?;
        self.check_width(right)?;
        let field = self.common_field(left.iter().chain(right))?;
        let product = left.iter().zip(right).zip(self.classes.sizes()).fold(
            field.integer(0),
            |sum, ((a, b), size)| {
                let term = field
                    .embed(a)
                    .mul(&field.embed(b).conjugate())
                    .scale(&integer(size));
                sum.add(&term)
            },
        );
        Ok(product.scale(&integer(self.order()).recip()))
    }

    /// Checks the first (row) orthogonality relation in characteristic zero.
    pub fn verify_row_orthogonality(&self) -> bool {
        self.rows.iter().enumerate().all(|(i, a)| {
            self.rows.iter().enumerate().all(|(j, b)| {
                self.inner_product(a, b).expect("rows of the same table")
                    == self.field.integer(usize::from(i == j))
            })
        })
    }

    /// Checks the second (column) orthogonality relation in characteristic zero.
    pub fn verify_column_orthogonality(&self) -> bool {
        self.classes.sizes().enumerate().all(|(i, size)| {
            (0..self.rows.len()).all(|j| {
                let sum = self.rows.iter().fold(self.field.integer(0), |sum, row| {
                    sum.add(&row[i].mul(&row[j].conjugate()))
                });
                let expected = if i == j { self.order() / size } else { 0 };
                sum == self.field.integer(expected)
            })
        })
    }

    /// Decomposes the tensor product of two irreducibles into all table rows.
    pub fn tensor_product(
        &self,
        left: usize,
        right: usize,
    ) -> Result<Vec<BigUint>, CharacterTableError> {
        let product: Vec<_> = self
            .row(left)?
            .iter()
            .zip(self.row(right)?)
            .map(|(a, b)| a.mul(b))
            .collect();
        Ok(self
            .rows
            .iter()
            .map(|row| {
                let inner = self
                    .inner_product(&product, row)
                    .expect("rows of the same table");
                rational_integer(&inner)
                    .to_biguint()
                    .expect("nonnegative multiplicity")
            })
            .collect())
    }

    /// Returns `1` for real type, `-1` for quaternionic type, and `0` for complex type.
    pub fn frobenius_schur_indicator(&self, row: usize) -> Result<i8, CharacterTableError> {
        let row = self.row(row)?;
        let sum = self
            .classes
            .sizes()
            .zip(&self.squares)
            .fold(self.field.integer(0), |sum, (size, &square)| {
                sum.add(&row[square].scale(&integer(size)))
            });
        Ok(rational_integer(&sum.scale(&integer(self.order()).recip()))
            .to_i8()
            .expect("Frobenius–Schur indicator"))
    }

    /// Restricts an ambient class function to a subgroup in the same action.
    /// Values keep their original conductors and are returned in subgroup column order.
    pub fn restrict_to(
        &self,
        values: &[Cyclotomic],
        subgroup: &Self,
    ) -> Result<Vec<Cyclotomic>, CharacterTableError> {
        self.check_width(values)?;
        let fusion = self.subgroup_fusion(subgroup)?;
        Ok(restrict(values, &fusion))
    }

    /// Induces a subgroup class function to this table using exact class fusion.
    pub fn induce_from(
        &self,
        subgroup: &Self,
        values: &[Cyclotomic],
    ) -> Result<Vec<Cyclotomic>, CharacterTableError> {
        subgroup.check_width(values)?;
        let fusion = self.subgroup_fusion(subgroup)?;
        let field = self.common_field(values.iter())?;
        Ok(self.induce(subgroup, values, &fusion, field))
    }

    /// Checks Frobenius reciprocity on every pair of ambient and subgroup irreducibles.
    pub fn verify_frobenius_reciprocity(
        &self,
        subgroup: &Self,
    ) -> Result<bool, CharacterTableError> {
        let fusion = self.subgroup_fusion(subgroup)?;
        let restrictions: Vec<_> = self.rows.iter().map(|row| restrict(row, &fusion)).collect();
        for row in &subgroup.rows {
            let induced = self.induce(subgroup, row, &fusion, &self.field);
            for (ambient, restricted) in self.rows.iter().zip(&restrictions) {
                if self.inner_product(&induced, ambient)?
                    != subgroup.inner_product(row, restricted)?
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn order(&self) -> usize {
        self.classes.order()
    }

    fn row(&self, index: usize) -> Result<&[Cyclotomic], CharacterTableError> {
        self.rows
            .get(index)
            .map(Vec::as_slice)
            .ok_or(CharacterTableError::CharacterIndex(index))
    }

    fn check_width(&self, values: &[Cyclotomic]) -> Result<(), CharacterTableError> {
        let expected = self.rows.len();
        let actual = values.len();
        if actual != expected {
            return Err(CharacterTableError::WrongClassCount { actual, expected });
        }
        Ok(())
    }

    fn common_field<'a>(
        &'a self,
        values: impl Iterator<Item = &'a Cyclotomic> + Clone,
    ) -> Result<&'a CyclotomicField, CharacterTableError> {
        let fields = values
            .map(Cyclotomic::field)
            .chain(std::iter::once(&self.field));
        let field = fields
            .clone()
            .max_by_key(|field| field.conductor())
            .expect("includes table field");
        let common = field.conductor();
        for conductor in fields.map(CyclotomicField::conductor) {
            if !common.is_multiple_of(conductor) {
                return Err(CharacterTableError::IncompatibleConductor { conductor, common });
            }
        }
        Ok(field)
    }

    fn subgroup_fusion(&self, subgroup: &Self) -> Result<Vec<usize>, CharacterTableError> {
        subgroup
            .classes
            .fusion_into(&self.classes)
            .ok_or(CharacterTableError::NotSubgroup)
    }

    fn induce(
        &self,
        subgroup: &Self,
        values: &[Cyclotomic],
        fusion: &[usize],
        field: &CyclotomicField,
    ) -> Vec<Cyclotomic> {
        let mut sums = vec![field.integer(0); self.rows.len()];
        for ((value, size), &column) in values.iter().zip(subgroup.classes.sizes()).zip(fusion) {
            sums[column] = sums[column].add(&field.embed(value).scale(&integer(size)));
        }
        for (sum, size) in sums.iter_mut().zip(self.classes.sizes()) {
            let centralizer = self.order() / size;
            *sum = sum.scale(&BigRational::new(
                centralizer.into(),
                subgroup.order().into(),
            ));
        }
        sums
    }
}

fn restrict(values: &[Cyclotomic], fusion: &[usize]) -> Vec<Cyclotomic> {
    fusion
        .iter()
        .map(|&column| values[column].clone())
        .collect()
}

fn lcm(left: usize, right: usize) -> usize {
    let (mut a, mut b) = (left, right);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    left / a * right
}

fn integer(value: usize) -> BigRational {
    BigRational::from_integer(value.into())
}

fn rational_integer(value: &Cyclotomic) -> BigInt {
    let rational = value.as_rational().expect("rational character invariant");
    assert!(rational.is_integer());
    rational.to_integer()
}
