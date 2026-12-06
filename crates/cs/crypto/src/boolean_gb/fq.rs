use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, btree_map::Entry};

use symrs_algebra::modular::finite_field::PrimeField;

use super::{GroebnerError, GroebnerLimits, WorkBudget, validate_arity, validate_variable_count};

/// A sparse multivariate polynomial over a prime field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FqPolynomial {
    field: PrimeField,
    variables: usize,
    terms: BTreeMap<Monomial, u64>,
}

impl FqPolynomial {
    /// Constructs a polynomial from exponent vectors and coefficient representatives.
    /// Equal monomials are combined; coefficients are reduced modulo the field characteristic.
    pub fn new(
        field: PrimeField,
        variables: usize,
        terms: impl IntoIterator<Item = (Vec<u64>, u64)>,
    ) -> Result<Self, GroebnerError> {
        validate_variable_count(variables)?;
        let mut polynomial = Self::zero(field, variables);
        for (exponents, coefficient) in terms {
            validate_arity(variables, exponents.len())?;
            polynomial.add_term(Monomial::new(exponents), field.normalize(coefficient));
        }
        Ok(polynomial)
    }

    /// Returns the field over which this polynomial is defined.
    #[must_use]
    pub const fn field(&self) -> PrimeField {
        self.field
    }

    /// Returns the number of variables (including those absent from the support).
    #[must_use]
    pub const fn variable_count(&self) -> usize {
        self.variables
    }

    /// Iterates over nonzero terms, greatest first in graded reverse lexicographic order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&[u64], u64)> + '_ {
        self.terms
            .iter()
            .rev()
            .map(|(monomial, &c)| (&*monomial.exponents, c))
    }

    /// Evaluates at the given field representatives in variable order.
    pub fn evaluate(&self, point: &[u64]) -> Result<u64, GroebnerError> {
        validate_arity(self.variables, point.len())?;
        Ok(self.terms().fold(0, |sum, (exponents, coefficient)| {
            let term = exponents
                .iter()
                .zip(point)
                .fold(coefficient, |value, (&power, &x)| {
                    self.field.multiply(value, self.field.pow(x, power))
                });
            self.field.add(sum, term)
        }))
    }

    fn zero(field: PrimeField, variables: usize) -> Self {
        Self {
            field,
            variables,
            terms: BTreeMap::new(),
        }
    }

    fn leading(&self) -> Option<(&Monomial, u64)> {
        self.terms
            .last_key_value()
            .map(|(monomial, &c)| (monomial, c))
    }

    fn add_term(&mut self, monomial: Monomial, coefficient: u64) {
        if coefficient == 0 {
            return;
        }
        match self.terms.entry(monomial) {
            Entry::Occupied(mut entry) => {
                let sum = self.field.add(*entry.get(), coefficient);
                if sum == 0 {
                    entry.remove();
                } else {
                    entry.insert(sum);
                }
            }
            Entry::Vacant(entry) => {
                entry.insert(coefficient);
            }
        }
    }

    fn add_multiple(
        &mut self,
        other: &Self,
        multiplier: &Monomial,
        coefficient: u64,
        work: &mut WorkBudget,
    ) -> Result<(), GroebnerError> {
        work.charge(other.terms.len())?;
        for (monomial, &c) in &other.terms {
            self.add_term(
                monomial.times(multiplier)?,
                self.field.multiply(c, coefficient),
            );
        }
        Ok(())
    }

    fn make_monic(&mut self, work: &mut WorkBudget) -> Result<(), GroebnerError> {
        let (_, lc) = self.leading().expect("only nonzero rows are normalized");
        if lc != 1 {
            work.charge(self.terms.len())?;
            let inv = self
                .field
                .inverse(lc)
                .expect("nonzero field element is invertible");
            for coefficient in self.terms.values_mut() {
                *coefficient = self.field.multiply(*coefficient, inv);
            }
        }
        Ok(())
    }
}

/// An exact Gröbner basis over a [`PrimeField`], with graded reverse lexicographic
/// reduction and sugar-degree critical pair selection. Rows are monic, not interreduced.
#[derive(Clone, Debug)]
pub struct FqGroebnerBasis {
    field: PrimeField,
    variables: usize,
    rows: Vec<BasisRow>,
}

impl FqGroebnerBasis {
    /// Computes a complete basis or returns a typed error without a partial result.
    pub fn compute(
        field: PrimeField,
        variables: usize,
        generators: &[FqPolynomial],
        limits: GroebnerLimits,
    ) -> Result<Self, GroebnerError> {
        Self::compute_with_budget(field, variables, generators, &mut WorkBudget::new(limits))
    }

    /// Iterates over the monic basis rows in insertion order.
    pub fn polynomials(&self) -> impl ExactSizeIterator<Item = &FqPolynomial> + '_ {
        self.rows.iter().map(|row| &row.polynomial)
    }

    /// Whether this basis generates the unit ideal.
    #[must_use]
    pub fn is_unit(&self) -> bool {
        self.rows
            .last()
            .is_some_and(|row| row.leading().degree == 0)
    }

    /// Returns the unique normal form modulo the basis.
    pub fn reduce(
        &self,
        polynomial: &FqPolynomial,
        limits: GroebnerLimits,
    ) -> Result<FqPolynomial, GroebnerError> {
        self.validate_ring(polynomial)?;
        self.reduce_with_budget(polynomial, &mut WorkBudget::new(limits))
    }

    pub(crate) fn compute_with_budget(
        field: PrimeField,
        variables: usize,
        generators: &[FqPolynomial],
        work: &mut WorkBudget,
    ) -> Result<Self, GroebnerError> {
        validate_variable_count(variables)?;
        work.charge(generators.len())?;
        let mut basis = Self {
            field,
            variables,
            rows: Vec::new(),
        };
        for generator in generators {
            basis.validate_ring(generator)?;
        }
        let mut pairs = PairQueue::new();
        for generator in generators {
            work.charge(generator.terms.len())?;
            basis.insert(BasisRow::new(generator.clone()), &mut pairs, work)?;
            if basis.is_unit() {
                return Ok(basis);
            }
        }
        basis.complete(&mut pairs, work)?;
        Ok(basis)
    }

    pub(crate) fn with_equation(
        &self,
        equation: FqPolynomial,
        work: &mut WorkBudget,
    ) -> Result<Self, GroebnerError> {
        self.validate_ring(&equation)
            .expect("internal equation must use the basis ring");
        for row in &self.rows {
            work.charge(1)?;
            work.charge(row.polynomial.terms.len())?;
        }
        let mut basis = self.clone();
        let mut pairs = PairQueue::new();
        basis.insert(BasisRow::new(equation), &mut pairs, work)?;
        basis.complete(&mut pairs, work)?;
        Ok(basis)
    }

    /// Restrict the variety over the prime field to points where `polynomial` is nonzero.
    pub(crate) fn with_disequation(
        &self,
        polynomial: &FqPolynomial,
        work: &mut WorkBudget,
    ) -> Result<Self, GroebnerError> {
        let mut exponent = self.field.characteristic() - 1;
        let mut power = self.reduce_with_budget(polynomial, work)?;
        let mut result = FqPolynomial::zero(self.field, self.variables);
        let constant = Monomial::new(vec![0; self.variables]);
        result.add_term(constant.clone(), 1);
        loop {
            if exponent & 1 != 0 {
                result = self.multiply_normal_forms(&result, &power, work)?;
            }
            exponent >>= 1;
            if exponent == 0 {
                break;
            }
            power = self.multiply_normal_forms(&power, &power, work)?;
        }
        // Fermat: on field-valued points, f^(p - 1) = 1 exactly when f != 0.
        result.add_term(constant, self.field.negate(1));
        self.with_equation(result, work)
    }

    pub(crate) fn reduce_with_budget(
        &self,
        polynomial: &FqPolynomial,
        work: &mut WorkBudget,
    ) -> Result<FqPolynomial, GroebnerError> {
        work.charge(polynomial.terms.len())?;
        Ok(self
            .normal_form(BasisRow::new(polynomial.clone()), work)?
            .polynomial)
    }

    fn multiply_normal_forms(
        &self,
        left: &FqPolynomial,
        right: &FqPolynomial,
        work: &mut WorkBudget,
    ) -> Result<FqPolynomial, GroebnerError> {
        let mut product = FqPolynomial::zero(self.field, self.variables);
        for (monomial, &coefficient) in &left.terms {
            product.add_multiple(right, monomial, coefficient, work)?;
        }
        self.reduce_with_budget(&product, work)
    }

    fn validate_ring(&self, polynomial: &FqPolynomial) -> Result<(), GroebnerError> {
        if polynomial.field != self.field {
            return Err(GroebnerError::FieldMismatch);
        }
        validate_arity(self.variables, polynomial.variables)
    }

    fn complete(
        &mut self,
        pairs: &mut PairQueue,
        work: &mut WorkBudget,
    ) -> Result<(), GroebnerError> {
        while let Some(Reverse((sugar, lcm, left, right))) = pairs.pop() {
            work.charge(1)?;
            let row = self.critical_polynomial(sugar, &lcm, left, right, work)?;
            self.insert(row, pairs, work)?;
            if self.is_unit() {
                break;
            }
        }
        Ok(())
    }

    fn insert(
        &mut self,
        row: BasisRow,
        pairs: &mut PairQueue,
        work: &mut WorkBudget,
    ) -> Result<(), GroebnerError> {
        let mut row = self.normal_form(row, work)?;
        let Some((leading, _)) = row.polynomial.leading() else {
            return Ok(());
        };
        if leading.degree == 0 {
            row.polynomial.make_monic(work)?;
            self.rows = vec![row];
            return Ok(());
        }
        let new = self.rows.len();
        work.charge(new)?;
        for (other, prior) in self.rows.iter().enumerate() {
            let prior_lm = prior.leading();
            // Buchberger product criterion for the ordinary polynomial ring.
            if prior_lm.is_coprime(leading) {
                continue;
            }
            let lcm = prior_lm.lcm(leading);
            let sugar = prior
                .shifted_sugar(lcm.degree - prior_lm.degree)?
                .max(row.shifted_sugar(lcm.degree - leading.degree)?);
            pairs.push(Reverse((sugar, lcm, other, new)));
        }
        row.polynomial.make_monic(work)?;
        self.rows.push(row);
        Ok(())
    }

    fn critical_polynomial(
        &self,
        sugar: u128,
        lcm: &Monomial,
        left: usize,
        right: usize,
        work: &mut WorkBudget,
    ) -> Result<BasisRow, GroebnerError> {
        let left = &self.rows[left];
        let right = &self.rows[right];
        let mut polynomial = FqPolynomial::zero(self.field, self.variables);
        polynomial.add_multiple(
            &left.polynomial,
            &lcm.exact_quotient(left.leading()),
            1,
            work,
        )?;
        polynomial.add_multiple(
            &right.polynomial,
            &lcm.exact_quotient(right.leading()),
            self.field.negate(1),
            work,
        )?;
        assert!(
            polynomial
                .leading()
                .is_none_or(|(leading, _)| leading < lcm),
            "S-pair did not cancel its lcm"
        );
        Ok(BasisRow { polynomial, sugar })
    }

    fn normal_form(
        &self,
        mut row: BasisRow,
        work: &mut WorkBudget,
    ) -> Result<BasisRow, GroebnerError> {
        let mut remainder = FqPolynomial::zero(self.field, self.variables);
        while let Some((leading, coefficient)) = row.polynomial.leading() {
            work.charge(1)?;
            let mut reducer = None;
            for divisor in &self.rows {
                work.charge(1)?;
                if divisor.leading().divides(leading) {
                    reducer = Some(divisor);
                    break;
                }
            }
            if let Some(divisor) = reducer {
                let multiplier = leading.exact_quotient(divisor.leading());
                row.sugar = row.sugar.max(divisor.shifted_sugar(multiplier.degree)?);
                let previous = leading.clone();
                row.polynomial.add_multiple(
                    &divisor.polynomial,
                    &multiplier,
                    self.field.negate(coefficient),
                    work,
                )?;
                assert!(
                    row.polynomial
                        .leading()
                        .is_none_or(|(lm, _)| *lm < previous),
                    "non-decreasing prime-field reduction"
                );
            } else {
                let (monomial, value) =
                    row.polynomial.terms.pop_last().expect("known leading term");
                remainder.terms.insert(monomial, value);
            }
        }
        Ok(BasisRow {
            polynomial: remainder,
            sugar: row.sugar,
        })
    }
}

#[derive(Clone, Debug)]
struct BasisRow {
    polynomial: FqPolynomial,
    sugar: u128,
}

impl BasisRow {
    fn new(polynomial: FqPolynomial) -> Self {
        let sugar = polynomial
            .leading()
            .map_or(0, |(leading, _)| leading.degree);
        Self { polynomial, sugar }
    }

    fn leading(&self) -> &Monomial {
        self.polynomial.leading().expect("nonzero basis row").0
    }

    fn shifted_sugar(&self, shift: u128) -> Result<u128, GroebnerError> {
        self.sugar
            .checked_add(shift)
            .ok_or(GroebnerError::SugarOverflow)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Monomial {
    exponents: Box<[u64]>,
    degree: u128,
}

impl Monomial {
    fn new(exponents: Vec<u64>) -> Self {
        let degree = exponents.iter().copied().map(u128::from).sum();
        Self {
            exponents: exponents.into_boxed_slice(),
            degree,
        }
    }

    fn divides(&self, other: &Self) -> bool {
        self.exponents
            .iter()
            .zip(&other.exponents)
            .all(|(a, b)| a <= b)
    }

    fn is_coprime(&self, other: &Self) -> bool {
        self.exponents
            .iter()
            .zip(&other.exponents)
            .all(|(&a, &b)| a == 0 || b == 0)
    }

    fn lcm(&self, other: &Self) -> Self {
        Self::new(
            self.exponents
                .iter()
                .zip(&other.exponents)
                .map(|(&a, &b)| a.max(b))
                .collect(),
        )
    }

    fn times(&self, other: &Self) -> Result<Self, GroebnerError> {
        self.exponents
            .iter()
            .zip(&other.exponents)
            .map(|(&a, &b)| a.checked_add(b).ok_or(GroebnerError::ExponentOverflow))
            .collect::<Result<Vec<_>, _>>()
            .map(Self::new)
    }

    fn exact_quotient(&self, divisor: &Self) -> Self {
        Self::new(
            self.exponents
                .iter()
                .zip(&divisor.exponents)
                .map(|(&a, &b)| a.checked_sub(b).expect("exact monomial division"))
                .collect(),
        )
    }
}

impl Ord for Monomial {
    fn cmp(&self, other: &Self) -> Ordering {
        self.degree.cmp(&other.degree).then_with(|| {
            other
                .exponents
                .iter()
                .rev()
                .cmp(self.exponents.iter().rev())
        })
    }
}

impl PartialOrd for Monomial {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Sugar first, then grevlex LCM and row indices for deterministic ties.
type PairQueue = BinaryHeap<Reverse<(u128, Monomial, usize, usize)>>;
