//! Shared integer kernels for polynomial arithmetic. The modular GCD and
//! evaluation extensions depend on this layer, never the other way round.

use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{BinaryHeap, binary_heap::PeekMut},
};

use super::{
    CompactPoly, PackedMonomial, PolynomialError, SmallInt, Symbol, Term, packed_heap,
    union_variables,
};

impl CompactPoly {
    /// Returns the ambient ring's variables in coefficient evaluation order.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Borrows nonzero terms in strictly descending lexicographic order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&PackedMonomial, &SmallInt)> + '_ {
        self.terms.iter().map(|t| (&t.monomial, &t.coefficient))
    }

    /// Builds a polynomial from a canonical term stream without sorting it.
    /// Returns `None` unless variables strictly increase, monomials have
    /// matching arity and strictly decrease lexicographically, and all
    /// coefficients are nonzero. Empty streams preserve the ambient ring.
    pub fn from_sorted_terms(
        variables: Vec<Symbol>,
        terms: Vec<(PackedMonomial, SmallInt)>,
    ) -> Option<Self> {
        if !variables.windows(2).all(|pair| pair[0] < pair[1])
            || terms
                .iter()
                .any(|(m, c)| m.exponents().len() != variables.len() || c.is_zero())
            || !terms.windows(2).all(|pair| pair[0].0 > pair[1].0)
        {
            return None;
        }
        let terms = terms
            .into_iter()
            .map(|(monomial, coefficient)| Term {
                monomial,
                coefficient,
            })
            .collect();
        Some(Self { variables, terms })
    }

    /// Drops variables whose exponents are zero in every term. The retained
    /// axes keep their order, so no resorting or coefficient merging is needed.
    pub fn trim_unused_variables(mut self) -> Self {
        if self.variables.is_empty() {
            return self;
        }
        if self.terms.is_empty() {
            return Self::default();
        }
        let active = |i| self.terms.iter().any(|term| term.monomial.exponent(i) != 0);
        let Some(unused) = (0..self.variables.len()).find(|&i| !active(i)) else {
            return self;
        };
        let axes: Vec<_> = (0..unused)
            .chain((unused + 1..self.variables.len()).filter(|&i| active(i)))
            .collect();
        self.variables = axes.iter().map(|&i| self.variables[i].clone()).collect();
        let mut exponents = vec![0; axes.len()];
        for term in &mut self.terms {
            for (e, &i) in exponents.iter_mut().zip(&axes) {
                *e = term.monomial.exponent(i);
            }
            term.monomial = PackedMonomial::new(&exponents);
        }
        self
    }

    pub(crate) fn estimated_size_bytes(&self) -> usize {
        let variables = self
            .variables
            .iter()
            .map(|v| size_of::<Symbol>() + v.name().len())
            .sum::<usize>();
        self.terms.iter().fold(variables, |bytes, term| {
            bytes
                .saturating_add(size_of::<Term>())
                .saturating_add(term.monomial.exponents().len() * size_of::<u32>())
                .saturating_add(term.coefficient.bits().div_ceil(8) as usize)
        })
    }

    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn add(&self, other: &Self) -> Self {
        self.merge_sum(other, false)
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.merge_sum(other, true)
    }

    pub fn neg(&self) -> Self {
        self.map_coefficients(&SmallInt::neg)
    }

    pub fn scale(&self, factor: &SmallInt) -> Self {
        if factor.is_zero() {
            return Self {
                variables: self.variables.clone(),
                terms: Vec::new(),
            };
        }
        self.map_coefficients(&|coefficient| coefficient.mul(factor))
    }

    /// Exponentiation in the same ambient ring, with `0^0 = 1`.
    /// Returns `ExponentOverflow` if a monomial exponent exceeds `u32`.
    pub fn pow(&self, exponent: u32) -> Result<Self, PolynomialError> {
        if exponent == 0 {
            return Ok(Self::constant(self.variables.clone(), SmallInt::from(1)));
        }
        // Scan high bits first: every non-square multiply uses the original,
        // typically much smaller, support rather than two expanded powers.
        let mut result = Cow::Borrowed(self);
        for bit in (0..exponent.ilog2()).rev() {
            let square = result.mul(result.as_ref())?;
            result = Cow::Owned(if exponent & (1 << bit) == 0 {
                square
            } else {
                square.mul(self)?
            });
        }
        Ok(result.into_owned())
    }

    /// Returns the nonnegative GCD of all coefficients (`0` for zero).
    pub fn content(&self) -> SmallInt {
        let mut content = SmallInt::from(0);
        for term in &self.terms {
            content = content.gcd(&term.coefficient);
            if content.is_one() {
                break;
            }
        }
        content
    }

    /// Removes the nonnegative integer content without changing the sign.
    pub fn primitive_part(&self) -> Self {
        self.remove_content(&self.content())
    }

    /// Returns the coefficient of the lexicographically greatest term, or `None` for zero.
    pub fn leading_coefficient(&self) -> Option<&SmallInt> {
        self.terms.first().map(|term| &term.coefficient)
    }

    /// Extracts the coefficient of `variables()[variable]^power` in the same ambient
    /// ring. An out-of-range variable or a missing power gives the zero polynomial.
    pub fn coefficient_in(&self, variable: usize, power: u32) -> Self {
        if variable >= self.variables.len() {
            return Self::constant(self.variables.clone(), SmallInt::from(0));
        }
        let mut exponents = vec![0; self.variables.len()];
        exponents[variable] = power;
        let divisor = PackedMonomial::new(&exponents);
        let terms = self
            .terms
            .iter()
            .filter(|term| term.monomial.exponent(variable) == power)
            .map(|term| Term {
                monomial: term.monomial.div_exact(&divisor).expect("matching power"),
                coefficient: term.coefficient.clone(),
            })
            .collect();
        Self {
            variables: self.variables.clone(),
            terms,
        }
    }

    /// Differentiation preserves lexicographic order among the surviving terms.
    /// An out-of-range variable gives the zero polynomial.
    pub fn partial_derivative(&self, variable: usize) -> Self {
        if variable >= self.variables.len() {
            return Self::constant(self.variables.clone(), SmallInt::from(0));
        }
        let mut exponents = vec![0; self.variables.len()];
        exponents[variable] = 1;
        let unit = PackedMonomial::new(&exponents);
        let terms = self
            .terms
            .iter()
            .filter_map(|term| {
                let degree = term.monomial.exponent(variable);
                (degree != 0).then(|| Term {
                    monomial: term.monomial.div_exact(&unit).expect("positive degree"),
                    coefficient: term.coefficient.mul(&SmallInt::from(i64::from(degree))),
                })
            })
            .collect();
        Self {
            variables: self.variables.clone(),
            terms,
        }
    }

    fn merge_sum(&self, other: &Self, subtract: bool) -> Self {
        let variables = union_variables(self.variables(), other.variables());
        let left = self.in_ring(&variables);
        let right = other.in_ring(&variables);
        let mut terms = Vec::with_capacity(left.terms.len() + right.terms.len());
        let mut a = left.terms.iter().peekable();
        let mut b = right.terms.iter().peekable();
        while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
            match x.monomial.cmp(&y.monomial) {
                Ordering::Greater => terms.push(a.next().unwrap().clone()),
                Ordering::Less => terms.push(b.next().unwrap().with_sign(subtract)),
                Ordering::Equal => {
                    let coefficient = if subtract {
                        x.coefficient.sub(&y.coefficient)
                    } else {
                        x.coefficient.add(&y.coefficient)
                    };
                    if !coefficient.is_zero() {
                        terms.push(Term {
                            monomial: x.monomial.clone(),
                            coefficient,
                        });
                    }
                    a.next();
                    b.next();
                }
            }
        }
        terms.extend(a.cloned());
        terms.extend(b.map(|term| term.with_sign(subtract)));
        Self { variables, terms }
    }

    pub(crate) fn in_ring<'a>(&'a self, variables: &[Symbol]) -> Cow<'a, Self> {
        if self.variables == variables {
            return Cow::Borrowed(self);
        }
        let indices = self
            .variables
            .iter()
            .map(|symbol| {
                variables
                    .binary_search(symbol)
                    .expect("target ring includes the input ring")
            })
            .collect::<Vec<_>>();
        let mut exponents = vec![0; variables.len()];
        let terms = self
            .terms
            .iter()
            .map(|term| {
                for (&index, exponent) in indices.iter().zip(term.monomial.exponents()) {
                    exponents[index] = exponent;
                }
                Term {
                    monomial: PackedMonomial::new(&exponents),
                    coefficient: term.coefficient.clone(),
                }
            })
            .collect();
        Cow::Owned(Self {
            variables: variables.to_vec(),
            terms,
        })
    }

    pub(crate) fn constant(variables: Vec<Symbol>, coefficient: SmallInt) -> Self {
        let terms = if coefficient.is_zero() {
            Vec::new()
        } else {
            vec![Term {
                monomial: PackedMonomial::zero(variables.len()),
                coefficient,
            }]
        };
        Self { variables, terms }
    }

    fn map_coefficients(&self, map: &impl Fn(&SmallInt) -> SmallInt) -> Self {
        let terms = self
            .terms
            .iter()
            .map(|term| Term {
                monomial: term.monomial.clone(),
                coefficient: map(&term.coefficient),
            })
            .collect();
        Self {
            variables: self.variables.clone(),
            terms,
        }
    }

    /// Divides all coefficients by their supplied common divisor.
    ///
    /// # Panics
    /// Panics if `content` does not divide every nonzero coefficient exactly.
    pub fn remove_content(&self, content: &SmallInt) -> Self {
        if content.is_one() {
            return self.clone();
        }
        self.map_coefficients(&|coefficient| {
            coefficient
                .div_exact(content)
                .expect("coefficient content divides every term")
        })
    }

    /// Multiplies in the union of the input rings using dense convolution or ordered product streams.
    /// Returns `ExponentOverflow` if a monomial exponent exceeds `u32`, or
    /// `ResourceLimit` when the product exceeds the work or memory budget.
    pub fn mul(&self, other: &Self) -> Result<Self, PolynomialError> {
        symrs_core::check_cancelled()?;
        let variables = union_variables(self.variables(), other.variables());
        let a = self.in_ring(&variables);
        let b = other.in_ring(&variables);
        let (left, right) = if a.terms.len() <= b.terms.len() {
            (&a.terms, &b.terms)
        } else {
            (&b.terms, &a.terms)
        };
        let terms = match left.as_slice() {
            [] => Vec::new(),
            [term] => right
                .iter()
                .map(|other| {
                    Ok(Term {
                        monomial: term
                            .monomial
                            .mul(&other.monomial)
                            .ok_or(PolynomialError::ExponentOverflow)?,
                        coefficient: term.coefficient.mul(&other.coefficient),
                    })
                })
                .collect::<Result<_, PolynomialError>>()?,
            _ => match packed_heap::multiply(left, right, variables.len())? {
                Some(product) => product,
                None => heap_multiply(left, right)?,
            },
        };
        Ok(Self { variables, terms })
    }

    /// Returns the quotient in the union ring exactly when division succeeds
    /// over the integers. `None` includes a zero divisor or a nonzero remainder.
    pub fn div_exact(&self, divisor: &Self) -> Result<Option<Self>, PolynomialError> {
        symrs_core::check_cancelled()?;
        let variables = union_variables(self.variables(), divisor.variables());
        let dividend = self.in_ring(&variables);
        let divisor = divisor.in_ring(&variables);
        let Some(leading) = divisor.terms.first() else {
            return Ok(None);
        };
        let terms = if divisor.terms.len() == 1 {
            dividend
                .terms
                .iter()
                .map(|t| t.div_exact(leading))
                .collect::<Option<Vec<_>>>()
        } else if let Some(last) = dividend.terms.last()
            && last.div_exact(divisor.terms.last().unwrap()).is_none()
        {
            // The trailing product is unique, just like the leading product.
            None
        } else {
            packed_heap::divide_exact(&dividend.terms, &divisor.terms, variables.len())
                .unwrap_or_else(|| heap_divide(&dividend.terms, &divisor.terms))
        };
        symrs_core::check_cancelled()?;
        Ok(terms.map(|terms| Self { variables, terms }))
    }
}

impl Term {
    fn with_sign(&self, negate: bool) -> Self {
        if negate {
            Self {
                monomial: self.monomial.clone(),
                coefficient: self.coefficient.neg(),
            }
        } else {
            self.clone()
        }
    }

    fn div_exact(&self, divisor: &Self) -> Option<Self> {
        Some(Self {
            monomial: self.monomial.div_exact(&divisor.monomial)?,
            coefficient: self.coefficient.div_exact(&divisor.coefficient)?,
        })
    }
}

impl std::ops::Neg for &CompactPoly {
    type Output = CompactPoly;

    fn neg(self) -> CompactPoly {
        CompactPoly::neg(self)
    }
}

impl std::ops::Neg for CompactPoly {
    type Output = CompactPoly;

    fn neg(self) -> CompactPoly {
        CompactPoly::neg(&self)
    }
}

impl std::ops::Add<&CompactPoly> for &CompactPoly {
    type Output = CompactPoly;

    fn add(self, rhs: &CompactPoly) -> CompactPoly {
        CompactPoly::add(self, rhs)
    }
}

impl std::ops::Add<CompactPoly> for CompactPoly {
    type Output = CompactPoly;

    fn add(self, rhs: CompactPoly) -> CompactPoly {
        CompactPoly::add(&self, &rhs)
    }
}

impl std::ops::Add<&CompactPoly> for CompactPoly {
    type Output = CompactPoly;

    fn add(self, rhs: &CompactPoly) -> CompactPoly {
        CompactPoly::add(&self, rhs)
    }
}

impl std::ops::Add<CompactPoly> for &CompactPoly {
    type Output = CompactPoly;

    fn add(self, rhs: CompactPoly) -> CompactPoly {
        CompactPoly::add(self, &rhs)
    }
}

impl std::ops::Sub<&CompactPoly> for &CompactPoly {
    type Output = CompactPoly;

    fn sub(self, rhs: &CompactPoly) -> CompactPoly {
        CompactPoly::sub(self, rhs)
    }
}

impl std::ops::Sub<CompactPoly> for CompactPoly {
    type Output = CompactPoly;

    fn sub(self, rhs: CompactPoly) -> CompactPoly {
        CompactPoly::sub(&self, &rhs)
    }
}

impl std::ops::Sub<&CompactPoly> for CompactPoly {
    type Output = CompactPoly;

    fn sub(self, rhs: &CompactPoly) -> CompactPoly {
        CompactPoly::sub(&self, rhs)
    }
}

impl std::ops::Sub<CompactPoly> for &CompactPoly {
    type Output = CompactPoly;

    fn sub(self, rhs: CompactPoly) -> CompactPoly {
        CompactPoly::sub(self, &rhs)
    }
}

impl std::ops::AddAssign<&CompactPoly> for CompactPoly {
    fn add_assign(&mut self, rhs: &CompactPoly) {
        *self = CompactPoly::add(self, rhs);
    }
}

impl std::ops::AddAssign<CompactPoly> for CompactPoly {
    fn add_assign(&mut self, rhs: CompactPoly) {
        *self = CompactPoly::add(self, &rhs);
    }
}

impl std::ops::SubAssign<&CompactPoly> for CompactPoly {
    fn sub_assign(&mut self, rhs: &CompactPoly) {
        *self = CompactPoly::sub(self, rhs);
    }
}

impl std::ops::SubAssign<CompactPoly> for CompactPoly {
    fn sub_assign(&mut self, rhs: CompactPoly) {
        *self = CompactPoly::sub(self, &rhs);
    }
}

fn heap_multiply(left: &[Term], right: &[Term]) -> Result<Vec<Term>, PolynomialError> {
    // Johnson's ordered rows: only one product per left term enters the heap.
    let mut frontier = ProductFrontier(BinaryHeap::with_capacity(left.len()));
    for row in 0..left.len() {
        frontier
            .seed(left, right, row, 0)
            .ok_or(PolynomialError::ExponentOverflow)?;
    }
    let mut terms = Vec::with_capacity(left.len().max(right.len()));
    while let Some(monomial) = frontier.leading().cloned() {
        symrs_core::check_cancelled()?;
        let coefficient = frontier
            .take_coefficient(left, right, &monomial)
            .ok_or(PolynomialError::ExponentOverflow)?;
        if !coefficient.is_zero() {
            terms.push(Term {
                monomial,
                coefficient,
            });
        }
    }
    Ok(terms)
}

fn heap_divide(dividend: &[Term], divisor: &[Term]) -> Option<Vec<Term>> {
    // Each accepted quotient term starts a stream over the divisor's tail.
    // Merge those streams with the dividend, canceling its leading terms in order.
    let mut frontier = ProductFrontier(BinaryHeap::new());
    let mut quotient = Vec::new();
    let mut pending = dividend.iter().peekable();
    while let Some(monomial) = pending
        .peek()
        .map(|term| &term.monomial)
        .max(frontier.leading())
        .cloned()
    {
        symrs_core::check_cancelled().ok()?;
        let generated = frontier.take_coefficient(&quotient, divisor, &monomial)?;
        let coefficient = if pending.peek().is_some_and(|term| term.monomial == monomial) {
            pending.next().unwrap().coefficient.sub(&generated)
        } else {
            generated.neg()
        };
        if !coefficient.is_zero() {
            let term = Term {
                monomial,
                coefficient,
            }
            .div_exact(&divisor[0])?;
            let row = quotient.len();
            quotient.push(term);
            // A tail product overflowing u32 rejects the quotient: in an exact
            // product each variable degree is the sum of the two input degrees.
            frontier.seed(&quotient, divisor, row, 1)?;
        }
    }
    Some(quotient)
}

struct ProductFrontier(BinaryHeap<Product>);

impl ProductFrontier {
    fn leading(&self) -> Option<&PackedMonomial> {
        self.0.peek().map(|product| &product.monomial)
    }

    fn seed(&mut self, left: &[Term], right: &[Term], row: usize, column: usize) -> Option<()> {
        let monomial = left[row].monomial.mul(&right[column].monomial)?;
        self.0.push(Product {
            monomial,
            row,
            column,
        });
        Some(())
    }

    fn take_coefficient(
        &mut self,
        left: &[Term],
        right: &[Term],
        key: &PackedMonomial,
    ) -> Option<SmallInt> {
        let mut coefficient = SmallInt::from(0);
        while self.leading() == Some(key) {
            let mut product = self.0.peek_mut().unwrap();
            let a = &left[product.row];
            let b = &right[product.column];
            coefficient = coefficient.add(&a.coefficient.mul(&b.coefficient));
            let next_column = product.column + 1;
            if let Some(next) = right.get(next_column) {
                product.monomial = a.monomial.mul(&next.monomial)?;
                product.column = next_column;
            } else {
                PeekMut::pop(product);
            }
        }
        Some(coefficient)
    }
}

struct Product {
    monomial: PackedMonomial,
    row: usize,
    column: usize,
}

impl PartialEq for Product {
    fn eq(&self, other: &Self) -> bool {
        self.monomial == other.monomial
    }
}

impl Eq for Product {}

impl PartialOrd for Product {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Product {
    fn cmp(&self, other: &Self) -> Ordering {
        self.monomial.cmp(&other.monomial)
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use super::*;

    fn polynomial<const N: usize>(terms: &[([u32; N], i128)]) -> CompactPoly {
        CompactPoly {
            variables: (0..N).map(|i| Symbol::new(format!("x{i:03}"))).collect(),
            terms: terms
                .iter()
                .map(|&(powers, value)| Term {
                    monomial: PackedMonomial::new(&powers),
                    coefficient: SmallInt::from(BigInt::from(value)),
                })
                .collect(),
        }
    }

    #[test]
    fn sorted_terms_validate_the_entire_ring_and_stream() {
        let original = polynomial(&[([2, 0], i128::MAX), ([1, 9], -3), ([0, 0], 1)]);
        let ring = original.variables().to_vec();
        let terms: Vec<_> = original
            .terms()
            .map(|(m, c)| (m.clone(), c.clone()))
            .collect();
        assert_eq!(original.terms().len(), 3);
        assert_eq!(
            CompactPoly::from_sorted_terms(ring.clone(), terms.clone()),
            Some(original)
        );
        let zero = CompactPoly::from_sorted_terms(ring.clone(), vec![]).unwrap();
        assert!(zero.is_zero());
        assert_eq!(zero.variables(), ring);
        let [x, y] = [ring[0].clone(), ring[1].clone()];
        for invalid in [vec![y, x.clone()], vec![x.clone(), x]] {
            assert!(CompactPoly::from_sorted_terms(invalid, vec![]).is_none());
        }
        for invalid in [
            vec![terms[1].clone(), terms[0].clone()],
            vec![terms[0].clone(); 2],
            vec![(PackedMonomial::zero(1), 1.into())],
            vec![(PackedMonomial::zero(2), 0.into())],
        ] {
            assert!(CompactPoly::from_sorted_terms(ring.clone(), invalid).is_none());
        }
    }

    #[test]
    fn trim_unused_variables_preserves_only_active_axes_in_order() {
        let scalar = polynomial(&[([], 7)]);
        assert_eq!(scalar.clone().trim_unused_variables(), scalar);
        assert_eq!(
            polynomial::<2>(&[]).trim_unused_variables(),
            CompactPoly::default()
        );
        assert_eq!(polynomial(&[([0, 0], 7)]).trim_unused_variables(), scalar);
        let full = polynomial(&[([1, 0], 1), ([0, 2], -3)]);
        assert_eq!(full.clone().trim_unused_variables(), full);
        let partial = polynomial(&[([0, 2, 0, 1], 3), ([0, 1, 0, 9], -4)]);
        let mut expected = polynomial(&[([2, 1], 3), ([1, 9], -4)]);
        expected.variables = vec![partial.variables[1].clone(), partial.variables[3].clone()];
        assert_eq!(partial.trim_unused_variables(), expected);
    }

    fn check_product(quotient: &CompactPoly, divisor: &CompactPoly, packed: bool) {
        let dividend = CompactPoly {
            variables: quotient.variables.clone(),
            terms: heap_multiply(&quotient.terms, &divisor.terms).unwrap(),
        };
        let result =
            packed_heap::divide_exact(&dividend.terms, &divisor.terms, dividend.variables.len());
        assert_eq!(result, packed.then(|| Some(quotient.terms.clone())));
        assert_eq!(
            dividend.div_exact(divisor).unwrap().as_ref(),
            Some(quotient)
        );
    }

    #[test]
    fn projections_retain_ambient_ring_and_descending_lex_order() {
        let p = polynomial(&[([3, 0], -6), ([2, 4], 12), ([0, 4], 18), ([0, 0], 24)]);
        assert_eq!(p.leading_coefficient(), Some(&SmallInt::from(-6)));
        assert_eq!(
            p.coefficient_in(1, 4),
            polynomial(&[([2, 0], 12), ([0, 0], 18)])
        );
        assert_eq!(
            p.coefficient_in(1, 0),
            polynomial(&[([3, 0], -6), ([0, 0], 24)])
        );
        assert_eq!(
            p.partial_derivative(0),
            polynomial(&[([2, 0], -18), ([1, 4], 24)])
        );
        assert_eq!(p.remove_content(&p.content()).scale(&p.content()), p);
        for zero in [
            p.coefficient_in(1, 2),
            p.coefficient_in(2, 0),
            p.partial_derivative(2),
        ] {
            assert_eq!(zero.variables(), p.variables());
            assert_eq!(zero.leading_coefficient(), None);
            assert_eq!(zero.primitive_part(), zero);
        }
    }

    #[test]
    fn packed_division_uses_guarded_single_and_double_word_keys() {
        let quotient = polynomial(&[([3, 0], -2), ([0, 3], 7), ([0, 0], 1)]);
        let divisor = polynomial(&[([1, 2], 3), ([0, 1], -7), ([0, 0], 5)]);
        check_product(&quotient, &divisor, true);
        // The native layout overflows, but temporary guarded lanes fit 64 bits.
        check_product(
            &polynomial(&[([0, 1], 3), ([0, 0], -1)]),
            &polynomial(&[([u32::MAX, 0], 1), ([0, 0], 1)]),
            true,
        );
        // Exercise the guard in bit 127 of a completely full layout.
        check_product(
            &polynomial(&[([2; 4], -5), ([0; 4], 3)]),
            &polynomial(&[([1 << 30; 4], 2), ([0; 4], 1)]),
            true,
        );
        // 8 lanes of 11 bits fit a double word; 12 need the generic heap.
        check_product(
            &polynomial(&[([2; 8], 5), ([0; 8], -3)]),
            &polynomial(&[([1000; 8], -2), ([0; 8], 1)]),
            true,
        );
        check_product(
            &polynomial(&[([2; 12], 5), ([0; 12], -3)]),
            &polynomial(&[([1000; 12], -2), ([0; 12], 1)]),
            false,
        );
    }

    #[test]
    fn packed_division_widens_or_restarts_on_overflow() {
        let divisor = polynomial(&[([1], -1), ([0], -1)]);
        check_product(&polynomial(&[([1], 1 << 63), ([0], -3)]), &divisor, true);
        check_product(&polynomial(&[([2], 1 << 89), ([0], 7)]), &divisor, true);

        // Every input coefficient fits i128, but the mixed product -m² does not.
        let c = i128::MAX.isqrt();
        let m = c + 1;
        check_product(
            &polynomial(&[([2], 1), ([1], -m), ([0], c)]),
            &polynomial(&[([2], 1), ([1], m), ([0], c)]),
            false,
        );
        // MIN / -1 is exact but its positive quotient is not a signed i128.
        let wide = polynomial(&[([1], 1)]).scale(&SmallInt::from(BigInt::from(1) << 127usize));
        check_product(&wide, &divisor, false);
        check_product(&wide.scale(&SmallInt::from(2)), &divisor, false);
    }

    #[test]
    fn exact_division_handles_empty_gaps_and_nonzero_remainders() {
        let zero = polynomial::<2>(&[]);
        let divisor = polynomial(&[([1, 1], 2), ([0, 0], 1)]);
        assert_eq!(zero.div_exact(&divisor).unwrap(), Some(zero.clone()));
        assert_eq!(divisor.div_exact(&zero).unwrap(), None);
        assert_eq!(zero.div_exact(&zero).unwrap(), None);
        for dividend in [
            polynomial(&[([2, 2], 3), ([0, 0], 1)]), // non-integral coefficient
            polynomial(&[([2, 0], 2), ([0, 0], 1)]), // borrow in the low lane
            polynomial(&[([2, 2], 4), ([1, 1], 4), ([0, 0], 2)]), // leftover tail
        ] {
            assert_eq!(
                packed_heap::divide_exact(&dividend.terms, &divisor.terms, 2),
                Some(None)
            );
            assert_eq!(dividend.div_exact(&divisor).unwrap(), None);
        }
        let monomial = polynomial(&[([1, 1], 2)]);
        assert_eq!(divisor.div_exact(&monomial).unwrap(), None);
        let square = monomial.pow(2).unwrap();
        assert_eq!(square.div_exact(&monomial).unwrap(), Some(monomial));

        // The heap alone supplies all intermediate powers of x.
        let dividend = polynomial(&[([40], 1), ([0], -1)]);
        let divisor = polynomial(&[([1], 1), ([0], -1)]);
        let quotient = dividend.div_exact(&divisor).unwrap().unwrap();
        assert_eq!(quotient.term_count(), 40);
        assert_eq!(quotient.mul(&divisor).unwrap(), dividend);
    }

    #[test]
    fn exact_division_of_five_variable_degree_sixteen_product() {
        let factor = |k: i128| {
            let mut terms = Vec::new();
            for i in 0..5 {
                let mut powers = [0; 5];
                powers[i] = 1;
                terms.push((powers, 1 + i as i128 * k));
            }
            terms.push(([0; 5], 1));
            polynomial(&terms)
                .pow(4)
                .unwrap()
                .add(&polynomial(&[([0; 5], k)]))
        };
        let common = factor(1);
        let left = common.mul(&factor(2)).unwrap();
        let right = common.mul(&factor(3)).unwrap();
        let product = left.mul(&right).unwrap();
        assert_eq!((product.term_count(), right.term_count()), (20_349, 1_287));
        assert_eq!(
            packed_heap::divide_exact(&product.terms, &right.terms, 5),
            Some(Some(left.terms))
        );
    }
}
