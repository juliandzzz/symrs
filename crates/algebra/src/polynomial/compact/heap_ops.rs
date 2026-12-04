use std::{
    cmp::Ordering,
    collections::{BinaryHeap, binary_heap::PeekMut},
};

use super::{
    CompactPoly, PackedMonomial, PolynomialError, SmallInt, Term, packed_heap, union_variables,
};

impl CompactPoly {
    /// Multiplies in the union of the input rings using ordered product streams.
    /// Returns `ExponentOverflow` if a monomial exponent exceeds `u32`.
    pub fn mul(&self, other: &Self) -> Result<Self, PolynomialError> {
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
                .collect::<Result<_, _>>()?,
            _ => match packed_heap::multiply(left, right, variables.len()) {
                Some(product) => product,
                None => heap_multiply(left, right)?,
            },
        };
        Ok(Self { variables, terms })
    }

    /// Returns the quotient in the union ring exactly when division succeeds
    /// over the integers. `None` includes a zero divisor or a nonzero remainder.
    pub fn div_exact(&self, divisor: &Self) -> Result<Option<Self>, PolynomialError> {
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
        } else {
            heap_divide(&dividend.terms, &divisor.terms)
        };
        Ok(terms.map(|terms| Self { variables, terms }))
    }
}

impl Term {
    fn div_exact(&self, divisor: &Self) -> Option<Self> {
        Some(Self {
            monomial: self.monomial.div_exact(&divisor.monomial)?,
            coefficient: self.coefficient.div_exact(&divisor.coefficient)?,
        })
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
