use std::collections::BTreeMap;

use symrs_algebra::{AlgExtElem, AlgebraicExtension};

use super::{
    QuantumGroupError,
    coefficients::{accumulate, bilinear, linear},
};

pub type HopfElement = BTreeMap<usize, AlgExtElem>;
pub type SweedlerTensor = BTreeMap<(usize, usize), AlgExtElem>;

/// Finite-dimensional exact Hopf data in a basis adapted to the unit (label 0).
#[derive(Clone, Debug)]
pub struct HopfAlgebra {
    field: AlgebraicExtension,
    products: Vec<Vec<HopfElement>>,
    coproducts: Vec<SweedlerTensor>,
    counits: Vec<AlgExtElem>,
    antipodes: Vec<HopfElement>,
}

impl HopfAlgebra {
    pub fn new(
        field: AlgebraicExtension,
        products: Vec<Vec<HopfElement>>,
        coproducts: Vec<SweedlerTensor>,
        counits: Vec<AlgExtElem>,
        antipodes: Vec<HopfElement>,
    ) -> Result<Self, QuantumGroupError> {
        let mut algebra = Self {
            field,
            products,
            coproducts,
            counits,
            antipodes,
        };
        algebra.validate_tables()?;
        Ok(algebra)
    }

    pub fn dimension(&self) -> usize {
        self.counits.len()
    }

    pub fn unit(&self) -> HopfElement {
        self.basis(0)
    }

    pub fn multiply(
        &self,
        left: &HopfElement,
        right: &HopfElement,
    ) -> Result<HopfElement, QuantumGroupError> {
        bilinear(left, right, |a, b| {
            self.products
                .get(a)
                .and_then(|row| row.get(b))
                .cloned()
                .ok_or(QuantumGroupError::Invalid("Hopf basis index out of bounds"))
        })
    }

    pub fn tensor_multiply(
        &self,
        left: &SweedlerTensor,
        right: &SweedlerTensor,
    ) -> Result<SweedlerTensor, QuantumGroupError> {
        bilinear(left, right, |(a, b), (c, d)| {
            let product = |i, j| {
                self.products
                    .get(i)
                    .and_then(|row: &Vec<_>| row.get(j))
                    .ok_or(QuantumGroupError::Invalid("Hopf basis index out of bounds"))
            };
            super::coefficients::tensor(product(a, c)?, product(b, d)?)
        })
    }

    pub fn coproduct(&self, element: &HopfElement) -> Result<SweedlerTensor, QuantumGroupError> {
        linear(element, |a| {
            self.coproducts
                .get(a)
                .cloned()
                .ok_or(QuantumGroupError::Invalid("Hopf basis index out of bounds"))
        })
    }

    pub fn counit(&self, element: &HopfElement) -> Result<AlgExtElem, QuantumGroupError> {
        element.iter().try_fold(self.field.zero(), |acc, (&a, x)| {
            let epsilon = self
                .counits
                .get(a)
                .ok_or(QuantumGroupError::Invalid("Hopf basis index out of bounds"))?;
            Ok(acc.add(&x.mul(epsilon)?)?)
        })
    }

    pub fn antipode(&self, element: &HopfElement) -> Result<HopfElement, QuantumGroupError> {
        linear(element, |a| {
            self.antipodes
                .get(a)
                .cloned()
                .ok_or(QuantumGroupError::Invalid("Hopf basis index out of bounds"))
        })
    }

    /// Exhaustively verifies the Hopf axioms on the finite basis and its tensor powers.
    pub fn verify_axioms(&self) -> Result<bool, QuantumGroupError> {
        if !self.counits[0].is_one()
            || self.coproducts[0] != BTreeMap::from([((0, 0), self.field.one())])
        {
            return Ok(false);
        }
        for a in 0..self.dimension() {
            if !self.check_basis_axioms(a)? {
                return Ok(false);
            }
            for b in 0..self.dimension() {
                let ab = &self.products[a][b];
                if self.coproduct(ab)?
                    != self.tensor_multiply(&self.coproducts[a], &self.coproducts[b])?
                    || self.counit(ab)? != self.counits[a].mul(&self.counits[b])?
                {
                    return Ok(false);
                }
                for c in 0..self.dimension() {
                    if self.multiply(ab, &self.basis(c))?
                        != self.multiply(&self.basis(a), &self.products[b][c])?
                    {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    fn check_basis_axioms(&self, a: usize) -> Result<bool, QuantumGroupError> {
        let basis = self.basis(a);
        if self.products[0][a] != basis || self.products[a][0] != basis {
            return Ok(false);
        }
        let delta = &self.coproducts[a];
        let left = linear(delta, |(b, c)| {
            Ok(self.coproducts[b]
                .iter()
                .map(|(&(i, j), x)| ((i, j, c), x.clone()))
                .collect())
        })?;
        let right = linear(delta, |(b, c)| {
            Ok(self.coproducts[c]
                .iter()
                .map(|(&(i, j), x)| ((b, i, j), x.clone()))
                .collect())
        })?;
        if left != right {
            return Ok(false);
        }
        for swap in [false, true] {
            let epsilon = linear(delta, |(b, c)| {
                let (b, c) = if swap { (c, b) } else { (b, c) };
                let mut result = BTreeMap::new();
                accumulate(&mut result, c, self.counits[b].clone())?;
                Ok(result)
            })?;
            let convolution = linear(delta, |(b, c)| {
                if swap {
                    self.multiply(&self.basis(b), &self.antipodes[c])
                } else {
                    self.multiply(&self.antipodes[b], &self.basis(c))
                }
            })?;
            let mut identity = BTreeMap::new();
            accumulate(&mut identity, 0, self.counits[a].clone())?;
            if epsilon != basis || convolution != identity {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn basis(&self, a: usize) -> HopfElement {
        BTreeMap::from([(a, self.field.one())])
    }

    fn validate_tables(&mut self) -> Result<(), QuantumGroupError> {
        let n = self.dimension();
        if n == 0
            || self.products.len() != n
            || self.products.iter().any(|row| row.len() != n)
            || self.coproducts.len() != n
            || self.antipodes.len() != n
        {
            return Err(QuantumGroupError::Invalid(
                "incompatible Hopf table dimensions",
            ));
        }
        let field = &self.field;
        for element in self
            .products
            .iter_mut()
            .flatten()
            .chain(&mut self.antipodes)
        {
            if element.iter().any(|(&i, x)| i >= n || x.field() != field) {
                return Err(QuantumGroupError::Invalid(
                    "invalid Hopf basis index or coefficient field",
                ));
            }
            element.retain(|_, x| !x.is_zero());
        }
        for delta in &mut self.coproducts {
            if delta
                .iter()
                .any(|(&(i, j), x)| i.max(j) >= n || x.field() != field)
            {
                return Err(QuantumGroupError::Invalid(
                    "invalid Sweedler tensor index or coefficient field",
                ));
            }
            delta.retain(|_, x| !x.is_zero());
        }
        if self.counits.iter().any(|x| x.field() != field) {
            return Err(QuantumGroupError::Invalid(
                "incompatible counit coefficient field",
            ));
        }
        Ok(())
    }
}
