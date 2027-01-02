use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_algebra::{AlgExtElem, AlgebraicExtension};
use symrs_core::Expr;

use super::{
    PbwMonomial, QuantumGroupError,
    coefficients::{accumulate, bilinear, linear, tensor},
    pbw::Parameter,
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
            tensor(product(a, c)?, product(b, d)?)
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

    /// Finite group algebra with basis indexed by the product table, identity 0.
    pub fn group_algebra(product: &[Vec<usize>]) -> Result<Self, QuantumGroupError> {
        let n = product.len();
        if n == 0
            || product
                .iter()
                .any(|row| row.len() != n || row.iter().any(|&a| a >= n))
        {
            return Err(QuantumGroupError::Invalid(
                "invalid group table shape or index",
            ));
        }
        let inverse = (0..n)
            .map(|a| (0..n).find(|&b| product[a][b] == 0 && product[b][a] == 0))
            .collect::<Option<Vec<_>>>()
            .ok_or(QuantumGroupError::Invalid("group inverse does not exist"))?;
        for a in 0..n {
            if product[a][0] != a || product[0][a] != a {
                return Err(QuantumGroupError::Invalid("invalid group identity"));
            }
            for b in 0..n {
                if (0..n).any(|c| product[product[a][b]][c] != product[a][product[b][c]]) {
                    return Err(QuantumGroupError::Invalid("nonassociative group table"));
                }
            }
        }
        let field = rational_field()?;
        let one = field.one();
        let products = product
            .iter()
            .map(|row| row.iter().map(|&i| singleton(i, &one)).collect())
            .collect();
        let coproducts = (0..n).map(|i| singleton((i, i), &one)).collect();
        let antipodes = inverse.into_iter().map(|i| singleton(i, &one)).collect();
        Self::new(field, products, coproducts, vec![one; n], antipodes)
    }

    /// Taft algebra with `K X = q X K`, Delta(X) = X⊗1 + K⊗X.
    /// The basis index for K^i X^j is i*order+j.
    pub fn taft(order: u32, q: AlgExtElem) -> Result<Self, QuantumGroupError> {
        check_primitive(order, &q)?;
        let n = usize::try_from(order).expect("u32 fits usize");
        let dim = n
            .checked_mul(n)
            .ok_or(QuantumGroupError::Invalid("Taft dimension overflow"))?;
        let one = q.field().one();
        let product = |a: usize, b: usize| {
            let (i, j, k, l) = (a / n, a % n, b / n, b % n);
            if j + l >= n {
                return Ok(BTreeMap::new());
            }
            let exponent = -((((j as u64) * (k as u64)) % u64::from(order)) as i64);
            Ok(singleton(((i + k) % n) * n + j + l, &q.pow(exponent)?))
        };
        let antipode_x = singleton((n - 1) * n + 1, &one.neg());
        let delta_x = BTreeMap::from([((1, 0), one.clone()), ((n, 1), one.clone())]);
        let (mut coproducts, mut counits, mut antipodes) = (Vec::new(), Vec::new(), Vec::new());
        for a in 0..dim {
            let (i, j) = (a / n, a % n);
            let k_inverse = singleton(((n - i) % n) * n, &one);
            let mut delta = singleton((i * n, i * n), &one);
            let mut anti = k_inverse;
            for _ in 0..j {
                delta = bilinear(&delta, &delta_x, |(a, b), (c, d)| {
                    tensor(&product(a, c)?, &product(b, d)?)
                })?;
                anti = bilinear(&antipode_x, &anti, product)?;
            }
            coproducts.push(delta);
            counits.push(if j == 0 {
                one.clone()
            } else {
                q.field().zero()
            });
            antipodes.push(anti);
        }
        Self::new(
            q.field().clone(),
            multiplication_table(dim, product)?,
            coproducts,
            counits,
            antipodes,
        )
    }

    pub fn sweedler() -> Result<Self, QuantumGroupError> {
        Self::taft(2, rational_field()?.one().neg())
    }

    /// Restricted small quantum sl2 at a primitive odd root with K^l=1 and E^l=F^l=0.
    /// Unit first; the basis index is `(f*order+e)*order+(k mod order)`.
    pub fn small_quantum_sl2(order: u32, q: AlgExtElem) -> Result<Self, QuantumGroupError> {
        check_primitive(order, &q)?;
        if order.is_multiple_of(2) {
            return Err(QuantumGroupError::Invalid(
                "small quantum sl2 expects odd order",
            ));
        }
        let n = usize::try_from(order).expect("u32 fits usize");
        let dim = n.checked_pow(3).ok_or(QuantumGroupError::Invalid(
            "small quantum group dimension overflow",
        ))?;
        let parameter = Parameter::new(q.clone(), Some(order))?;
        let basis =
            |i: usize| PbwMonomial::new((i / n / n) as u32, (i % n) as i64, ((i / n) % n) as u32);
        let index = |m: PbwMonomial| {
            (m.f_power() as usize * n + m.e_power() as usize) * n
                + m.k_power().rem_euclid(i64::from(order)) as usize
        };
        let product = |a, b| {
            Ok(parameter
                .product(basis(a), basis(b))?
                .into_iter()
                .map(|(m, x)| (index(m), x))
                .collect())
        };
        let mut coproducts = Vec::new();
        let mut counits = Vec::new();
        let mut antipodes = Vec::new();
        for i in 0..dim {
            let m = basis(i);
            coproducts.push(
                parameter
                    .coproduct(m)?
                    .into_iter()
                    .map(|((a, b), x)| ((index(a), index(b)), x))
                    .collect(),
            );
            counits.push(parameter.counit(m));
            antipodes.push(
                parameter
                    .antipode(m)?
                    .into_iter()
                    .map(|(a, x)| (index(a), x))
                    .collect(),
            );
        }
        Self::new(
            q.field().clone(),
            multiplication_table(dim, product)?,
            coproducts,
            counits,
            antipodes,
        )
    }
}

fn multiplication_table(
    dim: usize,
    product: impl Fn(usize, usize) -> Result<HopfElement, QuantumGroupError>,
) -> Result<Vec<Vec<HopfElement>>, QuantumGroupError> {
    (0..dim)
        .map(|a| (0..dim).map(|b| product(a, b)).collect())
        .collect()
}

fn check_primitive(order: u32, q: &AlgExtElem) -> Result<(), QuantumGroupError> {
    if order < 2 || !q.pow(i64::from(order))?.is_one() {
        return Err(QuantumGroupError::Invalid(
            "expected a primitive root of the given order",
        ));
    }
    for d in (1..=order / 2).filter(|d| order.is_multiple_of(*d)) {
        if q.pow(i64::from(d))?.is_one() {
            return Err(QuantumGroupError::Invalid("root is not primitive"));
        }
    }
    Ok(())
}

fn rational_field() -> Result<AlgebraicExtension, QuantumGroupError> {
    Ok(AlgebraicExtension::new(
        [
            BigRational::from_integer((-1).into()),
            BigRational::from_integer(1.into()),
        ],
        Expr::integer(1),
    )?)
}

fn singleton<K: Ord>(i: K, one: &AlgExtElem) -> BTreeMap<K, AlgExtElem> {
    BTreeMap::from([(i, one.clone())])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_examples_satisfy_hopf_axioms_on_every_basis_tuple() {
        let field = AlgebraicExtension::new(
            [1, 1, 1].map(|x| BigRational::from_integer(x.into())),
            Expr::symbol("zeta3"),
        )
        .unwrap();
        let group =
            HopfAlgebra::group_algebra(&[vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]]).unwrap();
        let taft = HopfAlgebra::taft(3, field.generator()).unwrap();
        let small = HopfAlgebra::small_quantum_sl2(3, field.generator()).unwrap();
        for algebra in [group, HopfAlgebra::sweedler().unwrap(), taft, small] {
            assert!(
                algebra.verify_axioms().unwrap(),
                "dimension {}",
                algebra.dimension()
            );
        }
    }
}
