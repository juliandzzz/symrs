use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_algebra::{AlgExtElem, AlgebraicExtension};
use symrs_core::Expr;

use super::{
    HopfAlgebra, HopfElement, PbwMonomial, QuantumGroupError,
    coefficients::{bilinear, tensor},
    pbw::Parameter,
};

impl HopfAlgebra {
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
