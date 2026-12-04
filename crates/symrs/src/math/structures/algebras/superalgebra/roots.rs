use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::Zero;

use super::{LieSuperalgebra, Parity, SuperalgebraError, lie::Kind};

/// Roots in ambient epsilon/delta coordinates and a chosen positive system.
#[derive(Clone, Debug)]
pub struct SuperRootSystem {
    metric: Vec<i64>,
    roots: BTreeMap<Vec<i64>, Parity>,
    positive: BTreeSet<Vec<i64>>,
}

impl LieSuperalgebra {
    pub fn root_system(&self) -> SuperRootSystem {
        let (kind, even, odd) = self.family();
        let (p, q) = if kind == Kind::Osp {
            (even / 2, odd / 2)
        } else {
            (even, odd)
        };
        let metric = (0..p + q).map(|i| if i < p { 1 } else { -1 }).collect();
        let weight = |i| ambient_weight(kind, even, odd, i);
        let roots: BTreeMap<_, _> = self
            .basis()
            .iter()
            .filter_map(|basis| {
                let ((i, j), _) = basis.entries().next().expect("nonzero basis element");
                let root: Vec<_> = weight(i)
                    .into_iter()
                    .zip(weight(j))
                    .map(|(x, y)| x - y)
                    .collect();
                root.iter()
                    .any(|&a| a != 0)
                    .then_some((root, basis.parity()))
            })
            .collect();
        let positive = roots
            .keys()
            .filter(|r| r.iter().find(|&&x| x != 0).is_some_and(|&x| x > 0))
            .cloned()
            .collect();
        SuperRootSystem {
            metric,
            roots,
            positive,
        }
    }
}

impl SuperRootSystem {
    pub fn roots(&self) -> impl Iterator<Item = (&[i64], Parity)> + '_ {
        self.roots
            .iter()
            .map(|(root, &degree)| (root.as_slice(), degree))
    }

    pub fn positive_roots(&self) -> impl Iterator<Item = (&[i64], Parity)> + '_ {
        self.positive
            .iter()
            .map(|root| (root.as_slice(), self.roots[root]))
    }

    pub fn simple_roots(&self) -> Vec<Vec<i64>> {
        let mut roots: Vec<_> = self
            .positive
            .iter()
            .filter(|root| {
                !self.positive.iter().any(|a| {
                    let b: Vec<_> = root.iter().zip(a).map(|(x, y)| x - y).collect();
                    self.positive.contains(&b)
                })
            })
            .cloned()
            .collect();
        roots.reverse();
        roots
    }

    pub fn is_isotropic_odd(&self, root: &[i64]) -> bool {
        self.roots.get(root) == Some(&Parity::Odd) && self.pairing(root, root) == 0
    }

    /// Cartan entries are 2(alpha_i,alpha_j)/(alpha_i,alpha_i) on
    /// nonisotropic rows, and the unrescaled form on isotropic rows.
    pub fn cartan_matrix(&self) -> Vec<Vec<BigRational>> {
        let roots = self.simple_roots();
        roots
            .iter()
            .map(|a| {
                let norm = self.pairing(a, a);
                roots
                    .iter()
                    .map(|b| {
                        let inner = self.pairing(a, b);
                        if norm == 0 {
                            BigRational::from_integer(inner.into())
                        } else {
                            BigRational::new((2 * inner).into(), norm.into())
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Odd reflection changes the sign of precisely the selected simple isotropic root.
    pub fn odd_reflection(&self, root: &[i64]) -> Result<Self, SuperalgebraError> {
        if !self.is_isotropic_odd(root) || !self.simple_roots().iter().any(|r| r == root) {
            return Err(SuperalgebraError::Invalid(
                "odd reflections require a simple isotropic odd root",
            ));
        }
        let mut reflected = self.clone();
        reflected.positive.remove(root);
        reflected.positive.insert(root.iter().map(|x| -x).collect());
        Ok(reflected)
    }

    pub fn weyl_vector(&self) -> Vec<BigRational> {
        let mut twice_rho = vec![num_bigint::BigInt::zero(); self.metric.len()];
        for (root, parity) in self.positive_roots() {
            for (x, &y) in twice_rho.iter_mut().zip(root) {
                *x += if parity == Parity::Even { y } else { -y };
            }
        }
        twice_rho
            .into_iter()
            .map(|x| BigRational::new(x, 2.into()))
            .collect()
    }

    /// Positive isotropic roots satisfying the BPS shortening condition.
    pub fn atypical_roots(
        &self,
        highest_weight: &[BigRational],
    ) -> Result<Vec<Vec<i64>>, SuperalgebraError> {
        if highest_weight.len() != self.metric.len() {
            return Err(SuperalgebraError::Invalid("weight dimension mismatch"));
        }
        let shifted: Vec<_> = highest_weight
            .iter()
            .zip(self.weyl_vector())
            .map(|(x, y)| x + y)
            .collect();
        Ok(self
            .positive_roots()
            .filter(|(root, _)| {
                self.is_isotropic_odd(root)
                    && root
                        .iter()
                        .zip(&shifted)
                        .zip(&self.metric)
                        .map(|((&a, b), &d)| b * num_bigint::BigInt::from(a * d))
                        .sum::<BigRational>()
                        .is_zero()
            })
            .map(|(root, _)| root.to_vec())
            .collect())
    }

    fn pairing(&self, a: &[i64], b: &[i64]) -> i64 {
        a.iter()
            .zip(b)
            .zip(&self.metric)
            .map(|((&x, &y), &d)| x * y * d)
            .sum()
    }
}

fn ambient_weight(kind: Kind, even: usize, odd: usize, i: usize) -> Vec<i64> {
    if kind != Kind::Osp {
        let mut weight = vec![0; even + odd];
        weight[i] = 1;
        return weight;
    }
    let (p, q) = (even / 2, odd / 2);
    let mut weight = vec![0; p + q];
    match i {
        i if i < p => weight[i] = 1,
        i if i < 2 * p => weight[i - p] = -1,
        i if i < even => (),
        i if i < even + q => weight[p + i - even] = 1,
        i => weight[p + i - even - q] = -1,
    }
    weight
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_reflection_changes_the_simple_borel_and_preserves_root_set() {
        let roots = LieSuperalgebra::gl(2, 1).unwrap().root_system();
        assert_eq!(roots.simple_roots(), [vec![1, -1, 0], vec![0, 1, -1]]);
        let beta = [0, 1, -1];
        let reflected = roots.odd_reflection(&beta).unwrap();
        assert_eq!(reflected.simple_roots(), [vec![1, 0, -1], vec![0, -1, 1]]);
        assert_eq!(
            reflected
                .odd_reflection(&[0, -1, 1])
                .unwrap()
                .simple_roots(),
            roots.simple_roots()
        );
        assert_eq!(
            roots.atypical_roots(&vec![BigRational::zero(); 3]).unwrap(),
            [beta.to_vec()]
        );
    }

    #[test]
    fn orthosymplectic_roots_respect_isotropy_and_weight_multiplicities() {
        let root_system = LieSuperalgebra::osp(3, 1).unwrap().root_system();
        assert_eq!(
            root_system
                .roots()
                .filter(|(_, p)| *p == Parity::Odd)
                .count(),
            6
        );
        assert_eq!(
            root_system
                .roots()
                .filter(|(r, _)| root_system.is_isotropic_odd(r))
                .count(),
            4
        );
        assert_eq!(root_system.simple_roots().len(), 2);
    }
}
