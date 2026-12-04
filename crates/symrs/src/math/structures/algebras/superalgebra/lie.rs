use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs_core::Expr;

use super::{Parity, SuperMatrix, SuperalgebraError};

#[derive(Clone, Debug)]
pub struct SuperGenerator {
    degree: Parity,
    pivot: (usize, usize),
    entries: BTreeMap<(usize, usize), i64>,
}

impl SuperGenerator {
    pub fn parity(&self) -> Parity {
        self.degree
    }
    pub fn entries(&self) -> impl Iterator<Item = ((usize, usize), i64)> + '_ {
        self.entries.iter().map(|(&ij, &x)| (ij, x))
    }
}

/// Matrix Lie superalgebra in the standard homogeneous matrix-unit basis
/// or, for osp, in a split orthosymplectic basis over Q.
#[derive(Clone, Debug)]
pub struct LieSuperalgebra {
    kind: Kind,
    even: usize,
    odd: usize,
    basis: Vec<SuperGenerator>,
}

impl LieSuperalgebra {
    pub fn gl(even: usize, odd: usize) -> Result<Self, SuperalgebraError> {
        Self::linear(Kind::Gl, even, odd)
    }
    pub fn sl(even: usize, odd: usize) -> Result<Self, SuperalgebraError> {
        Self::linear(Kind::Sl, even, odd)
    }

    /// Orthosymplectic algebra on a space of dimension m|2n.
    pub fn osp(m: usize, n: usize) -> Result<Self, SuperalgebraError> {
        let odd = n.checked_mul(2).ok_or(SuperalgebraError::Invalid(
            "orthosymplectic dimension overflow",
        ))?;
        let size = checked_size(m, odd)?;
        let form: Vec<_> = (0..size)
            .map(|i| {
                if i < m {
                    split_partner(i, m / 2)
                } else {
                    m + split_partner(i - m, n)
                }
            })
            .collect();
        let mut basis = Vec::new();
        let mut seen = BTreeSet::new();
        for i in 0..size {
            for j in 0..size {
                if !seen.insert((i, j)) {
                    continue;
                }
                let partner = (form[j], form[i]);
                seen.insert(partner);
                let degree = degree(m, i, j);
                let st_sign = index_parity(m, i).commute_sign(degree);
                let form_sign = |k| if k >= m + n { -1 } else { 1 };
                let mirror = -st_sign * form_sign(i) * form_sign(j);
                if partner == (i, j) && mirror < 0 {
                    continue;
                }
                let mut entries = BTreeMap::from([((i, j), 1)]);
                if partner != (i, j) {
                    entries.insert(partner, mirror);
                }
                basis.push(SuperGenerator {
                    degree,
                    pivot: (i, j),
                    entries,
                });
            }
        }
        Ok(Self {
            kind: Kind::Osp,
            even: m,
            odd,
            basis,
        })
    }

    pub fn basis(&self) -> &[SuperGenerator] {
        &self.basis
    }

    pub fn dimension(&self) -> usize {
        self.basis.len()
    }

    pub(super) fn basis_degrees(&self) -> impl Iterator<Item = Parity> + '_ {
        self.basis.iter().map(SuperGenerator::parity)
    }

    pub(super) fn trace_gram(&self) -> Vec<Vec<BigRational>> {
        self.basis
            .iter()
            .map(|x| {
                self.basis
                    .iter()
                    .map(|y| {
                        let trace: i64 = x
                            .entries()
                            .map(|((a, b), c)| {
                                c * y.entries.get(&(b, a)).copied().unwrap_or_default()
                            })
                            .sum();
                        BigRational::from_integer(trace.into())
                    })
                    .collect()
            })
            .collect()
    }

    pub(super) fn symmetrized_triple_trace(&self, a: usize, b: usize, c: usize) -> i64 {
        let [x, y, z] = [a, b, c].map(|i| &self.basis[i]);
        triple_trace(x, y, z) + triple_trace(y, x, z)
    }

    pub fn generator_matrix(&self, i: usize) -> Result<SuperMatrix, SuperalgebraError> {
        let generator = self
            .basis
            .get(i)
            .ok_or(SuperalgebraError::Invalid("Lie basis index out of bounds"))?;
        let size = self.even + self.odd;
        let mut entries = vec![vec![Expr::integer(0); size]; size];
        for ((a, b), x) in generator.entries() {
            entries[a][b] = Expr::integer(x);
        }
        SuperMatrix::from_expr_rows(self.even, entries)
    }

    /// Gives the exact structure constants in the ordered homogeneous basis.
    pub fn super_bracket(&self, a: usize, b: usize) -> Option<BTreeMap<usize, i64>> {
        Some(self.coordinates(&bracket(self.basis.get(a)?, self.basis.get(b)?)))
    }

    pub fn verify_super_jacobi(&self) -> bool {
        let dim = self.basis.len();
        let mut brackets = vec![vec![BTreeMap::new(); dim]; dim];
        for (i, row) in brackets.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                let matrix = bracket(&self.basis[i], &self.basis[j]);
                *entry = self.coordinates(&matrix);
                let mut rebuilt = BTreeMap::new();
                for (&k, &coefficient) in &*entry {
                    for (ij, value) in self.basis[k].entries() {
                        accumulate(&mut rebuilt, ij, coefficient * value);
                    }
                }
                if rebuilt != matrix {
                    return false;
                }
            }
        }
        for a in 0..dim {
            for b in 0..dim {
                for c in 0..dim {
                    let mut sum = BTreeMap::new();
                    for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)] {
                        let sign = self.basis[x].degree.commute_sign(self.basis[z].degree);
                        for (&u, &k) in &brackets[y][z] {
                            for (&v, &l) in &brackets[x][u] {
                                accumulate(&mut sum, v, sign * k * l);
                            }
                        }
                    }
                    if !sum.is_empty() {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(super) fn family(&self) -> (Kind, usize, usize) {
        (self.kind, self.even, self.odd)
    }

    fn linear(kind: Kind, even: usize, odd: usize) -> Result<Self, SuperalgebraError> {
        let n = checked_size(even, odd)?;
        let size = n * n;
        let mut basis = Vec::with_capacity(size);
        for i in 0..n {
            for j in 0..n {
                if kind == Kind::Sl && i == j && i + 1 == n {
                    continue;
                }
                let mut entries = BTreeMap::from([((i, j), 1)]);
                if kind == Kind::Sl && i == j {
                    let sign = if index_parity(even, i) == index_parity(even, n - 1) {
                        -1
                    } else {
                        1
                    };
                    entries.insert((n - 1, n - 1), sign);
                }
                basis.push(SuperGenerator {
                    degree: degree(even, i, j),
                    pivot: (i, j),
                    entries,
                });
            }
        }
        if kind == Kind::Sl && odd == 0 {
            basis.sort_by_key(|g| (g.pivot.1.cmp(&g.pivot.0), g.pivot));
        }
        Ok(Self {
            kind,
            even,
            odd,
            basis,
        })
    }

    fn coordinates(&self, matrix: &BTreeMap<(usize, usize), i64>) -> BTreeMap<usize, i64> {
        self.basis
            .iter()
            .enumerate()
            .filter_map(|(i, g)| matrix.get(&g.pivot).map(|&x| (i, x)))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Kind {
    Gl,
    Sl,
    Osp,
}

pub(super) fn split_partner(i: usize, pairs: usize) -> usize {
    if i < pairs {
        i + pairs
    } else if i < 2 * pairs {
        i - pairs
    } else {
        i
    }
}

fn triple_trace(x: &SuperGenerator, y: &SuperGenerator, z: &SuperGenerator) -> i64 {
    let mut trace = 0;
    for ((a, b), u) in x.entries() {
        for ((_, j), v) in y.entries().filter(|&((i, _), _)| i == b) {
            for (_, w) in z.entries().filter(|&((k, l), _)| k == j && l == a) {
                trace += u * v * w;
            }
        }
    }
    trace
}

fn bracket(left: &SuperGenerator, right: &SuperGenerator) -> BTreeMap<(usize, usize), i64> {
    let mut result = BTreeMap::new();
    let negative_sign = -left.degree.commute_sign(right.degree);
    for ((a, b), x) in left.entries() {
        for ((c, d), y) in right.entries() {
            if b == c {
                accumulate(&mut result, (a, d), x * y);
            }
            if d == a {
                accumulate(&mut result, (c, b), negative_sign * x * y);
            }
        }
    }
    result
}

fn accumulate<K: Ord + Copy>(sum: &mut BTreeMap<K, i64>, key: K, value: i64) {
    let entry = sum.entry(key).or_default();
    *entry += value;
    if *entry == 0 {
        sum.remove(&key);
    }
}

fn checked_size(even: usize, odd: usize) -> Result<usize, SuperalgebraError> {
    let n = even
        .checked_add(odd)
        .ok_or(SuperalgebraError::Invalid("matrix dimension overflow"))?;
    if n.checked_pow(2).is_none() {
        return Err(SuperalgebraError::Invalid("matrix dimension overflow"));
    }
    Ok(n)
}

fn index_parity(even: usize, i: usize) -> Parity {
    if i < even { Parity::Even } else { Parity::Odd }
}
fn degree(even: usize, i: usize, j: usize) -> Parity {
    index_parity(even, i).combine(index_parity(even, j))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classical_matrix_realizations_close_and_satisfy_super_jacobi() {
        for (algebra, even, odd) in [
            (LieSuperalgebra::gl(2, 1), 5, 4),
            (LieSuperalgebra::sl(2, 1), 4, 4),
            (LieSuperalgebra::osp(3, 1), 6, 6),
            (LieSuperalgebra::osp(2, 2), 11, 8),
        ] {
            let algebra = algebra.unwrap();
            assert_eq!(algebra.basis().len(), even + odd);
            assert_eq!(
                algebra
                    .basis()
                    .iter()
                    .filter(|x| x.parity() == Parity::Odd)
                    .count(),
                odd
            );
            assert!(algebra.verify_super_jacobi());
        }
    }
}
