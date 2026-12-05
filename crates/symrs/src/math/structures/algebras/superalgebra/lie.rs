use super::{Parity, SuperMatrix, SuperalgebraError};
use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::{BTreeMap, BTreeSet};
use symrs_core::Expr;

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

    fn family(&self) -> (Kind, usize, usize) {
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

    /// Character of the type-I Kac module with dominant integral even highest
    /// weight, in the distinguished Borel of gl(m|n) or sl(m|n).
    pub fn kac_character(
        &self,
        highest_weight: &[i64],
    ) -> Result<WeightMultiplicities, SuperalgebraError> {
        let (kind, even, odd) = self.family();
        if kind == Kind::Osp {
            return Err(SuperalgebraError::Invalid(
                "use an explicit orthosymplectic even character",
            ));
        }
        if highest_weight.len() != even + odd {
            return Err(SuperalgebraError::Invalid("weight dimension mismatch"));
        }
        let (left, right) = highest_weight.split_at(even);
        let left = gl_character(left)?;
        let right = gl_character(right)?;
        let mut even_character = BTreeMap::new();
        for (a, x) in left {
            for (b, y) in &right {
                let mut weight = a.clone();
                weight.extend(b.iter().cloned());
                even_character.insert(weight, &x * y);
            }
        }
        self.kac_induce(&even_character)
    }

    /// Induces a known even character for a type-I superalgebra by the
    /// exterior character of its negative odd space. For sl, weights are
    /// kept in the ambient gl convention, including the central coordinate.
    pub fn kac_induce(
        &self,
        even_character: &WeightMultiplicities,
    ) -> Result<WeightMultiplicities, SuperalgebraError> {
        let (kind, even, odd) = self.family();
        let rank = if kind == Kind::Osp {
            if even != 2 && even * odd != 0 {
                return Err(SuperalgebraError::Invalid(
                    "orthosymplectic Kac induction requires type I",
                ));
            }
            even / 2 + odd / 2
        } else {
            even + odd
        };
        if even_character.keys().any(|weight| weight.len() != rank) {
            return Err(SuperalgebraError::Invalid("weight dimension mismatch"));
        }
        let mut induced = even_character.clone();
        induced.retain(|_, multiplicity| !multiplicity.is_zero());
        for (root, _) in self
            .root_system()
            .positive_roots()
            .filter(|(_, parity)| *parity == Parity::Odd)
        {
            let shifted: Vec<_> = induced
                .iter()
                .map(|(weight, multiplicity)| {
                    (
                        weight.iter().zip(root).map(|(x, &a)| x - a).collect(),
                        multiplicity.clone(),
                    )
                })
                .collect();
            for (weight, multiplicity) in shifted {
                *induced.entry(weight).or_default() += multiplicity;
            }
        }
        Ok(induced)
    }

    pub fn kac_dimension(&self, highest_weight: &[i64]) -> Result<BigUint, SuperalgebraError> {
        let (kind, even, odd) = self.family();
        if kind == Kind::Osp {
            return Err(SuperalgebraError::Invalid(
                "use an explicit orthosymplectic even character",
            ));
        }
        if highest_weight.len() != even + odd {
            return Err(SuperalgebraError::Invalid("weight dimension mismatch"));
        }
        let (left, right) = highest_weight.split_at(even);
        let dimension = weyl_dimension(left)? * weyl_dimension(right)?;
        Ok(dimension << (even * odd))
    }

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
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

pub type WeightMultiplicities = BTreeMap<Vec<BigInt>, BigUint>;

fn gl_character(highest: &[i64]) -> Result<WeightMultiplicities, SuperalgebraError> {
    verify_dominance(highest)?;
    let mut result = BTreeMap::new();
    gelfand_tsetlin(highest, &mut Vec::with_capacity(highest.len()), &mut result);
    Ok(result)
}

fn gelfand_tsetlin(row: &[i64], coordinates: &mut Vec<BigInt>, result: &mut WeightMultiplicities) {
    if row.is_empty() {
        *result
            .entry(coordinates.iter().rev().cloned().collect())
            .or_default() += 1u32;
        return;
    }
    let weight: BigInt = row.iter().map(|&x| BigInt::from(x)).sum();
    interlacing_rows(row, &mut Vec::with_capacity(row.len() - 1), &mut |child| {
        coordinates.push(&weight - child.iter().map(|&x| BigInt::from(x)).sum::<BigInt>());
        gelfand_tsetlin(child, coordinates, result);
        coordinates.pop();
    });
}

fn interlacing_rows(parent: &[i64], row: &mut Vec<i64>, consume: &mut impl FnMut(&[i64])) {
    let i = row.len();
    if i + 1 == parent.len() {
        consume(row);
        return;
    }
    for x in parent[i + 1]..=parent[i] {
        row.push(x);
        interlacing_rows(parent, row, consume);
        row.pop();
    }
}

fn weyl_dimension(weight: &[i64]) -> Result<BigUint, SuperalgebraError> {
    verify_dominance(weight)?;
    let mut numerator = BigInt::one();
    let mut denominator = BigInt::one();
    for (i, &a) in weight.iter().enumerate() {
        for (j, &b) in weight.iter().enumerate().skip(i + 1) {
            numerator *= BigInt::from(a) - b + (j - i);
            denominator *= j - i;
        }
    }
    Ok((numerator / denominator)
        .to_biguint()
        .expect("positive Weyl dimension"))
}

fn verify_dominance(weight: &[i64]) -> Result<(), SuperalgebraError> {
    if weight.windows(2).any(|pair| pair[0] < pair[1]) {
        return Err(SuperalgebraError::Invalid(
            "even highest weight must be dominant",
        ));
    }
    Ok(())
}

/// Roots in ambient epsilon/delta coordinates and a chosen positive system.
#[derive(Clone, Debug)]
pub struct SuperRootSystem {
    metric: Vec<i64>,
    roots: BTreeMap<Vec<i64>, Parity>,
    positive: BTreeSet<Vec<i64>>,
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

#[cfg(test)]
mod kac_tests {
    use super::*;

    #[test]
    fn kac_character_has_weyl_times_exterior_dimension_and_nontrivial_multiplicities() {
        let algebra = LieSuperalgebra::gl(2, 1).unwrap();
        let weight = [2, 0, 1];
        let character = algebra.kac_character(&weight).unwrap();
        assert_eq!(
            algebra.kac_dimension(&weight).unwrap(),
            BigUint::from(12u32)
        );
        assert_eq!(character.values().sum::<BigUint>(), BigUint::from(12u32));
        assert_eq!(
            character[&vec![1.into(), 0.into(), 2.into()]],
            BigUint::from(2u32)
        );
    }

    #[test]
    fn type_i_orthosymplectic_exterior_character_has_expected_size() {
        let algebra = LieSuperalgebra::osp(2, 2).unwrap();
        let trivial = BTreeMap::from([(vec![0.into(); 3], BigUint::one())]);
        assert_eq!(
            algebra
                .kac_induce(&trivial)
                .unwrap()
                .values()
                .sum::<BigUint>(),
            BigUint::from(16u32)
        );
        assert!(
            LieSuperalgebra::osp(3, 2)
                .unwrap()
                .kac_induce(&trivial)
                .is_err()
        );
    }
}

#[cfg(test)]
mod roots_tests {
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
