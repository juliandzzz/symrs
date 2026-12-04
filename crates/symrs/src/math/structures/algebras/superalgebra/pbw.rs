use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{LieSuperalgebra, Parity, SuperalgebraError};

/// Coefficients of normal-ordered words in the selected homogeneous basis.
pub type PbwPolynomial = BTreeMap<Vec<usize>, BigRational>;
pub(super) type Bracket = BTreeMap<usize, BigRational>;

/// Universal enveloping algebra of a finite-dimensional Lie (super)algebra over Q.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnvelopingAlgebra {
    parity: Vec<Parity>,
    structure: Vec<Vec<Bracket>>,
}

impl EnvelopingAlgebra {
    /// `structure[i][j][k]` is the coefficient of X_k in [X_i,X_j].
    pub fn new(
        structure: Vec<Vec<BTreeMap<usize, BigRational>>>,
    ) -> Result<Self, SuperalgebraError> {
        Self::with_parity(vec![Parity::Even; structure.len()], structure)
    }

    pub fn from_lie_superalgebra(algebra: &LieSuperalgebra) -> Result<Self, SuperalgebraError> {
        let dimension = algebra.dimension();
        let parity = algebra.basis_degrees().collect();
        let structure = (0..dimension)
            .map(|i| {
                (0..dimension)
                    .map(|j| {
                        algebra
                            .super_bracket(i, j)
                            .expect("indices in range")
                            .into_iter()
                            .map(|(key, value)| (key, BigRational::from_integer(value.into())))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        Self::with_parity(parity, structure)
    }

    pub fn dimension(&self) -> usize {
        self.parity.len()
    }

    pub fn pbw_reduce(&self, word: &[usize]) -> Result<PbwPolynomial, SuperalgebraError> {
        self.validate_word(word)?;
        Ok(self.reduce(word, &mut HashMap::new()))
    }

    pub fn pbw_multiply(
        &self,
        left: &PbwPolynomial,
        right: &PbwPolynomial,
    ) -> Result<PbwPolynomial, SuperalgebraError> {
        let mut result = BTreeMap::new();
        let mut memo = HashMap::new();
        for (a, x) in left {
            self.validate_word(a)?;
            for (b, y) in right {
                self.validate_word(b)?;
                let product = self.reduce(&[a.as_slice(), b.as_slice()].concat(), &mut memo);
                let scale = x * y;
                accumulate_polynomial(&mut result, product, &scale);
            }
        }
        Ok(result)
    }

    pub fn verify_associativity_on(&self, words: &[Vec<usize>]) -> Result<bool, SuperalgebraError> {
        let elements = words
            .iter()
            .map(|word| self.pbw_reduce(word))
            .collect::<Result<Vec<_>, _>>()?;
        for a in &elements {
            for b in &elements {
                let ab = self.pbw_multiply(a, b)?;
                for c in &elements {
                    let bc = self.pbw_multiply(b, c)?;
                    if self.pbw_multiply(&ab, c)? != self.pbw_multiply(a, &bc)? {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Checks the ordinary associative center (not the supercenter).
    pub fn verify_center(&self, polynomial: &PbwPolynomial) -> Result<bool, SuperalgebraError> {
        for i in 0..self.dimension() {
            let x = BTreeMap::from([(vec![i], BigRational::one())]);
            if self.pbw_multiply(polynomial, &x)? != self.pbw_multiply(&x, polynomial)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Unshifted Harish-Chandra projection for a PBW order in which the
    /// negative root basis precedes Cartan, followed by the positive root basis.
    pub fn harish_chandra_projection(
        &self,
        central: &PbwPolynomial,
        cartan: &[usize],
    ) -> Result<PbwPolynomial, SuperalgebraError> {
        self.validate_word(cartan)?;
        let mut result = BTreeMap::new();
        for (word, coefficient) in central {
            let cartan_terms = self
                .pbw_reduce(word)?
                .into_iter()
                .filter(|(word, _)| word.iter().all(|i| cartan.contains(i)));
            accumulate_polynomial(&mut result, cartan_terms, coefficient);
        }
        Ok(result)
    }

    pub(super) fn is_purely_even(&self) -> bool {
        self.parity.iter().all(|&p| p == Parity::Even)
    }

    pub(super) fn bracket(&self, i: usize, j: usize) -> &Bracket {
        &self.structure[i][j]
    }

    fn with_parity(
        parity: Vec<Parity>,
        mut structure: Vec<Vec<Bracket>>,
    ) -> Result<Self, SuperalgebraError> {
        let dim = parity.len();
        if structure.len() != dim || structure.iter().any(|row| row.len() != dim) {
            return Err(SuperalgebraError::Invalid(
                "invalid Lie structure tensor shape",
            ));
        }
        for (i, row) in structure.iter_mut().enumerate() {
            for (j, bracket) in row.iter_mut().enumerate() {
                bracket.retain(|_, x| !x.is_zero());
                if bracket
                    .keys()
                    .any(|&k| parity.get(k) != Some(&parity[i].combine(parity[j])))
                {
                    return Err(SuperalgebraError::Invalid(
                        "invalid Lie bracket index or parity",
                    ));
                }
            }
        }
        let algebra = Self { parity, structure };
        if !algebra.verify_lie_structure() {
            return Err(SuperalgebraError::Invalid(
                "structure constants fail Lie identities",
            ));
        }
        Ok(algebra)
    }

    fn verify_lie_structure(&self) -> bool {
        for a in 0..self.dimension() {
            for b in 0..self.dimension() {
                let negative_sign = -self.parity[a].commute_sign(self.parity[b]);
                if self.structure[a][b].len() != self.structure[b][a].len()
                    || self.structure[a][b].iter().any(|(k, x)| {
                        self.structure[b][a]
                            .get(k)
                            .is_none_or(|y| x != &(y * num_bigint::BigInt::from(negative_sign)))
                    })
                {
                    return false;
                }
                for c in 0..self.dimension() {
                    let mut sum = BTreeMap::new();
                    for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)] {
                        let sign =
                            num_bigint::BigInt::from(self.parity[x].commute_sign(self.parity[z]));
                        for (&u, k) in &self.structure[y][z] {
                            for (&v, l) in &self.structure[x][u] {
                                accumulate(&mut sum, v, k * l * &sign);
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

    fn validate_word(&self, word: &[usize]) -> Result<(), SuperalgebraError> {
        if word.iter().any(|&i| i >= self.dimension()) {
            return Err(SuperalgebraError::Invalid(
                "PBW generator index out of bounds",
            ));
        }
        Ok(())
    }

    fn reduce(
        &self,
        word: &[usize],
        memo: &mut HashMap<Vec<usize>, PbwPolynomial>,
    ) -> PbwPolynomial {
        if let Some(value) = memo.get(word) {
            return value.clone();
        }
        let Some(i) = word.windows(2).position(|pair| {
            pair[0] > pair[1] || (pair[0] == pair[1] && self.parity[pair[0]] == Parity::Odd)
        }) else {
            return BTreeMap::from([(word.to_vec(), BigRational::one())]);
        };
        let (a, b) = (word[i], word[i + 1]);
        let mut shorter = word[..i].to_vec();
        shorter.extend_from_slice(&word[i + 1..]);
        let mut result = BTreeMap::new();
        for (&basis, value) in &self.structure[a][b] {
            shorter[i] = basis;
            let coefficient = if a == b {
                value / num_bigint::BigInt::from(2)
            } else {
                value.clone()
            };
            accumulate_polynomial(&mut result, self.reduce(&shorter, memo), &coefficient);
        }
        if a != b {
            let mut swapped = word.to_vec();
            swapped.swap(i, i + 1);
            let sign =
                BigRational::from_integer(self.parity[a].commute_sign(self.parity[b]).into());
            accumulate_polynomial(&mut result, self.reduce(&swapped, memo), &sign);
        }
        memo.insert(word.to_vec(), result.clone());
        result
    }
}

pub(super) fn accumulate_polynomial(
    result: &mut PbwPolynomial,
    terms: impl IntoIterator<Item = (Vec<usize>, BigRational)>,
    scale: &BigRational,
) {
    for (key, value) in terms {
        accumulate(result, key, value * scale);
    }
}

fn accumulate<K: Ord + Clone>(result: &mut BTreeMap<K, BigRational>, key: K, value: BigRational) {
    let entry = result.entry(key.clone()).or_default();
    *entry += value;
    if entry.is_zero() {
        result.remove(&key);
    }
}
