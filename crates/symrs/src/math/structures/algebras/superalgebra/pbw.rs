use super::{LieSuperalgebra, Parity, SuperalgebraError};
use crate::math::SymbolicExprMatrix;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::{BTreeMap, HashMap};
use symrs_core::Expr;

/// Coefficients of normal-ordered words in the selected homogeneous basis.
pub type PbwPolynomial = BTreeMap<Vec<usize>, BigRational>;
type Bracket = BTreeMap<usize, BigRational>;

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

    fn is_purely_even(&self) -> bool {
        self.parity.iter().all(|&p| p == Parity::Even)
    }

    fn bracket(&self, i: usize, j: usize) -> &Bracket {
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

    /// Basis F, H, E with the defining trace normalization.
    pub fn sl2() -> Self {
        Self::from_lie_superalgebra(&standard_sl(2)).expect("ordinary sl2 satisfies Jacobi")
    }

    /// Basis of lower matrix units, two Cartan elements, then upper matrix units.
    pub fn sl3() -> Self {
        Self::from_lie_superalgebra(&standard_sl(3)).expect("ordinary sl3 satisfies Jacobi")
    }

    /// Basis X,Y,Z with [X,Y]=Z, [Y,Z]=X, [Z,X]=Y.
    pub fn so3() -> Self {
        Self::new(three_generator_structure(true)).expect("cyclic Lie algebra")
    }

    /// Basis X,Y,Z with [X,Y]=Z and Z central.
    pub fn heisenberg() -> Self {
        Self::new(three_generator_structure(false)).expect("Heisenberg Lie algebra")
    }

    /// Quadratic Casimir of an ordinary Lie algebra for a symmetric invariant
    /// nondegenerate form. The inverse Gram tensor is normal ordered by PBW.
    pub fn quadratic_casimir(
        &self,
        gram: &[Vec<BigRational>],
    ) -> Result<PbwPolynomial, SuperalgebraError> {
        self.check_invariant_form(gram)?;
        let inverse = inverse_rational(gram)?;
        let mut polynomial = BTreeMap::new();
        for (i, row) in inverse.iter().enumerate() {
            for (j, coefficient) in row.iter().enumerate().filter(|(_, x)| !x.is_zero()) {
                accumulate_polynomial(&mut polynomial, self.pbw_reduce(&[i, j])?, coefficient);
            }
        }
        Ok(polynomial)
    }

    /// The trace Casimir for the canonical sl2/sl3 basis or the cyclic so3 Casimir.
    pub fn canonical_quadratic_casimir(&self) -> Result<PbwPolynomial, SuperalgebraError> {
        if self == &Self::so3() {
            return self.quadratic_casimir(
                &(0..3)
                    .map(|i| (0..3).map(|j| integer(i64::from(i == j))).collect())
                    .collect::<Vec<_>>(),
            );
        }
        let n = match self.dimension() {
            3 => 2,
            8 => 3,
            _ => {
                return Err(SuperalgebraError::Invalid(
                    "no canonical quadratic Casimir for this basis",
                ));
            }
        };
        let basis = standard_sl(n);
        let algebra = Self::from_lie_superalgebra(&basis)?;
        if self != &algebra {
            return Err(SuperalgebraError::Invalid("expected canonical sl basis"));
        }
        self.quadratic_casimir(&basis.trace_gram())
    }

    /// Cubic Casimir of the canonical sl3 basis, from the symmetrized
    /// invariant tensor Tr(XYZ) and its trace-dual basis.
    pub fn sl3_cubic_casimir(&self) -> Result<PbwPolynomial, SuperalgebraError> {
        let realization = standard_sl(3);
        let algebra = Self::from_lie_superalgebra(&realization)?;
        if self != &algebra {
            return Err(SuperalgebraError::Invalid(
                "cubic trace construction expects canonical sl3 basis",
            ));
        }
        let dual: Vec<PbwPolynomial> = inverse_rational(&realization.trace_gram())?
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .enumerate()
                    .filter(|(_, x)| !x.is_zero())
                    .map(|(i, x)| (vec![i], x))
                    .collect()
            })
            .collect();
        let mut result = BTreeMap::new();
        for (a, dual_a) in dual.iter().enumerate() {
            for (b, dual_b) in dual.iter().enumerate() {
                let xy = self.pbw_multiply(dual_a, dual_b)?;
                for (c, dual_c) in dual.iter().enumerate() {
                    let trace = realization.symmetrized_triple_trace(a, b, c);
                    if trace != 0 {
                        let coefficient = BigRational::new(trace.into(), 2.into());
                        accumulate_polynomial(
                            &mut result,
                            self.pbw_multiply(&xy, dual_c)?,
                            &coefficient,
                        );
                    }
                }
            }
        }
        Ok(result)
    }

    fn check_invariant_form(&self, gram: &[Vec<BigRational>]) -> Result<(), SuperalgebraError> {
        let n = self.dimension();
        if gram.len() != n || gram.iter().any(|row| row.len() != n) || !self.is_purely_even() {
            return Err(SuperalgebraError::Invalid(
                "invalid Gram shape or non-even Lie algebra",
            ));
        }
        for i in 0..n {
            for j in 0..n {
                if gram[i][j] != gram[j][i] {
                    return Err(SuperalgebraError::Invalid("non-symmetric Gram form"));
                }
                for k in 0..n {
                    let left: BigRational = self
                        .bracket(i, j)
                        .iter()
                        .map(|(&l, x)| x * &gram[l][k])
                        .sum();
                    let right: BigRational = self
                        .bracket(j, k)
                        .iter()
                        .map(|(&l, x)| x * &gram[i][l])
                        .sum();
                    if left != right {
                        return Err(SuperalgebraError::Invalid("non-invariant Gram form"));
                    }
                }
            }
        }
        Ok(())
    }
}

fn accumulate_polynomial(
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

fn standard_sl(n: usize) -> LieSuperalgebra {
    LieSuperalgebra::sl(n, 0).expect("fixed special linear rank")
}

fn three_generator_structure(cyclic: bool) -> Vec<Vec<Bracket>> {
    let mut structure = vec![vec![BTreeMap::new(); 3]; 3];
    for (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        .into_iter()
        .take(if cyclic { 3 } else { 1 })
    {
        structure[a][b].insert(c, BigRational::one());
        structure[b][a].insert(c, -BigRational::one());
    }
    structure
}

fn inverse_rational(gram: &[Vec<BigRational>]) -> Result<Vec<Vec<BigRational>>, SuperalgebraError> {
    if gram.is_empty() {
        return Ok(Vec::new());
    }
    let matrix = SymbolicExprMatrix::from_rows(
        gram.iter()
            .map(|row| {
                row.iter()
                    .cloned()
                    .map(Expr::from_normalized_rational)
                    .collect()
            })
            .collect(),
    )?;
    let inverse = matrix.inverse()?;
    Ok((0..gram.len())
        .map(|i| {
            (0..gram.len())
                .map(|j| {
                    inverse[(i, j)]
                        .as_rational()
                        .expect("rational inverse")
                        .clone()
                })
                .collect()
        })
        .collect())
}

fn integer(i: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_casimirs_and_sl3_cubic_are_central() {
        for algebra in [
            EnvelopingAlgebra::sl2(),
            EnvelopingAlgebra::sl3(),
            EnvelopingAlgebra::so3(),
        ] {
            let polynomial = algebra.canonical_quadratic_casimir().unwrap();
            assert!(algebra.verify_center(&polynomial).unwrap());
            assert!(polynomial.keys().any(|word| word.len() == 2));
        }
        let sl3 = EnvelopingAlgebra::sl3();
        let cubic = sl3.sl3_cubic_casimir().unwrap();
        assert!(sl3.verify_center(&cubic).unwrap());
        assert!(cubic.keys().any(|word| word.len() == 3));
        let projection = sl3.harish_chandra_projection(&cubic, &[3, 4]).unwrap();
        assert!(projection.keys().any(|word| word.len() == 3));
    }

    #[test]
    fn pbw_association_resolves_overlaps_and_odd_squares() {
        let algebra = EnvelopingAlgebra::heisenberg();
        assert_eq!(
            algebra.pbw_reduce(&[1, 0]).unwrap(),
            BTreeMap::from([(vec![0, 1], integer(1)), (vec![2], integer(-1))])
        );
        assert!(
            algebra
                .verify_center(&BTreeMap::from([(vec![2], integer(1))]))
                .unwrap()
        );
        assert!(
            algebra
                .verify_associativity_on(&[vec![0], vec![1], vec![2], vec![1, 0]])
                .unwrap()
        );
        let gl = LieSuperalgebra::gl(1, 1).unwrap();
        let superalgebra = EnvelopingAlgebra::from_lie_superalgebra(&gl).unwrap();
        assert!(superalgebra.pbw_reduce(&[1, 1]).unwrap().is_empty());
        assert!(
            superalgebra
                .verify_associativity_on(&[vec![0], vec![1], vec![2], vec![3]])
                .unwrap()
        );
    }
}
