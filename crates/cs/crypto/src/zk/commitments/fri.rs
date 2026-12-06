//! Binary FRI on multiplicative cosets with Merkle queries and Fiat–Shamir challenges.

use symrs_algebra::modular::finite_field::PrimeField;

use super::{CommitmentError, interpolate};

use super::merkle::{FriDigest, MerkleTree, Opening};
const FINAL_LAYER: usize = 8;

/// The points are `offset * generator^i` in that order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FriDomain {
    field: PrimeField,
    size: usize,
    offset: u64,
    generator: u64,
}

impl FriDomain {
    pub fn new(
        field: PrimeField,
        size: usize,
        offset: u64,
        generator: u64,
    ) -> Result<Self, CommitmentError> {
        if field.characteristic() == 2
            || !size.is_power_of_two()
            || !(1..field.characteristic()).contains(&offset)
            || !(1..field.characteristic()).contains(&generator)
            || field.pow(generator, size as u64) != 1
            || (size > 1 && field.pow(generator, size as u64 / 2) != field.negate(1))
        {
            return Err(CommitmentError::Parameters);
        }
        Ok(Self {
            field,
            size,
            offset,
            generator,
        })
    }

    pub fn points(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        let mut x = self.offset;
        (0..self.size).map(move |_| {
            let current = x;
            x = self.field.multiply(x, self.generator);
            current
        })
    }

    pub(super) fn generator_on(self, field: PrimeField, size: usize) -> Option<u64> {
        (self.field == field && self.size == size).then_some(self.generator)
    }

    fn square(self) -> Self {
        Self {
            field: self.field,
            size: self.size / 2,
            offset: self.field.multiply(self.offset, self.offset),
            generator: self.field.multiply(self.generator, self.generator),
        }
    }

    fn point(self, i: usize) -> u64 {
        self.field
            .multiply(self.offset, self.field.pow(self.generator, i as u64))
    }
}

/// All round commitments, the short last layer and authenticated path openings.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FriProof {
    roots: Vec<FriDigest>,
    final_values: Vec<u64>,
    queries: Vec<Vec<[Opening; 2]>>,
}

impl FriProof {
    pub fn round_commitments(&self) -> &[FriDigest] {
        &self.roots
    }
}

/// Merkle root of the initial evaluation word. `hash` must be a cryptographic 256-bit hash.
pub fn fri_commit(
    domain: FriDomain,
    values: &[u64],
    hash: impl Fn(&[u8]) -> FriDigest,
) -> Result<FriDigest, CommitmentError> {
    validate_word(domain, values)?;
    Ok(MerkleTree::new(values, &hash).root())
}

/// Folds the evaluations and authenticates Fiat–Shamir-selected queries.
/// Use a cryptographic hash, not a reproducible testing PRNG.
pub fn fri_prove(
    domain: FriDomain,
    degree: usize,
    values: &[u64],
    query_count: usize,
    hash: impl Fn(&[u8]) -> FriDigest,
) -> Result<FriProof, CommitmentError> {
    validate_parameters(domain, degree, query_count)?;
    validate_word(domain, values)?;
    let mut current = domain;
    let mut layers = vec![values.to_vec()];
    let mut trees = Vec::new();
    let mut roots = Vec::new();
    loop {
        let values = layers.last().unwrap();
        let tree = MerkleTree::new(values, &hash);
        roots.push(tree.root());
        trees.push(tree);
        if current.size <= FINAL_LAYER {
            break;
        }
        let alpha = challenge(
            &hash,
            domain,
            degree,
            &roots,
            0,
            roots.len(),
            domain.field.characteristic(),
        )?;
        let half = current.size / 2;
        layers.push(
            (0..half)
                .map(|i| {
                    fold(
                        current.field,
                        current.point(i),
                        values[i],
                        values[i + half],
                        alpha,
                    )
                })
                .collect(),
        );
        current = current.square();
    }
    let final_values = layers.pop().unwrap();
    let queries = (0..query_count)
        .map(|query| {
            let mut i =
                challenge(&hash, domain, degree, &roots, 1, query, domain.size as u64)? as usize;
            Ok(layers
                .iter()
                .zip(&trees)
                .map(|(values, tree)| {
                    let half = values.len() / 2;
                    i %= half;
                    [tree.open(values, i), tree.open(values, i + half)]
                })
                .collect())
        })
        .collect::<Result<_, CommitmentError>>()?;
    Ok(FriProof {
        roots,
        final_values,
        queries,
    })
}

/// Checks roots, fold consistency, and the degree of the fully opened final layer.
/// `commitment` must be the expected commitment to the original evaluation word.
pub fn fri_verify(
    domain: FriDomain,
    degree: usize,
    commitment: FriDigest,
    query_count: usize,
    proof: &FriProof,
    hash: impl Fn(&[u8]) -> FriDigest,
) -> Result<bool, CommitmentError> {
    validate_parameters(domain, degree, query_count)?;
    let mut domains = vec![domain];
    while domains.last().unwrap().size > FINAL_LAYER {
        domains.push(domains.last().unwrap().square());
    }
    let final_domain = *domains.last().unwrap();
    if proof.roots.len() != domains.len()
        || proof.roots[0] != commitment
        || proof.queries.len() != query_count
        || validate_word(final_domain, &proof.final_values).is_err()
        || proof.roots.last() != Some(&MerkleTree::new(&proof.final_values, &hash).root())
    {
        return Ok(false);
    }
    let final_points = final_domain.points().collect::<Vec<_>>();
    let final_poly = interpolate(domain.field, &final_points, &proof.final_values)?;
    let rounds = domains.len() - 1;
    if final_poly.degree().is_some_and(|d| d > degree >> rounds) {
        return Ok(false);
    }
    let alphas = (1..=rounds)
        .map(|n| {
            challenge(
                &hash,
                domain,
                degree,
                &proof.roots[..n],
                0,
                n,
                domain.field.characteristic(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (query, openings) in proof.queries.iter().enumerate() {
        if openings.len() != rounds {
            return Ok(false);
        }
        let i = challenge(
            &hash,
            domain,
            degree,
            &proof.roots,
            1,
            query,
            domain.size as u64,
        )? as usize;
        if !verify_query(&hash, &domains[..rounds], &alphas, proof, openings, i) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn validate_parameters(
    domain: FriDomain,
    degree: usize,
    queries: usize,
) -> Result<(), CommitmentError> {
    if degree >= domain.size || queries == 0 {
        Err(CommitmentError::Parameters)
    } else {
        Ok(())
    }
}

fn validate_word(domain: FriDomain, values: &[u64]) -> Result<(), CommitmentError> {
    if values.len() != domain.size || values.iter().any(|&v| v >= domain.field.characteristic()) {
        Err(CommitmentError::Parameters)
    } else {
        Ok(())
    }
}

fn verify_query(
    hash: &impl Fn(&[u8]) -> FriDigest,
    domains: &[FriDomain],
    alphas: &[u64],
    proof: &FriProof,
    openings: &[[Opening; 2]],
    mut i: usize,
) -> bool {
    let mut expected = None;
    for ((domain, pair), (&root, &alpha)) in domains
        .iter()
        .zip(openings)
        .zip(proof.roots.iter().zip(alphas))
    {
        let half = domain.size / 2;
        let upper = i >= half;
        i %= half;
        let depth = domain.size.ilog2() as usize;
        let (Some(positive), Some(negative)) = (
            pair[0].authenticate(hash, root, i, depth),
            pair[1].authenticate(hash, root, i + half, depth),
        ) else {
            return false;
        };
        if [positive, negative]
            .iter()
            .any(|&v| v >= domain.field.characteristic())
            || expected.is_some_and(|value| [positive, negative][usize::from(upper)] != value)
        {
            return false;
        }
        expected = Some(fold(
            domain.field,
            domain.point(i),
            positive,
            negative,
            alpha,
        ));
    }
    expected.is_none_or(|value| proof.final_values[i] == value)
}

fn fold(field: PrimeField, x: u64, positive: u64, negative: u64, alpha: u64) -> u64 {
    let even = field.add(positive, negative);
    let odd = field.divide(field.subtract(positive, negative), x).unwrap();
    field
        .divide(field.add(even, field.multiply(alpha, odd)), 2)
        .unwrap()
}

fn challenge(
    hash: &impl Fn(&[u8]) -> FriDigest,
    domain: FriDomain,
    degree: usize,
    roots: &[FriDigest],
    kind: u8,
    ordinal: usize,
    upper: u64,
) -> Result<u64, CommitmentError> {
    let mut input = b"symrs/FRI/v1".to_vec();
    input.push(kind);
    for value in [
        domain.field.characteristic(),
        domain.size as u64,
        domain.offset,
        domain.generator,
        degree as u64,
        ordinal as u64,
        roots.len() as u64,
    ] {
        input.extend_from_slice(&value.to_le_bytes());
    }
    for root in roots {
        input.extend_from_slice(root);
    }
    let threshold = upper.wrapping_neg() % upper;
    let position = input.len();
    input.push(0);
    for counter in 0..=u8::MAX {
        input[position] = counter;
        let digest = hash(&input);
        for &chunk in digest.as_chunks::<8>().0 {
            let word = u64::from_le_bytes(chunk);
            if word >= threshold {
                return Ok(word % upper);
            }
        }
    }
    Err(CommitmentError::Parameters)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_hash(bytes: &[u8]) -> FriDigest {
        let word = bytes.iter().fold(0xcbf29ce484222325_u64, |hash, &b| {
            (hash ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        std::array::from_fn(|i| word.to_le_bytes()[i % 8])
    }

    #[test]
    fn coset_folding_authenticates_queries_and_rejects_high_degree() {
        let f = PrimeField::new(97).unwrap();
        let d = FriDomain::new(f, 32, 3, f.pow(5, 3)).unwrap();
        let values: Vec<_> = d.points().map(|x| f.add(1, f.pow(x, 3))).collect();
        let commitment = fri_commit(d, &values, test_hash).unwrap();
        let mut proof = fri_prove(d, 3, &values, 4, test_hash).unwrap();
        assert_eq!(proof.round_commitments().len(), 3);
        assert!(fri_verify(d, 3, commitment, 4, &proof, test_hash).unwrap());
        proof.queries[0][0].swap(0, 1);
        assert!(!fri_verify(d, 3, commitment, 4, &proof, test_hash).unwrap());
        let high: Vec<_> = d.points().map(|x| f.pow(x, 24)).collect();
        let bad = fri_prove(d, 3, &high, 4, test_hash).unwrap();
        assert!(
            !fri_verify(
                d,
                3,
                fri_commit(d, &high, test_hash).unwrap(),
                4,
                &bad,
                test_hash
            )
            .unwrap()
        );
    }
}
