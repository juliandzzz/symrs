//! Exact highest-weight characters, tensor products and their restrictions.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::root_system::SimpleLieType::{A, D, E6, E7, E8};
use super::root_system::{Root, SimpleLieAlgebra, SimpleLieType};
use super::{LieError, LieLimits};

/// An irreducible highest-weight module over a complex simple Lie algebra.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Irrep {
    algebra: SimpleLieAlgebra,
    highest_weight: Vec<i64>,
}

/// Distinct weights in Dynkin coordinates with their positive multiplicities.
pub type WeightSystem = BTreeMap<Vec<i64>, BigInt>;

/// A regular reductive subalgebra and the projection of source Dynkin labels
/// onto its simple-factor labels followed by signed integral central charges.
#[derive(Clone, Debug)]
pub struct RegularEmbedding(BranchingProjection);

#[derive(Clone, Debug)]
struct BranchingProjection {
    source: SimpleLieAlgebra,
    factors: Vec<SimpleLieAlgebra>,
    projection: Vec<Vec<i64>>,
    height_function: Vec<BigRational>,
}

/// An irreducible summand of a restriction. Simple factors and central
/// charges appear in projection order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Branch {
    factors: Vec<Irrep>,
    charges: Vec<i64>,
    multiplicity: BigInt,
}

impl Irrep {
    pub fn new(algebra: &SimpleLieAlgebra, highest_weight: Vec<i64>) -> Result<Self, LieError> {
        algebra.check_coordinates(&highest_weight)?;
        if highest_weight.iter().any(|&label| label < 0) {
            return Err(LieError::NonDominantWeight);
        }
        Ok(Self {
            algebra: algebra.clone(),
            highest_weight,
        })
    }

    /// The node is zero-based, in the same order as the Cartan matrix.
    pub fn fundamental(algebra: &SimpleLieAlgebra, node: usize) -> Result<Self, LieError> {
        let mut highest_weight = vec![0; algebra.rank()];
        *highest_weight
            .get_mut(node)
            .ok_or(LieError::InvalidNode(node))? = 1;
        Self::new(algebra, highest_weight)
    }

    pub fn adjoint(algebra: &SimpleLieAlgebra) -> Self {
        Self::new(algebra, algebra.highest_root().dynkin_labels().to_vec())
            .expect("highest root is dominant")
    }

    pub fn algebra(&self) -> &SimpleLieAlgebra {
        &self.algebra
    }
    pub fn highest_weight(&self) -> &[i64] {
        &self.highest_weight
    }

    /// Weyl’s exact dimension formula.
    pub fn dimension(&self) -> BigInt {
        let lambda_rho: Vec<_> = self
            .highest_weight
            .iter()
            .map(|&x| BigInt::from(x) + 1)
            .collect();
        let rho = self.algebra.weyl_vector();
        let result: BigRational = self
            .algebra
            .positive_roots()
            .iter()
            .map(|root| {
                BigRational::new(
                    self.algebra
                        .scaled_pairing(root.simple_coordinates(), lambda_rho.iter().cloned()),
                    self.algebra
                        .scaled_pairing(root.simple_coordinates(), rho.iter().copied()),
                )
            })
            .product();
        debug_assert!(result.is_integer(), "Weyl dimension must be integral");
        result.to_integer()
    }

    /// `(λ, λ + 2ρ)` in the normalization where long roots have squared length two.
    pub fn quadratic_casimir(&self) -> BigRational {
        let shifted = self.highest_weight.iter().map(|&x| BigInt::from(x) + 2);
        self.algebra.pair_weights(&self.highest_weight, shifted)
    }

    /// Trace index relative to the invariant form with long roots of squared length
    /// two; in this convention the adjoint index is `2 h∨`.
    pub fn dynkin_index(&self) -> BigRational {
        self.quadratic_casimir() * self.dimension() / BigInt::from(self.algebra.dimension())
    }

    /// Computes the full character recursively and checks its total dimension.
    pub fn weight_system(&self, mut limits: LieLimits) -> Result<WeightSystem, LieError> {
        self.compute_weights(&mut limits)
    }

    /// Decomposes the tensor product of two irreducible representations with default limits.
    pub fn tensor_product(&self, other: &Self) -> Result<Vec<(Self, usize)>, LieError> {
        tensor_product(self, other, LieLimits::default())
    }

    /// Restricts this representation along a regular embedding with default limits.
    pub fn branch(&self, embedding: &RegularEmbedding) -> Result<Vec<Branch>, LieError> {
        embedding.branch(self, LieLimits::default())
    }

    /// Restrict Dₙ to the Bₙ₋₁ stabilizer of a unit vector in the defining module.
    pub fn branch_orthogonal_stabilizer(&self, limits: LieLimits) -> Result<Vec<Branch>, LieError> {
        let D(rank) = self.algebra.kind() else {
            return Err(LieError::InvalidEmbedding(
                "orthogonal stabilizer requires type D",
            ));
        };
        let target = SimpleLieAlgebra::new(SimpleLieType::B(rank - 1))?;
        let rows = (0..rank - 1)
            .map(|i| {
                (0..rank)
                    .map(|j| i64::from(i == j || (i == rank - 2 && j == rank - 1)))
                    .collect()
            })
            .collect();
        BranchingProjection::new(&self.algebra, vec![target], rows).branch(self, limits)
    }

    /// Highest weight of the contragredient representation, given by −w₀λ.
    pub fn dual(&self, mut limits: LieLimits) -> Result<Self, LieError> {
        let mut highest: Vec<_> = self.highest_weight.iter().map(|&x| -x).collect();
        while let Some(node) = highest.iter().position(|&x| x < 0) {
            limits.step()?;
            self.algebra.reflect_in_place(&mut highest, node)?;
        }
        Self::new(&self.algebra, highest)
    }

    /// Decompose the symmetric square of this representation.
    pub fn symmetric_square(&self, limits: LieLimits) -> Result<Vec<(Self, usize)>, LieError> {
        self.square(Square::Symmetric, limits)
    }

    /// Decompose the exterior square of this representation.
    pub fn exterior_square(&self, limits: LieLimits) -> Result<Vec<(Self, usize)>, LieError> {
        self.square(Square::Exterior, limits)
    }

    fn square(
        &self,
        square: Square,
        mut limits: LieLimits,
    ) -> Result<Vec<(Self, usize)>, LieError> {
        let weights: Vec<_> = self.compute_weights(&mut limits)?.into_iter().collect();
        let mut character = WeightSystem::new();
        for (i, (weight, multiplicity)) in weights.iter().enumerate() {
            for (other, copies) in &weights[i + 1..] {
                limits.step()?;
                *character.entry(translate(weight, other, 1)?).or_default() +=
                    multiplicity * copies;
                limits.check_weights(character.len())?;
            }
            limits.step()?;
            let diagonal = square.dimension(multiplicity);
            if !diagonal.is_zero() {
                *character.entry(translate(weight, weight, 1)?).or_default() += diagonal;
                limits.check_weights(character.len())?;
            }
        }
        let identity = (0..self.algebra.rank())
            .map(|i| {
                (0..self.algebra.rank())
                    .map(|j| i64::from(i == j))
                    .collect()
            })
            .collect();
        let restriction =
            BranchingProjection::new(&self.algebra, vec![self.algebra.clone()], identity);
        let projected = restriction.project_character(character, &mut limits)?;
        let branches =
            restriction.decompose(projected, &mut limits, square.dimension(&self.dimension()))?;
        branches
            .into_iter()
            .map(|branch| {
                let [summand]: [Irrep; 1] = branch
                    .factors
                    .try_into()
                    .expect("one factor for an identity projection");
                Ok((summand, multiplicity_as_usize(&branch.multiplicity)?))
            })
            .collect()
    }

    fn compute_weights(&self, limits: &mut LieLimits) -> Result<WeightSystem, LieError> {
        let lambda = &self.highest_weight;
        let character = if self
            .algebra
            .positive_roots()
            .iter()
            .all(|root| dot(&self.algebra.coroot_coordinates(root), lambda) <= BigInt::one())
        {
            self.algebra
                .compute_weyl_orbit(lambda, limits)?
                .into_iter()
                .map(|weight| (weight, BigInt::one()))
                .collect()
        } else {
            CharacterBuilder::new(&self.algebra, lambda, limits)?.build()?
        };
        if character.values().sum::<BigInt>() != self.dimension() {
            return Err(LieError::InconsistentCharacter(
                "highest-weight character dimension",
            ));
        }
        Ok(character)
    }
}

impl Branch {
    pub fn factors(&self) -> &[Irrep] {
        &self.factors
    }
    pub fn charges(&self) -> &[i64] {
        &self.charges
    }
    pub fn multiplicity(&self) -> &BigInt {
        &self.multiplicity
    }

    /// Dimension of one copy (not multiplied by its branching multiplicity).
    pub fn dimension(&self) -> BigInt {
        self.factors.iter().map(Irrep::dimension).product()
    }
}

impl RegularEmbedding {
    /// Each row in the semisimple part must be a source coroot. The rows must
    /// define a simple system of the requested target type, and subsequent
    /// charge rows must be independent and centralize the simple roots.
    pub fn from_projection(
        source: &SimpleLieAlgebra,
        factor_types: &[SimpleLieType],
        projection: Vec<Vec<i64>>,
    ) -> Result<Self, LieError> {
        if factor_types.len() > source.rank() || projection.len() > source.rank() {
            return Err(LieError::InvalidEmbedding(
                "target rank exceeds source rank",
            ));
        }
        let factors = factor_types
            .iter()
            .copied()
            .map(SimpleLieAlgebra::new)
            .collect::<Result<Vec<_>, _>>()?;
        let semisimple_rank: usize = factors.iter().map(SimpleLieAlgebra::rank).sum();
        if semisimple_rank > projection.len() {
            return Err(LieError::InvalidEmbedding(
                "missing simple-root projection rows",
            ));
        }
        for row in &projection {
            source.check_coordinates(row)?;
        }
        validate_projection(source, &factors, &projection, semisimple_rank)?;
        Ok(Self(BranchingProjection::new(source, factors, projection)))
    }

    /// SU(5) → SU(3) × SU(2) × U(1), with the 5 branching to charges 2 and −3.
    pub fn su5_to_sm() -> Self {
        Self::levi(
            SimpleLieType::A(4),
            &[SimpleLieType::A(2), SimpleLieType::A(1)],
            &[0, 1, 3],
            2,
        )
    }

    /// SO(10) → SU(5) × U(1), with the 10 branching to charges ±2.
    pub fn so10_to_su5() -> Self {
        Self::levi(
            SimpleLieType::D(5),
            &[SimpleLieType::A(4)],
            &[0, 1, 2, 3],
            4,
        )
    }

    /// E6 → SO(10) × U(1), with the first 27 branching to charges 4, 1, −2.
    pub fn e6_to_so10() -> Self {
        Self::levi(
            SimpleLieType::E6,
            &[SimpleLieType::D(5)],
            &[5, 4, 3, 1, 2],
            0,
        )
    }

    /// E7 → E6 × U(1), with singlets of charge ±3 in the 56.
    pub fn e7_to_e6_u1() -> Self {
        Self::levi(E7, &[E6], &[0, 1, 2, 3, 4, 5], 6)
    }

    /// E8 → E7 × SU(2), deleting node 7 in the extended E8 diagram.
    pub fn e8_to_e7_su2() -> Self {
        Self::extended(E8, &[E7, A(1)], &[0, 1, 2, 3, 4, 5, 6, 8])
    }

    /// E8 → E6 × SU(3), deleting node 6 in the extended E8 diagram.
    pub fn e8_to_e6_su3() -> Self {
        Self::extended(E8, &[E6, A(2)], &[0, 1, 2, 3, 4, 5, 7, 8])
    }

    /// E8 → SO(16), deleting node 0 in the extended E8 diagram.
    pub fn e8_to_so16() -> Self {
        Self::extended(E8, &[D(8)], &[8, 7, 6, 5, 4, 3, 2, 1])
    }

    /// SO(10) → SU(4) × SU(2) × SU(2) at the Lie-algebra level.
    pub fn so10_to_pati_salam() -> Self {
        Self::extended(D(5), &[A(3), A(1), A(1)], &[0, 1, 5, 3, 4])
    }

    pub fn source(&self) -> &SimpleLieAlgebra {
        &self.0.source
    }

    pub fn projection_matrix(&self) -> &[Vec<i64>] {
        &self.0.projection
    }

    pub fn project_weight(&self, weight: &[i64]) -> Result<Vec<i64>, LieError> {
        self.0.project_weight(weight)
    }

    /// Restricts the source character and verifies the sum of summand dimensions.
    pub fn branch(&self, irrep: &Irrep, limits: LieLimits) -> Result<Vec<Branch>, LieError> {
        self.0.branch(irrep, limits)
    }

    fn levi(
        kind: SimpleLieType,
        factors: &[SimpleLieType],
        nodes: &[usize],
        deleted: usize,
    ) -> Self {
        let source = SimpleLieAlgebra::new(kind).expect("fixed source rank");
        let mut rows = Self::simple_coroot_rows(&source, nodes);
        rows.push(primitive_charge(&source.inverse_cartan_matrix()[deleted]));
        Self::from_projection(&source, factors, rows).expect("fixed Levi embedding")
    }

    fn extended(kind: SimpleLieType, factors: &[SimpleLieType], nodes: &[usize]) -> Self {
        let source = SimpleLieAlgebra::new(kind).expect("fixed source rank");
        let rows = Self::simple_coroot_rows(&source, nodes);
        Self::from_projection(&source, factors, rows).expect("fixed extended-diagram embedding")
    }

    fn simple_coroot_rows(source: &SimpleLieAlgebra, nodes: &[usize]) -> Vec<Vec<i64>> {
        nodes
            .iter()
            .map(|&i| {
                if i == source.rank() {
                    // The extended diagram uses the negative highest coroot.
                    source
                        .coroot_coordinates(source.highest_root())
                        .into_iter()
                        .map(|x| -x)
                        .collect()
                } else {
                    (0..source.rank()).map(|j| i64::from(i == j)).collect()
                }
            })
            .collect()
    }
}

impl BranchingProjection {
    fn new(
        source: &SimpleLieAlgebra,
        factors: Vec<SimpleLieAlgebra>,
        projection: Vec<Vec<i64>>,
    ) -> Self {
        let height_function = factors
            .iter()
            .flat_map(|factor| {
                let inverse = factor.inverse_cartan_matrix();
                (0..factor.rank()).map(move |j| inverse.iter().map(|row| &row[j]).sum())
            })
            .collect();
        Self {
            source: source.clone(),
            factors,
            projection,
            height_function,
        }
    }

    fn project_weight(&self, weight: &[i64]) -> Result<Vec<i64>, LieError> {
        self.source.check_coordinates(weight)?;
        self.projection
            .iter()
            .map(|row| {
                dot(row, weight)
                    .to_i64()
                    .ok_or(LieError::CoordinateOverflow)
            })
            .collect()
    }

    fn branch(&self, irrep: &Irrep, mut limits: LieLimits) -> Result<Vec<Branch>, LieError> {
        if irrep.algebra() != &self.source {
            return Err(LieError::AlgebraMismatch);
        }
        let character = self.project_character(irrep.compute_weights(&mut limits)?, &mut limits)?;
        self.decompose(character, &mut limits, irrep.dimension())
    }

    fn decompose(
        &self,
        mut character: ProjectedCharacter,
        limits: &mut LieLimits,
        expected_dimension: BigInt,
    ) -> Result<Vec<Branch>, LieError> {
        let mut result = Vec::new();
        let mut dimension = BigInt::zero();
        while let Some(((_, weight), multiplicity)) = character.last_key_value() {
            limits.step()?;
            let branch = self.highest_summand(weight, multiplicity.clone())?;
            let factors = branch
                .factors
                .iter()
                .map(|factor| factor.compute_weights(limits))
                .collect::<Result<Vec<_>, _>>()?;
            self.subtract_character(&mut character, &factors, &branch, limits)?;
            dimension += branch.dimension() * branch.multiplicity();
            result.push(branch);
        }
        if dimension != expected_dimension {
            return Err(LieError::InconsistentCharacter("branching dimension"));
        }
        Ok(result)
    }

    fn project_character(
        &self,
        character: WeightSystem,
        limits: &mut LieLimits,
    ) -> Result<ProjectedCharacter, LieError> {
        let mut projected: ProjectedCharacter = BTreeMap::new();
        for (weight, multiplicity) in character {
            limits.step()?;
            let weight = self.project_weight(&weight)?;
            *projected.entry((self.score(&weight), weight)).or_default() += multiplicity;
            limits.check_weights(projected.len())?;
        }
        Ok(projected)
    }

    fn score(&self, weight: &[i64]) -> BigRational {
        self.height_function
            .iter()
            .zip(weight)
            .map(|(h, &w)| h * BigInt::from(w))
            .sum()
    }

    fn highest_summand(&self, weight: &[i64], multiplicity: BigInt) -> Result<Branch, LieError> {
        let mut tail = weight;
        let mut factors = Vec::new();
        for factor in &self.factors {
            let (labels, remaining) = tail.split_at(factor.rank());
            if labels.iter().any(|&x| x < 0) {
                return Err(LieError::InconsistentCharacter(
                    "non-dominant highest projected weight",
                ));
            }
            factors.push(Irrep::new(factor, labels.to_vec())?);
            tail = remaining;
        }
        Ok(Branch {
            factors,
            charges: tail.to_vec(),
            multiplicity,
        })
    }

    fn subtract_character(
        &self,
        projected: &mut ProjectedCharacter,
        factors: &[WeightSystem],
        branch: &Branch,
        limits: &mut LieLimits,
    ) -> Result<(), LieError> {
        visit_product_weights(
            factors,
            &mut Vec::new(),
            branch.multiplicity(),
            &mut |labels, multiplicity| {
                limits.step()?;
                let key = (self.score(labels), [labels, branch.charges()].concat());
                let Some(term) = projected.get_mut(&key) else {
                    return Err(LieError::InconsistentCharacter("missing projected weight"));
                };
                *term -= multiplicity;
                if term.is_negative() {
                    return Err(LieError::InconsistentCharacter(
                        "negative branch multiplicity",
                    ));
                }
                if term.is_zero() {
                    projected.remove(&key);
                }
                Ok(())
            },
        )
    }
}

/// Racah–Speiser decomposition, with exact signed accumulation and a dimension check.
pub fn tensor_product(
    left: &Irrep,
    right: &Irrep,
    mut limits: LieLimits,
) -> Result<Vec<(Irrep, usize)>, LieError> {
    if left.algebra != right.algebra {
        return Err(LieError::AlgebraMismatch);
    }
    let left_dim = left.dimension();
    let right_dim = right.dimension();
    let (shift, character) = if left_dim >= right_dim {
        (left, right)
    } else {
        (right, left)
    };
    let lambda_rho = translate(&shift.highest_weight, &left.algebra.weyl_vector(), 1)?;
    let mut terms = BTreeMap::<_, BigInt>::new();
    for (weight, multiplicity) in character.compute_weights(&mut limits)? {
        limits.step()?;
        let shifted = translate(&weight, &lambda_rho, 1)?;
        if let Some((dominant, sign)) = fold_to_chamber(&left.algebra, shifted, &mut limits)? {
            *terms.entry(dominant).or_default() += multiplicity * sign;
            limits.check_weights(terms.len())?;
        }
    }
    finish_tensor_product(&left.algebra, terms, left_dim * right_dim)
}

#[derive(Clone, Copy)]
enum Square {
    Symmetric,
    Exterior,
}

impl Square {
    fn dimension(self, multiplicity: &BigInt) -> BigInt {
        let offset = match self {
            Self::Symmetric => 1,
            Self::Exterior => -1,
        };
        multiplicity * (multiplicity + offset) / 2
    }
}

struct CharacterBuilder<'a> {
    algebra: &'a SimpleLieAlgebra,
    lambda: &'a [i64],
    limits: &'a mut LieLimits,
    weights: WeightSystem,
    pending: BTreeMap<(i64, Vec<i64>), Vec<i64>>,
}

impl<'a> CharacterBuilder<'a> {
    fn new(
        algebra: &'a SimpleLieAlgebra,
        lambda: &'a [i64],
        limits: &'a mut LieLimits,
    ) -> Result<Self, LieError> {
        limits.check_weights(1)?;
        Ok(Self {
            algebra,
            lambda,
            limits,
            weights: BTreeMap::new(),
            pending: BTreeMap::from([((0, lambda.to_vec()), vec![0; lambda.len()])]),
        })
    }

    fn build(mut self) -> Result<WeightSystem, LieError> {
        while let Some(((height, weight), difference)) = self.pending.pop_first() {
            self.insert_weight(height, weight, &difference)?;
        }
        Ok(self.weights)
    }

    fn insert_weight(
        &mut self,
        height: i64,
        weight: Vec<i64>,
        difference: &[i64],
    ) -> Result<(), LieError> {
        self.limits.step()?;
        let multiplicity = if height == 0 {
            BigInt::one()
        } else {
            self.freudenthal(height, &weight, difference)?
        };
        self.schedule_lower_weights(height, &weight, difference)?;
        self.weights.insert(weight, multiplicity);
        Ok(())
    }

    fn freudenthal(
        &mut self,
        height: i64,
        weight: &[i64],
        difference: &[i64],
    ) -> Result<BigInt, LieError> {
        let mut numerator = BigInt::zero();
        for root in self
            .algebra
            .positive_roots()
            .iter()
            .take_while(|r| r.height() <= height)
        {
            let mut above = weight.to_vec();
            // The intersection with this root string is contiguous.
            for _ in 0..height / root.height() {
                self.limits.step()?;
                above = translate(&above, root.dynkin_labels(), 1)?;
                let Some(multiplicity) = self.weights.get(&above) else {
                    break;
                };
                numerator += multiplicity
                    * self
                        .algebra
                        .scaled_pairing(root.simple_coordinates(), above.iter().copied());
            }
        }
        let shifted_sum = translate(
            &translate(self.lambda, weight, 1)?,
            &self.algebra.weyl_vector(),
            2,
        )?;
        let denominator = self.algebra.scaled_pairing(difference, shifted_sum);
        let numerator: BigInt = numerator * 2;
        if !denominator.is_positive()
            || !numerator.is_positive()
            || !(&numerator % &denominator).is_zero()
        {
            return Err(LieError::InconsistentCharacter(
                "invalid Freudenthal multiplicity",
            ));
        }
        Ok(numerator / denominator)
    }

    fn schedule_lower_weights(
        &mut self,
        height: i64,
        weight: &[i64],
        difference: &[i64],
    ) -> Result<(), LieError> {
        // Every simple-root string is reached from its top. A positive Dynkin
        // label guarantees the full interval down to the reflected weight.
        for (node, &label) in weight.iter().enumerate().filter(|&(_, &label)| label > 0) {
            let simple: Vec<_> = self
                .algebra
                .cartan_matrix()
                .iter()
                .map(|row| row[node])
                .collect();
            let mut lower = weight.to_vec();
            let mut delta = difference.to_vec();
            for depth in 1..=label {
                self.limits.step()?;
                lower = translate(&lower, &simple, -1)?;
                delta[node] = delta[node]
                    .checked_add(1)
                    .ok_or(LieError::CoordinateOverflow)?;
                let level = height
                    .checked_add(depth)
                    .ok_or(LieError::CoordinateOverflow)?;
                self.pending
                    .entry((level, lower.clone()))
                    .or_insert_with(|| delta.clone());
                self.limits
                    .check_weights(self.weights.len() + self.pending.len() + 1)?;
            }
        }
        Ok(())
    }
}

fn translate(weight: &[i64], step: &[i64], scale: i64) -> Result<Vec<i64>, LieError> {
    weight
        .iter()
        .zip(step)
        .map(|(&w, &a)| {
            i64::try_from(i128::from(w) + i128::from(a) * i128::from(scale))
                .map_err(|_| LieError::CoordinateOverflow)
        })
        .collect()
}

fn fold_to_chamber(
    algebra: &SimpleLieAlgebra,
    mut weight: Vec<i64>,
    limits: &mut LieLimits,
) -> Result<Option<(Vec<i64>, i64)>, LieError> {
    let mut sign = 1;
    loop {
        if weight.contains(&0) {
            return Ok(None);
        }
        let Some(node) = weight.iter().position(|&x| x < 0) else {
            weight.iter_mut().for_each(|x| *x -= 1);
            return Ok(Some((weight, sign)));
        };
        limits.step()?;
        algebra.reflect_in_place(&mut weight, node)?;
        sign = -sign;
    }
}

fn finish_tensor_product(
    algebra: &SimpleLieAlgebra,
    terms: BTreeMap<Vec<i64>, BigInt>,
    expected_dimension: BigInt,
) -> Result<Vec<(Irrep, usize)>, LieError> {
    let mut result = Vec::new();
    let mut dimension = BigInt::zero();
    for (highest, multiplicity) in terms.into_iter().filter(|(_, m)| !m.is_zero()) {
        if multiplicity.is_negative() {
            return Err(LieError::InconsistentCharacter(
                "negative tensor multiplicity",
            ));
        }
        let irrep = Irrep::new(algebra, highest)?;
        dimension += &multiplicity * irrep.dimension();
        result.push((irrep, multiplicity_as_usize(&multiplicity)?));
    }
    if dimension != expected_dimension {
        return Err(LieError::InconsistentCharacter("tensor product dimension"));
    }
    Ok(result)
}

fn multiplicity_as_usize(multiplicity: &BigInt) -> Result<usize, LieError> {
    multiplicity
        .to_usize()
        .ok_or(LieError::LimitExceeded("multiplicity range"))
}

type ProjectedCharacter = BTreeMap<(BigRational, Vec<i64>), BigInt>;

fn validate_projection(
    source: &SimpleLieAlgebra,
    factors: &[SimpleLieAlgebra],
    projection: &[Vec<i64>],
    rank: usize,
) -> Result<(), LieError> {
    let roots: Vec<_> = source
        .positive_roots()
        .iter()
        .cloned()
        .chain(source.negative_roots())
        .collect();
    let by_coroot: BTreeMap<_, _> = roots
        .iter()
        .map(|root| (source.coroot_coordinates(root), root))
        .collect();
    let simple = projection[..rank]
        .iter()
        .map(|row| {
            by_coroot
                .get(row)
                .copied()
                .ok_or(LieError::InvalidEmbedding("semisimple row is not a coroot"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    validate_simple_system(factors, projection, &roots, &simple)?;
    if projection[rank..].iter().any(|row| {
        simple
            .iter()
            .any(|root| !dot(row, root.dynkin_labels()).is_zero())
    }) {
        return Err(LieError::InvalidEmbedding(
            "charge does not centralize the target roots",
        ));
    }
    if !independent_rows(projection) {
        return Err(LieError::InvalidEmbedding("dependent projection rows"));
    }
    Ok(())
}

fn validate_simple_system(
    factors: &[SimpleLieAlgebra],
    projection: &[Vec<i64>],
    roots: &[Root],
    simple: &[&Root],
) -> Result<(), LieError> {
    let root_labels: BTreeSet<_> = roots.iter().map(Root::dynkin_labels).collect();
    let mut offset = 0;
    for factor in factors {
        let block = offset..offset + factor.rank();
        for (i, local_row) in factor.cartan_matrix().iter().enumerate() {
            let row = &projection[offset + i];
            for (j, root) in simple.iter().enumerate() {
                let expected = if block.contains(&j) {
                    local_row[j - offset]
                } else {
                    0
                };
                if dot(row, root.dynkin_labels()) != BigInt::from(expected) {
                    return Err(LieError::InvalidEmbedding(
                        "target Cartan matrix does not match",
                    ));
                }
                if offset + i < j {
                    let difference: Vec<_> = simple[offset + i]
                        .dynkin_labels()
                        .iter()
                        .zip(root.dynkin_labels())
                        .map(|(&a, &b)| a - b)
                        .collect();
                    if root_labels.contains(difference.as_slice()) {
                        return Err(LieError::InvalidEmbedding(
                            "target simple roots do not form a closed subsystem",
                        ));
                    }
                }
            }
        }
        offset = block.end;
    }
    Ok(())
}

fn independent_rows(rows: &[Vec<i64>]) -> bool {
    let mut echelon: Vec<(usize, Vec<BigRational>)> = Vec::new();
    for row in rows {
        let mut rational: Vec<_> = row
            .iter()
            .map(|&x| BigRational::from_integer(x.into()))
            .collect();
        for (pivot, other) in &echelon {
            let scale = rational[*pivot].clone();
            for (x, y) in rational.iter_mut().zip(other) {
                *x -= &scale * y;
            }
        }
        let Some(pivot) = rational.iter().position(|x| !x.is_zero()) else {
            return false;
        };
        let scale = rational[pivot].clone();
        for x in &mut rational {
            *x /= &scale;
        }
        echelon.push((pivot, rational));
    }
    true
}

fn primitive_charge(row: &[BigRational]) -> Vec<i64> {
    let lcm = row
        .iter()
        .map(BigRational::denom)
        .fold(BigInt::one(), |a, b| &a * b / gcd(a.clone(), b.clone()));
    row.iter()
        .map(|x| {
            (x * &lcm)
                .to_integer()
                .to_i64()
                .expect("fixed charge fits i64")
        })
        .collect()
}

fn gcd(mut a: BigInt, mut b: BigInt) -> BigInt {
    while !b.is_zero() {
        (a, b) = (b.clone(), a % b);
    }
    a
}

fn dot(left: &[i64], right: &[i64]) -> BigInt {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| BigInt::from(a) * b)
        .sum()
}

fn visit_product_weights(
    factors: &[WeightSystem],
    weight: &mut Vec<i64>,
    multiplicity: &BigInt,
    visit: &mut impl FnMut(&[i64], &BigInt) -> Result<(), LieError>,
) -> Result<(), LieError> {
    let Some((first, rest)) = factors.split_first() else {
        return visit(weight, multiplicity);
    };
    let offset = weight.len();
    for (labels, copies) in first {
        weight.extend(labels);
        visit_product_weights(rest, weight, &(multiplicity * copies), visit)?;
        weight.truncate(offset);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn branch(embedding: &RegularEmbedding, irrep: &Irrep) -> Vec<Branch> {
        let terms = embedding
            .branch(irrep, LieLimits::new(1_000, 1_000_000))
            .unwrap();
        assert!(terms.iter().all(|term| term.multiplicity().is_one()));
        terms
    }

    fn dimension_products(terms: &[Branch]) -> Vec<Vec<i64>> {
        let mut dims: Vec<Vec<_>> = terms
            .iter()
            .map(|term| {
                term.factors()
                    .iter()
                    .map(|rep| rep.dimension().to_i64().unwrap())
                    .collect()
            })
            .collect();
        dims.sort_unstable();
        dims
    }

    #[test]
    fn exceptional_adjoint_branchings() {
        let e7_su2 = RegularEmbedding::e8_to_e7_su2();
        let adjoint = Irrep::adjoint(e7_su2.source());
        assert_eq!(
            dimension_products(&branch(&e7_su2, &adjoint)),
            [vec![1, 3], vec![56, 2], vec![133, 1]]
        );

        let e6_su3 = RegularEmbedding::e8_to_e6_su3();
        let terms = branch(&e6_su3, &adjoint);
        assert_eq!(
            dimension_products(&terms),
            [vec![1, 8], vec![27, 3], vec![27, 3], vec![78, 1]]
        );
        let bifundamentals: Vec<_> = terms
            .iter()
            .filter(|term| term.dimension() == BigInt::from(81))
            .collect();
        for factor in 0..2 {
            let first = bifundamentals[0].factors()[factor].highest_weight();
            let second = bifundamentals[1].factors()[factor].highest_weight();
            assert_ne!(first, second);
        }

        let so16 = RegularEmbedding::e8_to_so16();
        assert_eq!(
            dimension_products(&branch(&so16, &adjoint)),
            [vec![120], vec![128]]
        );
    }

    #[test]
    fn e7_fundamental_u1_charges() {
        let embedding = RegularEmbedding::e7_to_e6_u1();
        let fundamental = Irrep::fundamental(embedding.source(), 6).unwrap();
        let mut dims_and_charges: Vec<_> = branch(&embedding, &fundamental)
            .iter()
            .map(|term| (term.dimension().to_i64().unwrap(), term.charges()[0]))
            .collect();
        dims_and_charges.sort_unstable();
        assert_eq!(dims_and_charges, [(1, -3), (1, 3), (27, -1), (27, 1)]);
    }

    #[test]
    fn pati_salam_vector_and_spinor() {
        let embedding = RegularEmbedding::so10_to_pati_salam();
        let vector = Irrep::fundamental(embedding.source(), 0).unwrap();
        let spinor = Irrep::fundamental(embedding.source(), 4).unwrap();
        assert_eq!(
            dimension_products(&branch(&embedding, &vector)),
            [vec![1, 2, 2], vec![6, 1, 1]]
        );
        let terms = branch(&embedding, &spinor);
        assert_eq!(dimension_products(&terms), [vec![4, 1, 2], vec![4, 2, 1]]);
        assert_ne!(
            terms[0].factors()[0].highest_weight(),
            terms[1].factors()[0].highest_weight()
        );
    }
}
