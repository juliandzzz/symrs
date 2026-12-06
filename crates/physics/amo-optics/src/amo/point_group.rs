//! Exact molecular point-group character tables, SALCs, and vibrational activity.

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointGroup {
    C2v,
    C3v,
    D2h,
    D3h,
    Td,
    Oh,
}

/// Conjugacy classes and irreducible characters in their tabulated order.
#[derive(Debug)]
pub struct CharacterTable {
    classes: &'static [ConjugacyClass],
    irreps: &'static [Irrep],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConjugacyClass {
    label: &'static str,
    size: usize,
    polar_trace: i8,
    determinant: i8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Irrep {
    label: &'static str,
    characters: &'static [i8],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VibrationalActivity {
    pub infrared: bool,
    pub raman: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VibrationalMode {
    pub irrep: Irrep,
    /// Number of copies of the irrep, not the number of degenerate coordinates.
    pub multiplicity: u64,
    pub activity: VibrationalActivity,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sign {
    Positive,
    Negative,
}

/// One symmetry operation on an ordered, orthonormal real basis. Each
/// source basis vector maps to one distinct target, optionally negated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SignedPermutation {
    images: Vec<(usize, Sign)>,
}

/// A molecular basis acted on by signed permutations, grouped by the
/// character table’s conjugacy classes.
#[derive(Debug)]
pub struct PermutationRepresentation<'a> {
    table: &'static CharacterTable,
    actions: &'a [Vec<SignedPermutation>],
    dimension: usize,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PointGroupError {
    #[error("expected {expected} conjugacy classes, received {actual}")]
    WrongClassCount { expected: usize, actual: usize },
    #[error("class {class} requires {expected} operations, received {actual}")]
    WrongOperationCount {
        class: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("operation in class {class} has basis dimension {actual}; expected {expected}")]
    WrongBasisDimension {
        class: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("the operation for the identity class does not fix the basis")]
    NonIdentity,
    #[error("basis index {basis_index} maps to invalid or repeated target {target}")]
    NotAPermutation { basis_index: usize, target: usize },
    #[error("seed basis index {seed} is outside the basis of dimension {dimension}")]
    SeedOutsideBasis { seed: usize, dimension: usize },
    #[error("unknown irreducible representation: {0}")]
    UnknownIrrep(String),
    #[error("characters do not yield a nonnegative integral multiplicity of {0}")]
    InvalidCharacters(&'static str),
    #[error("a nonlinear molecule must have at least three atoms")]
    TooFewAtoms,
    #[error("the fixed atom count in class {class} exceeds the total number of atoms")]
    TooManyFixedAtoms { class: &'static str },
}

impl PointGroup {
    pub const fn table(self) -> &'static CharacterTable {
        match self {
            Self::C2v => &C2V,
            Self::C3v => &C3V,
            Self::D2h => &D2H,
            Self::D3h => &D3H,
            Self::Td => &TD,
            Self::Oh => &OH,
        }
    }
}

impl ConjugacyClass {
    pub const fn label(self) -> &'static str {
        self.label
    }

    pub const fn size(self) -> usize {
        self.size
    }
}

impl Irrep {
    pub const fn label(self) -> &'static str {
        self.label
    }

    pub const fn dimension(self) -> u8 {
        self.characters[0] as u8
    }

    pub const fn characters(self) -> &'static [i8] {
        self.characters
    }
}

impl CharacterTable {
    pub const fn classes(&self) -> &'static [ConjugacyClass] {
        self.classes
    }

    pub const fn irreps(&self) -> &'static [Irrep] {
        self.irreps
    }

    pub fn order(&self) -> usize {
        self.classes.iter().map(|class| class.size).sum()
    }

    pub fn irrep(&self, label: &str) -> Option<Irrep> {
        self.irreps
            .iter()
            .copied()
            .find(|irrep| irrep.label == label)
    }

    /// Decomposes a real representation from one character per class, in
    /// table order. Returns nonzero multiplicities in irrep order.
    pub fn decompose(&self, characters: &[i64]) -> Result<Vec<(Irrep, u64)>, PointGroupError> {
        self.check_class_count(characters.len())?;
        let order = self.order() as i128;
        let mut multiplicities = Vec::new();
        for &irrep in self.irreps {
            let inner = self.weighted_inner_product(irrep, characters.iter().copied());
            if inner % order != 0 {
                return Err(PointGroupError::InvalidCharacters(irrep.label));
            }
            let copies = u64::try_from(inner / order)
                .map_err(|_| PointGroupError::InvalidCharacters(irrep.label))?;
            if copies != 0 {
                multiplicities.push((irrep, copies));
            }
        }
        Ok(multiplicities)
    }

    /// Symmetry allowance for electric-dipole infrared absorption and
    /// ordinary Raman scattering (a symmetric polarizability tensor).
    pub fn vibrational_activity(
        &self,
        irrep: &str,
    ) -> Result<VibrationalActivity, PointGroupError> {
        Ok(self.activity(self.lookup_irrep(irrep)?))
    }

    /// Resolves Γ_vib = Γ_3N − Γ_translation − Γ_rotation for a nonlinear
    /// molecule. Supply the number of nuclei left in place by an operation in
    /// each class, in table order. Activity denotes symmetry allowance only.
    pub fn vibrational_modes(
        &self,
        fixed_atoms: &[u32],
    ) -> Result<Vec<VibrationalMode>, PointGroupError> {
        self.check_class_count(fixed_atoms.len())?;
        let total = fixed_atoms[0];
        if total < 3 {
            return Err(PointGroupError::TooFewAtoms);
        }
        let characters = self
            .classes
            .iter()
            .zip(fixed_atoms)
            .map(|(class, &fixed)| {
                if fixed > total {
                    return Err(PointGroupError::TooManyFixedAtoms { class: class.label });
                }
                Ok(i64::from(class.polar_trace)
                    * (i64::from(fixed) - 1 - i64::from(class.determinant)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self
            .decompose(&characters)?
            .into_iter()
            .map(|(irrep, multiplicity)| VibrationalMode {
                irrep,
                multiplicity,
                activity: self.activity(irrep),
            })
            .collect())
    }
}

impl SignedPermutation {
    /// `images[i] = (j, sign)` means basis vector i maps to ± basis vector j.
    pub fn new(images: Vec<(usize, Sign)>) -> Result<Self, PointGroupError> {
        let mut seen = vec![false; images.len()];
        for (basis_index, &(target, _)) in images.iter().enumerate() {
            if target >= seen.len() || std::mem::replace(&mut seen[target], true) {
                return Err(PointGroupError::NotAPermutation {
                    basis_index,
                    target,
                });
            }
        }
        Ok(Self { images })
    }

    /// Signed target of each source basis vector, in source order.
    #[must_use]
    pub fn images(&self) -> &[(usize, Sign)] {
        &self.images
    }
}

impl<'a> PermutationRepresentation<'a> {
    /// Supply one action per group element, grouped in table order. Actions
    /// within a class can appear in any order and may coincide for a
    /// nonfaithful representation. This checks counts, dimensions, and the
    /// identity; correct class assignment and the group law are assumed.
    pub fn new(
        group: PointGroup,
        actions: &'a [Vec<SignedPermutation>],
    ) -> Result<Self, PointGroupError> {
        let table = group.table();
        table.check_class_count(actions.len())?;
        for (class, operations) in table.classes.iter().zip(actions) {
            if operations.len() != class.size {
                return Err(PointGroupError::WrongOperationCount {
                    class: class.label,
                    expected: class.size,
                    actual: operations.len(),
                });
            }
        }
        let identity = &actions[0][0];
        if !identity
            .images
            .iter()
            .copied()
            .eq((0..identity.images.len()).map(|i| (i, Sign::Positive)))
        {
            return Err(PointGroupError::NonIdentity);
        }
        let dimension = identity.images.len();
        for (class, operations) in table.classes.iter().zip(actions) {
            if let Some(operation) = operations.iter().find(|op| op.images.len() != dimension) {
                return Err(PointGroupError::WrongBasisDimension {
                    class: class.label,
                    expected: dimension,
                    actual: operation.images.len(),
                });
            }
        }
        Ok(Self {
            table,
            actions,
            dimension,
        })
    }

    /// Applies P_Γ = (dim Γ/|G|) ∑_g χ_Γ(g⁻¹) D(g) to one basis vector.
    /// The characters of all supported groups are real.
    pub fn project_basis_vector(
        &self,
        irrep: &str,
        seed: usize,
    ) -> Result<Vec<BigRational>, PointGroupError> {
        let irrep = self.table.lookup_irrep(irrep)?;
        if seed >= self.dimension {
            return Err(PointGroupError::SeedOutsideBasis {
                seed,
                dimension: self.dimension,
            });
        }
        let scale = BigRational::new(irrep.dimension().into(), self.table.order().into());
        Ok(self
            .project_column(irrep, seed)
            .into_iter()
            .map(|n| &scale * BigRational::from_integer(n.into()))
            .collect())
    }

    /// Returns an exact orthogonal (not unit-normalized) basis of the
    /// requested isotypic component. For higher-dimensional or repeated
    /// irreps the character projector does not choose partner functions or
    /// distinguish equivalent copies.
    pub fn salc_basis(&self, irrep: &str) -> Result<Vec<Vec<BigRational>>, PointGroupError> {
        let irrep = self.table.lookup_irrep(irrep)?;
        let mut basis: Vec<(Vec<BigRational>, BigRational)> = Vec::new();
        for seed in 0..self.dimension {
            let mut vector = self
                .project_column(irrep, seed)
                .into_iter()
                .map(|n| BigRational::from_integer(n.into()))
                .collect::<Vec<_>>();
            for (prev, norm) in &basis {
                let overlap = dot(&vector, prev);
                if !overlap.is_zero() {
                    let scale = overlap / norm;
                    for (coordinate, projected) in vector.iter_mut().zip(prev) {
                        *coordinate -= &scale * projected;
                    }
                }
            }
            if let Some(pivot) = vector.iter().find(|x| !x.is_zero()).cloned() {
                for coordinate in &mut vector {
                    *coordinate /= &pivot;
                }
                let norm = dot(&vector, &vector);
                basis.push((vector, norm));
            }
        }
        Ok(basis.into_iter().map(|(vector, _)| vector).collect())
    }
}

impl CharacterTable {
    fn check_class_count(&self, actual: usize) -> Result<(), PointGroupError> {
        let expected = self.classes.len();
        if actual == expected {
            Ok(())
        } else {
            Err(PointGroupError::WrongClassCount { expected, actual })
        }
    }

    fn lookup_irrep(&self, label: &str) -> Result<Irrep, PointGroupError> {
        self.irrep(label)
            .ok_or_else(|| PointGroupError::UnknownIrrep(label.to_owned()))
    }

    fn weighted_inner_product(
        &self,
        irrep: Irrep,
        characters: impl IntoIterator<Item = i64>,
    ) -> i128 {
        self.classes
            .iter()
            .zip(irrep.characters)
            .zip(characters)
            .map(|((class, &lhs), rhs)| (class.size as i128) * i128::from(lhs) * i128::from(rhs))
            .sum()
    }

    fn activity(&self, irrep: Irrep) -> VibrationalActivity {
        let polar_traces = self
            .classes
            .iter()
            .map(|class| i64::from(class.polar_trace));
        let symmetric_square_traces = self.classes.iter().map(|class| {
            // Λ²V ≅ det(V) ⊗ V for the orthogonal Cartesian representation.
            let trace = i64::from(class.polar_trace);
            trace * (trace - i64::from(class.determinant))
        });
        VibrationalActivity {
            infrared: self.weighted_inner_product(irrep, polar_traces) > 0,
            raman: self.weighted_inner_product(irrep, symmetric_square_traces) > 0,
        }
    }
}

impl PermutationRepresentation<'_> {
    fn project_column(&self, irrep: Irrep, seed: usize) -> Vec<i64> {
        let mut coefficients = vec![0; self.dimension];
        for (operations, &character) in self.actions.iter().zip(irrep.characters) {
            for operation in operations {
                let (target, sign) = operation.images[seed];
                coefficients[target] += match sign {
                    Sign::Positive => i64::from(character),
                    Sign::Negative => -i64::from(character),
                };
            }
        }
        coefficients
    }
}

fn dot(lhs: &[BigRational], rhs: &[BigRational]) -> BigRational {
    lhs.iter().zip(rhs).map(|(a, b)| a * b).sum()
}

const fn class(
    label: &'static str,
    size: usize,
    polar_trace: i8,
    determinant: i8,
) -> ConjugacyClass {
    ConjugacyClass {
        label,
        size,
        polar_trace,
        determinant,
    }
}

const fn irrep(label: &'static str, characters: &'static [i8]) -> Irrep {
    Irrep { label, characters }
}

static C2V: CharacterTable = CharacterTable {
    classes: &[
        class("E", 1, 3, 1),
        class("C2(z)", 1, -1, 1),
        class("sigma_v(xz)", 1, 1, -1),
        class("sigma_v(yz)", 1, 1, -1),
    ],
    irreps: &[
        irrep("A1", &[1, 1, 1, 1]),
        irrep("A2", &[1, 1, -1, -1]),
        irrep("B1", &[1, -1, 1, -1]),
        irrep("B2", &[1, -1, -1, 1]),
    ],
};

static C3V: CharacterTable = CharacterTable {
    classes: &[
        class("E", 1, 3, 1),
        class("C3", 2, 0, 1),
        class("sigma_v", 3, 1, -1),
    ],
    irreps: &[
        irrep("A1", &[1, 1, 1]),
        irrep("A2", &[1, 1, -1]),
        irrep("E", &[2, -1, 0]),
    ],
};

static D2H: CharacterTable = CharacterTable {
    classes: &[
        class("E", 1, 3, 1),
        class("C2(z)", 1, -1, 1),
        class("C2(y)", 1, -1, 1),
        class("C2(x)", 1, -1, 1),
        class("i", 1, -3, -1),
        class("sigma(xy)", 1, 1, -1),
        class("sigma(xz)", 1, 1, -1),
        class("sigma(yz)", 1, 1, -1),
    ],
    irreps: &[
        irrep("Ag", &[1, 1, 1, 1, 1, 1, 1, 1]),
        irrep("B1g", &[1, 1, -1, -1, 1, 1, -1, -1]),
        irrep("B2g", &[1, -1, 1, -1, 1, -1, 1, -1]),
        irrep("B3g", &[1, -1, -1, 1, 1, -1, -1, 1]),
        irrep("Au", &[1, 1, 1, 1, -1, -1, -1, -1]),
        irrep("B1u", &[1, 1, -1, -1, -1, -1, 1, 1]),
        irrep("B2u", &[1, -1, 1, -1, -1, 1, -1, 1]),
        irrep("B3u", &[1, -1, -1, 1, -1, 1, 1, -1]),
    ],
};

static D3H: CharacterTable = CharacterTable {
    classes: &[
        class("E", 1, 3, 1),
        class("C3", 2, 0, 1),
        class("C2'", 3, -1, 1),
        class("sigma_h", 1, 1, -1),
        class("S3", 2, -2, -1),
        class("sigma_v", 3, 1, -1),
    ],
    irreps: &[
        irrep("A1'", &[1, 1, 1, 1, 1, 1]),
        irrep("A2'", &[1, 1, -1, 1, 1, -1]),
        irrep("E'", &[2, -1, 0, 2, -1, 0]),
        irrep("A1''", &[1, 1, 1, -1, -1, -1]),
        irrep("A2''", &[1, 1, -1, -1, -1, 1]),
        irrep("E''", &[2, -1, 0, -2, 1, 0]),
    ],
};

static TD: CharacterTable = CharacterTable {
    classes: &[
        class("E", 1, 3, 1),
        class("C3", 8, 0, 1),
        class("C2", 3, -1, 1),
        class("S4", 6, -1, -1),
        class("sigma_d", 6, 1, -1),
    ],
    irreps: &[
        irrep("A1", &[1, 1, 1, 1, 1]),
        irrep("A2", &[1, 1, 1, -1, -1]),
        irrep("E", &[2, -1, 2, 0, 0]),
        irrep("T1", &[3, 0, -1, 1, -1]),
        irrep("T2", &[3, 0, -1, -1, 1]),
    ],
};

static OH: CharacterTable = CharacterTable {
    classes: &[
        class("E", 1, 3, 1),
        class("C3", 8, 0, 1),
        class("C2(edge)", 6, -1, 1),
        class("C4", 6, 1, 1),
        class("C2(face)", 3, -1, 1),
        class("i", 1, -3, -1),
        class("S6", 8, 0, -1),
        class("sigma_d", 6, 1, -1),
        class("S4", 6, -1, -1),
        class("sigma_h", 3, 1, -1),
    ],
    irreps: &[
        irrep("A1g", &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        irrep("A2g", &[1, 1, -1, -1, 1, 1, 1, -1, -1, 1]),
        irrep("Eg", &[2, -1, 0, 0, 2, 2, -1, 0, 0, 2]),
        irrep("T1g", &[3, 0, -1, 1, -1, 3, 0, -1, 1, -1]),
        irrep("T2g", &[3, 0, 1, -1, -1, 3, 0, 1, -1, -1]),
        irrep("A1u", &[1, 1, 1, 1, 1, -1, -1, -1, -1, -1]),
        irrep("A2u", &[1, 1, -1, -1, 1, -1, -1, 1, 1, -1]),
        irrep("Eu", &[2, -1, 0, 0, 2, -2, 1, 0, 0, -2]),
        irrep("T1u", &[3, 0, -1, 1, -1, -3, 0, 1, -1, 1]),
        irrep("T2u", &[3, 0, 1, -1, -1, -3, 0, -1, 1, 1]),
    ],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_have_exact_row_and_column_orthogonality() {
        for (group, order) in [
            (PointGroup::C2v, 4),
            (PointGroup::C3v, 6),
            (PointGroup::D2h, 8),
            (PointGroup::D3h, 12),
            (PointGroup::Td, 24),
            (PointGroup::Oh, 48),
        ] {
            let table = group.table();
            assert_eq!(table.order(), order);
            assert_eq!(table.classes().len(), table.irreps().len());
            assert_eq!(table.classes()[0].label(), "E");
            for (i, lhs) in table.irreps().iter().enumerate() {
                assert_eq!(lhs.characters().len(), table.classes().len());
                for (j, rhs) in table.irreps().iter().enumerate() {
                    let inner: i64 = lhs
                        .characters()
                        .iter()
                        .zip(rhs.characters())
                        .zip(table.classes())
                        .map(|((&a, &b), class)| i64::from(a) * i64::from(b) * class.size() as i64)
                        .sum();
                    assert_eq!(
                        inner,
                        if i == j { order as i64 } else { 0 },
                        "{group:?}: {lhs:?} {rhs:?}"
                    );
                }
            }
            for (i, class) in table.classes().iter().enumerate() {
                for j in 0..table.classes().len() {
                    let inner: i64 = table
                        .irreps()
                        .iter()
                        .map(|irrep| {
                            i64::from(irrep.characters()[i]) * i64::from(irrep.characters()[j])
                        })
                        .sum();
                    assert_eq!(
                        inner,
                        if i == j {
                            (order / class.size()) as i64
                        } else {
                            0
                        },
                        "{group:?}: {i} {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn water_hydrogen_salcs_are_symmetric_and_antisymmetric() {
        // The molecular plane is yz; C2(z) and reflection in xz exchange the H atoms.
        let identity = permutation([0, 1]);
        let swap = permutation([1, 0]);
        let actions = [
            vec![identity.clone()],
            vec![swap.clone()],
            vec![swap],
            vec![identity],
        ];
        let rep = PermutationRepresentation::new(PointGroup::C2v, &actions).unwrap();
        assert_eq!(
            rep.project_basis_vector("A1", 0).unwrap(),
            fractions([1, 1], 2)
        );
        assert_eq!(
            rep.project_basis_vector("B2", 0).unwrap(),
            fractions([1, -1], 2)
        );
        assert_eq!(rep.salc_basis("A1").unwrap(), vec![fractions([1, 1], 1)]);
        assert_eq!(rep.salc_basis("B2").unwrap(), vec![fractions([1, -1], 1)]);
        assert!(rep.salc_basis("A2").unwrap().is_empty());
        assert!(rep.salc_basis("B1").unwrap().is_empty());
    }

    #[test]
    fn ammonia_hydrogen_projectors_are_complete_and_produce_two_e_salcs() {
        // The nitrogen and C3 axis are out of the three-H 1s orbital basis.
        let actions = [
            vec![permutation([0, 1, 2])],
            vec![permutation([1, 2, 0]), permutation([2, 0, 1])],
            vec![
                permutation([0, 2, 1]),
                permutation([2, 1, 0]),
                permutation([1, 0, 2]),
            ],
        ];
        let rep = PermutationRepresentation::new(PointGroup::C3v, &actions).unwrap();
        assert_eq!(
            rep.project_basis_vector("A1", 0).unwrap(),
            fractions([1, 1, 1], 3)
        );
        assert_eq!(
            rep.project_basis_vector("E", 0).unwrap(),
            fractions([2, -1, -1], 3)
        );
        let a1 = rep.salc_basis("A1").unwrap();
        let e = rep.salc_basis("E").unwrap();
        assert_eq!(a1, vec![fractions([1, 1, 1], 1)]);
        assert_eq!(e, vec![fractions([2, -1, -1], 2), fractions([0, 1, -1], 1)]);
        assert!(rep.salc_basis("A2").unwrap().is_empty());
        let basis = [&a1[0], &e[0], &e[1]];
        for (i, v) in basis.into_iter().enumerate() {
            for w in &basis[..i] {
                assert!(dot(v, w).is_zero());
            }
        }
        for i in 0..3 {
            let columns =
                ["A1", "A2", "E"].map(|irrep| rep.project_basis_vector(irrep, i).unwrap());
            for j in 0..3 {
                let sum: BigRational = columns.iter().map(|column| &column[j]).sum();
                assert_eq!(sum, BigRational::from_integer(i64::from(i == j).into()));
            }
        }
    }

    #[test]
    fn signed_orbitals_and_input_validation_respect_basis_order() {
        let positive = SignedPermutation::new(vec![(0, Sign::Positive)]).unwrap();
        let negative = SignedPermutation::new(vec![(0, Sign::Negative)]).unwrap();
        let actions = [
            vec![positive.clone()],
            vec![negative.clone()],
            vec![positive],
            vec![negative],
        ];
        let rep = PermutationRepresentation::new(PointGroup::C2v, &actions).unwrap();
        assert_eq!(
            rep.project_basis_vector("B1", 0).unwrap(),
            fractions([1], 1)
        );
        assert!(rep.project_basis_vector("B2", 0).unwrap()[0].is_zero());
        assert!(matches!(
            rep.project_basis_vector("B1", 1),
            Err(PointGroupError::SeedOutsideBasis { .. })
        ));
        assert!(matches!(
            rep.salc_basis("B3"),
            Err(PointGroupError::UnknownIrrep(_))
        ));
        assert!(matches!(
            SignedPermutation::new(vec![(0, Sign::Positive), (0, Sign::Negative)]),
            Err(PointGroupError::NotAPermutation {
                basis_index: 1,
                target: 0
            })
        ));
        assert!(matches!(
            PermutationRepresentation::new(PointGroup::C2v, &actions[..3]),
            Err(PointGroupError::WrongClassCount { .. })
        ));
        let mut invalid = actions.clone();
        invalid[1].clear();
        assert!(matches!(
            PermutationRepresentation::new(PointGroup::C2v, &invalid),
            Err(PointGroupError::WrongOperationCount { .. })
        ));
        invalid[1].push(permutation([0, 1]));
        assert!(matches!(
            PermutationRepresentation::new(PointGroup::C2v, &invalid),
            Err(PointGroupError::WrongBasisDimension { .. })
        ));
        invalid.swap(0, 3);
        assert!(matches!(
            PermutationRepresentation::new(PointGroup::C2v, &invalid),
            Err(PointGroupError::NonIdentity)
        ));
    }

    #[test]
    fn vibrational_modes_resolve_dimensions_and_optical_activity() {
        let both = (true, true);
        let ir = (true, false);
        let raman = (false, true);
        let silent = (false, false);
        // Class-wise fixed nuclei for H2O (yz plane), NH3, BF3, CH4 and SF6.
        assert_eq!(
            modes(PointGroup::C2v, &[3, 1, 1, 3]),
            vec![("A1", 2, both), ("B2", 1, both)]
        );
        assert_eq!(
            modes(PointGroup::C3v, &[4, 1, 2]),
            vec![("A1", 2, both), ("E", 2, both)]
        );
        assert_eq!(
            modes(PointGroup::D3h, &[4, 1, 2, 4, 1, 2]),
            vec![("A1'", 1, raman), ("E'", 2, both), ("A2''", 1, ir)]
        );
        assert_eq!(
            modes(PointGroup::Td, &[5, 2, 1, 1, 3]),
            vec![("A1", 1, raman), ("E", 1, raman), ("T2", 2, both)]
        );
        assert_eq!(
            modes(PointGroup::Oh, &[7, 1, 1, 3, 3, 1, 1, 3, 1, 5]),
            vec![
                ("A1g", 1, raman),
                ("Eg", 1, raman),
                ("T2g", 1, raman),
                ("T1u", 2, ir),
                ("T2u", 1, silent)
            ]
        );
    }

    #[test]
    fn centrosymmetric_selection_rules_exclude_shared_ir_and_raman_modes() {
        let d2h = PointGroup::D2h.table();
        for &irrep in d2h.irreps() {
            let label = irrep.label();
            let activity = d2h.vibrational_activity(label).unwrap();
            assert_eq!(activity.raman, label.ends_with('g'));
            assert_eq!(activity.infrared, matches!(label, "B1u" | "B2u" | "B3u"));
        }
        assert!(matches!(
            d2h.decompose(&[1, 0, 0, 0, 0, 0, 0, 0]),
            Err(PointGroupError::InvalidCharacters(_))
        ));
        let c2v = PointGroup::C2v.table();
        assert!(matches!(
            c2v.vibrational_modes(&[3, 4, 1, 3]),
            Err(PointGroupError::TooManyFixedAtoms { .. })
        ));
        assert!(matches!(
            c2v.vibrational_modes(&[2, 1, 1, 2]),
            Err(PointGroupError::TooFewAtoms)
        ));
    }

    fn permutation<const N: usize>(targets: [usize; N]) -> SignedPermutation {
        SignedPermutation::new(targets.map(|i| (i, Sign::Positive)).into()).unwrap()
    }

    fn fractions<const N: usize>(numerators: [i64; N], denominator: i64) -> Vec<BigRational> {
        numerators
            .into_iter()
            .map(|n| BigRational::new(n.into(), denominator.into()))
            .collect()
    }

    fn modes(group: PointGroup, fixed_atoms: &[u32]) -> Vec<(&'static str, u64, (bool, bool))> {
        let modes = group.table().vibrational_modes(fixed_atoms).unwrap();
        let dimension: u64 = modes
            .iter()
            .map(|mode| u64::from(mode.irrep.dimension()) * mode.multiplicity)
            .sum();
        assert_eq!(dimension, 3 * u64::from(fixed_atoms[0]) - 6);
        modes
            .into_iter()
            .map(|mode| {
                (
                    mode.irrep.label(),
                    mode.multiplicity,
                    (mode.activity.infrared, mode.activity.raman),
                )
            })
            .collect()
    }
}
