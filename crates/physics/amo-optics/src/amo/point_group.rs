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
mod tests;
