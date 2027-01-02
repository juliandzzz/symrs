//! Exact critical algebras of Lee–Pomeransky polynomials and Baikov cuts.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, Monomial, MonomialOrder, Polynomial,
    PolynomialError, PolynomialIdeal, RationalFunction, SparseMatrixError,
    SparseRationalFunctionMatrix, commutative::CommutativeAlgebraError,
};
use symrs_core::{Expr, ExprError, Symbol, substitute};
use thiserror::Error;

use super::representation::MaximalCut;
use crate::SymanzikPolynomials;

/// Exact values of the kinematic symbols (including squared masses).
/// A computed count is at this point; genericity is not inferred from one sample.
pub type KinematicPoint = BTreeMap<Symbol, BigRational>;

/// Bounds work on surviving Lee–Pomeransky sectors, not the size of the Boolean lattice.
#[derive(Clone, Copy, Debug)]
pub struct MasterCountLimits {
    /// Number of candidate sectors, including symmetry images.
    pub max_sectors: usize,
    /// Per-sector bounds for the critical ideal and quotient staircase.
    pub groebner: GroebnerLimits,
}

impl Default for MasterCountLimits {
    fn default() -> Self {
        Self {
            max_sectors: 1 << 20,
            groebner: GroebnerLimits::default(),
        }
    }
}

impl MasterCountLimits {
    /// Removes work budgets while retaining representation and overflow checks.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_sectors: usize::MAX,
            groebner: GroebnerLimits {
                max_generators: usize::MAX,
                max_variables: usize::MAX,
                max_critical_pairs: usize::MAX,
                max_reduction_steps: usize::MAX,
                max_terms_per_polynomial: usize::MAX,
                max_total_basis_terms: usize::MAX,
                max_matrix_terms: usize::MAX,
                max_coefficient_bits: u64::MAX,
            },
        }
    }

    #[must_use]
    pub const fn with_max_sectors(mut self, max_sectors: usize) -> Self {
        self.max_sectors = max_sectors;
        self
    }

    #[must_use]
    pub const fn with_groebner(mut self, groebner: GroebnerLimits) -> Self {
        self.groebner = groebner;
        self
    }
}

#[derive(Debug, Error)]
pub enum MasterCountError {
    /// The caller interrupted computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("missing rational value for kinematic symbol {0:?}")]
    MissingKinematics(Symbol),
    #[error("specialization assigns integration coordinate {0:?}")]
    SpecializedCoordinate(Symbol),
    #[error("duplicate integration coordinate {0:?}")]
    DuplicateCoordinate(Symbol),
    #[error("kinematic specialization makes the Baikov coefficient denominator zero")]
    KinematicPole,
    #[error("the Baikov denominator depends on an integration coordinate")]
    CoordinateDenominator,
    #[error(
        "critical ideal has positive dimension; no finite staircase count (inspect dimension() or specialize the kinematics differently)"
    )]
    PositiveDimensional,
    #[error(
        "sector {sector:#x} has a positive dimension critical ideal; inspect CriticalPointSystem::from_lee_pomeransky on this sector"
    )]
    PositiveDimensionalSector { sector: u64 },
    #[error("Lee–Pomeransky enumeration exceeds the limit of {0} candidate sectors")]
    SectorBudget(usize),
    #[error(transparent)]
    Dimension(#[from] CommutativeAlgebraError),
    #[error("the quotient staircase exceeds the limit of {0} standard monomials")]
    StaircaseLimit(usize),
    #[error("sector {sector:#x} contains an edge outside the {edges}-edge mask")]
    InvalidSector { sector: u64, edges: usize },
    #[error("{edges} parameters exceed the {limit}-parameter sector limit")]
    SectorLimit { edges: usize, limit: usize },
    #[error("symmetry {0} is not a permutation of the integration coordinates")]
    InvalidPermutation(usize),
    #[error("permutation {0} does not preserve the critical polynomial")]
    NotASymmetry(usize),
    #[error("the sum of sector counts exceeds usize")]
    CountOverflow,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    #[error(transparent)]
    LinearAlgebra(#[from] SparseMatrixError),
}

/// The affine critical system `∂P = 0, wP − 1 = 0`, in the given coordinate order.
/// Saturation excludes `P = 0`, but does not exclude zero coordinates.
#[derive(Clone, Debug)]
pub struct CriticalPointSystem {
    polynomial: Polynomial,
    coordinates: Vec<Symbol>,
    inverse: Symbol,
    equations: Vec<Polynomial>,
}

impl CriticalPointSystem {
    /// Specializes all symbols other than the listed integration coordinates.
    pub fn from_polynomial(
        polynomial: &Polynomial,
        coordinates: &[Symbol],
        kinematics: &KinematicPoint,
    ) -> Result<Self, MasterCountError> {
        symrs_core::check_cancelled()?;
        Self::new(
            specialize(polynomial, coordinates, kinematics)?,
            coordinates,
        )
    }

    /// Sets Schwinger parameters of inactive edges to zero, retaining the original loop count.
    /// Bit `i` selects the parameter of edge `i` in [`SymanzikPolynomials::parameters`].
    pub fn from_lee_pomeransky(
        symanzik: &SymanzikPolynomials,
        sector: u64,
        kinematics: &KinematicPoint,
    ) -> Result<Self, MasterCountError> {
        symrs_core::check_cancelled()?;
        let parameters = symanzik.parameters().cloned().collect::<Vec<_>>();
        check_sector(sector, parameters.len())?;
        reject_coordinate_assignments(&parameters, kinematics)?;
        let polynomial = lee_pomeransky_polynomial(symanzik);
        let (active, polynomial) = restrict_sector(&polynomial, &parameters, sector)?;
        Self::from_polynomial(&polynomial, &active, kinematics)
    }

    /// Builds the logarithmic critical equations in the uncut coordinates.
    /// A cut declared zero has the empty critical scheme (the unit ideal).
    pub fn from_baikov(
        cut: &MaximalCut,
        kinematics: &KinematicPoint,
    ) -> Result<Self, MasterCountError> {
        symrs_core::check_cancelled()?;
        reject_coordinate_assignments(cut.active_coordinates(), kinematics)?;
        let coordinates = cut.remaining_coordinates();
        if cut.is_zero() {
            return Self::from_polynomial(&Polynomial::zero(), coordinates, kinematics);
        }
        let polynomial = cut.polynomial();
        let mut numerator = specialize(polynomial.numerator(), coordinates, kinematics)?;
        let denominator = specialize(polynomial.denominator(), coordinates, kinematics)?;
        if denominator.is_zero() {
            return Err(MasterCountError::KinematicPole);
        }
        if !denominator.variables().is_empty() {
            return Err(MasterCountError::CoordinateDenominator);
        }
        let (_, value) = denominator.terms().next().expect("nonzero constant");
        for coefficient in numerator.terms.values_mut() {
            *coefficient /= value;
        }
        Self::new(numerator, coordinates)
    }

    pub fn polynomial(&self) -> &Polynomial {
        &self.polynomial
    }

    pub fn coordinates(&self) -> &[Symbol] {
        &self.coordinates
    }

    pub fn inverse_variable(&self) -> &Symbol {
        &self.inverse
    }

    pub fn equations(&self) -> &[Polynomial] {
        &self.equations
    }

    /// Krull dimension of the saturated critical scheme. `None` denotes the
    /// empty scheme, zero an isolated finite scheme. This is not a master count.
    pub fn dimension(&self) -> Result<Option<usize>, MasterCountError> {
        symrs_core::check_cancelled()?;
        let variables = self.coordinates.iter().chain([&self.inverse]).cloned();
        let ideal = PolynomialIdeal::new(self.equations.iter().cloned(), variables)
            .map_err(CommutativeAlgebraError::from)?;
        Ok(ideal.krull_dimension()?)
    }

    /// Returns the scheme length (critical points counted with multiplicity).
    /// Positive-dimensional critical loci are reported, not counted as zero.
    pub fn count(&self) -> Result<usize, MasterCountError> {
        self.count_with_limits(GroebnerLimits::default())
    }

    /// Exact grevlex Gröbner computation; `max_total_basis_terms` also bounds the staircase.
    pub fn count_with_limits(&self, limits: GroebnerLimits) -> Result<usize, MasterCountError> {
        self.count_invariants(&[], limits)
    }

    /// Dimension of the critical algebra invariant under the supplied permutation generators.
    /// Permutations map each coordinate slot to its image. They must preserve `P`; the inverse
    /// saturation variable is fixed. For simple critical points this counts group orbits.
    pub fn count_symmetry_invariants(
        &self,
        generators: &[Vec<usize>],
    ) -> Result<usize, MasterCountError> {
        validate_symmetries(&self.polynomial, &self.coordinates, generators)?;
        self.count_invariants(generators, GroebnerLimits::default())
    }

    fn new(polynomial: Polynomial, coordinates: &[Symbol]) -> Result<Self, MasterCountError> {
        let inverse = (0..)
            .map(|index| Symbol::new(format!("_baikov_inverse_{index}")))
            .find(|candidate| !coordinates.contains(candidate))
            .expect("only finitely many integration coordinates");
        let mut equations = coordinates
            .iter()
            .map(|variable| {
                symrs_core::check_cancelled()?;
                Ok(polynomial.partial_derivative(variable))
            })
            .collect::<Result<Vec<_>, symrs_core::Cancelled>>()?;
        equations.push(Polynomial::from_expr(&Expr::add([
            Expr::mul([Expr::symbol(inverse.name()), polynomial.to_expr()]),
            Expr::integer(-1),
        ]))?);
        Ok(Self {
            polynomial,
            coordinates: coordinates.to_vec(),
            inverse,
            equations,
        })
    }

    fn count_invariants(
        &self,
        generators: &[Vec<usize>],
        limits: GroebnerLimits,
    ) -> Result<usize, MasterCountError> {
        symrs_core::check_cancelled()?;
        let basis = GroebnerBasis::compute_with_order(
            self.equations.iter().cloned(),
            MonomialOrder::Grevlex,
            limits,
        )?;
        symrs_core::check_cancelled()?;
        if basis.is_unit_ideal() {
            return Ok(0);
        }
        let mut variables = self.coordinates.clone();
        variables.push(self.inverse.clone());
        variables.sort_unstable();
        if !basis.is_zero_dimensional(&variables) {
            return Err(MasterCountError::PositiveDimensional);
        }
        let leading = basis
            .leading_monomials(&variables)
            .expect("basis in its declared ring");
        let mut standard = Vec::new();
        let mut count = 0;
        visit_staircase(&leading, variables.len(), |powers| {
            if count == limits.max_total_basis_terms {
                return Err(MasterCountError::StaircaseLimit(count));
            }
            count += 1;
            if !generators.is_empty() {
                standard.push(powers.to_vec());
            }
            Ok(())
        })?;
        if generators.is_empty() {
            return Ok(count);
        }
        let rank =
            symmetry_relation_rank(&basis, &variables, &self.coordinates, &standard, generators)?;
        Ok(count - rank)
    }
}

/// The Lee–Pomeransky polynomial `G = U + F` before kinematic specialization.
pub fn lee_pomeransky_polynomial(symanzik: &SymanzikPolynomials) -> Polynomial {
    symanzik.lee_pomeransky()
}

/// Sums the exact critical counts over sector orbits, using the stabilizer in each orbit.
/// Before specialization the zero-based permutations must preserve the symbolic polynomial.
/// At most 64 parameters fit in a mask. See [`MasterCountLimits`] for work bounds.
pub fn count_lee_pomeransky_masters(
    symanzik: &SymanzikPolynomials,
    kinematics: &KinematicPoint,
    symmetries: &[Vec<usize>],
) -> Result<usize, MasterCountError> {
    count_lee_pomeransky_masters_with_limits(
        symanzik,
        kinematics,
        symmetries,
        MasterCountLimits::default(),
    )
}

/// As [`count_lee_pomeransky_masters`], with explicit enumeration and Gröbner budgets.
pub fn count_lee_pomeransky_masters_with_limits(
    symanzik: &SymanzikPolynomials,
    kinematics: &KinematicPoint,
    symmetries: &[Vec<usize>],
    limits: MasterCountLimits,
) -> Result<usize, MasterCountError> {
    symrs_core::check_cancelled()?;
    let parameters = symanzik.parameters().cloned().collect::<Vec<_>>();
    let edges = parameters.len();
    check_sector(0, edges)?;
    reject_coordinate_assignments(&parameters, kinematics)?;
    let polynomial = lee_pomeransky_polynomial(symanzik);
    validate_symmetries(&polynomial, &parameters, symmetries)?;
    let polynomial = specialize(&polynomial, &parameters, kinematics)?;
    let mut visited = HashSet::new();
    let mut count = 0usize;
    for (index, sector) in candidate_sectors(&polynomial, &parameters).enumerate() {
        symrs_core::check_cancelled()?;
        if index == limits.max_sectors {
            return Err(MasterCountError::SectorBudget(limits.max_sectors));
        }
        if visited.contains(&sector) {
            continue;
        }
        let stabilizer = if symmetries.is_empty() {
            Vec::new()
        } else {
            visit_sector_orbit(sector, symmetries, edges, &mut visited, limits.max_sectors)?
        };
        let (active, restricted) = restrict_sector(&polynomial, &parameters, sector)?;
        let length = CriticalPointSystem::new(restricted, &active)?
            .count_invariants(&stabilizer, limits.groebner)
            .map_err(|error| match error {
                MasterCountError::PositiveDimensional => {
                    MasterCountError::PositiveDimensionalSector { sector }
                }
                other => other,
            })?;
        count = count
            .checked_add(length)
            .ok_or(MasterCountError::CountOverflow)?;
    }
    Ok(count)
}

// Euler’s identity rules out a nonzero critical value for a homogeneous polynomial
// of positive degree. Setting more parameters to zero preserves this exclusion.
fn candidate_sectors(polynomial: &Polynomial, parameters: &[Symbol]) -> impl Iterator<Item = u64> {
    let slots: Vec<_> = polynomial
        .variables()
        .iter()
        .map(|variable| {
            parameters
                .iter()
                .position(|p| p == variable)
                .expect("specialized coordinate")
        })
        .collect();
    let supports: Vec<_> = polynomial
        .terms()
        .map(|(powers, _)| {
            let mask = powers
                .iter()
                .zip(&slots)
                .filter(|(p, _)| **p != 0)
                .fold(0u64, |mask, (_, i)| mask | (1 << i));
            let degree = powers.iter().copied().map(u64::from).sum::<u64>();
            (mask, degree)
        })
        .collect();
    let full = 1u64
        .checked_shl(parameters.len() as u32)
        .unwrap_or(0)
        .wrapping_sub(1);
    let mut stack = vec![(full, parameters.len())];
    std::iter::from_fn(move || {
        while let Some((sector, end)) = stack.pop() {
            let mut degrees = supports
                .iter()
                .filter_map(|(mask, d)| (mask & sector == *mask).then_some(*d));
            let Some(first) = degrees.next() else {
                continue;
            };
            if sector == 0 || (first != 0 && degrees.all(|d| d == first)) {
                continue;
            }
            // Delete bits in strictly decreasing order: every support has one parent.
            stack.extend((0..end).map(|i| (sector ^ (1 << i), i)));
            return Some(sector);
        }
        None
    })
}

fn specialize(
    polynomial: &Polynomial,
    coordinates: &[Symbol],
    kinematics: &KinematicPoint,
) -> Result<Polynomial, MasterCountError> {
    let mut coordinate_set = BTreeSet::new();
    for coordinate in coordinates {
        if !coordinate_set.insert(coordinate) {
            return Err(MasterCountError::DuplicateCoordinate(coordinate.clone()));
        }
    }
    reject_coordinate_assignments(coordinates, kinematics)?;
    let expression = polynomial.to_expr();
    let replacements = symrs_core::free_symbols(&expression)
        .into_iter()
        .filter(|symbol| !coordinate_set.contains(symbol))
        .map(|symbol| {
            let value = kinematics
                .get(&symbol)
                .ok_or_else(|| MasterCountError::MissingKinematics(symbol.clone()))?;
            Ok((
                Expr::symbol(symbol.name()),
                Expr::from_rational(value.clone())?,
            ))
        })
        .collect::<Result<HashMap<_, _>, MasterCountError>>()?;
    let specialized = Polynomial::from_expr(&substitute(&expression, &replacements)?)?;
    // Drop ambient tags of coordinates that disappeared by exact cancellation.
    Ok(Polynomial::from_expr(&specialized.to_expr())?)
}

fn reject_coordinate_assignments(
    coordinates: &[Symbol],
    kinematics: &KinematicPoint,
) -> Result<(), MasterCountError> {
    if let Some(coordinate) = coordinates.iter().find(|c| kinematics.contains_key(*c)) {
        return Err(MasterCountError::SpecializedCoordinate(coordinate.clone()));
    }
    Ok(())
}

fn check_sector(sector: u64, edges: usize) -> Result<(), MasterCountError> {
    if edges > 64 {
        return Err(MasterCountError::SectorLimit { edges, limit: 64 });
    }
    if edges < 64 && sector >> edges != 0 {
        return Err(MasterCountError::InvalidSector { sector, edges });
    }
    Ok(())
}

fn restrict_sector(
    polynomial: &Polynomial,
    parameters: &[Symbol],
    sector: u64,
) -> Result<(Vec<Symbol>, Polynomial), MasterCountError> {
    let (active, inactive): (Vec<_>, Vec<_>) = parameters
        .iter()
        .enumerate()
        .partition(|(index, _)| sector & (1 << index) != 0);
    let zero = inactive
        .into_iter()
        .map(|(_, parameter)| (Expr::symbol(parameter.name()), Expr::integer(0)))
        .collect();
    let polynomial = Polynomial::from_expr(&substitute(&polynomial.to_expr(), &zero)?)?;
    Ok((
        active
            .into_iter()
            .map(|(_, parameter)| parameter.clone())
            .collect(),
        polynomial,
    ))
}

fn visit_staircase(
    leading: &[Vec<u32>],
    variables: usize,
    mut visit: impl FnMut(&[u32]) -> Result<(), MasterCountError>,
) -> Result<(), MasterCountError> {
    let mut prefix_ideals = vec![Vec::new(); variables];
    for powers in leading {
        let last = powers
            .iter()
            .rposition(|power| *power != 0)
            .expect("non-unit ideal");
        prefix_ideals[last].push(powers.as_slice());
    }
    fn extend(
        prefix_ideals: &[Vec<&[u32]>],
        prefix: &mut Vec<u32>,
        visit: &mut impl FnMut(&[u32]) -> Result<(), MasterCountError>,
    ) -> Result<(), MasterCountError> {
        symrs_core::check_cancelled()?;
        let position = prefix.len();
        if position == prefix_ideals.len() {
            return visit(prefix);
        }
        let limit = prefix_ideals[position]
            .iter()
            .filter(|powers| powers.iter().zip(prefix.iter()).all(|(m, p)| m <= p))
            .map(|powers| powers[position])
            .min()
            .expect("pure power on every quotient axis");
        for exponent in 0..limit {
            prefix.push(exponent);
            extend(prefix_ideals, prefix, visit)?;
            prefix.pop();
        }
        Ok(())
    }
    extend(
        &prefix_ideals,
        &mut Vec::with_capacity(variables),
        &mut visit,
    )
}

fn validate_symmetries(
    polynomial: &Polynomial,
    coordinates: &[Symbol],
    generators: &[Vec<usize>],
) -> Result<(), MasterCountError> {
    let expression = polynomial.to_expr();
    for (index, permutation) in generators.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let mut seen = vec![false; coordinates.len()];
        if permutation.len() != coordinates.len()
            || permutation
                .iter()
                .any(|&image| image >= seen.len() || std::mem::replace(&mut seen[image], true))
        {
            return Err(MasterCountError::InvalidPermutation(index));
        }
        let replacements = coordinates
            .iter()
            .zip(permutation.iter())
            .map(|(from, &to)| {
                (
                    Expr::symbol(from.name()),
                    Expr::symbol(coordinates[to].name()),
                )
            })
            .collect();
        let image = Polynomial::from_expr(&substitute(&expression, &replacements)?)?;
        if image.to_expr() != expression {
            return Err(MasterCountError::NotASymmetry(index));
        }
    }
    Ok(())
}

fn symmetry_relation_rank(
    basis: &GroebnerBasis,
    variables: &[Symbol],
    coordinates: &[Symbol],
    standard: &[Vec<u32>],
    generators: &[Vec<usize>],
) -> Result<usize, MasterCountError> {
    // In characteristic zero, averaging identifies invariants with coinvariants.
    // Present coinvariants by the differences m - g(m) for every basis monomial m.
    let indices = standard
        .iter()
        .enumerate()
        .map(|(i, m)| (m.as_slice(), i))
        .collect::<BTreeMap<_, _>>();
    let slots = coordinates
        .iter()
        .map(|x| variables.binary_search(x).expect("coordinate slot"))
        .collect::<Vec<_>>();
    let mut entries = Vec::new();
    let mut row = 0;
    for generator in generators {
        for monomial in standard {
            symrs_core::check_cancelled()?;
            let mut image = monomial.clone();
            for (&source, &target) in slots.iter().zip(generator.iter()) {
                image[slots[target]] = monomial[source];
            }
            if image == *monomial {
                continue;
            }
            let difference = Polynomial {
                variables: variables.to_vec(),
                terms: BTreeMap::from([
                    (
                        Monomial(monomial.clone().into_boxed_slice()),
                        BigRational::one(),
                    ),
                    (Monomial(image.into_boxed_slice()), -BigRational::one()),
                ]),
            };
            let normal = basis.normal_form(&difference)?;
            let aligned = normal
                .variables()
                .iter()
                .map(|x| {
                    variables
                        .binary_search(x)
                        .expect("normal form in its declared ring")
                })
                .collect::<Vec<_>>();
            for (monomial, coefficient) in normal.terms() {
                let mut exponents = vec![0; variables.len()];
                for (&slot, &exponent) in aligned.iter().zip(monomial) {
                    exponents[slot] = exponent;
                }
                let column = indices[exponents.as_slice()];
                entries.push((
                    row,
                    column,
                    RationalFunction::from_rational(coefficient.clone()),
                ));
            }
            row += 1;
        }
    }
    Ok(SparseRationalFunctionMatrix::from_triplets(row, standard.len(), entries)?.rank()?)
}

fn visit_sector_orbit(
    sector: u64,
    generators: &[Vec<usize>],
    edges: usize,
    visited: &mut HashSet<u64>,
    max_sectors: usize,
) -> Result<Vec<Vec<usize>>, MasterCountError> {
    // Schreier generators give the stabilizer without enumerating the full group.
    let active = (0..edges)
        .filter(|i| sector & (1 << i) != 0)
        .collect::<Vec<_>>();
    let mut inverses = BTreeMap::from([(sector, (0..edges).collect::<Vec<_>>())]);
    let mut orbit: Vec<Vec<usize>> = vec![(0..edges).collect::<Vec<_>>()];
    let mut stabilizer = BTreeSet::new();
    if visited.len() == max_sectors {
        return Err(MasterCountError::SectorBudget(max_sectors));
    }
    visited.insert(sector);
    let mut index = 0;
    while index < orbit.len() {
        for generator in generators {
            symrs_core::check_cancelled()?;
            let image = orbit[index]
                .iter()
                .map(|&i| generator[i])
                .collect::<Vec<_>>();
            let mask = active.iter().fold(0, |mask, &i| mask | (1 << image[i]));
            match inverses.entry(mask) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let mut inverse = vec![0; edges];
                    for (i, &j) in image.iter().enumerate() {
                        inverse[j] = i;
                    }
                    entry.insert(inverse);
                    orbit.push(image);
                    if visited.len() == max_sectors {
                        return Err(MasterCountError::SectorBudget(max_sectors));
                    }
                    visited.insert(mask);
                }
                std::collections::btree_map::Entry::Occupied(entry) => {
                    let inverse = entry.get();
                    let on_support = active
                        .iter()
                        .map(|&i| {
                            active
                                .binary_search(&inverse[image[i]])
                                .expect("stabilizer preserves support")
                        })
                        .collect::<Vec<_>>();
                    if !on_support.iter().copied().eq(0..on_support.len()) {
                        stabilizer.insert(on_support);
                    }
                }
            }
        }
        index += 1;
    }
    Ok(stabilizer.into_iter().collect())
}
