//! Family construction, metadata queries, and symmetry canonicalization.

use std::collections::{BTreeSet, HashMap};
use std::io;
use std::sync::{Arc, Mutex, OnceLock};

use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionField, RationalFunctionMatrix, Symbol,
};

use super::error::IntegralFamilyError;
use super::orbit::{self, SymmetryMap, SymmetryOrbit};
use super::propagator::{Denominator, Line, LineDefinition};
use super::{IntegralId, Propagator, ScalarProduct, fraction, integer};
use crate::ibp::encoding::{Reader, Writer, invalid};

/// Builder for an [`IntegralFamily`].
pub struct IntegralFamilyBuilder {
    dimension: Symbol,
    loop_count: usize,
    external_products: Vec<Vec<RationalFunction>>,
    base_propagators: Vec<Propagator>,
    base_scalar_products: Vec<ScalarProduct>,
    completion: Option<Vec<Propagator>>,
    extra_propagators: Vec<Propagator>,
    zero_sectors: BTreeSet<u64>,
    symmetries: Vec<SymmetryMap>,
}

impl IntegralFamilyBuilder {
    /// Starts a family with `loop_count` loops and an `external_products` Gram matrix.
    pub fn new(loop_count: usize, external_products: Vec<Vec<RationalFunction>>) -> Self {
        Self {
            dimension: Symbol::new("d"),
            loop_count,
            external_products,
            completion: None,
            base_propagators: Vec::new(),
            base_scalar_products: Vec::new(),
            extra_propagators: Vec::new(),
            zero_sectors: BTreeSet::new(),
            symmetries: Vec::new(),
        }
    }

    /// Overrides the symbolic dimension used for the trace of the metric.
    pub fn dimension(mut self, dimension: Symbol) -> Self {
        self.dimension = dimension;
        self
    }

    /// Adds one independent propagator to the base system.
    pub fn base_propagator(mut self, propagator: Propagator) -> Self {
        self.base_propagators.push(propagator);
        self
    }

    /// Adds one independent scalar-product line to the base system.
    pub fn base_scalar_product(mut self, scalar_product: ScalarProduct) -> Self {
        self.base_scalar_products.push(scalar_product);
        self
    }

    /// Completes the propagator basis with explicit auxiliary scalar-product numerators,
    /// filling any remaining independent loop scalar products automatically.
    pub fn complete_basis_with(mut self, numerators: Vec<Propagator>) -> Self {
        self.completion = Some(numerators);
        self
    }

    /// Adds a propagator that is expressible through the base system.
    pub fn propagator(mut self, propagator: Propagator) -> Self {
        self.extra_propagators.push(propagator);
        self
    }

    /// Declares a sector mask whose integrals vanish by scalelessness.
    pub fn zero_sector(mut self, sector: u64) -> Self {
        self.zero_sectors.insert(sector);
        self
    }

    /// Declares a line symmetry of the family.
    pub fn symmetry(mut self, permutation: Vec<usize>) -> Self {
        self.symmetries.push(SymmetryMap::new(permutation));
        self
    }

    /// Validates and assembles the family.
    pub fn build(self) -> Result<IntegralFamily, IntegralFamilyError> {
        symrs_core::check_cancelled()?;
        let external_count = self.external_products.len();
        if self
            .external_products
            .iter()
            .any(|row| row.len() != external_count)
        {
            return Err(IntegralFamilyError::ExternalProductShape {
                expected: external_count,
            });
        }
        for first in 0..external_count {
            for second in 0..first {
                if self.external_products[first][second] != self.external_products[second][first] {
                    return Err(IntegralFamilyError::ExternalProductNotSymmetric);
                }
            }
        }
        // Sector masks encode one bit per independent scalar product; the
        // family fingerprint stores each momentum count in a byte.
        if self.loop_count > u64::BITS as usize || external_count > u8::MAX as usize {
            return Err(IntegralFamilyError::TooManyLines);
        }
        let basis = self.loop_count * (self.loop_count + 1) / 2 + self.loop_count * external_count;
        if basis > u64::BITS as usize {
            return Err(IntegralFamilyError::TooManyLines);
        }
        let scalar_products = scalar_product_basis(self.loop_count, external_count);
        let mut lines = Vec::new();
        for propagator in &self.base_propagators {
            propagator.validate(self.loop_count, external_count)?;
            lines.push(propagator.line(self.loop_count, &self.external_products)?);
        }
        for &scalar_product in &self.base_scalar_products {
            validate_scalar_product(scalar_product, self.loop_count, external_count)?;
            lines.push(Line::from_scalar_product(
                scalar_product,
                self.loop_count,
                external_count,
            ));
        }
        if let Some(numerators) = &self.completion {
            for numerator in numerators {
                numerator.validate(self.loop_count, external_count)?;
                let mut line = numerator.line(self.loop_count, &self.external_products)?;
                line.scalar_product = true;
                lines.push(line);
            }
        }
        if (self.completion.is_none() && lines.len() != scalar_products.len())
            || lines.len() > scalar_products.len()
        {
            return Err(IntegralFamilyError::BaseLineCount {
                expected: scalar_products.len(),
                found: lines.len(),
            });
        }
        let mut matrix = lines
            .iter()
            .map(|line| {
                scalar_products
                    .iter()
                    .map(|&scalar_product| line.quadratic_coefficient(scalar_product))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        if self.completion.is_some() && lines.len() < scalar_products.len() {
            let mut basis =
                OnlineBasis::rank_only(RationalFunctionField, PivotDirection::Ascending);
            let mut missing: BTreeSet<_> = (0..scalar_products.len()).collect();
            for row in &matrix {
                let pivot = basis
                    .insert(row.iter().cloned().enumerate().collect())?
                    .ok_or(IntegralFamilyError::SingularBase)?;
                missing.remove(&pivot);
            }
            for index in missing {
                lines.push(Line::from_scalar_product(
                    scalar_products[index],
                    self.loop_count,
                    external_count,
                ));
                let mut row = vec![RationalFunction::zero(); scalar_products.len()];
                row[index] = RationalFunction::one();
                matrix.push(row);
            }
        }
        let inverse = RationalFunctionMatrix::from_rows(matrix)?.inverse()?;
        // Solve the affine shift while errors can still be returned, not on each lookup.
        let shifts = lines
            .iter()
            .map(|line| line.mass_squared.sub(&line.constant))
            .collect::<Result<_, _>>()?;
        let constants = inverse.mul(&RationalFunctionMatrix::new(lines.len(), 1, shifts)?)?;
        let scalar_expansions = inverse
            .iter_rows()
            .zip(constants.entries())
            .map(|(row, constant)| (row.to_vec(), constant.clone()))
            .collect();
        for propagator in &self.extra_propagators {
            propagator.validate(self.loop_count, external_count)?;
            lines.push(propagator.line(self.loop_count, &self.external_products)?);
        }
        if lines.len() > 64 {
            return Err(IntegralFamilyError::TooManyLines);
        }
        let mut symmetries = self.symmetries;
        symmetries.sort_unstable();
        symmetries.dedup();
        for symmetry in &symmetries {
            symmetry.validate(lines.len())?;
        }
        symmetries.retain(|map| map.permutation().iter().copied().ne(0..lines.len()));
        let mut zero_sectors = self.zero_sectors;
        if lines.len() < 64 {
            zero_sectors.retain(|&mask| mask >> lines.len() == 0);
        }
        let mut scaleless = scaleless_supports(&lines, &self.external_products)?;
        close_zero_sectors(&mut scaleless, &symmetries)?;
        close_zero_sectors(&mut zero_sectors, &symmetries)?;
        let orbit = SymmetryOrbit::new(lines.len(), &symmetries);
        Ok(IntegralFamily {
            dimension: self.dimension,
            loop_count: self.loop_count,
            external_count,
            lines,
            scalar_products,
            scalar_expansions,
            external_products: self.external_products,
            zero_sectors,
            scaleless,
            symmetries,
            orbit,
            fingerprint: OnceLock::new(),
            discovered_symmetries: OnceLock::new(),
            sector_alias_cache: Arc::default(),
            sector_aliases: Vec::new(),
        })
    }
}

fn scalar_product_basis(loop_count: usize, external_count: usize) -> Vec<ScalarProduct> {
    let mut products = Vec::new();
    for first in 0..loop_count {
        for second in first..loop_count {
            products.push(ScalarProduct::loop_loop(first, second));
        }
    }
    for loop_index in 0..loop_count {
        for external_index in 0..external_count {
            products.push(ScalarProduct::loop_external(loop_index, external_index));
        }
    }
    products
}

fn validate_scalar_product(
    scalar_product: ScalarProduct,
    loop_count: usize,
    external_count: usize,
) -> Result<(), IntegralFamilyError> {
    match scalar_product {
        ScalarProduct::LoopLoop { first, second } => {
            if first >= loop_count || second >= loop_count {
                return Err(IntegralFamilyError::ScalarProductIndex);
            }
        }
        ScalarProduct::LoopExternal {
            loop_index,
            external_index,
        } => {
            if loop_index >= loop_count || external_index >= external_count {
                return Err(IntegralFamilyError::ScalarProductIndex);
            }
        }
    }
    Ok(())
}

// A massless support is manifestly scaleless if it never touches both ends of a
// nonzero Gram entry. Store a cover by maximal masks, not every submask.
fn scaleless_supports(
    lines: &[Line],
    gram: &[Vec<RationalFunction>],
) -> Result<BTreeSet<u64>, symrs_core::Cancelled> {
    let mut massless = 0u64;
    let mut attached = vec![0u64; gram.len()];
    for (i, line) in lines.iter().enumerate() {
        if !line.mass_squared.is_zero() {
            continue;
        }
        massless |= 1 << i;
        for row in &line.external_matrix {
            for (mask, coefficient) in attached.iter_mut().zip(row) {
                if !coefficient.is_zero() {
                    *mask |= 1 << i;
                }
            }
        }
    }
    let mut supports = BTreeSet::new();
    if massless != 0 {
        supports.insert(massless);
    }
    for (i, row) in gram.iter().enumerate() {
        for (j, product) in row[..=i].iter().enumerate() {
            let (left, right) = (attached[i], attached[j]);
            if left == 0 || right == 0 || product.is_zero() {
                continue;
            }
            let mut candidates = BTreeSet::new();
            for mask in &supports {
                symrs_core::check_cancelled()?;
                for candidate in [mask & !left, mask & !right] {
                    if candidate != 0 {
                        candidates.insert(candidate);
                    }
                }
            }
            supports.clear();
            for mask in candidates.into_iter().rev() {
                symrs_core::check_cancelled()?;
                if !supports.iter().any(|&parent| mask & parent == mask) {
                    supports.insert(mask);
                }
            }
        }
    }
    Ok(supports)
}

fn close_zero_sectors(
    zero: &mut BTreeSet<u64>,
    symmetries: &[SymmetryMap],
) -> Result<(), symrs_core::Cancelled> {
    if symmetries.is_empty() {
        return Ok(());
    }
    let mut pending = zero.iter().copied().collect::<Vec<_>>();
    while let Some(sector) = pending.pop() {
        symrs_core::check_cancelled()?;
        for symmetry in symmetries {
            let image = symmetry
                .permutation()
                .iter()
                .enumerate()
                .fold(0, |mask, (line, &source)| {
                    mask | (((sector >> source) & 1) << line)
                });
            if zero.insert(image) {
                pending.push(image);
            }
        }
    }
    Ok(())
}

/// Corresponding zero-based propagator indices, from source to representative.
pub type SectorAlias = (Vec<usize>, Vec<usize>);

/// Signed minors through degree L and square-free F coefficients at L+1.
/// Their values depend only on the support, not on the enclosing sector.
#[derive(Debug, Default)]
pub(super) struct SectorAliasCache {
    pub(super) coefficients: Mutex<HashMap<u64, RationalFunction>>,
}

/// A loop-integral family with inverted scalar products.
#[derive(Clone, Debug)]
pub struct IntegralFamily {
    pub(super) dimension: Symbol,
    pub(super) loop_count: usize,
    pub(super) external_count: usize,
    pub(super) lines: Vec<Line>,
    pub(super) scalar_products: Vec<ScalarProduct>,
    discovered_symmetries: OnceLock<Arc<[SymmetryMap]>>,
    pub(super) sector_alias_cache: Arc<SectorAliasCache>,
    pub(super) sector_aliases: Vec<SectorAlias>,
    orbit: SymmetryOrbit,
    scalar_expansions: Vec<(Vec<RationalFunction>, RationalFunction)>,
    fingerprint: OnceLock<Arc<[u8]>>,
    pub(super) external_products: Vec<Vec<RationalFunction>>,
    pub(super) zero_sectors: BTreeSet<u64>,
    scaleless: BTreeSet<u64>,
    pub(super) symmetries: Vec<SymmetryMap>,
}

impl IntegralFamily {
    /// Starts a builder for a family with the given loop count and Gram matrix.
    pub fn builder(
        loop_count: usize,
        external_products: Vec<Vec<RationalFunction>>,
    ) -> IntegralFamilyBuilder {
        IntegralFamilyBuilder::new(loop_count, external_products)
    }

    /// Number of loop momenta.
    pub fn loop_count(&self) -> usize {
        self.loop_count
    }

    /// Number of external momenta.
    pub fn external_count(&self) -> usize {
        self.external_count
    }

    /// Total number of denominator lines, including scalar-product lines.
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Returns exact line definitions in the family’s denominator-index order.
    pub fn denominators(&self) -> impl ExactSizeIterator<Item = Denominator<'_>> {
        self.lines.iter().map(|line| match &line.definition {
            LineDefinition::Square { loops, externals } => Denominator::Quadratic {
                loops,
                externals,
                mass_squared: &line.mass_squared,
            },
            LineDefinition::ScalarProduct(product) => Denominator::ScalarProduct(*product),
        })
    }

    /// Number of lines used to invert the scalar products.
    pub fn base_line_count(&self) -> usize {
        self.scalar_products.len()
    }

    /// Symbolic dimension.
    pub fn dimension(&self) -> Symbol {
        self.dimension.clone()
    }

    /// Whether a line is an irreducible scalar product rather than a propagator.
    pub fn is_scalar_product_line(&self, line: usize) -> bool {
        self.lines[line].scalar_product
    }

    /// Generators of the line symmetries enabled on this family.
    pub fn symmetries(&self) -> &[SymmetryMap] {
        &self.symmetries
    }

    /// Discovers generators of exact affine loop-routing symmetries.
    ///
    /// External momenta are fixed and the loop transformation has determinant
    /// `±1`. Every slot polynomial, including numerator slots, must match
    /// exactly under the change of variables, without changing its line kind.
    /// The search is complete in this class when loop-dependent squared
    /// momentum slots span the loop space (as for ordinary graph routings).
    /// Without such a basis it reports only permutations of identical slots.
    /// Manually declared maps are not included.
    pub fn try_discover_symmetries(&self) -> Result<&[SymmetryMap], IntegralFamilyError> {
        symrs_core::check_cancelled()?;
        if let Some(maps) = self.discovered_symmetries.get() {
            return Ok(maps);
        }
        let maps = super::routing::discover(
            &self.lines,
            self.loop_count,
            &self.external_products,
            &self.scalar_products,
        )?;
        Ok(self.discovered_symmetries.get_or_init(|| maps.into()))
    }

    /// Enables the discovered generators alongside all manually declared maps.
    pub fn try_with_discovered_symmetries(&self) -> Result<Self, IntegralFamilyError> {
        let discovered = self.try_discover_symmetries()?;
        let mut family = self.clone();
        family.symmetries.extend_from_slice(discovered);
        family.symmetries.sort_unstable();
        family.symmetries.dedup();
        if family.symmetries != self.symmetries {
            close_zero_sectors(&mut family.zero_sectors, &family.symmetries)?;
            close_zero_sectors(&mut family.scaleless, &family.symmetries)?;
            family.orbit = SymmetryOrbit::new(family.line_count(), &family.symmetries);
            family.fingerprint = OnceLock::new();
        }
        Ok(family)
    }

    /// Creates and validates an index tuple for this family.
    pub fn integral(&self, powers: &[i32]) -> Result<IntegralId, IntegralFamilyError> {
        if powers.len() != self.lines.len() {
            return Err(IntegralFamilyError::LineIndex {
                line: powers.len(),
                line_count: self.lines.len(),
            });
        }
        Ok(IntegralId::new(powers.to_vec()))
    }

    /// Whether a sector vanishes identically in dimensional regularization.
    pub fn is_zero_sector(&self, integral: &IntegralId) -> bool {
        self.is_zero_sector_mask(integral.sector())
    }

    /// Only exchanges preserving the current power ranges allow prefix pruning.
    pub(in crate::ibp) fn seed_orbit(&self, ranges: &[(i32, i32)]) -> Option<orbit::SeedOrbit<'_>> {
        (!self.symmetries.is_empty()).then(|| self.orbit.seed_order(ranges, &self.symmetries))
    }

    /// Canonicalizes an index tuple under the group generated by the declared symmetries.
    pub fn canonical(&self, integral: &IntegralId) -> IntegralId {
        if self.symmetries.is_empty() || integral.len() != self.line_count() {
            return integral.clone();
        }
        self.orbit.minimum(
            &self.symmetries,
            integral.powers(),
            |left, right| (!left.is_positive(), left).cmp(&(!right.is_positive(), right)),
            |powers| IntegralId::new(powers.to_vec()),
        )
    }

    /// Expands a scalar product into the base denominators:
    /// `x_alpha = sum_m coefficients[m] * D_m + constant`.
    pub fn scalar_product_expansion(
        &self,
        scalar_product: ScalarProduct,
    ) -> (Vec<RationalFunction>, RationalFunction) {
        let index = self
            .scalar_products
            .iter()
            .position(|&candidate| candidate == scalar_product)
            .expect("the family contains every advertised scalar product");
        self.scalar_expansions[index].clone()
    }

    /// Expands a line as an affine function of the independent base lines.
    pub(in crate::ibp) fn line_expansion(
        &self,
        line_index: usize,
    ) -> Result<(Vec<RationalFunction>, RationalFunction), RationalFunctionError> {
        let line = &self.lines[line_index];
        let mut coefficients = vec![RationalFunction::zero(); self.base_line_count()];
        if line_index < self.base_line_count() {
            coefficients[line_index] = RationalFunction::one();
            return Ok((coefficients, RationalFunction::zero()));
        }
        let mut constant = line.constant.sub(&line.mass_squared)?;
        for (&scalar_product, (row, shift)) in
            self.scalar_products.iter().zip(&self.scalar_expansions)
        {
            let factor = line.quadratic_coefficient(scalar_product)?;
            if factor.is_zero() {
                continue;
            }
            for (coefficient, inverse_entry) in coefficients.iter_mut().zip(row) {
                *coefficient = coefficient.add(&factor.mul(inverse_entry)?)?;
            }
            constant = constant.add(&factor.mul(shift)?)?;
        }
        Ok((coefficients, constant))
    }

    /// Dot product of two external momenta.
    pub fn external_product(&self, first: usize, second: usize) -> &RationalFunction {
        &self.external_products[first][second]
    }

    pub(in crate::ibp) fn fingerprint(&self) -> &Arc<[u8]> {
        self.fingerprint
            .get_or_init(|| self.encode_fingerprint().into())
    }

    pub(in crate::ibp) fn fingerprint_line_count(bytes: &[u8]) -> io::Result<usize> {
        let (_, _, lines) = fingerprint_dimensions(&mut Reader::new(bytes))?;
        Ok(lines)
    }

    pub(in crate::ibp) fn validate_fingerprint(bytes: &[u8]) -> io::Result<usize> {
        let mut reader = Reader::new(bytes);
        let (loops, externals, lines) = fingerprint_dimensions(&mut reader)?;
        reader.symbol()?;
        for _ in 0..lines {
            if reader.u8()? > 1 {
                return Err(invalid("invalid family fingerprint line kind"));
            }
            for _ in 0..(loops * (loops + externals) + 2) {
                reader.rational()?;
            }
        }
        for _ in 0..(externals * externals) {
            reader.rational()?;
        }
        let mut previous = None;
        for _ in 0..reader.count(8)? {
            let sector = reader.u64()?;
            if (lines < 64 && sector >> lines != 0) || previous.is_some_and(|mask| mask >= sector) {
                return Err(invalid(
                    "invalid or unordered family fingerprint zero sectors",
                ));
            }
            previous = Some(sector);
        }
        let mut previous = None;
        for _ in 0..reader.count(lines.max(1))? {
            let symmetry = reader.take(lines)?;
            let mut seen = 0_u64;
            for &line in symmetry {
                if usize::from(line) >= lines || seen & (1 << line) != 0 {
                    return Err(invalid("invalid family fingerprint symmetry"));
                }
                seen |= 1 << line;
            }
            if previous.is_some_and(|prior| prior >= symmetry) {
                return Err(invalid("unordered family fingerprint symmetries"));
            }
            previous = Some(symmetry);
        }
        if reader.remaining() != 0 {
            return Err(invalid("trailing bytes in family fingerprint"));
        }
        Ok(lines)
    }

    pub(in crate::ibp) fn matching_symmetry_image(
        &self,
        integral: &IntegralId,
        matches: impl Fn(&IntegralId) -> bool,
    ) -> Option<IntegralId> {
        if integral.len() != self.line_count() {
            return None;
        }
        if matches(integral) && self.symmetries.is_empty() {
            return Some(integral.clone());
        }
        let (unmatched, best) = orbit::minimum(
            self.symmetries.iter(),
            integral.powers(),
            |_| {},
            |powers| {
                let image = IntegralId::new(powers.to_vec());
                (!matches(&image), image)
            },
        );
        (!unmatched).then_some(best)
    }

    pub(in crate::ibp) fn formal_symmetry_min<T: Clone + Ord>(&self, powers: &[T]) -> Vec<T> {
        if self.symmetries.is_empty() {
            return powers.to_vec();
        }
        self.orbit
            .minimum(&self.symmetries, powers, T::cmp, <[T]>::to_vec)
    }

    // The automatic masks can overlap, so subtracting their full sublattices
    // gives a conservative lower bound without enumerating their union.
    pub(in crate::ibp) fn live_support_lower_bound(&self, support: u64) -> u128 {
        let total = 1u128 << support.count_ones();
        self.scaleless.iter().fold(
            total.saturating_sub(self.zero_sectors.len() as u128),
            |count, &mask| count.saturating_sub((1u128 << (support & mask).count_ones()) - 1),
        )
    }

    pub(in crate::ibp) fn is_zero_sector_mask(&self, sector: u64) -> bool {
        self.zero_sectors.contains(&sector) || self.is_scaleless_support(sector)
    }

    pub(in crate::ibp) fn is_scaleless_support(&self, sector: u64) -> bool {
        sector != 0 && self.scaleless.iter().any(|&mask| sector & mask == sector)
    }

    fn encode_fingerprint(&self) -> Vec<u8> {
        let mut writer = Writer::new();
        writer.u8(u8::try_from(self.loop_count).expect("validated loop count"));
        writer.u8(u8::try_from(self.external_count).expect("validated external count"));
        writer.u8(u8::try_from(self.lines.len()).expect("validated line count"));
        writer.symbol(&self.dimension);
        for line in &self.lines {
            writer.u8(u8::from(line.scalar_product));
            for value in line
                .loop_matrix
                .iter()
                .chain(&line.external_matrix)
                .flatten()
            {
                writer.rational(value);
            }
            writer.rational(&line.mass_squared);
            writer.rational(&line.constant);
        }
        for value in self.external_products.iter().flatten() {
            writer.rational(value);
        }
        writer.u32(u32::try_from(self.zero_sectors.len()).expect("zero sector count fits u32"));
        for &sector in &self.zero_sectors {
            writer.u64(sector);
        }
        writer.u32(u32::try_from(self.symmetries.len()).expect("symmetry count fits u32"));
        for symmetry in &self.symmetries {
            for &line in symmetry.permutation() {
                writer.u8(u8::try_from(line).expect("validated line index"));
            }
        }
        writer.finish()
    }
}

fn fingerprint_dimensions(reader: &mut Reader<'_>) -> io::Result<(usize, usize, usize)> {
    let loops = usize::from(reader.u8()?);
    let externals = usize::from(reader.u8()?);
    let lines = usize::from(reader.u8()?);
    let basis = loops * (loops + 1) / 2 + loops * externals;
    if lines > u64::BITS as usize || lines < basis {
        return Err(invalid("invalid family fingerprint dimensions"));
    }
    Ok((loops, externals, lines))
}

impl IntegralFamily {
    /// One-loop massive tadpole with `D = l^2 - m^2`.
    pub fn massive_tadpole(mass_squared: RationalFunction) -> Result<Self, IntegralFamilyError> {
        Self::builder(1, Vec::new())
            .base_propagator(Propagator::new(vec![integer(1)], Vec::new(), mass_squared))
            .build()
    }

    /// One-loop massless tadpole with `D = l^2`.
    pub fn massless_tadpole() -> Result<Self, IntegralFamilyError> {
        Self::builder(1, Vec::new())
            .base_propagator(Propagator::massless(vec![integer(1)], Vec::new()))
            .build()
    }

    /// One-loop massless bubble: `D1 = l^2`, `D2 = (l+p)^2`, `p^2 = s`.
    pub fn massless_bubble(
        external_invariant: RationalFunction,
    ) -> Result<Self, IntegralFamilyError> {
        Self::builder(1, vec![vec![external_invariant]])
            .base_propagator(Propagator::massless(vec![integer(1)], vec![integer(0)]))
            .base_propagator(Propagator::massless(vec![integer(1)], vec![integer(1)]))
            .zero_sector(0b01)
            .zero_sector(0b10)
            .build()
    }

    /// One-loop equal-mass bubble: `D1 = l^2 - m^2`, `D2 = (l+p)^2 - m^2`.
    pub fn equal_mass_bubble(
        mass_squared: RationalFunction,
        external_invariant: RationalFunction,
    ) -> Result<Self, IntegralFamilyError> {
        Self::builder(1, vec![vec![external_invariant]])
            .base_propagator(Propagator::new(
                vec![integer(1)],
                vec![integer(0)],
                mass_squared.clone(),
            ))
            .base_propagator(Propagator::new(
                vec![integer(1)],
                vec![integer(1)],
                mass_squared,
            ))
            .symmetry(vec![1, 0])
            .build()
    }

    /// One-loop massless triangle with `p1^2 = p2^2 = 0` and `(p1+p2)^2 = s`.
    pub fn massless_triangle(
        external_invariant: RationalFunction,
    ) -> Result<Self, IntegralFamilyError> {
        let half = fraction(1, 2).mul(&external_invariant)?;
        Self::builder(
            1,
            vec![
                vec![RationalFunction::zero(), half.clone()],
                vec![half, RationalFunction::zero()],
            ],
        )
        .base_propagator(Propagator::massless(
            vec![integer(1)],
            vec![integer(0), integer(0)],
        ))
        .base_propagator(Propagator::massless(
            vec![integer(1)],
            vec![integer(1), integer(0)],
        ))
        .base_propagator(Propagator::massless(
            vec![integer(1)],
            vec![integer(1), integer(1)],
        ))
        .zero_sector(0b001)
        .zero_sector(0b010)
        .zero_sector(0b100)
        .zero_sector(0b110)
        .build()
    }

    /// Two-loop massless sunrise: `D1 = l1^2`, `D2 = l2^2`,
    /// `D3 = (l1+l2+p)^2`, with `l1.l2` and `l1.p` as the two scalar products.
    pub fn massless_sunrise(
        external_invariant: RationalFunction,
    ) -> Result<Self, IntegralFamilyError> {
        let mut builder = Self::builder(2, vec![vec![external_invariant]])
            .base_propagator(Propagator::massless(
                vec![integer(1), integer(0)],
                vec![integer(0)],
            ))
            .base_propagator(Propagator::massless(
                vec![integer(0), integer(1)],
                vec![integer(0)],
            ))
            .base_propagator(Propagator::massless(
                vec![integer(1), integer(1)],
                vec![integer(1)],
            ))
            .base_scalar_product(ScalarProduct::loop_loop(0, 1))
            .base_scalar_product(ScalarProduct::loop_external(0, 0));
        for sector in 0b001..0b111 {
            builder = builder.zero_sector(sector);
        }
        builder.build()
    }

    /// One-loop massless box with `D1 = l^2`, `D2 = (l+p1)^2`,
    /// `D3 = (l+p1+p2)^2`, and `D4 = (l-p4)^2`, in that order.
    ///
    /// The external momenta are massless and satisfy
    /// `p1 + p2 + p3 + p4 = 0`, with `s = (p1+p2)^2` and
    /// `t = (p2+p3)^2`.  The fourth momentum is eliminated through
    /// `p4 = -(p1+p2+p3)`, so the three independent external momenta
    /// `p1, p2, p3` invert the four quadratic propagators without an
    /// irreducible scalar-product line.  The `s`-channel and
    /// `t`-channel bubbles are distinct masters: no line symmetry
    /// identifies them.
    pub fn massless_box(
        external_s: RationalFunction,
        external_t: RationalFunction,
    ) -> Result<Self, IntegralFamilyError> {
        let half_s = fraction(1, 2).mul(&external_s)?;
        let half_t = fraction(1, 2).mul(&external_t)?;
        let half_u = half_s.add(&half_t)?.neg();
        let mut builder = Self::builder(
            1,
            vec![
                vec![RationalFunction::zero(), half_s.clone(), half_u.clone()],
                vec![half_s, RationalFunction::zero(), half_t.clone()],
                vec![half_u, half_t, RationalFunction::zero()],
            ],
        )
        .base_propagator(Propagator::massless(
            vec![integer(1)],
            vec![integer(0), integer(0), integer(0)],
        ))
        .base_propagator(Propagator::massless(
            vec![integer(1)],
            vec![integer(1), integer(0), integer(0)],
        ))
        .base_propagator(Propagator::massless(
            vec![integer(1)],
            vec![integer(1), integer(1), integer(0)],
        ))
        .base_propagator(Propagator::massless(
            vec![integer(1)],
            vec![integer(1), integer(1), integer(1)],
        ));
        // Only opposite propagator pairs carry a nonzero invariant.
        for sector in [
            0b0000, 0b0001, 0b0010, 0b0011, 0b0100, 0b0110, 0b1000, 0b1001, 0b1100,
        ] {
            builder = builder.zero_sector(sector);
        }
        builder.build()
    }

    /// Two-loop massive kite with one external momentum `p`, `p^2 = s`.
    ///
    /// The denominators are `D1 = l1^2 - m^2`, `D2 = l2^2`,
    /// `D3 = (l1-p)^2`, `D4 = (l2-p)^2 - m^2`, and
    /// `D5 = (l1-l2)^2`, in that order.
    pub fn massive_kite(
        external_invariant: RationalFunction,
        mass_squared: RationalFunction,
    ) -> Result<Self, IntegralFamilyError> {
        let mut builder = Self::builder(2, vec![vec![external_invariant]])
            .base_propagator(Propagator::new(
                vec![integer(1), integer(0)],
                vec![integer(0)],
                mass_squared.clone(),
            ))
            .base_propagator(Propagator::massless(
                vec![integer(0), integer(1)],
                vec![integer(0)],
            ))
            .base_propagator(Propagator::massless(
                vec![integer(1), integer(0)],
                vec![integer(-1)],
            ))
            .base_propagator(Propagator::new(
                vec![integer(0), integer(1)],
                vec![integer(-1)],
                mass_squared,
            ))
            .base_propagator(Propagator::massless(
                vec![integer(1), integer(-1)],
                vec![integer(0)],
            ));
        // Without D5 the loops factorize; each needs its massive line.
        for sector in 0..0b10000 {
            if sector & 0b01001 != 0b01001 {
                builder = builder.zero_sector(sector);
            }
        }
        // With D5 and no outer line on one loop, that loop is a shifted
        // massless tadpole.
        for sector in [
            0b10000, 0b10001, 0b10010, 0b10100, 0b10101, 0b11000, 0b11010,
        ] {
            builder = builder.zero_sector(sector);
        }
        builder.build()
    }
}
