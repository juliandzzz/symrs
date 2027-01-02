//! Exact symbolic IBP identity generation.

use std::collections::BTreeMap;

use symrs_algebra::{RationalFunction, RationalFunctionError};

use super::ReductionError;
use super::family::{IntegralFamily, IntegralId, Momentum, integer};

pub use symbolic::{SymbolicIbpRule, SymbolicIbpTemplate, SymbolicIndexPattern};

/// A sparse linear combination of integrals.
pub type IbpRelation = BTreeMap<IntegralId, RationalFunction>;

/// Generates the IBP identities for a family.
pub struct IbpGenerator<'a> {
    family: &'a IntegralFamily,
    operators: Vec<Vec<OperatorTerm>>,
}

impl<'a> IbpGenerator<'a> {
    /// Creates a generator for one family, contracting each IBP operator once.
    ///
    /// # Errors
    /// Returns an error if contraction is cancelled or its coefficients overflow.
    pub fn new(family: &'a IntegralFamily) -> Result<Self, ReductionError> {
        symrs_core::check_cancelled()?;
        let momenta = (0..family.loop_count())
            .map(Momentum::Loop)
            .chain((0..family.external_count()).map(Momentum::External))
            .collect::<Vec<_>>();
        let operators = (0..family.loop_count())
            .flat_map(|loop_index| {
                momenta
                    .iter()
                    .map(move |&momentum| operator(family, loop_index, momentum))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { family, operators })
    }

    /// Returns the `L * (L + E)` identities that follow from
    /// `∂/∂l_i^μ [v^μ ∏_k D_k^(-a_k)]` for one seed.
    ///
    /// Returns an error for wrong arity, overflowing shifts or invalid coefficients.
    pub fn identities(&self, seed: &IntegralId) -> Result<Vec<IbpRelation>, ReductionError> {
        symrs_core::check_cancelled()?;
        if seed.len() != self.family.line_count() {
            return Err(ReductionError::MissingTarget(seed.clone()));
        }
        let powers: Vec<_> = seed
            .powers()
            .iter()
            .map(|&power| integer(i64::from(power)))
            .collect();
        self.operators
            .iter()
            .map(|operator| {
                let mut relation = IbpRelation::new();
                for term in operator {
                    let value = term.evaluate(&powers)?;
                    if !value.is_zero() {
                        let integral = shift_index(seed, &term.shift)?;
                        add_canonical(self.family, &mut relation, integral, value)?;
                    }
                }
                Ok(relation)
            })
            .collect()
    }
}

struct OperatorTerm {
    shift: Vec<i32>,
    coefficient: RationalFunction,
    power: Option<usize>,
}

impl OperatorTerm {
    fn evaluate(
        &self,
        powers: &[RationalFunction],
    ) -> Result<RationalFunction, RationalFunctionError> {
        match self.power {
            Some(power) if powers[power].is_zero() => Ok(RationalFunction::zero()),
            Some(power) => powers[power].mul(&self.coefficient),
            None => Ok(self.coefficient.clone()),
        }
    }
}

fn operator(
    family: &IntegralFamily,
    loop_index: usize,
    momentum: Momentum,
) -> Result<Vec<OperatorTerm>, RationalFunctionError> {
    let mut terms = Vec::new();
    let count = family.line_count();
    if momentum == Momentum::Loop(loop_index) {
        terms.push(OperatorTerm {
            shift: vec![0; count],
            coefficient: RationalFunction::variable(family.dimension()),
            power: None,
        });
    }
    for line in 0..count {
        let contraction = family.contraction(line, loop_index, momentum)?;
        for (base, coefficient) in contraction.coefficients.into_iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let mut shift = vec![0; count];
            shift[line] += 1;
            shift[base] -= 1;
            terms.push(OperatorTerm {
                shift,
                coefficient: coefficient.neg(),
                power: Some(line),
            });
        }
        if !contraction.constant.is_zero() {
            let mut shift = vec![0; count];
            shift[line] = 1;
            terms.push(OperatorTerm {
                shift,
                coefficient: contraction.constant.neg(),
                power: Some(line),
            });
        }
    }
    Ok(terms)
}

fn shift_index(seed: &IntegralId, shift: &[i32]) -> Result<IntegralId, ReductionError> {
    seed.powers()
        .iter()
        .zip(shift)
        .map(|(&power, &delta)| {
            power
                .checked_add(delta)
                .ok_or(ReductionError::IndexOverflow)
        })
        .collect::<Result<Vec<_>, _>>()
        .map(IntegralId::new)
}

fn add_canonical(
    family: &IntegralFamily,
    relation: &mut IbpRelation,
    integral: IntegralId,
    coefficient: RationalFunction,
) -> Result<(), RationalFunctionError> {
    if !coefficient.is_zero() && !family.is_zero_sector(&integral) {
        add_coefficient(relation, family.canonical(&integral), coefficient)?;
    }
    Ok(())
}

pub(super) fn add_coefficient<K: Ord>(
    row: &mut BTreeMap<K, RationalFunction>,
    key: K,
    coefficient: RationalFunction,
) -> Result<(), RationalFunctionError> {
    use std::collections::btree_map::Entry;

    if coefficient.is_zero() {
        return Ok(());
    }
    match row.entry(key) {
        Entry::Vacant(entry) => {
            entry.insert(coefficient);
        }
        Entry::Occupied(mut entry) => {
            let sum = entry.get().add(&coefficient)?;
            if sum.is_zero() {
                entry.remove();
            } else {
                entry.insert(sum);
            }
        }
    }
    Ok(())
}

/// Exact IBPs over index variables and sector-local recurrence extraction.
mod symbolic {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::io;
    use std::ops::RangeInclusive;
    use std::sync::Arc;

    use symrs_algebra::{RationalFunction, RationalFunctionError, Symbol};

    use super::{IbpGenerator, IbpRelation, add_canonical, add_coefficient, shift_index};
    use crate::ibp::ReductionError;
    use crate::ibp::encoding::{Reader, Writer, invalid};
    use crate::ibp::family::{IntegralFamily, IntegralId, integer};

    /// An IBP identity `sum_delta coefficient(a) * I(a + delta) = 0`.
    ///
    /// Terms are not canonicalized until the powers are known: a shift may change
    /// the sector or coincide with another term under a line symmetry.
    #[derive(Clone, Debug)]
    pub struct SymbolicIbpTemplate {
        family: Arc<IntegralFamily>,
        symbols: Arc<[Symbol]>,
        terms: BTreeMap<Vec<i32>, RationalFunction>,
    }

    /// A rectangular domain of concrete target indices for a recurrence.
    ///
    /// A singleton range fixes a power during extraction. Wider ranges leave
    /// it symbolic. For a usual dotted line use `2..=i32::MAX`, and for a
    /// numerator insertion use `i32::MIN..=-1` on the selected line.
    #[derive(Clone, Debug, Eq, PartialEq)]
    pub struct SymbolicIndexPattern {
        ranges: Box<[RangeInclusive<i32>]>,
    }

    /// A reusable, family-bound recurrence extracted from exact IBP identities.
    ///
    /// The solved combination must have a nonzero pivot and strictly simpler
    /// right-hand sides after specialization and symmetry canonicalization.
    #[derive(Clone, Debug)]
    pub struct SymbolicIbpRule {
        family: Arc<[u8]>,
        pattern: SymbolicIndexPattern,
        symbols: Arc<[Symbol]>,
        relation: FormalRelation,
    }

    impl IbpGenerator<'_> {
        /// Generates the symbolic-index analogues of [`Self::identities`], in the same order.
        /// All templates share an owned family and remain usable after the generator is dropped.
        ///
        /// # Errors
        /// Returns an error for cancellation or unrepresentable symbolic coefficients.
        pub fn symbolic_templates(&self) -> Result<Vec<SymbolicIbpTemplate>, ReductionError> {
            symrs_core::check_cancelled()?;
            let family = Arc::new(self.family.clone());
            let symbols = self.fresh_index_symbols();
            let powers: Vec<_> = symbols
                .iter()
                .cloned()
                .map(RationalFunction::variable)
                .collect();
            self.operators
                .iter()
                .map(|operator| {
                    let mut terms = BTreeMap::new();
                    for term in operator {
                        add_coefficient(&mut terms, term.shift.clone(), term.evaluate(&powers)?)?;
                    }
                    Ok(SymbolicIbpTemplate {
                        family: Arc::clone(&family),
                        symbols: Arc::clone(&symbols),
                        terms,
                    })
                })
                .collect()
        }

        /// Solves for `I(a)` using the IBP operators at the seeds `a + offset`.
        ///
        /// Tries to eliminate every term no simpler than the target at a
        /// representative index in the pattern. Returns `None` if the stencil
        /// cannot produce such a row. A returned rule checks strict descent
        /// again at each concrete application; the representative is not a proof
        /// of an ordering throughout the domain.
        pub fn recurrence(
            &self,
            pattern: &SymbolicIndexPattern,
            seed_offsets: &[Vec<i32>],
        ) -> Result<Option<SymbolicIbpRule>, ReductionError> {
            symrs_core::check_cancelled()?;
            let count = self.family.line_count();
            if pattern.ranges.len() != count
                || seed_offsets.iter().any(|offset| offset.len() != count)
            {
                return Err(ReductionError::IndexPattern);
            }
            let Some(fixed_sample) = pattern.sample() else {
                return Ok(None);
            };
            let sample = self.family.canonical(&fixed_sample);
            if self.family.is_zero_sector(&sample) {
                return Ok(None);
            }

            let symbols = self.fresh_index_symbols();
            let base = pattern.affine_index();
            let target = base.canonical(self.family);
            let offsets: BTreeSet<_> = seed_offsets.iter().collect();
            let mut rows = Vec::new();
            let mut blockers = BTreeSet::new();
            for offset in offsets {
                symrs_core::check_cancelled()?;
                let seed = base.shifted(offset)?;
                let powers: Vec<_> = seed
                    .0
                    .iter()
                    .map(|power| power.formula(&symbols))
                    .collect::<Result<_, _>>()?;
                if seed.is_zero(self.family, pattern) {
                    continue;
                }
                for operator in &self.operators {
                    symrs_core::check_cancelled()?;
                    let mut row = BTreeMap::new();
                    for term in operator {
                        let value = term.evaluate(&powers)?;
                        if value.is_zero() {
                            continue;
                        }
                        let index = seed.shifted(&term.shift)?.canonical(self.family);
                        if !index.is_zero(self.family, pattern) {
                            add_coefficient(&mut row, index, value)?;
                        }
                    }
                    for index in row.keys().filter(|&index| *index != target) {
                        let concrete = self.family.canonical(&index.at(&fixed_sample)?);
                        if concrete >= sample {
                            blockers.insert((concrete, index.clone()));
                        }
                    }
                    if !row.is_empty() {
                        rows.push(row);
                    }
                }
            }
            let relation = isolate_target(
                rows,
                blockers.into_iter().rev().map(|(_, index)| index),
                &target,
            )?;
            Ok(relation.map(|relation| SymbolicIbpRule {
                family: Arc::clone(self.family.fingerprint()),
                pattern: pattern.clone(),
                symbols,
                relation,
            }))
        }

        fn fresh_index_symbols(&self) -> Arc<[Symbol]> {
            let mut used: BTreeSet<_> = self
                .operators
                .iter()
                .flatten()
                .flat_map(|term| {
                    term.coefficient
                        .numerator()
                        .variables()
                        .iter()
                        .chain(term.coefficient.denominator().variables())
                })
                .cloned()
                .collect();
            (1..=self.family.line_count())
                .map(|line| {
                    let mut name = format!("a_{line}");
                    loop {
                        let symbol = Symbol::new(&name);
                        if used.insert(symbol.clone()) {
                            break symbol;
                        }
                        name.push('_');
                    }
                })
                .collect()
        }
    }

    impl SymbolicIbpTemplate {
        /// The family shared by templates generated from the same operators.
        pub fn family(&self) -> &IntegralFamily {
            &self.family
        }

        /// Index variables in the same order as the family's lines.
        pub fn index_symbols(&self) -> &[Symbol] {
            &self.symbols
        }

        /// Exact coefficients, keyed by their integer shifts from the seed.
        pub fn terms(&self) -> &BTreeMap<Vec<i32>, RationalFunction> {
            &self.terms
        }

        /// Substitutes the seed powers, merges symmetry images and drops scaleless sectors.
        pub fn specialize(&self, seed: &IntegralId) -> Result<IbpRelation, ReductionError> {
            if seed.len() != self.symbols.len() {
                return Err(ReductionError::MissingTarget(seed.clone()));
            }
            let replacements = index_values(&self.symbols, seed);
            let mut relation = IbpRelation::new();
            for (shift, value) in &self.terms {
                let value = value.substitute(&replacements)?;
                if !value.is_zero() {
                    add_canonical(
                        &self.family,
                        &mut relation,
                        shift_index(seed, shift)?,
                        value,
                    )?;
                }
            }
            Ok(relation)
        }
    }

    impl SymbolicIndexPattern {
        /// Creates the inclusive power ranges, in family line order.
        pub fn new(ranges: Vec<RangeInclusive<i32>>) -> Self {
            Self {
                ranges: ranges.into_boxed_slice(),
            }
        }

        /// Creates the target domain for a one-line family.
        pub fn univariate(range: RangeInclusive<i32>) -> Self {
            Self {
                ranges: Box::new([range]),
            }
        }

        /// Inclusive ranges in line order.
        pub fn ranges(&self) -> &[RangeInclusive<i32>] {
            &self.ranges
        }

        /// Whether the target is inside every range.
        pub fn matches(&self, target: &IntegralId) -> bool {
            target.len() == self.ranges.len()
                && self
                    .ranges
                    .iter()
                    .zip(target.powers())
                    .all(|(range, power)| range.contains(power))
        }

        fn sample(&self) -> Option<IntegralId> {
            self.ranges
                .iter()
                .map(|range| (!range.is_empty()).then(|| 0_i32.clamp(*range.start(), *range.end())))
                .collect::<Option<Vec<_>>>()
                .map(IntegralId::new)
        }

        fn affine_index(&self) -> AffineIndex {
            AffineIndex(
                self.ranges
                    .iter()
                    .enumerate()
                    .map(|(index, range)| {
                        if range.start() == range.end() {
                            AffinePower {
                                index: None,
                                offset: *range.start(),
                            }
                        } else {
                            AffinePower {
                                index: Some(index),
                                offset: 0,
                            }
                        }
                    })
                    .collect(),
            )
        }
    }

    impl SymbolicIbpRule {
        /// Target domain of this recurrence.
        pub fn pattern(&self) -> &SymbolicIndexPattern {
            &self.pattern
        }

        /// Solves for one concrete integral. `None` means the rule does not
        /// match, has a zero or singular pivot, or would not strictly descend.
        pub fn apply(
            &self,
            family: &IntegralFamily,
            target: &IntegralId,
        ) -> Result<Option<IbpRelation>, ReductionError> {
            self.apply_specialized(family, target, &BTreeMap::new())
        }

        pub(in crate::ibp) fn family_fingerprint(&self) -> &Arc<[u8]> {
            &self.family
        }

        pub(in crate::ibp) fn apply_specialized(
            &self,
            family: &IntegralFamily,
            target: &IntegralId,
            specialization: &BTreeMap<Symbol, RationalFunction>,
        ) -> Result<Option<IbpRelation>, ReductionError> {
            symrs_core::check_cancelled()?;
            if self.family.as_ref() != family.fingerprint().as_ref() {
                return Ok(None);
            }
            let canonical = family.canonical(target);
            let indices = if self.pattern.matches(&canonical) {
                canonical.clone()
            } else if let Some(indices) =
                family.matching_symmetry_image(&canonical, |id| self.pattern.matches(id))
            {
                indices
            } else {
                return Ok(None);
            };
            if family.is_zero_sector(&canonical) {
                return Ok(Some(IbpRelation::new()));
            }
            let replacements = index_values(&self.symbols, &indices);
            let specialization: HashMap<_, _> = specialization
                .iter()
                .map(|(s, v)| (s.clone(), v.clone()))
                .collect();
            let mut relation = IbpRelation::new();
            for (index, value) in &self.relation {
                symrs_core::check_cancelled()?;
                let integral = match index.at(&indices) {
                    Ok(id) => id,
                    Err(ReductionError::IndexOverflow) => return Ok(None),
                    Err(error) => return Err(error),
                };
                if family.is_zero_sector(&integral) {
                    continue;
                }
                let value = value.substitute(&replacements).and_then(|value| {
                    if specialization.is_empty() {
                        Ok(value)
                    } else {
                        value.substitute(&specialization)
                    }
                });
                let value = match value {
                    Ok(value) => value,
                    Err(
                        RationalFunctionError::ZeroDenominator
                        | RationalFunctionError::UndefinedAtPoint,
                    ) => return Ok(None),
                    Err(error) => return Err(error.into()),
                };
                add_canonical(family, &mut relation, integral, value)?;
            }
            let Some(pivot) = relation.remove(&canonical) else {
                return Ok(None);
            };
            if relation
                .last_key_value()
                .is_some_and(|(id, _)| id >= &canonical)
            {
                return Ok(None);
            }
            for value in relation.values_mut() {
                *value = value.neg().div(&pivot)?;
            }
            Ok(Some(relation))
        }

        pub(in crate::ibp) fn encode(&self, writer: &mut Writer) {
            writer.u8(u8::try_from(self.symbols.len()).expect("validated family arity"));
            for (range, symbol) in self.pattern.ranges.iter().zip(self.symbols.iter()) {
                writer.i32(*range.start());
                writer.i32(*range.end());
                writer.symbol(symbol);
            }
            writer.u32(
                u32::try_from(self.relation.len()).expect("symbolic relation length fits u32"),
            );
            for (index, value) in &self.relation {
                for power in &index.0 {
                    writer.u8(power
                        .index
                        .map_or(0, |i| u8::try_from(i + 1).expect("validated line index")));
                    writer.i32(power.offset);
                }
                writer.rational(value);
            }
        }

        pub(in crate::ibp) fn decode(
            family: Arc<[u8]>,
            reader: &mut Reader<'_>,
        ) -> io::Result<Self> {
            let count = usize::from(reader.u8()?);
            if count == 0 || count != IntegralFamily::fingerprint_line_count(&family)? {
                return Err(invalid("invalid rule arity"));
            }
            let mut ranges = Vec::with_capacity(count);
            let mut symbols = Vec::with_capacity(count);
            let mut seen = BTreeSet::new();
            for _ in 0..count {
                let (low, high) = (reader.i32()?, reader.i32()?);
                let symbol = reader.symbol()?;
                if low > high || !seen.insert(symbol.clone()) {
                    return Err(invalid("invalid rule domain or index symbols"));
                }
                ranges.push(low..=high);
                symbols.push(symbol);
            }
            let pattern = SymbolicIndexPattern::new(ranges);
            let term_count = reader.count(5 * count + 1)?;
            if term_count == 0 {
                return Err(invalid("empty symbolic relation"));
            }
            let mut relation = BTreeMap::new();
            for _ in 0..term_count {
                let mut index = Vec::with_capacity(count);
                for _ in 0..count {
                    let line = usize::from(reader.u8()?);
                    let offset = reader.i32()?;
                    if line > count
                        || (line > 0
                            && pattern.ranges[line - 1].start() == pattern.ranges[line - 1].end())
                    {
                        return Err(invalid("invalid affine power in rule"));
                    }
                    index.push(AffinePower {
                        index: line.checked_sub(1),
                        offset,
                    });
                }
                let index = AffineIndex(index);
                let value = reader.rational()?;
                if value.is_zero()
                    || relation
                        .last_key_value()
                        .is_some_and(|(prev, _)| prev >= &index)
                {
                    return Err(invalid("noncanonical symbolic relation"));
                }
                relation.insert(index, value);
            }
            Ok(Self {
                family,
                pattern,
                symbols: symbols.into(),
                relation,
            })
        }
    }

    type FormalRelation = BTreeMap<AffineIndex, RationalFunction>;

    #[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
    struct AffineIndex(Vec<AffinePower>);

    #[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
    struct AffinePower {
        index: Option<usize>,
        offset: i32,
    }

    impl AffineIndex {
        fn shifted(&self, offsets: &[i32]) -> Result<Self, ReductionError> {
            self.0
                .iter()
                .zip(offsets)
                .map(|(power, offset)| {
                    Ok(AffinePower {
                        index: power.index,
                        offset: power
                            .offset
                            .checked_add(*offset)
                            .ok_or(ReductionError::IndexOverflow)?,
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Self)
        }

        fn canonical(&self, family: &IntegralFamily) -> Self {
            Self(family.formal_symmetry_min(&self.0))
        }

        fn at(&self, target: &IntegralId) -> Result<IntegralId, ReductionError> {
            self.0
                .iter()
                .map(|power| {
                    let anchor = power.index.map_or(0, |i| target.power(i));
                    anchor
                        .checked_add(power.offset)
                        .ok_or(ReductionError::IndexOverflow)
                })
                .collect::<Result<Vec<_>, _>>()
                .map(IntegralId::new)
        }

        fn is_zero(&self, family: &IntegralFamily, pattern: &SymbolicIndexPattern) -> bool {
            let mut sector = 0;
            for (line, power) in self.0.iter().enumerate() {
                let (min, max) = power.index.map_or((0, 0), |i| {
                    (*pattern.ranges[i].start(), *pattern.ranges[i].end())
                });
                let shift = i64::from(power.offset);
                if i64::from(min) + shift > 0 {
                    sector |= 1_u64 << line;
                } else if i64::from(max) + shift > 0 {
                    return false;
                }
            }
            family.is_zero_sector_mask(sector)
        }
    }

    impl AffinePower {
        fn formula(&self, symbols: &[Symbol]) -> Result<RationalFunction, RationalFunctionError> {
            let constant = integer(i64::from(self.offset));
            match self.index {
                None => Ok(constant),
                Some(i) => RationalFunction::variable(symbols[i].clone()).add(&constant),
            }
        }
    }

    fn index_values(symbols: &[Symbol], index: &IntegralId) -> HashMap<Symbol, RationalFunction> {
        symbols
            .iter()
            .cloned()
            .zip(
                index
                    .powers()
                    .iter()
                    .map(|&power| integer(i64::from(power))),
            )
            .collect()
    }

    fn isolate_target(
        mut rows: Vec<FormalRelation>,
        blockers: impl Iterator<Item = AffineIndex>,
        target: &AffineIndex,
    ) -> Result<Option<FormalRelation>, ReductionError> {
        for column in blockers {
            symrs_core::check_cancelled()?;
            let Some(pivot_row) = rows
                .iter()
                .enumerate()
                .filter(|(_, row)| row.contains_key(&column))
                .min_by_key(|(_, row)| row.len())
                .map(|(i, _)| i)
            else {
                continue;
            };
            let mut eliminator = rows.swap_remove(pivot_row);
            let pivot = eliminator
                .remove(&column)
                .expect("selected pivot is present");
            for row in &mut rows {
                symrs_core::check_cancelled()?;
                let Some(coefficient) = row.remove(&column) else {
                    continue;
                };
                // Do not divide by a symbolic pivot: it may vanish at an integer index.
                let factor = if coefficient == pivot {
                    RationalFunction::one()
                } else if pivot.as_rational().is_some() {
                    coefficient.div(&pivot)?
                } else {
                    for value in row.values_mut() {
                        *value = value.mul(&pivot)?;
                    }
                    coefficient
                };
                for (index, value) in &eliminator {
                    add_coefficient(row, index.clone(), factor.mul(value)?.neg())?;
                }
            }
        }
        Ok(rows
            .into_iter()
            .filter(|row| row.contains_key(target))
            .min_by_key(BTreeMap::len))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::ibp::family::{Propagator, ScalarProduct};

        #[test]
        fn propagator_index_symbols_do_not_capture_kinematics() {
            let kinematics = Symbol::new("a_1");
            let (template, expected) = {
                let family =
                    IntegralFamily::massive_tadpole(RationalFunction::variable(kinematics.clone()))
                        .unwrap();
                let generator = IbpGenerator::new(&family).unwrap();
                let expected = generator
                    .identities(&family.integral(&[2]).unwrap())
                    .unwrap();
                (
                    generator.symbolic_templates().unwrap().pop().unwrap(),
                    expected,
                )
            };
            assert_ne!(template.index_symbols(), &[kinematics]);
            let seed = template.family().integral(&[2]).unwrap();
            assert_eq!(template.specialize(&seed).unwrap(), expected[0]);
        }

        #[test]
        fn merging_coefficients_reports_cross_product_overflow() {
            let power = RationalFunction::variable(Symbol::new("x"))
                .pow(1 << 31)
                .unwrap();
            let mut row = BTreeMap::from([(0, power.clone())]);
            let result = add_coefficient(&mut row, 0, power.reciprocal().unwrap());
            assert!(matches!(
                result,
                Err(RationalFunctionError::Polynomial(
                    symrs_algebra::PolynomialError::ExponentOverflow
                ))
            ));
            assert_eq!(row[&0], power);
        }

        #[test]
        fn fraction_free_extraction_retains_vanishing_index_pivots() {
            let a = Symbol::new("a");
            let zero_at_two = RationalFunction::variable(a.clone())
                .sub(&integer(2))
                .unwrap();
            let index = |offset| {
                AffineIndex(vec![AffinePower {
                    index: Some(0),
                    offset,
                }])
            };
            let (master, target, blocker) = (index(-1), index(0), index(1));
            let rows = vec![
                BTreeMap::from([
                    (blocker.clone(), zero_at_two.clone()),
                    (target.clone(), zero_at_two.neg()),
                ]),
                BTreeMap::from([
                    (blocker.clone(), integer(2).mul(&zero_at_two).unwrap()),
                    (master.clone(), zero_at_two.neg()),
                ]),
            ];
            let relation = isolate_target(rows, [blocker].into_iter(), &target)
                .unwrap()
                .unwrap();
            let at = |power| HashMap::from([(a.clone(), integer(power))]);
            assert!(
                relation
                    .values()
                    .all(|coefficient| coefficient.substitute(&at(2)).unwrap().is_zero())
            );
            assert_eq!(
                relation[&master]
                    .neg()
                    .div(&relation[&target])
                    .unwrap()
                    .substitute(&at(3))
                    .unwrap(),
                integer(1).div(&integer(2)).unwrap()
            );
        }

        #[test]
        fn cache_canonicalization_uses_the_whole_generated_symmetry_orbit() {
            let mut builder = IntegralFamily::builder(3, vec![]);
            for line in 0..3 {
                builder = builder.base_propagator(Propagator::new(
                    (0..3).map(|p| integer(i64::from(p == line))).collect(),
                    vec![],
                    integer(1),
                ));
            }
            let family = builder
                .base_scalar_product(ScalarProduct::loop_loop(0, 1))
                .base_scalar_product(ScalarProduct::loop_loop(0, 2))
                .base_scalar_product(ScalarProduct::loop_loop(1, 2))
                .symmetry(vec![1, 2, 0, 5, 3, 4])
                .build()
                .unwrap();
            let integral = |powers: [i32; 6]| family.integral(&powers).unwrap();
            let minimum = integral([1, 2, 3, 0, 0, 0]);
            assert_eq!(family.canonical(&integral([2, 3, 1, 0, 0, 0])), minimum);
            assert_eq!(family.canonical(&integral([3, 1, 2, 0, 0, 0])), minimum);
        }
    }
}
