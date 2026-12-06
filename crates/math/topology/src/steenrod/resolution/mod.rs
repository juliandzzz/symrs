//! Exact minimal free resolutions over the mod-2 Steenrod algebra and their Adams Ext groups.
//!
//! Each stage chooses representatives of `ker(d) / A⁺ ker(d)` in increasing internal
//! degree. When considering degree `t`, all positive-degree translates that can land in
//! degree `t` come from generators chosen in smaller degrees. This gives a free cover
//! of the kernel at `t` and keeps the image of the next differential in the
//! augmentation ideal. The same construction starts with `M / A⁺ M`. Taking the
//! dual with coefficients in the augmentation module F₂ kills the differentials,
//! so the dual free generators are an Ext basis.
mod f2;
mod module;

use std::{fmt, ptr};

use crate::{Result, TopologyError};

use super::adem::{adem_product, admissible_basis};
use f2::{Bits, Columns};
pub use module::{SquareAction, SteenrodModule};

/// The computed rectangle: `0 ≤ s ≤ max_s` and `t ≤ max_t`.
/// Internal degrees below the support of the input module have no generators.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdamsLimits {
    max_s: usize,
    max_t: i32,
}

impl Default for AdamsLimits {
    fn default() -> Self {
        Self {
            max_s: 8,
            max_t: 20,
        }
    }
}

impl AdamsLimits {
    #[must_use]
    pub const fn with_max_s(mut self, max_s: usize) -> Self {
        self.max_s = max_s;
        self
    }

    #[must_use]
    pub const fn with_max_t(mut self, max_t: i32) -> Self {
        self.max_t = max_t;
        self
    }
}

/// Adams bidegree: homological filtration `s` and internal degree `t`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct AdamsBidegree {
    pub s: usize,
    pub t: i32,
}

/// A coefficient word in an A-free basis, acting on a generator of a given stage.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FreeTerm {
    pub generator: usize,
    /// Admissible square exponents in product order; the empty word represents the unit.
    pub word: Vec<usize>,
}

/// A minimal free resolution of a finite Steenrod module within [`AdamsLimits`].
#[derive(Debug)]
pub struct AdamsResolution {
    limits: AdamsLimits,
    is_sphere: bool,
    augmentation: Vec<usize>,
    stages: Vec<Vec<Generator>>,
}

/// A homogeneous class of `Ext_A(M, F₂)` in the dual basis of one minimal resolution.
#[derive(Clone)]
pub struct ExtClass<'a> {
    resolution: &'a AdamsResolution,
    degree: AdamsBidegree,
    coefficients: Bits,
}

impl AdamsResolution {
    /// Computes the minimal resolution of the augmentation module in degree zero.
    #[must_use]
    pub fn sphere(limits: AdamsLimits) -> Self {
        Self::compute(&SteenrodModule::sphere(), limits)
    }

    /// Computes the minimal resolution up to and including both bounds.
    /// Bounds control degrees, not costs; higher degrees can be expensive.
    #[must_use]
    pub fn compute(module: &SteenrodModule, limits: AdamsLimits) -> Self {
        let (cover, augmentation) = minimal_cover(module, limits.max_t);
        let mut stages = vec![cover];
        for s in 1..=limits.max_s {
            let target = if s == 1 {
                BoundaryTarget::Module {
                    module,
                    augmentation: &augmentation,
                }
            } else {
                BoundaryTarget::Free(&stages[s - 2])
            };
            let stage = minimal_syzygies(&stages[s - 1], target, limits.max_t);
            if stage.is_empty() {
                break;
            }
            stages.push(stage);
        }
        Self {
            limits,
            is_sphere: module.is_sphere(),
            augmentation,
            stages,
        }
    }

    /// Dimensions in `Ext_A^{s,t}(M, F₂)`.
    ///
    /// # Errors
    /// Returns [`TopologyError::AdamsOutOfRange`] for a bidegree outside the computed rectangle.
    pub fn dimension(&self, degree: AdamsBidegree) -> Result<usize> {
        Ok(self.generator_range(degree)?.len())
    }

    /// Returns the ordered degrees of the free generators of a stage, or `None` if
    /// the stage is outside the computed range.
    #[must_use]
    pub fn generator_degrees(&self, s: usize) -> Option<impl ExactSizeIterator<Item = i32> + '_> {
        (s <= self.limits.max_s).then(|| self.stage(s).iter().map(|g| g.degree))
    }

    /// The module basis index to which the indicated filtration-zero generator maps.
    #[must_use]
    pub fn augmentation_target(&self, generator: usize) -> Option<usize> {
        self.augmentation.get(generator).copied()
    }

    /// The differential of a positive-filtration generator in the preceding free stage.
    /// Returns `None` for filtration zero or an unknown generator.
    #[must_use]
    pub fn differential(&self, s: usize, generator: usize) -> Option<&[FreeTerm]> {
        if s == 0 {
            return None;
        }
        self.stage(s).get(generator).map(|g| g.image.as_slice())
    }

    /// The ordered cochains dual to the free generators in this bidegree.
    ///
    /// # Errors
    /// Returns [`TopologyError::AdamsOutOfRange`] outside the computed rectangle.
    pub fn ext_basis(&self, degree: AdamsBidegree) -> Result<Vec<ExtClass<'_>>> {
        Ok(self
            .generator_range(degree)?
            .map(|index| ExtClass {
                resolution: self,
                degree,
                coefficients: Bits::unit(index),
            })
            .collect())
    }

    /// Forms a class with binary coordinates in the order of [`Self::ext_basis`].
    ///
    /// # Errors
    /// Returns [`TopologyError::AdamsOutOfRange`] outside the computed rectangle, or
    /// [`TopologyError::IncompatibleDimensions`] for the wrong number of coordinates.
    pub fn ext_class(&self, degree: AdamsBidegree, coordinates: &[bool]) -> Result<ExtClass<'_>> {
        let range = self.generator_range(degree)?;
        if range.len() != coordinates.len() {
            return Err(TopologyError::IncompatibleDimensions);
        }
        let mut coefficients = Bits::default();
        for (index, &bit) in range.zip(coordinates) {
            if bit {
                coefficients.toggle(index);
            }
        }
        Ok(ExtClass {
            resolution: self,
            degree,
            coefficients,
        })
    }

    fn stage(&self, s: usize) -> &[Generator] {
        // Once one stage has no generators through max_t, neither do later stages.
        self.stages.get(s).map_or(&[], Vec::as_slice)
    }

    fn generator_range(&self, degree: AdamsBidegree) -> Result<std::ops::Range<usize>> {
        let AdamsBidegree { s, t } = degree;
        if s > self.limits.max_s || t > self.limits.max_t {
            return Err(TopologyError::AdamsOutOfRange { s, t });
        }
        let stage = self.stage(s);
        Ok(stage.partition_point(|g| g.degree < t)..stage.partition_point(|g| g.degree <= t))
    }
}

impl ExtClass<'_> {
    #[must_use]
    pub fn degree(&self) -> AdamsBidegree {
        self.degree
    }

    pub fn coordinates(&self) -> impl ExactSizeIterator<Item = bool> + '_ {
        self.resolution
            .generator_range(self.degree)
            .expect("computed Ext bidegree")
            .map(|index| self.coefficients.contains(index))
    }

    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.coefficients.is_zero()
    }

    /// Adds two classes in the same bidegree of the same resolution.
    ///
    /// # Errors
    /// Returns [`TopologyError::IncompatibleAdamsClasses`] if the resolutions or degrees differ.
    pub fn add(&self, right: &Self) -> Result<Self> {
        if !ptr::eq(self.resolution, right.resolution) || self.degree != right.degree {
            return Err(TopologyError::IncompatibleAdamsClasses);
        }
        let mut sum = self.clone();
        sum.coefficients.add(&right.coefficients);
        Ok(sum)
    }

    /// Composes this class in `Ext_A(F₂, F₂)` with a class in `Ext_A(M, F₂)`.
    /// The result is a class in the right operand's resolution at the summed bidegree.
    /// This is the Yoneda product when `M = F₂` and the Yoneda module action otherwise.
    ///
    /// # Errors
    /// Returns [`TopologyError::IncompatibleAdamsClasses`] if the left operand is not a
    /// class of the augmentation module, [`TopologyError::SizeOverflow`] if the bidegree
    /// overflows, and [`TopologyError::AdamsOutOfRange`] if the product degree is not computed.
    pub fn yoneda_product<'m>(&self, right: &ExtClass<'m>) -> Result<ExtClass<'m>> {
        if !self.resolution.is_sphere {
            return Err(TopologyError::IncompatibleAdamsClasses);
        }
        let degree = AdamsBidegree {
            s: self
                .degree
                .s
                .checked_add(right.degree.s)
                .ok_or(TopologyError::SizeOverflow)?,
            t: self
                .degree
                .t
                .checked_add(right.degree.t)
                .ok_or(TopologyError::SizeOverflow)?,
        };
        let range = right.resolution.generator_range(degree)?;
        let mut coefficients = Bits::default();
        if !range.is_empty() && !self.is_zero() && !right.is_zero() {
            let lift = self.lift_right_cochain(right, degree.t);
            for index in range {
                let evaluation = lift[index].iter().fold(false, |parity, term| {
                    parity ^ (term.word.is_empty() && self.coefficients.contains(term.generator))
                });
                if evaluation {
                    coefficients.toggle(index);
                }
            }
        }
        Ok(ExtClass {
            resolution: right.resolution,
            degree,
            coefficients,
        })
    }

    fn lift_right_cochain(&self, right: &ExtClass<'_>, top_t: i32) -> Vec<Vec<FreeTerm>> {
        // The shifted lift of β: P_M[q+j] → Σ^u P_F₂[j] has initial map β on
        // the augmentation generators. Extend it by solving d L_j = L_(j-1) d.
        let AdamsBidegree { s: q, t: u } = right.degree;
        let stage = right.resolution.stage(q);
        let mut images = vec![Vec::new(); stage.len()];
        for index in right.coefficients.ones() {
            images[index].push(FreeTerm {
                generator: 0,
                word: Vec::new(),
            });
        }
        for j in 1..=self.degree.s {
            images = lift_stage(
                right.resolution.stage(q + j),
                &images,
                self.resolution.stage(j),
                self.resolution.stage(j - 1),
                u,
                top_t,
            );
        }
        images
    }
}

impl PartialEq for ExtClass<'_> {
    fn eq(&self, other: &Self) -> bool {
        ptr::eq(self.resolution, other.resolution)
            && self.degree == other.degree
            && self.coefficients == other.coefficients
    }
}

impl Eq for ExtClass<'_> {}

impl fmt::Debug for ExtClass<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtClass")
            .field("degree", &self.degree)
            .field("coordinates", &self.coordinates().collect::<Vec<_>>())
            .finish()
    }
}

#[derive(Debug)]
struct Generator {
    degree: i32,
    image: Vec<FreeTerm>,
}

fn minimal_cover(module: &SteenrodModule, max_t: i32) -> (Vec<Generator>, Vec<usize>) {
    let mut basis: Vec<_> = module
        .degrees()
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(index, t)| (t <= max_t).then_some((t, index)))
        .collect();
    basis.sort_unstable();

    let mut cover: Vec<Generator> = Vec::new();
    let mut augmentation: Vec<usize> = Vec::new();
    for group in basis.chunk_by(|a, b| a.0 == b.0) {
        let t = group[0].0;
        let mut span = Columns::new(module.degrees().len());
        for image in module.positive_images(t) {
            span.insert(image.clone(), Bits::default());
        }
        for &(_, index) in group {
            if span.insert(Bits::unit(index), Bits::default()).is_none() {
                cover.push(Generator {
                    degree: t,
                    image: Vec::new(),
                });
                augmentation.push(index);
            }
        }
    }
    (cover, augmentation)
}

fn minimal_syzygies(
    source: &[Generator],
    target: BoundaryTarget<'_>,
    max_t: i32,
) -> Vec<Generator> {
    let mut generators = Vec::new();
    let Some(start) = source.first().and_then(|g| g.degree.checked_add(1)) else {
        return generators;
    };
    for t in start..=max_t {
        let source_basis = FreeBasis::new(source, t);
        let kernel = target.kernel(t, source, &source_basis);
        let mut span = Columns::new(source_basis.len());
        for term in FreeBasis::new(&generators, t).terms {
            let translated = source_basis.translate(&term.word, &generators[term.generator].image);
            span.insert(translated, Bits::default());
        }
        for cycle in kernel {
            if span.insert(cycle.clone(), Bits::default()).is_none() {
                generators.push(Generator {
                    degree: t,
                    image: source_basis.decode(&cycle),
                });
            }
        }
    }
    generators
}

enum BoundaryTarget<'a> {
    Module {
        module: &'a SteenrodModule,
        augmentation: &'a [usize],
    },
    Free(&'a [Generator]),
}

impl BoundaryTarget<'_> {
    fn kernel(&self, t: i32, source: &[Generator], basis: &FreeBasis) -> Vec<Bits> {
        match self {
            Self::Module {
                module,
                augmentation,
            } => basis.kernel(module.degrees().len(), |term| {
                module.act(&term.word, augmentation[term.generator])
            }),
            Self::Free(generators) => {
                let target = FreeBasis::new(generators, t);
                basis.kernel(target.len(), |term| {
                    target.translate(&term.word, &source[term.generator].image)
                })
            }
        }
    }
}

struct FreeBasis {
    terms: Vec<FreeTerm>,
}

impl FreeBasis {
    fn new(generators: &[Generator], t: i32) -> Self {
        let terms = generators
            .iter()
            .enumerate()
            .map_while(|(generator, g)| Some((generator, relative_degree(t, g.degree)?)))
            .flat_map(|(generator, degree)| {
                admissible_basis(degree)
                    .into_iter()
                    .map(move |word| FreeTerm { generator, word })
            })
            .collect();
        Self { terms }
    }

    fn len(&self) -> usize {
        self.terms.len()
    }

    fn kernel(&self, rows: usize, column: impl Fn(&FreeTerm) -> Bits) -> Vec<Bits> {
        let mut reduction = Columns::new(rows);
        self.terms
            .iter()
            .enumerate()
            .filter_map(|(index, term)| reduction.insert(column(term), Bits::unit(index)))
            .collect()
    }

    fn translate(&self, word: &[usize], element: &[FreeTerm]) -> Bits {
        let mut result = Bits::default();
        self.add_translate(&mut result, word, element);
        result
    }

    fn add_translate(&self, result: &mut Bits, word: &[usize], element: &[FreeTerm]) {
        for term in element {
            for word in adem_product(word, &term.word) {
                let product = FreeTerm {
                    generator: term.generator,
                    word,
                };
                let index = self
                    .terms
                    .binary_search(&product)
                    .expect("homogeneous free basis term");
                result.toggle(index);
            }
        }
    }

    fn decode(&self, vector: &Bits) -> Vec<FreeTerm> {
        vector
            .ones()
            .map(|index| self.terms[index].clone())
            .collect()
    }
}

fn relative_degree(t: i32, generator_degree: i32) -> Option<usize> {
    usize::try_from(i64::from(t) - i64::from(generator_degree)).ok()
}

fn lift_stage(
    source: &[Generator],
    previous_images: &[Vec<FreeTerm>],
    target: &[Generator],
    previous_target: &[Generator],
    shift: i32,
    top_t: i32,
) -> Vec<Vec<FreeTerm>> {
    let mut images = vec![Vec::new(); source.len()];
    let start = source.partition_point(|g| g.degree < shift);
    let end = source.partition_point(|g| g.degree <= top_t);
    let mut index = start;
    for shift_group in source[start..end].chunk_by(|a, b| a.degree == b.degree) {
        let relative_t = shift_group[0].degree - shift;
        let basis = FreeBasis::new(target, relative_t);
        let previous_basis = FreeBasis::new(previous_target, relative_t);
        let mut reduction = Columns::new(previous_basis.len());
        for (column_index, term) in basis.terms.iter().enumerate() {
            let column = previous_basis.translate(&term.word, &target[term.generator].image);
            reduction.insert(column, Bits::unit(column_index));
        }
        for generator in shift_group {
            let mut image = Bits::default();
            for term in &generator.image {
                previous_basis.add_translate(
                    &mut image,
                    &term.word,
                    &previous_images[term.generator],
                );
            }
            let solution = reduction
                .solve(image)
                .expect("a cocycle lift exists by exactness");
            images[index] = basis.decode(&solution);
            index += 1;
        }
    }
    images
}

#[cfg(test)]
mod tests;
