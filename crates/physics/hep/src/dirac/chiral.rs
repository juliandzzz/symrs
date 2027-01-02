//! Chiral words, Clifford-grade traces, and sector-aware open contractions.

use std::collections::{BTreeMap, BTreeSet};

use symrs_core::{ExactConstant, Expr, Symbol};

use super::{DiracElement, DiracError, Gamma5Scheme};
use crate::index::{Dimension, Dimensions, Index, IndexPosition, IndexSpace};
use crate::kinematics::Momentum;
use crate::tensor::{TensorError, TensorExpr, TensorTerm, projected_dot_in};

pub(super) fn trace(
    elements: &[DiracElement],
    coefficient: &Expr,
    dimension: &Dimension,
    scheme: Gamma5Scheme,
) -> Result<TensorExpr, DiracError> {
    symrs_core::check_cancelled()?;
    let dimensions = Dimensions::new(dimension.clone(), Dimension::symbolic("Nc"));
    let words = chiral_words(elements, coefficient, &dimensions, scheme, true)?;
    let words = if scheme == Gamma5Scheme::Ndr {
        combine_anticommuting_words(words)
    } else {
        words
    };
    let mut fresh = FreshIndices::new(elements);
    let epsilon_slots =
        std::array::from_fn(|_| fresh.get(IndexSpace::Lorentz4, IndexPosition::Upper));
    let mut result = TensorExpr::zero();
    for word in words {
        let count = word.vectors.len();
        if count % 2 == 1 || (word.gamma5 && count < 4) {
            continue;
        }
        if word.gamma5 && scheme == Gamma5Scheme::Ndr && *dimension != Dimension::exact(4) {
            return Err(DiracError::NdrAmbiguousTrace);
        }
        let slots = word.gamma5.then_some(&epsilon_slots);
        WickExpansion::append(&word, slots, &dimensions, &mut result)?;
    }
    Ok(result.into_contracted(&dimensions)?)
}

pub(super) fn contract_dummy(
    elements: &[DiracElement],
    coefficient: &Expr,
    dimensions: &Dimensions,
    scheme: Gamma5Scheme,
) -> Result<Vec<OpenWord>, DiracError> {
    let mut work = chiral_words(elements, coefficient, dimensions, scheme, false)?;
    let mut result = Vec::new();
    while let Some(word) = work.pop() {
        if let Some((first, second)) = find_dummy(&word.vectors) {
            work.extend(contract_sandwich(word, first, second, dimensions));
        } else if let Some(word) = materialize_open_word(word, elements, dimensions)? {
            result.push(word);
        }
    }
    Ok(result)
}

pub(super) type OpenWord = (Expr, TensorExpr, Vec<DiracElement>);

#[derive(Clone)]
struct Word {
    coefficient: Expr,
    vectors: Vec<Vector>,
    gamma5: bool,
    tensors: TensorExpr,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Vector {
    slot: Slot,
    sector: IndexSpace,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Slot {
    Gamma(Index),
    Slash(Momentum),
}

impl Vector {
    fn from_element(element: &DiracElement) -> Self {
        match element {
            DiracElement::Gamma(index) => Self::gamma(index.clone()),
            DiracElement::Slash(momentum) => Self {
                slot: Slot::Slash(momentum.clone()),
                sector: IndexSpace::Lorentz,
            },
            _ => unreachable!("vector slot"),
        }
    }

    fn gamma(index: Index) -> Self {
        Self {
            sector: index.space(),
            slot: Slot::Gamma(index),
        }
    }

    fn restrict(&self, sector: IndexSpace) -> Option<Self> {
        Some(Self {
            slot: self.slot.clone(),
            sector: self.sector.intersection(sector)?,
        })
    }
}

fn chiral_words(
    elements: &[DiracElement],
    coefficient: &Expr,
    dimensions: &Dimensions,
    scheme: Gamma5Scheme,
    cyclic: bool,
) -> Result<Vec<Word>, DiracError> {
    if scheme == Gamma5Scheme::FourDim && *dimensions.lorentz() != Dimension::exact(4) {
        return Err(DiracError::FourDimRequiresFour(
            dimensions.lorentz().clone(),
        ));
    }
    if scheme == Gamma5Scheme::StrictNoChiral && elements.iter().any(|e| !is_vector(e)) {
        return Err(DiracError::ChiralTraceUnsupported);
    }
    let mut expanded = vec![(coefficient.clone(), Vec::new())];
    for element in elements {
        if matches!(element, DiracElement::ProjL | DiracElement::ProjR) {
            let sign = if matches!(element, DiracElement::ProjL) {
                -1
            } else {
                1
            };
            let mut chiral = Vec::with_capacity(expanded.len());
            for (coefficient, elements) in &mut expanded {
                *coefficient *= ratio(1, 2);
                let mut with_gamma5 = elements.clone();
                with_gamma5.push(DiracElement::Gamma5);
                chiral.push((
                    Expr::mul([coefficient.clone(), Expr::integer(sign)]),
                    with_gamma5,
                ));
            }
            expanded.extend(chiral);
        } else {
            for (_, elements) in &mut expanded {
                elements.push(element.clone());
            }
        }
    }
    let mut result = Vec::new();
    for (coefficient, mut elements) in expanded {
        if scheme == Gamma5Scheme::Larin {
            result.push(larin_word(coefficient, &elements)?);
        } else {
            if cyclic
                && let Some(i) = elements
                    .iter()
                    .position(|element| *element == DiracElement::Gamma5)
            {
                elements.rotate_left(i);
            }
            result.extend(move_gamma5_left(coefficient, &elements, scheme));
        }
    }
    Ok(result)
}

fn combine_anticommuting_words(words: Vec<Word>) -> Vec<Word> {
    let mut combined = BTreeMap::<_, Expr>::new();
    for word in words {
        combined
            .entry((word.vectors, word.gamma5))
            .and_modify(|previous| *previous += &word.coefficient)
            .or_insert(word.coefficient);
    }
    combined
        .into_iter()
        .filter_map(|((vectors, gamma5), coefficient)| {
            (coefficient != Expr::integer(0)).then(|| Word {
                coefficient,
                vectors,
                gamma5,
                tensors: TensorExpr::one(),
            })
        })
        .collect()
}

fn move_gamma5_left(
    coefficient: Expr,
    elements: &[DiracElement],
    scheme: Gamma5Scheme,
) -> Vec<Word> {
    let mut words = vec![Word {
        coefficient,
        vectors: Vec::new(),
        gamma5: false,
        tensors: TensorExpr::one(),
    }];
    for element in elements.iter().rev() {
        if *element == DiracElement::Gamma5 {
            for word in &mut words {
                word.gamma5 = !word.gamma5;
            }
            continue;
        }
        let vector = Vector::from_element(element);
        let mut hatted = Vec::new();
        for word in &mut words {
            if !word.gamma5 {
                word.vectors.push(vector.clone());
            } else if scheme != Gamma5Scheme::Bmhv || vector.sector == IndexSpace::Lorentz4 {
                word.coefficient = Expr::mul([Expr::integer(-1), word.coefficient.clone()]);
                word.vectors.push(vector.clone());
            } else if vector.sector == IndexSpace::LorentzEps {
                word.vectors.push(vector.clone());
            } else {
                let mut evanescent = word.clone();
                evanescent.vectors.push(
                    vector
                        .restrict(IndexSpace::LorentzEps)
                        .expect("ambient vector"),
                );
                hatted.push(evanescent);
                word.coefficient = Expr::mul([Expr::integer(-1), word.coefficient.clone()]);
                word.vectors.push(
                    vector
                        .restrict(IndexSpace::Lorentz4)
                        .expect("ambient vector"),
                );
            }
        }
        words.extend(hatted);
    }
    for word in &mut words {
        word.vectors.reverse();
    }
    words
}

fn larin_word(mut coefficient: Expr, elements: &[DiracElement]) -> Result<Word, DiracError> {
    let mut fresh = FreshIndices::new(elements);
    let mut vectors = Vec::new();
    let mut tensors = TensorExpr::one();
    let mut phase = 0u32;
    let mut cursor = elements.iter().peekable();
    while let Some(element) = cursor.next() {
        if is_vector(element) && cursor.peek() == Some(&&DiracElement::Gamma5) {
            cursor.next();
            let first = match element {
                DiracElement::Gamma(index) => index.clone(),
                DiracElement::Slash(momentum) => {
                    let index = fresh.get(IndexSpace::Lorentz, IndexPosition::Upper);
                    tensors = tensors.mul(&TensorExpr::momentum(momentum.clone(), index.flipped()));
                    index
                }
                _ => unreachable!("axial vector slot"),
            };
            let slots =
                std::array::from_fn(|_| fresh.get(IndexSpace::Lorentz, IndexPosition::Upper));
            vectors.extend(
                slots
                    .iter()
                    .map(|index: &Index| Vector::gamma(index.flipped())),
            );
            let [a, b, c] = slots;
            tensors = tensors.mul(&TensorExpr::levi_civita([first, a, b, c])?);
            coefficient *= ratio(-1, 6);
            phase += 1;
        } else if *element == DiracElement::Gamma5 {
            let slots =
                std::array::from_fn(|_| fresh.get(IndexSpace::Lorentz, IndexPosition::Lower));
            vectors.extend(
                slots
                    .iter()
                    .map(|index: &Index| Vector::gamma(index.flipped())),
            );
            tensors = tensors.mul(&TensorExpr::levi_civita(slots)?);
            coefficient *= ratio(-1, 24);
            phase += 1;
        } else {
            vectors.push(Vector::from_element(element));
        }
    }
    // With ε^{0123}=+1, the lower-index volume form is negative and
    // lowering three spatial gammas also contributes a minus sign.
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let phase = match phase % 4 {
        0 => Expr::integer(1),
        1 => imaginary,
        2 => Expr::integer(-1),
        _ => Expr::mul([Expr::integer(-1), imaginary]),
    };
    Ok(Word {
        coefficient: Expr::mul([coefficient, phase]),
        vectors,
        gamma5: false,
        tensors,
    })
}

struct WickExpansion<'a> {
    word: &'a Word,
    epsilon_slots: Option<&'a [Index; 4]>,
    pairs: Vec<Vec<TensorExpr>>,
    weights: [Expr; 2],
}

impl<'a> WickExpansion<'a> {
    fn append(
        word: &'a Word,
        epsilon_slots: Option<&'a [Index; 4]>,
        dimensions: &Dimensions,
        result: &mut TensorExpr,
    ) -> Result<(), DiracError> {
        let n = word.vectors.len();
        let mut pairs = Vec::with_capacity(n);
        for (j, right) in word.vectors.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let mut row = Vec::new();
            row.try_reserve_exact(j)
                .map_err(|_| TensorError::Allocation)?;
            for left in &word.vectors[..j] {
                symrs_core::check_cancelled()?;
                row.push(vector_pair(left, right, dimensions)?);
            }
            pairs.push(row);
        }
        let weight = if epsilon_slots.is_some() {
            word.coefficient.clone()
        } else {
            4 * &word.coefficient
        };
        let expansion = Self {
            word,
            epsilon_slots,
            pairs,
            weights: [weight.clone(), -weight],
        };
        expansion.visit(
            &mut (0..n).collect::<Vec<_>>(),
            &mut Vec::with_capacity(4),
            &mut Vec::with_capacity(n / 2),
            false,
            result,
        )
    }

    // Carry a path of borrowed pair factors. Only completed matchings form a
    // commutative product; subtraces are never expanded and multiplied again.
    fn visit<'p>(
        &'p self,
        slots: &mut [usize],
        exterior: &mut Vec<usize>,
        path: &mut Vec<&'p TensorTerm>,
        negative: bool,
        result: &mut TensorExpr,
    ) -> Result<(), DiracError> {
        symrs_core::check_cancelled()?;
        let rank = if self.epsilon_slots.is_some() { 4 } else { 0 };
        if slots.len() + exterior.len() == rank {
            let epsilon;
            let tensors = if let Some(indices) = self.epsilon_slots {
                let vectors = exterior
                    .iter()
                    .chain(slots.iter())
                    .map(|&i| &self.word.vectors[i]);
                epsilon = epsilon_trace(vectors, indices)?.mul(&self.word.tensors);
                &epsilon
            } else {
                &self.word.tensors
            };
            for term in tensors.terms() {
                let weight = self.weights[usize::from(negative)].clone();
                result.push_product(weight, path.iter().copied().chain([term]))?;
            }
            return Ok(());
        }
        let (first, rest) = slots.split_first_mut().expect("at least two slots to pair");
        if exterior.len() < rank {
            exterior.push(*first);
            self.visit(rest, exterior, path, negative, result)?;
            exterior.pop();
        }
        // Successive swaps bring each partner to the front, keeping the other
        // slots in their original order. Restore that order on return.
        for i in 0..rest.len() {
            rest.swap(0, i);
            for pair in self.pairs[rest[0]][*first].terms() {
                if pair.coefficient().is_zero() {
                    continue;
                }
                path.push(pair);
                self.visit(
                    &mut rest[1..],
                    exterior,
                    path,
                    negative ^ (i % 2 != 0),
                    result,
                )?;
                path.pop();
            }
        }
        rest.rotate_left(1);
        Ok(())
    }
}

fn vector_pair(
    left: &Vector,
    right: &Vector,
    dimensions: &Dimensions,
) -> Result<TensorExpr, DiracError> {
    let Some(sector) = left.sector.intersection(right.sector) else {
        return Ok(TensorExpr::zero());
    };
    Ok(match (&left.slot, &right.slot) {
        (Slot::Gamma(a), Slot::Gamma(b)) => {
            TensorExpr::projected_metric(sector, a.clone(), b.clone())?
        }
        (Slot::Gamma(index), Slot::Slash(momentum))
        | (Slot::Slash(momentum), Slot::Gamma(index)) => {
            TensorExpr::projected_momentum(sector, momentum.clone(), index.clone())?
        }
        (Slot::Slash(a), Slot::Slash(b)) => {
            TensorExpr::scalar(projected_dot_in(sector, a, b, dimensions))
        }
    })
}

fn epsilon_trace<'a>(
    vectors: impl Iterator<Item = &'a Vector>,
    epsilon_slots: &[Index; 4],
) -> Result<TensorExpr, DiracError> {
    let mut available = epsilon_slots.iter();
    let mut momenta = TensorExpr::one();
    let mut indices = Vec::with_capacity(4);
    for slot in vectors {
        if slot.sector == IndexSpace::LorentzEps {
            return Ok(TensorExpr::zero());
        }
        match &slot.slot {
            Slot::Gamma(index) => indices.push(index.clone()),
            Slot::Slash(momentum) => {
                let index = available.next().expect("at most four slashes").clone();
                momenta = momenta.mul(&TensorExpr::momentum(momentum.clone(), index.flipped()));
                indices.push(index);
            }
        }
    }
    Ok(
        TensorExpr::levi_civita(indices.try_into().expect("grade four"))?
            .mul(&momenta)
            .scale(Expr::mul([
                Expr::integer(-4),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])),
    )
}

fn find_dummy(vectors: &[Vector]) -> Option<(usize, usize)> {
    vectors.iter().enumerate().find_map(|(i, vector)| {
        let Slot::Gamma(index) = &vector.slot else {
            return None;
        };
        let other = index.flipped();
        vectors[i + 1..]
            .iter()
            .position(|v| matches!(&v.slot, Slot::Gamma(j) if *j == other))
            .map(|j| (i, i + 1 + j))
    })
}

fn contract_sandwich(word: Word, first: usize, last: usize, dimensions: &Dimensions) -> Vec<Word> {
    let Some(sector) = word.vectors[first]
        .sector
        .intersection(word.vectors[last].sector)
    else {
        return Vec::new();
    };
    let middle = &word.vectors[first + 1..last];
    let mut coefficient = word.coefficient.clone();
    let mut words = Vec::new();
    for (i, slot) in middle.iter().enumerate() {
        if let Some(projected) = slot.restrict(sector) {
            let mut vectors = word.vectors[..first].to_vec();
            vectors.extend_from_slice(&middle[..i]);
            vectors.extend_from_slice(&middle[i + 1..]);
            vectors.push(projected);
            vectors.extend_from_slice(&word.vectors[last + 1..]);
            words.push(Word {
                coefficient: Expr::mul([Expr::integer(2), coefficient.clone()]),
                vectors,
                ..word.clone()
            });
        }
        coefficient = Expr::mul([Expr::integer(-1), coefficient]);
    }
    let mut vectors = word.vectors[..first].to_vec();
    vectors.extend_from_slice(middle);
    vectors.extend_from_slice(&word.vectors[last + 1..]);
    let coefficient = Expr::mul([dimensions.dimension(sector), coefficient]);
    words.push(Word {
        coefficient,
        vectors,
        ..word
    });
    words
}

fn materialize_open_word(
    mut word: Word,
    original: &[DiracElement],
    dimensions: &Dimensions,
) -> Result<Option<OpenWord>, DiracError> {
    if word.coefficient == Expr::integer(0) || word.tensors.is_zero() {
        return Ok(None);
    }
    let mut fresh = FreshIndices::for_open_word(original, &word);
    let mut elements = Vec::new();
    if word.gamma5 {
        elements.push(DiracElement::Gamma5);
    }
    for vector in word.vectors {
        let mut sector = vector.sector;
        if *dimensions.lorentz() == Dimension::exact(4) {
            if sector == IndexSpace::LorentzEps {
                return Ok(None);
            }
            sector = IndexSpace::Lorentz;
        }
        let element = match vector.slot {
            Slot::Gamma(index) if sector == index.space() || sector == IndexSpace::Lorentz => {
                DiracElement::Gamma(index)
            }
            Slot::Gamma(index) => {
                let inner = fresh.get(sector, index.position());
                word.tensors = word.tensors.mul(&TensorExpr::projected_metric(
                    sector,
                    index,
                    inner.flipped(),
                )?);
                DiracElement::Gamma(inner)
            }
            Slot::Slash(momentum) if sector == IndexSpace::Lorentz => DiracElement::Slash(momentum),
            Slot::Slash(momentum) => {
                let inner = fresh.get(sector, IndexPosition::Upper);
                word.tensors = word
                    .tensors
                    .mul(&TensorExpr::momentum(momentum, inner.flipped()));
                DiracElement::Gamma(inner)
            }
        };
        elements.push(element);
    }
    Ok(Some((word.coefficient, word.tensors, elements)))
}

struct FreshIndices {
    used: BTreeSet<Symbol>,
    next: usize,
}

impl FreshIndices {
    fn new(elements: &[DiracElement]) -> Self {
        Self::from_slots(elements.iter().filter_map(|element| match element {
            DiracElement::Gamma(index) => Some(index.label().clone()),
            _ => None,
        }))
    }

    fn for_open_word(original: &[DiracElement], word: &Word) -> Self {
        let mut fresh = Self::new(original);
        fresh.used.extend(
            word.tensors
                .terms()
                .iter()
                .flat_map(|term| term.factors())
                .flat_map(crate::tensor::TensorFactor::indices)
                .map(|index| index.label().clone()),
        );
        fresh
            .used
            .extend(word.vectors.iter().filter_map(|vector| match &vector.slot {
                Slot::Gamma(index) => Some(index.label().clone()),
                Slot::Slash(_) => None,
            }));
        fresh
    }

    fn from_slots(names: impl Iterator<Item = Symbol>) -> Self {
        Self {
            used: names.collect(),
            next: 0,
        }
    }

    fn get(&mut self, space: IndexSpace, position: IndexPosition) -> Index {
        loop {
            let name = Symbol::new(format!("_ch{}", self.next));
            self.next += 1;
            if self.used.insert(name.clone()) {
                return Index::new(space, name.name(), position);
            }
        }
    }
}

fn is_vector(element: &DiracElement) -> bool {
    matches!(element, DiracElement::Gamma(_) | DiracElement::Slash(_))
}

fn ratio(numerator: i32, denominator: i32) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero constant denominator")
}
