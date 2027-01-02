//! Reduction of color traces, generators, and invariant tensors.

use symrs_core::{ExactConstant, Expr};

use crate::index::{Dimensions, Index, IndexSpace};

use super::GaugeGroup;
use super::group::quarter;
use super::term::{ColorFactor, ColorTerm, delta_factor, sort_parity};

pub(super) struct Reduction<'a> {
    group: &'a GaugeGroup,
    legacy_dimensions: Option<&'a Dimensions>,
}

impl<'a> Reduction<'a> {
    pub(super) fn with_group(group: &'a GaugeGroup) -> Self {
        Self {
            group,
            legacy_dimensions: None,
        }
    }

    pub(super) fn legacy(group: &'a GaugeGroup, dimensions: &'a Dimensions) -> Self {
        Self {
            group,
            legacy_dimensions: Some(dimensions),
        }
    }

    pub(super) fn reduce_once(&self, term: &ColorTerm) -> Option<Vec<ColorTerm>> {
        if term.coefficient == Expr::integer(0) {
            return Some(Vec::new());
        }
        for (position, factor) in term.factors.iter().enumerate() {
            if let ColorFactor::Trace { adjoints } = factor
                && let Some(expansion) = self.reduce_trace(adjoints)
            {
                return Some(expand(term, &[position], expansion));
            }
        }
        self.join_traces(term)
            .or_else(|| self.contract_delta(term))
            .or_else(|| {
                if matches!(self.group, GaugeGroup::Sp(_)) {
                    contract_omegas(term)
                } else {
                    None
                }
            })
            .or_else(|| self.contract_generators(term))
            .or_else(|| self.contract_structures(term))
            .or_else(|| self.contract_structure_trace(term))
            .or_else(|| {
                if self.legacy_dimensions.is_some() {
                    return None;
                }
                close_generator_trace(term)
                    .or_else(|| self.contract_structures_through_traces(term))
            })
    }

    pub(super) fn canonicalize_open(&self, term: &mut ColorTerm) {
        if self.legacy_dimensions.is_some() {
            return;
        }
        let transpose_odd = !matches!(self.group, GaugeGroup::Su(_));
        term.canonicalize_omegas();
        for factor in &mut term.factors {
            let sign = match factor {
                ColorFactor::Trace { adjoints } => canonical_trace(adjoints, transpose_odd),
                ColorFactor::StructureConstant { sign, .. } => {
                    i64::from(std::mem::replace(sign, 1))
                }
                ColorFactor::Generator { row, col, .. }
                    if matches!(self.group, GaugeGroup::So(_)) && *row > *col =>
                {
                    std::mem::swap(row, col);
                    -1
                }
                _ => 1,
            };
            term.coefficient = Expr::mul([term.coefficient.clone(), Expr::integer(sign)]);
        }
    }

    fn dimension(&self, space: IndexSpace) -> Expr {
        if let Some(dimensions) = self.legacy_dimensions {
            return dimensions.dimension(space);
        }
        match space {
            IndexSpace::ColorFund => self.group.dim_fund(),
            IndexSpace::ColorAdj => self.group.dim_adj(),
            _ => unreachable!("color deltas have color indices"),
        }
    }

    fn contract_delta(&self, term: &ColorTerm) -> Option<Vec<ColorTerm>> {
        let deltas = term
            .factors
            .iter()
            .enumerate()
            .filter_map(|(slot, factor)| match factor {
                ColorFactor::Delta { left, right } => Some((slot, left, right)),
                _ => None,
            });
        for (slot, left, right) in deltas.clone() {
            if left.same_leg(right) {
                return Some(expand(
                    term,
                    &[slot],
                    [ColorTerm::scalar(self.dimension(left.space()))],
                ));
            }
        }
        for (slot, left, right) in deltas {
            for (from, to) in [(left, right), (right, left)] {
                if term
                    .factors
                    .iter()
                    .enumerate()
                    .any(|(i, f)| i != slot && f.contains_leg(from))
                {
                    let mut replacement =
                        ColorTerm::new(term.coefficient.clone(), without(term, &[slot]));
                    replacement.substitute_leg(from, to);
                    return Some(vec![replacement]);
                }
            }
        }
        None
    }

    fn contract_generators(&self, term: &ColorTerm) -> Option<Vec<ColorTerm>> {
        for (first, factor) in term.factors.iter().enumerate() {
            let ColorFactor::Generator {
                adjoint: a,
                row: i,
                col: j,
            } = factor
            else {
                continue;
            };
            for (second, factor) in term.factors.iter().enumerate().skip(first + 1) {
                let ColorFactor::Generator {
                    adjoint: b,
                    row: k,
                    col: l,
                } = factor
                else {
                    continue;
                };
                if !a.same_leg(b) {
                    continue;
                }
                let direct = vec![
                    delta_factor(i.clone(), l.clone()),
                    delta_factor(k.clone(), j.clone()),
                ];
                let (direct_coefficient, extra_coefficient, extra) = match self.group {
                    GaugeGroup::Su(_) => (
                        self.group.t_f(),
                        self.unitary_subtraction(),
                        vec![
                            delta_factor(i.clone(), j.clone()),
                            delta_factor(k.clone(), l.clone()),
                        ],
                    ),
                    GaugeGroup::So(_) => (
                        quarter(),
                        Expr::mul([Expr::integer(-1), quarter()]),
                        vec![
                            delta_factor(i.clone(), k.clone()),
                            delta_factor(j.clone(), l.clone()),
                        ],
                    ),
                    GaugeGroup::Sp(_) => (
                        quarter(),
                        quarter(),
                        // Ω is real, with Ωᵀ = −Ω and Ω² = −I. The second Ω has legs l,j.
                        vec![
                            ColorFactor::Omega {
                                left: i.clone(),
                                right: k.clone(),
                            },
                            ColorFactor::Omega {
                                left: l.clone(),
                                right: j.clone(),
                            },
                        ],
                    ),
                };
                return Some(expand(
                    term,
                    &[first, second],
                    [
                        ColorTerm::new(direct_coefficient, direct),
                        ColorTerm::new(extra_coefficient, extra),
                    ],
                ));
            }
        }
        None
    }

    fn contract_structures(&self, term: &ColorTerm) -> Option<Vec<ColorTerm>> {
        for (first, factor) in term.factors.iter().enumerate() {
            let ColorFactor::StructureConstant {
                indices: left,
                sign: s,
            } = factor
            else {
                continue;
            };
            for (second, factor) in term.factors.iter().enumerate().skip(first + 1) {
                let ColorFactor::StructureConstant {
                    indices: right,
                    sign: t,
                } = factor
                else {
                    continue;
                };
                let shared: Vec<_> = left
                    .iter()
                    .filter(|i| right.iter().any(|j| i.same_leg(j)))
                    .collect();
                let sign = i64::from(*s) * i64::from(*t);
                let coefficient = |scalar| Expr::mul([Expr::integer(sign), scalar]);
                let replacements = match shared.as_slice() {
                    [_, _, _] => vec![ColorTerm::scalar(coefficient(Expr::mul([
                        self.group.c_a(),
                        self.group.dim_adj(),
                    ])))],
                    [_, _] => {
                        let unshared = |legs: &[Index; 3]| {
                            legs.iter()
                                .position(|i| !shared.iter().any(|j| i.same_leg(j)))
                                .expect("two shared legs leave one free leg")
                        };
                        let (i, j) = (unshared(left), unshared(right));
                        let parity = front_sign(i) * front_sign(j);
                        vec![ColorTerm::new(
                            coefficient(Expr::mul([Expr::integer(parity), self.group.c_a()])),
                            vec![delta_factor(left[i].clone(), right[j].clone())],
                        )]
                    }
                    [shared] => {
                        let (a, b, left_sign) = remove_shared(left, shared);
                        let (c, d, right_sign) = remove_shared(right, shared);
                        // f^{xab} f^{xcd} = −Tr([Ta,Tb][Tc,Td])/T_F.
                        let inverse =
                            Expr::pow(self.group.t_f(), -1).expect("nonzero normalization");
                        let factor = coefficient(Expr::mul([
                            Expr::integer(-left_sign * right_sign),
                            inverse,
                        ]));
                        [
                            ([a, b, c, d], 1),
                            ([b, a, c, d], -1),
                            ([a, b, d, c], -1),
                            ([b, a, d, c], 1),
                        ]
                        .into_iter()
                        .map(|(word, parity)| {
                            trace_term(
                                Expr::mul([factor.clone(), Expr::integer(parity)]),
                                word.into_iter().cloned().collect(),
                            )
                        })
                        .collect()
                    }
                    [] => continue,
                    _ => unreachable!("structure constants have three legs"),
                };
                return Some(expand(term, &[first, second], replacements));
            }
        }
        None
    }

    fn contract_structure_trace(&self, term: &ColorTerm) -> Option<Vec<ColorTerm>> {
        for (f_slot, factor) in term.factors.iter().enumerate() {
            let ColorFactor::StructureConstant { indices, sign } = factor else {
                continue;
            };
            for (trace_slot, factor) in term.factors.iter().enumerate() {
                let ColorFactor::Trace { adjoints } = factor else {
                    continue;
                };
                let [a, b, c] = adjoints.as_slice() else {
                    continue;
                };
                let mut ordered = [a.clone(), b.clone(), c.clone()];
                let orientation = sort_parity(&mut ordered);
                if !ordered.iter().zip(indices).all(|(i, j)| i.same_leg(j))
                    || term.factors.iter().enumerate().any(|(slot, other)| {
                        slot != f_slot
                            && slot != trace_slot
                            && indices.iter().any(|index| other.contains_leg(index))
                    })
                {
                    continue;
                }
                // Antisymmetry replaces Ta Tb by [Ta,Tb]/2, so the trace
                // contributes i T_F f^{abc}/2 in the matching orientation.
                let value = Expr::mul([
                    Expr::rational(i64::from(*sign) * i64::from(orientation), 2)
                        .expect("nonzero constant denominator"),
                    Expr::exact_constant(ExactConstant::ImaginaryUnit),
                    self.group.t_f(),
                    self.group.c_a(),
                    self.group.dim_adj(),
                ]);
                return Some(expand(
                    term,
                    &[f_slot, trace_slot],
                    [ColorTerm::scalar(value)],
                ));
            }
        }
        None
    }

    fn contract_structures_through_traces(&self, term: &ColorTerm) -> Option<Vec<ColorTerm>> {
        let mut touching = term
            .factors
            .iter()
            .enumerate()
            .filter_map(|(slot, factor)| {
                let ColorFactor::StructureConstant { indices, sign } = factor else {
                    return None;
                };
                term.factors
                    .iter()
                    .any(|factor| {
                        matches!(factor, ColorFactor::Trace { .. })
                            && indices.iter().any(|leg| factor.contains_leg(leg))
                    })
                    .then_some((slot, indices, *sign))
            });
        let (first, left, left_sign) = touching.next()?;
        let (second, right, right_sign) = touching.next()?;
        // Each f is −i Tr([Ta,Tb] Tc)/T_F. Expanding pairs keeps closed
        // color networks real while allowing trace Fierz to remove the shared legs.
        let inverse_squared = Expr::pow(self.group.t_f(), -2).expect("nonzero normalization");
        let sign = -i64::from(left_sign) * i64::from(right_sign);
        let commutator = |[a, b, c]: &[Index; 3]| {
            [
                ([a.clone(), b.clone(), c.clone()], 1),
                ([b.clone(), a.clone(), c.clone()], -1),
            ]
        };
        let mut replacements = Vec::with_capacity(4);
        for (lhs, s) in commutator(left) {
            for (rhs, t) in commutator(right) {
                replacements.push(split_trace(
                    Expr::mul([inverse_squared.clone(), Expr::integer(sign * s * t)]),
                    lhs.to_vec(),
                    rhs.into(),
                ));
            }
        }
        Some(expand(term, &[first, second], replacements))
    }

    fn unitary_subtraction(&self) -> Expr {
        Expr::mul([
            Expr::integer(-1),
            self.group.t_f(),
            Expr::pow(self.group.dim_fund(), -1).expect("SU dimension must be nonzero"),
        ])
    }

    fn join_traces(&self, term: &ColorTerm) -> Option<Vec<ColorTerm>> {
        for (first, left) in term.factors.iter().enumerate() {
            let ColorFactor::Trace { adjoints: a } = left else {
                continue;
            };
            for (second, right) in term.factors.iter().enumerate().skip(first + 1) {
                let ColorFactor::Trace { adjoints: b } = right else {
                    continue;
                };
                let Some((i, j)) = a.iter().enumerate().find_map(|(i, index)| {
                    b.iter()
                        .position(|other| other.same_leg(index))
                        .map(|j| (i, j))
                }) else {
                    continue;
                };
                let a = cut_trace(a, i);
                let b = cut_trace(b, j);
                let joined = a.iter().chain(&b).cloned().collect();
                let (direct, extra) = match self.group {
                    GaugeGroup::Su(_) => (
                        trace_term(self.group.t_f(), joined),
                        split_trace(self.unitary_subtraction(), a, b),
                    ),
                    GaugeGroup::So(_) | GaugeGroup::Sp(_) => (
                        trace_term(quarter(), joined),
                        // Both completeness projectors act on the transpose-odd Lie algebra.
                        trace_term(
                            signed_quarter(!a.len().is_multiple_of(2), -1),
                            a.into_iter().rev().chain(b).collect(),
                        ),
                    ),
                };
                return Some(expand(term, &[first, second], [direct, extra]));
            }
        }
        None
    }

    fn reduce_trace(&self, adjoints: &[Index]) -> Option<Vec<ColorTerm>> {
        match adjoints {
            [] => {
                return Some(vec![ColorTerm::scalar(
                    self.dimension(IndexSpace::ColorFund),
                )]);
            }
            [_] => return Some(Vec::new()),
            [a, b] => {
                return Some(vec![ColorTerm::new(
                    self.group.t_f(),
                    vec![delta_factor(a.clone(), b.clone())],
                )]);
            }
            _ => {}
        }
        let (first, second) = adjoints.iter().enumerate().find_map(|(i, a)| {
            adjoints
                .iter()
                .enumerate()
                .skip(i + 1)
                .find(|(_, b)| a.same_leg(b))
                .map(|(j, _)| (i, j))
        })?;
        let a = adjoints[first + 1..second].to_vec();
        let b: Vec<_> = adjoints[second + 1..]
            .iter()
            .chain(&adjoints[..first])
            .cloned()
            .collect();
        let (direct, extra) = match self.group {
            GaugeGroup::Su(_) => {
                let joined = a.iter().chain(&b).cloned().collect();
                (
                    split_trace(self.group.t_f(), a, b),
                    trace_term(self.unitary_subtraction(), joined),
                )
            }
            GaugeGroup::So(_) | GaugeGroup::Sp(_) => {
                // Σ Ta A Ta = ¼ (Tr(A) I ± τ(A)), with τ(Ta) = −Ta.
                let sign = if matches!(self.group, GaugeGroup::So(_)) {
                    -1
                } else {
                    1
                };
                let twisted = trace_term(
                    signed_quarter(!a.len().is_multiple_of(2), sign),
                    a.iter().rev().chain(&b).cloned().collect(),
                );
                (split_trace(quarter(), a, b), twisted)
            }
        };
        Some(vec![direct, extra])
    }
}

fn signed_quarter(odd: bool, sign: i64) -> Expr {
    Expr::mul([Expr::integer(if odd { -sign } else { sign }), quarter()])
}

fn cut_trace(word: &[Index], at: usize) -> Vec<Index> {
    word[at + 1..].iter().chain(&word[..at]).cloned().collect()
}

fn trace_term(coefficient: Expr, adjoints: Vec<Index>) -> ColorTerm {
    ColorTerm::new(coefficient, vec![ColorFactor::Trace { adjoints }])
}

fn split_trace(coefficient: Expr, a: Vec<Index>, b: Vec<Index>) -> ColorTerm {
    ColorTerm::new(
        coefficient,
        vec![
            ColorFactor::Trace { adjoints: a },
            ColorFactor::Trace { adjoints: b },
        ],
    )
}

fn front_sign(slot: usize) -> i64 {
    if slot == 1 { -1 } else { 1 }
}

fn remove_shared<'a>(indices: &'a [Index; 3], shared: &Index) -> (&'a Index, &'a Index, i64) {
    match indices {
        [a, b, c] if a.same_leg(shared) => (b, c, 1),
        [a, b, c] if b.same_leg(shared) => (a, c, -1),
        [a, b, c] => {
            assert!(c.same_leg(shared), "shared leg is present");
            (a, b, 1)
        }
    }
}

fn without(term: &ColorTerm, removed: &[usize]) -> Vec<ColorFactor> {
    term.factors
        .iter()
        .enumerate()
        .filter(|(i, _)| !removed.contains(i))
        .map(|(_, factor)| factor.clone())
        .collect()
}

fn expand(
    term: &ColorTerm,
    removed: &[usize],
    replacements: impl IntoIterator<Item = ColorTerm>,
) -> Vec<ColorTerm> {
    let base = without(term, removed);
    replacements
        .into_iter()
        .map(|replacement| {
            let mut factors = base.clone();
            factors.extend(replacement.factors);
            ColorTerm::new(
                Expr::mul([term.coefficient.clone(), replacement.coefficient]),
                factors,
            )
        })
        .collect()
}

fn contract_omegas(term: &ColorTerm) -> Option<Vec<ColorTerm>> {
    for (first, factor) in term.factors.iter().enumerate() {
        let ColorFactor::Omega { left, right } = factor else {
            continue;
        };
        if left.same_leg(right) {
            return Some(Vec::new());
        }
        for (second, factor) in term.factors.iter().enumerate().skip(first + 1) {
            for (shared, free, sign) in [(left, right, 1), (right, left, -1)] {
                if let Some((other, parity)) = omega_at(factor, shared) {
                    // Σₓ Ωₓᵢ Ωₓⱼ = δᵢⱼ.
                    return Some(expand(
                        term,
                        &[first, second],
                        [ColorTerm::new(
                            Expr::integer(sign * parity),
                            vec![delta_factor(free.clone(), other.clone())],
                        )],
                    ));
                }
            }
        }
    }
    for (generator, factor) in term.factors.iter().enumerate() {
        let ColorFactor::Generator { adjoint, row, col } = factor else {
            continue;
        };
        for (first, factor) in term.factors.iter().enumerate() {
            let Some((i, left_sign)) = omega_at(factor, row) else {
                continue;
            };
            for (second, factor) in term.factors.iter().enumerate() {
                if first != second
                    && let Some((j, right_sign)) = omega_at(factor, col)
                {
                    // Ω T Ω = Tᵀ; the first Ω currently has its contracted leg first.
                    return Some(expand(
                        term,
                        &[generator, first, second],
                        [ColorTerm::new(
                            Expr::integer(-left_sign * right_sign),
                            vec![ColorFactor::Generator {
                                adjoint: adjoint.clone(),
                                row: j.clone(),
                                col: i.clone(),
                            }],
                        )],
                    ));
                }
            }
        }
    }
    None
}

fn omega_at<'a>(factor: &'a ColorFactor, shared: &Index) -> Option<(&'a Index, i64)> {
    match factor {
        ColorFactor::Omega { left, right } if left.same_leg(shared) => Some((right, 1)),
        ColorFactor::Omega { left, right } if right.same_leg(shared) => Some((left, -1)),
        _ => None,
    }
}

fn close_generator_trace(term: &ColorTerm) -> Option<Vec<ColorTerm>> {
    for (slot, factor) in term.factors.iter().enumerate() {
        let ColorFactor::Generator { adjoint, row, col } = factor else {
            continue;
        };
        let mut current = col;
        let mut slots = vec![slot];
        let mut word = vec![adjoint.clone()];
        while !row.same_leg(current) {
            let Some((next, adjoint, col)) = term.factors.iter().enumerate().find_map(|(i, f)| {
                if let ColorFactor::Generator { adjoint, row, col } = f
                    && row.same_leg(current)
                    && !slots.contains(&i)
                {
                    Some((i, adjoint, col))
                } else {
                    None
                }
            }) else {
                break;
            };
            slots.push(next);
            word.push(adjoint.clone());
            current = col;
        }
        if row.same_leg(current) {
            return Some(expand(term, &slots, [ColorTerm::trace(word)]));
        }
    }
    None
}

fn canonical_trace(word: &mut [Index], transpose_odd: bool) -> i64 {
    fn rotate_to_minimum(word: &mut [Index]) {
        let at = (1..word.len()).fold(0, |best, next| {
            let rotation = |i| word[i..].iter().chain(&word[..i]);
            if rotation(next).cmp(rotation(best)).is_lt() {
                next
            } else {
                best
            }
        });
        word.rotate_left(at);
    }
    rotate_to_minimum(word);
    if !transpose_odd {
        return 1;
    }
    let mut reversed: Vec<_> = word.iter().rev().cloned().collect();
    rotate_to_minimum(&mut reversed);
    let parity = if word.len().is_multiple_of(2) { 1 } else { -1 };
    match reversed.as_slice().cmp(word) {
        std::cmp::Ordering::Less => {
            word.clone_from_slice(&reversed);
            parity
        }
        std::cmp::Ordering::Equal if parity < 0 => 0,
        _ => 1,
    }
}
