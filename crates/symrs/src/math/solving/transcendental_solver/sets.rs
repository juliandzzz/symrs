use std::cmp::Ordering;

use crate::math::{PredicateDecision, is_exact_integer};
use symrs_core::{Expr, Symbol};

use super::exact::{compare, condition_truth, divide, reality, subtract};
use super::polynomial::Affine;

/// Domain of a symbolic set or the bound parameter of an image.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetDomain {
    /// All finite complex values.
    Complex,
    /// All finite real values.
    Reals,
    /// All integers, positive, negative, and zero.
    Integers,
}

/// A symbolic subset of the complex plane. Conditions on element and image
/// expressions are requirements, not additional solutions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SymbolicSet {
    Empty,
    Finite(Vec<Expr>),
    /// A real interval. `None` represents an unbounded endpoint.
    Interval {
        lower: Option<Expr>,
        upper: Option<Expr>,
        left_open: bool,
        right_open: bool,
    },
    /// Values of `expr` over `domain`, with `param` bound only in the image.
    ImageSet {
        param: Symbol,
        expr: Expr,
        domain: SetDomain,
    },
    /// Joint image of independent integer indices (e.g. nested exponentials).
    MultiImageSet {
        params: Vec<Symbol>,
        expr: Expr,
    },
    Domain(SetDomain),
    Union(Vec<SymbolicSet>),
    Intersection(Vec<SymbolicSet>),
    /// Relative complement: `universe` minus `excluded`.
    Complement {
        universe: Box<SymbolicSet>,
        excluded: Box<SymbolicSet>,
    },
}

impl SymbolicSet {
    /// Binds every independent integer parameter, collapsing point images.
    #[must_use]
    pub fn integer_image(mut params: Vec<Symbol>, expr: Expr) -> Self {
        params.retain(|p| expr.contains_symbol(p));
        match params.as_slice() {
            [] => Self::finite([expr]),
            [param] => Self::ImageSet {
                param: param.clone(),
                expr,
                domain: SetDomain::Integers,
            },
            _ => Self::MultiImageSet { params, expr },
        }
    }

    pub(super) fn into_families(
        self,
    ) -> Result<Vec<(Vec<Symbol>, Expr)>, super::TranscendentalSolveError> {
        let mut families = Vec::new();
        let mut stack = vec![self];
        while let Some(set) = stack.pop() {
            symrs_core::check_cancelled()?;
            match set {
                Self::Empty => {}
                Self::Finite(points) => {
                    families.extend(points.into_iter().map(|p| (Vec::new(), p)))
                }
                Self::Union(sets) => stack.extend(sets.into_iter().rev()),
                Self::ImageSet {
                    param,
                    expr,
                    domain: SetDomain::Integers,
                } => families.push((vec![param], expr)),
                Self::MultiImageSet { params, expr } => families.push((params, expr)),
                _ => return Err(super::TranscendentalSolveError::UndeterminedDomain),
            }
        }
        Ok(families)
    }

    /// Constructs a finite set with deterministic order and structural deduplication.
    #[must_use]
    pub fn finite(values: impl IntoIterator<Item = Expr>) -> Self {
        let mut values: Vec<_> = values.into_iter().collect();
        values.sort_unstable();
        values.dedup();
        if values.is_empty() {
            Self::Empty
        } else {
            Self::Finite(values)
        }
    }

    /// Returns the union, merging finite members without assuming symbolic identities.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        let mut sets = Vec::new();
        let mut points = Vec::new();
        collect_union(self, &mut sets, &mut points);
        collect_union(other, &mut sets, &mut points);
        if sets.contains(&Self::Domain(SetDomain::Complex)) {
            return Self::Domain(SetDomain::Complex);
        }
        if !points.is_empty() {
            sets.push(Self::finite(points));
        }
        match sets.len() {
            0 => Self::Empty,
            1 => sets.pop().expect("one set"),
            _ => Self::Union(sets),
        }
    }

    /// Returns the intersection, retaining an explicit intersection if needed.
    #[must_use]
    pub fn intersection(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (&self, &other) {
            (Self::Empty, _) | (_, Self::Empty) => Self::Empty,
            (Self::Domain(SetDomain::Complex), _) => other,
            (_, Self::Domain(SetDomain::Complex)) => self,
            (Self::Finite(values), set) | (set, Self::Finite(values)) => {
                let retained = values
                    .iter()
                    .map(|value| set.contains(value).map(|keep| keep.then(|| value.clone())))
                    .collect::<Option<Vec<_>>>();
                match retained {
                    Some(values) => Self::finite(values.into_iter().flatten()),
                    None => Self::Intersection(vec![self, other]),
                }
            }
            _ => {
                if let Some(result) = intersect_intervals(&self, &other) {
                    return result;
                }
                let mut sets = Vec::new();
                for set in [self, other] {
                    match set {
                        Self::Intersection(parts) => sets.extend(parts),
                        set => sets.push(set),
                    }
                }
                Self::Intersection(sets)
            }
        }
    }

    /// Returns `self` minus `excluded`.
    #[must_use]
    pub fn complement(self, excluded: Self) -> Self {
        if self == excluded || self == Self::Empty || excluded == Self::Domain(SetDomain::Complex) {
            Self::Empty
        } else if excluded == Self::Empty {
            self
        } else {
            Self::Complement {
                universe: Box::new(self),
                excluded: Box::new(excluded),
            }
        }
    }

    /// Exact membership when decidable, or `None` for an unresolved value,
    /// image preimage, bound, or domain predicate.
    #[must_use]
    pub fn contains(&self, value: &Expr) -> Option<bool> {
        let possible = match self {
            Self::Empty => Some(false),
            Self::Finite(values) => any(values.iter().map(|point| {
                let equal = super::exact::zero_test(&subtract(value.clone(), point.clone()));
                tri_and(equal, defined(point))
            })),
            Self::Interval {
                lower,
                upper,
                left_open,
                right_open,
            } => {
                let above = lower.as_ref().map_or_else(
                    || reality(value),
                    |bound| {
                        tri_and(
                            defined(bound),
                            compare(value, bound).map(|order| {
                                order == Ordering::Greater
                                    || (!*left_open && order == Ordering::Equal)
                            }),
                        )
                    },
                );
                let below = upper.as_ref().map_or(Some(true), |bound| {
                    tri_and(
                        defined(bound),
                        compare(value, bound).map(|order| {
                            order == Ordering::Less || (!*right_open && order == Ordering::Equal)
                        }),
                    )
                });
                tri_and(above, below)
            }
            Self::ImageSet {
                param,
                expr,
                domain,
            } => {
                let affine = Affine::parse(expr, param)?;
                if super::exact::zero_test(&affine.slope)? {
                    tri_and(
                        compare(value, &affine.offset).map(|order| order == Ordering::Equal),
                        defined(expr),
                    )
                } else {
                    let preimage = divide(subtract(value.clone(), affine.offset), &affine.slope);
                    let image = super::substitute_value(expr, param, &preimage).ok()?;
                    tri_and(domain.contains(&preimage), defined(&image))
                }
            }
            Self::MultiImageSet { .. } => None,
            Self::Domain(domain) => domain.contains(value),
            Self::Union(sets) => any(sets.iter().map(|set| set.contains(value))),
            Self::Intersection(sets) => all(sets.iter().map(|set| set.contains(value))),
            Self::Complement { universe, excluded } => tri_and(
                universe.contains(value),
                excluded.contains(value).map(|contains| !contains),
            ),
        };
        tri_and(possible, defined(value))
    }
}

impl SetDomain {
    fn contains(self, value: &Expr) -> Option<bool> {
        match self {
            Self::Complex => Some(true),
            Self::Reals => reality(value),
            Self::Integers => match is_exact_integer(value) {
                PredicateDecision::True => Some(true),
                PredicateDecision::False => Some(false),
                PredicateDecision::Unknown => None,
            },
        }
    }
}

fn collect_union(set: SymbolicSet, sets: &mut Vec<SymbolicSet>, points: &mut Vec<Expr>) {
    match set {
        SymbolicSet::Empty => {}
        SymbolicSet::Finite(values) => points.extend(values),
        SymbolicSet::Union(parts) => {
            for part in parts {
                collect_union(part, sets, points);
            }
        }
        set if !sets.contains(&set) => sets.push(set),
        _ => {}
    }
}

fn intersect_intervals(left: &SymbolicSet, right: &SymbolicSet) -> Option<SymbolicSet> {
    use SymbolicSet::Interval;
    let Interval {
        lower: a,
        upper: b,
        left_open: ac,
        right_open: bc,
    } = left
    else {
        return None;
    };
    let Interval {
        lower: c,
        upper: d,
        left_open: cc,
        right_open: dc,
    } = right
    else {
        return None;
    };
    let (lower, left_open) = tighter_bound(a.as_ref(), *ac, c.as_ref(), *cc, Ordering::Greater)?;
    let (upper, right_open) = tighter_bound(b.as_ref(), *bc, d.as_ref(), *dc, Ordering::Less)?;
    if let (Some(lower), Some(upper)) = (lower, upper) {
        match compare(lower, upper)? {
            Ordering::Greater => return Some(SymbolicSet::Empty),
            Ordering::Equal if !left_open && !right_open => {
                return Some(SymbolicSet::finite([
                    lower.with_conditions(upper.domain_conditions().iter().cloned())
                ]));
            }
            Ordering::Equal => return Some(SymbolicSet::Empty),
            Ordering::Less => {}
        }
    }
    Some(Interval {
        lower: lower.cloned(),
        upper: upper.cloned(),
        left_open,
        right_open,
    })
}

fn tighter_bound<'a>(
    left: Option<&'a Expr>,
    left_open: bool,
    right: Option<&'a Expr>,
    right_open: bool,
    tighter: Ordering,
) -> Option<(Option<&'a Expr>, bool)> {
    match (left, right) {
        (Some(left), Some(right)) if left.domain_conditions() == right.domain_conditions() => {
            match compare(left, right)? {
                Ordering::Equal => Some((Some(left), left_open || right_open)),
                order if order == tighter => Some((Some(left), left_open)),
                _ => Some((Some(right), right_open)),
            }
        }
        (None, _) => Some((right, right.is_none() || right_open)),
        (_, None) => Some((left, left.is_none() || left_open)),
        _ => None,
    }
}

fn defined(value: &Expr) -> Option<bool> {
    all(value.domain_conditions().iter().map(condition_truth))
}

fn all(answers: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    any(answers.map(|answer| answer.map(|holds| !holds))).map(|fails| !fails)
}

fn tri_and(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

fn any(mut answers: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    let mut result = Some(false);
    for answer in &mut answers {
        match answer {
            Some(true) => return Some(true),
            None => result = None,
            Some(false) => {}
        }
    }
    result
}
