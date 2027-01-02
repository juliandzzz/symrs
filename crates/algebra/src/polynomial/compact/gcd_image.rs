//! Modular GCD images. A degree-preserving projection bounds the degree of
//! every integer divisor, even when the image acquires an accidental factor.
//! Interpolation only proposes coefficients; the integer caller verifies them.

use rayon::prelude::*;

use super::brown_grid::{self, GridPoint, interpolation_grid};
use super::zippel_samples::{
    GeometricRows, LeadingSequence, Points, SampleChunk, Samples, Slice, SparseLine,
    check_dense_table, eval, eval_sparse, interpolate_rows, monomial_value,
};
use super::{GcdLimits, PackedMonomial, PolynomialError, SmallInt, Term, Zp64};
use crate::modular::{
    KernelError,
    ff_kernel::{divide_remainder, trim},
    half_gcd::gcd_owned,
};

type Image = Vec<(PackedMonomial, u64)>;

#[derive(Debug)]
enum Failure {
    Unlucky,
    Workspace,
    MergeWork,
    Kernel(KernelError),
}

impl From<symrs_core::Cancelled> for Failure {
    fn from(error: symrs_core::Cancelled) -> Self {
        Self::Kernel(error.into())
    }
}

impl From<KernelError> for Failure {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}

use Failure::{Unlucky, Workspace};
type Trial<T> = Result<T, Failure>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Target {
    Gcd,
    LeftCofactor,
    RightCofactor,
}

impl Target {
    pub(super) fn select<T>(self, [left, right]: [T; 2]) -> Option<T> {
        match self {
            Self::Gcd => None,
            Self::LeftCofactor => Some(left),
            Self::RightCofactor => Some(right),
        }
    }
}

pub(super) struct Witness {
    pub bound: Bound,
    pub target: Target,
}

impl Witness {
    pub(super) fn rank(&self) -> u64 {
        self.bound.rank()
    }
}

pub(super) enum Bound {
    Total(u64),
    Partial(Vec<u32>),
}

impl Bound {
    pub(super) fn rank(&self) -> u64 {
        match self {
            Self::Total(degree) => *degree,
            Self::Partial(degrees) => degrees.iter().copied().map(u64::from).sum(),
        }
    }

    pub(super) fn attained(&self, candidate: &[Term]) -> bool {
        match self {
            Self::Total(degree) => {
                candidate.iter().map(|t| t.monomial.total_degree()).max() == Some(*degree)
            }
            Self::Partial(degrees) => partial_degrees(candidate, degrees.len()) == *degrees,
        }
    }
}

enum Request {
    Degree,
    Image,
}

#[derive(Clone, Debug)]
pub(super) struct GcdPlan {
    limits: GcdLimits,
    totals: [u64; 2],
    leading: [SmallInt; 2],
    small_pair: bool,
    leading_bound: SmallInt,
    left: Vec<u32>,
    right: Vec<u32>,
    axes: Vec<usize>,
    total_by_main: bool,
    strides: Vec<(usize, u32)>,
}

impl GcdPlan {
    pub(super) fn new(a: &[Term], b: &[Term], arity: usize, limits: GcdLimits) -> Self {
        let [first, second] = [a, b].map(|terms| {
            terms
                .iter()
                .max_by(|a, b| a.monomial.cmp_grlex(&b.monomial))
                .expect("nonzero primitive inputs")
        });
        let totals = (
            first.monomial.total_degree(),
            second.monomial.total_degree(),
        );
        let leading_bound = first.coefficient.gcd(&second.coefficient);
        let mut left = partial_degrees(a, arity);
        let mut right = partial_degrees(b, arity);
        let mut axes: Vec<_> = (0..left.len())
            .filter(|&i| left[i].min(right[i]) != 0)
            .collect();
        // Deflate sparse power substitutions before building bivariate rows.
        // Substitution x -> x^s preserves univariate Bezout identities over
        // the other variables' fraction field and leaves content unchanged.
        let mut strides = Vec::new();
        if axes.len() > 1 {
            for &axis in &axes {
                if left[axis].max(right[axis]) as usize <= a.len() + b.len() {
                    continue;
                }
                let mut step = 0;
                for term in a.iter().chain(b) {
                    let mut e = term.monomial.exponent(axis);
                    while e != 0 {
                        (step, e) = (e, step % e);
                    }
                    if step == 1 {
                        break;
                    }
                }
                if step > 1 {
                    left[axis] /= step;
                    right[axis] /= step;
                    strides.push((axis, step));
                }
            }
        }
        // If deg_x A = deg A, additivity forces the same equality for
        // every factor of A. One projection then certifies *total* degree.
        let total = |i: usize| {
            strides.is_empty()
                && (u64::from(left[i]) == totals.0 || u64::from(right[i]) == totals.1)
        };
        // deg(gamma) is bounded by the smaller of the two x-leading
        // degrees. Penalize that many extra interpolation nodes, but do
        // not trade a cheap main variable for an enormous sparse one.
        if axes.iter().copied().any(total) {
            axes.sort_by_key(|&i| (!total(i), left[i].max(right[i])));
        } else if axes.len() > 1 {
            axes.sort_by_cached_key(|&i| {
                let step = strides
                    .iter()
                    .find(|&&(j, _)| i == j)
                    .map_or(1, |&(_, s)| s);
                let lc = |terms: &[Term], d: u32| {
                    let exponent = d * step;
                    terms
                        .iter()
                        .filter(|t| t.monomial.exponent(i) == exponent)
                        .map(|t| t.monomial.total_degree() - u64::from(exponent))
                        .max()
                        .unwrap_or(0)
                };
                let degree = left[i].max(right[i]);
                let extra = lc(a, left[i]).min(lc(b, right[i]));
                let sparse = degree as usize > (a.len() + b.len()).saturating_mul(32);
                (sparse, extra.saturating_add(u64::from(degree)), extra)
            });
        }
        let total_by_main = axes.first().is_some_and(|&i| total(i));
        Self {
            limits,
            totals: [totals.0, totals.1],
            leading: [first.coefficient.clone(), second.coefficient.clone()],
            small_pair: a.len() + b.len() <= 64,
            leading_bound,
            left,
            right,
            axes,
            total_by_main,
            strides,
        }
    }

    // The rank of a factor is additive for either form of the witness.
    // Use only integer degrees, not modular support: CRT workers must pick
    // the same target even if a coefficient vanishes at one prime.
    fn target(&self, bound: &Bound, degree: u32) -> Target {
        let rank = bound.rank();
        if self.axes.len() < 2 || rank == 0 || (degree < 4 && self.small_pair) {
            return Target::Gcd;
        }
        let main = self.axes[0];
        let cost = |rank: u64, x: u32| (u128::from(rank) + 1) * (u128::from(x) + 1);
        let gcd_cost = cost(rank, degree);
        [
            (0, &self.left, Target::LeftCofactor),
            (1, &self.right, Target::RightCofactor),
        ]
        .into_iter()
        .filter_map(|(i, degrees, target)| {
            let input_rank = match bound {
                Bound::Total(_) => self.totals[i],
                Bound::Partial(_) => degrees.iter().copied().map(u64::from).sum(),
            };
            let rank = input_rank - rank;
            let x = degrees[main] - degree;
            let work = cost(rank, x);
            // Among worthwhile quotients, retaining the Brown simplex beats
            // saving a main-variable power but requiring sparse Zippel lifts.
            let loses_simplex = self.total_by_main && u64::from(x) != rank;
            (2 * work < gcd_cost).then_some(((loses_simplex, work), target))
        })
        .min_by_key(|&(key, _)| key)
        .map_or(Target::Gcd, |(_, target)| target)
    }

    fn scale(&self, target: Target, field: Zp64) -> u64 {
        target
            .select([&self.leading[0], &self.leading[1]])
            .unwrap_or(&self.leading_bound)
            .reduce_zp64(field)
    }

    pub(super) fn gcd_image(
        &self,
        pair: [&[Term]; 2],
        field: Zp64,
        attempt: u64,
    ) -> Result<Option<(Witness, Image)>, PolynomialError> {
        symrs_core::check_cancelled()?;
        if attempt >= self.limits.max_primes as u64 {
            return Err(PolynomialError::ResourceLimit(format!(
                "modular GCD exhausted {} prime attempts",
                self.limits.max_primes
            )));
        }
        if self.leading_bound.reduce_zp64(field) == 0 {
            return Ok(None);
        }
        let Some((bound, mut terms)) = self.compute(pair, field, attempt, Request::Image)? else {
            return Ok(None);
        };
        if bound.rank() == 0 {
            terms.clear();
        } else {
            let Some((_, leading)) = terms.iter().max_by(|a, b| a.0.cmp_grlex(&b.0)) else {
                return Ok(None);
            };
            let scale_bound = self.scale(bound.target, field);
            if scale_bound == 0 {
                return Ok(None);
            }
            let scale = field
                .div(scale_bound, *leading)
                .expect("nonzero leading term");
            for (_, c) in &mut terms {
                *c = field.mul(*c, scale);
            }
            terms.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        }
        Ok(Some((bound, terms)))
    }

    // Workers propose residues, not proofs. Reconstruct the degree witness
    // from the original inputs without repeating multivariate interpolation.
    pub(super) fn check_image(
        &self,
        pair: [&[Term]; 2],
        field: Zp64,
        attempt: u64,
        degree: u64,
        terms: &[(PackedMonomial, u64)],
    ) -> Result<Option<Witness>, PolynomialError> {
        let lead = self.leading_bound.reduce_zp64(field);
        if lead == 0
            || attempt >= self.limits.max_primes as u64
            || (degree == 0) != terms.is_empty()
            || terms.iter().any(|(m, c)| {
                m.exponents().len() != self.left.len() || *c == 0 || *c >= field.characteristic()
            })
            || terms.windows(2).any(|p| p[0].0 <= p[1].0)
        {
            return Ok(None);
        }
        let Some((mut bound, _)) = self.compute(pair, field, attempt, Request::Degree)? else {
            return Ok(None);
        };
        // A Brown grid may have replaced an unlucky initial projection.
        if degree < bound.rank() && self.total_by_main {
            let Some((corrected, _)) = self.compute(pair, field, attempt, Request::Image)? else {
                return Ok(None);
            };
            bound = corrected;
        }
        let scale = self.scale(bound.target, field);
        Ok((degree == bound.rank()
            && terms
                .iter()
                .max_by(|a, b| a.0.cmp_grlex(&b.0))
                .is_none_or(|(_, c)| *c == scale))
        .then_some(bound))
    }

    fn compute(
        &self,
        pair: [&[Term]; 2],
        field: Zp64,
        attempt: u64,
        request: Request,
    ) -> Result<Option<(Witness, Image)>, PolynomialError> {
        let (mut bound, mut image) = match self.interpolate(pair, field, attempt, request) {
            Ok(result) => result,
            Err(Unlucky) => {
                symrs_core::check_cancelled()?;
                return Ok(None);
            }
            Err(Failure::Kernel(KernelError::Cancelled(e))) => return Err(e.into()),
            Err(Failure::Kernel(e)) => return Err(PolynomialError::ResourceLimit(e.to_string())),
            Err(Failure::MergeWork) => {
                return Err(PolynomialError::ResourceLimit(format!(
                    "modular GCD sparse remainder exceeds {} merged terms",
                    self.limits.max_sparse_merge_work
                )));
            }
            Err(Workspace) => {
                return Err(PolynomialError::ResourceLimit(format!(
                    "modular GCD interpolation workspace unavailable (byte budget: {})",
                    self.limits.max_interpolation_bytes
                )));
            }
        };
        if !self.strides.is_empty() {
            let Bound::Partial(degrees) = &mut bound.bound else {
                unreachable!("deflation requires per-axis bounds")
            };
            for &(i, step) in &self.strides {
                degrees[i] *= step;
            }
            for (monomial, _) in &mut image {
                let mut e: Vec<_> = monomial.exponents().collect();
                for &(i, step) in &self.strides {
                    let Some(power) = e[i].checked_mul(step) else {
                        return Ok(None);
                    };
                    e[i] = power;
                }
                *monomial = PackedMonomial::new(&e);
            }
        }
        Ok(Some((bound, image)))
    }

    fn interpolate(
        &self,
        [a, b]: [&[Term]; 2],
        field: Zp64,
        attempt: u64,
        request: Request,
    ) -> Trial<(Witness, Image)> {
        let Some(&main) = self.axes.first() else {
            return Ok((
                Witness {
                    bound: Bound::Total(0),
                    target: Target::Gcd,
                },
                Vec::new(),
            ));
        };
        let mut random = Points::new(field, attempt);
        let origin = random.vector(self.left.len());
        let inputs = Inputs {
            field,
            left: FieldPoly::new(field, a, &self.left, &self.strides)?,
            right: FieldPoly::new(field, b, &self.right, &self.strides)?,
            main,
            limits: self.limits,
        };
        let mut first = inputs.project_gcd(main, &origin)?;
        let degree = first.last().ok_or(Unlucky)?.0 as usize;
        let mut axes = self.axes[1..].to_vec();
        let bound = if self.total_by_main {
            if degree == 0 {
                return Ok((
                    Witness {
                        bound: Bound::Total(0),
                        target: Target::Gcd,
                    },
                    Vec::new(),
                ));
            }
            Bound::Total(degree as u64)
        } else {
            // A factor independent of x disappears in a univariate x image.
            // In the non-monic case certify every shared axis separately.
            let mut degrees = vec![0; self.left.len()];
            degrees[main] = degree as u32;
            for &axis in &axes {
                symrs_core::check_cancelled()?;
                degrees[axis] = inputs.project_gcd(axis, &origin)?.last().ok_or(Unlucky)?.0;
            }
            axes.retain(|&i| degrees[i] != 0);
            Bound::Partial(degrees)
        };
        let target = self.target(&bound, degree as u32);
        let mut witness = Witness { bound, target };
        if matches!(request, Request::Degree) || witness.rank() == 0 {
            return Ok((witness, Vec::new()));
        }
        let source = target.select([&inputs.left, &inputs.right]);
        let total = target
            .select(self.totals)
            .map_or(degree as u64, |d| d - degree as u64);
        let widths: Vec<_> = (0..self.left.len())
            .map(|i| match &witness.bound {
                Bound::Total(_) => source
                    .map_or(self.left[i].min(self.right[i]), |s| s.degrees[i])
                    .min(total.min(u64::from(u32::MAX)) as u32),
                Bound::Partial(ds) => source.map_or(ds[i], |s| s.degrees[i] - ds[i]),
            })
            .collect();
        let projection = Projection {
            target,
            gcd_degree: degree as u32,
            widths,
        };
        if source.is_some() {
            // A cofactor can depend on axes absent from the other input.
            axes = (0..self.left.len())
                .filter(|&i| i != main && projection.widths[i] != 0)
                .collect();
        }
        let target_degree = source.map_or(degree, |s| s.degrees[main] as usize - degree);
        // A monic, total-degree projection admits the smaller Newton simplex
        // for either target. Otherwise Zippel restores the missing content.
        if !axes.is_empty()
            && self.total_by_main
            && total == target_degree as u64
            && inputs.left.dense_line_len(main, self.limits).is_some()
            && inputs.right.dense_line_len(main, self.limits).is_some()
        {
            let dense_axes: Vec<_> = (0..self.left.len())
                .rev()
                .filter(|&i| i != main)
                .map(|i| (i, projection.widths[i] as usize))
                .collect();
            let row_bytes = target_degree
                .checked_add(1)
                .ok_or(Workspace)?
                .saturating_mul(size_of::<u64>())
                .saturating_add(dense_axes.len().saturating_mul(2 * size_of::<usize>()))
                .saturating_add(size_of::<GridPoint>());
            let crossover = a
                .len()
                .saturating_add(b.len())
                .min(self.limits.max_interpolation_bytes / row_bytes);
            if let Some(grid) = interpolation_grid(&dense_axes, target_degree, crossover) {
                let (d, terms) =
                    inputs.brown(&origin, &dense_axes, grid, target_degree, &projection)?;
                if target == Target::Gcd {
                    witness.bound = Bound::Total(d as u64);
                }
                return Ok((witness, terms));
            }
        }
        if let Some(input) = source {
            let numerator = input.sparse_line(field, &origin, main).ok_or(Unlucky)?;
            first = cofactor(field, &numerator, &first, self.limits)?;
        }
        if axes.is_empty() {
            let mut powers = vec![0; self.left.len()];
            let terms = first
                .into_iter()
                .map(|(i, c)| {
                    powers[main] = i;
                    (PackedMonomial::new(&powers), c)
                })
                .collect();
            return Ok((witness, terms));
        }
        let terms = inputs.zippel(&axes, &origin, &mut random, first, &projection)?;
        Ok((witness, terms))
    }
}

fn partial_degrees(poly: &[Term], arity: usize) -> Vec<u32> {
    let mut degrees = vec![0u32; arity];
    for term in poly {
        for (d, e) in degrees.iter_mut().zip(term.monomial.exponents()) {
            *d = (*d).max(e);
        }
    }
    degrees
}

struct Projection {
    target: Target,
    gcd_degree: u32,
    widths: Vec<u32>,
}

struct Inputs<'a> {
    field: Zp64,
    left: FieldPoly<'a>,
    right: FieldPoly<'a>,
    main: usize,
    limits: GcdLimits,
}

struct FieldPoly<'a> {
    degrees: &'a [u32],
    powers: Vec<u32>,
    values: Vec<u64>,
}

impl<'a> FieldPoly<'a> {
    fn new(
        field: Zp64,
        poly: &[Term],
        degrees: &'a [u32],
        strides: &[(usize, u32)],
    ) -> Trial<Self> {
        let mut powers = Vec::new();
        powers
            .try_reserve_exact(poly.len().checked_mul(degrees.len()).ok_or(Workspace)?)
            .map_err(|_| Workspace)?;
        let mut values = Vec::with_capacity(poly.len());
        for term in poly {
            symrs_core::check_cancelled()?;
            let value = term.coefficient.reduce_zp64(field);
            if value != 0 {
                powers.extend(term.monomial.exponents());
                values.push(value);
            }
        }
        for &(axis, step) in strides {
            for row in powers.chunks_exact_mut(degrees.len()) {
                row[axis] /= step;
            }
        }
        Ok(Self {
            degrees,
            powers,
            values,
        })
    }

    fn sparse_line(&self, field: Zp64, point: &[u64], axis: usize) -> Option<SparseLine> {
        let mut point = point.to_vec();
        point[axis] = 1;
        let mut line: SparseLine = self
            .powers
            .chunks_exact(point.len())
            .zip(&self.values)
            .map(|(row, &c)| (row[axis], field.mul(c, monomial_value(field, row, &point))))
            .collect();
        combine(field, &mut line);
        (line.last()?.0 == self.degrees[axis]).then_some(line)
    }

    fn projection_work(&self) -> usize {
        self.powers.len() + self.values.len()
    }

    fn row(&self, i: usize) -> &[u32] {
        let n = self.degrees.len();
        &self.powers[i * n..][..n]
    }

    // Dense univariate projections are profitable only when their input
    // support can pay for them. Large gaps use sparse Euclidean rows.
    fn dense_line_len(&self, x: usize, limits: GcdLimits) -> Option<usize> {
        let len = (self.degrees[x] as usize).checked_add(1)?;
        (len <= self.values.len().saturating_mul(32)
            && len.checked_mul(size_of::<u64>())? <= limits.max_interpolation_bytes / 4)
            .then_some(len)
    }

    fn dense_line(&self, field: Zp64, point: &[u64], x: usize, len: usize) -> Vec<u64> {
        let mut result = vec![0; len];
        let tables: Vec<_> = point
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != x)
            .map(|(i, &v)| {
                let powers = if self.degrees[i] as usize <= self.values.len() {
                    let mut powers = vec![1; self.degrees[i] as usize + 1];
                    for e in 1..powers.len() {
                        powers[e] = field.mul(powers[e - 1], v);
                    }
                    powers
                } else {
                    Vec::new()
                };
                (i, powers)
            })
            .collect();
        for (row, &coefficient) in self.powers.chunks_exact(point.len()).zip(&self.values) {
            let mut value = coefficient;
            for (i, powers) in &tables {
                let e = row[*i];
                if e != 0 {
                    let factor = powers
                        .get(e as usize)
                        .copied()
                        .unwrap_or_else(|| field.pow(point[*i], u64::from(e)));
                    value = field.mul(value, factor);
                }
            }
            let index = row[x] as usize;
            result[index] = field.add(result[index], value);
        }
        result
    }
}

impl Inputs<'_> {
    fn project_gcd(&self, axis: usize, point: &[u64]) -> Trial<SparseLine> {
        symrs_core::check_cancelled()?;
        let field = self.field;
        if let (Some(m), Some(n)) = (
            self.left.dense_line_len(axis, self.limits),
            self.right.dense_line_len(axis, self.limits),
        ) {
            let a = self.left.dense_line(field, point, axis, m);
            let b = self.right.dense_line(field, point, axis, n);
            if a.last() == Some(&0) || b.last() == Some(&0) {
                return Err(Unlucky);
            }
            return dense_gcd(field, a, b);
        }
        let a = self.left.sparse_line(field, point, axis).ok_or(Unlucky)?;
        let b = self.right.sparse_line(field, point, axis).ok_or(Unlucky)?;
        sparse_gcd(field, a, b, self.limits)
    }
}

struct Rows(Vec<(u32, SparseLine)>);

impl Rows {
    fn leading(&self) -> &SparseLine {
        &self.0.last().expect("nonempty projection").1
    }

    fn content(&self, field: Zp64, limits: GcdLimits) -> Trial<SparseLine> {
        // Include the first row in monic normalization: its content can
        // itself be a nonmonic polynomial when there is just one x-power.
        let mut gcd = SparseLine::new();
        for (_, row) in self.0.iter().rev() {
            if gcd.last().is_some_and(|t| t.0 == 0) {
                break;
            }
            gcd = sparse_gcd(field, gcd, row.clone(), limits)?;
        }
        Ok(gcd)
    }
}

// Each lane is a consecutive y-point. Share its powers across the x-rows
// of both inputs, not across unrelated geometric probes. Only the current
// tile is live; a sparse exponent gap must never size the scratch table.
struct ProbeBlock<'a> {
    field: Zp64,
    inputs: [&'a Rows; 2],
    width: usize,
    powers: Vec<u64>,
    values: Vec<u64>,
}

impl<'a> ProbeBlock<'a> {
    fn new(field: Zp64, inputs: [&'a Rows; 2], count: usize, bytes: usize) -> Trial<Self> {
        const LANES: usize = 32;
        let rows = inputs[0]
            .0
            .len()
            .checked_add(inputs[1].0.len())
            .ok_or(Workspace)?;
        let mut degree = 0;
        let mut terms = 0usize;
        for (_, line) in inputs.iter().flat_map(|input| &input.0) {
            degree = degree.max(line.last().ok_or(Unlucky)?.0 as usize);
            terms = terms.checked_add(line.len()).ok_or(Workspace)?;
        }
        let depth = degree.min(terms);
        let stride = rows.checked_add(depth).ok_or(Workspace)?;
        let lanes = count.min(LANES).min(bytes / size_of::<u64>() / stride);
        let lanes = if lanes >= 4 && depth != 0 { lanes } else { 0 };
        let allocate = |len| -> Trial<Vec<u64>> {
            let mut buffer = Vec::new();
            buffer.try_reserve_exact(len).map_err(|_| Workspace)?;
            buffer.resize(len, 0);
            Ok(buffer)
        };
        Ok(Self {
            field,
            inputs,
            width: lanes.max(1),
            powers: allocate(depth * lanes)?,
            values: allocate(rows * lanes)?,
        })
    }

    fn fill(&mut self, start: u64, count: usize) -> Trial<()> {
        if self.values.is_empty() {
            return Ok(());
        }
        let field = self.field;
        let mut powers = self.powers.chunks_exact_mut(self.width);
        let points = &mut powers.next().expect("positive depth")[..count];
        for (i, value) in points.iter_mut().enumerate() {
            *value = field.add(start, i as u64);
        }
        let mut prior = &points[..];
        for power in powers {
            symrs_core::check_cancelled()?;
            for ((dst, &value), &v) in power.iter_mut().zip(prior).zip(points.iter()) {
                *dst = field.mul(value, v);
            }
            prior = &power[..count];
        }
        let rows = self.inputs.iter().flat_map(|input| &input.0);
        let depth = self.powers.len() / self.width;
        for ((_, row), values) in rows.zip(self.values.chunks_exact_mut(self.width)) {
            symrs_core::check_cancelled()?;
            let out = &mut values[..count];
            out.fill(0);
            for &(e, c) in row {
                if e == 0 {
                    out.fill(c);
                } else if e as usize <= depth {
                    let offset = (e as usize - 1) * self.width;
                    field.vec_fma_mod(out, &self.powers[offset..offset + count], c);
                } else {
                    for (dst, &v) in out.iter_mut().zip(&self.powers) {
                        *dst = field.add(*dst, field.mul(c, field.pow(v, u64::from(e))));
                    }
                }
            }
        }
        Ok(())
    }

    fn lines(&self, v: u64, lane: usize) -> Option<[SparseLine; 2]> {
        let mut i = lane;
        let lines = self.inputs.map(|input| {
            input
                .0
                .iter()
                .filter_map(|(e, row)| {
                    let value = if self.values.is_empty() {
                        eval_sparse(self.field, row, v)
                    } else {
                        let value = self.values[i];
                        i += self.width;
                        value
                    };
                    (value != 0).then_some((*e, value))
                })
                .collect::<SparseLine>()
        });
        for (line, input) in lines.iter().zip(self.inputs) {
            if line.last()?.0 != input.0.last()?.0 {
                return None;
            }
        }
        Some(lines)
    }

    fn sample(
        &mut self,
        origin: u64,
        gamma: &[(u32, u64)],
        powers: &[u32],
        projection: &Projection,
        limits: GcdLimits,
        result: &mut [Vec<u64>],
    ) -> Trial<Vec<u64>> {
        let field = self.field;
        let target = projection.target;
        let n = result[0].len();
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(n).map_err(|_| Workspace)?;
        let expected = projection.gcd_degree;
        let mut excess = 0;
        let mut offset = 0;
        while nodes.len() < n && offset < field.characteristic() {
            let start = field.add(origin, offset);
            let count = (field.characteristic() - offset)
                .min(self.width as u64)
                .min((n - nodes.len()) as u64) as usize;
            self.fill(start, count)?;
            offset += count as u64;
            for lane in 0..count {
                symrs_core::check_cancelled()?;
                let v = field.add(start, lane as u64);
                let Some([left, right]) = self.lines(v, lane) else {
                    continue;
                };
                let numerator = target
                    .select([&left, &right])
                    .map(|line| line[line.partition_point(|&(e, _)| e < expected)..].to_vec());
                let mut image = sparse_gcd(field, left, right, limits)?;
                let degree = image.last().ok_or(Unlucky)?.0;
                if degree < expected {
                    return Err(Unlucky);
                }
                if degree > expected {
                    excess += 1;
                    if excess > n {
                        return Err(Unlucky);
                    }
                    continue;
                }
                let lc = if let Some(numerator) = numerator {
                    image = cofactor(field, &numerator, &image, limits)?;
                    1
                } else {
                    eval_sparse(field, gamma, v)
                };
                let mut values = image.into_iter().peekable();
                for (row, &power) in result.iter_mut().zip(powers) {
                    if let Some((_, c)) = values.next_if(|&(e, _)| e == power) {
                        row[nodes.len()] = field.mul(lc, c);
                    }
                }
                if values.next().is_some() {
                    return Err(Unlucky);
                }
                nodes.push(v);
            }
        }
        if nodes.len() != n {
            return Err(Unlucky);
        }
        Ok(nodes)
    }
}

fn combine(field: Zp64, terms: &mut SparseLine) {
    terms.sort_unstable_by_key(|&(e, _)| e);
    let mut end = 0;
    for i in 0..terms.len() {
        let (e, c) = terms[i];
        if end != 0 && terms[end - 1].0 == e {
            terms[end - 1].1 = field.add(terms[end - 1].1, c);
        } else {
            terms[end] = (e, c);
            end += 1;
        }
    }
    terms.truncate(end);
    terms.retain(|&(_, c)| c != 0);
}

// Count the copied frontier, not just quotient terms: even a three-term
// divisor can create a growing dense tail at every subtraction.
const DENSE_REMAINDER_WORK: u64 = 128 << 20;

fn dense_remainder_gcd(field: Zp64, a: &SparseLine, b: &SparseLine) -> Trial<SparseLine> {
    let dense = |p: &SparseLine| {
        let mut row = vec![0; p.last().unwrap().0 as usize + 1];
        for &(e, c) in p {
            row[e as usize] = c;
        }
        row
    };
    dense_gcd(field, dense(a), dense(b))
}

fn dense_gcd(field: Zp64, a: Vec<u64>, b: Vec<u64>) -> Trial<SparseLine> {
    Ok(gcd_owned(field, a, b)?
        .iter()
        .enumerate()
        .filter_map(|(e, &c)| (c != 0).then_some((e as u32, c)))
        .collect())
}

fn sparse_gcd(
    field: Zp64,
    mut a: SparseLine,
    mut b: SparseLine,
    limits: GcdLimits,
) -> Trial<SparseLine> {
    let mut remaining = limits.max_sparse_merge_work;
    let mut scratch = Vec::new();
    while let Some(&(degree, leading)) = b.last() {
        symrs_core::check_cancelled()?;
        let inv = field.inv(leading).expect("nonzero leading term");
        if b.len() == 1 {
            a.truncate(a.partition_point(|&(e, _)| e < degree));
        } else if b.len() == 2 {
            // x^degree = ratio * x^low in the quotient ring. Jump
            // directly over a whole run of binomial cancellations.
            let (low, c) = b[0];
            let gap = degree - low;
            let ratio = field.neg(field.mul(c, inv));
            for (e, v) in &mut a {
                if *e >= degree {
                    let count = (*e - low) / gap;
                    *e -= count * gap;
                    *v = field.mul(*v, field.pow(ratio, u64::from(count)));
                }
            }
            combine(field, &mut a);
        } else {
            while let Some(&(e, c)) = a.last().filter(|&&(e, _)| e >= degree) {
                symrs_core::check_cancelled()?;
                let frontier = a.len().checked_add(b.len()).ok_or(Workspace)?;
                let can_densify = u64::from(e) * u64::from(degree) <= DENSE_REMAINDER_WORK
                    && u64::from(e)
                        < (limits.max_interpolation_bytes / 4 / size_of::<u64>()) as u64;
                if can_densify && (frontier > remaining || (e as usize) / 16 < frontier) {
                    return dense_remainder_gcd(field, &a, &b);
                }
                remaining = remaining.checked_sub(frontier).ok_or(Failure::MergeWork)?;
                if frontier > limits.max_interpolation_bytes / size_of::<(u32, u64)>() {
                    return Err(Workspace);
                }
                let offset = e - degree;
                let factor = field.mul(c, inv);
                scratch.clear();
                let mut i = 0;
                for &(power, value) in &b {
                    let key = offset + power;
                    while a[i].0 < key {
                        scratch.push(a[i]);
                        i += 1;
                    }
                    let old = if a[i].0 == key {
                        i += 1;
                        a[i - 1].1
                    } else {
                        0
                    };
                    let value = field.sub(old, field.mul(factor, value));
                    if value != 0 {
                        scratch.push((key, value));
                    }
                }
                std::mem::swap(&mut a, &mut scratch);
            }
        }
        std::mem::swap(&mut a, &mut b);
    }
    let inv = field.inv(a.last().unwrap().1).unwrap();
    for (_, v) in &mut a {
        *v = field.mul(*v, inv);
    }
    Ok(a)
}

// Divide only the leading band needed for the quotient. The divisor is a
// monic projected GCD, so the omitted remainder is known to vanish.
fn cofactor(
    field: Zp64,
    input: &SparseLine,
    gcd: &SparseLine,
    limits: GcdLimits,
) -> Trial<SparseLine> {
    let degree = gcd.last().ok_or(Unlucky)?.0;
    let highest = input
        .last()
        .ok_or(Unlucky)?
        .0
        .checked_sub(degree)
        .ok_or(Unlucky)?;
    let n = (highest as usize).checked_add(1).ok_or(Workspace)?;
    if n > limits.max_interpolation_bytes / size_of::<u64>() {
        return Err(Workspace);
    }
    check_dense_table(1, n).ok_or(Workspace)?;
    let mut head = vec![0; n];
    for &(e, c) in input.iter().rev().take_while(|&&(e, _)| e >= degree) {
        head[(e - degree) as usize] = c;
    }
    for i in (1..n).rev() {
        symrs_core::check_cancelled()?;
        let c = head[i];
        if c != 0 {
            for &(e, v) in gcd.iter().rev().skip(1) {
                let Some(j) = i.checked_sub((degree - e) as usize) else {
                    break;
                };
                head[j] = field.sub(head[j], field.mul(c, v));
            }
        }
    }
    Ok(head
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| (c != 0).then_some((i as u32, c)))
        .collect())
}

// Each stage contracts the contiguous children of every prefix exactly once.
// Branches share the prefix contractions above them in the evaluation tree.
struct Stage {
    ends: Vec<usize>,
    exponents: Vec<u32>,
}

impl Stage {
    fn evaluate(&self, field: Zp64, values: &[u64], point: u64) -> Vec<u64> {
        let mut result = Vec::with_capacity(self.ends.len());
        let mut start = 0;
        for &end in &self.ends {
            let mut value = values[start];
            let mut exponent = self.exponents[start];
            for (&power, &coefficient) in self.exponents[start + 1..end]
                .iter()
                .zip(&values[start + 1..end])
            {
                let gap = exponent - power;
                let factor = if gap == 1 {
                    point
                } else {
                    field.pow(point, u64::from(gap))
                };
                value = field.add(field.mul(value, factor), coefficient);
                exponent = power;
            }
            if exponent != 0 {
                value = field.mul(value, field.pow(point, u64::from(exponent)));
            }
            result.push(value);
            start = end;
        }
        result
    }
}

struct Tower {
    stages: Vec<Stage>,
    powers: Vec<u32>,
    degree: usize,
}

impl FieldPoly<'_> {
    fn tower(&self, main: usize, axes: &[(usize, usize)]) -> (Tower, Vec<u64>) {
        let mut rows: Vec<_> = (0..self.values.len()).collect();
        // CompactPoly is already in descending lex order. Move just the
        // main axis to the front, then contract the others in reverse order.
        if main != 0 {
            rows.sort_by_key(|&i| std::cmp::Reverse(self.row(i)[main]));
        }
        let values = rows.iter().map(|&i| self.values[i]).collect();
        let mut stages = Vec::with_capacity(axes.len());
        for &(axis, _) in axes {
            let exponents = rows.iter().map(|&i| self.row(i)[axis]).collect();
            let mut ends = Vec::new();
            let mut next = Vec::new();
            for (position, &index) in rows.iter().enumerate() {
                let row = self.row(index);
                if position == 0 || {
                    let prior = self.row(rows[position - 1]);
                    row[main] != prior[main] || row[..axis] != prior[..axis]
                } {
                    if position != 0 {
                        ends.push(position);
                    }
                    next.push(index);
                }
            }
            ends.push(rows.len());
            stages.push(Stage { ends, exponents });
            rows = next;
        }
        let powers = rows.into_iter().map(|i| self.row(i)[main]).collect();
        (
            Tower {
                stages,
                powers,
                degree: self.degrees[main] as usize,
            },
            values,
        )
    }
}

impl Tower {
    fn evaluate(&self, field: Zp64, depth: usize, values: &[u64], point: u64) -> Option<Vec<u64>> {
        let values = self.stages[depth].evaluate(field, values, point);
        if depth + 1 != self.stages.len() {
            return Some(values);
        }
        let mut row = vec![0; self.degree + 1];
        for (&e, &value) in self.powers.iter().zip(&values) {
            row[e as usize] = value;
        }
        (row[self.degree] != 0).then_some(row)
    }
}

struct Brown<'a> {
    projection: &'a Projection,
    field: Zp64,
    left: Tower,
    right: Tower,
    origins: Vec<u64>,
}

impl Brown<'_> {
    fn sample(
        &self,
        depth: usize,
        grid: &[GridPoint],
        a: &[u64],
        b: &[u64],
        parallel: bool,
    ) -> Trial<Vec<Vec<u64>>> {
        let branches: Vec<_> = grid
            .chunk_by(|x, y| x.offsets[depth] == y.offsets[depth])
            .collect();
        let split = parallel
            && branches.len() > 1
            && grid.len().saturating_mul(a.len() + b.len()) >= 64_000;
        let evaluate = |branch: &&[GridPoint]| {
            symrs_core::check_cancelled()?;
            let v = self
                .field
                .add(self.origins[depth], branch[0].offsets[depth] as u64);
            let a = self.left.evaluate(self.field, depth, a, v).ok_or(Unlucky)?;
            let b = self
                .right
                .evaluate(self.field, depth, b, v)
                .ok_or(Unlucky)?;
            if depth + 1 == self.origins.len() {
                let source = self.projection.target.select([&a, &b]).cloned();
                let gcd = gcd_owned(self.field, a, b)?;
                let row = if let Some(input) = source {
                    if gcd.len() != self.projection.gcd_degree as usize + 1 {
                        return Err(Unlucky);
                    }
                    quotient(self.field, input, &gcd)?
                } else {
                    gcd
                };
                return Ok(vec![row]);
            }
            self.sample(depth + 1, branch, &a, &b, parallel && !split)
        };
        let children: Vec<_> = if split {
            let active = symrs_core::ActiveCancellation::snapshot();
            branches
                .par_iter()
                .map(|branch| active.enter(|| evaluate(branch)))
                .collect::<Trial<_>>()?
        } else {
            branches.iter().map(evaluate).collect::<Trial<_>>()?
        };
        Ok(children.into_iter().flatten().collect())
    }
}

impl Inputs<'_> {
    fn brown(
        &self,
        origin: &[u64],
        axes: &[(usize, usize)],
        mut grid: Vec<GridPoint>,
        mut degree: usize,
        projection: &Projection,
    ) -> Trial<(usize, Image)> {
        let field = self.field;
        if axes
            .iter()
            .any(|&(_, bound)| bound as u64 >= field.characteristic())
        {
            return Err(Unlucky);
        }
        let (left, a) = self.left.tower(self.main, axes);
        let (right, b) = self.right.tower(self.main, axes);
        let mut evaluator = Brown {
            projection,
            field,
            left,
            right,
            origins: axes.iter().map(|&(i, _)| origin[i]).collect(),
        };
        let mut rows = loop {
            let rows = evaluator.sample(0, &grid, &a, &b, rayon::current_num_threads() > 1)?;
            let (index, row) = rows
                .iter()
                .enumerate()
                .min_by_key(|(_, row)| row.len())
                .ok_or(Unlucky)?;
            if row.len() == 1 && projection.target == Target::Gcd {
                return Ok((0, Vec::new()));
            }
            if rows.iter().all(|row| row.len() == degree + 1) {
                break rows;
            }
            // A smaller degree invalidates all prior data. Recenter the
            // smaller simplex on its witness; reject excess-degree grids.
            if row.len() > degree {
                return Err(Unlucky);
            }
            degree = row.len() - 1;
            for (v, &offset) in evaluator.origins.iter_mut().zip(&grid[index].offsets) {
                *v = field.add(*v, offset as u64);
            }
            grid.retain(|p| p.weight <= degree);
        };
        let mut inverse_deltas: Vec<u64> =
            (1..=axes.iter().map(|&(_, d)| d).max().ok_or(Unlucky)?)
                .map(|i| i as u64)
                .collect();
        field.batch_inv(&mut inverse_deltas).ok_or(Unlucky)?;
        brown_grid::interpolate(field, &grid, &evaluator.origins, &inverse_deltas, &mut rows)?;
        let mut image = Vec::new();
        let mut powers = vec![0; origin.len()];
        for (point, row) in grid.iter().zip(rows) {
            for (&(axis, _), &offset) in axes.iter().zip(&point.offsets) {
                powers[axis] = offset as u32;
            }
            for (i, c) in row.into_iter().enumerate() {
                if c != 0 {
                    if i + point.weight > degree {
                        return Err(Unlucky);
                    }
                    powers[self.main] = i as u32;
                    image.push((PackedMonomial::new(&powers), c));
                }
            }
        }
        Ok((degree, image))
    }
}

fn table_bytes(rows: usize, columns: usize) -> Option<usize> {
    columns
        .checked_mul(size_of::<u64>())?
        .checked_add(size_of::<Vec<u64>>())?
        .checked_mul(rows.checked_add(1)?)
}

impl Inputs<'_> {
    fn zippel(
        &self,
        axes: &[usize],
        origin: &[u64],
        random: &mut Points,
        first: SparseLine,
        projection: &Projection,
    ) -> Trial<Image> {
        let field = self.field;
        let powers: Vec<_> = first.iter().map(|t| t.0).collect();
        let mut skeleton: Vec<Slice> = first
            .into_iter()
            .map(|(_, c)| vec![(vec![0; origin.len()].into_boxed_slice(), c)])
            .collect();
        for (k, &axis) in axes.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let width = skeleton.iter().map(Vec::len).max().ok_or(Unlucky)?;
            let columns = (projection.widths[axis] as usize)
                .checked_add(1)
                .ok_or(Workspace)?;
            let (mut samples, remaining) = Samples::new(
                &skeleton,
                columns,
                k != 0,
                self.limits.max_interpolation_bytes,
            )
            .ok_or(Workspace)?;
            let anchor = random.vector(origin.len());
            let holdout = random.vector(origin.len());
            let [left, right] = [&self.left, &self.right].map(|input| {
                GeometricRows::new(
                    field,
                    input
                        .powers
                        .chunks_exact(origin.len())
                        .zip(input.values.iter().copied()),
                    [self.main, axis],
                    input.degrees[self.main],
                    &axes[..k],
                    [origin, &anchor, &holdout],
                )
            });
            let leading = skeleton.last().ok_or(Unlucky)?;
            let work =
                width.saturating_mul(self.left.projection_work() + self.right.projection_work());
            let extra = left.leading_degree().min(right.leading_degree()) as usize;
            let table =
                table_bytes(powers.len(), columns.saturating_add(extra)).unwrap_or(usize::MAX);
            let state = samples
                .chunk_bytes()
                .saturating_add(left.state_bytes())
                .saturating_add(right.state_bytes())
                .saturating_add(leading.len().saturating_mul(size_of::<(u64, u64)>()));
            // Each active chunk holds a Newton table and running values.
            // Try one chunk even if the LC bound overestimates actual gamma.
            let batch = if work >= 64_000 && width > 1 {
                rayon::current_num_threads()
                    .min(width)
                    .min(remaining / table.saturating_add(state))
                    .max(1)
            } else {
                1
            };
            let bytes = (remaining / batch).checked_sub(state).ok_or(Workspace)?;
            let interpolate = |rows, leading: u64, budget| {
                if leading == 0 {
                    return Err(Unlucky);
                }
                let mut coefficients =
                    self.bivariate(rows, origin[axis], axis, &powers, projection, budget)?;
                let value = eval(field, coefficients.last().ok_or(Unlucky)?, origin[axis]);
                let scale = field.div(leading, value).ok_or(Unlucky)?;
                for row in &mut coefficients {
                    field.vec_mul_scalar_mod(row, scale);
                }
                Ok(coefficients)
            };
            let evaluate = |mut chunk: SampleChunk<'_>| -> Trial<()> {
                let start = chunk.probes.start;
                let mut a = left.sequence(field, start);
                let mut b = right.sequence(field, start);
                let mut lc = LeadingSequence::new(field, leading, &anchor, start);
                for h in chunk.probes.clone() {
                    symrs_core::check_cancelled()?;
                    let rows = [
                        Rows(a.next().ok_or(Unlucky)?),
                        Rows(b.next().ok_or(Unlucky)?),
                    ];
                    chunk.write(h, interpolate(rows, lc.next(field), bytes)?);
                }
                Ok(())
            };
            let chunks = samples.chunks(width, batch);
            if batch > 1 {
                let active = symrs_core::ActiveCancellation::snapshot();
                chunks
                    .into_par_iter()
                    .try_for_each(|chunk| active.enter(|| evaluate(chunk)))?;
            } else {
                chunks.into_iter().try_for_each(evaluate)?;
            }
            // Hold out an independent point, never another power of the anchor.
            if k != 0 {
                let lc = leading.iter().fold(0, |sum, (e, c)| {
                    field.add(sum, field.mul(*c, monomial_value(field, e, &holdout)))
                });
                let rows = [
                    Rows(left.holdout(field).ok_or(Unlucky)?),
                    Rows(right.holdout(field).ok_or(Unlucky)?),
                ];
                samples.set_holdout(interpolate(rows, lc, remaining)?);
            }
            samples
                .recover(field, &mut skeleton, axis, &anchor, &holdout)
                .ok_or(Unlucky)?;
        }
        let mut terms = Vec::new();
        for (power, slice) in powers.into_iter().zip(skeleton) {
            for (mut exponents, c) in slice {
                exponents[self.main] = power;
                terms.push((PackedMonomial::new(&exponents), c));
            }
        }
        Ok(terms)
    }

    // For G interpolate gamma * G/lc_x(G). For A = F/G the exact
    // quotient F / monic(G) is already A * lc_x(G), equivalently
    // lc_x(F) * monic(A). Both extra factors divide gamma.
    fn bivariate(
        &self,
        [a, b]: [Rows; 2],
        origin: u64,
        y: usize,
        powers: &[u32],
        projection: &Projection,
        bytes: usize,
    ) -> Trial<Vec<Vec<u64>>> {
        let field = self.field;
        let gamma = sparse_gcd(field, a.leading().clone(), b.leading().clone(), self.limits)?;
        let gamma_degree = gamma.last().ok_or(Unlucky)?.0;
        let degrees = [self.left.degrees[y], self.right.degrees[y]];
        let target = projection.target;
        let inputs = target.select(degrees).unwrap_or(degrees[0].min(degrees[1]));
        let bound = projection.widths[y];
        let width = (bound as usize).checked_add(1).ok_or(Workspace)?;
        let n = (bound.saturating_add(gamma_degree).min(inputs) as usize)
            .checked_add(1)
            .ok_or(Workspace)?;
        let scratch = bytes
            .checked_sub(table_bytes(powers.len(), n).ok_or(Workspace)?)
            .ok_or(Workspace)?;
        check_dense_table(powers.len(), n).ok_or(Workspace)?;
        if n as u64 > field.characteristic() {
            return Err(Unlucky);
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(powers.len())
            .map_err(|_| Workspace)?;
        for _ in powers {
            let mut row = Vec::new();
            row.try_reserve_exact(n).map_err(|_| Workspace)?;
            row.resize(n, 0);
            result.push(row);
        }
        let nodes = ProbeBlock::new(field, [&a, &b], n, scratch)?.sample(
            origin,
            &gamma,
            powers,
            projection,
            self.limits,
            &mut result,
        )?;
        interpolate_rows(field, nodes, &mut result).ok_or(Unlucky)?;
        if gamma_degree != 0 {
            let ac = a.content(field, self.limits)?;
            let bc = b.content(field, self.limits)?;
            let source = target.select([&ac, &bc]).cloned();
            let common = sparse_gcd(field, ac, bc, self.limits)?;
            let common = if let Some(input) = source {
                cofactor(field, &input, &common, self.limits)?
            } else {
                common
            };
            let mut divisor = vec![0; n];
            for (e, c) in common {
                *divisor.get_mut(e as usize).ok_or(Unlucky)? = c;
            }
            trim(&mut divisor);
            let extra = quotient(
                field,
                content(field, result.iter().map(Vec::as_slice))?,
                &divisor,
            )?;
            for row in &mut result {
                *row = quotient(field, std::mem::take(row), &extra)?;
                if row.len() > width {
                    return Err(Unlucky);
                }
                row.resize(width, 0);
            }
        }
        Ok(result)
    }
}
fn content<'a>(field: Zp64, rows: impl Iterator<Item = &'a [u64]>) -> Trial<Vec<u64>> {
    let mut gcd = Vec::new();
    for row in rows {
        let mut p = row.to_vec();
        trim(&mut p);
        if !p.is_empty() {
            gcd = gcd_owned(field, gcd, p)?;
            if gcd.len() == 1 {
                break;
            }
        }
    }
    Ok(gcd)
}

// The divisor is a monic content gcd. Reject a nonzero remainder as an
// inconsistent interpolation, rather than passing it on to another lift.
fn quotient(field: Zp64, p: Vec<u64>, divisor: &[u64]) -> Trial<Vec<u64>> {
    let (quotient, remainder) = divide_remainder(field, p, divisor)?;
    remainder.is_empty().then_some(quotient).ok_or(Unlucky)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::modular::ff_kernel::splitmix64;

    #[test]
    fn densified_remainders_and_brown_samples_match_exact_gcd_and_propagate_cancellation() {
        let field = Zp64::new(101).unwrap();
        // Each pair differs only in the constant term; the exact monic GCD is one.
        let a: SparseLine = (0..=256).map(|i| (i, 1)).collect();
        let mut b = a.clone();
        b[0].1 = 2;
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            assert!(matches!(
                sparse_gcd(field, a.clone(), b.clone(), GcdLimits::default()),
                Err(Failure::Kernel(KernelError::Cancelled(_)))
            ));
        });
        assert_eq!(dense_remainder_gcd(field, &a, &b).unwrap(), [(0, 1)]);

        let axes = [(1, 0)];
        let tower = |terms: &SparseLine| {
            FieldPoly {
                degrees: &[256, 0],
                powers: terms.iter().rev().flat_map(|&(e, _)| [e, 0]).collect(),
                values: terms.iter().rev().map(|&(_, c)| c).collect(),
            }
            .tower(0, &axes)
        };
        let (left, a) = tower(&a);
        let (right, b) = tower(&b);
        let projection = Projection {
            target: Target::Gcd,
            gcd_degree: 0,
            widths: vec![0, 0],
        };
        let evaluator = Brown {
            projection: &projection,
            field,
            left,
            right,
            origins: vec![1],
        };
        let grid = interpolation_grid(&axes, 0, 1).unwrap();
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            assert!(matches!(
                evaluator.sample(0, &grid, &a, &b, false),
                Err(Failure::Kernel(KernelError::Cancelled(_)))
            ));
        });
        assert_eq!(
            evaluator.sample(0, &grid, &a, &b, false).unwrap(),
            [vec![1]]
        );
    }

    fn dense_probes(field: Zp64, n: usize, mut seed: u64) -> [Rows; 2] {
        std::array::from_fn(|_| {
            let rows = (0..6)
                .map(|x| {
                    let terms = (0..n)
                        .map(|y| {
                            (
                                y as u32,
                                1 + splitmix64(&mut seed) % (field.characteristic() - 1),
                            )
                        })
                        .collect();
                    (x, terms)
                })
                .collect();
            Rows(rows)
        })
    }

    fn probe_lines(
        field: Zp64,
        inputs: [&Rows; 2],
        points: &[u64],
        bytes: usize,
    ) -> Vec<Option<[SparseLine; 2]>> {
        let mut block = ProbeBlock::new(field, inputs, points.len(), bytes).unwrap();
        let mut lines = Vec::with_capacity(points.len());
        for chunk in points.chunks(block.width) {
            block.fill(chunk[0], chunk.len()).unwrap();
            for (lane, &point) in chunk.iter().enumerate() {
                lines.push(block.lines(point, lane));
            }
        }
        lines
    }

    fn sample_rows(field: Zp64, input: &Rows, points: &[u64]) -> Vec<Vec<u64>> {
        input
            .0
            .iter()
            .map(|(_, p)| points.iter().map(|&x| eval_sparse(field, p, x)).collect())
            .collect()
    }

    // Scalar incremental Newton with Horner restricted to its active prefix.
    fn reference_newton(field: Zp64, nodes: &[u64], samples: &[Vec<u64>]) -> Vec<Vec<u64>> {
        let mut basis = vec![1];
        let mut rows = vec![vec![0; nodes.len()]; samples.len()];
        for (i, &v) in nodes.iter().enumerate() {
            let inv = field.inv(eval(field, &basis, v)).unwrap();
            for (row, values) in rows.iter_mut().zip(samples) {
                let c = field.mul(field.sub(values[i], eval(field, &row[..i], v)), inv);
                for (out, &weight) in row.iter_mut().zip(&basis) {
                    *out = field.add(*out, field.mul(c, weight));
                }
            }
            if i + 1 < nodes.len() {
                super::super::zippel_samples::multiply_linear(field, &mut basis, v);
            }
        }
        rows
    }

    #[test]
    fn zippel_batch_matches_direct_powers_and_newton_across_wraps() {
        for prime in [257, 998_244_353, 9_223_372_036_854_775_783, LARGE_PRIME] {
            let field = Zp64::new(prime).unwrap();
            for n in [4, 17, 32, 65, 129, 257] {
                let [a, mut b] = dense_probes(field, n, prime);
                b.0[1].1.push((u32::MAX, 7));
                let points: Vec<_> = (0..n).map(|i| field.add(prime - 3, i as u64)).collect();
                let inputs = [&a, &b];
                let fast = ProbeBlock::new(field, inputs, n, 1 << 20).unwrap();
                assert!(fast.width > 1);
                let reference = probe_lines(field, inputs, &points, 0);
                assert_eq!(probe_lines(field, inputs, &points, 1 << 20), reference);
                let mut rows = sample_rows(field, &a, &points);
                let expected = reference_newton(field, &points, &rows);
                interpolate_rows(field, points, &mut rows).unwrap();
                assert_eq!(rows, expected);
                for (row, (_, terms)) in rows.iter().zip(&a.0) {
                    assert!(row.iter().copied().eq(terms.iter().map(|&(_, c)| c)));
                }
            }
        }
    }

    #[test]
    fn zippel_batch_keeps_gaps_and_rejects_repeated_nodes() {
        let field = Zp64::new(11).unwrap();
        // Both inputs share x + y^2; left loses degree at y = 0, and
        // x + 1 coincides with x + y at y = 1, adding an accidental factor.
        let a = Rows(vec![
            (0, vec![(3, 1)]),
            (1, vec![(1, 1), (3, 1)]),
            (2, vec![(1, 1)]),
        ]);
        let b = Rows(vec![
            (0, vec![(3, 1)]),
            (1, vec![(1, 1), (2, 1)]),
            (2, vec![(0, 1)]),
        ]);
        let projection = Projection {
            target: Target::Gcd,
            gcd_degree: 1,
            widths: vec![1, 8],
        };
        let mut rows = vec![vec![0; 9]; 2];
        let mut batch = ProbeBlock::new(field, [&a, &b], 9, 1024).unwrap();
        let nodes = batch
            .sample(
                8,
                &[(0, 1)],
                &[0, 1],
                &projection,
                GcdLimits::default(),
                &mut rows,
            )
            .unwrap();
        assert_eq!(nodes, [8, 9, 10, 2, 3, 4, 5, 6, 7]);
        let expected = reference_newton(field, &nodes, &rows);
        interpolate_rows(field, nodes, &mut rows).unwrap();
        assert_eq!(rows, expected);
        assert_eq!(rows[0], [0, 0, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(rows[1], [1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(interpolate_rows(field, vec![1, 3, 1], &mut [vec![0; 3]]).is_none());
    }

    #[test]
    #[ignore = "release-only paired scalar/batch Zippel probe and interpolation timings"]
    fn zippel_batch_timing() {
        use std::{hint::black_box, time::Instant};
        fn paired<T: PartialEq>(repeats: usize, run: impl Fn(bool) -> T) -> [f64; 2] {
            assert!(run(false) == run(true));
            let mut timings = [[0.0; 7]; 2];
            let [scalar, batch] = &mut timings;
            for (i, (a, b)) in scalar.iter_mut().zip(batch).enumerate() {
                let mut pair = [(false, a), (true, b)];
                if i % 2 == 0 {
                    pair.reverse();
                }
                for (batch, time) in pair {
                    let start = Instant::now();
                    for _ in 0..repeats {
                        black_box(run(black_box(batch)));
                    }
                    *time = start.elapsed().as_secs_f64() * 1e6 / repeats as f64;
                }
            }
            timings.map(|mut times| {
                times.sort_by(f64::total_cmp);
                times[3]
            })
        }
        for prime in [998_244_353, 9_223_372_036_854_775_783, LARGE_PRIME] {
            let field = Zp64::new(prime).unwrap();
            for n in [4, 8, 17, 32, 65, 129, 257] {
                let [a, b] = dense_probes(field, n, prime);
                let nodes: Vec<_> = (0..n).map(|i| field.add(prime / 3, i as u64)).collect();
                let samples = sample_rows(field, &a, &nodes);
                let repeats = (8192 / (n * n)).max(1);
                let evaluation = paired(repeats, |batch| {
                    probe_lines(field, [&a, &b], &nodes, if batch { usize::MAX } else { 0 })
                });
                let interpolation = paired(repeats, |batch| {
                    if batch {
                        let mut rows = samples.clone();
                        interpolate_rows(field, nodes.clone(), &mut rows).unwrap();
                        rows
                    } else {
                        reference_newton(field, &nodes, &samples)
                    }
                });
                eprintln!(
                    "p={prime} n={n}: scalar/batch median us: eval {evaluation:.3?} interp {interpolation:.3?}"
                );
            }
        }
    }

    type FieldTerm = (Box<[u32]>, u64);

    fn gcd_image(
        field: Zp64,
        a: &[FieldTerm],
        b: &[FieldTerm],
        n: usize,
        totals: (u64, u64),
        attempt: u64,
    ) -> Option<(u64, Vec<FieldTerm>)> {
        let poly = |terms: &[FieldTerm]| {
            let mut terms: Vec<_> = terms
                .iter()
                .map(|(e, c)| Term {
                    monomial: PackedMonomial::new(e),
                    coefficient: num_bigint::BigInt::from(*c).into(),
                })
                .collect();
            terms.sort_by(|a, b| b.monomial.cmp(&a.monomial));
            terms
        };
        let (a, b) = (poly(a), poly(b));
        let degree = |terms: &[Term]| {
            terms
                .iter()
                .map(|t| t.monomial.total_degree())
                .max()
                .unwrap()
        };
        assert_eq!((degree(&a), degree(&b)), totals);
        let plan = GcdPlan::new(&a, &b, n, GcdLimits::default());
        let (bound, image) = plan.gcd_image([&a, &b], field, attempt).unwrap()?;
        if bound.rank() == 0 {
            return Some((0, vec![(vec![0; n].into_boxed_slice(), 1)]));
        }
        let total = image.iter().map(|(m, _)| m.total_degree()).max()?;
        Some((
            total,
            image
                .into_iter()
                .map(|(m, c)| (m.exponents().collect(), c))
                .collect(),
        ))
    }

    const LARGE_PRIME: u64 = 18_446_744_073_709_551_557;

    fn terms<const N: usize>(data: &[([u32; N], u64)]) -> Vec<FieldTerm> {
        data.iter()
            .map(|(e, c)| (Box::from(e.as_slice()), *c))
            .collect()
    }

    fn times(field: Zp64, left: &[FieldTerm], right: &[FieldTerm]) -> Vec<FieldTerm> {
        let mut product = BTreeMap::new();
        for (a, c) in left {
            for (b, d) in right {
                let powers: Box<[u32]> = a.iter().zip(b).map(|(i, j)| i + j).collect();
                let coefficient = product.entry(powers).or_insert(0);
                *coefficient = field.add(*coefficient, field.mul(*c, *d));
            }
        }
        product.into_iter().filter(|(_, c)| *c != 0).collect()
    }

    fn assert_same_up_to_scalar(field: Zp64, image: Vec<FieldTerm>, expected: &[FieldTerm]) {
        let image: BTreeMap<_, _> = image.into_iter().collect();
        let scale = field.div(image[&expected[0].0], expected[0].1).unwrap();
        assert_eq!(image.len(), expected.len());
        for (powers, expected) in expected {
            assert_eq!(
                image[powers],
                field.mul(scale, *expected),
                "coefficient of {powers:?}"
            );
        }
    }

    #[test]
    fn recovers_mixed_terms_in_original_coordinates_over_full_width_field() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let common = terms(&[
            ([3, 0, 0], 5),
            ([1, 0, 2], 3),
            ([0, 3, 0], 2),
            ([0, 2, 1], 4),
            ([0, 1, 0], 11),
            ([0, 0, 0], 13),
        ]);
        let left = times(field, &common, &terms(&[([1, 0, 0], 1), ([0, 0, 0], 3)]));
        let right = times(field, &common, &terms(&[([2, 0, 0], 1), ([0, 0, 0], 5)]));
        for attempt in 0..4 {
            let (degree, image) = gcd_image(field, &left, &right, 3, (4, 5), attempt).unwrap();
            assert_eq!(degree, 3);
            assert_same_up_to_scalar(field, image, &common);
        }
    }

    #[test]
    fn interpolation_ignores_variables_missing_from_either_input() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let common = terms(&[([3, 0, 0, 0], 5), ([0, 0, 2, 0], 3), ([0, 0, 0, 0], 11)]);
        let left = times(
            field,
            &common,
            &terms(&[([0, 2, 0, 0], 1), ([0, 0, 0, 0], 3)]),
        );
        let right = times(
            field,
            &common,
            &terms(&[([0, 0, 0, 1], 1), ([0, 0, 0, 0], 5)]),
        );
        let (degree, image) = gcd_image(field, &left, &right, 4, (5, 4), 0).unwrap();
        assert_eq!(degree, 3);
        assert_same_up_to_scalar(field, image, &common);
    }

    #[test]
    fn accepts_coprime_line_without_needing_a_grid() {
        let field = Zp64::new(2).unwrap();
        let left = terms(&[([1, 0], 1)]);
        let right = terms(&[([1, 0], 1), ([0, 0], 1)]);
        assert_eq!(
            gcd_image(field, &left, &right, 2, (1, 1), 0),
            Some((0, terms(&[([0, 0], 1)])))
        );
        assert_eq!(
            gcd_image(field, &terms(&[([], 1)]), &terms(&[([], 1)]), 0, (0, 0), 0),
            Some((0, terms(&[([], 1)])))
        );
    }

    #[test]
    fn rejects_degree_drop_even_when_specializations_are_coprime() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let left = terms(&[([2, 0], 0), ([0, 0], 1)]);
        let right = terms(&[([1, 0], 1)]);
        assert!(gcd_image(field, &left, &right, 2, (2, 1), 0).is_none());

        let y = Points::new(field, 0).vector(2)[1];
        let left = terms(&[([1, 1], 1), ([1, 0], field.neg(y)), ([0, 0], 1)]);
        assert!(gcd_image(field, &left, &right, 2, (2, 1), 0).is_none());
    }

    #[test]
    fn rejects_an_accidental_common_factor_present_at_only_one_shift() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let y = Points::new(field, 0).vector(2)[1];
        let left = terms(&[([1, 0], 1), ([0, 1], 1)]);
        let right = terms(&[([1, 0], 1), ([0, 1], 2), ([0, 0], field.neg(y))]);
        assert_eq!(gcd_image(field, &left, &right, 2, (1, 1), 0).unwrap().0, 0);
    }

    #[test]
    fn frobenius_can_create_a_degree_preserving_alias_on_every_line() {
        let field = Zp64::new(5).unwrap();
        let a = terms(&[([1, 0], 1), ([0, 1], 1)]);
        let b = terms(&[([5, 0], 1), ([0, 1], 1)]);
        let attempt = 0;
        // All points on any admissible line satisfy t^5 = t. Even a
        // consistent grid gives only a degree bound and a factor proposal.
        let (degree, image) = gcd_image(field, &a, &b, 2, (1, 5), attempt).unwrap();
        assert_eq!(degree, 1);
        assert_same_up_to_scalar(field, image, &a);
    }

    #[test]
    fn interpolates_when_consecutive_shift_nodes_wrap_in_the_field() {
        let field = Zp64::new(5).unwrap();
        let attempt = (0..100)
            .find(|&state| Points::new(field, state).vector(2)[1] == 4)
            .unwrap();
        let common = terms(&[([1, 0], 1), ([0, 1], 1), ([0, 0], 1)]);
        let left = times(field, &common, &terms(&[([1, 0], 1)]));
        let right = times(field, &common, &terms(&[([1, 0], 1), ([0, 0], 1)]));
        let (degree, image) = gcd_image(field, &left, &right, 2, (2, 2), attempt).unwrap();
        assert_eq!(degree, 1);
        assert_same_up_to_scalar(field, image, &common);
    }

    #[test]
    fn univariate_input_uses_a_larger_dense_degree_cap() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let left = terms(&[([9_000], 1), ([1_024], 2)]);
        let right = terms(&[([1_024], 5)]);
        let image = gcd_image(field, &left, &right, 1, (9_000, 1_024), 0);
        assert_eq!(image, Some((1_024, terms(&[([1_024], 1)]))));
    }
    #[test]
    fn deflates_sparse_multivariate_axes_before_interpolation() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let d = u32::MAX;
        let g = terms(&[([1, d], 3), ([0, 0], 1)]);
        let a = times(field, &g, &terms(&[([2, 0], 1), ([0, 0], 1)]));
        let b = times(field, &g, &terms(&[([1, 0], 1), ([0, 0], 2)]));
        let (degree, image) =
            gcd_image(field, &a, &b, 2, (u64::from(d) + 3, u64::from(d) + 2), 0).unwrap();
        assert_eq!(degree, u64::from(d) + 1);
        assert_same_up_to_scalar(field, image, &g);
    }

    #[test]
    fn sparse_univariate_handles_word_sized_gaps() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let d = u32::MAX / 2;
        let left = terms(&[([2 * d], 1), ([0], field.neg(1))]);
        let right = terms(&[([2 * d], 1), ([d], 3), ([0], 2)]);
        let (degree, image) = gcd_image(
            field,
            &left,
            &right,
            1,
            (u64::from(2 * d), u64::from(2 * d)),
            0,
        )
        .unwrap();
        assert_eq!(degree, u64::from(d));
        assert_same_up_to_scalar(field, image, &terms(&[([d], 1), ([0], 1)]));
        let left = terms(&[([u32::MAX], 1), ([0], 1)]);
        let right = terms(&[([1], 1), ([0], 1)]);
        let (degree, image) =
            gcd_image(field, &left, &right, 1, (u64::from(u32::MAX), 1), 0).unwrap();
        assert_eq!(degree, 1);
        assert_same_up_to_scalar(field, image, &right);
    }

    #[test]
    fn declines_before_allocating_an_oversized_dense_line() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let degree = u64::from(u32::MAX);
        let left = terms(&[([degree as u32, 0], 1)]);
        let right = terms(&[([0, 1], 1)]);
        assert_eq!(
            gcd_image(field, &left, &right, 2, (degree, 1), 0)
                .unwrap()
                .0,
            0
        );
    }
}
