//! Homogenization, conic duality, and generator-based operations.

use super::description::Cone;
use super::{
    Halfspace, PolyhedronError, PolyhedronLimits, PolyhedronResource, Work, check_dimension,
    validate_rational, validate_vector,
};
use crate::math::solving::linear_program::{LinearProgramOutcome, StandardFormLinearProgram};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::collections::BTreeSet;
use std::iter;

/// An intersection of finitely many closed rational halfspaces.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HPolyhedron {
    dimension: usize,
    inequalities: Vec<Halfspace>,
}

impl HPolyhedron {
    /// Constructs a halfspace intersection. An equality is a pair of opposing
    /// inequalities, and no inequalities represents all of `R^dimension`.
    ///
    /// # Errors
    /// Returns an error for mismatched dimensions, invalid rational denominators, or exceeded limits.
    pub fn new(
        dimension: usize,
        inequalities: Vec<Halfspace>,
        limits: PolyhedronLimits,
    ) -> Result<Self, PolyhedronError> {
        let work = Work::new(limits);
        work.check_size(PolyhedronResource::Dimension, dimension)?;
        work.check_size(PolyhedronResource::Rows, inequalities.len())?;
        for row in &inequalities {
            validate_vector(&row.normal, dimension, &work)?;
            validate_rational(&row.bound, &work)?;
        }
        Ok(Self {
            dimension,
            inequalities,
        })
    }

    /// The number of ambient coordinates.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// The defining inequalities, in stored order.
    #[must_use]
    pub fn inequalities(&self) -> &[Halfspace] {
        &self.inequalities
    }

    pub(super) fn from_valid_rows(dimension: usize, inequalities: Vec<Halfspace>) -> Self {
        Self {
            dimension,
            inequalities,
        }
    }

    pub(super) fn inconsistent(dimension: usize) -> Self {
        Self {
            dimension,
            inequalities: vec![Halfspace::contradiction(dimension)],
        }
    }

    /// Computes extreme point and ray representatives and a basis for lineality.
    ///
    /// # Errors
    /// Returns a resource-limit error if an exact computation exceeds its budget.
    pub fn to_v(&self, limits: PolyhedronLimits) -> Result<VPolyhedron, PolyhedronError> {
        let mut work = Work::new(limits);
        self.check_limits(&work)?;
        self.describe(&mut work)
    }

    pub(super) fn check_limits(&self, work: &Work) -> Result<(), PolyhedronError> {
        check_size(self.dimension, self.inequalities.len(), work)?;
        for row in &self.inequalities {
            for value in row.normal.iter().chain(iter::once(&row.bound)) {
                work.check_value(value)?;
            }
        }
        Ok(())
    }

    fn describe(&self, work: &mut Work) -> Result<VPolyhedron, PolyhedronError> {
        let homogeneous = homogeneous_dimension(self.dimension, work)?;
        let normals = iter::once_with(|| {
            let mut height = vec![BigRational::zero(); homogeneous];
            height[self.dimension] = BigRational::one();
            height
        })
        .chain(self.inequalities.iter().map(|row| {
            row.normal
                .iter()
                .map(std::ops::Neg::neg)
                .chain(iter::once(row.bound.clone()))
                .collect()
        }));
        let (rays, lines) = Cone::intersect(homogeneous, normals, work)?.into_generators();
        let mut output = VPolyhedron {
            dimension: self.dimension,
            points: Vec::new(),
            rays: Vec::new(),
            lineality: Vec::new(),
        };
        for mut ray in rays {
            let height = ray.pop().expect("homogeneous coordinate");
            if height.is_positive() {
                scale_down(&mut ray, &height, work)?;
                output.points.push(ray);
            } else {
                normalize(&mut ray, true, work)?;
                output.rays.push(ray);
            }
        }
        if output.points.is_empty() {
            output.rays.clear();
            return Ok(output);
        }
        for mut line in lines {
            line.truncate(self.dimension);
            normalize(&mut line, false, work)?;
            output.lineality.push(line);
        }
        output.points.sort_unstable();
        output.rays.sort_unstable();
        output.lineality.sort_unstable();
        Ok(output)
    }

    /// Projects onto `coordinates`, retaining them in the specified order.
    ///
    /// Fourier–Motzkin eliminates omitted coordinates and exact linear
    /// programming removes implied rows between elimination steps.
    ///
    /// # Errors
    /// Returns an error for duplicate or invalid coordinates, or exhausted resource limits.
    pub fn project(
        &self,
        coordinates: &[usize],
        limits: PolyhedronLimits,
    ) -> Result<Self, PolyhedronError> {
        let mut work = Work::new(limits);
        self.check_limits(&work)?;
        if self.inequalities.is_empty() {
            let mut seen = BTreeSet::new();
            for &coordinate in coordinates {
                crate::check_cancelled()?;
                if coordinate >= self.dimension || !seen.insert(coordinate) {
                    return Err(PolyhedronError::InvalidCoordinate(coordinate));
                }
            }
            return Ok(Self::from_valid_rows(coordinates.len(), Vec::new()));
        }
        let order = coordinate_order(self.dimension(), coordinates)?;
        let mut rows = RowSet::default();
        for row in self.inequalities() {
            let normal = order.iter().map(|&i| row.normal[i].clone()).collect();
            if !rows.insert(Halfspace::new(normal, row.bound.clone()), &mut work)? {
                return Ok(Self::inconsistent(coordinates.len()));
            }
        }
        let mut rows = remove_implied(rows.into_vec(), self.dimension(), &mut work)?;
        for dimension in (coordinates.len()..self.dimension()).rev() {
            crate::check_cancelled()?;
            let Some(projected) = eliminate(rows, &mut work)? else {
                return Ok(Self::inconsistent(coordinates.len()));
            };
            rows = remove_implied(projected.into_vec(), dimension, &mut work)?;
        }
        Ok(Self::from_valid_rows(coordinates.len(), rows))
    }

    /// Removes redundant inequalities without changing the ambient coordinates.
    ///
    /// # Errors
    /// Returns an error if an exact implication query or its budget fails.
    pub fn remove_redundancy(&self, limits: PolyhedronLimits) -> Result<Self, PolyhedronError> {
        let mut work = Work::new(limits);
        self.check_limits(&work)?;
        let mut rows = RowSet::default();
        for row in self.inequalities() {
            if !rows.insert(row.clone(), &mut work)? {
                return Ok(Self::inconsistent(self.dimension()));
            }
        }
        let inequalities = remove_implied(rows.into_vec(), self.dimension(), &mut work)?;
        Ok(Self::from_valid_rows(self.dimension(), inequalities))
    }
}

/// The convex hull of points plus the conical hull of rays and the span of lines.
///
/// For a nonempty polyhedron, points and rays are extreme in the quotient by
/// lineality; their representatives depend on the chosen complementary subspace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VPolyhedron {
    dimension: usize,
    points: Vec<Vec<BigRational>>,
    rays: Vec<Vec<BigRational>>,
    lineality: Vec<Vec<BigRational>>,
}

impl VPolyhedron {
    /// Constructs and reduces a rational Minkowski–Weyl description.
    ///
    /// The empty set has no generator of any kind. The origin, if intended as
    /// a point generator, must be supplied explicitly.
    ///
    /// # Errors
    /// Returns an error for inconsistent or invalid generators or exhausted resource limits.
    pub fn new(
        dimension: usize,
        points: Vec<Vec<BigRational>>,
        rays: Vec<Vec<BigRational>>,
        lineality: Vec<Vec<BigRational>>,
        limits: PolyhedronLimits,
    ) -> Result<Self, PolyhedronError> {
        let mut work = Work::new(limits);
        let raw = Self {
            dimension,
            points,
            rays,
            lineality,
        };
        check_size(dimension, raw.generator_count(), &work)?;
        if raw.points.is_empty() && !raw.is_bounded() {
            return Err(PolyhedronError::MissingPoint);
        }
        for row in raw.generators() {
            validate_vector(row, dimension, &work)?;
        }
        raw.reduce(&mut work)
    }

    /// The number of ambient coordinates.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Whether the represented set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Whether the set has no nonzero recession directions; the empty set is bounded.
    #[must_use]
    pub fn is_bounded(&self) -> bool {
        self.rays.is_empty() && self.lineality.is_empty()
    }

    /// Extreme-point representatives modulo lineality.
    #[must_use]
    pub fn points(&self) -> &[Vec<BigRational>] {
        &self.points
    }

    /// Extreme recession rays modulo lineality.
    #[must_use]
    pub fn rays(&self) -> &[Vec<BigRational>] {
        &self.rays
    }

    /// A basis for the space of two-sided recession directions.
    #[must_use]
    pub fn lineality(&self) -> &[Vec<BigRational>] {
        &self.lineality
    }

    /// Computes the defining halfspaces by dualizing the homogenized cone.
    ///
    /// # Errors
    /// Returns a resource-limit error if an exact computation exceeds its budget.
    pub fn to_h(&self, limits: PolyhedronLimits) -> Result<HPolyhedron, PolyhedronError> {
        let mut work = Work::new(limits);
        self.check_limits(&work)?;
        Ok(HPolyhedron {
            dimension: self.dimension,
            inequalities: self.halfspaces_with(&mut work)?,
        })
    }

    /// Computes `{ y | x · y <= 1 for every x in self }`.
    ///
    /// # Errors
    /// Returns a resource-limit error if the halfspace representation exceeds its budget.
    pub fn polar(&self, limits: PolyhedronLimits) -> Result<HPolyhedron, PolyhedronError> {
        self.generator_halfspaces(false, true, &Work::new(limits))
    }

    /// Computes the positive dual cone `{ y | x · y >= 0 for every x in self }`.
    ///
    /// # Errors
    /// Returns a resource-limit error if the halfspace representation exceeds its budget.
    pub fn dual_cone(&self, limits: PolyhedronLimits) -> Result<HPolyhedron, PolyhedronError> {
        self.generator_halfspaces(true, false, &Work::new(limits))
    }

    /// Computes the Minkowski sum, reducing its generator representation.
    ///
    /// # Errors
    /// Returns an error for differing dimensions or exhausted resource limits.
    pub fn minkowski_sum(
        &self,
        other: &Self,
        limits: PolyhedronLimits,
    ) -> Result<Self, PolyhedronError> {
        let mut work = Work::new(limits);
        check_dimension(self.dimension, other.dimension)?;
        self.check_limits(&work)?;
        other.check_limits(&work)?;
        if self.is_empty() {
            return Ok(self.clone());
        }
        if other.is_empty() {
            return Ok(other.clone());
        }
        let count = self
            .points
            .len()
            .checked_mul(other.points.len())
            .ok_or_else(|| work.error(PolyhedronResource::Rows))?;
        work.check_size(
            PolyhedronResource::Rows,
            count.saturating_add(
                self.rays.len() + other.rays.len() + self.lineality.len() + other.lineality.len(),
            ),
        )?;
        work.charge(count.saturating_mul(self.dimension + 1))?;
        let mut points = Vec::new();
        points
            .try_reserve_exact(count)
            .map_err(|_| PolyhedronError::Allocation)?;
        for lhs in &self.points {
            crate::check_cancelled()?;
            for rhs in &other.points {
                let point = lhs.iter().zip(rhs).map(|(x, y)| x + y).collect::<Vec<_>>();
                for value in &point {
                    work.check_value(value)?;
                }
                points.push(point);
            }
        }
        Self {
            dimension: self.dimension,
            points,
            rays: self.rays.iter().chain(&other.rays).cloned().collect(),
            lineality: self
                .lineality
                .iter()
                .chain(&other.lineality)
                .cloned()
                .collect(),
        }
        .reduce(&mut work)
    }

    pub(super) fn check_limits(&self, work: &Work) -> Result<(), PolyhedronError> {
        check_size(self.dimension, self.generator_count(), work)?;
        for value in self.generators().flatten() {
            work.check_value(value)?;
        }
        Ok(())
    }

    fn reduce(self, work: &mut Work) -> Result<Self, PolyhedronError> {
        if self.is_empty() {
            Ok(self)
        } else {
            HPolyhedron {
                dimension: self.dimension,
                inequalities: self.halfspaces_with(work)?,
            }
            .describe(work)
        }
    }

    pub(super) fn halfspaces_with(
        &self,
        work: &mut Work,
    ) -> Result<Vec<Halfspace>, PolyhedronError> {
        if self.is_empty() {
            work.check_size(PolyhedronResource::Rows, 1)?;
            work.check_value(&BigRational::one())?;
            return Ok(vec![Halfspace::contradiction(self.dimension)]);
        }
        let normals = self
            .points
            .iter()
            .map(|p| lift(p, true))
            .chain(self.rays.iter().map(|r| lift(r, false)))
            .chain(
                self.lineality
                    .iter()
                    .flat_map(|line| [lift(line, false), lift(&negate(line), false)]),
            );
        let homogeneous = homogeneous_dimension(self.dimension, work)?;
        let (normals, equations) = Cone::intersect(homogeneous, normals, work)?.into_generators();
        let mut inequalities = Vec::new();
        for mut normal in normals
            .into_iter()
            .chain(equations.iter().cloned())
            .chain(equations.iter().map(|line| negate(line)))
        {
            let bound = normal.pop().expect("homogeneous coordinate");
            if normal.iter().any(|v| !v.is_zero()) {
                work.check_size(PolyhedronResource::Rows, inequalities.len() + 1)?;
                inequalities.push(Halfspace::new(negate(&normal), bound));
            }
        }
        Ok(inequalities)
    }

    fn generator_halfspaces(
        &self,
        positive_dual: bool,
        polar_bound: bool,
        work: &Work,
    ) -> Result<HPolyhedron, PolyhedronError> {
        self.check_limits(work)?;
        work.check_size(
            PolyhedronResource::Rows,
            self.generator_count() + self.lineality.len(),
        )?;
        let point_bound = BigRational::from_integer(i32::from(polar_bound).into());
        if !self.is_empty() {
            work.check_value(&point_bound)?;
        }
        let mut inequalities = Vec::new();
        for (vector, bound) in self
            .points
            .iter()
            .map(|point| (point, point_bound.clone()))
            .chain(self.rays.iter().map(|ray| (ray, BigRational::zero())))
        {
            crate::check_cancelled()?;
            let normal = if positive_dual {
                negate(vector)
            } else {
                vector.clone()
            };
            inequalities.push(Halfspace::new(normal, bound));
        }
        for line in &self.lineality {
            crate::check_cancelled()?;
            inequalities.push(Halfspace::new(line.clone(), BigRational::zero()));
            inequalities.push(Halfspace::new(negate(line), BigRational::zero()));
        }
        Ok(HPolyhedron {
            dimension: self.dimension,
            inequalities,
        })
    }

    fn generators(&self) -> impl Iterator<Item = &Vec<BigRational>> {
        self.points.iter().chain(&self.rays).chain(&self.lineality)
    }

    fn generator_count(&self) -> usize {
        self.points.len() + self.rays.len() + self.lineality.len()
    }
}

fn check_size(dimension: usize, rows: usize, work: &Work) -> Result<(), PolyhedronError> {
    work.check_size(PolyhedronResource::Dimension, dimension)?;
    work.check_size(PolyhedronResource::Rows, rows)
}

fn homogeneous_dimension(dimension: usize, work: &Work) -> Result<usize, PolyhedronError> {
    dimension
        .checked_add(1)
        .ok_or_else(|| work.error(PolyhedronResource::Dimension))
}

fn lift(vector: &[BigRational], point: bool) -> Vec<BigRational> {
    vector
        .iter()
        .cloned()
        .chain(iter::once(BigRational::from_integer(
            i32::from(point).into(),
        )))
        .collect()
}

fn negate(vector: &[BigRational]) -> Vec<BigRational> {
    vector.iter().map(std::ops::Neg::neg).collect()
}

fn normalize(
    vector: &mut [BigRational],
    oriented: bool,
    work: &mut Work,
) -> Result<(), PolyhedronError> {
    let leading = vector
        .iter()
        .find(|value| !value.is_zero())
        .expect("nonzero cone generator");
    let divisor = if oriented {
        leading.abs()
    } else {
        leading.clone()
    };
    scale_down(vector, &divisor, work)
}

fn scale_down(
    vector: &mut [BigRational],
    divisor: &BigRational,
    work: &mut Work,
) -> Result<(), PolyhedronError> {
    work.charge(vector.len())?;
    for value in vector {
        *value /= divisor;
        work.check_value(value)?;
    }
    Ok(())
}

fn coordinate_order(
    dimension: usize,
    coordinates: &[usize],
) -> Result<Vec<usize>, PolyhedronError> {
    let mut retained = vec![false; dimension];
    for &coordinate in coordinates {
        match retained.get_mut(coordinate) {
            Some(flag @ false) => *flag = true,
            _ => return Err(PolyhedronError::InvalidCoordinate(coordinate)),
        }
    }
    Ok(coordinates
        .iter()
        .copied()
        .chain((0..dimension).filter(|&i| !retained[i]))
        .collect())
}

fn eliminate(rows: Vec<Halfspace>, work: &mut Work) -> Result<Option<RowSet>, PolyhedronError> {
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    let mut output = RowSet::default();
    for mut row in rows {
        crate::check_cancelled()?;
        let coefficient = row.normal.pop().expect("coordinate to eliminate");
        if coefficient.is_positive() {
            positive.push((coefficient, row));
        } else if coefficient.is_negative() {
            negative.push((-coefficient, row));
        } else if !output.insert(row, work)? {
            return Ok(None);
        }
    }
    for (p, lhs) in &positive {
        for (n, rhs) in &negative {
            let normal = lhs
                .normal
                .iter()
                .zip(&rhs.normal)
                .map(|(x, y)| n * x + p * y)
                .collect();
            let bound = n * &lhs.bound + p * &rhs.bound;
            if !output.insert(Halfspace::new(normal, bound), work)? {
                return Ok(None);
            }
        }
    }
    Ok(Some(output))
}

#[derive(Default)]
struct RowSet(BTreeSet<Halfspace>);

impl RowSet {
    /// Returns false on an infeasible constant row.
    fn insert(&mut self, mut row: Halfspace, work: &mut Work) -> Result<bool, PolyhedronError> {
        work.charge(row.normal.len() + 1)?;
        if row.normal.iter().all(Zero::is_zero) {
            return Ok(!row.bound.is_negative());
        }
        work.primitive_row(&mut row.normal, Some(&mut row.bound))?;
        self.0.insert(row);
        work.check_size(PolyhedronResource::Rows, self.0.len())?;
        Ok(true)
    }

    fn into_vec(self) -> Vec<Halfspace> {
        self.0.into_iter().collect()
    }
}

fn remove_implied(
    mut rows: Vec<Halfspace>,
    dimension: usize,
    work: &mut Work,
) -> Result<Vec<Halfspace>, PolyhedronError> {
    let mut index = rows.len();
    while index != 0 {
        crate::check_cancelled()?;
        index -= 1;
        if implied(&rows, index, dimension, work)? {
            rows.remove(index);
        }
    }
    Ok(rows)
}

fn implied(
    rows: &[Halfspace],
    candidate: usize,
    dimension: usize,
    work: &mut Work,
) -> Result<bool, PolyhedronError> {
    let constraint_count = rows.len() - 1;
    if constraint_count == 0 {
        return Ok(false); // A nonconstant inequality cannot hold throughout free space.
    }
    let variables = 2 * dimension + constraint_count;
    let limits = work.limits.linear_program;
    limits.check_dimensions(variables, constraint_count)?;
    work.charge(constraint_count.saturating_mul(variables))?;
    let mut matrix = Vec::with_capacity(constraint_count);
    let mut rhs = Vec::with_capacity(constraint_count);
    // Split free coordinates as x⁺ − x⁻ and add a nonnegative slack per row.
    for (i, row) in rows.iter().enumerate() {
        crate::check_cancelled()?;
        if i != candidate {
            let mut coefficients = free_coefficients(&row.normal, variables);
            coefficients[2 * dimension + matrix.len()] = BigRational::one();
            matrix.push(coefficients);
            rhs.push(row.bound.clone());
        }
    }
    let row = &rows[candidate];
    let objective = free_coefficients(&row.normal, variables);
    let outcome =
        StandardFormLinearProgram::new(matrix, rhs, objective)?.solve_with_limits(limits)?;
    Ok(match outcome {
        LinearProgramOutcome::Optimal(certificate) => certificate.objective_value <= row.bound,
        LinearProgramOutcome::Infeasible(_) => true,
        LinearProgramOutcome::Unbounded(_) => false,
    })
}

fn free_coefficients(normal: &[BigRational], variables: usize) -> Vec<BigRational> {
    let mut coefficients = Vec::with_capacity(variables);
    coefficients.extend_from_slice(normal);
    coefficients.extend(normal.iter().map(std::ops::Neg::neg));
    coefficients.resize_with(variables, BigRational::zero);
    coefficients
}
