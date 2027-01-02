//! Exact lattice-point counts of rational dilates.

use super::{Halfspace, PolyhedronError, PolyhedronLimits, PolyhedronResource, VPolyhedron, Work};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionMatrix, UniPolynomial, integer_lcm};

/// The Ehrhart quasi-polynomial of a bounded rational polyhedron.
///
/// Each residue class of the vertex-denominator period stores one polynomial
/// in the original dilation variable, not in the quotient by the period.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EhrhartQuasiPolynomial {
    pieces: Vec<UniPolynomial>,
    affine_dimension: usize,
}

impl EhrhartQuasiPolynomial {
    /// The least common multiple of the vertex-coordinate denominators.
    /// This is a period, not necessarily the minimal period.
    #[must_use]
    pub fn period(&self) -> usize {
        self.pieces.len()
    }

    /// The coefficients for `residue`, in ascending powers of the dilation.
    /// Returns `None` if `residue` is not less than [`Self::period`].
    /// The zero polynomial has an empty coefficient slice.
    #[must_use]
    pub fn coefficients(&self, residue: usize) -> Option<&[BigRational]> {
        self.pieces.get(residue).map(UniPolynomial::coefficients)
    }

    /// For nonnegative dilations, returns the number of ambient lattice points.
    /// Negative dilations evaluate the quasi-polynomial extension, not a count.
    #[must_use]
    pub fn evaluate(&self, dilation: i64) -> BigInt {
        let dilation = BigInt::from(dilation);
        let period = BigInt::from(self.period());
        let mut residue = &dilation % &period;
        if residue.is_negative() {
            residue += period;
        }
        let index = residue
            .to_usize()
            .expect("residue is less than the stored period");
        let value = self.pieces[index].evaluate(&BigRational::from_integer(dilation));
        debug_assert!(value.is_integer(), "Ehrhart evaluations are integers");
        value.to_integer()
    }

    /// Counts lattice points in the relative interior of a positive dilate.
    ///
    /// # Errors
    /// Returns [`PolyhedronError::NonPositiveDilation`] at zero or negative dilations.
    pub fn relative_interior(&self, dilation: i64) -> Result<BigInt, PolyhedronError> {
        crate::check_cancelled()?;
        if dilation <= 0 {
            return Err(PolyhedronError::NonPositiveDilation);
        }
        let value = self.evaluate(-dilation);
        Ok(if self.affine_dimension.is_multiple_of(2) {
            value
        } else {
            -value
        })
    }
}

impl VPolyhedron {
    /// Constructs the exact Ehrhart quasi-polynomial by interpolating lattice counts.
    /// The empty polyhedron has the identically zero quasi-polynomial.
    ///
    /// # Errors
    /// Returns [`PolyhedronError::Unbounded`] for an unbounded polyhedron or an
    /// error if exact conversion, lattice counting, or interpolation exceeds its limits.
    pub fn ehrhart(
        &self,
        limits: PolyhedronLimits,
    ) -> Result<EhrhartQuasiPolynomial, PolyhedronError> {
        crate::check_cancelled()?;
        if !self.is_bounded() {
            return Err(PolyhedronError::Unbounded);
        }
        let mut work = Work::new(limits);
        let axes = self.affine_axes_with(&mut work)?;
        let period = denominator_period(self.points(), &mut work)?;
        let Some(axes) = axes else {
            return Ok(EhrhartQuasiPolynomial {
                pieces: vec![UniPolynomial::zero()],
                affine_dimension: 0,
            });
        };
        let affine_dimension = axes.len();
        let sample_count = affine_dimension + 1;
        std::alloc::Layout::array::<UniPolynomial>(period)
            .map_err(|_| PolyhedronError::Allocation)?;
        work.charge(period.saturating_mul(sample_count))?;
        work.charge(self.points().len().saturating_mul(affine_dimension))?;
        let projected = self
            .points()
            .iter()
            .map(|point| axes.iter().map(|&axis| point[axis].clone()).collect())
            .collect::<Vec<_>>();
        let halfspaces = self.halfspaces_with(&mut work)?;
        let dependent = dependent_coordinates(self.points(), &projected, &axes, &mut work)?;
        let counter = LatticeCounter::new(&projected, &halfspaces, axes, dependent);
        let mut pieces = Vec::new();
        for residue in 0..period {
            crate::check_cancelled()?;
            let mut nodes = Vec::with_capacity(sample_count);
            let mut values = Vec::with_capacity(sample_count);
            for index in 0..sample_count {
                let node = BigRational::from_integer(BigInt::from(period) * index + residue);
                work.check_value(&node)?;
                values.push(counter.count(&node, &mut work)?);
                nodes.push(node);
            }
            pieces.push(interpolate(&nodes, values, &mut work)?);
        }
        Ok(EhrhartQuasiPolynomial {
            pieces,
            affine_dimension,
        })
    }
}

fn denominator_period(
    points: &[Vec<BigRational>],
    work: &mut Work,
) -> Result<usize, PolyhedronError> {
    let resource = PolyhedronResource::Period;
    let mut period = 1;
    work.check_size(resource, period)?;
    for coordinate in points.iter().flatten() {
        work.charge(1)?;
        period = integer_lcm(&BigInt::from(period), coordinate.denom())
            .to_usize()
            .ok_or_else(|| work.error(resource))?;
        work.check_size(resource, period)?;
    }
    Ok(period)
}

struct LatticeCounter<'a> {
    inequalities: &'a [Halfspace],
    axes: Vec<usize>,
    bounds: Vec<(BigRational, BigRational)>,
    dependent: Vec<AffineForm>,
}

struct AffineForm {
    index: usize,
    offset: BigRational,
    coefficients: Vec<BigRational>,
}

impl<'a> LatticeCounter<'a> {
    fn new(
        points: &[Vec<BigRational>],
        inequalities: &'a [Halfspace],
        axes: Vec<usize>,
        dependent: Vec<AffineForm>,
    ) -> Self {
        let mut bounds: Vec<_> = points[0].iter().map(|value| (value, value)).collect();
        for point in &points[1..] {
            for ((min, max), value) in bounds.iter_mut().zip(point) {
                *min = (*min).min(value);
                *max = (*max).max(value);
            }
        }
        let bounds = bounds
            .into_iter()
            .map(|(min, max)| (min.clone(), max.clone()))
            .collect();
        Self {
            inequalities,
            axes,
            bounds,
            dependent,
        }
    }

    fn count(
        &self,
        dilation: &BigRational,
        work: &mut Work,
    ) -> Result<BigRational, PolyhedronError> {
        let mut bounds = Vec::with_capacity(self.bounds.len());
        for (min, max) in &self.bounds {
            let lower = scale(min, dilation, work)?.ceil();
            let upper = scale(max, dilation, work)?.floor();
            if lower > upper {
                return Ok(BigRational::zero());
            }
            work.check_value(&lower)?;
            work.check_value(&upper)?;
            bounds.push((lower, upper));
        }
        let lattice_resource = PolyhedronResource::LatticeCandidates;
        let box_size = bounds.iter().try_fold(1usize, |size, (lower, upper)| {
            let width = (upper.numer() - lower.numer() + 1u8).to_usize()?;
            size.checked_mul(width)
        });
        work.charge_lattice_candidates(box_size.ok_or_else(|| work.error(lattice_resource))?)?;

        let origins = self
            .dependent
            .iter()
            .map(|coordinate| scale(&coordinate.offset, dilation, work))
            .collect::<Result<Vec<_>, _>>()?;
        let right_sides = self
            .inequalities
            .iter()
            .map(|row| scale(row.bound(), dilation, work))
            .collect::<Result<Vec<_>, _>>()?;
        let mut count = 0usize;
        let mut projected: Vec<_> = bounds.iter().map(|(lower, _)| lower.clone()).collect();
        let mut point = vec![BigRational::zero(); self.axes.len() + self.dependent.len()];
        loop {
            crate::check_cancelled()?;
            if self.contains_lift(&projected, &origins, &right_sides, &mut point, work)? {
                count += 1;
            }
            if !advance(&mut projected, &bounds) {
                break;
            }
        }
        let value = BigRational::from_integer(count.into());
        work.check_value(&value)?;
        Ok(value)
    }

    fn contains_lift(
        &self,
        projected: &[BigRational],
        origins: &[BigRational],
        right_sides: &[BigRational],
        point: &mut [BigRational],
        work: &mut Work,
    ) -> Result<bool, PolyhedronError> {
        // The unique lift of a projected lattice point need not itself be integral.
        for (coordinate, origin) in self.dependent.iter().zip(origins) {
            work.charge(1)?;
            let value = origin + work.dot(&coordinate.coefficients, projected)?;
            work.check_value(&value)?;
            if !value.is_integer() {
                return Ok(false);
            }
            point[coordinate.index] = value;
        }
        for (&axis, value) in self.axes.iter().zip(projected) {
            point[axis].clone_from(value);
        }
        for (row, bound) in self.inequalities.iter().zip(right_sides) {
            if &work.dot(row.normal(), point)? > bound {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn dependent_coordinates(
    points: &[Vec<BigRational>],
    projected: &[Vec<BigRational>],
    axes: &[usize],
    work: &mut Work,
) -> Result<Vec<AffineForm>, PolyhedronError> {
    let dependent: Vec<_> = (0..points[0].len())
        .filter(|index| axes.binary_search(index).is_err())
        .collect();
    if dependent.is_empty() {
        return Ok(Vec::new());
    }
    let (rows, width, outputs) = (points.len(), axes.len() + 1, dependent.len());
    // Precharge dense arithmetic and check rational coefficients at each matrix boundary.
    let cells = width.saturating_mul(width + outputs);
    work.charge(cells.saturating_mul(2 * rows + 4 * width + 1))?;
    let inputs = projected
        .iter()
        .flat_map(|point| {
            std::iter::once(RationalFunction::one())
                .chain(point.iter().cloned().map(RationalFunction::from_rational))
        })
        .collect();
    let values = points
        .iter()
        .flat_map(|point| dependent.iter().map(|&axis| point[axis].clone().into()))
        .collect();
    let inputs = RationalFunctionMatrix::new(rows, width, inputs)?;
    let values = RationalFunctionMatrix::new(rows, outputs, values)?;
    // The affine chart makes X = [1 | projected vertices] full column rank.
    // Thus XᵀX is invertible, and the consistent system XB = Y has the same solution.
    let transpose = inputs.transpose()?;
    let gram = transpose.mul(&inputs)?;
    let rhs = transpose.mul(&values)?;
    let rational =
        |value: &RationalFunction| value.as_rational().expect("matrix of rational constants");
    for value in gram.entries().iter().chain(rhs.entries()) {
        work.check_value(&rational(value))?;
    }
    let solution = gram.solve(&rhs)?;
    dependent
        .into_iter()
        .enumerate()
        .map(|(column, index)| {
            let offset = rational(&solution[(0, column)]);
            work.check_value(&offset)?;
            let mut coefficients = Vec::with_capacity(axes.len());
            for row in 1..width {
                let coefficient = rational(&solution[(row, column)]);
                work.check_value(&coefficient)?;
                coefficients.push(coefficient);
            }
            Ok(AffineForm {
                index,
                offset,
                coefficients,
            })
        })
        .collect()
}

fn scale(
    value: &BigRational,
    dilation: &BigRational,
    work: &mut Work,
) -> Result<BigRational, PolyhedronError> {
    work.charge(1)?;
    let value = value * dilation;
    work.check_value(&value)?;
    Ok(value)
}

fn advance(point: &mut [BigRational], bounds: &[(BigRational, BigRational)]) -> bool {
    for (coordinate, (lower, upper)) in point.iter_mut().zip(bounds).rev() {
        if &*coordinate < upper {
            *coordinate += BigRational::one();
            return true;
        }
        coordinate.clone_from(lower);
    }
    false
}

fn interpolate(
    nodes: &[BigRational],
    mut values: Vec<BigRational>,
    work: &mut Work,
) -> Result<UniPolynomial, PolyhedronError> {
    for order in 1..nodes.len() {
        for i in (order..nodes.len()).rev() {
            work.charge(3)?;
            let difference = &values[i] - &values[i - 1];
            let gap = &nodes[i] - &nodes[i - order];
            work.check_value(&difference)?;
            work.check_value(&gap)?;
            values[i] = difference / gap;
            work.check_value(&values[i])?;
        }
    }
    let mut piece =
        UniPolynomial::constant(values.pop().expect("each residue has at least one sample"));
    for (node, value) in nodes.iter().zip(values).rev() {
        let width = piece.coefficients().len();
        work.charge(width.saturating_mul(2).saturating_add(1))?;
        piece *= UniPolynomial::from_coefficients([-node, BigRational::one()]);
        for coefficient in piece.coefficients() {
            work.check_value(coefficient)?;
        }
        piece += UniPolynomial::constant(value);
        if let Some(constant) = piece.coefficients().first() {
            work.check_value(constant)?;
        }
    }
    Ok(piece)
}
