use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::LatticeError;
use super::combinatorics::{factorial, tableau_count};
use symrs::math::combinatorics::partition_shapes;

/// Infinite hypercubic SU(N) lattice with Wilson plaquette weight
/// exp[(β/N) Re Tr Uₚ] and observable Tr U(C)/N. The trace expectation is real.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WilsonLattice {
    colors: usize,
    dimension: usize,
}

/// A truncated Wilson expectation β^valuation ∑ cᵢ β^i.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WilsonSeries {
    valuation: usize,
    coefficients: Vec<BigRational>,
}

/// A dimensionless series −log(β × leading_scale) + ∑ cᵢ β^i.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreutzSeries {
    leading_scale: BigRational,
    analytic: Vec<BigRational>,
}

impl WilsonSeries {
    /// Power of β in the leading term (the area for a nondegenerate rectangle).
    pub fn valuation(&self) -> usize {
        self.valuation
    }

    /// Exact coefficients starting at `valuation`, including zeros through the requested order.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }
}

impl CreutzSeries {
    /// Positive rational coefficient of β inside the leading logarithm.
    pub fn leading_scale(&self) -> &BigRational {
        &self.leading_scale
    }

    /// Analytic remainder in ascending degree, starting with coefficient zero at degree zero.
    pub fn analytic_coefficients(&self) -> &[BigRational] {
        &self.analytic
    }
}

impl WilsonLattice {
    /// Constructs the pure gauge Wilson action with `colors` colors in `dimension` Euclidean
    /// lattice dimensions.
    ///
    /// # Errors
    /// Both arguments must be at least two.
    pub fn new(colors: usize, dimension: usize) -> Result<Self, LatticeError> {
        if colors < 2 {
            return Err(LatticeError::WilsonColors);
        }
        if dimension < 2 {
            return Err(LatticeError::WilsonLatticeDimension);
        }
        Ok(Self { colors, dimension })
    }

    /// Maximum implemented order above the leading β power. In two dimensions the
    /// plaquettes are independent in axial gauge. In higher dimensions this API stops
    /// before contributions from nonplanar surfaces.
    pub fn max_relative_order(self) -> usize {
        if self.dimension == 2 { 12 } else { 2 }
    }

    /// Strong-coupling series of a planar rectangular loop with sides measured in lattice
    /// spacings. A zero side represents a backtracking loop with expectation one.
    ///
    /// # Errors
    /// Rejects an order above [`Self::max_relative_order`] or an area overflowing `usize`.
    pub fn rectangle(
        self,
        width: usize,
        height: usize,
        relative_order: usize,
    ) -> Result<WilsonSeries, LatticeError> {
        self.check_relative_order(relative_order)?;
        let area = width
            .checked_mul(height)
            .ok_or(LatticeError::AreaOverflow)?;
        let mut unit = vec![BigRational::zero(); relative_order + 1];
        unit[0] = BigRational::one();
        if area == 0 {
            return Ok(WilsonSeries {
                valuation: area,
                coefficients: unit,
            });
        }
        let mut block = self.fundamental_coefficient(relative_order);
        let mut exponent = area;
        while exponent > 0 {
            if exponent % 2 == 1 {
                unit = truncated_product(&unit, &block);
            }
            exponent /= 2;
            if exponent > 0 {
                block = truncated_product(&block, &block);
            }
        }
        Ok(WilsonSeries {
            valuation: area,
            coefficients: unit,
        })
    }

    /// The area coefficient σa² in −log W; β is in the Wilson-action normalization.
    /// The log scale for SU(2) is 1/4 because its fundamental trace is real. For
    /// SU(3) a determinant invariant generates an analytic term already at order β.
    ///
    /// # Errors
    /// Rejects an order above [`Self::max_relative_order`].
    pub fn string_tension(self, relative_order: usize) -> Result<CreutzSeries, LatticeError> {
        self.check_relative_order(relative_order)?;
        let mut series = self.fundamental_coefficient(relative_order);
        let leading_scale = series[0].clone();
        for coeff in &mut series {
            *coeff /= &leading_scale;
        }
        let mut analytic = vec![BigRational::zero(); series.len()];
        // Solve F' = −F (−log F)' degree by degree with F(0) = 1.
        for k in 1..series.len() {
            let correction = (1..k)
                .map(|j| &analytic[j] * &series[k - j] * BigInt::from(j))
                .sum::<BigRational>();
            analytic[k] = -&series[k] - correction / BigInt::from(k);
        }
        Ok(CreutzSeries {
            leading_scale,
            analytic,
        })
    }

    /// Series of −log[W(w,h) W(w−1,h−1) / (W(w,h−1) W(w−1,h))].
    /// At the supported orders the mixed difference of rectangle areas is one, so
    /// the series equals [`Self::string_tension`].
    ///
    /// # Errors
    /// Rejects a zero side or an order above [`Self::max_relative_order`].
    pub fn creutz_ratio(
        self,
        width: usize,
        height: usize,
        relative_order: usize,
    ) -> Result<CreutzSeries, LatticeError> {
        if width == 0 || height == 0 {
            return Err(LatticeError::CreutzDimensions);
        }
        self.string_tension(relative_order)
    }

    fn check_relative_order(self, requested: usize) -> Result<(), LatticeError> {
        let limit = self.max_relative_order();
        if requested > limit {
            return Err(LatticeError::WilsonOrder { requested, limit });
        }
        Ok(())
    }

    fn fundamental_coefficient(self, relative_order: usize) -> Vec<BigRational> {
        // Character expansion after axial gauge fixing in 2D. In d > 2, projecting center
        // flux to the loop plane requires at least one base-direction plaquette per enclosed
        // cell. With at most two excess insertions, any mixed or transverse support has a
        // free transverse link; only its trivial character survives. Flux then lies in the
        // loop plane. Extra disconnected trivial factors cancel against the vacuum.
        let max_degree = relative_order + 1;
        let traces = (0..=max_degree + 1)
            .map(|p| trace_power_characters(self.colors, p))
            .collect::<Vec<_>>();
        let colors = BigInt::from(self.colors);
        let action_scale = &colors * 2u8;
        let factorials = (0..=max_degree).map(factorial).collect::<Vec<_>>();
        let mut vacuum = Vec::with_capacity(max_degree + 1);
        let mut moment = Vec::with_capacity(max_degree + 1);
        let mut scale = BigInt::one();
        for degree in 0..=max_degree {
            let mut vacuum_weight = BigInt::zero();
            let mut moment_weight = BigInt::zero();
            for p in 0..=degree {
                let q = degree - p;
                let choose = &factorials[degree] / (&factorials[p] * &factorials[q]);
                vacuum_weight += &choose * trace_moment(&traces[p], &traces[q]);
                moment_weight += choose * trace_moment(&traces[p + 1], &traces[q]);
            }
            let normalization = &factorials[degree] * &scale;
            vacuum.push(BigRational::new(vacuum_weight, normalization.clone()));
            moment.push(BigRational::new(moment_weight, normalization * &colors));
            scale *= &action_scale;
        }
        // The fundamental moment has zero constant coefficient; divide out β before taking
        // the normalized expectation. The vacuum series has constant coefficient one.
        let mut quotient = Vec::with_capacity(max_degree);
        for k in 0..=relative_order {
            let correction = (0..k)
                .map(|j| &quotient[j] * &vacuum[k - j])
                .sum::<BigRational>();
            quotient.push(&moment[k + 1] - correction);
        }
        quotient
    }
}

fn trace_power_characters(colors: usize, power: usize) -> BTreeMap<Vec<usize>, BigInt> {
    // Schur–Weyl: (Tr U)^p decomposes with multiplicities f^λ. On SU(N),
    // removing a full column of height N multiplies a character by det(U)^−1 = 1.
    partition_shapes(power)
        .filter(|shape| shape.len() <= colors)
        .map(|mut shape| {
            let multiplicity = tableau_count(&shape);
            if shape.len() == colors {
                let determinant_power = shape[colors - 1];
                for width in &mut shape {
                    *width -= determinant_power;
                }
                shape.retain(|&width| width != 0);
            }
            // At fixed total size at most one λ has a given reduced SU(N) label.
            (shape, multiplicity)
        })
        .collect()
}

fn trace_moment(
    left: &BTreeMap<Vec<usize>, BigInt>,
    right: &BTreeMap<Vec<usize>, BigInt>,
) -> BigInt {
    left.iter()
        .filter_map(|(shape, multiplicity)| Some(multiplicity * right.get(shape)?))
        .sum()
}

fn truncated_product(left: &[BigRational], right: &[BigRational]) -> Vec<BigRational> {
    (0..left.len())
        .map(|k| (0..=k).map(|j| &left[j] * &right[k - j]).sum())
        .collect()
}
