//! Exact compressibility roots, certified tangent-plane stability, and eutectics.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::DifferentiationError;
use symrs::math::ball::subdivision::{Branch, Outcome, SubdivisionLimits, subdivide_where};
use symrs::math::ball::{self, BallEvalLimits, RealBall, evaluate_expr};
use symrs::math::high_precision::{BinaryPrecision, HighPrecisionError};
use symrs::{Expr, Symbol, differentiate};
use thiserror::Error;

pub use super::cocrystal::{
    BinaryEndmember, CocrystalError, CocrystalEutecticCertificate, CocrystalProperties,
    certify_cocrystal_eutectic, cocrystal_saturation_residual,
};
pub use super::compressibility::{
    CompressibilityError, CompressibilityLimits, CompressibilityRoot, GibbsRoot,
    GibbsRootCertificate, isolate_compressibility_roots, select_minimum_gibbs_root,
};
pub use super::solid_liquid::{
    EutecticCertificate, FusionProperties, SolidLiquidEquilibrium, SolidLiquidError,
    binary_solid_liquid_equilibrium, certify_binary_eutectic,
};

/// Precision and optional work budgets for closed-simplex subdivision.
#[derive(Clone, Copy, Debug)]
pub struct TpdLimits {
    precision_bits: u32,
    subdivision: SubdivisionLimits,
    max_components: usize,
}

impl Default for TpdLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl TpdLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            precision_bits: 80,
            subdivision: SubdivisionLimits::unbounded(),
            max_components: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_precision_bits(mut self, bits: u32) -> Self {
        self.precision_bits = bits;
        self
    }

    #[must_use]
    pub const fn with_max_cells(mut self, cells: usize) -> Self {
        self.subdivision = self.subdivision.with_max_boxes(cells);
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, depth: usize) -> Self {
        self.subdivision = self.subdivision.with_max_depth(depth);
        self
    }

    #[must_use]
    pub const fn with_max_components(mut self, components: usize) -> Self {
        self.max_components = components;
        self
    }
}

#[derive(Clone, Debug)]
pub enum TpdCertificate {
    /// Nonnegative TPD on the whole closed simplex. The reference has TPD zero.
    Stable { certified_cells: usize },
    /// An exact trial composition and an enclosure with strictly negative upper endpoint.
    Unstable {
        composition: Vec<BigRational>,
        tpd: RealBall,
    },
}

#[derive(Debug, Error)]
pub enum TpdError {
    #[error("reference must be a positive normalized composition with N−1 distinct coordinates")]
    InvalidComposition,
    #[error("TPD certification exceeded the component limit")]
    ComponentLimit,
    #[error("neither simplex coverage nor a negative TPD witness was certified within the limits")]
    Uncertified,
    #[error(transparent)]
    Precision(#[from] HighPrecisionError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Ball(#[from] ball::Error),
}

/// Certifies the activity-form Michelsen TPD at fixed temperature and pressure.
///
/// `excess` is the dimensionless molar excess Gibbs energy written in the first
/// N−1 mole-fraction coordinates, with the last already replaced by `1 − Σxᵢ`
/// and non-composition parameters specialized. `reference` includes all N mole
/// fractions. The ideal part uses the continuous limit `0 ln 0 = 0`.
///
/// TPD is the relative entropy plus the excess Gibbs tangent remainder. Direct
/// interval bounds cover cells away from the reference; bounds on excess
/// curvature can certify cells that touch it. An indeterminate result,
/// unsupported expression, or domain failure is not stability.
pub fn certify_tangent_plane_distance(
    excess: &Expr,
    coordinates: &[Symbol],
    reference: &[BigRational],
    limits: TpdLimits,
) -> Result<TpdCertificate, TpdError> {
    if reference.len() > limits.max_components {
        return Err(TpdError::ComponentLimit);
    }
    if coordinates.is_empty()
        || coordinates.len() != reference.len().saturating_sub(1)
        || coordinates.iter().collect::<BTreeSet<_>>().len() != coordinates.len()
        || reference.iter().any(|x| !x.is_positive())
        || !reference.iter().sum::<BigRational>().is_one()
    {
        return Err(TpdError::InvalidComposition);
    }
    let precision = BinaryPrecision::new(limits.precision_bits)?;
    let evaluator = TpdEvaluator::new(excess, coordinates, reference, precision)?;
    let fractions = vec![
        RealBall::from_bounds(BigRational::zero(), BigRational::one(), precision)?;
        coordinates.len()
    ];
    let search = subdivide_where(
        fractions,
        limits.subdivision,
        |cell| cell.iter().map(RealBall::lower).sum::<BigRational>() <= BigRational::one(),
        |cell| {
            if evaluator.certify_cell(cell)? {
                return Ok(Branch::Accept);
            }
            let mut composition = trial(cell);
            let point: Vec<_> = composition
                .iter()
                .map(|x| RealBall::from_rational(x, precision))
                .collect();
            if let Some(tpd) = enclosure(evaluator.tpd(&point))?
                && tpd.is_strictly_negative()
            {
                composition.push(BigRational::one() - composition.iter().sum::<BigRational>());
                return Ok(Branch::Witness(TpdCertificate::Unstable {
                    composition,
                    tpd,
                }));
            }
            Ok(Branch::Split)
        },
    )?;
    match search {
        Outcome::Covered { leaves } => Ok(TpdCertificate::Stable {
            certified_cells: leaves,
        }),
        Outcome::Witness(witness) => Ok(witness),
        Outcome::Unresolved(_) | Outcome::BoxLimit => Err(TpdError::Uncertified),
    }
}

/// Binary specialization: `x` and `1 − x` are the two mole fractions.
pub fn certify_binary_tpd(
    excess: &Expr,
    x: &Symbol,
    reference: &BigRational,
    limits: TpdLimits,
) -> Result<TpdCertificate, TpdError> {
    certify_tangent_plane_distance(
        excess,
        std::slice::from_ref(x),
        &[reference.clone(), BigRational::one() - reference],
        limits,
    )
}

struct TpdEvaluator<'a> {
    excess: &'a Expr,
    coordinates: &'a [Symbol],
    reference: &'a [BigRational],
    precision: BinaryPrecision,
    excess_at_reference: RealBall,
    log_reference: Vec<RealBall>,
    slope_at_reference: Vec<RealBall>,
    hessian: Vec<Vec<Expr>>,
}

impl<'a> TpdEvaluator<'a> {
    fn new(
        excess: &'a Expr,
        coordinates: &'a [Symbol],
        reference: &'a [BigRational],
        precision: BinaryPrecision,
    ) -> Result<Self, TpdError> {
        let gradient = coordinates
            .iter()
            .map(|x| differentiate(excess, x))
            .collect::<Result<Vec<_>, _>>()?;
        let hessian = gradient
            .iter()
            .enumerate()
            .map(|(i, slope)| {
                coordinates[i..]
                    .iter()
                    .map(|x| differentiate(slope, x))
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        let singleton = |x| RealBall::from_rational(x, precision);
        let bindings = coordinates
            .iter()
            .cloned()
            .zip(reference.iter().map(singleton))
            .collect();
        let evaluate = |expr| evaluate_expr(expr, precision, &bindings, BallEvalLimits::default());
        Ok(Self {
            excess,
            coordinates,
            reference,
            precision,
            hessian,
            excess_at_reference: evaluate(excess)?,
            log_reference: reference
                .iter()
                .map(|z| singleton(z).ln())
                .collect::<Result<_, _>>()?,
            slope_at_reference: gradient.iter().map(evaluate).collect::<Result<_, _>>()?,
        })
    }

    fn certify_cell(&self, cell: &[RealBall]) -> Result<bool, ball::Error> {
        let hull: Vec<_> = cell
            .iter()
            .zip(self.reference)
            .map(|(x, z)| x.hull(&RealBall::from_rational(z, self.precision)))
            .collect();
        if enclosure(self.curvature_lower_bound(&hull))?.is_some_and(|certified| certified) {
            return Ok(true);
        }
        Ok(enclosure(self.tpd(cell))?.is_some_and(|bound| !bound.lower().is_negative()))
    }

    fn curvature_lower_bound(&self, hull: &[RealBall]) -> ball::Result<bool> {
        let fractions = fractions(hull, self.precision)?;
        let bindings = self.bindings(&fractions);
        self.evaluate(self.excess, &bindings)?;
        let ideal_floor = ideal_curvature_floor(&fractions);
        let mut row_bounds = vec![ideal_floor; self.coordinates.len()];
        for (i, row) in self.hessian.iter().enumerate() {
            for (j, entry) in (i..).zip(row) {
                let bound = self.evaluate(entry, &bindings)?;
                if i == j {
                    row_bounds[i] += bound.lower();
                } else {
                    let max_abs = bound.abs().upper();
                    row_bounds[i] -= &max_abs;
                    row_bounds[j] -= max_abs;
                }
            }
        }
        Ok(row_bounds.iter().all(|bound| !bound.is_negative()))
    }

    fn tpd(&self, cell: &[RealBall]) -> ball::Result<RealBall> {
        let w = fractions(cell, self.precision)?;
        let bindings = self.bindings(&w);
        let mut tpd = self
            .evaluate(self.excess, &bindings)?
            .sub(&self.excess_at_reference);
        for ((wi, zi), slope) in w.iter().zip(self.reference).zip(&self.slope_at_reference) {
            tpd = tpd.sub(
                &wi.sub(&RealBall::from_rational(zi, self.precision))
                    .mul(slope),
            );
        }
        for (wi, log_zi) in w.iter().zip(&self.log_reference) {
            tpd = tpd.add(&x_log_x(wi)?.sub(&wi.mul(log_zi)));
        }
        Ok(tpd)
    }

    fn bindings(&self, fractions: &[RealBall]) -> BTreeMap<Symbol, RealBall> {
        self.coordinates
            .iter()
            .cloned()
            .zip(fractions.iter().cloned())
            .collect()
    }

    fn evaluate(
        &self,
        expr: &Expr,
        bindings: &BTreeMap<Symbol, RealBall>,
    ) -> ball::Result<RealBall> {
        evaluate_expr(expr, self.precision, bindings, BallEvalLimits::default())
    }
}

/// Intersect the coordinate box with the simplex and recover the last fraction.
fn fractions(cell: &[RealBall], precision: BinaryPrecision) -> ball::Result<Vec<RealBall>> {
    let slack = BigRational::one() - cell.iter().map(RealBall::lower).sum::<BigRational>();
    let last_lower = (BigRational::one() - cell.iter().map(RealBall::upper).sum::<BigRational>())
        .max(BigRational::zero());
    let mut fractions = cell
        .iter()
        .map(|x| {
            let lo = x.lower();
            let hi = x.upper().min(&lo + &slack);
            RealBall::from_bounds(lo, hi, precision)
        })
        .collect::<ball::Result<Vec<_>>>()?;
    fractions.push(RealBall::from_bounds(last_lower, slack, precision)?);
    Ok(fractions)
}

fn trial(cell: &[RealBall]) -> Vec<BigRational> {
    let sum = cell.iter().map(RealBall::midpoint).sum::<BigRational>();
    if sum <= BigRational::one() {
        return cell.iter().map(|x| x.midpoint().clone()).collect();
    }
    let min_sum = cell.iter().map(RealBall::lower).sum::<BigRational>();
    let scale = (BigRational::one() - &min_sum) / (sum - &min_sum) / num_bigint::BigInt::from(2);
    cell.iter()
        .map(|x| x.lower() + &scale * x.radius())
        .collect()
}

fn enclosure<T>(result: ball::Result<T>) -> ball::Result<Option<T>> {
    match result {
        Ok(bound) => Ok(Some(bound)),
        Err(ball::Error::Domain(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

fn ideal_curvature_floor(fractions: &[RealBall]) -> BigRational {
    let one = BigRational::one();
    if let [x, _] = fractions {
        let least_convex = BigRational::new(1.into(), 2.into()).clamp(x.lower(), x.upper());
        return (&least_convex * (&one - &least_convex)).recip();
    }
    // The ideal Hessian in ambient coordinates is diag(1/xᵢ). On tangent
    // vectors v, Σ vᵢ²/xᵢ ≥ ||v||₁² ≥ 2||v||₂².
    let largest_fraction = fractions[..fractions.len() - 1]
        .iter()
        .map(RealBall::upper)
        .fold(BigRational::zero(), BigRational::max);
    largest_fraction
        .recip()
        .max(BigRational::from_integer(2.into()))
}

fn x_log_x(x: &RealBall) -> ball::Result<RealBall> {
    if x.is_strictly_positive() {
        return Ok(x.mul(&x.ln()?));
    }
    let upper = x.upper();
    let lower = if upper.is_zero() {
        BigRational::zero()
    } else if upper <= BigRational::new(1.into(), 4.into()) {
        // x ln x decreases up to 1/e > 1/4; its limit at zero is zero.
        let endpoint = RealBall::from_rational(&upper, x.precision());
        endpoint.mul(&endpoint.ln()?).lower()
    } else {
        BigRational::new((-1).into(), 2.into())
    };
    RealBall::from_bounds(lower, BigRational::zero(), x.precision())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_regular_solution_has_certified_stable_and_split_regimes() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let mix = &x * (Expr::integer(1) - &x);
        let reference = BigRational::new(1.into(), 2.into());
        let limits = TpdLimits::default();
        for strength in [1, 2] {
            assert!(matches!(
                certify_binary_tpd(
                    &(Expr::integer(strength) * &mix),
                    &variable,
                    &reference,
                    limits
                )
                .unwrap(),
                TpdCertificate::Stable { certified_cells: 1 }
            ));
        }
        let unstable = Expr::integer(3) * mix;
        let TpdCertificate::Unstable { composition, tpd } =
            certify_binary_tpd(&unstable, &variable, &reference, limits).unwrap()
        else {
            panic!("expected a negative TPD witness");
        };
        assert_ne!(composition[0], reference);
        assert!(composition.iter().sum::<BigRational>().is_one());
        assert!(tpd.upper().is_negative());
        assert!(matches!(
            certify_binary_tpd(&unstable, &variable, &reference, limits.with_max_cells(1)),
            Err(TpdError::Uncertified)
        ));
    }

    #[test]
    fn convex_neighborhood_and_subdivision_cover_a_nonconvex_liquid() {
        let x = Expr::symbol("x");
        let f = Expr::integer(3) * &x * (Expr::integer(1) - &x);
        let dilute = BigRational::new(1.into(), 40.into());
        let certificate =
            certify_binary_tpd(&f, &Symbol::new("x"), &dilute, TpdLimits::default()).unwrap();
        assert!(
            matches!(certificate, TpdCertificate::Stable { certified_cells } if certified_cells > 1)
        );
    }

    #[test]
    fn ideal_ternary_certifies_the_entire_simplex() {
        let third = BigRational::new(1.into(), 3.into());
        assert!(matches!(
            certify_tangent_plane_distance(
                &Expr::integer(0),
                &[Symbol::new("x"), Symbol::new("y")],
                &[third.clone(), third.clone(), third],
                TpdLimits::default()
            )
            .unwrap(),
            TpdCertificate::Stable { certified_cells: 1 }
        ));
    }
}
