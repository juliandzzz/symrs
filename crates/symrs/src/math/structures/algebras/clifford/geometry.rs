use num_traits::Zero;
use symrs_core::Expr;

use super::CliffordError;
use super::multivector::{MetricSignature, Multivector, ratio};

/// Plane-based projective geometry: planes are vectors, lines are bivectors,
/// and points are trivectors. The last basis vector is null.
pub struct Pga3d;

/// Conformal geometry over `(4, 1)`. Points are conformal null vectors; lines
/// and circles are outer-product null-space blades. The `plane` and `sphere`
/// constructors return inner-product null-space (metric dual) vectors.
pub struct Cga3d;

impl Pga3d {
    pub const SIGNATURE: MetricSignature = MetricSignature::PGA_3D;

    pub fn point(position: [Expr; 3]) -> Multivector {
        Self::homogeneous_point(position, Expr::integer(1))
    }

    /// A zero weight denotes an ideal point (a direction).
    pub fn homogeneous_point(position: [Expr; 3], weight: Expr) -> Multivector {
        let [x, y, z] = position;
        vector(Self::SIGNATURE, [x, y, z, weight]).dual()
    }

    /// A finite point’s Cartesian coordinates, including a nonzero weight guard
    /// if its homogeneous weight is not known to be nonzero.
    pub fn point_coordinates(point: &Multivector) -> Result<[Expr; 3], CliffordError> {
        point.require_signature(Self::SIGNATURE)?;
        if !point.is_pure_grade(3) {
            return Err(CliffordError::InvalidFinitePoint);
        }
        let coordinates = point.undual();
        let weight = coordinates.coefficient(1 << 3)?;
        if weight.as_rational().is_some_and(Zero::is_zero) {
            return Err(CliffordError::InvalidFinitePoint);
        }
        let inverse = Expr::pow(weight, -1)?;
        let [x, y, z] = [
            coordinates.coefficient(1)?,
            coordinates.coefficient(2)?,
            coordinates.coefficient(4)?,
        ];
        Ok([x, y, z].map(|coordinate| Expr::mul([inverse.clone(), coordinate])))
    }

    /// The plane `normal · x + offset = 0`.
    pub fn plane(normal: [Expr; 3], offset: Expr) -> Multivector {
        let [x, y, z] = normal;
        vector(Self::SIGNATURE, [x, y, z, offset])
    }

    pub fn line(first: [Expr; 3], second: [Expr; 3]) -> Result<Multivector, CliffordError> {
        Self::join(&Self::point(first), &Self::point(second))
    }

    /// Exterior intersection, e.g. two planes produce a line.
    pub fn meet(first: &Multivector, second: &Multivector) -> Result<Multivector, CliffordError> {
        first.require_signature(Self::SIGNATURE)?;
        first.outer_product(second)
    }

    /// Regressive join, e.g. two points produce a line.
    pub fn join(first: &Multivector, second: &Multivector) -> Result<Multivector, CliffordError> {
        first.require_signature(Self::SIGNATURE)?;
        first.regressive_product(second)
    }

    /// Unit translator acting by sandwich on both points and planes.
    pub fn translator(displacement: [Expr; 3]) -> Multivector {
        let [x, y, z] = displacement;
        translator(Self::SIGNATURE, [(0b1001, x), (0b1010, y), (0b1100, z)], 1)
    }

    /// A spatial rotation about the origin followed by a translation.
    pub fn motor(
        rotation_plane: &Multivector,
        angle: Expr,
        displacement: [Expr; 3],
    ) -> Result<Multivector, CliffordError> {
        rigid_motor(rotation_plane, angle, Self::translator(displacement))
    }
}

impl Cga3d {
    pub const SIGNATURE: MetricSignature = MetricSignature::CGA_3D;

    /// The null origin `nₒ = (e₋ − e₊) / 2`.
    pub fn origin() -> Multivector {
        Self::point([0, 0, 0].map(Expr::integer))
    }

    /// The null infinity `n∞ = e₋ + e₊`, with `nₒ · n∞ = −1`.
    pub fn infinity() -> Multivector {
        vector(Self::SIGNATURE, [0, 0, 0, 1, 1].map(Expr::integer))
    }

    pub fn point(position: [Expr; 3]) -> Multivector {
        Self::point_offset(position, Expr::integer(0))
    }

    /// Inner-product null-space sphere, `P(center) − radius_squared * n∞ / 2`.
    /// A signed squared radius is allowed, so algebraic imaginary spheres are retained.
    pub fn sphere(center: [Expr; 3], radius_squared: Expr) -> Multivector {
        Self::point_offset(center, radius_squared)
    }

    /// Inner-product null-space plane `normal · x + offset = 0`.
    pub fn plane(normal: [Expr; 3], offset: Expr) -> Multivector {
        let [x, y, z] = normal;
        let coefficient = Expr::mul([Expr::integer(-1), offset]);
        vector(Self::SIGNATURE, [x, y, z, coefficient.clone(), coefficient])
    }

    /// Outer-product line `P(a) ∧ P(b) ∧ n∞`.
    pub fn line(first: [Expr; 3], second: [Expr; 3]) -> Result<Multivector, CliffordError> {
        Self::circle_with(first, second, &Self::infinity())
    }

    /// Outer-product circle `P(a) ∧ P(b) ∧ P(c)` (a line for collinear points).
    pub fn circle(
        first: [Expr; 3],
        second: [Expr; 3],
        third: [Expr; 3],
    ) -> Result<Multivector, CliffordError> {
        Self::circle_with(first, second, &Self::point(third))
    }

    /// Outer-product plane, obtained by joining a circle and infinity.
    pub fn plane_through(points: [[Expr; 3]; 3]) -> Result<Multivector, CliffordError> {
        let [first, second, third] = points;
        Self::circle(first, second, third)?.outer_product(&Self::infinity())
    }

    /// Outer-product sphere through four points (flat when the points are coplanar).
    pub fn sphere_through(points: [[Expr; 3]; 4]) -> Result<Multivector, CliffordError> {
        let [first, second, third, fourth] = points;
        Self::circle(first, second, third)?.outer_product(&Self::point(fourth))
    }

    /// Meets two outer-product primitives via their metric duals. For example,
    /// the meet of a sphere and a secant plane is a circle.
    pub fn meet(first: &Multivector, second: &Multivector) -> Result<Multivector, CliffordError> {
        first.require_signature(Self::SIGNATURE)?;
        second.require_signature(Self::SIGNATURE)?;
        first
            .metric_dual()?
            .outer_product(&second.metric_dual()?)?
            .metric_undual()
    }

    /// Joins independent outer-product primitives by wedging them.
    pub fn join(first: &Multivector, second: &Multivector) -> Result<Multivector, CliffordError> {
        first.require_signature(Self::SIGNATURE)?;
        first.outer_product(second)
    }

    pub fn translator(displacement: [Expr; 3]) -> Multivector {
        let [x, y, z] = displacement;
        translator(
            Self::SIGNATURE,
            [
                (0b01001, x.clone()),
                (0b01010, y.clone()),
                (0b01100, z.clone()),
                (0b10001, x),
                (0b10010, y),
                (0b10100, z),
            ],
            -1,
        )
    }

    pub fn motor(
        rotation_plane: &Multivector,
        angle: Expr,
        displacement: [Expr; 3],
    ) -> Result<Multivector, CliffordError> {
        rigid_motor(rotation_plane, angle, Self::translator(displacement))
    }

    fn point_offset([x, y, z]: [Expr; 3], squared_radius: Expr) -> Multivector {
        let offset = Expr::add([
            Expr::mul([x.clone(), x.clone()]),
            Expr::mul([y.clone(), y.clone()]),
            Expr::mul([z.clone(), z.clone()]),
            Expr::mul([Expr::integer(-1), squared_radius]),
        ]);
        vector(
            Self::SIGNATURE,
            [x, y, z, half_sum(&offset, -1), half_sum(&offset, 1)],
        )
    }

    fn circle_with(
        first: [Expr; 3],
        second: [Expr; 3],
        third: &Multivector,
    ) -> Result<Multivector, CliffordError> {
        Self::point(first)
            .outer_product(&Self::point(second))?
            .outer_product(third)
    }
}

fn rigid_motor(
    rotation_plane: &Multivector,
    angle: Expr,
    translation: Multivector,
) -> Result<Multivector, CliffordError> {
    rotation_plane.require_signature(translation.signature())?;
    if rotation_plane.terms().any(|(mask, _)| mask & !0b111 != 0) {
        return Err(CliffordError::InvalidRotationPlane);
    }
    translation.geometric_product(&rotation_plane.rotor(angle)?)
}

fn translator<const N: usize>(
    signature: MetricSignature,
    nilpotent: [(u16, Expr); N],
    sign: i32,
) -> Multivector {
    let terms = std::iter::once((0, Expr::integer(1))).chain(
        nilpotent
            .into_iter()
            .map(|(mask, coefficient)| (mask, Expr::mul([ratio(sign, 2), coefficient]))),
    );
    Multivector::from_terms(signature, terms).expect("fixed translator basis")
}

fn vector<const N: usize>(signature: MetricSignature, coordinates: [Expr; N]) -> Multivector {
    Multivector::from_terms(
        signature,
        coordinates
            .into_iter()
            .enumerate()
            .map(|(i, x)| (1 << i, x)),
    )
    .expect("fixed primitive basis")
}

fn half_sum(offset: &Expr, value: i32) -> Expr {
    Expr::mul([
        ratio(1, 2),
        Expr::add([offset.clone(), Expr::integer(value)]),
    ])
}
