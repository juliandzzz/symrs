//! Newman–Penrose Weyl scalars and the Jordan classification of four-dimensional Lorentzian curvature.

use symrs::Expr;
use thiserror::Error;

use crate::metric::{Curvature, MetricTensor, Signature};
use crate::scalar::{is_zero, negate, normalize, scale};
use crate::{CoordinateTensor, GeometryError};

/// An exact complex scalar represented by two real symbolic expressions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComplexExpr {
    real: Expr,
    imaginary: Expr,
}

/// A normalized Newman–Penrose tetrad in a four-dimensional Lorentzian chart.
#[derive(Clone, Debug)]
pub struct NullTetrad {
    metric: MetricTensor,
    vectors: [Vector; 4],
}

/// The five exact Newman–Penrose scalars, in order Ψ₀ through Ψ₄.
#[derive(Clone, Debug)]
pub struct WeylScalars([ComplexExpr; 5]);

/// Petrov type of the self-dual Weyl operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PetrovType {
    O,
    N,
    III,
    D,
    II,
    I,
}

/// A tetrad that cannot be certified against the requested metric.
#[derive(Debug, Error)]
pub enum PetrovError {
    #[error("Newman–Penrose tetrads require four coordinates, got {0}")]
    Dimension(usize),
    #[error("Newman–Penrose tetrads require Lorentzian signature")]
    NonLorentzian,
    #[error("curvature must be computed from the metric certified by this tetrad")]
    MetricMismatch,
    #[error("m_bar is not certified to equal the complex conjugate of m at axis {axis}")]
    Conjugation { axis: usize },
    #[error("tetrad Gram entry ({first}, {second}) does not normalize to its required value")]
    Gram { first: usize, second: usize },
    #[error("the tetrad does not certify inverse metric completeness at ({row}, {column})")]
    Completeness { row: usize, column: usize },
    #[error(transparent)]
    Geometry(#[from] GeometryError),
}

impl ComplexExpr {
    /// Constructs `real + i imaginary` from two real expressions.
    pub fn new(real: Expr, imaginary: Expr) -> Self {
        Self { real, imaginary }
    }

    pub fn real(&self) -> &Expr {
        &self.real
    }

    pub fn imaginary(&self) -> &Expr {
        &self.imaginary
    }

    fn from_real(real: Expr) -> Self {
        Self::new(real, Expr::integer(0))
    }

    fn conjugate(&self) -> Self {
        Self::new(self.real.clone(), negate(self.imaginary.clone()))
    }

    fn mul(&self, rhs: &Self) -> Self {
        Self::new(
            Expr::add([
                Expr::mul([self.real.clone(), rhs.real.clone()]),
                negate(Expr::mul([self.imaginary.clone(), rhs.imaginary.clone()])),
            ]),
            Expr::add([
                Expr::mul([self.real.clone(), rhs.imaginary.clone()]),
                Expr::mul([self.imaginary.clone(), rhs.real.clone()]),
            ]),
        )
    }

    fn times_real(&self, factor: &Expr) -> Self {
        Self::new(
            Expr::mul([factor.clone(), self.real.clone()]),
            Expr::mul([factor.clone(), self.imaginary.clone()]),
        )
    }

    fn scale(&self, numerator: i64, denominator: i64) -> Self {
        Self::new(
            scale(self.real.clone(), numerator, denominator),
            scale(self.imaginary.clone(), numerator, denominator),
        )
    }

    fn sum(values: impl IntoIterator<Item = Self>) -> Result<Self, GeometryError> {
        let (real, imaginary): (Vec<_>, Vec<_>) =
            values.into_iter().map(|z| (z.real, z.imaginary)).unzip();
        Self::new(Expr::add(real), Expr::add(imaginary)).normalized()
    }

    fn normalized(self) -> Result<Self, GeometryError> {
        Ok(Self::new(normalize(self.real)?, normalize(self.imaginary)?))
    }

    fn is_zero(&self) -> bool {
        is_zero(&self.real) && is_zero(&self.imaginary)
    }
}

impl NullTetrad {
    /// Certifies complex conjugation, the full Gram matrix, and inverse metric completeness.
    /// Components are contravariant and ordered as in the metric chart. With mostly-plus
    /// signature the only nonzero pairings are `l·n = -1` and `m·m_bar = 1`, and their
    /// transposes; mostly-minus reverses both signs.
    pub fn new(
        metric: &MetricTensor,
        l: [Expr; 4],
        n: [Expr; 4],
        m: [ComplexExpr; 4],
        m_bar: [ComplexExpr; 4],
    ) -> Result<Self, PetrovError> {
        let tetrad = Self {
            metric: metric.clone(),
            vectors: [
                l.map(ComplexExpr::from_real),
                n.map(ComplexExpr::from_real),
                m,
                m_bar,
            ],
        };
        tetrad.validate(metric)?;
        Ok(tetrad)
    }

    /// The contravariant vectors in order `(l, n, m, m_bar)`.
    pub fn vectors(&self) -> &[[ComplexExpr; 4]; 4] {
        &self.vectors
    }

    /// Certifies that this tetrad also applies to the supplied metric.
    pub fn validate(&self, metric: &MetricTensor) -> Result<(), PetrovError> {
        if metric.dimension() != 4 {
            return Err(PetrovError::Dimension(metric.dimension()));
        }
        metric.require_same_chart(&self.metric)?;
        let signature = metric.signature()?;
        let spatial_sign = if signature == Signature::new(3, 1) {
            1
        } else if signature == Signature::new(1, 3) {
            -1
        } else {
            return Err(PetrovError::NonLorentzian);
        };
        for (axis, (m, m_bar)) in self.vectors[2].iter().zip(&self.vectors[3]).enumerate() {
            if !ComplexExpr::sum([m.conjugate(), m_bar.scale(-1, 1)])?.is_zero() {
                return Err(PetrovError::Conjugation { axis });
            }
        }
        self.validate_gram(metric, spatial_sign)?;
        self.validate_completeness(metric, spatial_sign)
    }

    /// Contracts the fully covariant Weyl tensor of `curvature` with this tetrad.
    /// The curvature must belong to the same chart, metric, and signature domain
    /// used when constructing the tetrad.
    /// Each result retains the common regular domain of the metric and all four vectors.
    /// In the crate’s Riemann convention the slot tuples are `(l,m,l,m)`, `(l,n,l,m)`,
    /// `(l,m,m_bar,n)`, `(l,n,m_bar,n)`, `(n,m_bar,n,m_bar)`, with no additional signs.
    pub fn weyl_scalars(&self, curvature: &Curvature) -> Result<WeylScalars, PetrovError> {
        if !curvature.matches_metric(&self.metric)? {
            return Err(PetrovError::MetricMismatch);
        }
        let c = curvature.weyl()?;
        let [l, n, m, m_bar] = &self.vectors;
        let lm = wedge(l, m)?;
        let ln = wedge(l, n)?;
        let m_bar_n = wedge(m_bar, n)?;
        let scalars = [
            contract_weyl(&c, &lm, &lm)?,
            contract_weyl(&c, &ln, &lm)?,
            contract_weyl(&c, &lm, &m_bar_n)?,
            contract_weyl(&c, &ln, &m_bar_n)?,
            contract_weyl(&c, &m_bar_n, &m_bar_n)?,
        ];
        let domain: Vec<_> = self
            .metric
            .domain_conditions()
            .iter()
            .chain(self.vectors.iter().flatten().flat_map(|z| {
                z.real
                    .domain_conditions()
                    .iter()
                    .chain(z.imaginary.domain_conditions())
            }))
            .cloned()
            .collect();
        Ok(WeylScalars(scalars.map(|z| {
            ComplexExpr::new(
                z.real.with_conditions(domain.iter().cloned()),
                z.imaginary.with_conditions(domain.iter().cloned()),
            )
        })))
    }

    fn validate_gram(&self, metric: &MetricTensor, spatial_sign: i64) -> Result<(), PetrovError> {
        for (first, left) in self.vectors.iter().enumerate() {
            for (second, right) in self.vectors.iter().enumerate().skip(first) {
                let expected = match (first, second) {
                    (0, 1) => -spatial_sign,
                    (2, 3) => spatial_sign,
                    _ => 0,
                };
                let mut terms = vec![ComplexExpr::from_real(Expr::integer(-expected))];
                for (i, a) in left.iter().enumerate() {
                    for (j, b) in right.iter().enumerate() {
                        terms.push(a.mul(b).times_real(&metric.component(i, j)?));
                    }
                }
                if !ComplexExpr::sum(terms)?.is_zero() {
                    return Err(PetrovError::Gram { first, second });
                }
            }
        }
        Ok(())
    }

    fn validate_completeness(
        &self,
        metric: &MetricTensor,
        spatial_sign: i64,
    ) -> Result<(), PetrovError> {
        let [l, n, m, m_bar] = &self.vectors;
        for row in 0..4 {
            for column in row..4 {
                let inverse = metric.inverse_component(row, column)?;
                let residual = ComplexExpr::sum([
                    l[row].mul(&n[column]).scale(-spatial_sign, 1),
                    n[row].mul(&l[column]).scale(-spatial_sign, 1),
                    m[row].mul(&m_bar[column]).scale(spatial_sign, 1),
                    m_bar[row].mul(&m[column]).scale(spatial_sign, 1),
                    ComplexExpr::from_real(negate(inverse)),
                ])?;
                if !residual.is_zero() {
                    return Err(PetrovError::Completeness { row, column });
                }
            }
        }
        Ok(())
    }
}

impl WeylScalars {
    /// Constructs and normalizes scalars already known in Newman–Penrose convention.
    pub fn new(scalars: [ComplexExpr; 5]) -> Result<Self, GeometryError> {
        let [a, b, c, d, e] = scalars;
        Ok(Self([
            a.normalized()?,
            b.normalized()?,
            c.normalized()?,
            d.normalized()?,
            e.normalized()?,
        ]))
    }

    pub fn components(&self) -> &[ComplexExpr; 5] {
        &self.0
    }

    /// Returns `(I, J)` in the normalization `det(λ − Q) = λ³ − I λ − 2 J`.
    pub fn invariants(&self) -> Result<(ComplexExpr, ComplexExpr), GeometryError> {
        let [a, b, c, d, e] = &self.0;
        let c2 = c.mul(c);
        let i = ComplexExpr::sum([a.mul(e), b.mul(d).scale(-4, 1), c2.scale(3, 1)])?;
        let j = ComplexExpr::sum([
            a.mul(c).mul(e),
            b.mul(c).mul(d).scale(2, 1),
            c2.mul(c).scale(-1, 1),
            a.mul(d).mul(d).scale(-1, 1),
            b.mul(b).mul(e).scale(-1, 1),
        ])?;
        Ok((i, j))
    }

    /// Classifies by the minimal polynomial of the self-dual Weyl operator.
    /// For symbolic data the result is generic, not a stratification by parameter values.
    /// Identities between opaque functions outside the exact scalar normalizer must be
    /// reduced by the caller before classification.
    pub fn petrov_type(&self) -> Result<PetrovType, GeometryError> {
        if self.0.iter().all(ComplexExpr::is_zero) {
            return Ok(PetrovType::O);
        }
        let (i, j) = self.invariants()?;
        let nilpotent = i.is_zero() && j.is_zero();
        if !nilpotent && !ComplexExpr::sum([i.mul(&i).mul(&i), j.mul(&j).scale(-27, 1)])?.is_zero()
        {
            return Ok(PetrovType::I);
        }
        let quadratic_vanishes = self.minimal_polynomial_vanishes(&i, &j, nilpotent)?;
        Ok(match (nilpotent, quadratic_vanishes) {
            (true, true) => PetrovType::N,
            (true, false) => PetrovType::III,
            (false, true) => PetrovType::D,
            (false, false) => PetrovType::II,
        })
    }

    fn minimal_polynomial_vanishes(
        &self,
        i: &ComplexExpr,
        j: &ComplexExpr,
        nilpotent: bool,
    ) -> Result<bool, GeometryError> {
        let [a, b, c, d, e] = &self.0;
        // Q in a null bivector basis: no square roots or explicit imaginary unit needed.
        let q = [
            [c.scale(-2, 1), d.scale(-2, 1), b.scale(2, 1)],
            [b.clone(), c.clone(), a.scale(-1, 1)],
            [d.scale(-1, 1), e.scale(-1, 1), c.clone()],
        ];
        let trace_term = i.mul(i).scale(-2, 3);
        for (row, entries) in q.iter().enumerate() {
            for (column, entry) in entries.iter().enumerate() {
                let square = ComplexExpr::sum((0..3).map(|k| entries[k].mul(&q[k][column])))?;
                // For the repeated-root case, I(Q−λ)(Q+2λ), with λ = −3J/I and λ² = I/3.
                let residual = if nilpotent {
                    square
                } else {
                    ComplexExpr::sum(
                        [i.mul(&square), j.mul(entry).scale(-3, 1)]
                            .into_iter()
                            .chain((row == column).then(|| trace_term.clone())),
                    )?
                };
                if !residual.is_zero() {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

type Vector = [ComplexExpr; 4];
type Bivector = [ComplexExpr; 6];

fn wedge(left: &Vector, right: &Vector) -> Result<Bivector, GeometryError> {
    let component = |i: usize, j: usize| {
        ComplexExpr::sum([left[i].mul(&right[j]), left[j].mul(&right[i]).scale(-1, 1)])
    };
    let [a, b, c, d, e, f] = PAIRS.map(|(i, j)| component(i, j));
    Ok([a?, b?, c?, d?, e?, f?])
}

fn contract_weyl(
    weyl: &CoordinateTensor,
    left: &Bivector,
    right: &Bivector,
) -> Result<ComplexExpr, GeometryError> {
    ComplexExpr::sum(PAIRS.iter().zip(left).flat_map(|(&(i, j), a)| {
        PAIRS
            .iter()
            .zip(right)
            .map(move |(&(k, l), b)| a.mul(b).times_real(weyl.at(&[i, j, k, l])))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schwarzschild_is_type_d_in_principal_and_rotated_tetrads() {
        let mass = Expr::symbol("M");
        let r = Expr::symbol("r");
        let metric = MetricTensor::schwarzschild(mass.clone()).unwrap();
        let f = negate(metric.component(0, 0).unwrap());
        let tetrad = spherical_tetrad(&metric, inv(f.clone()), Expr::integer(1), f, inv(r.clone()));
        let curvature = metric.curvature().unwrap();
        let scalars = tetrad.weyl_scalars(&curvature).unwrap();
        let guards = scalars.0[2].real().domain_conditions();
        let theta = Expr::symbol("theta");
        let mut expected = [
            r.clone(),
            2 * &mass - &r,
            Expr::apply("cos", [theta.clone()]).pow_i64(2).unwrap() - 1,
            Expr::apply("Sin", [theta.clone()]),
            Expr::apply("sin", [theta]),
        ]
        .map(symrs::DomainCondition::NonZero);
        expected.sort();
        assert_eq!(guards, expected);
        let psi_2 = negate(Expr::mul([mass, Expr::pow(r, -3).unwrap()]));
        assert_np(
            &scalars,
            [
                Expr::integer(0),
                Expr::integer(0),
                psi_2.clone(),
                Expr::integer(0),
                Expr::integer(0),
            ],
        );
        let (i, j) = scalars.invariants().unwrap();
        assert!(!i.is_zero());
        assert_complex_eq(&i.mul(&i).mul(&i), &j.mul(&j).scale(27, 1));
        assert_eq!(scalars.petrov_type().unwrap(), PetrovType::D);

        let rotated = rotate_about_l(&metric, &tetrad);
        let transformed = rotated.weyl_scalars(&curvature).unwrap();
        assert_np(
            &transformed,
            [
                Expr::integer(0),
                Expr::integer(0),
                psi_2.clone(),
                scale(psi_2.clone(), 3, 1),
                scale(psi_2, 6, 1),
            ],
        );
        let (rotated_i, rotated_j) = transformed.invariants().unwrap();
        assert_complex_eq(&rotated_i, &i);
        assert_complex_eq(&rotated_j, &j);
        assert_eq!(transformed.petrov_type().unwrap(), PetrovType::D);
    }

    #[test]
    fn pp_wave_has_purely_imaginary_psi_four_and_type_n() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let profile = Expr::add([Expr::pow(x, 2).unwrap(), negate(Expr::pow(y, 2).unwrap())]);
        let metric = MetricTensor::pp_wave(profile.clone()).unwrap();
        let [m, m_bar] = transverse_pair(2, 3, Expr::integer(1), Expr::integer(1));
        let [z, one] = [Expr::integer(0), Expr::integer(1)];
        let tetrad = NullTetrad::new(
            &metric,
            [z.clone(), one.clone(), z.clone(), z.clone()],
            [one, scale(profile, 1, 2), z.clone(), z],
            m,
            m_bar,
        )
        .unwrap();
        let scalars = tetrad.weyl_scalars(&metric.curvature().unwrap()).unwrap();
        assert!(scalars.components()[..4].iter().all(ComplexExpr::is_zero));
        assert_complex_eq(
            &scalars.components()[4],
            &ComplexExpr::new(Expr::integer(0), Expr::integer(1)),
        );
        let (i, j) = scalars.invariants().unwrap();
        assert!(i.is_zero() && j.is_zero());
        assert_eq!(scalars.petrov_type().unwrap(), PetrovType::N);
    }

    #[test]
    fn flrw_with_nonconstant_scale_factor_is_type_o() {
        let a = Expr::pow(Expr::symbol("t"), 2).unwrap();
        let metric = MetricTensor::flrw_with_scale_factor(a.clone(), 0).unwrap();
        let inv_a = inv(a);
        let tetrad = spherical_tetrad(
            &metric,
            Expr::integer(1),
            inv_a.clone(),
            inv_a.clone(),
            Expr::mul([inv_a, inv(Expr::symbol("r"))]),
        );
        let curvature = metric.curvature().unwrap();
        assert!(!is_zero(curvature.ricci_scalar()));
        let scalars = tetrad.weyl_scalars(&curvature).unwrap();
        assert!(scalars.components().iter().all(ComplexExpr::is_zero));
        assert_eq!(scalars.petrov_type().unwrap(), PetrovType::O);
    }

    #[test]
    fn equivalent_real_radicals_in_psi_four_are_type_o() {
        let power = |n: i64, d: i64, p: i64, q: i64| {
            Expr::pow_rational(
                Expr::rational(n, d).unwrap(),
                num_rational::BigRational::new(p.into(), q.into()),
            )
            .unwrap()
        };
        let sqrt = |n| power(n, 1, 1, 2);
        let guard = symrs::DomainCondition::NonZero(Expr::symbol("u"));
        for (left, right) in [
            (sqrt(8), scale(sqrt(2), 2, 1)),
            (
                Expr::mul([
                    Expr::add([sqrt(8), Expr::integer(1)]),
                    Expr::add([sqrt(8), Expr::integer(-1)]),
                ]),
                Expr::integer(7),
            ),
            (
                Expr::apply("sqrt", [Expr::integer(12)]),
                scale(sqrt(3), 2, 1),
            ),
            (power(2, 3, 1, 2), scale(sqrt(6), 1, 3)),
            (power(8, 1, -1, 2), scale(sqrt(2), 1, 4)),
            (power(-16, 1, 1, 3), scale(power(2, 1, 1, 3), -2, 1)),
            (power(-16, 1, 2, 3), scale(power(2, 1, 2, 3), 4, 1)),
            (power(4, 1, 1, 4), sqrt(2)),
            (Expr::mul([sqrt(6), sqrt(10)]), scale(sqrt(15), 2, 1)),
            (
                Expr::mul([power(4, 1, 1, 3), power(12, 1, 1, 3)]),
                scale(power(6, 1, 1, 3), 2, 1),
            ),
        ] {
            let residual = Expr::add([left, negate(right)]).with_domain_condition(guard.clone());
            let mut components = std::array::from_fn(|_| ComplexExpr::from_real(Expr::integer(0)));
            components[4] = ComplexExpr::new(residual.clone(), residual);
            let scalars = WeylScalars::new(components).unwrap();
            assert_eq!(scalars.petrov_type().unwrap(), PetrovType::O);
            let psi = &scalars.components()[4];
            for part in [psi.real(), psi.imaginary()] {
                assert!(part.is_zero());
                assert!(part.domain_conditions().contains(&guard));
            }
        }
    }

    #[test]
    fn distinct_radicals_in_psi_four_still_give_type_n() {
        let root = |n: i32| Expr::apply("sqrt", [Expr::integer(n)]);
        let mut components = std::array::from_fn(|_| ComplexExpr::from_real(Expr::integer(0)));
        components[4] = ComplexExpr::from_real(Expr::add([root(8), negate(root(12))]));
        let scalars = WeylScalars::new(components).unwrap();
        assert_eq!(scalars.petrov_type().unwrap(), PetrovType::N);
    }

    #[test]
    fn large_radicands_preserve_dependencies_between_atoms() {
        let root = Expr::apply("sqrt", [Expr::integer(1_u128 << 81)]);
        let equivalent = Expr::mul([
            Expr::integer(1_u64 << 40),
            Expr::apply("sqrt", [Expr::integer(2)]),
        ]);
        let mut components = std::array::from_fn(|_| ComplexExpr::from_real(Expr::integer(0)));
        components[4] = ComplexExpr::from_real(Expr::add([root, negate(equivalent)]));
        let scalars = WeylScalars::new(components).unwrap();
        assert_eq!(scalars.petrov_type().unwrap(), PetrovType::O);
    }

    #[test]
    fn minimal_polynomial_distinguishes_all_six_types() {
        for (components, expected) in [
            ([0, 0, 0, 0, 0], PetrovType::O),
            ([0, 0, 0, 0, 1], PetrovType::N),
            ([0, 0, 0, 1, 0], PetrovType::III),
            ([0, 0, 1, 0, 0], PetrovType::D),
            ([0, 0, 1, 0, 1], PetrovType::II),
            ([1, 0, 0, 0, 1], PetrovType::I),
        ] {
            let scalars =
                WeylScalars::new(components.map(|x| ComplexExpr::from_real(Expr::integer(x))))
                    .unwrap();
            assert_eq!(scalars.petrov_type().unwrap(), expected);
        }
    }

    #[test]
    fn tetrad_validation_checks_signature_conjugation_and_normalization() {
        let metric = MetricTensor::minkowski(4).unwrap();
        let [m, m_bar] = transverse_pair(2, 3, Expr::integer(1), Expr::integer(1));
        let [z, one] = [Expr::integer(0), Expr::integer(1)];
        let l = [one.clone(), one.clone(), z.clone(), z.clone()];
        let n = [scale(one.clone(), 1, 2), scale(one, -1, 2), z.clone(), z];
        let tetrad =
            NullTetrad::new(&metric, l.clone(), n.clone(), m.clone(), m_bar.clone()).unwrap();
        assert!(matches!(
            NullTetrad::new(&metric, l.clone(), n.clone(), m.clone(), m.clone()),
            Err(PetrovError::Conjugation { .. })
        ));
        assert!(matches!(
            NullTetrad::new(&metric, l.clone(), l, m, m_bar),
            Err(PetrovError::Gram {
                first: 0,
                second: 1
            })
        ));

        let mostly_minus_rows = (0..4)
            .map(|i| {
                (0..4)
                    .map(|j| negate(metric.component(i, j).unwrap()))
                    .collect()
            })
            .collect();
        let mostly_minus = MetricTensor::new(metric.chart().clone(), mostly_minus_rows).unwrap();
        tetrad.validate(&mostly_minus).unwrap();
        let euclidean_rows = (0..4)
            .map(|i| (0..4).map(|j| Expr::integer(i64::from(i == j))).collect())
            .collect();
        let euclidean = MetricTensor::new(metric.chart().clone(), euclidean_rows).unwrap();
        assert!(matches!(
            tetrad.validate(&euclidean),
            Err(PetrovError::NonLorentzian)
        ));
    }

    #[test]
    fn weyl_scalars_retain_the_whole_tetrad_domain_and_check_metric_origin() {
        let metric = MetricTensor::minkowski(4).unwrap();
        let [m, m_bar] = transverse_pair(2, 3, Expr::integer(1), Expr::integer(1));
        let z = Expr::integer(0);
        let boost = Expr::symbol("b");
        let inv_twice_boost = scale(inv(boost.clone()), 1, 2);
        let tetrad = NullTetrad::new(
            &metric,
            [boost.clone(), boost.clone(), z.clone(), z.clone()],
            [
                inv_twice_boost.clone(),
                negate(inv_twice_boost),
                z.clone(),
                z,
            ],
            m,
            m_bar,
        )
        .unwrap();
        let scalars = tetrad.weyl_scalars(&metric.curvature().unwrap()).unwrap();
        let guard = symrs::DomainCondition::NonZero(boost);
        for scalar in scalars.components() {
            assert!(scalar.is_zero());
            assert!(scalar.real().domain_conditions().contains(&guard));
            assert!(scalar.imaginary().domain_conditions().contains(&guard));
        }
        let other = MetricTensor::pp_wave(Expr::integer(1)).unwrap();
        assert!(matches!(
            tetrad.weyl_scalars(&other.curvature().unwrap()),
            Err(PetrovError::MetricMismatch)
        ));
    }

    fn spherical_tetrad(
        metric: &MetricTensor,
        l_time: Expr,
        l_radial: Expr,
        minus_twice_n_radial: Expr,
        angular_scale: Expr,
    ) -> NullTetrad {
        let [z, one] = [Expr::integer(0), Expr::integer(1)];
        let sin_theta = Expr::apply("Sin", [Expr::symbol("theta")]);
        let [m, m_bar] = transverse_pair(
            2,
            3,
            angular_scale.clone(),
            Expr::mul([angular_scale, inv(sin_theta)]),
        );
        NullTetrad::new(
            metric,
            [l_time, l_radial, z.clone(), z.clone()],
            [
                scale(one, 1, 2),
                scale(minus_twice_n_radial, -1, 2),
                z.clone(),
                z,
            ],
            m,
            m_bar,
        )
        .unwrap()
    }

    fn rotate_about_l(metric: &MetricTensor, tetrad: &NullTetrad) -> NullTetrad {
        let [l, n, m, m_bar] = tetrad.vectors();
        NullTetrad::new(
            metric,
            l.clone().map(|z| z.real().clone()),
            std::array::from_fn(|i| {
                Expr::add(
                    [n[i].real(), m[i].real(), m_bar[i].real(), l[i].real()].map(Clone::clone),
                )
            }),
            std::array::from_fn(|i| ComplexExpr::sum([m[i].clone(), l[i].clone()]).unwrap()),
            std::array::from_fn(|i| ComplexExpr::sum([m_bar[i].clone(), l[i].clone()]).unwrap()),
        )
        .unwrap()
    }

    fn transverse_pair(first: usize, second: usize, x: Expr, y: Expr) -> [Vector; 2] {
        let mut m = std::array::from_fn(|_| ComplexExpr::from_real(Expr::integer(0)));
        // A unit phase of (1+i)/√2 makes these components rational in the real frame.
        m[first] = ComplexExpr::new(scale(x.clone(), 1, 2), scale(x, 1, 2));
        m[second] = ComplexExpr::new(scale(y.clone(), -1, 2), scale(y, 1, 2));
        let m_bar = m.clone().map(|z| z.conjugate());
        [m, m_bar]
    }

    fn inv(x: Expr) -> Expr {
        Expr::pow(x, -1).unwrap()
    }

    fn assert_np(scalars: &WeylScalars, reals: [Expr; 5]) {
        for (actual, real) in scalars.components().iter().zip(reals) {
            assert_complex_eq(actual, &ComplexExpr::from_real(real));
        }
    }

    fn assert_complex_eq(actual: &ComplexExpr, expected: &ComplexExpr) {
        assert!(
            ComplexExpr::sum([actual.clone(), expected.scale(-1, 1)])
                .unwrap()
                .is_zero(),
            "{actual:?} != {expected:?}",
        );
    }
}
