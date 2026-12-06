use super::DnaMatrix;
use std::array::from_fn;
use symrs::{DomainCondition, Expr, ExprError, ExprExt, cos, free_symbols, int, pi, rat};
use symrs_algebra::RationalFunction;

/// Depressed characteristic cubic (s-m)^3 - 3 p (s-m) - 2 d of the contrast space.
struct ContrastCubic {
    mean: Expr,
    spread: Expr,
    half_det: Expr,
}

/// Interpolate exp on the distinct eigenvalues of Q restricted to stationary-mean-zero functions.
/// A three-root branch replaces each algebraic Vandermonde denominator guard with the
/// equivalent nonzero cubic discriminant, which is a rational function of the generator.
pub(super) fn transition(q: &DnaMatrix, f: &[Expr; 4], t: &Expr) -> Result<DnaMatrix, ExprError> {
    let cubic = ContrastCubic::from_generator(q)?;
    let discriminant = cubic.distinct_root_certificate();
    let roots = cubic.distinct_roots()?;
    let certificate = (roots.len() == 3).then_some(discriminant);
    let coeffs = lagrange_exponential(&roots, t, certificate.as_ref())?;
    let id = identity();
    Ok(from_fn(|i| {
        from_fn(|j| {
            let mut value = &f[j] + &coeffs[0] * (&id[i][j] - &f[j]);
            if let Some(linear) = coeffs.get(1) {
                value += linear * &q[i][j];
            }
            if let Some(quadratic) = coeffs.get(2) {
                value += quadratic * Expr::add((0..4).map(|h| &q[i][h] * &q[h][j]));
            }
            value
        })
    }))
}

pub(super) fn resolvent(q: &DnaMatrix, f: &[Expr; 4], s: &Expr) -> Result<DnaMatrix, ExprError> {
    let cubic = ContrastCubic::from_generator(q)?;
    let shift = s - &cubic.mean;
    let denom = &shift * &shift * &shift - 3 * &cubic.spread * &shift - 2 * &cubic.half_det;
    let inv = denom.pow_i64(-1)?;
    let stationary_weight = s.pow_i64(-1)?;
    let linear = s - 3 * &cubic.mean;
    let constant = s * &linear + 3 * (&cubic.mean * &cubic.mean - &cubic.spread);
    let id = identity();
    Ok(from_fn(|i| {
        from_fn(|j| {
            let quadratic = Expr::add((0..4).map(|k| &q[i][k] * &q[k][j]));
            &stationary_weight * &f[j]
                + &inv * (quadratic + &linear * &q[i][j] + &constant * (&id[i][j] - &f[j]))
        })
    }))
}

fn lagrange_exponential(
    roots: &[Expr],
    t: &Expr,
    certificate: Option<&Expr>,
) -> Result<Vec<Expr>, ExprError> {
    let mut coefficients = vec![int(0); roots.len()];
    for (i, root) in roots.iter().enumerate() {
        let mut polynomial = vec![int(1)];
        let mut denominator = int(1);
        for (_, other) in roots.iter().enumerate().filter(|(k, _)| *k != i) {
            denominator *= root - other;
            polynomial.push(int(0));
            for j in (1..polynomial.len()).rev() {
                polynomial[j] = &polynomial[j - 1] - other * &polynomial[j];
            }
            polynomial[0] = -other * &polynomial[0];
        }
        let w = decay(t * root).div(&denominator)?;
        let w = match certificate {
            Some(certificate) => replace_denominator_guard(w, &denominator, certificate),
            None => w,
        };
        for (sum, p) in coefficients.iter_mut().zip(polynomial) {
            *sum = &*sum + &w * p;
        }
    }
    Ok(coefficients)
}

/// Replaces the algebraic Vandermonde denominator guard by the cubic discriminant.
/// The discriminant depends only on the cubic coefficients, so it is decidable over
/// the rational generator entries whenever the roots are distinct.
fn replace_denominator_guard(value: Expr, denominator: &Expr, certificate: &Expr) -> Expr {
    let bare = denominator.without_conditions();
    let mut conditions: Vec<DomainCondition> = value
        .domain_conditions()
        .iter()
        .filter(|condition| match condition {
            DomainCondition::NonZero(argument) => argument != denominator && argument != &bare,
            DomainCondition::Predicate { .. } => true,
        })
        .cloned()
        .collect();
    conditions.push(DomainCondition::NonZero(certificate.clone()));
    value.without_conditions().with_conditions(conditions)
}

// On the quotient by constants, use coordinates x_i - x_3 (i < 3). Positive
// stationary weights make Q self-adjoint in the weighted inner product, so the
// quotient cubic has three real roots and repeated roots need no Jordan terms.
impl ContrastCubic {
    fn from_generator(q: &DnaMatrix) -> Result<Self, ExprError> {
        let mut b: [[Expr; 3]; 3] = from_fn(|i| from_fn(|j| &q[i][j] - &q[3][j]));
        let center = rat(1, 3)? * Expr::add((0..3).map(|i| b[i][i].clone()));
        for (i, row) in b.iter_mut().enumerate() {
            row[i] = &row[i] - &center;
        }
        let spread = rat(1, 6)?
            * Expr::add(
                (0..3)
                    .flat_map(|i| (0..3).map(move |j| (i, j)))
                    .map(|(i, j)| &b[i][j] * &b[j][i]),
            );
        let half_det = rat(1, 2)?
            * Expr::add((0..3).map(|i| {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                &b[0][i] * (&b[1][j] * &b[2][k] - &b[1][k] * &b[2][j])
            }));
        Ok(Self {
            mean: center,
            spread,
            half_det,
        })
    }

    /// `spread^3 - half_det^2`, proportional to the depressed-cubic discriminant.
    /// Its nonvanishing is equivalent to three distinct roots in this branch.
    fn distinct_root_certificate(&self) -> Expr {
        &self.spread * &self.spread * &self.spread - &self.half_det * &self.half_det
    }

    fn distinct_roots(self) -> Result<Vec<Expr>, ExprError> {
        let Self {
            mean: center,
            spread,
            half_det,
        } = self;
        if identically_zero(&spread) {
            return Ok(vec![center]);
        }
        if identically_zero(&(&half_det * &half_det - &spread * &spread * &spread)) {
            let offset = half_det.div(&spread)?;
            return Ok(vec![&center - &offset, center + 2 * offset]);
        }
        if identically_zero(&half_det) {
            let offset = Expr::pow_rational(
                3 * &spread,
                num_rational::BigRational::new(1.into(), 2.into()),
            )?;
            return Ok(vec![&center - &offset, center.clone(), center + offset]);
        }
        // trigonometric Cardano formula, with the real principal arccosine.
        let scale = Expr::pow_rational(
            spread.clone(),
            num_rational::BigRational::new(1.into(), 2.into()),
        )?;
        let angle = Expr::apply("ArcCos", [half_det.div(&(&spread * &scale))?]);
        let third = rat(1, 3)?;
        Ok((0..3)
            .map(|k| &center + 2 * &scale * cos(&third * (&angle + (2 * k) * pi())))
            .collect())
    }
}

// A nonzero rational specialization disproves the identity. Never infer zero
// from sampling: a zero sample requires an exact rational-function proof.
fn identically_zero(value: &Expr) -> bool {
    if value.is_zero() {
        return true;
    }
    if value.as_rational().is_some() {
        return false;
    }
    let bare = value.without_conditions();
    let probe = free_symbols(&bare)
        .into_iter()
        .enumerate()
        .map(|(i, s)| (Expr::symbol(s.name()), Expr::integer(i + 2)));
    if bare
        .subs(probe)
        .is_ok_and(|v| v.as_rational().is_some() && !v.is_zero())
    {
        return false;
    }
    RationalFunction::from_expr_algebraic(&bare).is_ok_and(|v| v.is_zero())
}

pub(super) fn identity() -> DnaMatrix {
    from_fn(|i| from_fn(|j| int(i64::from(i == j))))
}

pub(super) fn decay(exponent: Expr) -> Expr {
    if exponent.is_zero() {
        int(1).with_conditions(exponent.domain_conditions().iter().cloned())
    } else {
        symrs::exp(exponent)
    }
}
