//! Real Carlson charts. Send one branch point of a quartic to infinity,
//! then translate another branch point to z=0. Thus Y²=z(Az²+Bz+C)
//! and dz/Y=dx/y. Work with the actual Y, not the positive root of Y².

use crate::math::{PredicateDecision, is_exact_negative};
use symrs_algebra::ParametricPolynomial as Poly;

use crate::Expr;

use super::{Result, conic, evaluate, hermite::Reduced, inverse, poles, roots, sqrt};

pub(super) fn integrate(curve: &Poly, y: &Expr, reduced: &Reduced) -> Result<Expr> {
    let x = Expr::from(curve.variable());
    let q = &reduced.polynomial;
    if curve.degree() == Some(3) {
        let b = if curve.coefficient(0).is_zero() {
            Expr::integer(0)
        } else {
            roots(curve, 1)?.remove(0)
        };
        let a = curve.coefficient(3).to_expr()?;
        let c = evaluate(&curve.derivative()?, &b)?;
        let middle = curve.coefficient(2).to_expr()? + Expr::integer(3) * &a * &b;
        let cubic = Cubic::new(&x - &b, y.clone(), a.clone(), middle, c.clone())?;
        let linear = q.coefficient(1).to_expr()?;
        let mut terms = vec![(q.coefficient(0).to_expr()? + &linear * &b) * cubic.first_kind()];
        if !linear.is_zero() {
            // 2 D(Y/z) = (A z - C/z)/Y.
            terms.push(
                linear
                    * (Expr::integer(2) * y * inverse(&x - &b)?
                        + c * cubic.pole(Expr::integer(0))?)
                    * inverse(a)?,
            );
        }
        for (pole, residue) in poles(reduced)? {
            terms.push(residue * cubic.pole(pole - &b)?);
        }
        return Ok(Expr::add(terms));
    }
    if curve.coefficient(1).is_zero()
        && curve.coefficient(3).is_zero()
        && !(negative(&curve.coefficient(0).to_expr()?)
            && negative(&curve.coefficient(4).to_expr()?))
    {
        return biquadratic(curve, y, reduced);
    }
    let branch = roots(curve, 2)?;
    let (a, b) = (&branch[0], &branch[1]);
    let dp = curve.derivative()?;
    let leading = evaluate(&dp, a)?;
    let offset = inverse(b - a)?;
    let t = inverse(&x - a)?;
    let half = inverse(Expr::integer(2))?;
    let cubic = Cubic::new(
        &t - &offset,
        -y * &t * &t,
        leading.clone(),
        evaluate(&dp.derivative()?, a)? * &half + Expr::integer(3) * &leading * &offset,
        -evaluate(&dp, b)? * &offset * &offset,
    )?;
    // 1/(x-p) = r - r²/(t+r), r=1/(a-p).
    let simple = |p: &Expr| -> Result<Expr> {
        let r = inverse(a - p)?;
        Ok(&r * cubic.first_kind() - &r * &r * cubic.pole(-&offset - &r)?)
    };
    let mut constant = q.coefficient(0).to_expr()?;
    let mut linear = q.coefficient(1).to_expr()?;
    let mut terms = Vec::new();
    // Remove x² by differentiating y/(x-b). Its remaining pole is at b.
    if !q.coefficient(2).is_zero() {
        let scale = q.coefficient(2).div(&curve.coefficient(4))?.to_expr()?;
        let shift = curve.coefficient(3).to_expr()? * &half;
        let exact = y * inverse(&x - b)?;
        terms.push(&scale * (exact + evaluate(&dp, b)? * half * simple(b)?));
        linear -= &scale * &shift;
        constant += scale * b * (curve.coefficient(4).to_expr()? * b + shift);
    }
    if !linear.is_zero() {
        constant += &linear * a;
        terms.push(linear * cubic.pole(-&offset)?);
    }
    terms.push(constant * cubic.first_kind());
    for (pole, residue) in poles(reduced)? {
        terms.push(residue * simple(&pole)?);
    }
    Ok(Expr::add(terms))
}

// Splitting under x -> -x gives a conic (odd part, t=x²) and a
// cubic. If P(0)<0 only the outer chart t=x² is real; otherwise
// use its reciprocal to cover the central interval.
fn biquadratic(curve: &Poly, y: &Expr, reduced: &Reduced) -> Result<Expr> {
    let x = Expr::from(curve.variable());
    let t = Expr::pow(x.clone(), 2)?;
    let a = curve.coefficient(4).to_expr()?;
    let b = curve.coefficient(2).to_expr()?;
    let c = curve.coefficient(0).to_expr()?;
    let four = Expr::integer(4);
    let discriminant = &b * &b - &four * &a * &c;
    let outer = negative(&c);
    let cubic = if outer {
        Cubic::new(
            t.clone(),
            Expr::integer(2) * &x * y,
            &four * &a,
            &four * &b,
            &four * &c,
        )?
    } else if !negative(&discriminant) {
        Cubic::centered(&x, y, &b, &c, discriminant)?
    } else {
        Cubic::new(
            inverse(t.clone())?,
            Expr::integer(-2) * y * inverse(Expr::pow(x.clone(), 3)?)?,
            &four * &c,
            &four * &b,
            four * &a,
        )?
    };
    let q = &reduced.polynomial;
    let mut terms = Vec::new();
    if !q.coefficient(0).is_zero() {
        terms.push(q.coefficient(0).to_expr()? * cubic.first_kind());
    }
    let half = inverse(Expr::integer(2))?;
    if !q.coefficient(1).is_zero() {
        terms.push(
            q.coefficient(1).to_expr()?
                * &half
                * conic(t.clone(), y.clone(), a.clone(), b.clone())?,
        );
    }
    if !q.coefficient(2).is_zero() {
        let zero_pole = cubic.pole(Expr::integer(0))?;
        let second = if outer {
            (y * inverse(x)? + c * zero_pole) * inverse(a.clone())?
        } else {
            zero_pole
        };
        terms.push(q.coefficient(2).to_expr()? * second);
    }
    for (p, residue) in poles(reduced)? {
        // 1/(x-p) = (x+p)/(t-p²).
        let u = inverse(&t - &p * &p)?;
        let odd = conic(
            u.clone(),
            y * u,
            evaluate(curve, &p)?,
            Expr::integer(2) * &a * &p * &p + &b,
        )?;
        terms.push(-&residue * &half * odd);
        if outer {
            terms.push(residue * &p * cubic.pole(&p * &p)?);
        } else if !p.is_zero() {
            let r = inverse(p)?;
            terms.push(-residue * &r * (cubic.first_kind() + &r * &r * cubic.pole(&r * &r)?));
        }
    }
    Ok(Expr::add(terms))
}

struct Cubic {
    scale: Expr,
    third_scale: Expr,
    arguments: [Expr; 3],
    sign: Expr,
    u: Expr,
    step: Expr,
    fold: Option<Fold>,
}

// A conjugate pair is made real by u=z+k/z, k=C/A. Then
// v=Y/z, v²=Au+B and W=(1-k/z²)Y, W²=(u²-4k)(Au+B).
struct Fold {
    k: Expr,
    a: Expr,
    b: Expr,
    v: Expr,
    w: Expr,
}

impl Cubic {
    fn new(z: Expr, y: Expr, a: Expr, b: Expr, c: Expr) -> Result<Self> {
        let sign = Expr::integer(if negative(&a) { -1 } else { 1 });
        let (z, y, a, c) = (&sign * z, &sign * y, &sign * a, &sign * c);
        let discriminant = &b * &b - Expr::integer(4) * &a * &c;
        let (u, w, arguments, fold) = if negative(&discriminant) {
            let k = c * inverse(a.clone())?;
            let radius = Expr::integer(2) * sqrt(k.clone())?;
            let v = &y * inverse(z.clone())?;
            let u = &z + &k * inverse(z.clone())?;
            let w = y - &v * &k * inverse(z)?;
            let args = [&u - &radius, &u + &radius, &u + &b * inverse(a.clone())?];
            (u, w.clone(), args, Some(Fold { k, a, b, v, w }))
        } else {
            let root = sqrt(discriminant)?;
            let scale = inverse(Expr::integer(2) * a)?;
            let args = [
                &z + (&b - &root) * &scale,
                &z + (&b + root) * scale,
                z.clone(),
            ];
            (z, y, args, None)
        };
        // Z/W is locally constant. Retaining it avoids sqrt(g²) -> g.
        let z = Expr::mul(
            arguments
                .iter()
                .cloned()
                .map(sqrt)
                .collect::<Result<Vec<_>>>()?,
        );
        let scale = Expr::integer(-2) * z * inverse(w)?;
        let third_scale = &scale * inverse(Expr::integer(3))?;
        Ok(Self {
            scale,
            step: Expr::integer(1),
            third_scale,
            arguments,
            sign,
            u,
            fold,
        })
    }

    fn pole(&self, p: Expr) -> Result<Expr> {
        let p = &self.sign * p;
        let value = match &self.fold {
            None if p.is_zero() => self.second_kind(),
            None => self.third_kind(p),
            Some(fold) if p.is_zero() => {
                // k/z = (u - (z-k/z))/2; the antisymmetric part integrates to v/A.
                let e = -&fold.b * inverse(fold.a.clone())?;
                let moment = Expr::integer(2) * &fold.w * inverse(&fold.a * &self.arguments[2])?
                    + &e * self.first_kind()
                    + (&e * &e - Expr::integer(4) * &fold.k) * self.second_kind();
                (moment * inverse(Expr::integer(2))? - &fold.v * inverse(fold.a.clone())?)
                    * inverse(fold.k.clone())?
            }
            Some(fold) => {
                let h = &p + &fold.k * inverse(p.clone())?;
                let scale = inverse(Expr::integer(2) * p)?;
                let c = &fold.a * &h + &fold.b;
                let elementary = if negative(&c) {
                    let r = inverse(sqrt(-c)?)?;
                    Expr::integer(2) * &r * Expr::arctan(&fold.v * &r)
                } else {
                    let r = sqrt(c)?;
                    Expr::log_abs((&fold.v - &r) * inverse(&fold.v + &r)?) * inverse(r)?
                };
                &scale * (elementary - self.first_kind())
                    + (Expr::integer(1) - scale * &h) * self.third_kind(h)
            }
        };
        Ok(&self.sign * value)
    }

    // Homogeneity brings the reciprocal chart to the origin: for t=x²,
    // RF(1/t-r_i) = |x| RF(1-r_i*t). The oriented Jacobian gives x,
    // not |x|, in the primitive. RD and RJ have degree -3/2.
    fn centered(x: &Expr, y: &Expr, b: &Expr, c: &Expr, discriminant: Expr) -> Result<Self> {
        let t = Expr::pow(x.clone(), 2)?;
        let root = sqrt(discriminant)?;
        let multiplier = &t * inverse(Expr::integer(2) * c)?;
        let arguments = [
            Expr::integer(1) + &multiplier * (b - &root),
            Expr::integer(1) + &multiplier * (b + root),
            Expr::integer(1),
        ];
        let scale =
            x * sqrt(arguments[0].clone())? * sqrt(arguments[1].clone())? * inverse(y.clone())?;
        Ok(Self {
            third_scale: &scale * &t * inverse(Expr::integer(3))?,
            scale,
            arguments,
            sign: Expr::integer(1),
            u: Expr::integer(1),
            step: t,
            fold: None,
        })
    }

    fn first_kind(&self) -> Expr {
        &self.scale * Expr::apply("CarlsonRF", self.arguments.clone())
    }

    fn second_kind(&self) -> Expr {
        &self.third_scale * Expr::apply("CarlsonRD", self.arguments.clone())
    }

    fn third_kind(&self, shift: Expr) -> Expr {
        &self.third_scale
            * Expr::apply(
                "CarlsonRJ",
                self.arguments
                    .iter()
                    .cloned()
                    .chain([&self.u - &self.step * shift]),
            )
    }
}

fn negative(value: &Expr) -> bool {
    is_exact_negative(value) == PredicateDecision::True
}
