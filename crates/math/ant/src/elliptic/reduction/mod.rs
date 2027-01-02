//! Tate reduction over Q, including residue characteristics 2 and 3.

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::modular::Zp64;

use super::MinimalModel;
use super::{WeierstrassCurve, WeierstrassInvariants, reduce_integer};
use crate::certification::certified_factors;
use crate::{AntError, Result};

/// Kodaira symbol of the special fiber of a minimal elliptic curve model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KodairaSymbol {
    I0,
    I(u64),
    II,
    III,
    IV,
    IStar(u64),
    IVStar,
    IIIStar,
    IIStar,
}

/// Invariants of the curve at a prime, computed on a minimal local model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LocalReduction {
    pub kodaira: KodairaSymbol,
    /// Number of rational points of the component group.
    pub tamagawa: u64,
    pub conductor_exponent: u64,
    pub discriminant_valuation: u64,
    /// `Some(true)` for split multiplicative, `Some(false)` for nonsplit
    /// multiplicative, and `None` for good or additive reduction.
    pub split_multiplicative: Option<bool>,
}

impl WeierstrassCurve {
    /// Computes local reduction at `prime`, minimizing the equation first.
    ///
    /// # Errors
    /// Returns [`AntError::NotPrime`] if `prime` is not prime.
    pub fn tate_reduction(&self, prime: u64) -> Result<LocalReduction> {
        let field = Zp64::new(prime).ok_or(AntError::NotPrime(prime))?;
        Ok(self.minimal_at(field).reduction_at(field))
    }

    // The caller supplies an integral model already minimal at this prime.
    pub(super) fn reduction_at(&self, field: Zp64) -> LocalReduction {
        let prime = BigInt::from(field.characteristic());
        let invariants = self.invariants();
        let d = valuation(invariants.discriminant.numer(), &prime);
        if d == 0 {
            return LocalReduction::new(KodairaSymbol::I0, 1, d, None);
        }

        let mut model = TateModel {
            a: self.coefficients().each_ref().map(|a| a.numer().clone()),
            field,
            prime,
        };
        model.center_singularity(invariants);
        if model.residue(invariants.c4.numer()) != 0 {
            let [a1, a2, ..] = &model.a;
            let QuadraticRoots::Separable { split } =
                model.quadratic(1, model.residue(a1), field.neg(model.residue(a2)))
            else {
                unreachable!("a multiplicative singularity has distinct tangent lines");
            };
            let c = if split { d } else { 2 - d % 2 };
            return LocalReduction::new(KodairaSymbol::I(d), c, d, Some(split));
        }

        let (kodaira, tamagawa) = model.additive_type();
        LocalReduction::new(kodaira, tamagawa, d, None)
    }
}

impl MinimalModel {
    /// Conductor of the globally minimal curve.
    pub fn conductor(&self) -> Result<BigUint> {
        let curve = self.curve();
        let invariants = curve.invariants();
        let mut conductor = BigUint::one();
        for p in self.bad_primes()? {
            symrs_core::check_cancelled()?;
            // For p ≥ 5 bad reduction is tame: multiplicative iff c₄ is a unit.
            // Only 2 and 3 need the full Tate algorithm for the wild exponent.
            let exponent = match p.to_u64() {
                Some(prime @ (2 | 3)) => {
                    curve
                        .reduction_at(Zp64::new(prime).unwrap())
                        .conductor_exponent as u32
                }
                _ if (invariants.c4.numer().magnitude() % &p).is_zero() => 2,
                _ => 1,
            };
            conductor *= p.pow(exponent);
        }
        Ok(conductor)
    }

    fn bad_primes(&self) -> Result<Vec<BigUint>> {
        let invariants = self.curve().invariants();
        let mut delta = invariants.discriminant.numer().magnitude().clone();
        // Additive primes often occur to high powers in Δ, but only to the
        // first power in c₄ (e.g. Δ = 64 p³ on y² = x³ − px). Strip them
        // before factoring the remaining multiplicative support.
        let additive = delta.gcd(invariants.c4.numer().magnitude());
        let mut primes: Vec<_> = certified_factors(&additive)?.into_keys().collect();
        for p in &primes {
            while delta.is_multiple_of(p) {
                symrs_core::check_cancelled()?;
                delta /= p;
            }
        }
        primes.extend(certified_factors(&delta)?.into_keys());
        primes.sort_unstable();
        Ok(primes)
    }

    pub(super) fn bad_reductions(&self) -> Result<Vec<(u64, LocalReduction)>> {
        let curve = self.curve();
        self.bad_primes()?
            .into_iter()
            .map(|p| {
                symrs_core::check_cancelled()?;
                let p = p.to_u64().ok_or(AntError::Unsupported(
                    "local Tate data requires a machine-word residue field",
                ))?;
                let field = Zp64::new(p).expect("certified prime factor");
                Ok((p, curve.reduction_at(field)))
            })
            .collect()
    }
}

impl LocalReduction {
    fn new(kodaira: KodairaSymbol, tamagawa: u64, d: u64, split: Option<bool>) -> Self {
        // Ogg’s formula: subtract the number of geometric components minus one.
        let excess_components = match kodaira {
            KodairaSymbol::I0 | KodairaSymbol::II => 0,
            KodairaSymbol::I(n) => n - 1,
            KodairaSymbol::III => 1,
            KodairaSymbol::IV => 2,
            KodairaSymbol::IStar(n) => n + 4,
            KodairaSymbol::IVStar => 6,
            KodairaSymbol::IIIStar => 7,
            KodairaSymbol::IIStar => 8,
        };
        Self {
            kodaira,
            tamagawa,
            conductor_exponent: d - excess_components,
            discriminant_valuation: d,
            split_multiplicative: split,
        }
    }
}

struct TateModel {
    a: [BigInt; 5],
    field: Zp64,
    prime: BigInt,
}

impl TateModel {
    fn center_singularity(&mut self, invariants: &WeierstrassInvariants) {
        let [a1, a2, a3, a4, a6] = self.a.each_ref().map(|a| self.residue(a));
        let f = self.field;
        let (r, t) = if f.characteristic() == 2 {
            // In F₂, squaring is the identity. Solve F_x = F_y = F = 0.
            if a1 == 0 {
                (a4, f.add(f.mul(a4, a2), a6))
            } else {
                (a3, f.add(a3, a4))
            }
        } else {
            let half = f.inv(2).expect("odd residue characteristic");
            let quarter = f.mul(half, half);
            // Completing the square identifies the singular x with the repeated root.
            let cubic = ResidueCubic {
                field: f,
                b: f.mul(self.residue(invariants.b2.numer()), quarter),
                c: f.mul(self.residue(invariants.b4.numer()), half),
                d: f.mul(self.residue(invariants.b6.numer()), quarter),
            };
            let r = cubic.repeated_root(cubic.derivative_discriminant());
            let t = f.neg(f.mul(half, f.add(f.mul(a1, r), a3)));
            (r, t)
        };
        self.translate(r, 0, t);
    }

    // Tate’s additive decision tree, including the alternating I*n phase.
    // Reference: Cremona, Algorithms for Modular Elliptic Curves, §3.2.
    fn additive_type(&mut self) -> (KodairaSymbol, u64) {
        let [a1, a2, a3, a4, a6] = &self.a;
        let p2 = self.prime.pow(2);
        if !(a6 % &p2).is_zero() {
            return (KodairaSymbol::II, 1);
        }
        let p3 = &p2 * &self.prime;
        let b8 = (a1.pow(2) + a2 * 4_u8) * a6 + a2 * a3.pow(2) - a1 * a3 * a4 - a4.pow(2);
        if !(b8 % &p3).is_zero() {
            return (KodairaSymbol::III, 2);
        }

        let root = match self.y_quadratic(&self.prime, &p2) {
            QuadraticRoots::Double(root) => root,
            QuadraticRoots::Separable { split } => {
                return (KodairaSymbol::IV, if split { 3 } else { 1 });
            }
        };
        let f = self.field;
        let s = if f.characteristic() == 2 {
            self.residue(a2)
        } else {
            f.div(f.neg(self.residue(a1)), 2)
                .expect("odd residue characteristic")
        };
        self.translate(0, s, &self.prime * root);

        let [_, a2, _, a4, a6] = &self.a;
        let cubic = ResidueCubic {
            field: f,
            b: self.scaled_residue(a2, &self.prime),
            c: self.scaled_residue(a4, &p2),
            d: self.scaled_residue(a6, &p3),
        };
        let disc = cubic.discriminant();
        if disc != 0 {
            return (KodairaSymbol::IStar(0), 1 + cubic.rational_root_count(disc));
        }
        let derivative_disc = cubic.derivative_discriminant();
        self.translate(&self.prime * cubic.repeated_root(derivative_disc), 0, 0);
        if derivative_disc == 0 {
            self.triple_root_type(&p2)
        } else {
            self.double_root_type(p2)
        }
    }

    fn double_root_type(&mut self, p2: BigInt) -> (KodairaSymbol, u64) {
        let a2 = self.scaled_residue(&self.a[1], &self.prime);
        let mut x_scale = p2.clone();
        let mut y_scale = p2;
        let mut n = 1;
        loop {
            let constant_scale = &x_scale * &y_scale;
            let roots = if n % 2 == 1 {
                self.y_quadratic(&y_scale, &constant_scale)
            } else {
                let [.., a4, a6] = &self.a;
                self.quadratic(
                    a2,
                    self.scaled_residue(a4, &(&self.prime * &x_scale)),
                    self.scaled_residue(a6, &constant_scale),
                )
            };
            match roots {
                QuadraticRoots::Separable { split } => {
                    return (KodairaSymbol::IStar(n), if split { 4 } else { 2 });
                }
                QuadraticRoots::Double(root) if n % 2 == 1 => {
                    self.translate(0, 0, &y_scale * root);
                    y_scale *= &self.prime;
                }
                QuadraticRoots::Double(root) => {
                    self.translate(&x_scale * root, 0, 0);
                    x_scale *= &self.prime;
                }
            }
            n += 1;
        }
    }

    fn triple_root_type(&mut self, p2: &BigInt) -> (KodairaSymbol, u64) {
        let p4 = p2.pow(2);
        let root = match self.y_quadratic(p2, &p4) {
            QuadraticRoots::Double(root) => root,
            QuadraticRoots::Separable { split } => {
                return (KodairaSymbol::IVStar, if split { 3 } else { 1 });
            }
        };
        self.translate(0, 0, p2 * root);
        if !(&self.a[3] % p4).is_zero() {
            return (KodairaSymbol::IIIStar, 2);
        }
        assert!(
            !(&self.a[4] % self.prime.pow(6)).is_zero(),
            "Tate classification requires a p-minimal curve"
        );
        (KodairaSymbol::IIStar, 1)
    }

    fn y_quadratic(&self, y_scale: &BigInt, constant_scale: &BigInt) -> QuadraticRoots {
        self.quadratic(
            1,
            self.scaled_residue(&self.a[2], y_scale),
            self.field
                .neg(self.scaled_residue(&self.a[4], constant_scale)),
        )
    }

    fn quadratic(&self, a: u64, b: u64, c: u64) -> QuadraticRoots {
        let f = self.field;
        if f.characteristic() == 2 {
            return if b == 0 {
                QuadraticRoots::Double(c)
            } else {
                QuadraticRoots::Separable { split: c == 0 }
            };
        }
        let twice_a = f.add(a, a);
        let four_a = f.add(twice_a, twice_a);
        let disc = f.sub(f.mul(b, b), f.mul(four_a, c));
        if disc == 0 {
            QuadraticRoots::Double(
                f.div(f.neg(b), twice_a)
                    .expect("nonzero quadratic leading term"),
            )
        } else {
            QuadraticRoots::Separable {
                split: is_square(f, disc),
            }
        }
    }

    fn translate(&mut self, r: impl Into<BigInt>, s: impl Into<BigInt>, t: impl Into<BigInt>) {
        let (r, s, t) = (r.into(), s.into(), t.into());
        let [a1, a2, a3, a4, a6] = &self.a;
        let a3_at_r = a3 + a1 * &r;
        let r2 = r.pow(2);
        self.a = [
            a1 + &s * 2_u8,
            a2 + &r * 3_u8 - a1 * &s - s.pow(2),
            &a3_at_r + &t * 2_u8,
            a4 + a2 * &r * 2_u8 + &r2 * 3_u8 - a1 * &t - &s * &a3_at_r - &s * &t * 2_u8,
            a6 + (a4 + (a2 + &r) * &r) * r - (&a3_at_r + &t) * t,
        ];
    }

    fn scaled_residue(&self, value: &BigInt, scale: &BigInt) -> u64 {
        self.residue(&(value / scale))
    }

    fn residue(&self, value: &BigInt) -> u64 {
        reduce_integer(self.field, value)
    }
}

enum QuadraticRoots {
    Double(u64),
    Separable { split: bool },
}

/// The monic cubic x³ + bx² + cx + d over the residue field.
struct ResidueCubic {
    field: Zp64,
    b: u64,
    c: u64,
    d: u64,
}

impl ResidueCubic {
    fn discriminant(&self) -> u64 {
        let f = self.field;
        let (b, c, d) = (self.b, self.c, self.d);
        let bc = f.mul(b, c);
        let b3d = f.mul(f.pow(b, 3), d);
        let disc = f.sub(
            f.mul(bc, bc),
            f.mul(f.normalize(4), f.add(b3d, f.pow(c, 3))),
        );
        let correction = f.mul(
            d,
            f.sub(f.mul(f.normalize(18), bc), f.mul(f.normalize(27), d)),
        );
        f.add(disc, correction)
    }

    fn derivative_discriminant(&self) -> u64 {
        let f = self.field;
        f.sub(f.mul(self.b, self.b), f.mul(f.normalize(3), self.c))
    }

    fn repeated_root(&self, derivative_disc: u64) -> u64 {
        let f = self.field;
        match (f.characteristic(), derivative_disc) {
            (2, _) => self.c,
            (3, 0) => f.neg(self.d),
            (_, 0) => f
                .div(f.neg(self.b), 3)
                .expect("characteristic is not three"),
            (_, d) => {
                let num = f.sub(f.mul(f.normalize(9), self.d), f.mul(self.b, self.c));
                f.div(num, f.add(d, d))
                    .expect("double root of a cubic in odd characteristic")
            }
        }
    }

    fn rational_root_count(&self, disc: u64) -> u64 {
        let f = self.field;
        let p = f.characteristic();
        if p == 2 {
            let at_one = f.add(f.add(1, self.b), f.add(self.c, self.d));
            return u64::from(self.d == 0) + u64::from(at_one == 0);
        }
        // The discriminant detects odd Frobenius (one root); even Frobenius
        // gives three roots exactly when x^p = x in the cubic quotient.
        if !is_square(f, disc) {
            return 1;
        }
        let x = [0, 1, 0];
        let mut power = x;
        for bit in (0..(u64::BITS - 1 - p.leading_zeros())).rev() {
            let square = power.iter().rev().fold([0; 3], |acc, &scalar| {
                let shifted = self.multiply_by_x(acc);
                std::array::from_fn(|i| f.add(shifted[i], f.mul(scalar, power[i])))
            });
            power = if (p >> bit) & 1 == 1 {
                self.multiply_by_x(square)
            } else {
                square
            };
        }
        3 * u64::from(power == x)
    }

    fn multiply_by_x(&self, [a, b, c]: [u64; 3]) -> [u64; 3] {
        let f = self.field;
        [
            f.neg(f.mul(c, self.d)),
            f.sub(a, f.mul(c, self.c)),
            f.sub(b, f.mul(c, self.b)),
        ]
    }
}

fn is_square(field: Zp64, nonzero: u64) -> bool {
    field.pow(nonzero, (field.characteristic() - 1) / 2) == 1
}

fn valuation(value: &BigInt, prime: &BigInt) -> u64 {
    let mut value = value.clone();
    let mut valuation = 0;
    while (&value % prime).is_zero() {
        value /= prime;
        valuation += 1;
    }
    valuation
}

#[cfg(test)]
mod tests;
