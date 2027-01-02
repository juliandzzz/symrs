//! Good-reduction small-prime Cantor `Jac(C)(F_p)` non-torsion pre-filter for
//! hyperelliptic curves `y^2 = F(x)` of genus `g >= 1` (Stage 3B).
//!
//! By Katz–Mazur / Silverman injectivity of reduction on torsion for unramified
//! primes `p >= 3` of good reduction over `Q` (ramification index `e = 1 < p - 1`),
//! any torsion divisor `D` of exact order `m` in `Jac(C)(K)` has the *exact same*
//! order `m` in `Jac(C)(F_p)` at every split unramified good prime `p >= 3`.
//! Finding two good primes with incompatible orders therefore gives a replayable
//! exact proof that `D` has infinite order (non-torsion), certifying that the
//! corresponding Abelian differential has no elementary antiderivative.

use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::ntheory::try_factor_int;
use symrs_algebra::{ParametricPolynomial as Poly, UniPolynomial};
use symrs_core::check_cancelled;

use crate::{Expr, RationalFunction as Function, Symbol};

use super::super::polynomial::rational_factors;
use super::super::{Result, RischLimits};
use super::Differential;
use super::hermite::{self, Reduced};

/// Odd primes `p >= 5` used for fast good-reduction Cantor Jacobian filtering.
const GOOD_REDUCTION_PRIMES: &[u64] = &[
    5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101,
    103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197,
    199, 211, 223, 227, 229, 233, 239, 241, 251,
];

/// Number of matching good-reduction primes required before declaring a candidate torsion.
const TORSION_CONFIRMATION_PRIMES: usize = 5;

/// How the reduced divisor at the second good prime contradicted the first prime's order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OrderMismatch {
    /// `order_a * (D mod prime_b) != 0` in `Jac(C)(F_{prime_b})`.
    NotAnnihilated,
    /// `(order_a / factor) * (D mod prime_b) == 0` for a prime `factor | order_a`.
    ProperDivisorAnnihilates(u64),
}

/// Replayable certificate proving a divisor on `y^2 = F(x)` has infinite order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NonTorsionCertificate {
    pub genus: usize,
    pub prime_a: u64,
    pub order_a: u64,
    pub prime_b: u64,
    pub mismatch: OrderMismatch,
}

/// Outcome of the Stage 3B good-reduction Cantor Jacobian torsion pre-filter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TorsionFilterOutcome {
    /// Proven infinite order via incompatible orders at two good primes `p >= 5`.
    ProvablyNonTorsion(NonTorsionCertificate),
    /// Exact order matched across all sampled good primes; candidate torsion.
    CandidateTorsion { order: u64, primes_checked: usize },
    /// Not enough good primes were found in the small-prime table.
    Inconclusive,
}

/// Certified elementary-integrability obstruction for a hyperelliptic differential `odd dx / y`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HyperellipticObstruction {
    /// Hermite reduction left an unremovable pole of order `>= 2` at infinity.
    HigherOrderPoleAtInfinity {
        genus: usize,
        polynomial_degree: usize,
    },
    /// Hermite reduction left a nonzero holomorphic differential (zero residues everywhere).
    HolomorphicDifferential { genus: usize },
    /// A residue divisor class was proved non-torsion in `Jac(C)` by Cantor reduction.
    NonTorsionResidue(NonTorsionCertificate),
    /// The differential is exact (`0` after Hermite reduction).
    Exact,
    /// All inspected residue divisor classes behaved as torsion across sampled primes.
    CandidateTorsion { genus: usize, order: u64 },
    /// Differential outside the certified rational-pole/infinity fragment.
    Inconclusive,
}

/// Certifies whether a `Q`-rational Mumford divisor `(u, v)` on an odd-degree
/// square-free hyperelliptic curve `y^2 = F(x)` (`deg F = 2g + 1`, `g >= 1`)
/// is provably non-torsion via small-prime good-reduction Cantor arithmetic.
///
/// `curve`, `u`, and `v` are little-endian coefficient slices `[c_0, c_1, ...]`. Returns
/// `Inconclusive` if the input does not describe a valid odd-degree curve or Mumford pair.
pub fn certify_mumford_non_torsion(
    curve: &[BigRational],
    u: &[BigRational],
    v: &[BigRational],
) -> Result<TorsionFilterOutcome> {
    let Some(degree) = rational_degree(curve) else {
        return Ok(TorsionFilterOutcome::Inconclusive);
    };
    if degree < 3 || degree % 2 == 0 {
        return Ok(TorsionFilterOutcome::Inconclusive);
    }
    let genus = (degree - 1) / 2;
    run_prime_filter(genus, |p| reduce_odd_mumford(curve, u, v, genus, p))
}

/// Replays a [`NonTorsionCertificate`] against the exact odd-degree Mumford input.
pub fn verify_mumford_certificate(
    cert: &NonTorsionCertificate,
    curve: &[BigRational],
    u: &[BigRational],
    v: &[BigRational],
) -> Result<bool> {
    let Some(degree) = rational_degree(curve) else {
        return Ok(false);
    };
    if degree < 3 || degree % 2 == 0 || (degree - 1) / 2 != cert.genus {
        return Ok(false);
    }
    if cert.prime_a < 3 || cert.prime_b < 3 || cert.prime_a == cert.prime_b || cert.order_a == 0 {
        return Ok(false);
    }
    let Some((curve_a, div_a)) = reduce_odd_mumford(curve, u, v, cert.genus, cert.prime_a) else {
        return Ok(false);
    };
    let Some((curve_b, div_b)) = reduce_odd_mumford(curve, u, v, cert.genus, cert.prime_b) else {
        return Ok(false);
    };
    let factors = prime_factors_u64(cert.order_a);
    if !div_a.has_exact_order(cert.order_a, &factors, &curve_a)? {
        return Ok(false);
    }
    Ok(check_mismatch(&div_b, cert.order_a, &factors, &curve_b)? == Some(cert.mismatch.clone()))
}

/// Analyzes an expression `f(x)` over a single square-free hyperelliptic double cover
/// `y^2 = F(x)` of any genus `g >= 1` using Hermite reduction + Stage 3B Cantor filtering.
pub fn certify_hyperelliptic_expression(
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<HyperellipticObstruction> {
    check_cancelled()?;
    let Some(form) = Differential::lower_any_genus(expression, variable, limits)? else {
        return Ok(HyperellipticObstruction::Inconclusive);
    };
    let Some(degree) = form.curve.degree() else {
        return Ok(HyperellipticObstruction::Inconclusive);
    };
    if degree < 3 {
        return Ok(HyperellipticObstruction::Inconclusive);
    }
    let reduced = hermite::reduce(&form.odd, &form.curve, limits)?;
    certify_hyperelliptic_differential(&form.curve, &reduced)
}

/// Runs Stage 3B non-elementarity / non-torsion certification on a Hermite-reduced
/// hyperelliptic differential `(polynomial + numerator / denominator) dx / y`.
pub(super) fn certify_hyperelliptic_differential(
    curve: &Poly,
    reduced: &Reduced,
) -> Result<HyperellipticObstruction> {
    check_cancelled()?;
    let Some(curve_coeffs) = poly_to_rationals(curve) else {
        return Ok(HyperellipticObstruction::Inconclusive);
    };
    let Some(degree) = rational_degree(&curve_coeffs) else {
        return Ok(HyperellipticObstruction::Inconclusive);
    };
    if degree < 3 {
        return Ok(HyperellipticObstruction::Inconclusive);
    }
    let genus = (degree - 1) / 2;
    let is_even = degree % 2 == 0;

    if reduced.polynomial.is_zero() && reduced.numerator.is_zero() {
        return Ok(HyperellipticObstruction::Exact);
    }

    // 1. Check pole order at infinity after complete Hermite reduction.
    if let Some(poly_deg) = reduced.polynomial.degree() {
        let max_simple_deg = if is_even {
            genus
        } else {
            genus.saturating_sub(1)
        };
        if poly_deg > max_simple_deg {
            return Ok(HyperellipticObstruction::HigherOrderPoleAtInfinity {
                genus,
                polynomial_degree: poly_deg,
            });
        }
    }

    // 2. Pure holomorphic differential (no finite poles, no simple pole at infinity).
    let has_inf_residue = is_even && reduced.polynomial.degree() == Some(genus);
    if reduced.numerator.is_zero() && !has_inf_residue {
        return Ok(HyperellipticObstruction::HolomorphicDifferential { genus });
    }

    // 3. Collect rational residue divisor classes grouped by square-free class of F(alpha).
    let Some(classes) = collect_residue_classes(&curve_coeffs, reduced, genus, is_even)? else {
        return Ok(HyperellipticObstruction::Inconclusive);
    };
    if classes.is_empty() {
        return Ok(HyperellipticObstruction::Inconclusive);
    }

    let mut candidate_order: Option<u64> = None;
    for class in &classes {
        check_cancelled()?;
        let outcome = run_prime_filter(genus, |p| {
            reduce_residue_class(&curve_coeffs, class, genus, is_even, p)
        })?;
        match outcome {
            TorsionFilterOutcome::ProvablyNonTorsion(cert) => {
                return Ok(HyperellipticObstruction::NonTorsionResidue(cert));
            }
            TorsionFilterOutcome::CandidateTorsion { order, .. } => {
                candidate_order = Some(candidate_order.map_or(order, |prev| lcm_u64(prev, order)));
            }
            TorsionFilterOutcome::Inconclusive => {
                return Ok(HyperellipticObstruction::Inconclusive);
            }
        }
    }

    Ok(match candidate_order {
        Some(order) => HyperellipticObstruction::CandidateTorsion { genus, order },
        None => HyperellipticObstruction::Inconclusive,
    })
}

/// One Besicovitch square-free class `d` of residues `sum n_i (P_i^+ - P_i^-) + n_inf (inf^+ - inf^-)`.
struct ResidueClass {
    square_free_d: BigInt,
    finite_terms: Vec<FinitePoleTerm>,
    inf_weight: i64,
    inf_scale: Option<BigRational>,
}

struct FinitePoleTerm {
    x: BigRational,
    y_scale: BigRational,
    weight: i64,
}

fn collect_residue_classes(
    curve: &[BigRational],
    reduced: &Reduced,
    genus: usize,
    is_even: bool,
) -> Result<Option<Vec<ResidueClass>>> {
    type GroupedEntry = (Option<(BigRational, BigRational)>, BigRational);
    let mut grouped: BTreeMap<BigInt, Vec<GroupedEntry>> = BTreeMap::new();
    let mut inf_scale_for_d: Option<(BigInt, BigRational)> = None;

    if is_even && reduced.polynomial.degree() == Some(genus) {
        let Some(c_g) = function_to_rational(&reduced.polynomial.coefficient(genus)) else {
            return Ok(None);
        };
        if !c_g.is_zero() {
            let lc = curve.last().expect("nonempty curve");
            let (s_inf, d) = square_free_parts(lc)?;
            let coeff = -&c_g / &s_inf;
            inf_scale_for_d = Some((d.clone(), s_inf));
            grouped.entry(d).or_default().push((None, coeff));
        }
    }

    if !reduced.numerator.is_zero() {
        let Some(num_q) = poly_to_rationals(&reduced.numerator) else {
            return Ok(None);
        };
        let Some(den_q) = poly_to_rationals(&reduced.denominator) else {
            return Ok(None);
        };
        let Some(roots) = rational_linear_roots(&den_q, reduced.denominator.variable())? else {
            return Ok(None);
        };
        let den_deriv = rational_derivative(&den_q);
        for alpha in roots {
            check_cancelled()?;
            let a_val = eval_rational_poly(&num_q, &alpha);
            if a_val.is_zero() {
                continue;
            }
            let b_prime = eval_rational_poly(&den_deriv, &alpha);
            let f_val = eval_rational_poly(curve, &alpha);
            if b_prime.is_zero() || f_val.is_zero() {
                return Ok(None);
            }
            let (s_i, d) = square_free_parts(&f_val)?;
            let residue = (a_val / b_prime) / &s_i;
            grouped
                .entry(d)
                .or_default()
                .push((Some((alpha, s_i)), residue));
        }
    }

    let mut classes = Vec::with_capacity(grouped.len());
    for (d, entries) in grouped {
        let Some(class) = build_integral_class(d, entries, inf_scale_for_d.as_ref()) else {
            return Ok(None);
        };
        classes.push(class);
    }
    Ok(Some(classes))
}

fn build_integral_class(
    square_free_d: BigInt,
    entries: Vec<(Option<(BigRational, BigRational)>, BigRational)>,
    inf_scale_for_d: Option<&(BigInt, BigRational)>,
) -> Option<ResidueClass> {
    let mut common_den = BigInt::one();
    for (_, coeff) in &entries {
        common_den = common_den.lcm(coeff.denom());
    }
    let mut ints: Vec<BigInt> = entries
        .iter()
        .map(|(_, c)| c.numer() * (&common_den / c.denom()))
        .collect();
    let mut g = BigInt::zero();
    for val in &ints {
        g = g.gcd(&val.abs());
    }
    if g.is_zero() {
        return None;
    }
    for val in &mut ints {
        *val /= &g;
    }
    let mut finite_terms = Vec::new();
    let mut inf_weight = 0i64;
    for ((point, _), weight_big) in entries.into_iter().zip(ints) {
        let weight = weight_big.to_i64()?;
        if weight == 0 {
            continue;
        }
        match point {
            Some((x, y_scale)) => finite_terms.push(FinitePoleTerm { x, y_scale, weight }),
            None => inf_weight = inf_weight.checked_add(weight)?,
        }
    }
    if finite_terms.is_empty() && inf_weight == 0 {
        return None;
    }
    let inf_scale = inf_scale_for_d
        .filter(|(d, _)| *d == square_free_d)
        .map(|(_, s)| s.clone());
    Some(ResidueClass {
        square_free_d,
        finite_terms,
        inf_weight,
        inf_scale,
    })
}

/// Core prime-comparison loop: find exact order `m_1` at the first good prime `p_1`,
/// then verify whether subsequent good primes match `m_1` in `O(log m_1)` Cantor ops.
fn run_prime_filter(
    genus: usize,
    mut reduce_mod_p: impl FnMut(u64) -> Option<(FpPoly, CantorDivisor)>,
) -> Result<TorsionFilterOutcome> {
    let mut reference: Option<(u64, u64, Vec<u64>)> = None;
    let mut primes_checked = 0usize;

    for &p in GOOD_REDUCTION_PRIMES {
        check_cancelled()?;
        let Some((curve_p, div_p)) = reduce_mod_p(p) else {
            continue;
        };
        match &reference {
            None => {
                let Some(max_order) = hasse_weil_upper(p, genus) else {
                    continue;
                };
                let Some(order_a) = div_p.exact_order(&curve_p, max_order)? else {
                    continue;
                };
                let factors = prime_factors_u64(order_a);
                reference = Some((p, order_a, factors));
                primes_checked = 1;
            }
            Some((prime_a, order_a, factors)) => {
                if let Some(mismatch) = check_mismatch(&div_p, *order_a, factors, &curve_p)? {
                    return Ok(TorsionFilterOutcome::ProvablyNonTorsion(
                        NonTorsionCertificate {
                            genus,
                            prime_a: *prime_a,
                            order_a: *order_a,
                            prime_b: p,
                            mismatch,
                        },
                    ));
                }
                primes_checked += 1;
                if primes_checked >= TORSION_CONFIRMATION_PRIMES {
                    return Ok(TorsionFilterOutcome::CandidateTorsion {
                        order: *order_a,
                        primes_checked,
                    });
                }
            }
        }
    }

    Ok(match reference {
        Some((_, order, _)) if primes_checked >= 2 => TorsionFilterOutcome::CandidateTorsion {
            order,
            primes_checked,
        },
        _ => TorsionFilterOutcome::Inconclusive,
    })
}

fn check_mismatch(
    divisor: &CantorDivisor,
    order: u64,
    prime_factors: &[u64],
    curve: &FpPoly,
) -> Result<Option<OrderMismatch>> {
    if !divisor.scale_u64(order, curve)?.is_identity() {
        return Ok(Some(OrderMismatch::NotAnnihilated));
    }
    for &factor in prime_factors {
        check_cancelled()?;
        if divisor.scale_u64(order / factor, curve)?.is_identity() {
            return Ok(Some(OrderMismatch::ProperDivisorAnnihilates(factor)));
        }
    }
    Ok(None)
}

/// Reduces an odd-degree curve `y^2 = F(x)` and Mumford pair `(u, v)` modulo `p`
/// into a monic curve `Y^2 = F_hat(X)` via the `F_p`-isomorphism `(X, Y) = (lc * x, lc^g * y)`.
fn reduce_odd_mumford(
    curve: &[BigRational],
    u: &[BigRational],
    v: &[BigRational],
    genus: usize,
    p: u64,
) -> Option<(FpPoly, CantorDivisor)> {
    let deg = 2 * genus + 1;
    let f_p = reduce_poly_mod_p(curve, p)?;
    if f_p.degree() != Some(deg) || !f_p.is_square_free() {
        return None;
    }
    let u_p = reduce_poly_mod_p(u, p)?;
    let v_p = reduce_poly_mod_p(v, p)?;
    let u_deg = u_p.degree()?;
    if u_deg > genus {
        return None;
    }
    let u_monic = u_p.monic();
    let v_rem = v_p.div_rem(&u_monic).1;
    // Verify `u | (f - v^2)` before accepting the Mumford pair.
    let residual = f_p.sub(&v_rem.mul(&v_rem)).div_rem(&u_monic).1;
    if !residual.is_zero() {
        return None;
    }
    let lc = f_p.leading_coeff();
    let monic_f = make_odd_monic(&f_p, genus);
    let u_hat = scale_x_poly(&u_monic, lc).monic();
    let lc_g = pow_mod(lc, genus as u64, p);
    let v_hat = scale_x_poly(&v_rem, lc).scale(lc_g).div_rem(&u_hat).1;
    let div = CantorDivisor { u: u_hat, v: v_hat };
    debug_assert!(div.is_valid(&monic_f));
    Some((monic_f, div))
}

/// Reduces a Besicovitch residue class modulo a split unramified good prime `p`.
fn reduce_residue_class(
    curve: &[BigRational],
    class: &ResidueClass,
    genus: usize,
    is_even: bool,
    p: u64,
) -> Option<(FpPoly, CantorDivisor)> {
    let expected_deg = if is_even {
        2 * genus + 2
    } else {
        2 * genus + 1
    };
    let f_p = reduce_poly_mod_p(curve, p)?;
    if f_p.degree() != Some(expected_deg) || !f_p.is_square_free() {
        return None;
    }
    let d_mod = bigint_mod_p(&class.square_free_d, p);
    if d_mod == 0 {
        return None;
    }
    let sqrt_d = sqrt_mod_p(d_mod, p)?;

    if !is_even {
        let lc = f_p.leading_coeff();
        let lc_g = pow_mod(lc, genus as u64, p);
        let monic_f = make_odd_monic(&f_p, genus);
        let mut acc = CantorDivisor::identity(p);
        for term in &class.finite_terms {
            let x_val = rational_mod_p(&term.x, p)?;
            let s_val = rational_mod_p(&term.y_scale, p)?;
            if s_val == 0 {
                return None;
            }
            let y_val = mul_mod(s_val, sqrt_d, p);
            let x_hat = mul_mod(lc, x_val, p);
            let y_hat = mul_mod(lc_g, y_val, p);
            let pt = CantorDivisor::point(x_hat, y_hat, p);
            // Intrinsic residue divisor `P^+ - P^- = 2(P^+ - inf)`.
            let pair = pt.add(&pt, &monic_f);
            let scaled = pair.scale_i64(term.weight, &monic_f).ok()?;
            acc = acc.add(&scaled, &monic_f);
        }
        return Some((monic_f, acc));
    }

    // Even degree `2g + 2`: move a Weierstrass root `r_p` of `f_p` to infinity.
    let root = (0..p).find(|&r| f_p.eval(r) == 0)?;
    let shifted = f_p.taylor_shift(root);
    // `shifted(z) = sum_{j=1}^{2g+2} b_j z^j`; reverse to `sum b_j t^{2g+2-j}`.
    let mut odd_coeffs = vec![0u64; 2 * genus + 2];
    for j in 1..=(2 * genus + 2) {
        odd_coeffs[2 * genus + 2 - j] = shifted.coeff(j);
    }
    let odd_f = FpPoly::new(p, odd_coeffs);
    if odd_f.degree() != Some(2 * genus + 1) {
        return None;
    }
    let lc = odd_f.leading_coeff();
    let lc_g = pow_mod(lc, genus as u64, p);
    let monic_f = make_odd_monic(&odd_f, genus);
    let mut acc = CantorDivisor::identity(p);

    if class.inf_weight != 0 {
        let s_inf = rational_mod_p(class.inf_scale.as_ref()?, p)?;
        if s_inf == 0 {
            return None;
        }
        let y_inf = mul_mod(s_inf, sqrt_d, p);
        let w_inf = mul_mod(lc_g, y_inf, p);
        let pt = CantorDivisor::point(0, w_inf, p);
        // Intrinsic `inf^+ - inf^- = 2(phi(inf^+) - inf')` is independent of `root`.
        let pair = pt.add(&pt, &monic_f);
        let scaled = pair.scale_i64(class.inf_weight, &monic_f).ok()?;
        acc = acc.add(&scaled, &monic_f);
    }

    for term in &class.finite_terms {
        let x_val = rational_mod_p(&term.x, p)?;
        let s_val = rational_mod_p(&term.y_scale, p)?;
        if s_val == 0 {
            return None;
        }
        let diff = sub_mod(x_val, root, p);
        if diff == 0 {
            return None;
        }
        let t_val = inv_mod(diff, p);
        let y_val = mul_mod(s_val, sqrt_d, p);
        let big_y = mul_mod(y_val, pow_mod(t_val, (genus + 1) as u64, p), p);
        let t_hat = mul_mod(lc, t_val, p);
        let w_hat = mul_mod(lc_g, big_y, p);
        let pt = CantorDivisor::point(t_hat, w_hat, p);
        let pair = pt.add(&pt, &monic_f);
        let scaled = pair.scale_i64(term.weight, &monic_f).ok()?;
        acc = acc.add(&scaled, &monic_f);
    }
    Some((monic_f, acc))
}

/// Monic odd-degree model `W^2 = T^{2g+1} + sum_{k=0}^{2g} lc^{2g-k} f_k T^k`.
fn make_odd_monic(f: &FpPoly, genus: usize) -> FpPoly {
    let p = f.p;
    let lc = f.leading_coeff();
    let mut coeffs = vec![0u64; 2 * genus + 2];
    coeffs[2 * genus + 1] = 1;
    let mut power = 1u64;
    for k in (0..=2 * genus).rev() {
        coeffs[k] = mul_mod(f.coeff(k), power, p);
        power = mul_mod(power, lc, p);
    }
    FpPoly::new(p, coeffs)
}

/// Substitutes `x = X / lc`, returning `lc^(deg poly) * poly(X / lc)` in `F_p[X]`.
fn scale_x_poly(poly: &FpPoly, lc: u64) -> FpPoly {
    let Some(deg) = poly.degree() else {
        return FpPoly::zero(poly.p);
    };
    let mut coeffs = vec![0u64; deg + 1];
    let mut power = 1u64;
    for k in (0..=deg).rev() {
        coeffs[k] = mul_mod(poly.coeff(k), power, poly.p);
        power = mul_mod(power, lc, poly.p);
    }
    FpPoly::new(poly.p, coeffs)
}

// ---------------------------------------------------------------------------
// Exact Mumford-representation Cantor arithmetic on `Jac(C)(F_p)`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
struct CantorDivisor {
    u: FpPoly,
    v: FpPoly,
}

impl CantorDivisor {
    fn identity(p: u64) -> Self {
        Self {
            u: FpPoly::one(p),
            v: FpPoly::zero(p),
        }
    }

    fn point(x: u64, y: u64, p: u64) -> Self {
        let neg_x = if x == 0 { 0 } else { p - x };
        Self {
            u: FpPoly::new(p, vec![neg_x, 1]),
            v: FpPoly::constant(p, y % p),
        }
    }

    fn is_identity(&self) -> bool {
        self.u.degree() == Some(0) && self.v.is_zero()
    }

    fn is_valid(&self, curve: &FpPoly) -> bool {
        let genus = (curve.degree().expect("odd curve") - 1) / 2;
        let Some(u_deg) = self.u.degree() else {
            return false;
        };
        if u_deg > genus || self.u.leading_coeff() != 1 {
            return false;
        }
        if let Some(v_deg) = self.v.degree()
            && v_deg >= u_deg
        {
            return false;
        }
        curve.sub(&self.v.mul(&self.v)).div_rem(&self.u).1.is_zero()
    }

    fn negate(&self) -> Self {
        Self {
            u: self.u.clone(),
            v: self.v.negate().div_rem(&self.u).1,
        }
    }

    /// Cantor composition + reduction on a monic odd-degree curve `y^2 = curve(x)`.
    fn add(&self, other: &Self, curve: &FpPoly) -> Self {
        if self.is_identity() {
            return other.clone();
        }
        if other.is_identity() {
            return self.clone();
        }
        let genus = (curve.degree().expect("odd curve") - 1) / 2;
        let (d1, e1, e2) = self.u.gcd_ext(&other.u);
        let v_sum = self.v.add(&other.v);
        let (d, c1, s3) = d1.gcd_ext(&v_sum);
        let s1 = c1.mul(&e1);
        let s2 = c1.mul(&e2);

        let d_sq = d.mul(&d);
        let mut u = self.u.mul(&other.u).div_rem(&d_sq).0.monic();
        let num = s1
            .mul(&self.u)
            .mul(&other.v)
            .add(&s2.mul(&other.u).mul(&self.v))
            .add(&s3.mul(&self.v.mul(&other.v).add(curve)));
        let mut v = num.div_rem(&d).0.div_rem(&u).1;

        while u.degree().is_some_and(|deg| deg > genus) {
            let next_u = curve.sub(&v.mul(&v)).div_rem(&u).0.monic();
            let next_v = v.negate().div_rem(&next_u).1;
            u = next_u;
            v = next_v;
        }
        let result = Self { u, v };
        debug_assert!(result.is_valid(curve));
        result
    }

    fn scale_u64(&self, mut n: u64, curve: &FpPoly) -> Result<Self> {
        let mut acc = Self::identity(curve.p);
        let mut base = self.clone();
        while n > 0 {
            check_cancelled()?;
            if n & 1 == 1 {
                acc = acc.add(&base, curve);
            }
            n >>= 1;
            if n > 0 {
                base = base.add(&base, curve);
            }
        }
        Ok(acc)
    }

    fn scale_i64(&self, n: i64, curve: &FpPoly) -> Result<Self> {
        let base = if n < 0 { self.negate() } else { self.clone() };
        base.scale_u64(n.unsigned_abs(), curve)
    }

    fn exact_order(&self, curve: &FpPoly, max_order: u64) -> Result<Option<u64>> {
        if self.is_identity() {
            return Ok(Some(1));
        }
        let mut acc = self.clone();
        for step in 1..=max_order {
            check_cancelled()?;
            if acc.is_identity() {
                return Ok(Some(step));
            }
            acc = acc.add(self, curve);
        }
        Ok(None)
    }

    fn has_exact_order(&self, order: u64, factors: &[u64], curve: &FpPoly) -> Result<bool> {
        Ok(check_mismatch(self, order, factors, curve)?.is_none())
    }
}

// ---------------------------------------------------------------------------
// Compact univariate `F_p[x]` arithmetic
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
struct FpPoly {
    p: u64,
    coeffs: Vec<u64>,
}

impl FpPoly {
    fn new(p: u64, mut coeffs: Vec<u64>) -> Self {
        for c in &mut coeffs {
            *c %= p;
        }
        while coeffs.last() == Some(&0) {
            coeffs.pop();
        }
        Self { p, coeffs }
    }

    fn zero(p: u64) -> Self {
        Self {
            p,
            coeffs: Vec::new(),
        }
    }

    fn one(p: u64) -> Self {
        Self::constant(p, 1)
    }

    fn constant(p: u64, c: u64) -> Self {
        Self::new(p, vec![c])
    }

    fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    fn degree(&self) -> Option<usize> {
        self.coeffs.len().checked_sub(1)
    }

    fn coeff(&self, index: usize) -> u64 {
        self.coeffs.get(index).copied().unwrap_or(0)
    }

    fn leading_coeff(&self) -> u64 {
        self.coeffs.last().copied().unwrap_or(0)
    }

    fn eval(&self, x: u64) -> u64 {
        let mut acc = 0u64;
        for &c in self.coeffs.iter().rev() {
            acc = add_mod(mul_mod(acc, x, self.p), c, self.p);
        }
        acc
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.coeffs.len().max(other.coeffs.len());
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(add_mod(self.coeff(i), other.coeff(i), self.p));
        }
        Self::new(self.p, out)
    }

    fn sub(&self, other: &Self) -> Self {
        let len = self.coeffs.len().max(other.coeffs.len());
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(sub_mod(self.coeff(i), other.coeff(i), self.p));
        }
        Self::new(self.p, out)
    }

    fn negate(&self) -> Self {
        let out = self
            .coeffs
            .iter()
            .map(|&c| if c == 0 { 0 } else { self.p - c })
            .collect();
        Self::new(self.p, out)
    }

    fn scale(&self, factor: u64) -> Self {
        let out = self
            .coeffs
            .iter()
            .map(|&c| mul_mod(c, factor, self.p))
            .collect();
        Self::new(self.p, out)
    }

    fn monic(&self) -> Self {
        if self.is_zero() {
            return self.clone();
        }
        self.scale(inv_mod(self.leading_coeff(), self.p))
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero(self.p);
        }
        let mut out = vec![0u64; self.coeffs.len() + other.coeffs.len() - 1];
        for (i, &a) in self.coeffs.iter().enumerate() {
            if a == 0 {
                continue;
            }
            for (j, &b) in other.coeffs.iter().enumerate() {
                out[i + j] = add_mod(out[i + j], mul_mod(a, b, self.p), self.p);
            }
        }
        Self::new(self.p, out)
    }

    fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        let Some(d_deg) = divisor.degree() else {
            panic!("division by zero polynomial over F_p");
        };
        if self.degree().is_none_or(|deg| deg < d_deg) {
            return (Self::zero(self.p), self.clone());
        }
        let mut rem = self.coeffs.clone();
        let inv_lc = inv_mod(divisor.leading_coeff(), self.p);
        let mut q = vec![0u64; self.coeffs.len() - d_deg];
        for i in (d_deg..rem.len()).rev() {
            let coeff = rem[i];
            if coeff == 0 {
                continue;
            }
            let factor = mul_mod(coeff, inv_lc, self.p);
            q[i - d_deg] = factor;
            for j in 0..=d_deg {
                let sub = mul_mod(factor, divisor.coeffs[j], self.p);
                rem[i - d_deg + j] = sub_mod(rem[i - d_deg + j], sub, self.p);
            }
        }
        (Self::new(self.p, q), Self::new(self.p, rem))
    }

    /// Returns monic `(g, s, t)` with `g = s * self + t * other`.
    fn gcd_ext(&self, other: &Self) -> (Self, Self, Self) {
        let (mut r0, mut r1) = (self.clone(), other.clone());
        let (mut s0, mut s1) = (Self::one(self.p), Self::zero(self.p));
        let (mut t0, mut t1) = (Self::zero(self.p), Self::one(self.p));
        while !r1.is_zero() {
            let (q, r2) = r0.div_rem(&r1);
            let s2 = s0.sub(&q.mul(&s1));
            let t2 = t0.sub(&q.mul(&t1));
            r0 = r1;
            r1 = r2;
            s0 = s1;
            s1 = s2;
            t0 = t1;
            t1 = t2;
        }
        if r0.is_zero() {
            return (r0, s0, t0);
        }
        let inv_lc = inv_mod(r0.leading_coeff(), self.p);
        (r0.scale(inv_lc), s0.scale(inv_lc), t0.scale(inv_lc))
    }

    fn derivative(&self) -> Self {
        if self.coeffs.len() <= 1 {
            return Self::zero(self.p);
        }
        let out = self
            .coeffs
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, &c)| mul_mod(c, (i as u64) % self.p, self.p))
            .collect();
        Self::new(self.p, out)
    }

    fn is_square_free(&self) -> bool {
        let deriv = self.derivative();
        if deriv.is_zero() {
            return false;
        }
        self.gcd_ext(&deriv).0.degree() == Some(0)
    }

    /// Computes `self(z + shift)` in `F_p[z]`.
    fn taylor_shift(&self, shift: u64) -> Self {
        let linear = Self::new(self.p, vec![shift % self.p, 1]);
        let mut acc = Self::zero(self.p);
        for &c in self.coeffs.iter().rev() {
            acc = acc.mul(&linear).add(&Self::constant(self.p, c));
        }
        acc
    }
}

// ---------------------------------------------------------------------------
// Scalar modular and rational helpers
// ---------------------------------------------------------------------------

fn add_mod(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 + b as u128) % (p as u128)) as u64
}

fn sub_mod(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { p - (b - a) }
}

fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % (p as u128)) as u64
}

fn pow_mod(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut acc = 1u64;
    base %= p;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_mod(acc, base, p);
        }
        exp >>= 1;
        if exp > 0 {
            base = mul_mod(base, base, p);
        }
    }
    acc
}

fn inv_mod(a: u64, p: u64) -> u64 {
    debug_assert!(!a.is_multiple_of(p));
    pow_mod(a, p - 2, p)
}

/// Tonelli–Shanks square root in `F_p` for odd prime `p`.
fn sqrt_mod_p(a: u64, p: u64) -> Option<u64> {
    let a = a % p;
    if a == 0 {
        return Some(0);
    }
    if pow_mod(a, (p - 1) / 2, p) != 1 {
        return None;
    }
    if p % 4 == 3 {
        return Some(pow_mod(a, (p + 1) / 4, p));
    }
    let mut q = p - 1;
    let mut s = 0u32;
    while q.is_multiple_of(2) {
        q /= 2;
        s += 1;
    }
    let z = (2..p).find(|&cand| pow_mod(cand, (p - 1) / 2, p) == p - 1)?;
    let mut m = s;
    let mut c = pow_mod(z, q, p);
    let mut t = pow_mod(a, q, p);
    let mut r = pow_mod(a, q.div_ceil(2), p);
    while t != 1 {
        let mut i = 1u32;
        let mut t2i = mul_mod(t, t, p);
        while t2i != 1 {
            t2i = mul_mod(t2i, t2i, p);
            i += 1;
        }
        let b = pow_mod(c, 1u64 << (m - i - 1), p);
        m = i;
        c = mul_mod(b, b, p);
        t = mul_mod(t, c, p);
        r = mul_mod(r, b, p);
    }
    Some(r)
}

fn bigint_mod_p(value: &BigInt, p: u64) -> u64 {
    let p_big = BigInt::from(p);
    let rem = value.mod_floor(&p_big);
    rem.to_u64().expect("remainder fits in u64")
}

fn rational_mod_p(value: &BigRational, p: u64) -> Option<u64> {
    let den = bigint_mod_p(value.denom(), p);
    if den == 0 {
        return None;
    }
    let num = bigint_mod_p(value.numer(), p);
    Some(mul_mod(num, inv_mod(den, p), p))
}

fn reduce_poly_mod_p(coeffs: &[BigRational], p: u64) -> Option<FpPoly> {
    let reduced = coeffs
        .iter()
        .map(|c| rational_mod_p(c, p))
        .collect::<Option<Vec<_>>>()?;
    Some(FpPoly::new(p, reduced))
}

fn hasse_weil_upper(p: u64, genus: usize) -> Option<u64> {
    let root = (p as f64).sqrt().floor() as u64 + 2;
    let exp = u32::try_from(2 * genus).ok()?;
    root.checked_pow(exp)
}

fn prime_factors_u64(mut n: u64) -> Vec<u64> {
    let mut factors = Vec::new();
    let mut d = 2u64;
    while d * d <= n {
        if n.is_multiple_of(d) {
            factors.push(d);
            while n.is_multiple_of(d) {
                n /= d;
            }
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if n > 1 {
        factors.push(n);
    }
    factors
}

fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd_u64(a, b)).saturating_mul(b)
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Decomposes a nonzero rational `q = s^2 * d` with `s > 0` and `d != 0` square-free.
fn square_free_parts(q: &BigRational) -> Result<(BigRational, BigInt)> {
    let prod = q.numer() * q.denom();
    let mag = prod.magnitude().clone();
    let factorization = try_factor_int(&mag)?;
    let mut square_root = BigUint::one();
    let mut sqfree_mag = BigUint::one();
    for (prime, exp) in factorization {
        square_root *= prime.pow(exp / 2);
        if exp % 2 == 1 {
            sqfree_mag *= prime;
        }
    }
    let d = if prod.is_negative() {
        -BigInt::from(sqfree_mag)
    } else {
        BigInt::from(sqfree_mag)
    };
    let s = BigRational::new(BigInt::from(square_root), q.denom().clone());
    debug_assert_eq!(&s * &s * BigRational::from_integer(d.clone()), *q);
    Ok((s, d))
}

fn rational_degree(coeffs: &[BigRational]) -> Option<usize> {
    coeffs.iter().rposition(|c| !c.is_zero())
}

fn function_to_rational(value: &Function) -> Option<BigRational> {
    if !value.numerator().variables().is_empty() || !value.denominator().variables().is_empty() {
        return None;
    }
    value.to_expr().ok()?.as_rational().cloned()
}

fn poly_to_rationals(poly: &Poly) -> Option<Vec<BigRational>> {
    poly.coefficients()
        .iter()
        .map(function_to_rational)
        .collect()
}

fn eval_rational_poly(coeffs: &[BigRational], x: &BigRational) -> BigRational {
    let mut acc = BigRational::zero();
    for c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn rational_derivative(coeffs: &[BigRational]) -> Vec<BigRational> {
    if coeffs.len() <= 1 {
        return Vec::new();
    }
    coeffs
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, c)| c * BigRational::from_integer(BigInt::from(i)))
        .collect()
}

/// Factors a square-free `Q[x]` denominator; returns `Some(roots)` iff all factors are linear.
fn rational_linear_roots(
    coeffs: &[BigRational],
    variable: &Symbol,
) -> Result<Option<Vec<BigRational>>> {
    let Some(deg) = rational_degree(coeffs) else {
        return Ok(Some(Vec::new()));
    };
    if deg == 0 {
        return Ok(Some(Vec::new()));
    }
    let uni = UniPolynomial::from_coefficients(coeffs[..=deg].to_vec());
    let factors = rational_factors(&uni, variable)?;
    let mut roots = Vec::with_capacity(factors.len());
    for (factor, mult) in factors {
        if mult != 1 || factor.degree() != Some(1) {
            return Ok(None);
        }
        let c0 = factor.coefficient(0);
        let c1 = factor.coefficient(1);
        roots.push(-c0 / c1);
    }
    Ok(Some(roots))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_expr;

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(BigInt::from(n), BigInt::from(d))
    }

    fn qi(n: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(n))
    }

    #[test]
    fn cantor_group_axioms_and_genus2_torsion_order_match_exact_curve() {
        // y^2 = x^5 + x^2 + 1 over F_7 (genus 2, square-free).
        let f = FpPoly::new(7, vec![1, 0, 1, 0, 0, 1]);
        assert!(f.is_square_free());
        // Point (0, 1) and (1, ?): f(0) = 1 = 1^2; f(2) = 32 + 4 + 1 = 37 = 2 mod 7 (9 = 2, 3^2=2).
        let p1 = CantorDivisor::point(0, 1, 7);
        let p2 = CantorDivisor::point(2, 3, 7);
        let p3 = CantorDivisor::point(0, 6, 7);
        assert!(p1.add(&p3, &f).is_identity());
        assert_eq!(p1.add(&p2, &f), p2.add(&p1, &f));
        let lhs = p1.add(&p2, &f).add(&p1, &f);
        let rhs = p1.add(&p1.add(&p2, &f), &f);
        assert_eq!(lhs, rhs);
        let ord = p1
            .exact_order(&f, hasse_weil_upper(7, 2).unwrap())
            .unwrap()
            .unwrap();
        assert!(ord > 1);
        assert!(p1.scale_u64(ord, &f).unwrap().is_identity());
    }

    #[test]
    fn mumford_certifier_distinguishes_torsion_from_non_torsion_genus2() {
        // Genus-2 curve y^2 = x^5 - x + 1: P = (0, 1) has infinite order in Jac(C)(Q).
        let curve = [qi(1), qi(-1), qi(0), qi(0), qi(0), qi(1)];
        let u = [qi(0), qi(1)]; // x
        let v = [qi(1)]; // 1
        let outcome = certify_mumford_non_torsion(&curve, &u, &v).unwrap();
        let TorsionFilterOutcome::ProvablyNonTorsion(cert) = outcome else {
            panic!("expected provably non-torsion, got {outcome:?}");
        };
        assert_eq!(cert.genus, 2);
        assert!(verify_mumford_certificate(&cert, &curve, &u, &v).unwrap());

        // 2-torsion Weierstrass point (0, 0) on y^2 = x^5 - x: exact order 2 at every good prime.
        let torsion_curve = [qi(0), qi(-1), qi(0), qi(0), qi(0), qi(1)];
        let u_t = [qi(0), qi(1)];
        let v_t = [qi(0)];
        let torsion = certify_mumford_non_torsion(&torsion_curve, &u_t, &v_t).unwrap();
        assert_eq!(
            torsion,
            TorsionFilterOutcome::CandidateTorsion {
                order: 2,
                primes_checked: TORSION_CONFIRMATION_PRIMES,
            }
        );
    }

    #[test]
    fn even_genus2_chebyshev_torsion_vs_non_torsion_infinity_divisor() {
        let x = Symbol::new("x");
        // Classic elementary Chebyshev integral: int x^2 / sqrt(x^6 + 1) dx = (1/3) asinh(x^3).
        // div(y + x^3) = 3(inf^- - inf^+) => exact torsion order 3 at EVERY good prime!
        let elem = parse_expr("x^2 * sqrt(x^6 + 1)^-1").unwrap();
        let elem_obs =
            certify_hyperelliptic_expression(&elem, &x, RischLimits::unbounded()).unwrap();
        assert_eq!(
            elem_obs,
            HyperellipticObstruction::CandidateTorsion { genus: 2, order: 3 }
        );

        // Perturbed genus-2 curve: x^2 / sqrt(x^6 + x + 1) has non-torsion infinity divisor.
        let non_elem = parse_expr("x^2 * sqrt(x^6 + x + 1)^-1").unwrap();
        let obs =
            certify_hyperelliptic_expression(&non_elem, &x, RischLimits::unbounded()).unwrap();
        assert!(
            matches!(
                obs,
                HyperellipticObstruction::NonTorsionResidue(ref cert) if cert.genus == 2
            ),
            "expected genus-2 non-torsion certificate, got {obs:?}"
        );
    }

    #[test]
    fn genus2_holomorphic_higher_pole_and_finite_pole_obstructions() {
        let x = Symbol::new("x");
        // Holomorphic differential dx / sqrt(x^5 + 1).
        let hol = parse_expr("sqrt(x^5 + 1)^-1").unwrap();
        assert_eq!(
            certify_hyperelliptic_expression(&hol, &x, RischLimits::unbounded()).unwrap(),
            HyperellipticObstruction::HolomorphicDifferential { genus: 2 }
        );

        // Higher-order pole at infinity after Hermite reduction: x^2 / sqrt(x^5 + 1).
        let high = parse_expr("x^2 * sqrt(x^5 + 1)^-1").unwrap();
        assert_eq!(
            certify_hyperelliptic_expression(&high, &x, RischLimits::unbounded()).unwrap(),
            HyperellipticObstruction::HigherOrderPoleAtInfinity {
                genus: 2,
                polynomial_degree: 2,
            }
        );

        // Third-kind differential with rational pole x = 0 on y^2 = x^5 - x + 1 (non-torsion).
        let pole = parse_expr("x^-1 * sqrt(x^5 - x + 1)^-1").unwrap();
        let obs = certify_hyperelliptic_expression(&pole, &x, RischLimits::unbounded()).unwrap();
        assert!(
            matches!(
                obs,
                HyperellipticObstruction::NonTorsionResidue(ref cert) if cert.genus == 2
            ),
            "expected genus-2 finite-pole non-torsion, got {obs:?}"
        );

        // Combined even-quartic elementary differential (2x + 2/x) / sqrt(x^4 + 1) = odd part of d/dx log(x(y+x^2)/(y+1)).
        let combined_elem = parse_expr("(2*x + 2*x^-1) * sqrt(x^4 + 1)^-1").unwrap();
        let comb_obs =
            certify_hyperelliptic_expression(&combined_elem, &x, RischLimits::unbounded()).unwrap();
        assert!(
            matches!(
                comb_obs,
                HyperellipticObstruction::CandidateTorsion { genus: 1, order } if order <= 4
            ),
            "expected torsion on elementary combined differential, got {comb_obs:?}"
        );
    }

    #[test]
    fn non_monic_curve_and_fractional_coefficients_certify_cleanly() {
        // y^2 = (3/2) x^5 - (1/2) x + 2, P = (0, sqrt(2)) -> test with rational point (1, sqrt(3))? Use y^2 = 3 x^5 - 2 x + 4 with P = (0, 2).
        let curve = [qi(4), qi(-2), qi(0), qi(0), qi(0), q(3, 2)];
        let u = [qi(0), qi(1)];
        let v = [qi(2)];
        let outcome = certify_mumford_non_torsion(&curve, &u, &v).unwrap();
        assert!(
            matches!(outcome, TorsionFilterOutcome::ProvablyNonTorsion(ref c) if c.genus == 2),
            "expected non-torsion for non-monic rational curve, got {outcome:?}"
        );
    }
}
