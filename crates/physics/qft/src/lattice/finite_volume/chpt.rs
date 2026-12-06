//! One-loop pion observables in the isospin limit of SU(2) and SU(3) ChPT.

use num_rational::BigRational;
use num_traits::Signed;
use symrs::{Expr, ExprError, ln, pi};
use thiserror::Error;

/// Invalid explicit ChPT parameters or a Bessel sum outside its supported size.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ChptError {
    #[error("{0} must be strictly positive")]
    Nonpositive(&'static str),
    #[error("squared Bessel sum radius must be in 1..=1024")]
    ShellRadius,
    #[error(transparent)]
    Expr(#[from] ExprError),
}

/// Renormalized SU(3) low-energy constants at the supplied subtraction scale.
#[derive(Clone, Debug)]
pub struct Su3PionLecs {
    l4: Expr,
    l5: Expr,
    l6: Expr,
    l8: Expr,
}

impl Su3PionLecs {
    pub const fn new(l4: Expr, l5: Expr, l6: Expr, l8: Expr) -> Self {
        Self { l4, l5, l6, l8 }
    }
}

/// SU(2) NLO `(M_pi^2, F_pi)` with the convention `F_pi ≈ 92 MeV`.
///
/// `chi` is the LO pion mass squared; `lambda3_sq` and `lambda4_sq` are the
/// squared scale-independent SU(2) chiral scales. A cubic periodic spatial
/// box of side `box_length` adds the one-loop p-regime correction. Infinite
/// Euclidean time, exact isospin, and positive masses and scales are assumed.
pub fn su2_pion_nlo(
    chi: &Expr,
    f: &Expr,
    lambda3_sq: &Expr,
    lambda4_sq: &Expr,
    box_length: Option<&Expr>,
) -> Result<(Expr, Expr), ChptError> {
    validate_positive([
        ("LO pion mass squared", chi),
        ("LO decay constant", f),
        ("Lambda_3 squared", lambda3_sq),
        ("Lambda_4 squared", lambda4_sq),
    ])?;
    let volume_log = finite_log(chi, box_length)?;
    let unit = chiral_loop_unit(f);
    let mass_log = Expr::add([log_ratio(chi, lambda3_sq), volume_log.clone()]);
    let decay_log = Expr::add([log_ratio(chi, lambda4_sq), volume_log]);
    Ok((
        corrected(chi, Expr::mul([chi.clone(), unit.clone(), mass_log])),
        corrected(
            f,
            Expr::mul([Expr::integer(-2), chi.clone(), unit, decay_log]),
        ),
    ))
}

/// SU(3) NLO `(M_pi^2, F_pi)` with the convention `F_pi ≈ 92 MeV`.
///
/// Uses LO masses `chi_pi`, `chi_k`, and the LO Gell-Mann–Okubo η mass,
/// with renormalized LECs at `scale_sq = mu^2`. Optional periodic cubic
/// finite-volume terms assume the p regime with infinite Euclidean time.
pub fn su3_pion_nlo(
    chi_pi: &Expr,
    chi_k: &Expr,
    f: &Expr,
    scale_sq: &Expr,
    lecs: &Su3PionLecs,
    box_length: Option<&Expr>,
) -> Result<(Expr, Expr), ChptError> {
    let chi_eta = Expr::mul([
        third(),
        Expr::add([
            Expr::mul([Expr::integer(4), chi_k.clone()]),
            scaled(-1, chi_pi),
        ]),
    ]);
    validate_positive([
        ("LO pion mass squared", chi_pi),
        ("LO kaon mass squared", chi_k),
        ("LO eta mass squared", &chi_eta),
        ("LO decay constant", f),
        ("subtraction scale squared", scale_sq),
    ])?;
    let unit = chiral_loop_unit(f);
    let mu = |mass_sq: &Expr| -> Result<Expr, ChptError> {
        let volume_log = finite_log(mass_sq, box_length)?;
        Ok(Expr::mul([
            unit.clone(),
            mass_sq.clone(),
            Expr::add([log_ratio(mass_sq, scale_sq), volume_log]),
        ]))
    };
    let mu_pi = mu(chi_pi)?;
    let mu_k = mu(chi_k)?;
    let mu_eta = mu(&chi_eta)?;
    let trace_chi = Expr::add([chi_pi.clone(), scaled(2, chi_k)]);
    let f_inv_sq = reciprocal_power(f, -2);
    let low_energy = |prefactor, singlet, valence| {
        Expr::mul([
            Expr::integer(prefactor),
            f_inv_sq.clone(),
            Expr::add([
                Expr::mul([trace_chi.clone(), singlet]),
                Expr::mul([chi_pi.clone(), valence]),
            ]),
        ])
    };
    let mass_local = low_energy(
        8,
        Expr::add([scaled(2, &lecs.l6), scaled(-1, &lecs.l4)]),
        Expr::add([scaled(2, &lecs.l8), scaled(-1, &lecs.l5)]),
    );
    let decay_local = low_energy(4, lecs.l4.clone(), lecs.l5.clone());
    Ok((
        corrected(
            chi_pi,
            Expr::add([
                mu_pi.clone(),
                Expr::mul([scaled(-1, &third()), mu_eta]),
                mass_local,
            ]),
        ),
        corrected(
            f,
            Expr::add([scaled(-2, &mu_pi), scaled(-1, &mu_k), decay_local]),
        ),
    ))
}

/// The formal cubic periodic-box shape `g1(λ) = 4 Σ_{n≠0} K₁(λ|n|)/(λ|n|)`,
/// or its exact (not error-certified) truncation to `0 < |n|² ≤ squared_radius`.
pub fn shape_g1(lambda: &Expr, squared_radius: Option<u16>) -> Result<Expr, ChptError> {
    validate_positive([("mass times box length", lambda)])?;
    let Some(radius) = squared_radius else {
        return Ok(Expr::apply("ChptG1", [lambda.clone()]));
    };
    if !(1..=1024).contains(&radius) {
        return Err(ChptError::ShellRadius);
    }
    let multiplicities = shells(radius);
    Ok(Expr::add(
        multiplicities
            .into_iter()
            .enumerate()
            .skip(1)
            .filter(|(_, count)| *count != 0)
            .map(|(norm_sq, count)| {
                let norm = Expr::integer(norm_sq);
                let radius = Expr::pow_rational(norm.clone(), half(1))
                    .expect("nonzero squared shell radius");
                let inv_radius =
                    Expr::pow_rational(norm, half(-1)).expect("nonzero squared shell radius");
                let z = Expr::mul([lambda.clone(), radius]);
                Expr::mul([
                    Expr::integer(4 * count),
                    Expr::apply("BesselK", [Expr::integer(1), z.clone()]),
                    reciprocal_power(lambda, -1),
                    inv_radius,
                ])
            }),
    ))
}

fn shells(radius: u16) -> Vec<i32> {
    let radius = i32::from(radius);
    let mut counts = vec![0; radius as usize + 1];
    let n = radius.isqrt();
    for x in -n..=n {
        for y in -n..=n {
            let xy = x * x + y * y;
            if xy <= radius {
                let z_max = (radius - xy).isqrt();
                for z in -z_max..=z_max {
                    counts[(xy + z * z) as usize] += 1;
                }
            }
        }
    }
    counts
}

fn validate_positive<const N: usize>(values: [(&'static str, &Expr); N]) -> Result<(), ChptError> {
    for (name, value) in values {
        if value.as_rational().is_some_and(|q| !q.is_positive()) {
            return Err(ChptError::Nonpositive(name));
        }
    }
    Ok(())
}

fn finite_log(mass_sq: &Expr, box_length: Option<&Expr>) -> Result<Expr, ChptError> {
    let Some(l) = box_length else {
        return Ok(Expr::integer(0));
    };
    validate_positive([("box length", l)])?;
    let mass = Expr::pow_rational(mass_sq.clone(), half(1))?;
    shape_g1(&Expr::mul([mass, l.clone()]), None)
}

fn log_ratio(numerator: &Expr, denominator: &Expr) -> Expr {
    let ratio = Expr::mul([numerator.clone(), reciprocal_power(denominator, -1)]);
    if ratio.as_rational().is_some_and(num_traits::One::is_one) {
        Expr::integer(0)
    } else {
        ln(ratio)
    }
}

fn reciprocal_power(base: &Expr, n: i32) -> Expr {
    Expr::pow(base.clone(), n).expect("explicit nonpositive physical inputs were rejected")
}

fn chiral_loop_unit(f: &Expr) -> Expr {
    Expr::mul([
        Expr::rational(1, 32).expect("nonzero constant denominator"),
        // The inverse of the exact positive circle constant needs no guard.
        reciprocal_power(&pi(), -2).without_conditions(),
        reciprocal_power(f, -2),
    ])
}

fn half(numerator: i32) -> BigRational {
    BigRational::new(numerator.into(), 2.into())
}

fn third() -> Expr {
    Expr::rational(1, 3).expect("nonzero constant denominator")
}

fn scaled(n: i32, value: &Expr) -> Expr {
    Expr::mul([Expr::integer(n), value.clone()])
}

fn corrected(lo: &Expr, delta: Expr) -> Expr {
    Expr::mul([lo.clone(), Expr::add([Expr::integer(1), delta])])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_g1_shells_are_exact() {
        assert_eq!(shells(6), [1, 6, 12, 8, 6, 24, 24]);
        let z = Expr::integer(2);
        let expected = Expr::mul([
            Expr::integer(12),
            Expr::apply("BesselK", [Expr::integer(1), z.clone()]),
        ]);
        assert_eq!(shape_g1(&z, Some(1)).unwrap(), expected);
    }

    #[test]
    fn equal_log_scales_recover_lo_in_infinite_volume() {
        let chi = Expr::integer(4);
        let f = Expr::integer(2);
        let zero = Expr::integer(0);
        let lecs = Su3PionLecs::new(zero.clone(), zero.clone(), zero.clone(), zero);
        assert_eq!(
            su2_pion_nlo(&chi, &f, &chi, &chi, None).unwrap(),
            (chi.clone(), f.clone())
        );
        assert_eq!(
            su3_pion_nlo(&chi, &chi, &f, &chi, &lecs, None).unwrap(),
            (chi, f)
        );
    }

    #[test]
    fn su3_local_terms_follow_the_lo_mass_trace_and_pole_residue() {
        let chi = Expr::integer(4);
        let f = Expr::integer(2);
        let l4 = Expr::rational(1, 16).unwrap();
        let l5 = Expr::rational(1, 8).unwrap();
        let lecs = Su3PionLecs::new(l4.clone(), l5.clone(), l4, l5);
        assert_eq!(
            su3_pion_nlo(&chi, &chi, &f, &chi, &lecs, None).unwrap(),
            (Expr::integer(14), Expr::rational(9, 2).unwrap())
        );
    }

    #[test]
    fn su2_finite_volume_has_one_half_mass_squared_and_minus_one_decay_coefficient() {
        let one = Expr::integer(1);
        let l = Expr::symbol("L");
        let g1 = Expr::apply("ChptG1", [l.clone()]);
        let chi = reciprocal_power(&pi(), -2).without_conditions();
        let (m2, f) = su2_pion_nlo(&one, &one, &one, &one, Some(&l)).unwrap();
        assert_eq!(
            m2,
            Expr::add([
                one.clone(),
                Expr::mul([Expr::rational(1, 32).unwrap(), chi.clone(), g1.clone()])
            ])
        );
        assert_eq!(
            f,
            Expr::add([one, Expr::mul([Expr::rational(-1, 16).unwrap(), chi, g1])])
        );
    }

    #[test]
    fn unusual_chiral_scales_and_work_sizes_are_rejected() {
        let one = Expr::integer(1);
        let zero = Expr::integer(0);
        assert_eq!(
            su2_pion_nlo(&one, &zero, &one, &one, None),
            Err(ChptError::Nonpositive("LO decay constant"))
        );
        assert_eq!(shape_g1(&one, Some(1025)), Err(ChptError::ShellRadius));
        assert_eq!(
            shape_g1(&zero, None),
            Err(ChptError::Nonpositive("mass times box length"))
        );
    }
}
