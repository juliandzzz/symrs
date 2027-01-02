//! Selected 2022 CODATA recommended values in coherent SI units.

use num_bigint::BigInt;
use num_rational::BigRational;

use super::{Dimension, Quantity};
use crate::{Expr, pi};

/// Returns a [CODATA 2022](https://physics.nist.gov/cuu/Constants/Table/allascii.txt)
/// value by case-sensitive symbol, or `None` for an unknown symbol.
///
/// The SI defining constants (`c`, `h`, `e`, `k_B`, `N_A`, `Delta_nu_Cs`, `K_cd`)
/// and the derived `hbar`, `eV`, `R`, `F` and `sigma_SB` are exact.
/// For `G`, `alpha`, `m_e`, `m_p`, `m_n`, `m_u`, `a_0`, `R_inf`, `mu_0`,
/// `epsilon_0`, `l_P`, `m_P` and `t_P` the rational is the published central
/// value, not a physical identity. See [`codata_uncertainty`].
#[must_use]
pub fn codata(name: &str) -> Option<Quantity> {
    let (dimension, scale) = lookup(name)?;
    let value = match scale {
        Scale::Exact(value) => value(),
        Scale::Measured(digits, _, places) => {
            Expr::from_normalized_rational(decimal(digits, places))
        }
    };
    Some(Quantity::from_si(value, dimension))
}

/// Returns the absolute standard uncertainty in the same SI units as [`codata`].
/// Exact constants have zero uncertainty; unknown constants return `None`.
#[must_use]
pub fn codata_uncertainty(name: &str) -> Option<Quantity> {
    let (dimension, scale) = lookup(name)?;
    let uncertainty = match scale {
        Scale::Exact(_) => Expr::integer(0),
        Scale::Measured(_, digits, places) => {
            Expr::from_normalized_rational(decimal(digits, places))
        }
    };
    Some(Quantity::from_si(uncertainty, dimension))
}

pub(super) fn constant_dimension(name: &str) -> Option<Dimension> {
    lookup(name).map(|(dimension, _)| dimension)
}

enum Scale {
    Exact(fn() -> Expr),
    // Central digits and standard uncertainty share the same decimal place.
    Measured(i64, i64, u32),
}

fn lookup(name: &str) -> Option<(Dimension, Scale)> {
    use Scale::{Exact, Measured};

    let (exponents, scale) = match name {
        "c" => ([1, 0, -1, 0, 0, 0, 0], Exact(|| Expr::integer(C))),
        "h" => (
            [2, 1, -1, 0, 0, 0, 0],
            Exact(|| Expr::from_normalized_rational(planck())),
        ),
        "e" => (
            [0, 0, 1, 1, 0, 0, 0],
            Exact(|| Expr::from_normalized_rational(charge())),
        ),
        "k_B" | "kB" => (
            [2, 1, -2, 0, -1, 0, 0],
            Exact(|| Expr::from_normalized_rational(boltzmann())),
        ),
        "N_A" | "NA" => ([0, 0, 0, 0, 0, -1, 0], Exact(|| Expr::integer(AVOGADRO))),
        "Delta_nu_Cs" => (
            [0, 0, -1, 0, 0, 0, 0],
            Exact(|| Expr::integer(9_192_631_770_i64)),
        ),
        "K_cd" => ([-2, -1, 3, 0, 0, 0, 1], Exact(|| Expr::integer(683))),
        "hbar" | "ℏ" => ([2, 1, -1, 0, 0, 0, 0], Exact(reduced_planck)),
        "eV" => (
            [2, 1, -2, 0, 0, 0, 0],
            Exact(|| Expr::from_normalized_rational(charge())),
        ),
        "R" => (
            [2, 1, -2, 0, -1, -1, 0],
            Exact(|| Expr::from_normalized_rational(boltzmann() * BigInt::from(AVOGADRO))),
        ),
        "F" => (
            [0, 0, 1, 1, 0, -1, 0],
            Exact(|| Expr::from_normalized_rational(charge() * BigInt::from(AVOGADRO))),
        ),
        "sigma_SB" | "sigma" => ([0, 1, -3, 0, -4, 0, 0], Exact(stefan_boltzmann)),
        "G" => ([3, -1, -2, 0, 0, 0, 0], Measured(667_430, 15, 16)),
        "alpha" => ([0; 7], Measured(72_973_525_643, 11, 13)),
        "m_e" | "me" => ([0, 1, 0, 0, 0, 0, 0], Measured(91_093_837_139, 28, 41)),
        "m_p" | "mp" => ([0, 1, 0, 0, 0, 0, 0], Measured(167_262_192_595, 52, 38)),
        "m_n" | "mn" => ([0, 1, 0, 0, 0, 0, 0], Measured(167_492_750_056, 85, 38)),
        "m_u" => ([0, 1, 0, 0, 0, 0, 0], Measured(166_053_906_892, 52, 38)),
        "a_0" | "a0" => ([1, 0, 0, 0, 0, 0, 0], Measured(529_177_210_544, 82, 22)),
        "R_inf" => ([-1, 0, 0, 0, 0, 0, 0], Measured(10_973_731_568_157, 12, 6)),
        "mu_0" | "mu0" => ([1, 1, -2, -2, 0, 0, 0], Measured(125_663_706_127, 20, 17)),
        "epsilon_0" | "epsilon0" | "eps0" => {
            ([-3, -1, 4, 2, 0, 0, 0], Measured(88_541_878_188, 14, 22))
        }
        "l_P" => ([1, 0, 0, 0, 0, 0, 0], Measured(1_616_255, 18, 41)),
        "m_P" => ([0, 1, 0, 0, 0, 0, 0], Measured(2_176_434, 24, 14)),
        "t_P" => ([0, 0, 1, 0, 0, 0, 0], Measured(5_391_247, 60, 50)),
        _ => return None,
    };
    Some((Dimension::new(exponents), scale))
}

const C: i64 = 299_792_458;
const AVOGADRO: i128 = 602_214_076_000_000_000_000_000;

fn decimal(digits: i64, places: u32) -> BigRational {
    BigRational::new(digits.into(), BigInt::from(10).pow(places))
}

fn planck() -> BigRational {
    decimal(662_607_015, 42)
}

fn charge() -> BigRational {
    decimal(1_602_176_634, 28)
}

fn boltzmann() -> BigRational {
    decimal(1_380_649, 29)
}

fn reduced_planck() -> Expr {
    Expr::mul([
        Expr::from_normalized_rational(planck() / BigInt::from(2)),
        Expr::pow(pi(), -1).expect("pi is nonzero"),
    ])
}

fn stefan_boltzmann() -> Expr {
    let scale = boltzmann().pow(4) * BigRational::new(2.into(), 15.into())
        / planck().pow(3)
        / BigInt::from(C).pow(2);
    Expr::mul([
        Expr::from_normalized_rational(scale),
        Expr::pow(pi(), 5).expect("positive integer power"),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defining_and_derived_values_retain_exact_scales() {
        for name in [
            "c",
            "h",
            "e",
            "k_B",
            "N_A",
            "Delta_nu_Cs",
            "K_cd",
            "hbar",
            "sigma_SB",
        ] {
            let value = codata(name).unwrap();
            let uncertainty = codata_uncertainty(name).unwrap();
            assert!(uncertainty.si_value().is_zero());
            assert_eq!(uncertainty.dimension(), value.dimension());
        }
        assert_eq!(codata("c").unwrap().si_value(), &Expr::integer(299_792_458));
        assert_eq!(
            codata("hbar").unwrap().si_value(),
            &Expr::mul([
                Expr::rational(3_313_035_075_i64, BigInt::from(10).pow(43)).unwrap(),
                Expr::pow(pi(), -1).unwrap(),
            ])
        );
        let k = codata("k_B").unwrap();
        let n = codata("N_A").unwrap();
        assert_eq!(k.multiply(&n).unwrap(), codata("R").unwrap());
        let sigma = codata("sigma_SB").unwrap();
        let c = codata("c").unwrap();
        let h = codata("h").unwrap();
        let scaled = sigma
            .multiply(&c.pow_integer(2).unwrap())
            .unwrap()
            .multiply(&h.pow_integer(3).unwrap())
            .unwrap();
        let factor = Quantity::from_si(
            Expr::mul([Expr::rational(2, 15).unwrap(), Expr::pow(pi(), 5).unwrap()]),
            Dimension::dimensionless(),
        );
        assert_eq!(scaled, factor.multiply(&k.pow_integer(4).unwrap()).unwrap());
    }

    #[test]
    fn measured_values_keep_the_published_digits_and_standard_uncertainty() {
        for (name, value, uncertainty, places) in [
            ("G", 667_430_i64, 15, 16),
            ("m_e", 91_093_837_139, 28, 41),
            ("alpha", 72_973_525_643, 11, 13),
            ("mu_0", 125_663_706_127, 20, 17),
            ("epsilon_0", 88_541_878_188, 14, 22),
        ] {
            let central = codata(name).unwrap();
            let error = codata_uncertainty(name).unwrap();
            let denominator = BigInt::from(10).pow(places);
            assert_eq!(error.dimension(), central.dimension());
            assert_eq!(
                central.si_value(),
                &Expr::rational(value, denominator.clone()).unwrap()
            );
            assert_eq!(
                error.si_value(),
                &Expr::rational(uncertainty, denominator).unwrap()
            );
        }
        assert!(codata("unknown").is_none());
        assert!(codata_uncertainty("unknown").is_none());
    }
}
