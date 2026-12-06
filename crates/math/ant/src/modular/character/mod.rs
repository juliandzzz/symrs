mod functional_equation;
mod l_values;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::{
    integer_gcd, integer_lcm,
    ntheory::{divisors, factor_int},
};

use super::ModularLimits;
use super::cyclotomic::{CyclotomicValue, check_root_order};
use crate::{AntError, Result};

/// A Dirichlet character specified by exact roots of unity on the unit group.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DirichletCharacter {
    root_order: u32,
    phases: Vec<Option<u32>>,
    conductor: usize,
}

impl DirichletCharacter {
    /// Constructs a character from a complete residue table, starting at residue zero.
    /// For root order n, `Some(j)` means ζₙʲ and `None` means zero.
    /// The table length is the modulus. The stored order is reduced to the image order.
    ///
    /// # Errors
    /// Returns an error for zero root order or modulus, excessive modulus, out-of-range
    /// phases, incorrect support, or failure of multiplicativity.
    pub fn from_phases(
        root_order: u32,
        phases: &[Option<u32>],
        limits: ModularLimits,
    ) -> Result<Self> {
        let modulus = phases.len();
        check_modulus(modulus, limits)?;
        if root_order == 0 {
            return Err(AntError::InvalidInput(
                "character root order must be positive",
            ));
        }
        for (phase, is_unit) in phases.iter().zip(unit_mask(modulus)) {
            if phase.is_some() != is_unit {
                return Err(AntError::InvalidInput(
                    "Dirichlet characters must vanish exactly on nonunits",
                ));
            }
            if phase.is_some_and(|j| j >= root_order) {
                return Err(AntError::InvalidInput(
                    "character phase is outside the root order",
                ));
            }
        }
        validate_homomorphism(phases, root_order)?;
        let conductor = character_conductor(phases);
        let mut common = root_order;
        for j in phases.iter().flatten() {
            common = integer_gcd(&BigInt::from(common), &BigInt::from(*j))
                .to_u32()
                .expect("gcd fits the root order");
            if common == 1 {
                break;
            }
        }
        Ok(Self {
            root_order: root_order / common,
            phases: phases.iter().map(|j| j.map(|j| j / common)).collect(),
            conductor,
        })
    }

    /// Constructs the principal character of the given modulus.
    ///
    /// # Errors
    /// Returns an error if the modulus is zero or exceeds the table limit.
    pub fn principal(modulus: usize, limits: ModularLimits) -> Result<Self> {
        check_modulus(modulus, limits)?;
        Ok(Self {
            root_order: 1,
            phases: unit_mask(modulus)
                .into_iter()
                .map(|unit| unit.then_some(0))
                .collect(),
            conductor: 1,
        })
    }

    /// Returns the original modulus, not necessarily the conductor.
    #[must_use]
    pub fn modulus(&self) -> usize {
        self.phases.len()
    }

    /// Returns the modulus of the inducing primitive character.
    #[must_use]
    pub const fn conductor(&self) -> usize {
        self.conductor
    }

    /// Returns whether the character is not induced from a proper divisor of its modulus.
    #[must_use]
    pub fn is_primitive(&self) -> bool {
        self.conductor() == self.modulus()
    }

    /// Returns whether χ(−1) = +1. An odd character has χ(−1) = −1.
    #[must_use]
    pub fn is_even(&self) -> bool {
        self.phase(-1) == Some(0)
    }

    /// Returns the unnormalized character inner product Σₐ χ(a) ψ̅(a).
    /// Requires a common modulus; orthogonal characters give zero.
    pub fn orthogonality_sum(&self, other: &Self) -> Result<usize> {
        if self.modulus() != other.modulus() {
            return Err(AntError::InvalidInput("character moduli differ"));
        }
        // The constructor reduces phase tables to their common minimal order.
        Ok(if self == other {
            self.phases.iter().flatten().count()
        } else {
            0
        })
    }

    /// Returns the order of the character on the unit group.
    #[must_use]
    pub const fn root_order(&self) -> u32 {
        self.root_order
    }

    /// Returns the phase j in χ(a) = ζₙʲ with n = `root_order()`, or `None` if χ(a) = 0.
    #[must_use]
    pub fn phase(&self, a: i64) -> Option<u32> {
        self.phases[i128::from(a).rem_euclid(self.modulus() as i128) as usize]
    }

    /// Computes τ(χ) = Σₐ χ(a) exp(2πia/m) in the cyclotomic field for
    /// lcm(m, ord(χ)), using the character modulus m (even if χ is imprimitive).
    ///
    /// # Errors
    /// Returns an error when the required cyclotomic order exceeds the work limit.
    pub fn gauss_sum(&self, limits: ModularLimits) -> Result<CyclotomicValue> {
        let root_order = check_root_order(
            integer_lcm(
                &BigInt::from(self.modulus()),
                &BigInt::from(self.root_order),
            ),
            limits,
        )?;
        let additive_stride = root_order / self.modulus();
        let character_stride = root_order / self.root_order as usize;
        let mut coefficients = vec![BigRational::zero(); root_order];
        for (a, phase) in self.phases.iter().enumerate() {
            if let Some(j) = phase {
                let index = (a as u128 * additive_stride as u128
                    + u128::from(*j) * character_stride as u128)
                    % root_order as u128;
                coefficients[index as usize] += BigRational::one();
            }
        }
        Ok(CyclotomicValue::reduce(root_order, coefficients))
    }
}

fn check_modulus(modulus: usize, limits: ModularLimits) -> Result<()> {
    if modulus == 0 {
        return Err(AntError::InvalidInput("character modulus must be positive"));
    }
    if modulus > limits.max_character_modulus
        || std::alloc::Layout::array::<Option<u32>>(modulus).is_err()
    {
        return Err(AntError::ResourceLimit("Dirichlet character modulus"));
    }
    Ok(())
}

fn unit_mask(modulus: usize) -> Vec<bool> {
    let mut units = vec![true; modulus];
    for p in factor_int(&BigUint::from(modulus)).into_keys() {
        let p = p.to_usize().expect("prime divisor fits its modulus");
        units
            .iter_mut()
            .step_by(p)
            .for_each(|is_unit| *is_unit = false);
    }
    units
}

fn validate_homomorphism(phases: &[Option<u32>], root_order: u32) -> Result<()> {
    let modulus = phases.len();
    let identity = 1 % modulus;
    if phases[identity] != Some(0) {
        return Err(AntError::InvalidInput(
            "character must take value one at the identity",
        ));
    }
    let residue_product = |a: usize, b: usize| ((a as u128 * b as u128) % modulus as u128) as usize;
    let units: Vec<_> = phases
        .iter()
        .enumerate()
        .filter_map(|(a, j)| j.map(|j| (a, j)))
        .collect();
    let mut reached = vec![false; modulus];
    reached[identity] = true;
    let mut subgroup = vec![identity];
    // Multiplicativity against generators suffices. Each new generator enlarges the
    // subgroup by at least a factor of two, even for noncyclic unit groups.
    for &(generator, phase) in &units {
        if reached[generator] {
            continue;
        }
        for &(a, j) in &units {
            let expected = ((u64::from(j) + u64::from(phase)) % u64::from(root_order)) as u32;
            if phases[residue_product(a, generator)] != Some(expected) {
                return Err(AntError::InvalidInput(
                    "Dirichlet character phases are not multiplicative",
                ));
            }
        }
        let mut i = 0;
        while i < subgroup.len() {
            let product = residue_product(subgroup[i], generator);
            if !reached[product] {
                reached[product] = true;
                subgroup.push(product);
            }
            i += 1;
        }
    }
    Ok(())
}

fn character_conductor(phases: &[Option<u32>]) -> usize {
    let modulus = phases.len();
    // Lifting units modulo a divisor of m is surjective, so fiber constancy
    // characterizes the divisors through which the unit-group homomorphism factors.
    divisors(&BigUint::from(modulus))
        .into_iter()
        .map(|d| d.to_usize().expect("divisor fits its modulus"))
        .find(|&d| {
            let mut fibers = vec![None; d];
            phases
                .iter()
                .enumerate()
                .filter_map(|(a, j)| j.map(|j| (a, j)))
                .all(|(a, j)| *fibers[a % d].get_or_insert(j) == j)
        })
        .expect("a character always factors through its own modulus")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_noncyclic_tables_and_finds_imprimitive_conductor() {
        let limits = ModularLimits::default();
        let phases = [None, Some(0), None, Some(2), None, Some(0), None, Some(2)];
        let chi = DirichletCharacter::from_phases(4, &phases, limits).unwrap();
        assert_eq!(
            (chi.modulus(), chi.conductor(), chi.root_order()),
            (8, 4, 2)
        );
        assert_eq!(chi.phase(-1), Some(1));
        assert_eq!(chi.phase(2), None);
        let mut invalid = phases;
        invalid[7] = Some(0);
        assert!(DirichletCharacter::from_phases(4, &invalid, limits).is_err());
        invalid[0] = Some(0);
        assert!(DirichletCharacter::from_phases(4, &invalid, limits).is_err());
    }

    #[test]
    fn orthogonality_uses_canonical_values_and_checked_moduli() {
        let limits = ModularLimits::default();
        let odd =
            DirichletCharacter::from_phases(4, &[None, Some(0), None, Some(2)], limits).unwrap();
        let same =
            DirichletCharacter::from_phases(2, &[None, Some(0), None, Some(1)], limits).unwrap();
        let even = DirichletCharacter::principal(4, limits).unwrap();
        assert!(odd.is_primitive());
        assert!(!odd.is_even());
        assert!(!even.is_primitive());
        assert!(even.is_even());
        assert_eq!(odd.orthogonality_sum(&same).unwrap(), 2);
        assert_eq!(odd.orthogonality_sum(&even).unwrap(), 0);
        let different = DirichletCharacter::principal(3, limits).unwrap();
        assert!(matches!(
            odd.orthogonality_sum(&different),
            Err(AntError::InvalidInput(_))
        ));
    }

    #[test]
    fn gauss_sums_are_reduced_modulo_the_cyclotomic_polynomial() {
        let limits = ModularLimits::default();
        let chi =
            DirichletCharacter::from_phases(2, &[None, Some(0), None, Some(1)], limits).unwrap();
        let gauss = chi.gauss_sum(limits).unwrap();
        assert_eq!(gauss.root_order(), 4);
        assert_eq!(gauss.as_rational(), None);
        assert_eq!(
            gauss.polynomial().coefficients(),
            [0, 2].map(|x| BigRational::from_integer(x.into()))
        );
        let chi = DirichletCharacter::principal(5, limits).unwrap();
        assert_eq!(
            chi.gauss_sum(limits).unwrap().polynomial().coefficients(),
            [BigRational::from_integer((-1).into())]
        );
        assert!(matches!(
            chi.gauss_sum(limits.with_max_cyclotomic_order(4)),
            Err(AntError::ResourceLimit(_))
        ));
    }
}
