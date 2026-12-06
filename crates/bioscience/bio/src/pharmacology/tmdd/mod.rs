//! Exact target-mediated disposition equations and their one-compartment PK limits.

pub mod repeated;
pub mod sensitivity;

use num_rational::BigRational;
use symrs::{Expr, ExprError};
use thiserror::Error;

use crate::ScalarDomain;

/// Rates for one-to-one binding, measured in the same concentration units for
/// drug and receptor. The nonnegative physical rates are independent constants.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TmddRates {
    pub linear_elimination: Expr,
    pub association: Expr,
    pub dissociation: Expr,
    pub receptor_synthesis: Expr,
    pub receptor_degradation: Expr,
    pub complex_internalization: Expr,
}

/// Leading-order binding closure for the slow drug and receptor balances.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BindingReduction {
    /// Association and dissociation equilibrate on a fast time scale: `K_D = k_off/k_on`.
    QuasiEquilibrium,
    /// Rapid-complex closure `dP/dt ≈ 0`: `K_SS = (k_off + k_int)/k_on`.
    QuasiSteadyState,
}

/// Algebraic reconstruction and reduced dynamics in total concentration coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReducedTmdd {
    /// Free drug, free receptor, and bound complex, in that order.
    pub concentrations: [Expr; 3],
    /// Derivatives of total drug and total receptor, in that order.
    pub total_rhs: [Expr; 2],
}

/// Free-drug and total-receptor coordinates for the same reduced dynamics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WagnerTmdd {
    pub complex: Expr,
    pub free_drug_rhs: Expr,
    pub total_receptor_rhs: Expr,
}

/// Constant target pool and negligible bound-drug inertia limit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MichaelisMentenLimit {
    pub affinity: Expr,
    pub maximum_elimination: Expr,
    pub free_drug_rhs: Expr,
    /// Bounds the relative error against the Wagner derivative with that pool
    /// held fixed: `|rhs_MM - rhs_W| <= bound * |rhs_W|` for `C >= 0`.
    pub relative_inertia_bound: Expr,
}

/// Failure to construct a reduced binding model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TmddError {
    #[error("{0} is outside the physical domain of the TMDD reduction")]
    Domain(&'static str),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl TmddRates {
    /// Full polynomial RHS for free drug `C`, free receptor `R`, and complex
    /// `P`. Input is already a concentration rate (amount rate divided by volume).
    #[must_use]
    pub fn rhs(&self, [c, r, p]: &[Expr; 3], input: &Expr) -> [Expr; 3] {
        let binding = &self.association * c * r - &self.dissociation * p;
        [
            input - &self.linear_elimination * c - &binding,
            &self.receptor_synthesis - &self.receptor_degradation * r - &binding,
            binding - &self.complex_internalization * p,
        ]
    }

    /// The physical algebraic root satisfies `(T-P)(S-P)=K P` and
    /// `0 <= P <= min(T,S)`, where `T=C+P`, `S=R+P` and `K>0`.
    /// This is exact within the selected closure, not the original fast transient.
    pub fn reduced_totals(
        &self,
        closure: BindingReduction,
        [drug, receptor]: &[Expr; 2],
        input: &Expr,
    ) -> Result<ReducedTmdd, TmddError> {
        let drug = physical(ScalarDomain::Nonnegative, drug, "total drug")?;
        let receptor = physical(ScalarDomain::Nonnegative, receptor, "total receptor")?;
        let rates = self.physical()?;
        let k = closure.affinity(&rates)?;
        let sum = &drug + &receptor;
        let discriminant = square(&drug - &receptor)? + 2 * &k * &sum + square(k.clone())?;
        let radical = Expr::pow_rational(discriminant, BigRational::new(1.into(), 2.into()))?;
        let p = (2 * &drug * &receptor) * Expr::pow(sum + k + radical, -1)?;
        let c = drug - &p;
        let r = receptor - &p;
        Ok(ReducedTmdd {
            total_rhs: rates.total_rhs(&c, &r, &p, input),
            concentrations: [c, r, p],
        })
    }

    /// Wagner coordinates retain the bound-drug inertia term and total-receptor
    /// derivative in `C'`, obtained by differentiating `T=C+S*C/(K+C)`.
    pub fn reduced_wagner(
        &self,
        closure: BindingReduction,
        free_drug: &Expr,
        total_receptor: &Expr,
        input: &Expr,
    ) -> Result<WagnerTmdd, TmddError> {
        let c = physical(ScalarDomain::Nonnegative, free_drug, "free drug")?;
        let s = physical(ScalarDomain::Nonnegative, total_receptor, "total receptor")?;
        let rates = self.physical()?;
        let k = closure.affinity(&rates)?;
        let inverse = Expr::pow(&k + &c, -1)?;
        let occupancy = &c * &inverse;
        let complex = &s * &occupancy;
        let [dt, ds] = rates.total_rhs(&c, &(&s - &complex), &complex, input);
        let inertia = 1 + s * k * square(inverse)?;
        Ok(WagnerTmdd {
            free_drug_rhs: (dt - occupancy * &ds) * Expr::pow(inertia, -1)?,
            total_receptor_rhs: ds,
            complex,
        })
    }

    /// Michaelis–Menten limit for a fixed total receptor concentration `S`;
    /// dropping bound-drug inertia is uniform as `S/K -> 0`. The pool is fixed
    /// exactly, for example, if `k_deg=k_int` and `S` starts at `k_syn/k_deg`.
    pub fn michaelis_menten_limit(
        &self,
        closure: BindingReduction,
        free_drug: &Expr,
        fixed_total_receptor: &Expr,
        input: &Expr,
    ) -> Result<MichaelisMentenLimit, TmddError> {
        let c = physical(ScalarDomain::Nonnegative, free_drug, "free drug")?;
        let s = physical(
            ScalarDomain::Nonnegative,
            fixed_total_receptor,
            "total receptor",
        )?;
        let rates = self.physical()?;
        let affinity = closure.affinity(&rates)?;
        let maximum_elimination = &rates.complex_internalization * &s;
        Ok(MichaelisMentenLimit {
            free_drug_rhs: input
                - rates.linear_elimination * &c
                - &maximum_elimination * &c * Expr::pow(&affinity + &c, -1)?,
            relative_inertia_bound: s * Expr::pow(affinity.clone(), -1)?,
            affinity,
            maximum_elimination,
        })
    }

    fn physical(&self) -> Result<Self, TmddError> {
        use ScalarDomain::{Nonnegative, Positive};
        Ok(Self {
            linear_elimination: physical(
                Nonnegative,
                &self.linear_elimination,
                "linear elimination",
            )?,
            association: physical(Positive, &self.association, "association")?,
            dissociation: physical(Nonnegative, &self.dissociation, "dissociation")?,
            receptor_synthesis: physical(
                Nonnegative,
                &self.receptor_synthesis,
                "receptor synthesis",
            )?,
            receptor_degradation: physical(
                Nonnegative,
                &self.receptor_degradation,
                "receptor degradation",
            )?,
            complex_internalization: physical(
                Nonnegative,
                &self.complex_internalization,
                "complex internalization",
            )?,
        })
    }

    fn total_rhs(&self, c: &Expr, r: &Expr, p: &Expr, input: &Expr) -> [Expr; 2] {
        let sink = &self.complex_internalization * p;
        [
            input - &self.linear_elimination * c - &sink,
            &self.receptor_synthesis - &self.receptor_degradation * r - sink,
        ]
    }
}

impl BindingReduction {
    fn affinity(self, rates: &TmddRates) -> Result<Expr, TmddError> {
        let loss = match self {
            Self::QuasiEquilibrium => rates.dissociation.clone(),
            Self::QuasiSteadyState => &rates.dissociation + &rates.complex_internalization,
        };
        Ok(
            physical(ScalarDomain::Positive, &loss, "reduced complex loss")?
                * Expr::pow(rates.association.clone(), -1)?,
        )
    }
}

fn physical(domain: ScalarDomain, value: &Expr, name: &'static str) -> Result<Expr, TmddError> {
    domain.restrict(value).ok_or(TmddError::Domain(name))
}

fn square(value: Expr) -> Result<Expr, ExprError> {
    Expr::pow(value, 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::RationalFunction;

    #[test]
    fn full_balances_cancel_reversible_binding_exactly() {
        let [c, r, p, u, kel, kon, koff, ksyn, kdeg, kint] = [
            "c", "r", "p", "u", "kel", "kon", "koff", "ksyn", "kdeg", "kint",
        ]
        .map(Expr::symbol);
        let rates = TmddRates {
            linear_elimination: kel.clone(),
            association: kon,
            dissociation: koff,
            receptor_synthesis: ksyn.clone(),
            receptor_degradation: kdeg.clone(),
            complex_internalization: kint.clone(),
        };
        let [dc, dr, dp] = rates.rhs(&[c.clone(), r.clone(), p.clone()], &u);
        for difference in [
            dc + &dp - u + kel * c + &kint * &p,
            dr + dp - ksyn + kdeg * r + kint * p,
        ] {
            assert!(
                RationalFunction::from_expr_algebraic(&difference)
                    .unwrap()
                    .is_zero()
            );
        }
    }

    #[test]
    fn qe_and_qss_use_their_own_physical_root_and_preserve_both_slow_balances() {
        let rates = rates();
        for (closure, total, free, expected) in [
            (BindingReduction::QuasiEquilibrium, 2, 1, [3, 0]),
            (BindingReduction::QuasiSteadyState, 3, 2, [-1, -3]),
        ] {
            let result = rates
                .reduced_totals(closure, &[int(total), int(total)], &int(10))
                .unwrap();
            assert_eq!(result.concentrations, [int(free), int(free), int(1)]);
            assert_eq!(result.total_rhs, expected.map(int));
            let [dc, dr, dp] = rates.rhs(&result.concentrations, &int(10));
            assert_eq!(result.total_rhs, [dc + &dp, dr + &dp]);
            if closure == BindingReduction::QuasiSteadyState {
                assert!(dp.is_zero());
            } else {
                assert_eq!(dp, int(-3));
            }
        }
        let no_receptor = rates
            .reduced_totals(
                BindingReduction::QuasiEquilibrium,
                &[int(2), int(0)],
                &int(0),
            )
            .unwrap();
        assert_eq!(no_receptor.concentrations, [int(2), int(0), int(0)]);
    }

    #[test]
    fn wagner_inertia_and_michaelis_menten_limit_agree_with_fixed_pool_balance() {
        let closure = BindingReduction::QuasiEquilibrium;
        let rates = rates();
        let wagner = rates
            .reduced_wagner(closure, &int(1), &int(2), &int(10))
            .unwrap();
        assert_eq!(wagner.complex, int(1));
        assert_eq!(wagner.total_receptor_rhs, int(0));
        assert_eq!(wagner.free_drug_rhs, int(2));
        let mm = rates
            .michaelis_menten_limit(closure, &int(1), &int(2), &int(10))
            .unwrap();
        assert_eq!(mm.maximum_elimination, int(6));
        assert_eq!(mm.affinity, int(1));
        assert_eq!(mm.free_drug_rhs, int(3));
        assert_eq!(mm.relative_inertia_bound, int(2));
    }

    #[test]
    fn wagner_chain_rule_includes_total_receptor_derivative() {
        let wagner = rates()
            .reduced_wagner(
                BindingReduction::QuasiEquilibrium,
                &int(1),
                &int(1),
                &int(10),
            )
            .unwrap();
        assert_eq!(wagner.complex, Expr::rational(1, 2).unwrap());
        assert_eq!(wagner.total_receptor_rhs, int(3));
        assert_eq!(wagner.free_drug_rhs, Expr::rational(12, 5).unwrap());
    }

    #[test]
    fn closures_reject_singular_or_unphysical_inputs() {
        let mut rates = rates();
        rates.dissociation = int(0);
        assert!(matches!(
            rates.reduced_totals(
                BindingReduction::QuasiEquilibrium,
                &[int(1), int(1)],
                &int(0)
            ),
            Err(TmddError::Domain("reduced complex loss"))
        ));
        assert!(
            rates
                .reduced_totals(
                    BindingReduction::QuasiSteadyState,
                    &[int(1), int(1)],
                    &int(0)
                )
                .is_ok()
        );
        assert!(matches!(
            rates.reduced_totals(
                BindingReduction::QuasiSteadyState,
                &[int(-1), int(1)],
                &int(0)
            ),
            Err(TmddError::Domain("total drug"))
        ));
    }

    fn rates() -> TmddRates {
        TmddRates {
            linear_elimination: int(4),
            association: int(1),
            dissociation: int(1),
            receptor_synthesis: int(6),
            receptor_degradation: int(3),
            complex_internalization: int(3),
        }
    }

    fn int(value: i32) -> Expr {
        Expr::integer(value)
    }
}
