//! Oriented algebraic residues of the standard Baikov measure.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::{Expr, Symbol, check_cancelled};
use thiserror::Error;

use super::{EllipticError, PicardFuchsOperator};
use crate::baikov::{BaikovError, BaikovRepresentation};
use crate::flow::de_system::{contains_symbol, derivative_rational};
use crate::ibp::IntegralId;

/// The coefficient of the remaining differential form, with both Gram powers
/// kept separate to avoid combining unrelated complex branches.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BaikovResidue {
    remaining: Vec<Symbol>,
    weight: RationalFunction,
    gram: RationalFunction,
    exponent: BigRational,
    external: RationalFunction,
    external_exponent: BigRational,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ResidueError {
    #[error("expected one integral index per independent Baikov coordinate")]
    InvalidIndices,
    #[error("a nondegenerate external Gram determinant is required")]
    DegenerateExternalGram,
    #[error("the Gram power is not regular at this cut")]
    SingularCut,
    #[error("the cut still has {0} integration variables")]
    OpenCut(usize),
    #[error("expected a single residual variable and a simple pole at the supplied Gram root")]
    NotSimplePole,
    #[error("the zero residue has no logarithmic derivative")]
    ZeroResidue,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Baikov(#[from] BaikovError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    #[error(transparent)]
    Elliptic(#[from] EllipticError),
}

impl BaikovRepresentation {
    /// Take all positive-index residues in base-line order, including dots. A
    /// negative index inserts its numerator into the remaining form. The signed
    /// Jacobian is included, but not angular constants or contour factors of 2πi.
    pub fn residue(
        &self,
        integral: &IntegralId,
        dimension: &BigRational,
    ) -> Result<BaikovResidue, ResidueError> {
        check_cancelled()?;
        if integral.len() != self.coordinates().len() {
            return Err(ResidueError::InvalidIndices);
        }
        let cut = self.maximal_cut(integral.sector())?;
        if self.external_gram().is_zero() {
            return Err(ResidueError::DegenerateExternalGram);
        }
        let dimension_value = self
            .polynomial_exponent()
            .free_symbols_iter()
            .map(|symbol| (symbol.clone(), dimension.clone()))
            .collect::<HashMap<_, _>>();
        let power = |e: &Expr| RationalFunction::from_expr_algebraic(e)?.evaluate(&dimension_value);
        let mut residue = BaikovResidue {
            remaining: cut.remaining_coordinates().to_vec(),
            weight: self.inverse_jacobian().clone(),
            gram: cut.polynomial().clone(),
            exponent: power(self.polynomial_exponent())?,
            external: self.external_gram().clone(),
            external_exponent: power(self.external_gram_exponent())?,
        };
        if cut.is_scaleless() {
            residue.weight = RationalFunction::zero();
            return Ok(residue);
        }
        if residue.gram.is_zero()
            && (!residue.exponent.is_integer() || residue.exponent < BigRational::zero())
        {
            return Err(ResidueError::SingularCut);
        }
        let mut simple = HashMap::new();
        let mut dotted = Vec::new();
        for (z, &a) in self.coordinates().iter().zip(integral.powers()) {
            check_cancelled()?;
            match a {
                1 => {
                    simple.insert(z.clone(), RationalFunction::zero());
                }
                2.. => dotted.push((z, a - 1)),
                0 => {}
                _ => {
                    residue.weight = residue
                        .weight
                        .mul(&RationalFunction::variable(z.clone()).pow(a.unsigned_abs())?)?
                }
            }
        }
        if !dotted.is_empty() {
            let mut gram = self.polynomial().substitute(&simple)?;
            for (z, count) in dotted {
                let derivative = derivative_rational(&gram, z)?;
                for k in 1..=count {
                    check_cancelled()?;
                    // ∂(T B^b) = (B ∂T + b T ∂B) B^(b−1); divide by k! incrementally.
                    let dt = derivative_rational(&residue.weight, z)?;
                    let divisor =
                        RationalFunction::from_rational(BigRational::from_integer(k.into()));
                    if residue.exponent.is_zero() {
                        residue.weight = dt.div(&divisor)?;
                    } else {
                        let b = RationalFunction::from_rational(residue.exponent.clone());
                        residue.weight = gram
                            .mul(&dt)?
                            .add(&derivative.mul(&b)?.mul(&residue.weight)?)?
                            .div(&divisor)?;
                        residue.exponent -= BigRational::one();
                    }
                    if residue.weight.is_zero() {
                        return Ok(residue);
                    }
                }
                let zero = HashMap::from([(z.clone(), RationalFunction::zero())]);
                gram = gram.substitute(&zero)?;
                residue.weight = residue.weight.substitute(&zero)?;
            }
        }
        if residue.gram.is_zero() && !residue.exponent.is_zero() {
            residue.weight = RationalFunction::zero();
        }
        Ok(residue)
    }
}

impl BaikovResidue {
    pub fn remaining_coordinates(&self) -> &[Symbol] {
        &self.remaining
    }

    /// Take a final simple Gram pole, e.g. a two-loop vacuum with one ISP.
    pub fn at_gram_root(&self, root: &RationalFunction) -> Result<Self, ResidueError> {
        check_cancelled()?;
        let [z] = self.remaining.as_slice() else {
            return Err(ResidueError::NotSimplePole);
        };
        if self.exponent != -BigRational::one() || contains_symbol(root, z) {
            return Err(ResidueError::NotSimplePole);
        }
        let values = HashMap::from([(z.clone(), root.clone())]);
        let jacobian = derivative_rational(&self.gram, z)?.substitute(&values)?;
        if jacobian.is_zero() || !self.gram.substitute(&values)?.is_zero() {
            return Err(ResidueError::NotSimplePole);
        }
        Ok(Self {
            remaining: Vec::new(),
            weight: self.weight.substitute(&values)?.div(&jacobian)?,
            gram: RationalFunction::one(),
            exponent: BigRational::zero(),
            external: self.external.clone(),
            external_exponent: self.external_exponent.clone(),
        })
    }

    /// Return the oriented algebraic leading singularity only for a closed cut.
    pub fn leading_singularity(&self) -> Result<Expr, ResidueError> {
        self.require_closed()?;
        if self.weight.is_zero() {
            return Ok(Expr::integer(0));
        }
        let mut factors = vec![self.weight.to_expr()?];
        for (base, exponent) in self.gram_powers() {
            if !exponent.is_zero() {
                factors.push(Expr::pow_rational(base.to_expr()?, exponent.clone())?);
            }
        }
        Ok(Expr::mul(factors))
    }

    /// Monic first-order equation of the closed residue on a nonsingular branch.
    pub fn picard_fuchs(&self, variable: Symbol) -> Result<PicardFuchsOperator, ResidueError> {
        self.require_closed()?;
        if self.weight.is_zero() {
            return Err(ResidueError::ZeroResidue);
        }
        let mut derivative = derivative_rational(&self.weight, &variable)?.div(&self.weight)?;
        for (base, exponent) in self.gram_powers() {
            if !exponent.is_zero() {
                let power = RationalFunction::from_rational(exponent.clone());
                derivative = derivative.add(
                    &power
                        .mul(&derivative_rational(base, &variable)?)?
                        .div(base)?,
                )?;
            }
        }
        Ok(PicardFuchsOperator::new(
            variable,
            [derivative.neg(), RationalFunction::one()],
        )?)
    }

    fn gram_powers(&self) -> [(&RationalFunction, &BigRational); 2] {
        [
            (&self.gram, &self.exponent),
            (&self.external, &self.external_exponent),
        ]
    }

    fn require_closed(&self) -> Result<(), ResidueError> {
        check_cancelled()?;
        if !self.remaining.is_empty() {
            return Err(ResidueError::OpenCut(self.remaining.len()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::{IntegralFamily, Propagator, ScalarProduct};

    fn n(value: i64) -> BigRational {
        BigRational::from_integer(value.into())
    }
    fn c(value: i64) -> RationalFunction {
        RationalFunction::from_rational(n(value))
    }

    #[test]
    fn bubble_and_box_cuts_give_their_exact_logarithmic_derivative() -> Result<(), ResidueError> {
        let s = Symbol::new("s");
        let x = RationalFunction::variable(s.clone());
        let t = RationalFunction::variable(Symbol::new("t"));
        let bubble = IntegralFamily::equal_mass_bubble(c(2), x.clone()).unwrap();
        let residue = BaikovRepresentation::from_family(&bubble)?
            .residue(&IntegralId::new(vec![1, 1]), &n(2))?;
        let op = residue.picard_fuchs(s.clone())?;
        let expected = x.sub(&c(4))?.div(&x.mul(&x.sub(&c(8))?)?)?;
        assert_eq!(op.coefficients()[0], expected);
        let family = IntegralFamily::massless_box(x.clone(), t).unwrap();
        let cut = BaikovRepresentation::from_family(&family)?
            .residue(&IntegralId::new(vec![1; 4]), &n(4))?;
        assert_eq!(cut.picard_fuchs(s)?.coefficients()[0], x.reciprocal()?);
        Ok(())
    }

    #[test]
    fn mixed_dots_extract_the_cross_term_and_keep_jacobian_orientation() -> Result<(), ResidueError>
    {
        let family = IntegralFamily::equal_mass_bubble(c(2), c(1)).unwrap();
        // d=5 gives B¹ G⁻³ᐟ² and [z1 z2] B = +1/2 with J=1/2.
        let cut = BaikovRepresentation::from_family(&family)?
            .residue(&IntegralId::new(vec![2, 2]), &n(5))?;
        assert_eq!(
            RationalFunction::from_expr_algebraic(&cut.leading_singularity()?)?,
            c(4).reciprocal()?
        );
        let zero = BaikovRepresentation::from_family(&family)?
            .residue(&IntegralId::new(vec![4, 1]), &n(5))?;
        assert_eq!(zero.leading_singularity()?, Expr::integer(0));
        assert!(matches!(
            zero.picard_fuchs(Symbol::new("s")),
            Err(ResidueError::ZeroResidue)
        ));
        Ok(())
    }

    #[test]
    fn vacuum_isp_requires_a_simple_gram_pole_and_preserves_numerators() -> Result<(), ResidueError>
    {
        let family = IntegralFamily::builder(2, vec![])
            .base_propagator(Propagator::new(vec![c(1), c(0)], vec![], c(1)))
            .base_propagator(Propagator::new(vec![c(0), c(1)], vec![], c(4)))
            .base_scalar_product(ScalarProduct::loop_loop(0, 1))
            .build()
            .unwrap();
        // B = 4 - z3², J = -1 from swapping the last two products.
        let cut = BaikovRepresentation::from_family(&family)?
            .residue(&IntegralId::new(vec![1, 1, 0]), &n(1))?;
        assert!(matches!(
            cut.leading_singularity(),
            Err(ResidueError::OpenCut(1))
        ));
        assert!(matches!(
            cut.at_gram_root(&c(3)),
            Err(ResidueError::NotSimplePole)
        ));
        for root in [-2, 2] {
            let closed = cut.at_gram_root(&c(root))?;
            assert_eq!(
                RationalFunction::from_expr_algebraic(&closed.leading_singularity()?)?,
                c(2 * root).reciprocal()?
            );
        }
        let numerator = BaikovRepresentation::from_family(&family)?
            .residue(&IntegralId::new(vec![1, 1, -1]), &n(1))?;
        assert_eq!(
            RationalFunction::from_expr_algebraic(
                &numerator.at_gram_root(&c(-2))?.leading_singularity()?
            )?,
            c(2).reciprocal()?
        );
        Ok(())
    }

    #[test]
    fn dotted_tadpole_scales_and_singular_cuts_are_not_evaluated() -> Result<(), ResidueError> {
        let family = IntegralFamily::massive_tadpole(c(1)).unwrap();
        for a in [4, 32, 256] {
            let cut = BaikovRepresentation::from_family(&family)?
                .residue(&IntegralId::new(vec![a]), &n(0))?;
            assert_eq!(cut.leading_singularity()?, Expr::integer(-1));
        }
        let id = IntegralId::new(vec![1, 1]);
        assert!(matches!(
            BaikovRepresentation::from_family(&family)?.residue(&id, &n(2)),
            Err(ResidueError::InvalidIndices)
        ));
        let threshold = IntegralFamily::equal_mass_bubble(c(1), c(4)).unwrap();
        assert!(matches!(
            BaikovRepresentation::from_family(&threshold)?.residue(&id, &n(2)),
            Err(ResidueError::SingularCut)
        ));
        let repr = BaikovRepresentation::from_family(&threshold)?;
        let result =
            symrs_core::with_timeout(std::time::Duration::ZERO, || repr.residue(&id, &n(2)));
        assert!(matches!(result, Err(ResidueError::Cancelled(e)) if e.is_timeout()));
        Ok(())
    }
}
