use super::fourier::{FourierError, GroupModel};
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::{Expr, int};
use symrs_algebra::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, MonomialOrder, Polynomial, PolynomialError,
};
use thiserror::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuartetSplit {
    AbCd,
    AcBd,
    AdBc,
}

#[derive(Debug, Error)]
pub enum InvariantError {
    #[error(transparent)]
    Fourier(#[from] FourierError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
}

/// Identify the binary split from the six **exact pair correlations**, ordered
/// AB, AC, AD, BC, BD, CD. Under a positive-fidelity CFN tree the two crossing
/// products are equal and smaller than the within-cherry product. A star,
/// invalid correlation or inconsistent four-point pattern yields `None`. The
/// test identifies topology on the model, not membership in its entire image.
pub fn identifiable_cfn_split(pairs: &[BigRational; 6]) -> Option<QuartetSplit> {
    if pairs
        .iter()
        .any(|r| !r.is_positive() || r > &BigRational::one())
    {
        return None;
    }
    let [ab, ac, ad, bc, bd, cd] = pairs;
    let products = [ab * cd, ac * bd, ad * bc];
    [QuartetSplit::AbCd, QuartetSplit::AcBd, QuartetSplit::AdBc]
        .into_iter()
        .enumerate()
        .find_map(|(i, split)| {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            (products[i] > products[j] && products[j] == products[k]).then_some(split)
        })
}

impl QuartetSplit {
    /// Normalized uniform-root Fourier parameterization: q_0000=1 and
    /// non-flows vanish. Parameter e4 is on the interior edge (e0..e3 pendant).
    pub fn monomial(self, model: GroupModel, index: [u8; 4]) -> Result<Expr, FourierError> {
        if index.iter().any(|&k| k >= model.states()) {
            return Err(FourierError::InvalidCharacter);
        }
        if index.iter().fold(0, |acc, k| acc ^ k) != 0 {
            return Ok(int(0));
        }
        let partner = match self {
            Self::AbCd => 1,
            Self::AcBd => 2,
            Self::AdBc => 3,
        };
        Ok(Expr::mul(
            index
                .into_iter()
                .enumerate()
                .map(|(i, k)| model.edge_factor(i, k))
                .chain([model.edge_factor(4, index[0] ^ index[partner])]),
        ))
    }

    /// Reduced lex basis for the ideal of a chosen panel of Fourier coordinates.
    /// Computes <q - phi(q)> intersect Q[q] by eliminating all edge parameters.
    /// Names use `q0123` notation. Large panels can exceed the supplied GB budget.
    pub fn invariants(
        self,
        model: GroupModel,
        indices: &[[u8; 4]],
        limits: GroebnerLimits,
    ) -> Result<Vec<Polynomial>, InvariantError> {
        let graph = indices
            .iter()
            .map(|&index| {
                let [a, b, c, d] = index;
                let q = Expr::symbol(format!("q{a}{b}{c}{d}"));
                Ok(Polynomial::from_expr(&(q - self.monomial(model, index)?))?)
            })
            .collect::<Result<Vec<_>, InvariantError>>()?;
        let gb = GroebnerBasis::compute_with_order(graph, MonomialOrder::Lex, limits)?;
        // The algebra engine orders variable names, so all e* precede all q*.
        Ok(
            gb.cloned_polynomials_where(|p| {
                p.variables().iter().all(|v| v.name().starts_with('q'))
            }),
        )
    }
}
