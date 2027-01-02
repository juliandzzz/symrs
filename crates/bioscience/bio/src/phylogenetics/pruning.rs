use std::array::from_fn;
use symrs::Expr;

/// A small rooted tree with row-oriented edge kernels. A leaf holds likelihoods
/// of its observation conditional on each state, permitting missing or ambiguous
/// observations. Unobserved leaves have all ones.
#[derive(Clone, Debug)]
pub enum LikelihoodTree<const N: usize> {
    Leaf([Expr; N]),
    Branch(Vec<([[Expr; N]; N], Self)>),
}

impl<const N: usize> LikelihoodTree<N> {
    /// Felsenstein sum-product recursion, O(edges * N²) arithmetic operations.
    pub fn site_likelihood(&self, root_distribution: &[Expr; N]) -> Expr {
        Expr::add(
            root_distribution
                .iter()
                .zip(self.conditional())
                .map(|(prior, likelihood)| prior * likelihood),
        )
    }

    fn conditional(&self) -> [Expr; N] {
        match self {
            Self::Leaf(observation) => observation.clone(),
            Self::Branch(children) => {
                let messages: Vec<[Expr; N]> = children
                    .iter()
                    .map(|(kernel, child)| {
                        let below = child.conditional();
                        from_fn(|i| Expr::add(kernel[i].iter().zip(&below).map(|(p, l)| p * l)))
                    })
                    .collect();
                from_fn(|i| Expr::mul(messages.iter().map(|m| m[i].clone())))
            }
        }
    }
}
