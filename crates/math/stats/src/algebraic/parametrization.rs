//! Rational model images and generic identifiability.

use std::collections::{BTreeMap, BTreeSet};

use symrs::{
    GroebnerBasis, Polynomial, PolynomialIdeal, RationalFunction, SparseRationalFunctionMatrix,
    Symbol,
};

use super::polynomial::{
    LexBlocks, bounded_product, check_limit, rename, validate_symbols, variable,
};
use super::{AlgebraicStatisticsError, AlgebraicStatisticsLimits, Result};

/// A rational map from affine parameter space to observables.
///
/// The domain is the open set where the normalized denominators are nonzero.
/// All statements concern complex generic fibers, not real parameter chambers.
#[derive(Clone, Debug)]
pub struct RationalModel {
    parameters: Vec<Symbol>,
    observables: Vec<Symbol>,
    functions: Vec<RationalFunction>,
}

/// Generic local rank and global degree of the parameter-to-observable map.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenericIdentifiability {
    /// A positive-dimensional family of parameters yields generic data.
    PositiveDimensional {
        jacobian_rank: usize,
        fiber_dimension: usize,
    },
    /// The generic fiber consists of `degree` distinct complex parameter points.
    /// Exactly degree one means globally identifiable.
    Finite { jacobian_rank: usize, degree: usize },
}

impl RationalModel {
    /// Creates a rational model from named parameters and named functions thereof.
    pub fn new(
        parameters: Vec<Symbol>,
        observables: Vec<(Symbol, RationalFunction)>,
    ) -> Result<Self> {
        validate_symbols(&parameters)?;
        let (observables, functions): (Vec<_>, Vec<_>) = observables.into_iter().unzip();
        validate_symbols(&observables)?;
        for function in &functions {
            if function
                .numerator()
                .variables()
                .iter()
                .chain(function.denominator().variables())
                .any(|symbol| !parameters.contains(symbol))
            {
                return Err(AlgebraicStatisticsError::InvalidInput(
                    "a rational observable uses an undeclared parameter",
                ));
            }
        }
        Ok(Self {
            parameters,
            observables,
            functions,
        })
    }

    /// Returns the prime ideal of the Zariski closure of the observable image.
    pub fn implicit_ideal(&self, limits: AlgebraicStatisticsLimits) -> Result<PolynomialIdeal> {
        let (blocks, basis) = self.graph_basis(limits)?;
        let generators = basis.cloned_polynomials_where(|p| {
            p.variables()
                .iter()
                .all(|symbol| blocks.base.contains(symbol))
        });
        let renamed = generators
            .iter()
            .map(|p| rename(p, &blocks.base, &self.observables))
            .collect::<Result<Vec<_>>>()?;
        Ok(PolynomialIdeal::new_with_limits(
            renamed,
            self.observables.iter().cloned(),
            limits.ideal,
        )?)
    }

    /// Computes local Jacobian rank and, for finite fibers, the exact global degree.
    ///
    /// Rank is over the parameter function field. The global degree is the
    /// quotient length of the generic fiber over the function field of the image.
    pub fn identifiability(
        &self,
        limits: AlgebraicStatisticsLimits,
    ) -> Result<GenericIdentifiability> {
        let jacobian_rank = self.generic_jacobian_rank(limits)?;
        let fiber_dimension = self.parameters.len() - jacobian_rank;
        if fiber_dimension != 0 {
            return Ok(GenericIdentifiability::PositiveDimensional {
                jacobian_rank,
                fiber_dimension,
            });
        }
        let (blocks, basis) = self.graph_basis(limits)?;
        let degree = blocks
            .fiber_initial_ideal(&basis)
            .finite_length(limits.max_fiber_monomials)?
            .ok_or(AlgebraicStatisticsError::Invariant(
                "full Jacobian rank must give finite fibers",
            ))?;
        Ok(GenericIdentifiability::Finite {
            jacobian_rank,
            degree,
        })
    }

    /// Computes the exact generic Jacobian rank independently of graph elimination.
    pub fn generic_jacobian_rank(&self, limits: AlgebraicStatisticsLimits) -> Result<usize> {
        let matrix_limits = limits.ideal.sparse_matrix;
        let (rows, cols) = (self.functions.len(), self.parameters.len());
        check_limit(
            rows > matrix_limits.max_rows,
            "Jacobian rows",
            matrix_limits.max_rows,
        )?;
        check_limit(
            cols > matrix_limits.max_columns,
            "Jacobian columns",
            matrix_limits.max_columns,
        )?;
        let mut entries = Vec::new();
        let columns = self
            .parameters
            .iter()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect::<BTreeMap<_, _>>();
        for (row, function) in self.functions.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let (n, d) = (function.numerator(), function.denominator());
            let active = n
                .variables()
                .iter()
                .chain(d.variables())
                .collect::<BTreeSet<_>>();
            for parameter in active {
                symrs_core::check_cancelled()?;
                let col = columns[parameter];
                // Scaling the entire Jacobian row by d² preserves its generic rank.
                let left =
                    bounded_product(d, &n.partial_derivative(parameter), limits.ideal.groebner)?;
                let right =
                    bounded_product(n, &d.partial_derivative(parameter), limits.ideal.groebner)?;
                let scaled = left - right;
                if !scaled.is_zero() {
                    check_limit(
                        entries.len() >= matrix_limits.max_input_entries,
                        "Jacobian input entries",
                        matrix_limits.max_input_entries,
                    )?;
                    check_limit(
                        entries.len() >= matrix_limits.max_nonzeros,
                        "Jacobian nonzeros",
                        matrix_limits.max_nonzeros,
                    )?;
                    entries.push((row, col, RationalFunction::from_polynomial(scaled)));
                }
            }
        }
        let jacobian = SparseRationalFunctionMatrix::from_triplets_with_limits(
            rows,
            cols,
            entries,
            matrix_limits,
        )?;
        Ok(jacobian.rank_with_limits(matrix_limits)?)
    }

    fn graph_basis(&self, limits: AlgebraicStatisticsLimits) -> Result<(LexBlocks, GroebnerBasis)> {
        let groebner = limits.ideal.groebner;
        let has_denominator = self
            .functions
            .iter()
            .any(|f| !f.denominator().variables().is_empty());
        let auxiliary = usize::from(has_denominator);
        let variables = self
            .parameters
            .len()
            .saturating_add(self.observables.len())
            .saturating_add(auxiliary);
        check_limit(
            variables > groebner.max_variables,
            "rational graph variables",
            groebner.max_variables,
        )?;
        let count = self.functions.len().saturating_add(auxiliary);
        check_limit(
            count > groebner.max_generators,
            "rational graph generators",
            groebner.max_generators,
        )?;
        let blocks = LexBlocks::new(auxiliary, self.parameters.len(), self.observables.len());
        let mut equations = Vec::with_capacity(count);
        let mut localization = Polynomial::one();
        for (output, function) in blocks.base.iter().zip(&self.functions) {
            symrs_core::check_cancelled()?;
            let numerator = rename(function.numerator(), &self.parameters, &blocks.fiber)?;
            let denominator = rename(function.denominator(), &self.parameters, &blocks.fiber)?;
            equations
                .push(bounded_product(&variable(output)?, &denominator, groebner)? - numerator);
            if !denominator.variables().is_empty() {
                localization = bounded_product(&localization, &denominator, groebner)?;
            }
        }
        if let Some(inverse) = blocks.eliminated.first() {
            equations.push(
                bounded_product(&variable(inverse)?, &localization, groebner)? - Polynomial::one(),
            );
        }
        Ok((
            blocks,
            GroebnerBasis::compute_with_limits(equations, groebner)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::Expr;

    #[test]
    fn algebraic_statistics_rational_inverse_and_saturation() {
        let t = Symbol::new("t");
        let p = Symbol::new("p");
        let q = Symbol::new("q");
        let param = variable(&t).unwrap();
        let denominator = &param - Polynomial::one();
        let functions = vec![
            (
                p.clone(),
                RationalFunction::new(param.mul(&param).unwrap(), denominator.clone()).unwrap(),
            ),
            (
                q.clone(),
                RationalFunction::new(param, denominator).unwrap(),
            ),
        ];
        let map = RationalModel::new(vec![t], functions).unwrap();
        let limits = AlgebraicStatisticsLimits::default();
        let implicit = map.implicit_ideal(limits).unwrap();
        let p = variable(&p).unwrap();
        let q = variable(&q).unwrap();
        let expected = p.mul(&(&q - Polynomial::one())).unwrap() - q.mul(&q).unwrap();
        let expected = PolynomialIdeal::new([expected], implicit.variables().to_vec()).unwrap();
        assert!(implicit.equals(&expected).unwrap());
        assert_eq!(
            map.identifiability(limits).unwrap(),
            GenericIdentifiability::Finite {
                jacobian_rank: 1,
                degree: 1
            }
        );

        // Clearing denominators without saturation leaves a spurious entire
        // line of base points at x=y=0 (all observed values would be allowed).
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let a = Symbol::new("a");
        let b = Symbol::new("b");
        let x_poly = variable(&x).unwrap();
        let y_poly = variable(&y).unwrap();
        let ratio = RationalFunction::new(x_poly, y_poly).unwrap();
        let map = RationalModel::new(
            vec![x, y],
            vec![
                (a.clone(), ratio.clone()),
                (b.clone(), ratio.pow(2).unwrap()),
            ],
        )
        .unwrap();
        let implicit = map.implicit_ideal(limits).unwrap();
        let law = Expr::symbol(b) - Expr::pow(Expr::symbol(a), 2).unwrap();
        assert!(
            implicit
                .contains(&Polynomial::from_expr(&law).unwrap())
                .unwrap()
        );
        assert_eq!(
            map.identifiability(limits).unwrap(),
            GenericIdentifiability::PositiveDimensional {
                jacobian_rank: 1,
                fiber_dimension: 1
            }
        );
    }

    #[test]
    fn algebraic_statistics_latent_label_swap_generic_over_image() {
        let a = Symbol::new("a");
        let b = Symbol::new("b");
        let x = Expr::symbol(&a);
        let y = Expr::symbol(&b);
        let half = Expr::rational(1, 2).unwrap();
        let mean = RationalFunction::from_expr_algebraic(&((&x + &y) * &half)).unwrap();
        let pair = RationalFunction::from_expr_algebraic(&((&x * &x + &y * &y) * half)).unwrap();
        let repeated = mean.pow(2).unwrap();
        let map = RationalModel::new(
            vec![a, b],
            vec![
                (Symbol::new("mean"), mean),
                (Symbol::new("pair"), pair),
                (Symbol::new("mean_sq"), repeated),
            ],
        )
        .unwrap();
        let limits = AlgebraicStatisticsLimits::default();
        assert_eq!(
            map.identifiability(limits).unwrap(),
            GenericIdentifiability::Finite {
                jacobian_rank: 2,
                degree: 2
            }
        );
        assert!(matches!(
            map.identifiability(limits.with_max_fiber_monomials(1)),
            Err(AlgebraicStatisticsError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn algebraic_statistics_constant_model_has_single_empty_parameter_tuple() {
        let output = Symbol::new("p");
        let constant =
            RationalFunction::from_polynomial(Polynomial::from_expr(&Expr::integer(3)).unwrap());
        let map = RationalModel::new(vec![], vec![(output.clone(), constant)]).unwrap();
        let limits = AlgebraicStatisticsLimits::default();
        let implicit = map.implicit_ideal(limits).unwrap();
        let law = Polynomial::from_expr(&(Expr::from(output) - Expr::integer(3))).unwrap();
        assert!(implicit.contains(&law).unwrap());
        assert_eq!(
            map.identifiability(limits).unwrap(),
            GenericIdentifiability::Finite {
                jacobian_rank: 0,
                degree: 1
            }
        );
    }
}
