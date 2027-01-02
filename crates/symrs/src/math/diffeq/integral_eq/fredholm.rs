use num_rational::BigRational;
use num_traits::Zero;

use crate::math::{SymbolicMatrixError, SymbolicMatrixLimits};
use crate::{Expr, Symbol, SymbolicExprMatrix};

use super::{
    IntegralEquationError, NeumannLimits, Result, distinct, independent, integral,
    replace_coordinate,
};

/// A separable kernel `K(x,t) = Σ a_j(x) b_j(t)` on a fixed rational interval.
///
/// The exact moment matrix has entries `M[i,j] = ∫ b_i(t) a_j(t) dt`.
/// Solving and spectral analysis use the exact symbolic matrix backbone;
/// for symbolic scalar parameters, results are valid on their recorded guards.
#[derive(Clone, Debug)]
pub struct FredholmKernel {
    x: Symbol,
    t: Symbol,
    bounds: (BigRational, BigRational),
    factors: Vec<(Expr, Expr)>,
    gram: SymbolicExprMatrix,
}

/// Exact solution data for `u = f + λ K u`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FredholmSolution {
    /// The unique solution, possibly on a parameter domain recorded in its guards.
    Unique(Expr),
    /// A characteristic-value branch: no solution if any compatibility pairing
    /// is nonzero; otherwise the particular solution plus any linear combination
    /// of the homogeneous basis. Guards apply to all these statements.
    Singular {
        particular: Expr,
        homogeneous_basis: Vec<Expr>,
        compatibility: Vec<Expr>,
    },
}

impl FredholmKernel {
    /// Computes the moment matrix for an increasing interval. Each pair is
    /// ordered `(a_j(x), b_j(t))`; additional scalar parameters are allowed.
    ///
    /// # Errors
    /// Returns an error for invalid coordinates, interval, or rank, or if
    /// a matrix moment cannot be integrated exactly within the certified domain.
    pub fn new(
        x: Symbol,
        t: Symbol,
        bounds: (BigRational, BigRational),
        factors: Vec<(Expr, Expr)>,
    ) -> Result<Self> {
        distinct(&x, &t)?;
        if bounds.0 >= bounds.1 {
            return Err(IntegralEquationError::InvalidInterval);
        }
        let limits = SymbolicMatrixLimits::default();
        let maximum = (limits.max_columns / 2)
            .min(limits.max_rows)
            .min((limits.max_input_entries / 2).isqrt());
        if factors.len() > maximum {
            return Err(IntegralEquationError::FredholmRankLimit { maximum });
        }
        for (outer, inner) in &factors {
            independent(outer, &t, "outer kernel factor")?;
            independent(inner, &x, "inner kernel factor")?;
        }
        let outer_at_t = factors
            .iter()
            .map(|(outer, _)| replace_coordinate(outer, &x, Expr::symbol(t.name())))
            .collect::<Result<Vec<_>>>()?;
        let rows = factors
            .iter()
            .map(|(_, inner)| {
                outer_at_t
                    .iter()
                    .map(|outer| integral(&(inner * outer), &t, &bounds))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let gram = SymbolicExprMatrix::from_rows(rows)?;
        Ok(Self {
            x,
            t,
            bounds,
            factors,
            gram,
        })
    }

    /// The moment matrix in the order of the supplied kernel factors.
    pub fn moment_matrix(&self) -> &SymbolicExprMatrix {
        &self.gram
    }

    /// Solves `u = f + λ K u` using `I - λ M`. At a singular matrix, the
    /// zero tests on the returned pairings are the Fredholm alternative.
    ///
    /// # Errors
    /// Returns an error for conflicting coordinates, uncertified moments, or
    /// an unsupported exact matrix operation.
    pub fn solve(&self, forcing: &Expr, coupling: &Expr) -> Result<FredholmSolution> {
        independent(forcing, &self.t, "forcing")?;
        self.check_coupling(coupling)?;
        let moments = self.forcing_moments(forcing)?;
        let system = self.coupled_matrix(&-coupling, true)?;
        let identity = SymbolicExprMatrix::identity(self.factors.len())?;
        match system.solve(&identity) {
            Ok(inverse) => Ok(FredholmSolution::Unique(
                self.reconstruct(forcing, coupling, &inverse, &moments),
            )),
            Err(SymbolicMatrixError::Inconsistent | SymbolicMatrixError::Underdetermined) => {
                self.singular_solution(&system, forcing, coupling, &moments)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Returns `det(I - λ M)`, whose zeros are precisely the characteristic values.
    /// The moment entries must be supported by the polynomial determinant backend.
    ///
    /// # Errors
    /// Returns an error for a coordinate/parameter conflict or unsupported determinant.
    pub fn characteristic_polynomial(&self, coupling: &Symbol) -> Result<Expr> {
        let variable = Expr::symbol(coupling.name());
        self.check_coupling(&variable)?;
        for (_, _, entry) in self.gram.iter_stored() {
            independent(entry, coupling, "moment entry")?;
        }
        for condition in self.gram.domain_conditions() {
            independent(
                &Expr::integer(0).with_domain_condition(condition.clone()),
                coupling,
                "moment domain",
            )?;
        }
        Ok(self.coupled_matrix(&-&variable, true)?.determinant()?)
    }

    /// Returns the reciprocal nonzero eigenvalues of `M`, with algebraic
    /// multiplicities. A parameterized value is guarded where the reciprocated
    /// eigenvalue is nonzero.
    ///
    /// # Errors
    /// Returns an error if `spectral` occurs in the data or if the eigenvalues
    /// cannot be represented by the matrix backbone.
    pub fn characteristic_values(&self, spectral: &Symbol) -> Result<Vec<(Expr, usize)>> {
        distinct(spectral, &self.x)?;
        distinct(spectral, &self.t)?;
        self.gram
            .eigenvalues(spectral)?
            .into_iter()
            .filter(|(root, _)| !root.as_rational().is_some_and(Zero::is_zero))
            .map(|(root, multiplicity)| Ok((Expr::integer(1).div(&root)?, multiplicity)))
            .collect()
    }

    /// Exact `R = K + λ K R`, so `u = f + λ R f` wherever the inverse exists.
    ///
    /// # Errors
    /// Returns an error at a characteristic value or when exact matrix arithmetic fails.
    pub fn resolvent(&self, coupling: &Expr) -> Result<Expr> {
        self.check_coupling(coupling)?;
        let system = self.coupled_matrix(&-coupling, true)?;
        let inverse = match system.solve(&SymbolicExprMatrix::identity(self.factors.len())?) {
            Err(SymbolicMatrixError::Inconsistent | SymbolicMatrixError::Underdetermined) => {
                return Err(IntegralEquationError::SingularFredholm);
            }
            outcome => outcome?,
        };
        Ok(self
            .lift_kernel(&inverse)
            .with_conditions(coupling.domain_conditions().iter().cloned()))
    }

    /// Returns `Σ_{m=1}^terms λ^(m-1) K^m`; no convergence is asserted.
    ///
    /// # Errors
    /// Returns an error if the requested bound, coupling, or matrix arithmetic is unsupported.
    pub fn neumann_resolvent(
        &self,
        coupling: &Expr,
        terms: usize,
        limits: NeumannLimits,
    ) -> Result<Expr> {
        limits.check(terms)?;
        self.check_coupling(coupling)?;
        Ok(self
            .lift_kernel(&self.neumann_coefficients(coupling, terms)?)
            .with_conditions(coupling.domain_conditions().iter().cloned()))
    }

    /// Returns `f + Σ_{m=1}^terms λ^m K^m f`; no convergence is asserted.
    ///
    /// # Errors
    /// Returns an error for conflicting coordinates, uncertified moments, or work limits.
    pub fn solve_neumann(
        &self,
        forcing: &Expr,
        coupling: &Expr,
        terms: usize,
        limits: NeumannLimits,
    ) -> Result<Expr> {
        limits.check(terms)?;
        independent(forcing, &self.t, "forcing")?;
        self.check_coupling(coupling)?;
        if terms == 0 {
            return Ok(forcing.clone());
        }
        let moments = self.forcing_moments(forcing)?;
        let coefficients = self.neumann_coefficients(coupling, terms)?;
        Ok(self.reconstruct(forcing, coupling, &coefficients, &moments))
    }

    fn forcing_moments(&self, forcing: &Expr) -> Result<Vec<Expr>> {
        let forcing = replace_coordinate(forcing, &self.x, Expr::symbol(self.t.name()))?;
        self.factors
            .iter()
            .map(|(_, inner)| integral(&(inner * &forcing), &self.t, &self.bounds))
            .collect()
    }

    fn check_coupling(&self, coupling: &Expr) -> Result<()> {
        independent(coupling, &self.x, "coupling")?;
        independent(coupling, &self.t, "coupling")
    }

    fn coupled_matrix(&self, scale: &Expr, add_identity: bool) -> Result<SymbolicExprMatrix> {
        let n = self.factors.len();
        let rows = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let entry = scale * &self.gram[(i, j)];
                        let entry = if add_identity && i == j {
                            &Expr::integer(1) + &entry
                        } else {
                            entry
                        };
                        if i == 0 && j == 0 {
                            entry.with_conditions(self.gram.domain_conditions().iter().cloned())
                        } else {
                            entry
                        }
                    })
                    .collect()
            })
            .collect();
        Ok(SymbolicExprMatrix::from_rows(rows)?)
    }

    fn reconstruct(
        &self,
        forcing: &Expr,
        coupling: &Expr,
        coefficients: &SymbolicExprMatrix,
        moments: &[Expr],
    ) -> Expr {
        let c = (0..self.factors.len()).map(|i| row_dot(coefficients, i, 0, moments));
        (forcing + &(coupling * &self.lift_outer(c)))
            .with_conditions(coefficients.domain_conditions().iter().cloned())
    }

    fn singular_solution(
        &self,
        system: &SymbolicExprMatrix,
        forcing: &Expr,
        coupling: &Expr,
        moments: &[Expr],
    ) -> Result<FredholmSolution> {
        let n = self.factors.len();
        let augmented = SymbolicExprMatrix::from_rows(
            (0..n)
                .map(|row| {
                    (0..n)
                        .map(|column| system[(row, column)].clone())
                        .chain((0..n).map(|column| Expr::integer(i32::from(row == column))))
                        .collect()
                })
                .collect(),
        )?;
        // The right block records the row operations on M; its last rows are left-null vectors.
        let reduction = augmented.rref()?;
        let reduced = reduction.matrix();
        let rank = reduction
            .pivot_columns()
            .partition_point(|&column| column < n);
        let pivots = &reduction.pivot_columns()[..rank];
        let guarded = |expr: Expr| {
            expr.with_conditions(
                system
                    .domain_conditions()
                    .iter()
                    .chain(reduction.domain_conditions())
                    .cloned(),
            )
        };
        let transformed_rhs = |row| row_dot(reduced, row, n, moments);
        let candidate = self.lift_outer((0..n).map(|column| {
            pivots
                .binary_search(&column)
                .map_or_else(|_| Expr::integer(0), transformed_rhs)
        }));
        let particular = guarded(forcing + &(coupling * &candidate));
        let compatibility = (rank..n).map(|row| guarded(transformed_rhs(row))).collect();
        let homogeneous_basis = (0..n)
            .filter(|column| pivots.binary_search(column).is_err())
            .map(|free| {
                let c = (0..n).map(|column| match pivots.binary_search(&column) {
                    Ok(row) => -&reduced[(row, free)],
                    Err(_) => Expr::integer(i32::from(column == free)),
                });
                guarded(coupling * &self.lift_outer(c))
            })
            .collect();
        Ok(FredholmSolution::Singular {
            particular,
            homogeneous_basis,
            compatibility,
        })
    }

    fn neumann_coefficients(&self, coupling: &Expr, terms: usize) -> Result<SymbolicExprMatrix> {
        let n = self.factors.len();
        if terms == 0 {
            return Ok(SymbolicExprMatrix::zeros(n, n)?);
        }
        let identity = SymbolicExprMatrix::identity(n)?;
        let mut sum = identity.clone();
        if terms > 1 {
            let weighted = self.coupled_matrix(coupling, false)?;
            for _ in 1..terms {
                sum = identity.add(&weighted.mul(&sum)?)?;
            }
        }
        Ok(sum)
    }

    fn lift_kernel(&self, coefficients: &SymbolicExprMatrix) -> Expr {
        let value = self.lift_outer((0..self.factors.len()).map(|i| {
            Expr::add(
                self.factors
                    .iter()
                    .enumerate()
                    .map(|(j, (_, inner))| &coefficients[(i, j)] * inner),
            )
        }));
        value.with_conditions(coefficients.domain_conditions().iter().cloned())
    }

    fn lift_outer(&self, coefficients: impl Iterator<Item = Expr>) -> Expr {
        Expr::add(
            self.factors
                .iter()
                .zip(coefficients)
                .map(|((outer, _), coefficient)| outer * &coefficient),
        )
    }
}

fn row_dot(matrix: &SymbolicExprMatrix, row: usize, start: usize, values: &[Expr]) -> Expr {
    Expr::add(
        values
            .iter()
            .enumerate()
            .map(|(j, value)| &matrix[(row, start + j)] * value),
    )
}
