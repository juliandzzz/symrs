//! Exact modular data from the primitive blocks of the Ocneanu tube algebra.

mod spectrum;

use num_traits::ToPrimitive;
use symrs::{Expr, ln};

use super::tube::{RegularTrace, TubeAlgebra, TubeBasisElement};
use crate::topological_order::error::{Result, TopologicalOrderError};
use crate::topological_order::fusion::{expr_conj, expr_simplify, expr_zero_status};

/// A simple object in the Drinfeld center of the input fusion category.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmergentAnyon {
    /// Index in the center, with the vacuum at index zero.
    pub index: usize,
    /// Deterministic label in this center presentation.
    pub label: String,
    /// The dimension of the underlying fusion-category object.
    pub quantum_dimension: Expr,
    /// The eigenvalue of positive annular rotation.
    pub topological_spin: Expr,
    /// Input-category simple labels and their multiplicities under forgetting.
    pub flux_support: Vec<(usize, usize)>,
    /// Dense coordinates in the tube algebra basis.
    pub central_idempotent: Vec<Expr>,
}

/// The simple objects and modular data extracted from an exact tube algebra.
#[derive(Clone, Debug)]
pub struct DrinfeldCenter {
    tube: TubeAlgebra,
    anyons: Vec<EmergentAnyon>,
    total_dimension: Expr,
    s: Vec<Vec<Expr>>,
    t: Vec<Expr>,
    fusion: Vec<Vec<Vec<usize>>>,
}

impl TubeAlgebra {
    /// Extracts the center and certifies its idempotents, modular relations and
    /// integral fusion coefficients. The returned data start with the vacuum.
    ///
    /// # Errors
    /// Returns an error if exact arithmetic, primitive splitting or a
    /// verification step cannot be certified within the supported bounds.
    pub fn drinfeld_center(&self) -> Result<DrinfeldCenter> {
        DrinfeldCenter::extract(self)
    }
}

impl DrinfeldCenter {
    fn extract(tube: &TubeAlgebra) -> Result<Self> {
        let trace = tube.regular_trace();
        let center_basis = tube.center_basis()?;
        let idempotents = spectrum::primitive_blocks(tube, &trace, &center_basis)?;
        let dims = tube.quantum_dimensions()?;
        let boundaries: Vec<_> = (0..dims.len()).map(|a| tube.boundary_index(a)).collect();
        let total_dimension = sum(dims.iter().map(|d| d * d));
        let rotation = tube.dehn_twist_element();
        let mut blocks = idempotents
            .into_iter()
            .map(|p| CharacterBlock::new(&trace, &dims, &boundaries, &rotation, p))
            .collect::<Result<Vec<_>>>()?;
        put_vacuum_first(tube, &dims, &mut blocks)?;
        let s = hopf_pairing(tube, &dims, &total_dimension, &blocks);
        let anyons: Vec<_> = blocks
            .into_iter()
            .enumerate()
            .map(|(index, block)| block.into_anyon(index))
            .collect();
        let t = anyons.iter().map(|a| a.topological_spin.clone()).collect();
        let fusion = verlinde(&s, tube.dim())?;
        let result = Self {
            tube: tube.clone(),
            anyons,
            total_dimension,
            s,
            t,
            fusion,
        };
        if !result.verify_idempotents()? {
            return Err(algebra_error("tube idempotent verification failed"));
        }
        if !result.verify_modular_relations()? {
            return Err(algebra_error("center modular relations failed"));
        }
        Ok(result)
    }

    /// Simple center objects in the same order as the modular and fusion data.
    #[must_use]
    pub fn anyons(&self) -> &[EmergentAnyon] {
        &self.anyons
    }

    /// Number of simple center objects.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.anyons.len()
    }

    /// Total quantum dimension of the center, equal to `sum_a d_a²` of the input.
    #[must_use]
    pub fn total_quantum_dimension(&self) -> Expr {
        self.total_dimension.clone()
    }

    /// The topological entanglement entropy `ln D` of the center.
    #[must_use]
    pub fn topological_entanglement_entropy(&self) -> Expr {
        ln(self.total_dimension.clone())
    }

    /// The normalized conjugate Hopf pairing, in vacuum-first order.
    #[must_use]
    pub fn s_matrix(&self) -> &[Vec<Expr>] {
        &self.s
    }

    /// The topological twists, in vacuum-first order.
    #[must_use]
    pub fn t_diagonal(&self) -> &[Expr] {
        &self.t
    }

    /// Verlinde multiplicities indexed as `fusion[a][b][c] = N_ab^c`.
    #[must_use]
    pub fn fusion_rules(&self) -> Vec<Vec<Vec<usize>>> {
        self.fusion.clone()
    }

    /// Checks nonzero centrality, pairwise orthogonal idempotency and completeness.
    ///
    /// # Errors
    /// Returns an error if an exact scalar comparison cannot be decided.
    pub fn verify_idempotents(&self) -> Result<bool> {
        let mut total = vec![zero(); self.tube.dim()];
        let mut basis_vector = vec![zero(); self.tube.dim()];
        for (i, anyon) in self.anyons.iter().enumerate() {
            let p = &anyon.central_idempotent;
            if vector_eq(p, &basis_vector)? {
                return Ok(false);
            }
            for j in 0..self.tube.dim() {
                basis_vector[j] = Expr::integer(1);
                let left = self.tube.multiply_vectors(p, &basis_vector)?;
                let right = self.tube.multiply_vectors(&basis_vector, p)?;
                basis_vector[j] = zero();
                if !vector_eq(&left, &right)? {
                    return Ok(false);
                }
            }
            for (j, other) in self.anyons[..=i].iter().enumerate() {
                let product = self.tube.multiply_vectors(p, &other.central_idempotent)?;
                let expected = if i == j { p } else { &basis_vector };
                if !vector_eq(&product, expected)? {
                    return Ok(false);
                }
            }
            for (value, coefficient) in total.iter_mut().zip(p) {
                *value = &*value + coefficient;
            }
        }
        vector_eq(&total, &self.tube.identity())
    }

    /// Checks symmetry and unitarity, the dimension identities, and
    /// `S² = (ST)³ = C`, with `C` obtained from the vacuum fusion coefficients.
    ///
    /// # Errors
    /// Returns an error if an exact scalar comparison cannot be decided.
    pub fn verify_modular_relations(&self) -> Result<bool> {
        let rank = self.rank();
        let dimension_squared = sum(self
            .anyons
            .iter()
            .map(|a| &a.quantum_dimension * &a.quantum_dimension));
        if !equal(
            &dimension_squared,
            &(&self.total_dimension * &self.total_dimension),
        )? {
            return Ok(false);
        }
        let st: Vec<Vec<_>> = self
            .s
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&self.t)
                    .map(|(s, t)| expr_simplify(&(s * t)))
                    .collect()
            })
            .collect();
        let st_squared = (0..rank)
            .map(|i| {
                (0..rank)
                    .map(|j| sum((0..rank).map(|k| &st[i][k] * &st[k][j])))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let s_conj: Vec<Vec<_>> = self
            .s
            .iter()
            .map(|row| row.iter().map(expr_conj).collect())
            .collect();
        for i in 0..rank {
            if !equal(
                &(&self.s[0][i] * &self.total_dimension),
                &self.anyons[i].quantum_dimension,
            )? || !equal(&(&self.t[i] * expr_conj(&self.t[i])), &Expr::integer(1))?
                || self.fusion[i].iter().map(|b| b[0]).sum::<usize>() != 1
            {
                return Ok(false);
            }
            for j in 0..rank {
                let charge_conjugation = Expr::integer(self.fusion[i][j][0]);
                let norm = sum((0..rank).map(|k| &self.s[i][k] * &s_conj[j][k]));
                let s_squared = sum((0..rank).map(|k| &self.s[i][k] * &self.s[k][j]));
                let st_cubed = sum((0..rank).map(|k| &st_squared[i][k] * &st[k][j]));
                if !equal(&self.s[i][j], &self.s[j][i])?
                    || !equal(&norm, &Expr::integer(usize::from(i == j)))?
                    || !equal(&s_squared, &charge_conjugation)?
                    || !equal(&st_cubed, &charge_conjugation)?
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

struct CharacterBlock {
    p: Vec<Expr>,
    character: Vec<Expr>,
    dimension: Expr,
    support: Vec<(usize, usize)>,
    spin: Expr,
}

impl CharacterBlock {
    fn new(
        trace: &RegularTrace,
        dims: &[Expr],
        boundaries: &[usize],
        rotation: &[Expr],
        p: Vec<Expr>,
    ) -> Result<Self> {
        // In the regular module the simple of size n occurs n times.
        let regular_rank = trace.trace(&p);
        let size = (1..=trace.dim().isqrt())
            .find(|&n| expr_zero_status(&(&regular_rank - Expr::integer(n * n))) == Some(true))
            .ok_or_else(|| {
                algebra_error(format!(
                    "tube block rank is not a certified positive square: {regular_rank}"
                ))
            })?;
        let reciprocal_size = reciprocal(&Expr::integer(size));
        let character: Vec<_> = trace
            .products(&p)
            .map(|value| expr_simplify(&(value * &reciprocal_size)))
            .collect();
        let mut support = Vec::new();
        for (a, &index) in boundaries.iter().enumerate() {
            let multiplicity = bounded_integer(&character[index], size)
                .ok_or_else(|| algebra_error("nonintegral forgetful multiplicity"))?;
            if multiplicity != 0 {
                support.push((a, multiplicity));
            }
        }
        if support.iter().map(|&(_, m)| m).sum::<usize>() != size {
            return Err(algebra_error(
                "forgetful multiplicities do not sum to tube block size",
            ));
        }
        let dimension = sum(support.iter().map(|&(a, m)| &dims[a] * Expr::integer(m)));
        let spin = expr_simplify(&(dot(&character, rotation) * reciprocal_size));
        Ok(Self {
            p,
            character,
            dimension,
            support,
            spin,
        })
    }

    fn into_anyon(self, index: usize) -> EmergentAnyon {
        EmergentAnyon {
            index,
            label: if index == 0 {
                "1".into()
            } else {
                format!("Z{index}")
            },
            quantum_dimension: self.dimension,
            topological_spin: self.spin,
            flux_support: self.support,
            central_idempotent: self.p,
        }
    }
}

fn put_vacuum_first(
    tube: &TubeAlgebra,
    dims: &[Expr],
    blocks: &mut [CharacterBlock],
) -> Result<()> {
    for (i, block) in blocks.iter().enumerate() {
        if block.support != [(0, 1)] {
            continue;
        }
        let mut vacuum = true;
        for (b, d) in dims.iter().enumerate() {
            let index = tube
                .basis_index(TubeBasisElement {
                    a: 0,
                    b,
                    c: 0,
                    d: b,
                })
                .expect("a tube with both boundary labels vacuum exists for every wrap");
            if !equal(&block.character[index], d)? {
                vacuum = false;
                break;
            }
        }
        if vacuum {
            blocks.swap(0, i);
            return Ok(());
        }
    }
    Err(algebra_error(
        "the tube blocks do not contain the vacuum character",
    ))
}

fn hopf_pairing(
    tube: &TubeAlgebra,
    dims: &[Expr],
    total: &Expr,
    blocks: &[CharacterBlock],
) -> Vec<Vec<Expr>> {
    // The annular trace of (a,b,a,d) carries d_d/d_a. In the closed Hopf
    // link the same channel is traced once, with weight d_d, not twice.
    let inv_dims: Vec<_> = dims.iter().map(reciprocal).collect();
    let inv_total = reciprocal(total);
    let crossings: Vec<_> = tube
        .diagonal_tubes()
        .map(|(i, TubeBasisElement { a, b, d, .. })| {
            let j = tube
                .basis_index(TubeBasisElement {
                    a: b,
                    b: a,
                    c: b,
                    d,
                })
                .expect("both channel orders exist for a diagonal tube");
            (i, j, expr_simplify(&(&dims[a] * &dims[b] * &inv_dims[d])))
        })
        .collect();
    blocks
        .iter()
        .map(|x| {
            blocks
                .iter()
                .map(|y| {
                    let trace = sum(crossings
                        .iter()
                        .map(|(i, j, weight)| weight * &x.character[*i] * &y.character[*j]));
                    expr_simplify(&(expr_conj(&trace) * &inv_total))
                })
                .collect()
        })
        .collect()
}

fn verlinde(s: &[Vec<Expr>], tube_dimension: usize) -> Result<Vec<Vec<Vec<usize>>>> {
    let rank = s.len();
    let inverses = s[0]
        .iter()
        .map(|entry| {
            if decide_zero(entry)? {
                return Err(algebra_error("a vacuum S entry vanishes"));
            }
            Ok(reciprocal(entry))
        })
        .collect::<Result<Vec<_>>>()?;
    let dual_rows: Vec<Vec<_>> = s
        .iter()
        .map(|row| {
            row.iter()
                .zip(&inverses)
                .map(|(value, inv)| expr_simplify(&(expr_conj(value) * inv)))
                .collect()
        })
        .collect();
    let mut fusion = vec![vec![vec![0; rank]; rank]; rank];
    for (i, first) in s.iter().enumerate() {
        for (j, second) in s[..=i].iter().enumerate() {
            let product: Vec<_> = first
                .iter()
                .zip(second)
                .map(|(a, b)| expr_simplify(&(a * b)))
                .collect();
            let row = dual_rows
                .iter()
                .enumerate()
                .map(|(k, dual)| {
                    let value = dot(&product, dual);
                    bounded_integer(&value, tube_dimension).ok_or_else(|| {
                        algebra_error(format!(
                            "nonintegral Verlinde coefficient ({i},{j},{k}): {value}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            fusion[j][i] = row.clone();
            fusion[i][j] = row;
        }
    }
    Ok(fusion)
}

// A forgetful multiplicity is bounded by the matrix block size. For
// Verlinde, each component of the forgotten product is bounded by the
// product of the two block sizes (the input ring is multiplicity-free).
fn bounded_integer(value: &Expr, upper: usize) -> Option<usize> {
    if let Some(rational) = value
        .as_rational()
        .filter(|_| value.domain_conditions().is_empty())
    {
        return rational
            .is_integer()
            .then(|| rational.to_integer())?
            .to_usize()
            .filter(|&n| n <= upper);
    }
    (0..=upper).find(|&n| expr_zero_status(&(value - Expr::integer(n))) == Some(true))
}

// Callers certify a nonzero pivot or use a dimension known to be positive.
fn reciprocal(value: &Expr) -> Expr {
    Expr::pow(value.clone(), -1)
        .expect("a nonzero exact scalar is invertible")
        .without_conditions()
        .with_conditions(value.domain_conditions().iter().cloned())
}

fn zero() -> Expr {
    Expr::integer(0)
}

fn dot(left: &[Expr], right: &[Expr]) -> Expr {
    sum(left
        .iter()
        .zip(right)
        .filter(|(a, b)| !a.is_zero() && !b.is_zero())
        .map(|(a, b)| a * b))
}

fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
    expr_simplify(&Expr::add(terms))
}

fn vector_eq(left: &[Expr], right: &[Expr]) -> Result<bool> {
    for (a, b) in left.iter().zip(right) {
        if !equal(a, b)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn equal(a: &Expr, b: &Expr) -> Result<bool> {
    a.eq(b)
        .then_some(true)
        .map_or_else(|| decide_zero(&(a - b)), Ok)
}

fn decide_zero(value: &Expr) -> Result<bool> {
    expr_zero_status(value)
        .ok_or_else(|| algebra_error(format!("undecidable exact tube scalar: {value}")))
}

fn algebra_error(detail: impl Into<String>) -> TopologicalOrderError {
    TopologicalOrderError::AlgebraFailure {
        detail: detail.into(),
    }
}
