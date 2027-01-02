//! Exact splitting of the commutative tube center by intrinsic annular probes.

use std::collections::BTreeSet;

use num_rational::BigRational;
use symrs::math::radical_roots;
use symrs::{ExactConstant, Expr, Symbol, SymbolicExprMatrix, exp, pi};

use super::super::tube::{RegularTrace, TubeAlgebra, solve_unique};
use super::{algebra_error, decide_zero, dot, reciprocal, sum, vector_eq, zero};
use crate::topological_order::error::{Result, TopologicalOrderError};
use crate::topological_order::fusion::{FusionRing, expr_simplify};

const MAX_ROTATION_ORDER: usize = 256;

pub(super) fn primitive_blocks(
    tube: &TubeAlgebra,
    trace: &RegularTrace,
    basis: &[Vec<Expr>],
) -> Result<Vec<Vec<Expr>>> {
    let rank = basis.len();
    let mut blocks = split_rotation(tube, trace)?;
    if blocks.len() == rank {
        return Ok(blocks);
    }
    let ring = tube.fusion_ring();
    let boundaries: Vec<_> = (0..ring.rank()).map(|a| tube.boundary_index(a)).collect();
    let vacuum_loops: Vec<_> = (1..ring.rank())
        .map(|b| tube.vacuum_loop_index(b))
        .collect();
    let probes: Vec<_> = boundaries.iter().chain(&vacuum_loops).copied().collect();
    let projected = central_projections(trace, basis, &probes)?;

    // Central averaging takes the boundary idempotent on a simple matrix
    // block to (multiplicity / block size) times its identity.
    let ratios = rank_ratios(tube.dim().isqrt());
    for probe in &projected[..boundaries.len()] {
        blocks = refine(tube, rank, blocks, probe, |_| Ok(Some(ratios.clone())))?;
        if blocks.len() == rank {
            return Ok(blocks);
        }
    }

    if ring.is_commutative() {
        // The vacuum corner multiplication is the fusion ring. Its scalar
        // eigenvalues on each block are scaled by the vacuum rank ratio.
        for (b, probe) in (1..ring.rank()).zip(&projected[boundaries.len()..]) {
            let values = fusion_eigenvalues(ring, b)?;
            blocks = refine(tube, rank, blocks, probe, |p| {
                let rank = trace.trace(p);
                let vacuum_rank = trace.product_at(boundaries[0], p);
                let ratio = expr_simplify(&(vacuum_rank * reciprocal(&rank)));
                Ok(Some(values.iter().map(|value| &ratio * value).collect()))
            })?;
            if blocks.len() == rank {
                return Ok(blocks);
            }
        }
    }

    // A separating action need not come from the distinguished tubes.
    // For remaining small spectra the exact radical solver supplies roots;
    // only the independently verified roots may be used for interpolation.
    for probe in basis {
        blocks = refine(tube, rank, blocks, probe, |_| Ok(None))?;
        if blocks.len() == rank {
            return Ok(blocks);
        }
    }
    Err(TopologicalOrderError::SolverUnsolvable {
        detail: format!(
            "exact tube splitting separated {} of {rank} central blocks",
            blocks.len()
        ),
    })
}

fn split_rotation(tube: &TubeAlgebra, trace: &RegularTrace) -> Result<Vec<Vec<Expr>>> {
    let rotation = tube.dehn_twist_element();
    let mut powers = vec![tube.identity()];
    let order = loop {
        let product =
            tube.multiply_vectors(powers.last().expect("identity power exists"), &rotation)?;
        if vector_eq(&product, &powers[0])? {
            break powers.len();
        }
        if powers.len() == MAX_ROTATION_ORDER {
            return Err(TopologicalOrderError::LimitExceeded {
                resource: "tube rotation order",
                limit: MAX_ROTATION_ORDER,
            });
        }
        powers.push(product);
    };
    let trace_powers: Vec<_> = powers.iter().map(|p| trace.trace(p)).collect();
    let roots: Vec<_> = (0..order).map(|i| root_of_unity(i, order)).collect();
    let inv_order = reciprocal(&Expr::integer(order));
    let mut blocks = Vec::new();
    for k in 0..order {
        let factors: Vec<_> = (0..order)
            .map(|j| &roots[((order - k) * j) % order])
            .collect();
        let rank = sum(factors.iter().zip(&trace_powers).map(|(&w, t)| w * t));
        if decide_zero(&rank)? {
            continue;
        }
        blocks.push(
            (0..tube.dim())
                .map(|i| {
                    let coefficient = sum(factors
                        .iter()
                        .zip(&powers)
                        .filter(|(_, p)| !p[i].is_zero())
                        .map(|(&w, p)| w * &p[i]));
                    expr_simplify(&(coefficient * &inv_order))
                })
                .collect(),
        );
    }
    Ok(blocks)
}

fn central_projections(
    trace: &RegularTrace,
    basis: &[Vec<Expr>],
    probes: &[usize],
) -> Result<Vec<Vec<Expr>>> {
    // Trace(L_ab) is a nondegenerate form on the center: on a block of
    // size n its restriction to scalars is n² times ordinary multiplication.
    let trace_rows: Vec<Vec<_>> = basis.iter().map(|v| trace.products(v).collect()).collect();
    let gram = trace_rows
        .iter()
        .map(|row| basis.iter().map(|z| dot(row, z)).collect())
        .collect();
    let values = trace_rows
        .iter()
        .map(|row| probes.iter().map(|&index| row[index].clone()).collect())
        .collect();
    let combinations = solve_unique(gram, values)?;
    Ok((0..probes.len())
        .map(|p| {
            (0..trace.dim())
                .map(|i| {
                    sum(basis
                        .iter()
                        .zip(&combinations)
                        .filter(|(z, row)| !z[i].is_zero() && !row[p].is_zero())
                        .map(|(z, row)| &z[i] * &row[p]))
                })
                .collect()
        })
        .collect())
}

fn refine(
    tube: &TubeAlgebra,
    rank: usize,
    blocks: Vec<Vec<Expr>>,
    probe: &[Expr],
    candidates: impl Fn(&[Expr]) -> Result<Option<Vec<Expr>>>,
) -> Result<Vec<Vec<Expr>>> {
    let mut refined = Vec::new();
    for p in blocks {
        let (polynomial, powers) = minimal_polynomial(tube, rank, &p, probe)?;
        let degree = polynomial.len() - 1;
        if degree == 1 {
            refined.push(p);
            continue;
        }
        let candidates = if let Some(values) = candidates(&p)? {
            values
        } else if let Some(roots) = radical_roots(&polynomial) {
            roots.into_iter().map(|(value, _)| value).collect()
        } else {
            refined.push(p);
            continue;
        };
        let roots = certified_roots(&polynomial, candidates);
        if roots.len() != degree {
            refined.push(p);
            continue;
        }
        for root in &roots {
            // On the ideal pZ(A), ∏_{μ≠λ}(z−μp)/(λ−μ) is its spectral
            // idempotent at λ. Evaluate its coefficients in the cached powers.
            let (numerator, _) = divide_linear(&polynomial, root);
            let denominator = evaluate(&numerator, root);
            if decide_zero(&denominator)? {
                return Err(algebra_error(
                    "repeated root in tube center minimal polynomial",
                ));
            }
            let inv = reciprocal(&denominator);
            refined.push(
                (0..tube.dim())
                    .map(|i| {
                        let value = sum(numerator
                            .iter()
                            .zip(&powers)
                            .filter(|(c, p)| !c.is_zero() && !p[i].is_zero())
                            .map(|(c, p)| c * &p[i]));
                        expr_simplify(&(value * &inv))
                    })
                    .collect(),
            );
        }
    }
    Ok(refined)
}

fn rank_ratios(max_size: usize) -> Vec<Expr> {
    (1..=max_size)
        .flat_map(|n| (0..=n).map(move |m| BigRational::new(m.into(), n.into())))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(Expr::from_normalized_rational)
        .collect()
}

fn fusion_eigenvalues(ring: &FusionRing, b: usize) -> Result<Vec<Expr>> {
    if ring.is_pointed() {
        let mut a = b;
        let mut order = 1;
        while a != ring.vacuum() {
            a = ring.fuse(a, b)[0].0;
            order += 1;
        }
        return Ok((0..order).map(|k| root_of_unity(k, order)).collect());
    }
    let matrix = SymbolicExprMatrix::from_rows(
        ring.fusion_matrix(b)
            .into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect(),
    )
    .map_err(|error| algebra_error(error.to_string()))?;
    let variable = Symbol::new("tube_eigenvalue");
    let eigenvalues = matrix
        .eigenvalues(&variable)
        .map_err(|error| algebra_error(error.to_string()))?;
    Ok(eigenvalues.into_iter().map(|(value, _)| value).collect())
}

fn root_of_unity(k: usize, order: usize) -> Expr {
    let angle = BigRational::new((2 * k).into(), order.into());
    exp(Expr::from_normalized_rational(angle)
        * pi()
        * Expr::exact_constant(ExactConstant::ImaginaryUnit))
}

struct KrylovRow {
    pivot: usize,
    vector: Vec<Expr>,
    relation: Vec<Expr>,
}

fn minimal_polynomial(
    tube: &TubeAlgebra,
    rank: usize,
    unit: &[Expr],
    probe: &[Expr],
) -> Result<(Vec<Expr>, Vec<Vec<Expr>>)> {
    let mut rows: Vec<KrylovRow> = Vec::new();
    let mut powers = Vec::new();
    let mut power = unit.to_vec();
    for degree in 0..=rank {
        let mut vector = power.clone();
        let mut relation = vec![zero(); degree + 1];
        relation[degree] = Expr::integer(1);
        for row in &rows {
            let factor = vector[row.pivot].clone();
            if !factor.is_zero() {
                subtract_scaled(&mut vector, &row.vector, &factor);
                subtract_scaled(&mut relation, &row.relation, &factor);
            }
        }
        let mut pivot = None;
        for (i, value) in vector.iter().enumerate() {
            if !decide_zero(value)? {
                pivot = Some(i);
                break;
            }
        }
        let Some(pivot) = pivot else {
            return Ok((relation, powers));
        };
        let inv = reciprocal(&vector[pivot]);
        for value in vector.iter_mut().chain(&mut relation) {
            if !value.is_zero() {
                *value = expr_simplify(&(&*value * &inv));
            }
        }
        rows.push(KrylovRow {
            pivot,
            vector,
            relation,
        });
        let next = tube.multiply_vectors(&power, probe)?;
        powers.push(power);
        power = next;
    }
    Err(algebra_error(
        "a tube center Krylov space exceeded the commutant rank",
    ))
}

fn subtract_scaled(target: &mut [Expr], source: &[Expr], factor: &Expr) {
    for (a, b) in target.iter_mut().zip(source) {
        if !b.is_zero() {
            *a = expr_simplify(&(&*a - factor * b));
        }
    }
}

fn certified_roots(polynomial: &[Expr], candidates: Vec<Expr>) -> Vec<Expr> {
    let mut remainder = polynomial.to_vec();
    let mut roots = Vec::new();
    for root in candidates {
        let (quotient, residue) = divide_linear(&remainder, &root);
        if decide_zero(&residue).is_ok_and(|is_zero| is_zero) {
            roots.push(root);
            remainder = quotient;
            if remainder.len() == 1 {
                break;
            }
        }
    }
    roots
}

fn divide_linear(coefficients: &[Expr], root: &Expr) -> (Vec<Expr>, Expr) {
    let mut quotient = vec![zero(); coefficients.len() - 1];
    let mut carry = coefficients
        .last()
        .expect("the polynomial is nonempty")
        .clone();
    for i in (0..quotient.len()).rev() {
        quotient[i] = carry.clone();
        carry = expr_simplify(&(&coefficients[i] + carry * root));
    }
    (quotient, carry)
}

fn evaluate(coefficients: &[Expr], x: &Expr) -> Expr {
    coefficients
        .iter()
        .rev()
        .fold(zero(), |value, c| expr_simplify(&(c + value * x)))
}
