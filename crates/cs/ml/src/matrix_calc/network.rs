//! Exact attention, low-rank adaptation, curvature products and rotary scores.

use num_rational::BigRational;
use symrs::{Expr, SymbolicExprMatrix, cos, sin};

use super::{Dimension, MatrixCalcError, MatrixExpr, MatrixVar, ScalarMap, Shape};

/// Unmasked, single-head scaled dot-product attention for real inputs.
///
/// For query rows `Q`, key rows `K` and value rows `V`, returns
/// `softmax_rows(Q Kᵀ / √d) V`, where `d` is the positive common query/key
/// width. Named extents are resolved when the expression is evaluated.
/// Fréchet derivatives and pullbacks use the same expression DAG as the forward pass.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] if the query and key widths or
/// the key and value row counts do not match.
pub fn scaled_dot_product_attention(
    query: &MatrixExpr,
    key: &MatrixExpr,
    value: &MatrixExpr,
) -> Result<MatrixExpr, MatrixCalcError> {
    let dots = query.matmul(&key.transpose())?;
    let scale = MatrixExpr::extent(query.shape().cols.clone())
        .map(ScalarMap::Power(BigRational::new((-1).into(), 2.into())));
    scale.kronecker(&dots).softmax().matmul(value)
}

/// Effective LoRA weight `W + scale · B A` in output-by-input layout.
///
/// `B` has shape output-by-rank and `A` has shape rank-by-input. The caller
/// supplies the fixed scalar (typically `α/r`). The rank of the update is at
/// most `r`; no rank or invertibility assumption is needed to differentiate.
/// Differentiate with respect to the factor variables using the generic AD API;
/// keep the base weight fixed by not differentiating with respect to it.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] if the factor product or its
/// addition to the base weight has incompatible shapes.
pub fn lora_weight(
    base: &MatrixExpr,
    left_factor: &MatrixExpr,
    right_factor: &MatrixExpr,
    scale: Expr,
) -> Result<MatrixExpr, MatrixCalcError> {
    base.plus(&left_factor.matmul(right_factor)?.scale(scale))
}

/// Matrix-free curvature pullback `J* H J [direction]` with Frobenius adjoint `J*`.
///
/// `J` is the Fréchet derivative of `output` with respect to `parameter`.
/// `output_action` supplies the linear action of `H` on an output-shaped
/// tangent at the current point. An output-space loss Hessian gives generalized
/// Gauss–Newton curvature; an output-space Fisher metric gives Fisher curvature.
/// The result is not the full loss Hessian in general: it omits the term from
/// second derivatives of `output`. If `H` is positive semidefinite, so is
/// the pulled-back operator. No Jacobian or parameter-space matrix is formed.
///
/// # Errors
///
/// Propagates errors from `output_action`; returns [`MatrixCalcError::ShapeMismatch`]
/// if the direction has the wrong parameter shape or the action changes output shape.
pub fn pullback_curvature(
    output: &MatrixExpr,
    parameter: &MatrixVar,
    direction: &MatrixExpr,
    output_action: impl FnOnce(&MatrixExpr) -> Result<MatrixExpr, MatrixCalcError>,
) -> Result<MatrixExpr, MatrixCalcError> {
    let pushed = output.frechet(parameter, direction)?;
    output.pullback(parameter, &output_action(&pushed)?)
}

/// Exact Fisher product for independent categorical draws from rows of real logits.
///
/// Each logit row with probability vector `p = softmax(logits_row)` has
/// output-space Fisher `diag(p) - p pᵀ`, the expected score outer product
/// under the model. The action is applied by rowwise inner products, without
/// forming that matrix. Independent rows contribute a sum, not a batch mean.
/// This is also the GGN product for summed categorical cross-entropy, not the
/// empirical Fisher of fixed observed labels.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] if the direction has the wrong
/// parameter shape.
pub fn categorical_fisher_vector_product(
    logits: &MatrixExpr,
    parameter: &MatrixVar,
    direction: &MatrixExpr,
) -> Result<MatrixExpr, MatrixCalcError> {
    let probabilities = logits.softmax();
    let ones = MatrixExpr::fill(
        Shape::new(logits.shape().cols.clone(), Dimension::one()),
        Expr::integer(1),
    );
    pullback_curvature(logits, parameter, direction, |tangent| {
        let weighted = probabilities.hadamard(tangent)?;
        let mean = weighted.matmul(&ones)?.matmul(&ones.transpose())?;
        weighted.plus(&probabilities.hadamard(&mean)?.scale(Expr::integer(-1)))
    })
}

/// K-FAC block for a real affine layer `z = W a`: `E[a aᵀ] ⊗ E[g gᵀ]`.
///
/// Rows of `activations` and `scores` are matched samples of the input `a`
/// and preactivation score `g`. Each expectation is the uncentered sample
/// mean with divisor equal to the positive row count. The Kronecker order
/// matches column-major `vec(W)` for output-by-input `W`, since
/// `vec(g aᵀ) = a ⊗ g`. This replaces the joint moment of `a ⊗ g` by a
/// product of moments; it is not generally the exact Fisher block.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] if the row extents do not match.
pub fn kfac_block(
    activations: &MatrixExpr,
    scores: &MatrixExpr,
) -> Result<MatrixExpr, MatrixCalcError> {
    let samples = &activations.shape().rows;
    if &scores.shape().rows != samples {
        return Err(MatrixCalcError::ShapeMismatch);
    }
    let reciprocal = MatrixExpr::extent(samples.clone())
        .map(ScalarMap::Power(BigRational::from_integer((-1).into())));
    let a_moment = reciprocal.kronecker(&activations.transpose().matmul(activations)?);
    let g_moment = reciprocal.kronecker(&scores.transpose().matmul(scores)?);
    Ok(a_moment.kronecker(&g_moment))
}

/// Sparse block-diagonal rotary matrix for a nonempty sequence of real angles.
///
/// Angle `θᵢ` rotates adjacent column-vector coordinates `(2i, 2i+1)`
/// by the block `[[cos θᵢ, -sin θᵢ], [sin θᵢ, cos θᵢ]]`.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] for no angles,
/// [`MatrixCalcError::DimensionOverflow`] if the rotation extent overflows, or
/// an underlying symbolic matrix construction error.
pub fn rope_rotation(angles: &[Expr]) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    if angles.is_empty() {
        return Err(MatrixCalcError::ShapeMismatch);
    }
    let size = angles
        .len()
        .checked_mul(2)
        .ok_or(MatrixCalcError::DimensionOverflow)?;
    let entries = angles.iter().enumerate().flat_map(|(i, angle)| {
        let row = 2 * i;
        let (c, s) = (cos(angle), sin(angle));
        [
            (row, row, c.clone()),
            (row, row + 1, -s.clone()),
            (row + 1, row, s),
            (row + 1, row + 1, c),
        ]
    });
    Ok(SymbolicExprMatrix::from_triplets(size, size, entries)?)
}

/// Exact inner product of independently rotated real query and key vectors.
///
/// Uses `⟨R(φ) q, R(ψ) k⟩ = qᵀ R(ψ − φ) k` for adjacent-coordinate
/// blocks: `R(φ)ᵀ R(ψ) = R(ψ − φ)` by the angle-addition identities.
/// For `φᵢ = m ωᵢ` and `ψᵢ = n ωᵢ` with common per-block frequencies,
/// the positional dependence is only through the relative offset `n − m`.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] unless both vectors have the
/// same positive even length and each angle slice has one angle per pair.
pub fn rope_relative_score(
    query: &[Expr],
    key: &[Expr],
    query_angles: &[Expr],
    key_angles: &[Expr],
) -> Result<Expr, MatrixCalcError> {
    let (query_pairs, query_tail) = query.as_chunks::<2>();
    let (key_pairs, key_tail) = key.as_chunks::<2>();
    if query_pairs.is_empty()
        || query_pairs.len() != key_pairs.len()
        || !query_tail.is_empty()
        || !key_tail.is_empty()
        || query_angles.len() != query_pairs.len()
        || key_angles.len() != query_angles.len()
    {
        return Err(MatrixCalcError::ShapeMismatch);
    }
    Ok(Expr::add(
        query_pairs
            .iter()
            .zip(key_pairs)
            .zip(query_angles.iter().zip(key_angles))
            .map(|(([q0, q1], [k0, k1]), (phi, psi))| {
                let relative = psi.clone() - phi.clone();
                let dot = q0.clone() * k0.clone() + q1.clone() * k1.clone();
                let cross = q1.clone() * k0.clone() - q0.clone() * k1.clone();
                dot * cos(&relative) + cross * sin(relative)
            }),
    ))
}

#[cfg(test)]
mod tests {
    use std::{array, num::NonZeroUsize};

    use symrs::{RationalFunction, diff, exp, ln, pi, simplify_elementary, substitute};

    use super::*;
    use crate::matrix_calc::MatrixBindings;

    #[test]
    fn attention_matches_binary_logistic_oracle_for_every_input() {
        let mut bindings = MatrixBindings::default();
        bindings.define_dimension("head", NonZeroUsize::new(2).unwrap());
        let head_shape = Shape::new(dim(2), Dimension::named("head"));
        let q = MatrixVar::new("Q", head_shape.clone());
        let k = MatrixVar::new("K", head_shape.clone());
        let v = MatrixVar::new("V", Shape::square(dim(2)));
        let values = [[3, 1], [-2, 4]];
        bindings.bind(q.clone(), ints([[1, 0], [0, 1]])).unwrap();
        bindings.bind(k.clone(), ints([[0, 1], [1, 0]])).unwrap();
        bindings.bind(v.clone(), ints(values)).unwrap();
        let out = scaled_dot_product_attention(&var(&q), &var(&k), &var(&v)).unwrap();

        // The odds of selecting key 0 are exp(-r) and exp(r), respectively.
        // Binary logistic derivative: p'(u) = p(u)(1-p(u)); both rows have the same slope.
        let r =
            Expr::pow_rational(Expr::integer(2), BigRational::new((-1).into(), 2.into())).unwrap();
        let t = exp(&r);
        let inv_sum = Expr::pow(Expr::integer(1) + t.clone(), -1).unwrap();
        let p = [inv_sum.clone(), t.clone() * inv_sum.clone()];
        let slope = t.clone() * Expr::pow(inv_sum, 2).unwrap();
        let mix = |i: usize, first: i64, second: i64| {
            Expr::integer(second) + p[i].clone() * Expr::integer(first - second)
        };
        let substitutions = [
            (t, Expr::symbol("odds")),
            (r.clone(), Expr::symbol("rsqrt")),
        ];
        let expected = array::from_fn::<_, 2, _>(|i| {
            array::from_fn::<_, 2, _>(|j| mix(i, values[0][j], values[1][j]))
        });
        assert_entries(&bindings.evaluate(&out).unwrap(), &expected, &substitutions);

        let logit_jvp = |odds_direction: [i64; 2]| {
            array::from_fn(|i| {
                array::from_fn(|j| {
                    Expr::integer(odds_direction[i] * (values[0][j] - values[1][j]))
                        * r.clone()
                        * slope.clone()
                })
            })
        };
        check_2x2_derivatives(&mut bindings, &out, &q, &substitutions, |d| {
            logit_jvp([d[0][1] - d[0][0], d[1][1] - d[1][0]])
        });
        check_2x2_derivatives(&mut bindings, &out, &k, &substitutions, |d| {
            logit_jvp([d[0][0] - d[1][0], d[0][1] - d[1][1]])
        });
        check_2x2_derivatives(&mut bindings, &out, &v, &substitutions, |d| {
            array::from_fn(|i| array::from_fn(|j| mix(i, d[0][j], d[1][j])))
        });
    }

    #[test]
    fn lora_ad_matches_scalar_differentiation_with_a_rank_deficient_factor() {
        let mut bindings = MatrixBindings::default();
        let base = input(&mut bindings, "W", ints([[1, 4], [-1, 3]]));
        let left = input(&mut bindings, "B", ints([[2, -1], [-4, 2]]));
        let right = input(&mut bindings, "A", ints([[3, 1], [4, -2]]));
        let scale = Expr::rational(-3, 2).unwrap();
        let out = lora_weight(&var(&base), &var(&left), &var(&right), scale.clone()).unwrap();

        let line = |values: [[i64; 2]; 2], direction: [[i64; 2]; 2]| {
            array::from_fn::<_, 2, _>(|i| {
                array::from_fn::<_, 2, _>(|j| {
                    Expr::integer(values[i][j]) + Expr::integer(direction[i][j]) * Expr::symbol("h")
                })
            })
        };
        let scalar_outputs = |dbase, dleft, dright| {
            let [[w00, w01], [w10, w11]] = line([[1, 4], [-1, 3]], dbase);
            let [[b00, b01], [b10, b11]] = line([[2, -1], [-4, 2]], dleft);
            let [[a00, a01], [a10, a11]] = line([[3, 1], [4, -2]], dright);
            [
                [
                    w00 + scale.clone() * (b00.clone() * a00.clone() + b01.clone() * a10.clone()),
                    w01 + scale.clone() * (b00 * a01.clone() + b01 * a11.clone()),
                ],
                [
                    w10 + scale.clone() * (b10.clone() * a00 + b11.clone() * a10),
                    w11 + scale.clone() * (b10 * a01 + b11 * a11),
                ],
            ]
        };
        let zero = [[0; 2]; 2];
        assert_entries(
            &bindings.evaluate(&out).unwrap(),
            &scalar_outputs(zero, zero, zero),
            &[],
        );

        let at_origin = |y: [[Expr; 2]; 2]| {
            y.map(|row| {
                row.map(|entry| {
                    let derivative = diff(&entry, "h").unwrap();
                    replace_atoms(&derivative, &[(Expr::symbol("h"), Expr::integer(0))])
                })
            })
        };
        check_2x2_derivatives(&mut bindings, &out, &left, &[], |d| {
            at_origin(scalar_outputs(zero, d, zero))
        });
        check_2x2_derivatives(&mut bindings, &out, &right, &[], |d| {
            at_origin(scalar_outputs(zero, zero, d))
        });
        check_2x2_derivatives(&mut bindings, &out, &base, &[], |d| {
            at_origin(scalar_outputs(d, zero, zero))
        });
    }

    #[test]
    fn gauss_newton_applies_a_nondiagonal_metric_to_a_nonlinear_map() {
        let mut bindings = MatrixBindings::default();
        let x = input(&mut bindings, "x", ints([[2, 3]]));
        let direction = input(&mut bindings, "dx", ints([[5, -2]]));
        let hessian = input(&mut bindings, "H", ints([[3, 1], [1, 2]]));
        let y = var(&x).hadamard(&var(&x)).unwrap();
        let ggn = pullback_curvature(&y, &x, &var(&direction), |tangent| {
            tangent.matmul(&var(&hessian))
        })
        .unwrap();
        // J = diag(4, 6), J v = (20, -12), H J v = (48, -4).
        assert_entries(
            &bindings.evaluate(&ggn).unwrap(),
            &[[Expr::integer(192), Expr::integer(-24)]],
            &[],
        );
        assert!(matches!(
            pullback_curvature(&y, &x, &var(&direction), |tangent| Ok(tangent.transpose())),
            Err(MatrixCalcError::ShapeMismatch)
        ));
    }

    #[test]
    fn categorical_fisher_matches_expected_score_variance_over_both_rows() {
        let mut bindings = MatrixBindings::default();
        let theta = input(&mut bindings, "theta", ints([[0]]));
        let offsets = input(
            &mut bindings,
            "offset",
            concrete([
                [Expr::integer(0), ln(Expr::integer(2))],
                [ln(Expr::integer(3)), Expr::integer(0)],
            ]),
        );
        let slopes = input(&mut bindings, "slopes", ints([[4, 1], [-2, 2]]));
        let logits = var(&theta)
            .kronecker(&var(&slopes))
            .plus(&var(&offsets))
            .unwrap();
        let step = MatrixExpr::fill(Shape::scalar(), Expr::integer(3));
        let fisher = categorical_fisher_vector_product(&logits, &theta, &step).unwrap();

        // At theta = 0 the centered scores are (2, -1) and (-1, 3) with
        // probabilities (1/3, 2/3) and (3/4, 1/4), so F·3 = (2 + 3)·3.
        let realized = bindings.evaluate(&fisher).unwrap().entry(0, 0).unwrap();
        let exact = simplify_elementary(&realized).unwrap();
        assert_algebraic_eq(&exact, &Expr::integer(15), &[]);
    }

    #[test]
    fn kfac_matches_decoupled_score_outer_products_in_column_major_order() {
        let mut bindings = MatrixBindings::default();
        let activations = [[1, 2], [3, 4]];
        let scores = [[2, -1, 3], [0, 2, -2]];
        let a = input(&mut bindings, "a", ints(activations));
        let g = input(&mut bindings, "g", ints(scores));
        let block = kfac_block(&var(&a), &var(&g)).unwrap();

        // Break the sample correlation by independently enumerating all 4 pairs.
        let mut expected = [[0; 6]; 6];
        for [a0, a1] in activations {
            for [g0, g1, g2] in scores {
                let flat = [a0 * g0, a0 * g1, a0 * g2, a1 * g0, a1 * g1, a1 * g2];
                for (row, fi) in expected.iter_mut().zip(flat) {
                    for (value, fj) in row.iter_mut().zip(flat) {
                        *value += fi * fj;
                    }
                }
            }
        }
        let expected = expected.map(|row| row.map(|sum| Expr::rational(sum, 4).unwrap()));
        assert_entries(&bindings.evaluate(&block).unwrap(), &expected, &[]);
    }

    #[test]
    fn rotary_relative_score_matches_absolute_rotations_for_symbolic_angles() {
        let q = ["q0", "q1", "q2", "q3"].map(Expr::symbol);
        let k = ["k0", "k1", "k2", "k3"].map(Expr::symbol);
        let phi = ["phi0", "phi1"].map(Expr::symbol);
        let psi = ["psi0", "psi1"].map(Expr::symbol);
        let q_rotated = rope_rotation(&phi)
            .unwrap()
            .mul(&concrete(q.clone().map(|x| [x])))
            .unwrap();
        let k_rotated = rope_rotation(&psi)
            .unwrap()
            .mul(&concrete(k.clone().map(|x| [x])))
            .unwrap();
        let absolute = q_rotated
            .transpose()
            .unwrap()
            .mul(&k_rotated)
            .unwrap()
            .entry(0, 0)
            .unwrap();
        let relative = rope_relative_score(&q, &k, &phi, &psi).unwrap();
        let atoms: Vec<_> = phi
            .iter()
            .chain(&psi)
            .enumerate()
            .flat_map(|(i, angle)| {
                [
                    (cos(angle), Expr::symbol(format!("c{i}"))),
                    (sin(angle), Expr::symbol(format!("s{i}"))),
                ]
            })
            .collect();
        assert_algebraic_eq(&simplify_elementary(&relative).unwrap(), &absolute, &atoms);

        // Opposite quarter turns expose the sign convention independently.
        let quarter_turn = pi() * Expr::rational(1, 2).unwrap();
        let specialize = [
            (phi[0].clone(), quarter_turn.clone()),
            (phi[1].clone(), Expr::integer(0)),
            (psi[0].clone(), Expr::integer(0)),
            (psi[1].clone(), quarter_turn),
        ];
        let expected = q[0].clone() * k[1].clone() - q[1].clone() * k[0].clone()
            + q[3].clone() * k[2].clone()
            - q[2].clone() * k[3].clone();
        let specialized = simplify_elementary(&replace_atoms(&relative, &specialize)).unwrap();
        assert_algebraic_eq(&specialized, &expected, &[]);
    }

    #[test]
    fn bad_contraction_extents_and_odd_rotary_width_are_rejected() {
        let a = MatrixExpr::fill(Shape::new(dim(2), dim(3)), Expr::integer(0));
        let b = MatrixExpr::fill(Shape::new(dim(3), dim(2)), Expr::integer(0));
        assert!(matches!(
            scaled_dot_product_attention(&a, &b, &a),
            Err(MatrixCalcError::ShapeMismatch)
        ));
        assert!(matches!(
            scaled_dot_product_attention(&a, &a, &b),
            Err(MatrixCalcError::ShapeMismatch)
        ));
        assert!(matches!(
            lora_weight(&a, &a, &b, Expr::integer(1)),
            Err(MatrixCalcError::ShapeMismatch)
        ));
        assert!(matches!(
            kfac_block(&a, &b),
            Err(MatrixCalcError::ShapeMismatch)
        ));
        assert!(matches!(
            rope_rotation(&[]),
            Err(MatrixCalcError::ShapeMismatch)
        ));
        let xyz = ["x", "y", "z"].map(Expr::symbol);
        assert!(matches!(
            rope_relative_score(&xyz, &xyz, &[Expr::integer(0)], &[Expr::integer(0)]),
            Err(MatrixCalcError::ShapeMismatch)
        ));
    }

    fn check_2x2_derivatives(
        bindings: &mut MatrixBindings,
        output: &MatrixExpr,
        variable: &MatrixVar,
        substitutions: &[(Expr, Expr)],
        scalar_jvp: impl Fn([[i64; 2]; 2]) -> [[Expr; 2]; 2],
    ) {
        let direction_entries = [[2, -3], [4, 1]];
        let seed_entries = [[4, 1], [-2, 5]];
        let direction_var = MatrixVar::new("direction", variable.shape.clone());
        let seed_var = MatrixVar::new("seed", output.shape().clone());
        bindings
            .bind(direction_var.clone(), ints(direction_entries))
            .unwrap();
        bindings.bind(seed_var.clone(), ints(seed_entries)).unwrap();
        let direction = var(&direction_var);
        let seed = var(&seed_var);
        let pushed = output.frechet(variable, &direction).unwrap();
        assert_entries(
            &bindings.evaluate(&pushed).unwrap(),
            &scalar_jvp(direction_entries),
            substitutions,
        );

        let pulled = output.pullback(variable, &seed).unwrap();
        let expected = array::from_fn::<_, 2, _>(|i| {
            array::from_fn::<_, 2, _>(|j| {
                let mut basis = [[0; 2]; 2];
                basis[i][j] = 1;
                let response = scalar_jvp(basis);
                Expr::add(
                    response
                        .into_iter()
                        .flatten()
                        .zip(seed_entries.into_iter().flatten())
                        .map(|(entry, seed)| entry * Expr::integer(seed)),
                )
            })
        });
        assert_entries(
            &bindings.evaluate(&pulled).unwrap(),
            &expected,
            substitutions,
        );
    }

    fn assert_entries<const R: usize, const C: usize>(
        actual: &SymbolicExprMatrix,
        expected: &[[Expr; C]; R],
        substitutions: &[(Expr, Expr)],
    ) {
        assert_eq!(actual.shape(), (R, C));
        for (i, row) in expected.iter().enumerate() {
            for (j, want) in row.iter().enumerate() {
                assert_algebraic_eq(&actual.entry(i, j).unwrap(), want, substitutions);
            }
        }
    }

    fn assert_algebraic_eq(actual: &Expr, expected: &Expr, substitutions: &[(Expr, Expr)]) {
        // Test equality of values for the fixtures on their stated (real) domains.
        // Replacing fixed non-rational quantities by formal atoms checks a stronger rational identity.
        let algebraic = |x: &Expr| {
            RationalFunction::from_expr_algebraic(&replace_atoms(x, substitutions)).unwrap()
        };
        assert_eq!(
            algebraic(actual),
            algebraic(expected),
            "{actual} != {expected}"
        );
    }

    fn replace_atoms(expression: &Expr, substitutions: &[(Expr, Expr)]) -> Expr {
        substitute(expression, &substitutions.iter().cloned().collect()).unwrap()
    }

    fn input(bindings: &mut MatrixBindings, name: &str, value: SymbolicExprMatrix) -> MatrixVar {
        let (rows, cols) = value.shape();
        let variable = MatrixVar::new(name, Shape::new(dim(rows), dim(cols)));
        bindings.bind(variable.clone(), value).unwrap();
        variable
    }

    fn concrete<const R: usize, const C: usize>(entries: [[Expr; C]; R]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(entries.into_iter().map(Vec::from).collect()).unwrap()
    }

    fn ints<const R: usize, const C: usize>(entries: [[i64; C]; R]) -> SymbolicExprMatrix {
        concrete(entries.map(|row| row.map(Expr::integer)))
    }

    fn var(variable: &MatrixVar) -> MatrixExpr {
        MatrixExpr::variable(variable.clone())
    }

    fn dim(value: usize) -> Dimension {
        Dimension::known(NonZeroUsize::new(value).unwrap())
    }
}
