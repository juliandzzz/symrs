//! Fraction-free (Bareiss) revised simplex with Devex pricing, automatic
//! Bland anti-cycling fallback, and exact warm-start basis installation.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::{
    LinearProgramError, LinearProgramLimits, LinearProgramResource, check_rational, resource_error,
};

const DEVEX_RECTIFY_DRIFT_LOG2: f64 = 2.5;
const MIN_BLAND_STREAK: usize = 16;
const MIN_RECTIFY_INTERVAL: usize = 40;

type SparseColumn = Vec<(usize, BigInt)>;
type SparseF64Column = Vec<(usize, f64)>;

struct ScaledModel {
    variable_count: usize,
    constraint_count: usize,
    cols: Vec<SparseColumn>,
    rhs: Vec<BigInt>,
    objective: Vec<BigInt>,
    row_signs: Vec<i8>,
    col_scales: Vec<BigRational>,
    rhs_scale: BigRational,
    cols_f64: Vec<SparseF64Column>,
    col_shifts: Vec<i32>,
    col_log2_norms: Vec<f64>,
}

struct RevisedBasis {
    det: BigInt,
    adj: Vec<Vec<BigInt>>,
    xb: Vec<BigInt>,
    basis: Vec<usize>,
}

enum SimplexStop {
    Optimal,
    Unbounded { entering: usize },
}

struct DevexState {
    in_ref: Vec<bool>,
    log2_weights: Vec<f64>,
    pivots_since_reset: usize,
    rectify_interval: usize,
}

pub(super) enum RawSimplexResult {
    Optimal {
        primal: Vec<BigRational>,
        dual: Vec<BigRational>,
        basis: Vec<usize>,
    },
    Infeasible {
        multipliers: Vec<BigRational>,
    },
    Unbounded {
        feasible_point: Vec<BigRational>,
        improving_ray: Vec<BigRational>,
    },
}

pub(super) fn solve_raw(
    matrix: &[Vec<BigRational>],
    rhs: &[BigRational],
    objective: &[BigRational],
    initial_basis: Option<&[usize]>,
    limits: LinearProgramLimits,
) -> Result<RawSimplexResult, LinearProgramError> {
    let variable_count = objective.len();
    let constraint_count = rhs.len();
    let mut scaled = scale_model(matrix, rhs, objective, limits)?;
    let mut state = RevisedBasis::identity(&scaled.rhs, variable_count)?;
    if let Some(hint) = initial_basis {
        install_warm_basis(&mut state, &mut scaled, hint, limits)?;
    }

    let mut pivots = 0usize;
    let has_artificials = state.basis.iter().any(|&col| col >= variable_count);
    if has_artificials {
        let total_columns = variable_count + constraint_count;
        let mut phase_one_cost = vec![BigInt::zero(); total_columns];
        for cost in &mut phase_one_cost[variable_count..] {
            *cost = -BigInt::one();
        }
        match run_revised_simplex(&mut state, &scaled, &phase_one_cost, limits, &mut pivots)? {
            SimplexStop::Optimal => {}
            SimplexStop::Unbounded { .. } => {
                return Err(LinearProgramError::InvariantViolation(
                    "phase-I objective is unbounded",
                ));
            }
        }
        let phase_one_numer = state.scaled_objective(&phase_one_cost, limits)?;
        if phase_one_numer.is_positive() {
            return Err(LinearProgramError::InvariantViolation(
                "phase-I objective exceeded zero",
            ));
        }
        if phase_one_numer.is_negative() {
            let multipliers = state.dual_multipliers(&phase_one_cost, &scaled.row_signs, limits)?;
            return Ok(RawSimplexResult::Infeasible { multipliers });
        }
        remove_artificial_basics(&mut state, &scaled, limits, &mut pivots)?;
    }

    let total_columns = variable_count + constraint_count;
    let mut phase_two_cost = scaled.objective.clone();
    phase_two_cost.resize(total_columns, BigInt::zero());
    let stop = run_revised_simplex(&mut state, &scaled, &phase_two_cost, limits, &mut pivots)?;
    match stop {
        SimplexStop::Optimal => {
            let primal = state.primal_point(&scaled, limits)?;
            let dual = state.dual_multipliers(&phase_two_cost, &scaled.row_signs, limits)?;
            let basis: Vec<usize> = state
                .basis
                .iter()
                .copied()
                .filter(|&col| col < variable_count)
                .collect();
            Ok(RawSimplexResult::Optimal {
                primal,
                dual,
                basis,
            })
        }
        SimplexStop::Unbounded { entering } => {
            let feasible_point = state.primal_point(&scaled, limits)?;
            let u = state.ftran(&scaled.cols[entering], limits)?;
            let improving_ray = state.improving_ray(entering, &u, &scaled, limits)?;
            Ok(RawSimplexResult::Unbounded {
                feasible_point,
                improving_ray,
            })
        }
    }
}

pub(super) fn validate_initial_basis(
    hint: &[usize],
    variable_count: usize,
    constraint_count: usize,
) -> Result<(), LinearProgramError> {
    if hint.len() > constraint_count {
        return Err(LinearProgramError::InvalidInitialBasis(
            "initial basis has more columns than constraints",
        ));
    }
    let mut seen = vec![false; variable_count];
    for &col in hint {
        if col >= variable_count {
            return Err(LinearProgramError::InvalidInitialBasis(
                "initial basis index out of range",
            ));
        }
        if std::mem::replace(&mut seen[col], true) {
            return Err(LinearProgramError::InvalidInitialBasis(
                "initial basis contains duplicate column indices",
            ));
        }
    }
    Ok(())
}

fn scale_model(
    matrix: &[Vec<BigRational>],
    rhs_in: &[BigRational],
    objective_in: &[BigRational],
    limits: LinearProgramLimits,
) -> Result<ScaledModel, LinearProgramError> {
    let variable_count = objective_in.len();
    let constraint_count = rhs_in.len();
    let total_columns = variable_count + constraint_count;
    let row_signs: Vec<i8> = rhs_in
        .iter()
        .map(|val| if val.is_negative() { -1 } else { 1 })
        .collect();

    // Scale each decision column independently (including its objective entry)
    // so denominators never cross-multiply across columns.
    let mut cols: Vec<SparseColumn> = vec![Vec::new(); total_columns];
    let mut objective = Vec::with_capacity(variable_count);
    let mut col_scales = Vec::with_capacity(variable_count);
    for col_idx in 0..variable_count {
        crate::check_cancelled()?;
        let mut lcm = objective_in[col_idx].denom().clone();
        for row in matrix {
            let coeff = &row[col_idx];
            if !coeff.is_zero() {
                lcm = bigint_lcm(&lcm, coeff.denom(), limits)?;
            }
        }
        let mut scaled_obj = (&objective_in[col_idx] * &lcm).to_integer();
        check_bigint(&scaled_obj, limits)?;
        let mut col_gcd = scaled_obj.abs();
        let mut entries = Vec::new();
        for (row_idx, (row, &sign)) in matrix.iter().zip(&row_signs).enumerate() {
            let coeff = &row[col_idx];
            if coeff.is_zero() {
                continue;
            }
            let mut val = (coeff * &lcm).to_integer();
            if sign < 0 {
                val = -val;
            }
            check_bigint(&val, limits)?;
            col_gcd = bigint_gcd(&col_gcd, &val.abs())?;
            entries.push((row_idx, val));
        }
        if col_gcd > BigInt::one() {
            scaled_obj /= &col_gcd;
            for (_, val) in &mut entries {
                *val /= &col_gcd;
            }
        } else {
            col_gcd = BigInt::one();
        }
        cols[col_idx] = entries;
        objective.push(scaled_obj);
        col_scales.push(BigRational::new(lcm, col_gcd));
    }
    for row_idx in 0..constraint_count {
        cols[variable_count + row_idx].push((row_idx, BigInt::one()));
    }

    // Scale the nonnegative RHS vector by a single positive rational factor.
    let mut rhs_lcm = BigInt::one();
    for val in rhs_in {
        crate::check_cancelled()?;
        if !val.is_zero() {
            rhs_lcm = bigint_lcm(&rhs_lcm, val.denom(), limits)?;
        }
    }
    let mut rhs = Vec::with_capacity(constraint_count);
    let mut rhs_gcd = BigInt::zero();
    for (val, &sign) in rhs_in.iter().zip(&row_signs) {
        let mut scaled = (val * &rhs_lcm).to_integer();
        if sign < 0 {
            scaled = -scaled;
        }
        check_bigint(&scaled, limits)?;
        if !scaled.is_zero() {
            rhs_gcd = bigint_gcd(&rhs_gcd, &scaled)?;
        }
        rhs.push(scaled);
    }
    if rhs_gcd > BigInt::one() {
        for val in &mut rhs {
            *val /= &rhs_gcd;
        }
    } else {
        rhs_gcd = BigInt::one();
    }
    let rhs_scale = BigRational::new(rhs_lcm, rhs_gcd);

    let mut cols_f64 = Vec::with_capacity(variable_count);
    let mut col_shifts = Vec::with_capacity(variable_count);
    let mut col_log2_norms = Vec::with_capacity(variable_count);
    for col in &cols[..variable_count] {
        crate::check_cancelled()?;
        let (f64_col, shift, log2_norm) = precompute_column_f64(col);
        cols_f64.push(f64_col);
        col_shifts.push(shift);
        col_log2_norms.push(log2_norm);
    }

    Ok(ScaledModel {
        variable_count,
        constraint_count,
        cols,
        rhs,
        objective,
        row_signs,
        col_scales,
        rhs_scale,
        cols_f64,
        col_shifts,
        col_log2_norms,
    })
}

fn precompute_column_f64(col: &SparseColumn) -> (SparseF64Column, i32, f64) {
    let max_bits = col.iter().map(|(_, v)| v.bits()).max().unwrap_or(0);
    if max_bits == 0 {
        return (Vec::new(), 0, 0.0);
    }
    let shift_u64 = max_bits.saturating_sub(53);
    let shift = i32::try_from(shift_u64).unwrap_or(i32::MAX);
    let mut scaled = Vec::with_capacity(col.len());
    let mut sum_sq = 0.0_f64;
    for &(row, ref val) in col {
        let approx = bigint_shifted_f64(val, shift_u64);
        scaled.push((row, approx));
        sum_sq += approx * approx;
    }
    let log2_norm = if sum_sq > 0.0 {
        let norm_log2 = 0.5 * sum_sq.log2() + f64::from(shift);
        // sqrt(1 + ||a||^2) in log2 space.
        if norm_log2 > 26.0 {
            norm_log2
        } else {
            0.5 * (1.0 + 2.0_f64.powf(2.0 * norm_log2)).log2()
        }
    } else {
        0.0
    };
    (scaled, shift, log2_norm)
}

fn install_warm_basis(
    state: &mut RevisedBasis,
    scaled: &mut ScaledModel,
    hint: &[usize],
    limits: LinearProgramLimits,
) -> Result<(), LinearProgramError> {
    let n = scaled.variable_count;
    let mut remaining = scaled.constraint_count;
    for &col in hint {
        if remaining == 0 {
            break;
        }
        crate::check_cancelled()?;
        let u = state.ftran(&scaled.cols[col], limits)?;
        let mut chosen: Option<(usize, u64)> = None;
        for (row_idx, &basic) in state.basis.iter().enumerate() {
            if basic < n || u[row_idx].is_zero() {
                continue;
            }
            let bits = u[row_idx].bits();
            if chosen.is_none_or(|(_, best_bits)| bits < best_bits) {
                chosen = Some((row_idx, bits));
            }
        }
        if let Some((row_idx, _)) = chosen {
            state.pivot_unrestricted(row_idx, col, &u, limits)?;
            remaining -= 1;
        }
    }
    for row_idx in 0..scaled.constraint_count {
        if state.xb[row_idx].is_negative() {
            for entry in &mut state.adj[row_idx] {
                *entry = -std::mem::take(entry);
            }
            state.xb[row_idx] = -std::mem::take(&mut state.xb[row_idx]);
            let old_col = state.basis[row_idx];
            let art_col = n + row_idx;
            scaled.cols[art_col] = scaled.cols[old_col].iter().map(|(r, v)| (*r, -v)).collect();
            state.basis[row_idx] = art_col;
        }
    }
    Ok(())
}

impl RevisedBasis {
    fn identity(rhs: &[BigInt], variable_count: usize) -> Result<Self, LinearProgramError> {
        let m = rhs.len();
        let mut adj = Vec::with_capacity(m);
        for i in 0..m {
            crate::check_cancelled()?;
            let mut row = vec![BigInt::zero(); m];
            row[i] = BigInt::one();
            adj.push(row);
        }
        Ok(Self {
            det: BigInt::one(),
            adj,
            xb: rhs.to_vec(),
            basis: (variable_count..variable_count + m).collect(),
        })
    }

    fn scaled_objective(
        &self,
        costs: &[BigInt],
        limits: LinearProgramLimits,
    ) -> Result<BigInt, LinearProgramError> {
        let mut sum = BigInt::zero();
        for (val, &basic) in self.xb.iter().zip(&self.basis) {
            if !val.is_zero() && !costs[basic].is_zero() {
                sum += &costs[basic] * val;
                check_bigint(&sum, limits)?;
            }
        }
        Ok(sum)
    }

    fn dual_vector(
        &self,
        costs: &[BigInt],
        limits: LinearProgramLimits,
    ) -> Result<Vec<BigInt>, LinearProgramError> {
        let m = self.adj.len();
        let mut pi = vec![BigInt::zero(); m];
        for (row, &basic) in self.adj.iter().zip(&self.basis) {
            crate::check_cancelled()?;
            let cb = &costs[basic];
            if cb.is_zero() {
                continue;
            }
            if cb.is_one() {
                for (dst, entry) in pi.iter_mut().zip(row) {
                    if !entry.is_zero() {
                        *dst += entry;
                        check_bigint(dst, limits)?;
                    }
                }
            } else if *cb == -BigInt::one() {
                for (dst, entry) in pi.iter_mut().zip(row) {
                    if !entry.is_zero() {
                        *dst -= entry;
                        check_bigint(dst, limits)?;
                    }
                }
            } else {
                for (dst, entry) in pi.iter_mut().zip(row) {
                    if !entry.is_zero() {
                        *dst += cb * entry;
                        check_bigint(dst, limits)?;
                    }
                }
            }
        }
        Ok(pi)
    }

    fn ftran(
        &self,
        col: &SparseColumn,
        limits: LinearProgramLimits,
    ) -> Result<Vec<BigInt>, LinearProgramError> {
        let m = self.adj.len();
        let mut u = vec![BigInt::zero(); m];
        for (row_idx, adj_row) in self.adj.iter().enumerate() {
            crate::check_cancelled()?;
            let mut acc = BigInt::zero();
            for &(k, ref a_val) in col {
                let entry = &adj_row[k];
                if !entry.is_zero() {
                    acc += entry * a_val;
                }
            }
            check_bigint(&acc, limits)?;
            u[row_idx] = acc;
        }
        Ok(u)
    }

    fn row_dot(&self, row_idx: usize, col: &SparseColumn) -> BigInt {
        let adj_row = &self.adj[row_idx];
        let mut acc = BigInt::zero();
        for &(k, ref a_val) in col {
            let entry = &adj_row[k];
            if !entry.is_zero() {
                acc += entry * a_val;
            }
        }
        acc
    }

    fn pivot(
        &mut self,
        leaving_row: usize,
        entering_col: usize,
        u: &[BigInt],
        limits: LinearProgramLimits,
        pivots: &mut usize,
    ) -> Result<(), LinearProgramError> {
        if *pivots >= limits.max_pivots {
            return Err(resource_error(
                LinearProgramResource::Pivots,
                limits.max_pivots,
            ));
        }
        self.pivot_unrestricted(leaving_row, entering_col, u, limits)?;
        for val in &self.xb {
            if val.is_negative() {
                return Err(LinearProgramError::InvariantViolation(
                    "simplex pivot lost primal feasibility",
                ));
            }
        }
        *pivots += 1;
        Ok(())
    }

    fn pivot_unrestricted(
        &mut self,
        leaving_row: usize,
        entering_col: usize,
        u: &[BigInt],
        limits: LinearProgramLimits,
    ) -> Result<(), LinearProgramError> {
        let u_r = &u[leaving_row];
        if u_r.is_zero() {
            return Err(LinearProgramError::InvariantViolation(
                "zero pivot selected",
            ));
        }
        let sign_neg = u_r.is_negative();
        let new_det = u_r.abs();
        check_bigint(&new_det, limits)?;
        let old_det = self.det.clone();
        let same_det = new_det == old_det;

        if sign_neg {
            for entry in &mut self.adj[leaving_row] {
                *entry = -std::mem::take(entry);
            }
            self.xb[leaving_row] = -std::mem::take(&mut self.xb[leaving_row]);
        }
        let pivot_adj: Vec<(usize, BigInt)> = self.adj[leaving_row]
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_zero())
            .map(|(k, v)| (k, v.clone()))
            .collect();
        let pivot_xb = self.xb[leaving_row].clone();

        for row_idx in 0..self.adj.len() {
            crate::check_cancelled()?;
            if row_idx == leaving_row {
                continue;
            }
            let u_i = &u[row_idx];
            if u_i.is_zero() && same_det {
                continue;
            }
            // Note: self.adj[leaving_row] and pivot_xb already carry `s = sign(u_r)`.
            // Thus s * (u_r * X_i - u_i * X_r_orig) = new_det * X_i - u_i * X_r_signed.
            let row = &mut self.adj[row_idx];
            if u_i.is_zero() {
                for entry in row.iter_mut() {
                    if !entry.is_zero() {
                        let numer = &new_det * &*entry;
                        *entry = exact_div(&numer, &old_det)?;
                        check_bigint(entry, limits)?;
                    }
                }
                if !self.xb[row_idx].is_zero() {
                    let numer = &new_det * &self.xb[row_idx];
                    self.xb[row_idx] = exact_div(&numer, &old_det)?;
                    check_bigint(&self.xb[row_idx], limits)?;
                }
            } else {
                if !same_det {
                    for entry in row.iter_mut() {
                        if !entry.is_zero() {
                            *entry = &new_det * &*entry;
                        }
                    }
                } else if !old_det.is_one() {
                    for entry in row.iter_mut() {
                        if !entry.is_zero() {
                            *entry = &old_det * &*entry;
                        }
                    }
                }
                for (k, p_val) in &pivot_adj {
                    row[*k] -= u_i * p_val;
                }
                if !old_det.is_one() {
                    for entry in row.iter_mut() {
                        if !entry.is_zero() {
                            *entry = exact_div(entry, &old_det)?;
                            check_bigint(entry, limits)?;
                        }
                    }
                } else {
                    for entry in row.iter() {
                        check_bigint(entry, limits)?;
                    }
                }
                let numer = &new_det * &self.xb[row_idx] - u_i * &pivot_xb;
                self.xb[row_idx] = exact_div(&numer, &old_det)?;
                check_bigint(&self.xb[row_idx], limits)?;
            }
        }

        self.det = new_det;
        self.basis[leaving_row] = entering_col;
        Ok(())
    }

    fn primal_point(
        &self,
        scaled: &ScaledModel,
        limits: LinearProgramLimits,
    ) -> Result<Vec<BigRational>, LinearProgramError> {
        let mut point = vec![BigRational::zero(); scaled.variable_count];
        for (val, &basic) in self.xb.iter().zip(&self.basis) {
            if basic < scaled.variable_count && !val.is_zero() {
                let q = BigRational::new(val.clone(), self.det.clone()) * &scaled.col_scales[basic]
                    / &scaled.rhs_scale;
                check_rational(&q, limits)?;
                point[basic] = q;
            }
        }
        Ok(point)
    }

    fn dual_multipliers(
        &self,
        costs: &[BigInt],
        row_signs: &[i8],
        limits: LinearProgramLimits,
    ) -> Result<Vec<BigRational>, LinearProgramError> {
        let pi = self.dual_vector(costs, limits)?;
        let mut dual = Vec::with_capacity(pi.len());
        for (entry, &sign) in pi.into_iter().zip(row_signs) {
            if entry.is_zero() {
                dual.push(BigRational::zero());
            } else {
                let signed = if sign < 0 { -entry } else { entry };
                let q = BigRational::new(signed, self.det.clone());
                check_rational(&q, limits)?;
                dual.push(q);
            }
        }
        Ok(dual)
    }

    fn improving_ray(
        &self,
        entering: usize,
        u: &[BigInt],
        scaled: &ScaledModel,
        limits: LinearProgramLimits,
    ) -> Result<Vec<BigRational>, LinearProgramError> {
        let mut ray = vec![BigRational::zero(); scaled.variable_count];
        ray[entering] = scaled.col_scales[entering].clone();
        check_rational(&ray[entering], limits)?;
        for (u_val, &basic) in u.iter().zip(&self.basis) {
            if basic < scaled.variable_count && !u_val.is_zero() {
                let q =
                    BigRational::new(-u_val.clone(), self.det.clone()) * &scaled.col_scales[basic];
                check_rational(&q, limits)?;
                ray[basic] = q;
            }
        }
        Ok(ray)
    }
}

impl DevexState {
    fn new(scaled: &ScaledModel, is_basic: &[bool], entering_limit: usize) -> Self {
        let m = scaled.constraint_count;
        let mut in_ref = vec![true; is_basic.len()];
        let all_art = is_basic[..entering_limit].iter().all(|&b| !b);
        if !all_art {
            for (flag, &basic) in in_ref.iter_mut().zip(is_basic) {
                *flag = !basic;
            }
        }
        let log2_weights = scaled.col_log2_norms[..entering_limit].to_vec();
        Self {
            in_ref,
            log2_weights,
            pivots_since_reset: 0,
            rectify_interval: (2 * m).max(MIN_RECTIFY_INTERVAL),
        }
    }

    fn reset(&mut self, scaled: &ScaledModel, is_basic: &[bool]) {
        for (flag, &basic) in self.in_ref.iter_mut().zip(is_basic) {
            *flag = !basic;
        }
        let n = self.log2_weights.len();
        self.log2_weights
            .copy_from_slice(&scaled.col_log2_norms[..n]);
        self.pivots_since_reset = 0;
    }

    fn select_entering(
        &self,
        state: &RevisedBasis,
        pi: &[BigInt],
        scaled: &ScaledModel,
        costs: &[BigInt],
        is_basic: &[bool],
        bland_mode: bool,
    ) -> Result<Option<usize>, LinearProgramError> {
        let mut best: Option<(usize, f64)> = None;
        for col in 0..self.log2_weights.len() {
            crate::check_cancelled()?;
            if is_basic[col] {
                continue;
            }
            let mut rc = if costs[col].is_zero() {
                BigInt::zero()
            } else {
                &state.det * &costs[col]
            };
            for &(row_idx, ref a_val) in &scaled.cols[col] {
                let pi_val = &pi[row_idx];
                if !pi_val.is_zero() {
                    rc -= pi_val * a_val;
                }
            }
            if rc.is_positive() {
                if bland_mode {
                    return Ok(Some(col));
                }
                let score = bigint_log2_abs(&rc) - self.log2_weights[col];
                if best.is_none_or(|(_, best_score)| score > best_score) {
                    best = Some((col, score));
                }
            }
        }
        Ok(best.map(|(col, _)| col))
    }

    fn update(
        &mut self,
        state: &RevisedBasis,
        scaled: &ScaledModel,
        is_basic: &[bool],
        leaving_row: usize,
        entering_col: usize,
        u: &[BigInt],
    ) {
        self.pivots_since_reset += 1;
        let log2_det = bigint_log2_abs(&state.det);
        let log2_ur = bigint_log2_abs(&u[leaving_row]);
        if !log2_det.is_finite() || !log2_ur.is_finite() {
            self.reset(scaled, is_basic);
            return;
        }
        let mut max_log2 = if self.in_ref[entering_col] {
            0.0_f64
        } else {
            f64::NEG_INFINITY
        };
        for (row_idx, &basic) in state.basis.iter().enumerate() {
            if self.in_ref[basic] && !u[row_idx].is_zero() {
                let term = bigint_log2_abs(&u[row_idx]) - log2_det;
                if term > max_log2 {
                    max_log2 = term;
                }
            }
        }
        let log2_gamma = if max_log2.is_finite() {
            let mut sum_sq = if self.in_ref[entering_col] {
                2.0_f64.powf(2.0 * (0.0 - max_log2))
            } else {
                0.0
            };
            for (row_idx, &basic) in state.basis.iter().enumerate() {
                if self.in_ref[basic] && !u[row_idx].is_zero() {
                    let diff = (bigint_log2_abs(&u[row_idx]) - log2_det) - max_log2;
                    if diff > -60.0 {
                        sum_sq += 2.0_f64.powf(2.0 * diff);
                    }
                }
            }
            max_log2 + 0.5 * sum_sq.log2()
        } else {
            0.0
        };

        let prev_weight = self.log2_weights[entering_col];
        if !log2_gamma.is_finite()
            || self.pivots_since_reset >= self.rectify_interval
            || (log2_gamma - prev_weight).abs() > DEVEX_RECTIFY_DRIFT_LOG2
        {
            self.reset(scaled, is_basic);
            return;
        }

        let adj_row = &state.adj[leaving_row];
        let row_max_bits = adj_row.iter().map(BigInt::bits).max().unwrap_or(0);
        if row_max_bits == 0 {
            return;
        }
        let row_shift_u64 = row_max_bits.saturating_sub(53);
        let row_shift = f64::from(i32::try_from(row_shift_u64).unwrap_or(i32::MAX));
        let rho: Vec<f64> = adj_row
            .iter()
            .map(|v| bigint_shifted_f64(v, row_shift_u64))
            .collect();
        let scale_offset = row_shift - log2_ur + log2_gamma;

        let entering_limit = self.log2_weights.len();
        for col in 0..entering_limit {
            if is_basic[col] || col == entering_col {
                continue;
            }
            let mut dot_val = 0.0_f64;
            for &(r, a) in &scaled.cols_f64[col] {
                dot_val += rho[r] * a;
            }
            let abs_dot = dot_val.abs();
            if abs_dot > 0.0 {
                let candidate = abs_dot.log2() + f64::from(scaled.col_shifts[col]) + scale_offset;
                if candidate.is_finite() && candidate > self.log2_weights[col] {
                    self.log2_weights[col] = candidate;
                }
            }
        }
        let leaving_col = state.basis[leaving_row];
        if leaving_col < entering_limit {
            let updated = (log2_gamma - (log2_ur - log2_det)).max(0.0);
            if updated.is_finite() {
                self.log2_weights[leaving_col] = updated;
            }
        }
    }
}

fn run_revised_simplex(
    state: &mut RevisedBasis,
    scaled: &ScaledModel,
    costs: &[BigInt],
    limits: LinearProgramLimits,
    pivots: &mut usize,
) -> Result<SimplexStop, LinearProgramError> {
    let mut is_basic = vec![false; costs.len()];
    for &col in &state.basis {
        is_basic[col] = true;
    }
    let mut devex = DevexState::new(scaled, &is_basic, scaled.variable_count);
    let bland_threshold = scaled.constraint_count.max(MIN_BLAND_STREAK);
    let mut degenerate_streak = 0usize;
    let mut bland_mode = false;

    loop {
        crate::check_cancelled()?;
        let pi = state.dual_vector(costs, limits)?;
        let Some(entering) =
            devex.select_entering(state, &pi, scaled, costs, &is_basic, bland_mode)?
        else {
            return Ok(SimplexStop::Optimal);
        };

        let u = state.ftran(&scaled.cols[entering], limits)?;
        let Some(leaving_row) = select_leaving(state, &u, bland_mode) else {
            return Ok(SimplexStop::Unbounded { entering });
        };

        let degenerate = state.xb[leaving_row].is_zero();
        if !bland_mode {
            devex.update(state, scaled, &is_basic, leaving_row, entering, &u);
        }
        let leaving_col = state.basis[leaving_row];
        state.pivot(leaving_row, entering, &u, limits, pivots)?;
        is_basic[leaving_col] = false;
        is_basic[entering] = true;

        if degenerate {
            degenerate_streak += 1;
            if degenerate_streak >= bland_threshold {
                bland_mode = true;
            }
        } else {
            degenerate_streak = 0;
            if bland_mode {
                bland_mode = false;
                devex.reset(scaled, &is_basic);
            }
        }
    }
}

fn select_leaving(state: &RevisedBasis, u: &[BigInt], bland_mode: bool) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (row_idx, u_i) in u.iter().enumerate() {
        if !u_i.is_positive() {
            continue;
        }
        let replace = match best {
            None => true,
            Some(cur) => {
                let lhs = &state.xb[row_idx] * &u[cur];
                let rhs = &state.xb[cur] * u_i;
                match lhs.cmp(&rhs) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => {
                        if bland_mode {
                            state.basis[row_idx] < state.basis[cur]
                        } else {
                            // Smaller pivot u_i yields a smaller next determinant |det(B')| = u_i.
                            match u_i.cmp(&u[cur]) {
                                std::cmp::Ordering::Less => true,
                                std::cmp::Ordering::Greater => false,
                                std::cmp::Ordering::Equal => {
                                    state.basis[row_idx] < state.basis[cur]
                                }
                            }
                        }
                    }
                }
            }
        };
        if replace {
            best = Some(row_idx);
        }
    }
    best
}

fn remove_artificial_basics(
    state: &mut RevisedBasis,
    scaled: &ScaledModel,
    limits: LinearProgramLimits,
    pivots: &mut usize,
) -> Result<(), LinearProgramError> {
    let n = scaled.variable_count;
    let mut is_basic = vec![false; n + scaled.constraint_count];
    for &col in &state.basis {
        is_basic[col] = true;
    }
    for row_idx in 0..state.basis.len() {
        crate::check_cancelled()?;
        if state.basis[row_idx] < n {
            continue;
        }
        if !state.xb[row_idx].is_zero() {
            return Err(LinearProgramError::InvariantViolation(
                "phase-I optimum retains a positive artificial variable",
            ));
        }
        let mut entering: Option<(usize, u64)> = None;
        for col in 0..n {
            crate::check_cancelled()?;
            if is_basic[col] {
                continue;
            }
            let entry = state.row_dot(row_idx, &scaled.cols[col]);
            if !entry.is_zero() {
                let bits = entry.bits();
                if entering.is_none_or(|(_, best_bits)| bits < best_bits) {
                    entering = Some((col, bits));
                }
            }
        }
        if let Some((col, _)) = entering {
            let u = state.ftran(&scaled.cols[col], limits)?;
            let old = state.basis[row_idx];
            state.pivot(row_idx, col, &u, limits, pivots)?;
            is_basic[old] = false;
            is_basic[col] = true;
        }
    }
    Ok(())
}

fn exact_div(numer: &BigInt, denom: &BigInt) -> Result<BigInt, LinearProgramError> {
    if denom.is_one() {
        return Ok(numer.clone());
    }
    let quot = numer / denom;
    debug_assert_eq!(&quot * denom, *numer);
    Ok(quot)
}

fn check_bigint(value: &BigInt, limits: LinearProgramLimits) -> Result<(), LinearProgramError> {
    if value.bits() > limits.max_coefficient_bits {
        Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::CoefficientBits,
            limit: limits.max_coefficient_bits,
        })
    } else {
        Ok(())
    }
}

fn bigint_gcd(a: &BigInt, b: &BigInt) -> Result<BigInt, LinearProgramError> {
    let mut x = a.abs();
    let mut y = b.abs();
    while !y.is_zero() {
        crate::check_cancelled()?;
        let r = &x % &y;
        x = y;
        y = r;
    }
    Ok(x)
}

fn bigint_lcm(
    a: &BigInt,
    b: &BigInt,
    limits: LinearProgramLimits,
) -> Result<BigInt, LinearProgramError> {
    if a.is_zero() || b.is_zero() {
        return Ok(BigInt::zero());
    }
    let g = bigint_gcd(a, b)?;
    let lcm = (a / &g) * b;
    check_bigint(&lcm, limits)?;
    Ok(lcm)
}

fn bigint_log2_abs(value: &BigInt) -> f64 {
    let bits = value.bits();
    if bits == 0 {
        return f64::NEG_INFINITY;
    }
    if bits <= 53 {
        return value.magnitude().to_f64().unwrap_or(1.0).log2();
    }
    let shift = bits - 53;
    let top = (value.magnitude() >> shift).to_f64().unwrap_or(1.0);
    top.log2() + f64::from(u32::try_from(shift).unwrap_or(u32::MAX))
}

fn bigint_shifted_f64(value: &BigInt, shift: u64) -> f64 {
    if value.is_zero() {
        return 0.0;
    }
    let mag = if shift == 0 {
        value.magnitude().to_f64().unwrap_or(0.0)
    } else {
        (value.magnitude() >> shift).to_f64().unwrap_or(0.0)
    };
    if value.is_negative() { -mag } else { mag }
}
