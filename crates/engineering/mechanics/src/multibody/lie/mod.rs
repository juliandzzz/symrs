//! Branchless numerical charts and right-trivialized derivatives for rigid motion.

use std::array::from_fn;

use symrs::{
    Expr, Symbol, check_cancelled,
    numerics::eval_engine::stage::{StageInput, StageProgram},
};
use symrs_sparse_ad::ad::sparse_jacobian;

use super::rotations::{
    Matrix3, Rotation, Vector3, dot, hat_rows, matmul, matvec, scale, skew_vector, transpose, zeros,
};
use super::scalar::{half, square, value};

/// Stage-major binary64 kernels. Rotations are active, right-handed and row-major.
/// Each call compiles one stage body, independent of the number of stages.
/// Use [`StageProgram::emit_c`] or [`StageProgram::emit_rust`] for standalone source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LieGroup {
    /// Rotation matrix, with rotation-vector coordinates in radians.
    So3,
    /// Nine rotation entries then world translation; twists are angular then linear.
    Se3,
    /// Hamilton `(w,x,y,z)` representing a rotation, with the same full-angle tangent as SO(3).
    UnitQuaternion,
}

impl LieGroup {
    #[must_use]
    pub const fn storage_dimension(self) -> usize {
        match self {
            Self::So3 => 9,
            Self::Se3 => 12,
            Self::UnitQuaternion => 4,
        }
    }

    #[must_use]
    pub const fn tangent_dimension(self) -> usize {
        match self {
            Self::So3 | Self::UnitQuaternion => 3,
            Self::Se3 => 6,
        }
    }

    /// For each tangent ξ, return `Exp(ξ)` then row-major Jᵣ such that
    /// `Exp(ξ+d) = Exp(ξ) Exp(Jᵣ d) + O(‖d‖²)`.
    pub fn exp(self, stages: usize) -> Result<StageProgram, String> {
        let vars = coordinates(self.tangent_dimension());
        let omega = from_fn(|i| value(&vars[i]));
        let terms = RotationTerms::new(&omega);
        let (real, vector) = terms.quaternion(&omega);
        let mut out: Vec<_> = match self {
            Self::UnitQuaternion => [real].into_iter().chain(vector).collect(),
            Self::So3 | Self::Se3 => Rotation::from_unit_quaternion(&real, &vector)
                .coefficients()
                .iter()
                .flatten()
                .cloned()
                .collect(),
        };
        let right = terms.right_jacobian(&omega);
        let coupling = (self == Self::Se3).then(|| {
            let linear = from_fn(|i| value(&vars[3 + i]));
            out.extend(matvec(&transpose(&right), &linear));
            terms.coupling(&omega, &linear)
        });
        append_jacobian(&mut out, &right, coupling);
        compile(&vars, &out, stages)
    }

    /// For each group element g, return the principal `Log(g)` then the row-major
    /// derivative of `Log(g Exp(d))` at zero, i.e. Jᵣ⁻¹. Inputs must be group elements.
    /// Quaternion signs are identified. At the π cut the returned derivative is the
    /// local continuation on the selected sheet, not a derivative across the cut.
    pub fn log(self, stages: usize) -> Result<StageProgram, String> {
        let vars = coordinates(self.storage_dimension());
        let q = match self {
            Self::UnitQuaternion => from_fn(|i| value(&vars[i])),
            Self::So3 | Self::Se3 => quaternion_column(&rotation(&vars)),
        };
        let omega = rotation_vector(q);
        let terms = RotationTerms::new(&omega);
        let inverse = terms.right_inverse(&omega);
        let mut out = omega.to_vec();
        let coupling = (self == Self::Se3).then(|| {
            let position = from_fn(|i| value(&vars[9 + i]));
            let linear = matvec(&transpose(&inverse), &position);
            let block = terms.coupling(&omega, &linear);
            out.extend(linear);
            matmul(&matmul(&inverse, &block), &inverse).map(|row| row.map(|x| -x))
        });
        append_jacobian(&mut out, &inverse, coupling);
        compile(&vars, &out, stages)
    }

    /// Compile residuals followed by the row-major derivative of `f(g Exp(d), p)`
    /// at d=0. Each input row lists the group coordinates first, then any parameters.
    /// Parameters are held fixed and need not be differentiated.
    pub fn linearize(
        self,
        variables: &[Symbol],
        residuals: &[Expr],
        stages: usize,
    ) -> Result<StageProgram, String> {
        let state = variables
            .get(..self.storage_dimension())
            .ok_or("missing group coordinates")?;
        let width = self.tangent_dimension();
        let count = residuals
            .len()
            .checked_mul(width + 1)
            .ok_or("linearization size overflow")?;
        let mut out = Vec::new();
        out.try_reserve_exact(count).map_err(|e| e.to_string())?;
        out.extend_from_slice(residuals);
        let lift = self.right_lift(state);
        let ambient = sparse_jacobian(residuals, state).map_err(|e| e.to_string())?;
        let columns = ambient.pattern().column_indices();
        for row in ambient.pattern().row_offsets().windows(2) {
            check_cancelled().map_err(|e| e.to_string())?;
            let start = out.len();
            out.extend((0..width).map(|_| Expr::integer(0)));
            for (&column, derivative) in columns[row[0]..row[1]]
                .iter()
                .zip(&ambient.values()[row[0]..row[1]])
            {
                for (entry, direction) in out[start..].iter_mut().zip(&lift[column]) {
                    *entry += derivative * direction;
                }
            }
        }
        compile(variables, &out, stages)
    }

    fn right_lift(self, state: &[Symbol]) -> Vec<Vec<Expr>> {
        if self == Self::UnitQuaternion {
            let w = value(&state[0]);
            let v = from_fn(|i| value(&state[1 + i]));
            let mut rows = vec![v.each_ref().map(|x| half(-x)).to_vec()];
            for (i, mut row) in hat_rows(&v).into_iter().enumerate() {
                row[i] += &w;
                rows.push(row.map(half).to_vec());
            }
            return rows;
        }
        // Row r of R[δ]× is r×δ. A body displacement contributes Rδ to translation.
        let r = rotation(state);
        let mut rows: Vec<_> = r
            .iter()
            .flat_map(hat_rows)
            .map(|row| row.to_vec())
            .collect();
        if self == Self::Se3 {
            for row in &mut rows {
                row.extend(zeros());
            }
            rows.extend(r.map(|row| [zeros(), row].concat()));
        }
        rows
    }
}

fn coordinates(n: usize) -> Vec<Symbol> {
    (0..n).map(|i| Symbol::new(format!("g{i}"))).collect()
}

fn compile(vars: &[Symbol], out: &[Expr], stages: usize) -> Result<StageProgram, String> {
    let mut inputs = Vec::new();
    inputs
        .try_reserve_exact(vars.len())
        .map_err(|e| e.to_string())?;
    inputs.extend((0..vars.len()).map(|offset| StageInput {
        offset,
        stride: vars.len(),
    }));
    StageProgram::compile(vars, out, &inputs, stages)
}

fn rotation(state: &[Symbol]) -> Matrix3 {
    from_fn(|i| from_fn(|j| value(&state[3 * i + j])))
}

fn append_jacobian(out: &mut Vec<Expr>, diagonal: &Matrix3, coupling: Option<Matrix3>) {
    if let Some(lower) = coupling {
        for row in diagonal {
            out.extend_from_slice(row);
            out.extend(zeros());
        }
        for (left, right) in lower.into_iter().zip(diagonal) {
            out.extend(left);
            out.extend_from_slice(right);
        }
    } else {
        out.extend(diagonal.iter().flatten().cloned());
    }
}

fn identity_plus(omega: &Vector3, skew: &Expr, quadratic: &Expr) -> Matrix3 {
    let hat = hat_rows(omega);
    let squared = matmul(&hat, &hat);
    from_fn(|i| from_fn(|j| i64::from(i == j) + skew * &hat[i][j] + quadratic * &squared[i][j]))
}

/// For K=[ω]×, Jᵣ = I − bK + cK²; db and dc differentiate along ω·dω.
struct RotationTerms {
    real: Expr,
    half_sinc: Expr,
    b: Expr,
    c: Expr,
    db: Expr,
    dc: Expr,
}

impl RotationTerms {
    fn new(omega: &Vector3) -> Self {
        let band = TaylorBand::new(dot(omega, omega), 16);
        let angle = half(band.radius());
        let real = Expr::apply("cos", [angle.clone()]);
        let h = half(Expr::apply("sin", [angle.clone()]) * reciprocal(angle));
        let b = 2 * square(&h);
        let a = 2 * &real * &h;
        let inv = band.inverse_square();
        let c = (1 - &a) * &inv;
        let db = (&a - 2 * &b) * &inv;
        let dc = (&b - 3 * &c) * inv;

        // Through degree six the first omitted terms at θ=1/2 are below 2e−18.
        let quarter = half(half(band.small.clone()));
        let half_sinc = band.blend(half(series(&quarter, |k| inverse_factorial(2 * k + 1))), h);
        Self {
            real: band.blend(series(&quarter, |k| inverse_factorial(2 * k)), real),
            b: 2 * square(&half_sinc),
            half_sinc,
            c: band.interpolate(|k| inverse_factorial(2 * k + 3), c),
            db: band.interpolate(|k| -2 * (k + 1) * inverse_factorial(2 * k + 4), db),
            dc: band.interpolate(|k| -2 * (k + 1) * inverse_factorial(2 * k + 5), dc),
        }
    }

    fn quaternion(&self, omega: &Vector3) -> (Expr, Vector3) {
        (self.real.clone(), scale(omega, &self.half_sinc))
    }

    fn right_jacobian(&self, omega: &Vector3) -> Matrix3 {
        identity_plus(omega, &-&self.b, &self.c)
    }

    fn right_inverse(&self, omega: &Vector3) -> Matrix3 {
        // a² + θ²b² = 2b. This form avoids both 1−(θ/2)cot(θ/2) at zero and sin θ at π.
        let a = 2 * &self.real * &self.half_sinc;
        let d = half((square(&self.b) - a * &self.c) * reciprocal(self.b.clone()));
        identity_plus(omega, &half(Expr::integer(1)), &d)
    }

    fn coupling(&self, omega: &Vector3, linear: &Vector3) -> Matrix3 {
        // ad_(ω,v) is block triangular with [ω]× on both diagonals. The lower
        // block of its analytic Jᵣ is the Fréchet derivative D Jᵣ(ω)[v].
        let k = hat_rows(omega);
        let l = hat_rows(linear);
        let kk = matmul(&k, &k);
        let kl = matmul(&k, &l);
        let radial = dot(omega, linear);
        from_fn(|i| {
            from_fn(|j| {
                -&self.b * &l[i][j]
                    + &self.c * (&kl[i][j] + &kl[j][i])
                    + &radial * (&self.dc * &kk[i][j] - &self.db * &k[i][j])
            })
        })
    }
}

// 4qqᵀ is linear in R. Select a whole column with 4qᵢ² ≥ 1/2; if the first
// three fail the last is safe by the trace. No divisions by a vanishing chart.
fn quaternion_column(r: &Matrix3) -> [Expr; 4] {
    let trace = &r[0][0] + &r[1][1] + &r[2][2];
    let skew = skew_vector(r);
    let rows: [[Expr; 4]; 4] = from_fn(|i| {
        from_fn(|j| match (i, j) {
            (0, 0) => 1 + &trace,
            (0, k) | (k, 0) => 2 * &skew[k - 1],
            _ if i == j => 1 - &trace + 2 * &r[i - 1][i - 1],
            _ => &r[i - 1][j - 1] + &r[j - 1][i - 1],
        })
    });
    (0..3).rev().fold(rows[3].clone(), |next, i| {
        let select = half(1 + sign(&rows[i][i] - half(Expr::integer(1))));
        from_fn(|j| &select * &rows[i][j] + (1 - &select) * &next[j])
    })
}

fn sign(x: Expr) -> Expr {
    Expr::apply("copysign", [Expr::integer(1), x])
}

fn rotation_vector([w, x, y, z]: [Expr; 4]) -> Vector3 {
    let vector = [x, y, z];
    let norm = Expr::apply("sqrt", [square(&w) + dot(&vector, &vector)]);
    let hemisphere = sign(w.clone());
    // The stereographic radius is tan(θ/4) ∈ [0,1] for either quaternion sign.
    let denom = norm + &hemisphere * w;
    let u = scale(&vector, &(hemisphere * reciprocal(denom)));
    let band = TaylorBand::new(dot(&u, &u), 1024);
    let radius = band.radius();
    let direct = Expr::arctan(radius.clone()) * reciprocal(radius);
    let factor = band.interpolate(
        |k| Expr::rational(1, 2 * k + 1).expect("odd denominator"),
        direct,
    );
    scale(&u, &(4 * factor))
}

/// C² blend on [1/n, 4/n]. Clamp each argument on its inactive side so
/// eager SIMD evaluation never executes 0/0 or extrapolates a growing series.
struct TaylorBand {
    small: Expr,
    regular: Expr,
    weight: Expr,
}

impl TaylorBand {
    fn new(x: Expr, n: i64) -> Self {
        let small = Expr::apply(
            "Min",
            [x.clone(), Expr::rational(4, n).expect("positive n")],
        );
        let regular = Expr::apply("Max", [x, Expr::rational(1, n).expect("positive n")]);
        let ramp = (n * &small - 1) * Expr::rational(1, 3).expect("fixed denominator");
        let t = Expr::apply("Max", [Expr::integer(0), ramp]);
        let weight = square(&t) * &t * (10 + &t * (6 * &t - 15));
        Self {
            small,
            regular,
            weight,
        }
    }

    fn radius(&self) -> Expr {
        Expr::apply("sqrt", [self.regular.clone()])
    }

    fn inverse_square(&self) -> Expr {
        reciprocal(self.regular.clone())
    }

    fn interpolate(&self, coefficient: impl Fn(i64) -> Expr, direct: Expr) -> Expr {
        self.blend(series(&self.small, coefficient), direct)
    }

    fn blend(&self, small: Expr, direct: Expr) -> Expr {
        (1 - &self.weight) * small + &self.weight * direct
    }
}

// All denominators are positive on the chart: regularized radii, ‖q‖+|w|,
// or b ≥ 2/π² in the principal log. Keep the reciprocal as one stage op
// instead of replicating symbolic guards through the entire matrix DAG.
// StageProgram rejects nonfinite reciprocals, including the zero quaternion.
fn reciprocal(x: Expr) -> Expr {
    Expr::apply("real_power", [x, Expr::integer(-1)])
}

fn series(x: &Expr, coefficient: impl Fn(i64) -> Expr) -> Expr {
    (0..=6)
        .rev()
        .fold(Expr::integer(0), |sum, k| coefficient(k) - x * sum)
}

fn inverse_factorial(n: i64) -> Expr {
    Expr::rational(1, (1..=n).product::<i64>()).expect("fixed Taylor coefficients through 17!")
}

#[cfg(test)]
mod tests;
