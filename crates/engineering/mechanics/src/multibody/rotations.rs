//! Exact rotations and the cross-product representation of so(3).

use std::array::from_fn;

use symrs::{Expr, SymbolicExprMatrix};

use super::scalar::{MechanicsError, MechanicsLimits, check_len, half, neg, prove_zero, sub, zero};

pub type Vector3 = [Expr; 3];
pub(super) type Matrix3 = [Vector3; 3];

/// An active right-handed rotation of real three-vectors.
#[derive(Clone, Debug)]
pub struct Rotation {
    rows: Matrix3,
}

impl Rotation {
    pub fn identity() -> Self {
        Self {
            rows: from_fn(|i| from_fn(|j| Expr::integer(i32::from(i == j)))),
        }
    }

    pub fn rx(angle: Expr) -> Self {
        Self::coordinate_axis(0, angle)
    }
    pub fn ry(angle: Expr) -> Self {
        Self::coordinate_axis(1, angle)
    }
    pub fn rz(angle: Expr) -> Self {
        Self::coordinate_axis(2, angle)
    }

    /// Verifies the supplied axis has unit length before applying Rodrigues' formula.
    pub fn rodrigues(
        axis: &Vector3,
        angle: Expr,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        limits.check(axis.iter().chain([&angle]))?;
        certify_unit(axis, limits)?;
        let rotation = Self::exp_unit_axis(axis, angle);
        limits.check(rotation.rows.iter().flatten())?;
        Ok(rotation)
    }

    /// Imports a 3×3 rotation only if orthogonality and determinant +1 are proved.
    pub fn try_from_matrix(
        matrix: &SymbolicExprMatrix,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        let rows = matrix3(matrix)?;
        limits.check(rows.iter().flatten())?;
        for i in 0..3 {
            for j in i..3 {
                if !prove_zero(
                    &sub(dot(&rows[i], &rows[j]), Expr::integer(i32::from(i == j))),
                    limits,
                )? {
                    return Err(MechanicsError::Unverified("rotation orthogonality"));
                }
            }
        }
        if !prove_zero(
            &sub(dot(&rows[0], &cross(&rows[1], &rows[2])), Expr::integer(1)),
            limits,
        )? {
            return Err(MechanicsError::Unverified("rotation determinant +1"));
        }
        Ok(Self { rows })
    }

    pub fn matrix(&self) -> Result<SymbolicExprMatrix, MechanicsError> {
        matrix_to_expr(&self.rows)
    }

    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            rows: matmul(&self.rows, &rhs.rows),
        }
    }

    pub fn inverse(&self) -> Self {
        Self {
            rows: transpose(&self.rows),
        }
    }

    pub fn apply(&self, vector: &Vector3) -> Vector3 {
        matvec(&self.rows, vector)
    }

    pub(super) fn coefficients(&self) -> &Matrix3 {
        &self.rows
    }

    pub(super) fn exp_unit_axis(axis: &Vector3, angle: Expr) -> Self {
        let (sine, cosine) = sin_cos(angle);
        let skew = hat_rows(axis);
        let one_minus_cos = sub(Expr::integer(1), cosine.clone());
        Self {
            rows: from_fn(|i| {
                from_fn(|j| {
                    Expr::add([
                        Expr::mul([cosine.clone(), Expr::integer(i32::from(i == j))]),
                        Expr::mul([sine.clone(), skew[i][j].clone()]),
                        Expr::mul([one_minus_cos.clone(), axis[i].clone(), axis[j].clone()]),
                    ])
                })
            }),
        }
    }

    pub(super) fn from_unit_quaternion(w: &Expr, vector: &Vector3) -> Self {
        let skew = hat_rows(vector);
        let norm = dot(vector, vector);
        Self {
            rows: from_fn(|i| {
                from_fn(|j| {
                    Expr::add([
                        Expr::mul([
                            sub(
                                Expr::integer(1),
                                Expr::mul([Expr::integer(2), norm.clone()]),
                            ),
                            Expr::integer(i32::from(i == j)),
                        ]),
                        Expr::mul([Expr::integer(2), vector[i].clone(), vector[j].clone()]),
                        Expr::mul([Expr::integer(2), w.clone(), skew[i][j].clone()]),
                    ])
                })
            }),
        }
    }

    fn coordinate_axis(index: usize, angle: Expr) -> Self {
        let axis = from_fn(|i| Expr::integer(i32::from(i == index)));
        Self::exp_unit_axis(&axis, angle)
    }
}

pub fn so3_hat(vector: &Vector3) -> Result<SymbolicExprMatrix, MechanicsError> {
    matrix_to_expr(&hat_rows(vector))
}

pub fn so3_vee(
    matrix: &SymbolicExprMatrix,
    limits: MechanicsLimits,
) -> Result<Vector3, MechanicsError> {
    let rows = matrix3(matrix)?;
    for i in 0..3 {
        for j in i..3 {
            if !prove_zero(&Expr::add([rows[i][j].clone(), rows[j][i].clone()]), limits)? {
                return Err(MechanicsError::Unverified("so(3) skew symmetry"));
            }
        }
    }
    Ok(skew_vector(&rows))
}

pub(super) fn certify_unit(
    vector: &Vector3,
    limits: MechanicsLimits,
) -> Result<(), MechanicsError> {
    if !prove_zero(&sub(dot(vector, vector), Expr::integer(1)), limits)? {
        return Err(MechanicsError::Unverified("unit axis"));
    }
    Ok(())
}

pub(super) fn sin_cos(angle: Expr) -> (Expr, Expr) {
    if zero(&angle) {
        let restrictions = angle.domain_conditions();
        (
            Expr::integer(0).with_conditions(restrictions.iter().cloned()),
            Expr::integer(1).with_conditions(restrictions.iter().cloned()),
        )
    } else {
        (
            Expr::apply("sin", [angle.clone()]),
            Expr::apply("cos", [angle]),
        )
    }
}

pub(super) fn hat_rows([x, y, z]: &Vector3) -> Matrix3 {
    [
        [Expr::integer(0), neg(z.clone()), y.clone()],
        [z.clone(), Expr::integer(0), neg(x.clone())],
        [neg(y.clone()), x.clone(), Expr::integer(0)],
    ]
}

pub(super) fn skew_vector(rows: &Matrix3) -> Vector3 {
    from_fn(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        half(sub(rows[k][j].clone(), rows[j][k].clone()))
    })
}

pub(super) fn matrix3(matrix: &SymbolicExprMatrix) -> Result<Matrix3, MechanicsError> {
    check_len("3×3 matrix rows", 3, matrix.rows())?;
    check_len("3×3 matrix columns", 3, matrix.columns())?;
    let mut rows = from_fn(|_| zeros());
    for (i, row) in rows.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = matrix.entry(i, j)?;
        }
    }
    Ok(rows)
}

pub(super) fn matrix_to_expr(rows: &Matrix3) -> Result<SymbolicExprMatrix, MechanicsError> {
    Ok(SymbolicExprMatrix::from_rows(
        rows.iter().map(|row| row.to_vec()).collect(),
    )?)
}

pub(super) fn transpose(rows: &Matrix3) -> Matrix3 {
    from_fn(|i| from_fn(|j| rows[j][i].clone()))
}
pub(super) fn matmul(left: &Matrix3, right: &Matrix3) -> Matrix3 {
    let columns = transpose(right);
    from_fn(|i| from_fn(|j| dot(&left[i], &columns[j])))
}
pub(super) fn matvec(matrix: &Matrix3, vector: &Vector3) -> Vector3 {
    from_fn(|i| dot(&matrix[i], vector))
}
pub(super) fn dot(left: &Vector3, right: &Vector3) -> Expr {
    Expr::add(
        left.iter()
            .zip(right)
            .map(|(a, b)| Expr::mul([a.clone(), b.clone()])),
    )
}
pub(super) fn cross(a: &Vector3, b: &Vector3) -> Vector3 {
    from_fn(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        sub(
            Expr::mul([a[j].clone(), b[k].clone()]),
            Expr::mul([a[k].clone(), b[j].clone()]),
        )
    })
}
pub(super) fn zeros() -> Vector3 {
    from_fn(|_| Expr::integer(0))
}
pub(super) fn plus(a: &Vector3, b: &Vector3) -> Vector3 {
    from_fn(|i| Expr::add([a[i].clone(), b[i].clone()]))
}
pub(super) fn minus(a: &Vector3, b: &Vector3) -> Vector3 {
    from_fn(|i| sub(a[i].clone(), b[i].clone()))
}
pub(super) fn scale(vector: &Vector3, factor: &Expr) -> Vector3 {
    from_fn(|i| Expr::mul([vector[i].clone(), factor.clone()]))
}
