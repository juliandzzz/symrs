//! Closed-form planar chain and Z-Y-Z spherical-wrist inverse kinematics.

use num_traits::{One, Signed};
use symrs::math::{REAL_POSITIVE_DOMAIN_PREDICATE, principal_real_arctan2, real_arccos};
use symrs::simplification::trigsimp;
use symrs::{DomainCondition, Expr, expr::ExactConstant};

use super::rotations::{Rotation, sin_cos};
use super::scalar::{
    MechanicsError, MechanicsLimits, half, neg, prove_zero, sqrt, square, sub, zero,
};

/// Sign of the middle joint angle in the selected principal branch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IkBranch {
    Positive,
    Negative,
}

/// Solves an all-revolute planar 2R arm with both links along +x at home.
/// Symbolic answers retain real reachability and atan2 chart conditions.
/// At the folded origin with equal links, selects the representative with shoulder angle zero.
pub fn planar_2r_inverse_kinematics(
    [x, y]: [Expr; 2],
    [l1, l2]: [Expr; 2],
    branch: IkBranch,
    limits: MechanicsLimits,
) -> Result<[Expr; 2], MechanicsError> {
    limits.check([&x, &y, &l1, &l2])?;
    let l1 = positive_length(l1)?;
    let l2 = positive_length(l2)?;
    let radius = Expr::add([square(&x), square(&y)]);
    let numerator = sub(radius.clone(), Expr::add([square(&l1), square(&l2)]));
    let inv = Expr::pow(Expr::mul([Expr::integer(2), l1.clone(), l2.clone()]), -1)?;
    let cosine = Expr::mul([numerator, inv]);
    if cosine
        .as_rational()
        .is_some_and(|c| c.abs() > num_rational::BigRational::one())
    {
        return Err(MechanicsError::Unreachable);
    }
    if zero(&radius) {
        let length_difference = sub(l1, l2);
        if !prove_zero(&length_difference, limits)? {
            return Err(MechanicsError::SingularIk);
        }
        let domain = || {
            radius
                .domain_conditions()
                .iter()
                .chain(length_difference.domain_conditions())
                .cloned()
        };
        let result = [
            Expr::integer(0).with_conditions(domain()),
            branch
                .orient(Expr::exact_constant(ExactConstant::Pi))
                .with_conditions(domain()),
        ];
        limits.check(&result)?;
        return Ok(result);
    }
    let sine = branch.orient(sqrt(sub(Expr::integer(1), square(&cosine)))?);
    let elbow = branch.orient(principal_acos(cosine.clone()));
    let arm_angle = principal_real_arctan2(x, y);
    let elbow_offset = principal_real_arctan2(
        Expr::add([l1, Expr::mul([l2.clone(), cosine])]),
        Expr::mul([l2, sine]),
    );
    let result = [sub(arm_angle, elbow_offset), elbow];
    limits.check(&result)?;
    Ok(result)
}

/// Solves a planar 3R pose `[x, y, orientation]` by removing the third link first.
pub fn planar_3r_inverse_kinematics(
    [x, y, orientation]: [Expr; 3],
    [l1, l2, l3]: [Expr; 3],
    branch: IkBranch,
    limits: MechanicsLimits,
) -> Result<[Expr; 3], MechanicsError> {
    limits.check([&x, &y, &orientation, &l3])?;
    let l3 = positive_length(l3)?;
    let (sine, cosine) = sin_cos(orientation.clone());
    let center = [
        sub(x, Expr::mul([l3.clone(), cosine])),
        sub(y, Expr::mul([l3, sine])),
    ];
    let [first, second] = planar_2r_inverse_kinematics(center, [l1, l2], branch, limits)?;
    let third = sub(orientation, Expr::add([first.clone(), second.clone()]));
    limits.check([&third])?;
    Ok([first, second, third])
}

/// Solves `Rz(α) Ry(β) Rz(γ)`. On a known polar singularity, chooses γ = 0.
pub fn spherical_wrist_inverse_kinematics(
    rotation: &Rotation,
    branch: IkBranch,
    limits: MechanicsLimits,
) -> Result<[Expr; 3], MechanicsError> {
    let r = rotation.coefficients();
    limits.check(r.iter().flatten())?;
    let last = trigsimp(&r[2][2]);
    let middle = branch.orient(principal_acos(last.clone()));
    let result = if last.as_rational().is_some_and(|c| c.abs().is_one()) {
        let first = principal_real_arctan2(
            trigsimp(&Expr::mul([last.clone(), r[0][0].clone()])),
            trigsimp(&Expr::mul([last, r[1][0].clone()])),
        );
        [first, middle, Expr::integer(0)]
    } else {
        let first = principal_real_arctan2(
            branch.orient(r[0][2].clone()),
            branch.orient(r[1][2].clone()),
        );
        let third = principal_real_arctan2(
            branch.orient(neg(r[2][0].clone())),
            branch.orient(r[2][1].clone()),
        );
        [first, middle, third]
    };
    limits.check(&result)?;
    Ok(result)
}

impl IkBranch {
    fn orient(self, expression: Expr) -> Expr {
        match self {
            Self::Positive => expression,
            Self::Negative => neg(expression),
        }
    }
}

fn positive_length(expr: Expr) -> Result<Expr, MechanicsError> {
    match expr.as_rational() {
        Some(value) if !value.is_positive() => Err(MechanicsError::InvalidLength),
        Some(_) => Ok(expr),
        None => Ok(expr.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [expr.clone()],
        ))),
    }
}

fn principal_acos(expr: Expr) -> Expr {
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let result = if zero(&expr) {
        half(pi)
    } else if let Some(value) = expr.as_rational().filter(|v| v.abs().is_one()) {
        if value.is_positive() {
            Expr::integer(0)
        } else {
            pi
        }
    } else {
        return real_arccos(expr);
    };
    result.with_conditions(expr.domain_conditions().iter().cloned())
}
