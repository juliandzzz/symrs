use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::{Expr, ExprView};

#[derive(Clone, Copy, Eq, PartialEq)]
enum BasicTrigFunction {
    Cos,
    Sin,
}

/// A deliberately closed recognizer for the four signed cos(x) ± sin(x)
/// identities. It accepts only a symbol argument and exact unit coefficients;
/// each shifted cosine differs from its matching sum by the positive factor
/// sqrt(2). No general trigonometric rewriting is attempted.
pub(super) fn real_nonnegative_trig_form(expression: &Expr) -> Option<(Expr, i8, i8)> {
    match expression.view() {
        ExprView::Add(terms) if terms.len() == 2 => {
            let mut cosine = None;
            let mut sine = None;
            for term in terms {
                let (function, sign, argument) = basic_trig_term(term)?;
                let slot = match function {
                    BasicTrigFunction::Cos => &mut cosine,
                    BasicTrigFunction::Sin => &mut sine,
                };
                if slot.replace((sign, argument)).is_some() {
                    return None;
                }
            }
            let (cosine_sign, cosine_argument) = cosine?;
            let (sine_sign, sine_argument) = sine?;
            if cosine_argument != sine_argument {
                return None;
            }
            Some((cosine_argument, cosine_sign, sine_sign))
        }
        ExprView::Function { function, args } if function.name() == "cos" && args.len() == 1 => {
            let ExprView::Add(terms) = args[0].view() else {
                return None;
            };
            if terms.len() != 2 {
                return None;
            }
            let mut argument = None;
            let mut offset = None;
            for term in terms {
                if let Some(numerator) = pi_quarter_multiple(term) {
                    if offset.replace(numerator).is_some() {
                        return None;
                    }
                } else if matches!(term.view(), ExprView::Symbol(_)) {
                    if argument.replace(term.clone()).is_some() {
                        return None;
                    }
                } else {
                    return None;
                }
            }
            let (cosine_sign, sine_sign) = match offset? {
                -1 => (1, 1),
                1 => (1, -1),
                -3 => (-1, 1),
                3 => (-1, -1),
                _ => return None,
            };
            Some((argument?, cosine_sign, sine_sign))
        }
        _ => None,
    }
}

fn basic_trig_term(expression: &Expr) -> Option<(BasicTrigFunction, i8, Expr)> {
    if let Some((function, argument)) = basic_trig_function(expression) {
        return Some((function, 1, argument));
    }
    let ExprView::Mul(factors) = expression.view() else {
        return None;
    };
    if factors.len() > 4 {
        return None;
    }
    if factors.len() != 2 {
        return None;
    }
    let mut sign = None;
    let mut trig_function = None;
    for factor in factors {
        if factor.as_rational().is_some() {
            let coefficient = if factor == &Expr::integer(1) {
                1
            } else if factor == &Expr::integer(-1) {
                -1
            } else {
                return None;
            };
            if sign.replace(coefficient).is_some() {
                return None;
            }
        } else if trig_function
            .replace(basic_trig_function(factor)?)
            .is_some()
        {
            return None;
        }
    }
    let (function, argument) = trig_function?;
    Some((function, sign?, argument))
}

fn basic_trig_function(expression: &Expr) -> Option<(BasicTrigFunction, Expr)> {
    let ExprView::Function { function, args } = expression.view() else {
        return None;
    };
    if args.len() != 1 || !matches!(args[0].view(), ExprView::Symbol(_)) {
        return None;
    }
    let function = match function.name() {
        "cos" => BasicTrigFunction::Cos,
        "sin" => BasicTrigFunction::Sin,
        _ => return None,
    };
    Some((function, args[0].clone()))
}

fn pi_quarter_multiple(expression: &Expr) -> Option<i8> {
    let ExprView::Mul(factors) = expression.view() else {
        return None;
    };
    if factors.len() != 2 {
        return None;
    }
    let mut contains_pi = false;
    let mut coefficient = None;
    for factor in factors {
        if is_pi_constant(factor) {
            if contains_pi {
                return None;
            }
            contains_pi = true;
        } else if factor.as_rational().is_some() {
            if coefficient.replace(factor.clone()).is_some() {
                return None;
            }
        } else {
            return None;
        }
    }
    if !contains_pi {
        return None;
    }
    let coefficient = coefficient?;
    [-3_i64, -1, 1, 3].into_iter().find_map(|numerator| {
        let candidate = Expr::rational(numerator, 4).ok()?;
        (coefficient == candidate).then_some(numerator as i8)
    })
}

fn is_pi_constant(expression: &Expr) -> bool {
    expression == &Expr::exact_constant(crate::ExactConstant::Pi)
}

/// A rational multiple of a positive rational square root, represented exactly.
/// This is enough to compare rational coefficients against amplitudes such as
/// sqrt(a^2+b^2) without approximating either the phase or the radical.
#[derive(Clone)]
struct ExactTrigScalar {
    coefficient: BigRational,
    radicand: BigRational,
}

impl ExactTrigScalar {
    fn rational(value: BigRational) -> Self {
        Self {
            coefficient: value,
            radicand: BigRational::one(),
        }
    }

    fn zero() -> Self {
        Self::rational(BigRational::zero())
    }

    fn multiply(&self, other: &Self) -> Self {
        let coefficient = &self.coefficient * &other.coefficient;
        if coefficient.is_zero() {
            return Self::zero();
        }
        Self {
            coefficient,
            radicand: &self.radicand * &other.radicand,
        }
    }

    fn divide(&self, other: &Self) -> Option<Self> {
        if other.coefficient.is_zero() || other.radicand.is_zero() {
            return None;
        }
        let coefficient = &self.coefficient / &other.coefficient;
        if coefficient.is_zero() {
            return Some(Self::zero());
        }
        Some(Self {
            coefficient,
            radicand: &self.radicand / &other.radicand,
        })
    }

    fn is_zero(&self) -> bool {
        self.coefficient.is_zero()
    }

    fn is_positive(&self) -> bool {
        self.coefficient.is_positive()
    }

    fn same_value(&self, other: &Self) -> bool {
        if self.is_zero() || other.is_zero() {
            return self.is_zero() && other.is_zero();
        }
        self.coefficient.is_positive() == other.coefficient.is_positive()
            && self.coefficient.is_negative() == other.coefficient.is_negative()
            && &self.coefficient * &self.coefficient * &self.radicand
                == &other.coefficient * &other.coefficient * &other.radicand
    }
}

#[derive(Clone)]
pub(super) struct TrigAffineForm {
    argument: Expr,
    constant: ExactTrigScalar,
    cosine: ExactTrigScalar,
    sine: ExactTrigScalar,
}

fn rational_half() -> BigRational {
    BigRational::new(num_bigint::BigInt::from(1), num_bigint::BigInt::from(2))
}

fn exact_rational_sqrt_radicand(expression: &Expr) -> Option<BigRational> {
    let ExprView::RationalPow { base, exponent } = expression.view() else {
        return None;
    };
    if exponent != &rational_half() {
        return None;
    }
    let radicand = base.as_rational()?.clone();
    radicand.is_positive().then_some(radicand)
}

fn exact_trig_scalar(expression: &Expr) -> Option<ExactTrigScalar> {
    if let Some(value) = expression.as_rational() {
        return Some(ExactTrigScalar::rational(value.clone()));
    }
    if let Some(radicand) = exact_rational_sqrt_radicand(expression) {
        return Some(ExactTrigScalar {
            coefficient: BigRational::one(),
            radicand,
        });
    }
    let ExprView::Mul(factors) = expression.view() else {
        return None;
    };
    if factors.len() > 4 {
        return None;
    }
    let mut coefficient = BigRational::one();
    let mut radicand = BigRational::one();
    let mut has_sqrt = false;
    for factor in factors {
        if let Some(value) = factor.as_rational() {
            coefficient *= value;
        } else {
            let value = exact_rational_sqrt_radicand(factor)?;
            if has_sqrt {
                return None;
            }
            radicand = value;
            has_sqrt = true;
        }
    }
    if coefficient.is_zero() {
        Some(ExactTrigScalar::zero())
    } else {
        Some(ExactTrigScalar {
            coefficient,
            radicand,
        })
    }
}

fn scaled_trig_function(expression: &Expr) -> Option<(String, Expr, ExactTrigScalar)> {
    let factors = match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expression),
    };
    if factors.len() > 4 {
        return None;
    }
    let mut function = None;
    let mut amplitude = ExactTrigScalar::rational(BigRational::one());
    for factor in factors {
        if let ExprView::Function {
            function: name,
            args,
        } = factor.view()
        {
            if args.len() != 1 || !matches!(name.name(), "cos" | "sin") {
                return None;
            }
            if function
                .replace((name.name().to_owned(), args[0].clone()))
                .is_some()
            {
                return None;
            }
        } else {
            amplitude = amplitude.multiply(&exact_trig_scalar(factor)?);
        }
    }
    let (name, argument) = function?;
    Some((name, argument, amplitude))
}

fn atan_phase(expression: &Expr) -> Option<(BigRational, BigRational)> {
    let ExprView::Function { function, args } = expression.view() else {
        return None;
    };
    if function.name() != "ArcTan" {
        return None;
    }
    match args {
        [tangent] => Some((BigRational::one(), tangent.as_rational()?.clone())),
        [cosine, sine] => Some((cosine.as_rational()?.clone(), sine.as_rational()?.clone())),
        _ => None,
    }
}

fn signed_atan_phase(expression: &Expr) -> Option<(i8, BigRational, BigRational)> {
    if let Some((cosine, sine)) = atan_phase(expression) {
        return Some((1, cosine, sine));
    }
    let ExprView::Mul(factors) = expression.view() else {
        return None;
    };
    if factors.len() != 2 {
        return None;
    }
    let mut sign = None;
    let mut phase = None;
    for factor in factors {
        if let Some(value) = factor.as_rational() {
            let candidate = if value == &BigRational::one() {
                1
            } else if value == &-BigRational::one() {
                -1
            } else {
                return None;
            };
            if sign.replace(candidate).is_some() {
                return None;
            }
        } else if phase.replace(atan_phase(factor)?).is_some() {
            return None;
        }
    }
    let (cosine, sine) = phase?;
    Some((sign?, cosine, sine))
}

fn split_atan_shift(argument: &Expr) -> Option<(Expr, i8, BigRational, BigRational)> {
    let ExprView::Add(terms) = argument.view() else {
        return None;
    };
    if terms.len() != 2 {
        return None;
    }
    let mut core = Vec::new();
    let mut phase = None;
    for term in terms {
        if let Some(found) = signed_atan_phase(term) {
            if phase.replace(found).is_some() {
                return None;
            }
        } else {
            core.push(term.clone());
        }
    }
    let (sign, cosine, sine) = phase?;
    let core = Expr::add(core);
    if !matches!(core.view(), ExprView::Symbol(_)) || cosine.is_zero() && sine.is_zero() {
        return None;
    }
    Some((core, sign, cosine, sine))
}

fn shifted_cosine_coefficients(
    amplitude: &ExactTrigScalar,
    phase_sign: i8,
    phase_cosine: &BigRational,
    phase_sine: &BigRational,
) -> Option<(ExactTrigScalar, ExactTrigScalar)> {
    let radius_squared = phase_cosine * phase_cosine + phase_sine * phase_sine;
    if radius_squared.is_zero() {
        return None;
    }
    // split_atan_shift has already rejected (a,b)=(0,0), so sqrt(radius_squared)
    // is strictly positive. The resulting exact scalar comparison preserves
    // its sign; nonnegativity transfers only for a positive ratio, while
    // nonzero transfers for either sign of a nonzero ratio.
    // cos(u +/- phi) = cos(u) cos(phi) -/+ sin(u) sin(phi), where
    // cos(phi)=a/sqrt(a^2+b^2), sin(phi)=b/sqrt(a^2+b^2).
    let make_coefficient = |phase_coefficient: &BigRational| ExactTrigScalar {
        coefficient: &amplitude.coefficient * phase_coefficient / &radius_squared,
        radicand: &amplitude.radicand * &radius_squared,
    };
    let cosine = make_coefficient(phase_cosine);
    let sine_factor = if phase_sign > 0 {
        -phase_sine
    } else {
        phase_sine.clone()
    };
    Some((cosine, make_coefficient(&sine_factor)))
}

/// Parse only rational affine combinations of one symbol's sine/cosine and
/// exact rational-amplitude cosines shifted by ArcTan of exact rationals.
/// Unknown functions, symbolic amplitudes, and inexact coefficients are declined.
pub(super) fn trig_affine_form(expression: &Expr) -> Option<TrigAffineForm> {
    let terms = match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    };
    if terms.len() > 3 {
        return None;
    }
    let mut argument = None;
    let mut constant = BigRational::zero();
    let mut cosine = ExactTrigScalar::zero();
    let mut sine = ExactTrigScalar::zero();
    let mut saw_cosine = false;
    let mut saw_sine = false;
    for term in terms {
        let Some((function, angle, amplitude)) = scaled_trig_function(term) else {
            constant += term.as_rational()?;
            continue;
        };
        let (base_argument, cosine_coefficient, sine_coefficient) = match function.as_str() {
            "cos" => {
                if let Some((core, phase_sign, phase_cosine, phase_sine)) = split_atan_shift(&angle)
                {
                    let (cosine, sine) = shifted_cosine_coefficients(
                        &amplitude,
                        phase_sign,
                        &phase_cosine,
                        &phase_sine,
                    )?;
                    (core, cosine, sine)
                } else if matches!(angle.view(), ExprView::Symbol(_)) {
                    (angle, amplitude, ExactTrigScalar::zero())
                } else {
                    return None;
                }
            }
            "sin" if matches!(angle.view(), ExprView::Symbol(_)) => {
                (angle, ExactTrigScalar::zero(), amplitude)
            }
            _ => return None,
        };
        if argument
            .replace(base_argument.clone())
            .is_some_and(|previous| previous != base_argument)
        {
            return None;
        }
        if !cosine_coefficient.is_zero() {
            if saw_cosine {
                return None;
            }
            cosine = cosine_coefficient;
            saw_cosine = true;
        }
        if !sine_coefficient.is_zero() {
            if saw_sine {
                return None;
            }
            sine = sine_coefficient;
            saw_sine = true;
        }
    }
    Some(TrigAffineForm {
        argument: argument?,
        constant: ExactTrigScalar::rational(constant),
        cosine,
        sine,
    })
}

fn trig_affine_forms_scaled(
    left: &TrigAffineForm,
    right: &TrigAffineForm,
    require_positive: bool,
) -> bool {
    if left.argument != right.argument {
        return false;
    }
    let left_coefficients = [&left.constant, &left.cosine, &left.sine];
    let right_coefficients = [&right.constant, &right.cosine, &right.sine];
    let mut ratio = None;
    for (left, right) in left_coefficients.iter().zip(right_coefficients) {
        if right.is_zero() {
            if !left.is_zero() {
                return false;
            }
        } else {
            ratio = left.divide(right);
            break;
        }
    }
    let Some(ratio) = ratio else {
        return left_coefficients
            .iter()
            .all(|coefficient| coefficient.is_zero());
    };
    if ratio.is_zero() || require_positive && !ratio.is_positive() {
        return false;
    }
    left_coefficients
        .iter()
        .zip(right_coefficients)
        .all(|(left, right)| left.same_value(&ratio.multiply(right)))
}

pub(super) fn same_nonzero_trig_form(left: &Expr, right: &Expr) -> bool {
    left == right
        || matches!(
            (real_nonnegative_trig_form(left), real_nonnegative_trig_form(right)),
            (Some(left_form), Some(right_form)) if left_form == right_form
        )
        || matches!(
            (trig_affine_form(left), trig_affine_form(right)),
            (Some(left_form), Some(right_form))
                if trig_affine_forms_scaled(&left_form, &right_form, false)
        )
}

pub(super) fn same_real_nonnegative_trig_form(left: &Expr, right: &Expr) -> bool {
    left == right
        || matches!(
            (real_nonnegative_trig_form(left), real_nonnegative_trig_form(right)),
            (Some(left_form), Some(right_form)) if left_form == right_form
        )
        || matches!(
            (trig_affine_form(left), trig_affine_form(right)),
            (Some(left_form), Some(right_form))
                if trig_affine_forms_scaled(&left_form, &right_form, true)
        )
}
