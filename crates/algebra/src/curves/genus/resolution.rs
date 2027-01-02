//! Normalize local branch counts by resolving repeated projective tangents.

use std::collections::BTreeMap;

use num_rational::BigRational;

use crate::Expr;
use crate::curves::closed_points::closed_points;
use crate::curves::plane::FieldEquation;
use crate::extension::{AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError};
use crate::rational::univariate::UniPolynomial;

use super::model::{Terms, degree, to_polynomial, variables};
use super::{CurveError, GenusLimits, choose_two};

#[derive(Clone)]
struct Field {
    modulus: UniPolynomial,
    extension: AlgebraicExtension,
}

type LocalTerms = BTreeMap<[u32; 2], AlgExtElem>;

pub(super) struct Germ {
    field: Field,
    terms: LocalTerms,
}

pub(super) struct Resolution {
    pub(super) multiplicity: u32,
    pub(super) ordinary: bool,
    pub(super) branches: usize,
    pub(super) delta: usize,
}

pub(super) struct BlowupPoint {
    pub(super) germ: Germ,
    pub(super) relative_degree: usize,
    pub(super) vanishing_slope_axis: Option<usize>,
}

impl Germ {
    pub(super) fn at(
        terms: &Terms<2>,
        modulus: &UniPolynomial,
        origin: &[UniPolynomial; 2],
        limits: GenusLimits,
    ) -> Result<Self, CurveError> {
        let field = Field::new(modulus)?;
        let terms = terms
            .iter()
            .map(|(&powers, value)| (powers, field.extension.from_rational(value.clone())))
            .collect();
        Self::at_origin(field, terms, origin, limits)
    }

    pub(super) fn at_field(
        equation: &FieldEquation,
        modulus: &UniPolynomial,
        origin: &[UniPolynomial; 2],
        alpha: &UniPolynomial,
        limits: GenusLimits,
    ) -> Result<Self, CurveError> {
        let field = Field::new(modulus)?;
        let image = evaluate(alpha, &field.extension.generator())?;
        let terms = FieldEquation::specialize(&equation.polynomial, &image)?;
        Self::at_origin(field, terms, origin, limits)
    }

    fn at_origin(
        field: Field,
        terms: LocalTerms,
        origin: &[UniPolynomial; 2],
        limits: GenusLimits,
    ) -> Result<Self, CurveError> {
        let x = evaluate(&origin[0], &field.extension.generator())?;
        let y = evaluate(&origin[1], &field.extension.generator())?;
        let terms = translate(&translate(&terms, 0, &x)?, 1, &y)?;
        Self::centered(terms, field, limits)
    }

    pub(super) fn coordinate_intersection(&self, axis: usize) -> Result<usize, CurveError> {
        self.terms
            .keys()
            .filter(|powers| powers[axis] == 0)
            .map(|p| p[1 - axis] as usize)
            .min()
            .ok_or(CurveError::Arithmetic(
                "coordinate divisor is contained in the curve germ",
            ))
    }

    pub(super) fn resolve(self, limits: GenusLimits) -> Result<Resolution, CurveError> {
        let multiplicity = self.multiplicity();
        let mut stack = vec![(self, 1usize)];
        let mut delta = 0usize;
        let mut branches = 0usize;
        let mut blowups = 0usize;
        while let Some((germ, weight)) = stack.pop() {
            symrs_core::check_cancelled()?;
            let m = germ.multiplicity();
            if m == 1 {
                branches = checked_add(branches, weight)?;
                continue;
            }
            delta = checked_add(delta, checked_mul(choose_two(m)?, weight)?)?;
            let cone = germ.tangent_cone(m)?;
            let simple = cone.simple_branches();
            branches = checked_add(branches, checked_mul(weight, simple)?)?;
            if simple == m as usize {
                continue;
            }
            if blowups == limits.max_blowups {
                return Err(CurveError::LimitExceeded("local curve blowups"));
            }
            blowups += 1;
            for child in germ.blowup(m, cone, 2, limits)? {
                stack.push((child.germ, checked_mul(weight, child.relative_degree)?));
            }
        }
        Ok(Resolution {
            multiplicity,
            ordinary: blowups == 0,
            branches,
            delta,
        })
    }

    pub(super) fn blowup_all(
        &self,
        m: u32,
        limits: GenusLimits,
    ) -> Result<Vec<BlowupPoint>, CurveError> {
        self.blowup(m, self.tangent_cone(m)?, 1, limits)
    }

    fn centered(terms: LocalTerms, field: Field, limits: GenusLimits) -> Result<Self, CurveError> {
        if terms.is_empty() || terms.contains_key(&[0, 0]) {
            return Err(CurveError::Arithmetic(
                "local equation is not centered on the curve",
            ));
        }
        if terms
            .keys()
            .any(|e| degree(e) > u64::from(limits.max_local_degree))
        {
            return Err(CurveError::LimitExceeded("local curve degree"));
        }
        Ok(Self { terms, field })
    }

    pub(super) fn multiplicity(&self) -> u32 {
        self.terms
            .keys()
            .map(|e| degree(e) as u32)
            .min()
            .expect("nonzero local equation")
    }

    fn tangent_cone(&self, m: u32) -> Result<TangentCone, CurveError> {
        let field = &self.field.extension;
        let mut coefficients = crate::curves::dense_coefficients(m, field.zero())?;
        for (powers, value) in self
            .terms
            .iter()
            .filter(|(e, _)| degree(*e) == u64::from(m))
        {
            coefficients[powers[1] as usize] = value.clone();
        }
        let slopes = ExtPoly::new(field, coefficients).map_err(extension_error)?;
        let vertical = m as usize - ext_degree(&slopes);
        let finite = slopes.square_free().map_err(extension_error)?;
        Ok(TangentCone { finite, vertical })
    }

    fn blowup(
        &self,
        m: u32,
        cone: TangentCone,
        minimum_tangent_multiplicity: u32,
        limits: GenusLimits,
    ) -> Result<Vec<BlowupPoint>, CurveError> {
        let mut children = Vec::new();
        if cone.vertical >= minimum_tangent_multiplicity as usize {
            let terms = self.strict_transform(m, 0, limits)?;
            children.push(BlowupPoint {
                germ: Self::centered(terms, self.field.clone(), limits)?,
                relative_degree: 1,
                vanishing_slope_axis: Some(0),
            });
        }
        let mut slopes = cone
            .finite
            .into_iter()
            .filter(|(_, exponent)| *exponent >= minimum_tangent_multiplicity)
            .peekable();
        if slopes.peek().is_some() {
            let terms = self.strict_transform(m, 1, limits)?;
            for (factor, _) in slopes {
                symrs_core::check_cancelled()?;
                children.extend(self.children(&terms, &factor, limits)?);
            }
        }
        Ok(children)
    }

    fn strict_transform(
        &self,
        m: u32,
        slope_axis: usize,
        limits: GenusLimits,
    ) -> Result<LocalTerms, CurveError> {
        self.terms
            .iter()
            .map(|(powers, coefficient)| {
                let exceptional = degree(powers) - u64::from(m);
                let slope = powers[slope_axis];
                if exceptional + u64::from(slope) > u64::from(limits.max_local_degree) {
                    return Err(CurveError::LimitExceeded("strict transform degree"));
                }
                Ok(([exceptional as u32, slope], coefficient.clone()))
            })
            .collect()
    }

    fn children(
        &self,
        terms: &LocalTerms,
        slopes: &ExtPoly,
        limits: GenusLimits,
    ) -> Result<Vec<BlowupPoint>, CurveError> {
        if ext_degree(slopes) == 1 {
            let root = slopes.coefficient(0).neg();
            let germ = Self::centered(translate(terms, 1, &root)?, self.field.clone(), limits)?;
            return Ok(vec![BlowupPoint {
                germ,
                relative_degree: 1,
                vanishing_slope_axis: root.is_zero().then_some(1),
            }]);
        }
        // Adjoin an abstract slope through the Q-points of the finite algebra
        // K[t]/(slopes), keeping the relative residue degrees as orbit weights.
        let vars = variables();
        let extension_degree = self.field.extension.degree();
        let slope_terms: Terms<2> = (0..=ext_degree(slopes))
            .flat_map(|j| {
                let coefficient = slopes.coefficient(j);
                representative(&coefficient)
                    .into_iter()
                    .enumerate()
                    .map(move |(i, value)| ([i as u32, j as u32], value))
            })
            .collect();
        let equations = [
            self.field.modulus.to_polynomial(&vars[0]),
            to_polynomial(&slope_terms, &vars),
        ];
        closed_points(&equations, &vars, limits.closed_points)?
            .into_iter()
            .map(|point| {
                if !point.degree().is_multiple_of(extension_degree) {
                    return Err(CurveError::Arithmetic("incompatible residue field degree"));
                }
                let field = Field::new(point.modulus())?;
                let generator = field.extension.generator();
                let base_image = evaluate(&point.coordinates()[0], &generator)?;
                let root = evaluate(&point.coordinates()[1], &generator)?;
                let lifted = terms
                    .iter()
                    .map(|(&powers, value)| {
                        let residue = representative(value).into_iter().collect();
                        Ok((powers, evaluate(&residue, &base_image)?))
                    })
                    .collect::<Result<_, CurveError>>()?;
                let germ = Self::centered(translate(&lifted, 1, &root)?, field, limits)?;
                Ok(BlowupPoint {
                    germ,
                    relative_degree: point.degree() / extension_degree,
                    vanishing_slope_axis: root.is_zero().then_some(1),
                })
            })
            .collect()
    }
}

impl Field {
    fn new(modulus: &UniPolynomial) -> Result<Self, CurveError> {
        let extension = AlgebraicExtension::new(
            modulus.coefficients().iter().cloned(),
            Expr::symbol("_plane_curve_residue_generator"),
        )
        .map_err(extension_error)?;
        Ok(Self {
            modulus: modulus.clone(),
            extension,
        })
    }
}

struct TangentCone {
    finite: Vec<(ExtPoly, u32)>,
    vertical: usize,
}

impl TangentCone {
    fn simple_branches(&self) -> usize {
        usize::from(self.vertical == 1)
            + self
                .finite
                .iter()
                .filter(|(_, e)| *e == 1)
                .map(|(f, _)| ext_degree(f))
                .sum::<usize>()
    }
}

fn translate(
    terms: &LocalTerms,
    axis: usize,
    amount: &AlgExtElem,
) -> Result<LocalTerms, CurveError> {
    if amount.is_zero() {
        return Ok(terms.clone());
    }
    let field = amount.field();
    let mut groups = BTreeMap::<u32, Vec<AlgExtElem>>::new();
    for (powers, coefficient) in terms {
        symrs_core::check_cancelled()?;
        let row = groups.entry(powers[1 - axis]).or_default();
        let index = powers[axis] as usize;
        if row.len() <= index {
            let length = checked_add(index, 1)?;
            row.try_reserve(length - row.len())
                .map_err(|_| CurveError::LimitExceeded("local translation coefficients"))?;
            row.resize_with(length, || field.zero());
        }
        row[index] = coefficient.clone();
    }
    let mut shifted = LocalTerms::new();
    for (fixed, row) in groups {
        symrs_core::check_cancelled()?;
        let row = ExtPoly::new(field, row)
            .and_then(|poly| poly.shift(amount))
            .map_err(extension_error)?;
        for index in 0..=ext_degree(&row) {
            let coefficient = row.coefficient(index);
            if !coefficient.is_zero() {
                let mut powers = [fixed; 2];
                powers[axis] = index as u32;
                shifted.insert(powers, coefficient);
            }
        }
    }
    Ok(shifted)
}

fn representative(value: &AlgExtElem) -> Vec<BigRational> {
    (0..value.field().degree())
        .map(|i| value.coefficient(i))
        .collect()
}

fn evaluate(poly: &UniPolynomial, value: &AlgExtElem) -> Result<AlgExtElem, CurveError> {
    poly.coefficients()
        .iter()
        .rev()
        .try_fold(value.field().zero(), |acc, c| {
            acc.mul(value)?.add(&value.field().from_rational(c.clone()))
        })
        .map_err(extension_error)
}

fn ext_degree(polynomial: &ExtPoly) -> usize {
    polynomial.degree().expect("nonzero extension polynomial")
}

fn checked_mul(a: usize, b: usize) -> Result<usize, CurveError> {
    a.checked_mul(b)
        .ok_or(CurveError::LimitExceeded("local branch or delta count"))
}

fn checked_add(a: usize, b: usize) -> Result<usize, CurveError> {
    a.checked_add(b)
        .ok_or(CurveError::LimitExceeded("local branch or delta count"))
}

fn extension_error(error: ExtensionError) -> CurveError {
    match error {
        ExtensionError::Cancelled(e) => e.into(),
        ExtensionError::ResourceLimit => CurveError::LimitExceeded("local curve residue field"),
        _ => CurveError::Arithmetic("local curve residue field"),
    }
}
