//! Sparse representations of the native weighted-square and Ore certificates.

use num_rational::BigRational;
use symrs::Symbol;
use symrs::io::json::{Json, JsonCodec};
use symrs_algebra::RationalFunction as Rat;

use super::super::{WeightedSquare, WzTelescopingKind};
use super::{
    CertificateError, PositivstellensatzSosCertificate as Sos, Result, SparsePolynomial as Poly,
    WzTelescopingCertificate as Ore, variable_slots,
};

type Squares = Vec<(BigRational, Poly)>;
type Fraction = (Poly, Poly);

pub(super) fn check_sos_symbols(proof: &Sos, variables: &[Symbol]) -> Result<()> {
    let slots = variable_slots(variables)?;
    let polys = std::iter::once(&proof.target)
        .chain(proof.squares.iter().map(|(_, p)| p))
        .chain(
            proof
                .inequalities
                .iter()
                .flat_map(|(g, s)| std::iter::once(g).chain(s.iter().map(|(_, p)| p))),
        )
        .chain(
            proof
                .products
                .iter()
                .flat_map(|(_, s)| s.iter().map(|(_, p)| p)),
        )
        .chain(proof.equalities.iter().flat_map(|(h, m)| [h, m]));
    for p in polys {
        symrs_core::check_cancelled()?;
        if p.variables().iter().any(|x| !slots.contains_key(x)) {
            return Err(CertificateError::InvalidPolynomial);
        }
    }
    Ok(())
}

pub(super) fn encode_sos(proof: &Sos, variables: &[Symbol]) -> Result<Json> {
    let poly = |p: &symrs::Polynomial| Poly::from_polynomial(p, variables);
    let squares = |terms: &[WeightedSquare]| {
        terms
            .iter()
            .map(|(q, p)| Ok((q.clone(), poly(p)?)))
            .collect::<Result<Squares>>()
    };
    let inequalities = proof
        .inequalities
        .iter()
        .map(|(p, s)| Ok((poly(p)?, squares(s)?)))
        .collect::<Result<Vec<_>>>()?;
    let products = proof
        .products
        .iter()
        .map(|(ids, s)| Ok((ids.clone(), squares(s)?)))
        .collect::<Result<Vec<_>>>()?;
    let equalities = proof
        .equalities
        .iter()
        .map(|(p, q)| Ok((poly(p)?, poly(q)?)))
        .collect::<Result<Vec<_>>>()?;
    Ok(Json::object([
        ("target", poly(&proof.target)?.to_json_value()),
        ("squares", squares(&proof.squares)?.to_json_value()),
        ("inequalities", inequalities.to_json_value()),
        ("products", products.to_json_value()),
        ("equalities", equalities.to_json_value()),
    ]))
}

pub(super) fn decode_sos(payload: &Json, variables: &[Symbol]) -> Result<Sos> {
    let [target, free, inequalities, products, equalities] = payload.fields([
        "target",
        "squares",
        "inequalities",
        "products",
        "equalities",
    ])?;
    let poly = |p: Poly| p.to_polynomial(variables);
    let squares = |terms: Squares| {
        terms
            .into_iter()
            .map(|(q, p)| Ok((q, poly(p)?)))
            .collect::<Result<Vec<_>>>()
    };
    Ok(Sos {
        target: poly(Poly::from_json_value(target)?)?,
        squares: squares(Squares::from_json_value(free)?)?,
        inequalities: Vec::<(Poly, Squares)>::from_json_value(inequalities)?
            .into_iter()
            .map(|(p, s)| Ok((poly(p)?, squares(s)?)))
            .collect::<Result<_>>()?,
        products: Vec::<(Vec<usize>, Squares)>::from_json_value(products)?
            .into_iter()
            .map(|(ids, s)| Ok((ids, squares(s)?)))
            .collect::<Result<_>>()?,
        equalities: Vec::<(Poly, Poly)>::from_json_value(equalities)?
            .into_iter()
            .map(|(p, q)| Ok((poly(p)?, poly(q)?)))
            .collect::<Result<_>>()?,
    })
}

pub(super) fn check_ore_symbols(proof: &Ore, variables: &[Symbol]) -> Result<()> {
    let slots = variable_slots(variables)?;
    if !slots.contains_key(&proof.parameter) || !slots.contains_key(&proof.index) {
        return Err(CertificateError::InvalidWitness(
            "unknown telescoping variable",
        ));
    }
    for r in proof.coefficients.iter().chain([
        &proof.parameter_ratio,
        &proof.index_ratio,
        &proof.multiplier,
    ]) {
        symrs_core::check_cancelled()?;
        if r.numerator()
            .variables()
            .iter()
            .chain(r.denominator().variables())
            .any(|x| !slots.contains_key(x))
        {
            return Err(CertificateError::InvalidPolynomial);
        }
    }
    Ok(())
}

pub(super) fn encode_ore(proof: &Ore, variables: &[Symbol]) -> Result<Json> {
    let slots = variable_slots(variables)?;
    let encode = |r: &Rat| -> Result<Fraction> {
        Ok((
            Poly::from_polynomial(r.numerator(), variables)?,
            Poly::from_polynomial(r.denominator(), variables)?,
        ))
    };
    let coefficients = proof
        .coefficients
        .iter()
        .map(encode)
        .collect::<Result<Vec<_>>>()?;
    let operator = match proof.kind {
        WzTelescopingKind::Discrete => "shift",
        WzTelescopingKind::Continuous => "derivative",
    };
    Ok(Json::object([
        ("operator", Json::String(operator.into())),
        ("parameter", slots[&proof.parameter].to_json_value()),
        ("index", slots[&proof.index].to_json_value()),
        ("coefficients", coefficients.to_json_value()),
        (
            "parameter_ratio",
            encode(&proof.parameter_ratio)?.to_json_value(),
        ),
        ("index_ratio", encode(&proof.index_ratio)?.to_json_value()),
        ("multiplier", encode(&proof.multiplier)?.to_json_value()),
    ]))
}

pub(super) fn decode_ore(payload: &Json, variables: &[Symbol]) -> Result<Ore> {
    let [operator, parameter, index, coefficients, a, b, r] = payload.fields([
        "operator",
        "parameter",
        "index",
        "coefficients",
        "parameter_ratio",
        "index_ratio",
        "multiplier",
    ])?;
    let symbol = |slot| {
        variables.get(usize::from_json_value(slot)?).cloned().ok_or(
            CertificateError::InvalidWitness("unknown telescoping variable"),
        )
    };
    let decode = |(numer, denom): Fraction| -> Result<Rat> {
        symrs_core::check_cancelled()?;
        let ratio = Rat::new(
            numer.to_polynomial(variables)?,
            denom.to_polynomial(variables)?,
        )
        .map_err(|_| CertificateError::InvalidWitness("invalid rational function"))?;
        if Poly::from_polynomial(ratio.numerator(), variables)? != numer
            || Poly::from_polynomial(ratio.denominator(), variables)? != denom
        {
            return Err(CertificateError::InvalidWitness(
                "unreduced rational function",
            ));
        }
        Ok(ratio)
    };
    let kind = match operator.as_str()? {
        "shift" => WzTelescopingKind::Discrete,
        "derivative" => WzTelescopingKind::Continuous,
        _ => return Err(CertificateError::InvalidWitness("unknown Ore operator")),
    };
    Ok(Ore {
        kind,
        parameter: symbol(parameter)?,
        index: symbol(index)?,
        coefficients: Vec::<Fraction>::from_json_value(coefficients)?
            .into_iter()
            .map(decode)
            .collect::<Result<_>>()?,
        parameter_ratio: decode(Fraction::from_json_value(a)?)?,
        index_ratio: decode(Fraction::from_json_value(b)?)?,
        multiplier: decode(Fraction::from_json_value(r)?)?,
    })
}
