//! Bounded sampling of real-valued exact expressions and deterministic plot output.
//!
//! Grid coordinates and function values use the shared C11 finite binary
//! evaluator. Undefined evaluations are retained as typed samples and split SVG
//! polylines into contiguous defined runs.

#![allow(clippy::mutable_key_type)] // Expr has a derived cached hash ignored by equality.

use std::collections::{BTreeSet, HashMap, HashSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use thiserror::Error;

use crate::math::{
    BinaryPrecision, ExprIoError, HighPrecisionError, HighPrecisionReal,
    MAX_NUMERIC_EVALUATION_DEPTH, MAX_NUMERIC_EVALUATION_NODES, NumericEvaluationError,
    deserialize_expr, evaluate_real,
};
use crate::{DomainCondition, Expr, ExprView, Symbol};

/// Maximum number of inclusive grid points in one plot.
pub const MAX_PLOT_SAMPLES: usize = 1_024;
/// Maximum UTF-8 title size accepted by deterministic SVG output.
pub const MAX_PLOT_TITLE_BYTES: usize = 4_096;
/// Maximum binary precision accepted by the plotting layer.
pub const MAX_PLOT_PRECISION_BITS: u32 = 512;
/// Maximum number of distinct expression and guard nodes inspected per plot.
pub const MAX_PLOT_EXPRESSION_NODES: usize = MAX_NUMERIC_EVALUATION_NODES;
/// Maximum expression edge depth accepted by both plotting and C11 evaluation.
pub const MAX_PLOT_EXPRESSION_DEPTH: usize = MAX_NUMERIC_EVALUATION_DEPTH;

/// Fixed SVG width in CSS pixels.
pub const PLOT_SVG_WIDTH: u32 = 640;
/// Fixed SVG height in CSS pixels.
pub const PLOT_SVG_HEIGHT: u32 = 480;

const SVG_MARGIN: i64 = 24;
const SVG_DECIMAL_PLACES: usize = 3;

/// Errors from plot setup, input decoding, or hard resource limits.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PlotError {
    /// The interval endpoints have different binary precisions.
    #[error("plot interval precision mismatch: start {start} bits, end {end} bits")]
    IntervalPrecisionMismatch { start: u32, end: u32 },
    /// The interval is descending.
    #[error("plot interval start must not exceed its end")]
    ReversedInterval,
    /// The interval or a plot request exceeds the plotting precision cap.
    #[error("plot precision {actual} bits exceeds limit {limit} bits")]
    PrecisionLimit { actual: u32, limit: u32 },
    /// A grid must contain at least two points and respect the sample cap.
    #[error("plot sample count {actual} is outside 2..={max}")]
    SampleCount { actual: usize, max: usize },
    /// An SVG title exceeds its UTF-8 byte limit.
    #[error("SVG title has {actual} bytes; limit is {limit}")]
    TitleLength { actual: usize, limit: usize },
    /// The expression contains more distinct value or guard nodes than allowed.
    #[error("plot expression has {actual} nodes; limit is {limit}")]
    ExpressionNodeLimit { actual: usize, limit: usize },
    /// The expression or one of its guards is deeper than allowed.
    #[error("plot expression depth exceeds limit {limit}")]
    ExpressionDepthLimit { limit: usize },
    /// The input contains a free symbol other than the selected plot variable.
    #[error("plot expression contains unbound symbol {actual}; expected only {expected}")]
    UnexpectedSymbol { expected: String, actual: String },
    /// Exact interval arithmetic or numeric grid construction failed.
    #[error(transparent)]
    HighPrecision(#[from] HighPrecisionError),
    /// The serialized expression input could not be decoded by C12.
    #[error(transparent)]
    ExpressionIo(#[from] ExprIoError),
}

/// Inclusive, ascending real interval whose endpoints share one precision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlotInterval {
    start: HighPrecisionReal,
    end: HighPrecisionReal,
}

impl PlotInterval {
    /// Creates an ascending inclusive interval from equal-precision endpoints.
    pub fn new(start: HighPrecisionReal, end: HighPrecisionReal) -> Result<Self, PlotError> {
        let start_precision = start.precision().bits();
        let end_precision = end.precision().bits();
        if start_precision != end_precision {
            return Err(PlotError::IntervalPrecisionMismatch {
                start: start_precision,
                end: end_precision,
            });
        }
        if start_precision > MAX_PLOT_PRECISION_BITS {
            return Err(PlotError::PrecisionLimit {
                actual: start_precision,
                limit: MAX_PLOT_PRECISION_BITS,
            });
        }
        if start.compare(&end)? == std::cmp::Ordering::Greater {
            return Err(PlotError::ReversedInterval);
        }
        Ok(Self { start, end })
    }

    /// Returns the inclusive lower endpoint.
    pub const fn start(&self) -> &HighPrecisionReal {
        &self.start
    }

    /// Returns the inclusive upper endpoint.
    pub const fn end(&self) -> &HighPrecisionReal {
        &self.end
    }

    /// Returns the precision shared by both endpoints.
    pub const fn precision(&self) -> BinaryPrecision {
        self.start.precision()
    }
}

/// The outcome at one inclusive grid coordinate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PlotSampleOutcome {
    /// C11 produced a finite real value at the interval precision.
    Defined(HighPrecisionReal),
    /// C11 reported an error; the sample is retained, never interpolated.
    Undefined(NumericEvaluationError),
}

/// One grid coordinate and its defined or undefined evaluation outcome.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlotSample {
    x: HighPrecisionReal,
    outcome: PlotSampleOutcome,
}

impl PlotSample {
    /// Returns this sample's exact finite binary grid coordinate.
    pub const fn x(&self) -> &HighPrecisionReal {
        &self.x
    }

    /// Returns the typed value or C11 evaluation error.
    pub const fn outcome(&self) -> &PlotSampleOutcome {
        &self.outcome
    }
}

/// Ordered plot samples, including explicit records for undefined evaluations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlotSeries {
    variable: Symbol,
    interval: PlotInterval,
    samples: Vec<PlotSample>,
}

impl PlotSeries {
    /// Returns the sampled variable.
    pub const fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Returns the inclusive interval and its binary precision.
    pub const fn interval(&self) -> &PlotInterval {
        &self.interval
    }

    /// Returns all ordered samples, including undefined points.
    pub fn samples(&self) -> &[PlotSample] {
        &self.samples
    }

    /// Counts samples for which C11 returned a typed evaluation error.
    pub fn undefined_count(&self) -> usize {
        self.samples
            .iter()
            .filter(|sample| matches!(sample.outcome, PlotSampleOutcome::Undefined(_)))
            .count()
    }

    /// Formats every coordinate and value as a deterministic exact-rational CSV table.
    ///
    /// Undefined rows use the literal value field undefined; their detailed
    /// errors remain available through samples().
    pub fn to_table(&self) -> String {
        let mut output = String::from("x,y\n");
        for sample in &self.samples {
            output.push_str(&sample.x.to_rational().to_string());
            output.push(',');
            match &sample.outcome {
                PlotSampleOutcome::Defined(value) => {
                    output.push_str(&value.to_rational().to_string());
                }
                PlotSampleOutcome::Undefined(_) => output.push_str("undefined"),
            }
            output.push('\n');
        }
        output
    }

    /// Produces a fixed-size SVG with a separate polyline for each contiguous
    /// run of defined samples. XML text characters in title are escaped.
    pub fn to_svg(&self, title: &str) -> Result<String, PlotError> {
        if title.len() > MAX_PLOT_TITLE_BYTES {
            return Err(PlotError::TitleLength {
                actual: title.len(),
                limit: MAX_PLOT_TITLE_BYTES,
            });
        }
        let mut output = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{PLOT_SVG_WIDTH}\" height=\"{PLOT_SVG_HEIGHT}\" viewBox=\"0 0 {PLOT_SVG_WIDTH} {PLOT_SVG_HEIGHT}\">\n<title>"
        );
        output.push_str(&escape_xml_text(title));
        output.push_str("</title>\n");
        let bounds = self.value_bounds();
        let x_start = self.interval.start.to_rational();
        let x_end = self.interval.end.to_rational();
        let mut segment = Vec::new();
        for sample in &self.samples {
            match &sample.outcome {
                PlotSampleOutcome::Defined(value) => {
                    let y = value.to_rational();
                    let x = sample.x.to_rational();
                    let x_coordinate = x_svg_coordinate(&x, &x_start, &x_end);
                    let y_coordinate = bounds
                        .as_ref()
                        .map(|(minimum, maximum)| y_svg_coordinate(&y, minimum, maximum))
                        .unwrap_or_else(|| {
                            BigRational::from_integer(BigInt::from(PLOT_SVG_HEIGHT / 2))
                        });
                    segment.push(format!(
                        "{},{}",
                        format_svg_number(&x_coordinate),
                        format_svg_number(&y_coordinate)
                    ));
                }
                PlotSampleOutcome::Undefined(_) => {
                    append_polyline(&mut output, &mut segment);
                }
            }
        }
        append_polyline(&mut output, &mut segment);
        output.push_str("</svg>\n");
        Ok(output)
    }

    fn value_bounds(&self) -> Option<(BigRational, BigRational)> {
        let mut minimum: Option<BigRational> = None;
        let mut maximum: Option<BigRational> = None;
        for sample in &self.samples {
            let PlotSampleOutcome::Defined(value) = &sample.outcome else {
                continue;
            };
            let rational = value.to_rational();
            if minimum.as_ref().is_none_or(|current| rational < *current) {
                minimum = Some(rational.clone());
            }
            if maximum.as_ref().is_none_or(|current| rational > *current) {
                maximum = Some(rational);
            }
        }
        minimum.zip(maximum)
    }
}

/// Samples an exact expression over a fixed inclusive grid using C11 evaluation.
///
/// The interval endpoints select the common binary precision. Every output
/// sample uses that precision. A valid grid has 2 through MAX_PLOT_SAMPLES
/// points, and expression size, depth, and precision are bounded before any
/// sample work begins.
pub fn sample_real_expression(
    expression: &Expr,
    variable: &Symbol,
    interval: &PlotInterval,
    count: usize,
) -> Result<PlotSeries, PlotError> {
    if !(2..=MAX_PLOT_SAMPLES).contains(&count) {
        return Err(PlotError::SampleCount {
            actual: count,
            max: MAX_PLOT_SAMPLES,
        });
    }
    if interval.precision().bits() > MAX_PLOT_PRECISION_BITS {
        return Err(PlotError::PrecisionLimit {
            actual: interval.precision().bits(),
            limit: MAX_PLOT_PRECISION_BITS,
        });
    }
    validate_expression(expression, variable)?;
    let precision = interval.precision();
    let start = interval.start.to_rational();
    let span = interval.end.to_rational() - &start;
    let denominator = BigInt::from(count - 1);
    let mut samples = Vec::with_capacity(count);
    for index in 0..count {
        let x = if index == 0 {
            interval.start.clone()
        } else if index + 1 == count {
            interval.end.clone()
        } else {
            let fraction = BigRational::new(BigInt::from(index), denominator.clone());
            let coordinate = &start + &span * fraction;
            HighPrecisionReal::from_rational(&coordinate, precision)?
        };
        let bindings = std::collections::BTreeMap::from([(variable.clone(), x.clone())]);
        let outcome = match evaluate_real(expression, &bindings, precision) {
            Ok(value) => PlotSampleOutcome::Defined(value),
            Err(error) => PlotSampleOutcome::Undefined(error),
        };
        samples.push(PlotSample { x, outcome });
    }
    Ok(PlotSeries {
        variable: variable.clone(),
        interval: interval.clone(),
        samples,
    })
}

/// Deserializes a C12 symrs-expr-v1 expression and samples it using the C11 evaluator.
pub fn sample_serialized_real_expression(
    serialized_expression: &str,
    variable: &Symbol,
    interval: &PlotInterval,
    count: usize,
) -> Result<PlotSeries, PlotError> {
    let expression = deserialize_expr(serialized_expression)?;
    sample_real_expression(&expression, variable, interval, count)
}

fn validate_expression(expression: &Expr, variable: &Symbol) -> Result<(), PlotError> {
    let mut visited = HashSet::new();
    let mut pending = vec![expression];
    let mut symbols = BTreeSet::new();
    while let Some(node) = pending.pop() {
        if !visited.insert(node.clone()) {
            continue;
        }
        if visited.len() > MAX_PLOT_EXPRESSION_NODES {
            return Err(PlotError::ExpressionNodeLimit {
                actual: visited.len(),
                limit: MAX_PLOT_EXPRESSION_NODES,
            });
        }
        if let ExprView::Symbol(symbol) = node.view() {
            symbols.insert(symbol.clone());
        }
        pending.extend(node.children());
        for condition in node.domain_conditions() {
            match condition {
                DomainCondition::NonZero(value) => pending.push(value),
                DomainCondition::Predicate { args, .. } => pending.extend(args.iter()),
            }
        }
    }
    if let Some(other) = symbols.into_iter().find(|symbol| symbol != variable) {
        return Err(PlotError::UnexpectedSymbol {
            expected: variable.name().to_owned(),
            actual: other.name().to_owned(),
        });
    }
    let mut depth_cache = HashMap::new();
    expression_depth(expression, 0, &mut depth_cache)?;
    Ok(())
}

fn expression_depth(
    expression: &Expr,
    depth: usize,
    cache: &mut HashMap<Expr, usize>,
) -> Result<usize, PlotError> {
    if depth > MAX_PLOT_EXPRESSION_DEPTH {
        return Err(PlotError::ExpressionDepthLimit {
            limit: MAX_PLOT_EXPRESSION_DEPTH,
        });
    }
    if let Some(subtree_depth) = cache.get(expression) {
        if depth.saturating_add(subtree_depth.saturating_sub(1)) > MAX_PLOT_EXPRESSION_DEPTH {
            return Err(PlotError::ExpressionDepthLimit {
                limit: MAX_PLOT_EXPRESSION_DEPTH,
            });
        }
        return Ok(*subtree_depth);
    }
    let mut child_depth = 0;
    for child in expression.children() {
        child_depth = child_depth.max(expression_depth(child, depth + 1, cache)? + 1);
    }
    for condition in expression.domain_conditions() {
        match condition {
            DomainCondition::NonZero(value) => {
                child_depth = child_depth.max(expression_depth(value, depth + 1, cache)? + 1);
            }
            DomainCondition::Predicate { args, .. } => {
                for argument in args.iter() {
                    child_depth =
                        child_depth.max(expression_depth(argument, depth + 1, cache)? + 1);
                }
            }
        }
    }
    let subtree_depth = child_depth + 1;
    if depth.saturating_add(subtree_depth.saturating_sub(1)) > MAX_PLOT_EXPRESSION_DEPTH {
        return Err(PlotError::ExpressionDepthLimit {
            limit: MAX_PLOT_EXPRESSION_DEPTH,
        });
    }
    cache.insert(expression.clone(), subtree_depth);
    Ok(subtree_depth)
}

fn append_polyline(output: &mut String, segment: &mut Vec<String>) {
    if segment.is_empty() {
        return;
    }
    output.push_str("<polyline fill=\"none\" stroke=\"#000000\" stroke-width=\"1\" points=\"");
    output.push_str(&segment.join(" "));
    output.push_str("\"/>\n");
    segment.clear();
}

fn x_svg_coordinate(value: &BigRational, start: &BigRational, end: &BigRational) -> BigRational {
    if start == end {
        return BigRational::from_integer(BigInt::from(PLOT_SVG_WIDTH / 2));
    }
    let plot_width = i64::from(PLOT_SVG_WIDTH) - 2 * SVG_MARGIN;
    BigRational::from_integer(BigInt::from(SVG_MARGIN))
        + (value - start) / (end - start) * BigRational::from_integer(BigInt::from(plot_width))
}

fn y_svg_coordinate(
    value: &BigRational,
    minimum: &BigRational,
    maximum: &BigRational,
) -> BigRational {
    if minimum == maximum {
        return BigRational::from_integer(BigInt::from(PLOT_SVG_HEIGHT / 2));
    }
    let plot_height = i64::from(PLOT_SVG_HEIGHT) - 2 * SVG_MARGIN;
    let bottom = BigRational::from_integer(BigInt::from(i64::from(PLOT_SVG_HEIGHT) - SVG_MARGIN));
    let normalized = (value - minimum) / (maximum - minimum);
    bottom - normalized * BigRational::from_integer(BigInt::from(plot_height))
}

fn format_svg_number(value: &BigRational) -> String {
    let scale = BigInt::from(10).pow(SVG_DECIMAL_PLACES as u32);
    let rounded = round_quotient(value.numer() * &scale, value.denom());
    let negative = rounded.is_negative();
    let absolute = rounded.abs();
    let integer = &absolute / &scale;
    let fraction = (&absolute % &scale).to_string();
    let zeros = "0".repeat(SVG_DECIMAL_PLACES.saturating_sub(fraction.len()));
    format!(
        "{}{}.{}{}",
        if negative { "-" } else { "" },
        integer,
        zeros,
        fraction
    )
}

fn round_quotient(numerator: BigInt, denominator: &BigInt) -> BigInt {
    let negative = numerator.is_negative();
    let absolute_numerator = numerator.abs();
    let mut quotient = &absolute_numerator / denominator;
    let remainder = &absolute_numerator % denominator;
    let doubled_remainder = remainder << 1_usize;
    let halfway = doubled_remainder.cmp(denominator);
    let odd = (&quotient & BigInt::one()) == BigInt::one();
    if halfway == std::cmp::Ordering::Greater || (halfway == std::cmp::Ordering::Equal && odd) {
        quotient += 1;
    }
    if negative { -quotient } else { quotient }
}

fn escape_xml_text(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&apos;"),
            '\n' => escaped.push_str("&#10;"),
            '\r' => escaped.push_str("&#13;"),
            '\t' => escaped.push_str("&#9;"),
            value if (value as u32) < 0x20 || matches!(value as u32, 0xfffe | 0xffff) => {
                escaped.push('\u{fffd}');
            }
            value => escaped.push(value),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Signed, Zero};

    use super::{
        MAX_PLOT_EXPRESSION_DEPTH, MAX_PLOT_EXPRESSION_NODES, MAX_PLOT_PRECISION_BITS,
        MAX_PLOT_SAMPLES, MAX_PLOT_TITLE_BYTES, PlotError, PlotInterval, PlotSampleOutcome,
        sample_real_expression, sample_serialized_real_expression,
    };
    use crate::math::{BinaryPrecision, HighPrecisionReal, deserialize_expr, serialize_expr};
    use crate::{Expr, Symbol};

    fn precision(bits: u32) -> BinaryPrecision {
        BinaryPrecision::new(bits).unwrap()
    }

    fn rational(numerator: i64, denominator: i64, bits: u32) -> HighPrecisionReal {
        HighPrecisionReal::from_rational(
            &BigRational::new(BigInt::from(numerator), BigInt::from(denominator)),
            precision(bits),
        )
        .unwrap()
    }

    fn decimal_rational(value: &str) -> BigRational {
        let (whole, fraction) = value.split_once('.').unwrap();
        let numerator = BigInt::parse_bytes(format!("{whole}{fraction}").as_bytes(), 10).unwrap();
        BigRational::new(numerator, BigInt::from(10).pow(fraction.len() as u32))
    }

    fn variable() -> Symbol {
        Symbol::new("x")
    }

    fn interval(start: i64, end: i64, bits: u32) -> PlotInterval {
        PlotInterval::new(rational(start, 1, bits), rational(end, 1, bits)).unwrap()
    }

    fn defined_value(sample: &super::PlotSample) -> &HighPrecisionReal {
        match sample.outcome() {
            PlotSampleOutcome::Defined(value) => value,
            PlotSampleOutcome::Undefined(error) => panic!("expected defined sample, got {error}"),
        }
    }

    #[test]
    fn samples_sine_on_inclusive_zero_to_pi_grid() {
        let bits = 192;
        let pi = HighPrecisionReal::from_rational(
            &decimal_rational("3.14159265358979323846264338327950288419716939937510"),
            precision(bits),
        )
        .unwrap();
        let interval = PlotInterval::new(HighPrecisionReal::zero(precision(bits)), pi).unwrap();
        let expression = Expr::apply("sin", [Expr::symbol("x")]);
        let series = sample_real_expression(&expression, &variable(), &interval, 5).unwrap();
        assert_eq!(series.samples().len(), 5);
        assert_eq!(series.undefined_count(), 0);
        assert!(defined_value(&series.samples()[0]).to_rational().is_zero());
        let endpoint_error = defined_value(&series.samples()[4]).to_rational().abs();
        assert!(endpoint_error < BigRational::new(BigInt::one(), BigInt::from(10).pow(30)));
        let midpoint_error = (defined_value(&series.samples()[2]).to_rational()
            - BigRational::from_integer(BigInt::from(1)))
        .abs();
        assert!(midpoint_error < BigRational::new(BigInt::one(), BigInt::from(10).pow(30)));
        assert_eq!(series.samples()[0].x(), interval.start());
        assert_eq!(series.samples()[4].x(), interval.end());
    }

    #[test]
    fn reciprocal_pole_is_typed_and_svg_breaks_the_line() {
        let x = Expr::symbol("x");
        let reciprocal = Expr::pow(x, -1).unwrap();
        let series =
            sample_real_expression(&reciprocal, &variable(), &interval(-1, 1, 128), 5).unwrap();
        assert_eq!(series.undefined_count(), 1);
        assert!(matches!(
            series.samples()[2].outcome(),
            PlotSampleOutcome::Undefined(crate::math::NumericEvaluationError::DomainViolation(_))
        ));
        assert_eq!(series.to_table().lines().nth(3), Some("0,undefined"));
        assert_eq!(
            series
                .to_svg("reciprocal")
                .unwrap()
                .matches("<polyline ")
                .count(),
            2
        );
    }

    #[test]
    fn logarithm_skips_all_nonpositive_grid_points() {
        let expression = Expr::apply("log", [Expr::symbol("x")]);
        let series =
            sample_real_expression(&expression, &variable(), &interval(-1, 1, 128), 5).unwrap();
        assert_eq!(series.undefined_count(), 3);
        for sample in &series.samples()[..3] {
            assert!(matches!(
                sample.outcome(),
                PlotSampleOutcome::Undefined(crate::math::NumericEvaluationError::DomainViolation(
                    _
                ))
            ));
        }
        assert!(matches!(
            series.samples()[3].outcome(),
            PlotSampleOutcome::Defined(_)
        ));
        assert!(matches!(
            series.samples()[4].outcome(),
            PlotSampleOutcome::Defined(_)
        ));
    }

    #[test]
    fn grid_order_and_repeat_output_are_deterministic() {
        let expression = Expr::apply("sin", [Expr::symbol("x")]);
        let limits = interval(-1, 1, 128);
        let first = sample_real_expression(&expression, &variable(), &limits, 9).unwrap();
        let second = sample_real_expression(&expression, &variable(), &limits, 9).unwrap();
        assert_eq!(first, second);
        for pair in first.samples().windows(2) {
            assert_ne!(
                pair[0].x().compare(pair[1].x()).unwrap(),
                std::cmp::Ordering::Greater
            );
        }
        assert_eq!(first.to_table(), second.to_table());
        assert_eq!(
            first.to_svg("deterministic").unwrap(),
            second.to_svg("deterministic").unwrap()
        );
    }

    #[test]
    fn rounded_grid_coordinates_stay_monotone_and_inside_interval() {
        let limits = interval(0, 1, 2);
        let series = sample_real_expression(&Expr::symbol("x"), &variable(), &limits, 7).unwrap();
        let values: Vec<_> = series
            .samples()
            .iter()
            .map(|sample| sample.x().to_rational())
            .collect();
        assert_eq!(
            values,
            [0, 1, 1, 2, 3, 3, 4]
                .into_iter()
                .map(|numerator| BigRational::new(BigInt::from(numerator), BigInt::from(4)))
                .collect::<Vec<_>>()
        );
        for pair in values.windows(2) {
            assert!(pair[0] <= pair[1]);
            assert!(pair[1] <= limits.end().to_rational());
        }
    }

    #[test]
    fn degenerate_interval_maps_every_svg_sample_to_center() {
        let limits = interval(1, 1, 128);
        let series = sample_real_expression(&Expr::symbol("x"), &variable(), &limits, 3).unwrap();
        let svg = series.to_svg("constant x").unwrap();
        assert!(svg.contains("points=\"320.000,240.000 320.000,240.000 320.000,240.000\""));
    }

    #[test]
    fn csv_and_svg_have_stable_exact_bytes_and_escape_title() {
        let expression = Expr::symbol("x");
        let series =
            sample_real_expression(&expression, &variable(), &interval(0, 1, 128), 3).unwrap();
        assert_eq!(series.to_table(), "x,y\n0,0\n1/2,1/2\n1,1\n");
        assert_eq!(
            series.to_svg("A&B<\"'").unwrap(),
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"480\" viewBox=\"0 0 640 480\">\n<title>A&amp;B&lt;&quot;&apos;</title>\n<polyline fill=\"none\" stroke=\"#000000\" stroke-width=\"1\" points=\"24.000,456.000 320.000,240.000 616.000,24.000\"/>\n</svg>\n"
        );
    }

    #[test]
    fn serialized_c12_expression_is_sampled_through_c11() {
        let expression = Expr::apply("sin", [Expr::symbol("x")]);
        let serialized = serialize_expr(&expression).unwrap();
        assert_eq!(deserialize_expr(&serialized).unwrap(), expression);
        let series =
            sample_serialized_real_expression(&serialized, &variable(), &interval(0, 1, 128), 3)
                .unwrap();
        assert_eq!(series.samples().len(), 3);
        assert_eq!(series.undefined_count(), 0);
        assert!(matches!(
            sample_serialized_real_expression(
                "not-a-symrs-expression",
                &variable(),
                &interval(0, 1, 128),
                3
            ),
            Err(PlotError::ExpressionIo(_))
        ));
    }

    #[test]
    fn sympy_lambdify_reference_values_match_with_documented_tolerance() {
        let x = Expr::symbol("x");
        let expression = Expr::add([Expr::apply("sin", [x.clone()]), Expr::pow(x, 2).unwrap()]);
        let series =
            sample_real_expression(&expression, &variable(), &interval(0, 1, 128), 5).unwrap();
        let references = [
            "0.0",
            "0.309903959254522929596848704849389195893390980386965810676544830494398136043",
            "0.729425538604203000273287935215571388081803367940600675188616613125535000288",
            "1.24413876002333416673324195277989393533838239465922990921362526215110038889",
            "1.84147098480789650665250232163029899962256306079837106567275170999191040439",
        ];
        let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(30));
        for (sample, reference) in series.samples().iter().zip(references) {
            let error = (defined_value(sample).to_rational() - decimal_rational(reference)).abs();
            assert!(error < tolerance, "error {error} at x={}", sample.x());
        }
    }

    #[test]
    fn plot_setup_enforces_grid_precision_symbol_and_expression_limits() {
        let normal = interval(0, 1, 128);
        let identity = Expr::symbol("x");
        assert!(matches!(
            sample_real_expression(&identity, &variable(), &normal, 1),
            Err(PlotError::SampleCount { actual: 1, .. })
        ));
        assert!(matches!(
            sample_real_expression(&identity, &variable(), &normal, MAX_PLOT_SAMPLES + 1),
            Err(PlotError::SampleCount { .. })
        ));
        let series = sample_real_expression(&identity, &variable(), &normal, 2).unwrap();
        assert!(matches!(
            series.to_svg(&"x".repeat(MAX_PLOT_TITLE_BYTES + 1)),
            Err(PlotError::TitleLength { .. })
        ));
        assert!(matches!(
            PlotInterval::new(
                HighPrecisionReal::zero(precision(MAX_PLOT_PRECISION_BITS + 1)),
                HighPrecisionReal::one(precision(MAX_PLOT_PRECISION_BITS + 1))
            ),
            Err(PlotError::PrecisionLimit { .. })
        ));
        assert!(matches!(
            PlotInterval::new(rational(1, 1, 128), rational(0, 1, 128)),
            Err(PlotError::ReversedInterval)
        ));
        assert!(matches!(
            PlotInterval::new(rational(0, 1, 64), rational(1, 1, 128)),
            Err(PlotError::IntervalPrecisionMismatch { .. })
        ));
        assert!(matches!(
            sample_real_expression(
                &Expr::add([Expr::symbol("x"), Expr::symbol("y")]),
                &variable(),
                &normal,
                3
            ),
            Err(PlotError::UnexpectedSymbol { .. })
        ));

        let mut nested = Expr::symbol("x");
        for _ in 0..=MAX_PLOT_EXPRESSION_DEPTH {
            nested = Expr::apply("sin", [nested]);
        }
        assert!(matches!(
            sample_real_expression(&nested, &variable(), &normal, 3),
            Err(PlotError::ExpressionDepthLimit { .. })
        ));

        let many_powers = Expr::add(
            (2..=MAX_PLOT_EXPRESSION_NODES as i64)
                .map(|exponent| Expr::pow(Expr::symbol("x"), exponent).unwrap()),
        );
        assert!(matches!(
            sample_real_expression(&many_powers, &variable(), &normal, 3),
            Err(PlotError::ExpressionNodeLimit { .. })
        ));
    }
}
