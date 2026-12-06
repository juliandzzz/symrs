use std::collections::BTreeSet;
use std::fmt::{Arguments, Write};

use super::super::super::{Orbital, TensorEquation, TensorInput};
use super::super::plan::ContractionPlan;
use super::super::schema::{self, Layout};
use super::super::{OrbitalPolynomial, OrbitalPowers};

#[derive(Clone, Copy)]
pub(super) enum Target {
    C99,
    Rust,
}

pub(super) struct Source {
    target: Target,
    text: String,
    indent: usize,
}

impl Source {
    pub(super) fn kernel(
        target: Target,
        name: &str,
        equation: &TensorEquation,
        plans: &[&ContractionPlan],
    ) -> Self {
        let mut source = Self {
            target,
            text: String::new(),
            indent: 0,
        };
        let inputs = equation
            .terms
            .iter()
            .flat_map(|term| &term.factors)
            .map(|factor| factor.tensor)
            .filter(|&tensor| tensor != TensorInput::Kronecker)
            .collect::<BTreeSet<_>>();
        let size_helper = source.open_signature(name, &inputs);
        source.check_inputs(&size_helper, inputs);
        let output = schema::powers(equation.output_spaces.iter().copied());
        source.checked_product(&size_helper, "out_need", &dimensions(output));
        source.check_buffer("output", "out_need");
        source.check_scratch(&size_helper, plans);
        match target {
            Target::C99 => {
                source.open_loop("i", "out_need");
                source.line(format_args!("output[i] = 0.0;"));
                source.close();
            }
            Target::Rust => source.line(format_args!("output[..out_need].fill(0.0);")),
        }
        source
    }

    pub(super) fn finish(mut self) -> String {
        match self.target {
            Target::C99 => self.line(format_args!("return true;")),
            Target::Rust => self.line(format_args!("Some(())")),
        }
        self.close();
        self.text
    }

    pub(super) fn line(&mut self, text: Arguments<'_>) {
        self.text.extend(std::iter::repeat_n(' ', self.indent));
        self.text
            .write_fmt(text)
            .expect("formatting to a string cannot fail");
        self.text.push('\n');
    }

    pub(super) fn open(&mut self, prefix: &str) {
        if prefix.is_empty() {
            self.line(format_args!("{{"));
        } else {
            self.line(format_args!("{prefix} {{"));
        }
        self.indent += 4;
    }

    pub(super) fn close(&mut self) {
        self.indent -= 4;
        self.line(format_args!("}}"));
    }

    pub(super) fn open_loop(&mut self, var: &str, end: &str) {
        match self.target {
            Target::C99 => self.open(&format!("for (size_t {var} = 0; {var} < {end}; ++{var})")),
            Target::Rust => self.open(&format!("for {var} in 0..{end}")),
        }
    }

    pub(super) fn open_if(&mut self, condition: &str) {
        match self.target {
            Target::C99 => self.open(&format!("if ({condition})")),
            Target::Rust => self.open(&format!("if {condition}")),
        }
    }

    pub(super) fn coefficient(&mut self, value: &str) {
        match self.target {
            Target::C99 => self.line(format_args!("static const double COEFFICIENT = {value};")),
            Target::Rust => self.line(format_args!("const COEFFICIENT: f64 = {value};")),
        }
    }

    pub(super) fn init_sum(&mut self) {
        match self.target {
            Target::C99 => self.line(format_args!("double sum = 0.0;")),
            Target::Rust => self.line(format_args!("let mut sum = 0.0;")),
        }
    }

    pub(super) fn delta(&self, left: &str, right: &str) -> String {
        match self.target {
            Target::C99 => format!("({left} == {right} ? 1.0 : 0.0)"),
            Target::Rust => format!("f64::from(u8::from({left} == {right}))"),
        }
    }

    pub(super) fn relocate(&mut self, dest: &str, start: &str, size: &str) {
        // Results move towards the beginning of the stack, so overlaps require a forward copy.
        self.open_loop("copy", size);
        self.line(format_args!("work[{dest} + copy] = work[{start} + copy];"));
        self.close();
    }

    fn open_signature(&mut self, name: &str, inputs: &BTreeSet<TensorInput>) -> String {
        let names = inputs.iter().copied().map(Layout::input_name);
        match self.target {
            Target::C99 => {
                let size_helper = format!("symrschecked_size_{name}");
                self.text.push_str(C99_HEADER);
                self.open(&format!(
                    "static bool {size_helper}(const size_t *dims, size_t rank, size_t *out)"
                ));
                self.text.push_str(C99_SIZE_BODY);
                self.close();
                let mut args = vec!["size_t n_o".to_owned(), "size_t n_v".to_owned()];
                args.extend(
                    names.map(|buffer| format!("const double *{buffer}, size_t {buffer}_len")),
                );
                args.extend([
                    "double *output, size_t output_len".into(),
                    "double *work, size_t work_len".into(),
                ]);
                self.line(format_args!("/* Counts are elements; provide valid lengths and keep output/scratch disjoint from other buffers. */"));
                self.open(&format!("bool symrs_{name}({})", args.join(", ")));
                self.line(format_args!("(void)n_o; (void)n_v;"));
                size_helper
            }
            Target::Rust => {
                let mut args = vec!["n_o: usize".to_owned(), "n_v: usize".to_owned()];
                args.extend(names.map(|buffer| format!("{buffer}: &[f64]")));
                args.extend(["output: &mut [f64]".into(), "work: &mut [f64]".into()]);
                self.open(&format!(
                    "pub fn symrs_{name}({}) -> Option<()>",
                    args.join(", ")
                ));
                self.text.push_str(RUST_SIZE_BODY);
                self.line(format_args!("let _ = (n_o, n_v);"));
                "checked_size".to_owned()
            }
        }
    }

    fn check_inputs(&mut self, helper: &str, inputs: BTreeSet<TensorInput>) {
        if inputs
            .iter()
            .any(|&tensor| matches!(Layout::of(tensor), Layout::Global(_)))
        {
            match self.target {
                Target::C99 => {
                    self.line(format_args!("if (n_v > SIZE_MAX - n_o) return false;"));
                    self.line(format_args!("const size_t n_orb = n_o + n_v;"));
                }
                Target::Rust => self.line(format_args!("let n_orb = n_o.checked_add(n_v)?;")),
            }
        }
        for tensor in inputs {
            let arg = Layout::input_name(tensor);
            let dims = match Layout::of(tensor) {
                Layout::Global(rank) => vec!["n_orb"; rank],
                Layout::Local(spaces) => spaces.iter().copied().map(dimension).collect(),
                Layout::Delta => unreachable!(),
            };
            let needed = format!("{arg}_need");
            self.checked_product(helper, &needed, &dims);
            self.check_buffer(arg, &needed);
        }
    }

    fn check_scratch(&mut self, helper: &str, plans: &[&ContractionPlan]) {
        let envelope = plans
            .iter()
            .flat_map(|p| p.peak_scratch())
            .map(OrbitalPolynomial::terms)
            .collect::<Vec<_>>();
        let sizes = envelope
            .iter()
            .flat_map(|p| p.keys().copied())
            .collect::<BTreeSet<_>>();
        for power in sizes {
            if power != [0, 0] {
                self.checked_product(helper, &shape_name(power), &dimensions(power));
            }
        }
        self.unsigned("work_need", "0", !envelope.is_empty());
        for polynomial in envelope {
            self.open("");
            self.unsigned("peak", "0", true);
            for (&power, &multiplicity) in polynomial {
                let size = shape_name(power);
                for _ in 0..multiplicity {
                    self.checked_add_assign("peak", &size);
                }
            }
            match self.target {
                Target::C99 => self.line(format_args!("if (peak > work_need) work_need = peak;")),
                Target::Rust => self.line(format_args!("work_need = work_need.max(peak);")),
            }
            self.close();
        }
        self.check_buffer("work", "work_need");
    }

    fn checked_product(&mut self, helper: &str, var: &str, dims: &[&str]) {
        let args = dims.join(", ");
        match self.target {
            Target::C99 => {
                self.line(format_args!("size_t {var};"));
                if dims.is_empty() {
                    self.line(format_args!(
                        "if (!{helper}(NULL, 0, &{var})) return false;"
                    ));
                } else {
                    let n = dims.len();
                    self.line(format_args!(
                        "if (!{helper}((const size_t[]){{{args}}}, {n}, &{var})) return false;"
                    ));
                }
            }
            Target::Rust => self.line(format_args!("let {var} = {helper}(&[{args}])?;")),
        }
    }

    fn check_buffer(&mut self, variable: &str, len: &str) {
        match self.target {
            Target::C99 => self.line(format_args!("if ({len} > SIZE_MAX / sizeof(double) || {variable}_len < {len} || ({len} != 0 && {variable} == NULL)) return false;")),
            Target::Rust => self.line(format_args!("if {variable}.len() < {len} {{ return None; }}")),
        }
    }

    fn unsigned(&mut self, var: &str, value: &str, mutable: bool) {
        match self.target {
            Target::C99 => {
                let prefix = if mutable { "" } else { "const " };
                self.line(format_args!("{prefix}size_t {var} = {value};"));
            }
            Target::Rust => {
                let prefix = if mutable { "mut " } else { "" };
                self.line(format_args!("let {prefix}{var}: usize = {value};"));
            }
        }
    }

    fn checked_add_assign(&mut self, lhs: &str, rhs: &str) {
        match self.target {
            Target::C99 => {
                self.line(format_args!("if ({rhs} > SIZE_MAX - {lhs}) return false;"));
                self.line(format_args!("{lhs} += {rhs};"));
            }
            Target::Rust => self.line(format_args!("{lhs} = {lhs}.checked_add({rhs})?;")),
        }
    }
}

pub(super) const fn dimension(orbital: Orbital) -> &'static str {
    match orbital {
        Orbital::Occupied => "n_o",
        Orbital::Virtual => "n_v",
    }
}

pub(super) fn shape_name([o, v]: OrbitalPowers) -> String {
    if [o, v] == [0, 0] {
        "1".into()
    } else {
        format!("d_{o}_{v}")
    }
}

fn dimensions([o, v]: OrbitalPowers) -> Vec<&'static str> {
    std::iter::repeat_n("n_o", o)
        .chain(std::iter::repeat_n("n_v", v))
        .collect()
}

const C99_HEADER: &str = r#"#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <float.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MIN_EXP != -1021 || DBL_MAX_EXP != 1024
#error The generated kernel requires a binary64 double type.
#endif
"#;

const C99_SIZE_BODY: &str = r#"    for (size_t i = 0; i < rank; ++i) {
        if (dims[i] == 0) { *out = 0; return true; }
    }
    size_t product = 1;
    for (size_t i = 0; i < rank; ++i) {
        if (dims[i] > SIZE_MAX / product) return false;
        product *= dims[i];
    }
    *out = product;
    return true;
"#;

const RUST_SIZE_BODY: &str = r#"    fn checked_size(dims: &[usize]) -> Option<usize> {
        if dims.contains(&0) { return Some(0); }
        dims.iter().try_fold(1_usize, |product, &n| product.checked_mul(n))
    }
"#;
