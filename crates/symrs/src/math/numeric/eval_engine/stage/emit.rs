//! Straight-line scalar definitions inside one loop, no horizon-sized temporaries.

use super::{Func, Guard, Instruction, Operation, StageProgram};
use crate::math::{
    SymbolAssumptionKind,
    numeric::codegen::{finite_literal, validate_function_name},
};
use std::fmt::Write;

impl StageProgram {
    /// C99 ABI: `int name(const double *input, double *output)`. Buffers must
    /// be disjoint and cover the required lengths; zero means success.
    pub fn emit_c(&self, name: &str) -> Result<String, String> {
        self.source(name, Target::C, false)
    }

    /// Rust ABI: `fn name(input: &[f64], output: &mut [f64]) -> bool`.
    /// True means success; discard the outputs if the return value is false.
    pub fn emit_rust(&self, name: &str) -> Result<String, String> {
        self.source(name, Target::Rust, false)
    }

    pub(super) fn source(
        &self,
        name: &str,
        target: Target,
        ranged: bool,
    ) -> Result<String, String> {
        validate_function_name(name).map_err(|e| e.to_string())?;
        if name == "size_t" {
            return Err("reserved stage name".into());
        }
        let mut s = match target {
            Target::Rust => format!(
                "pub fn {name}(input: &[f64], output: &mut [f64]) -> bool {{
    if input.len() < {} || output.len() != {} {{ return false; }}
",
                self.input_len, self.output_len
            ),
            Target::C => {
                let bounds = if ranged {
                    ", size_t start, size_t end"
                } else {
                    ""
                };
                format!(
                    "#include <math.h>
#include <stddef.h>
int {name}(const double *restrict input, double *restrict output{bounds}) {{
"
                )
            }
        };
        if self.output_len == 0 {
            s.push_str(match target {
                Target::Rust => {
                    "    true
}
"
                }
                Target::C => {
                    "    (void)input; (void)output; return 0;
}
"
                }
            });
            return Ok(s);
        }
        s.push_str(match target {
            Target::Rust => {
                "    let mut valid = true;
"
            }
            Target::C => {
                "    (void)input;
    int valid = 1;
"
            }
        });
        let (prefix, body) = self.instructions.split_at(self.preheader);
        target.definitions(&mut s, prefix, "    ")?;
        match target {
            Target::Rust => writeln!(s, "    for k in 0..{} {{", self.stages),
            Target::C if ranged => writeln!(s, "    for (size_t k = start; k < end; ++k) {{"),
            Target::C => writeln!(s, "    for (size_t k = 0; k < {}; ++k) {{", self.stages),
        }
        .unwrap();
        target.definitions(&mut s, body, "        ")?;
        for (i, &(guard, r)) in self.guards.iter().enumerate() {
            target.validity_checkpoint(&mut s, i, "        ");
            writeln!(s, "        valid &= {};", target.test(guard, r)).unwrap();
        }
        for (i, &r) in self.stores.iter().enumerate() {
            writeln!(s, "        output[k * {} + {i}] = r{r};", self.stores.len()).unwrap();
        }
        s.push_str(match target {
            Target::Rust => {
                "    }
    valid
}
"
            }
            Target::C => {
                "    }
    return !valid;
}
"
            }
        });
        Ok(s)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Target {
    C,
    Rust,
}

impl Target {
    fn definitions(
        self,
        s: &mut String,
        instructions: &[Instruction],
        indent: &str,
    ) -> Result<(), String> {
        for (i, &Instruction { dst, op }) in instructions.iter().enumerate() {
            self.validity_checkpoint(s, i, indent);
            symrs_core::check_cancelled().map_err(|e| e.to_string())?;
            let rhs = self.expression(op);
            match self {
                Self::C => writeln!(
                    s,
                    "{indent}const double r{dst} = {rhs};
{indent}valid &= !!isfinite(r{dst});"
                ),
                Self::Rust => writeln!(
                    s,
                    "{indent}let r{dst}: f64 = {rhs};
{indent}valid &= r{dst}.is_finite();"
                ),
            }
            .unwrap();
        }
        Ok(())
    }

    // A long single SSA chain of isfinite tests makes clang optimization
    // superlinear on wide bodies. Materialize one partial result per group
    // without branching or disabling optimization of the arithmetic itself.
    fn validity_checkpoint(self, s: &mut String, i: usize, indent: &str) {
        if matches!(self, Self::C) && i != 0 && i.is_multiple_of(32) {
            writeln!(
                s,
                "{indent}{{ volatile int partial = valid; valid = partial; }}"
            )
            .unwrap();
        }
    }

    fn expression(self, op: Operation) -> String {
        use Operation::*;
        let binary = |c: &str, rust: &str, a: usize, b: usize| match self {
            Self::C => format!("{c}(r{a},r{b})"),
            Self::Rust => format!("r{a}.{rust}(r{b})"),
        };
        match op {
            Load(i) if i.stride == 0 => format!("input[{}]", i.offset),
            Load(i) => format!("input[{} + k * {}]", i.offset, i.stride),
            Literal(bits) => finite_literal(f64::from_bits(bits)),
            Add(a, b) => format!("r{a} + r{b}"),
            Mul(a, b) => format!("r{a} * r{b}"),
            Recip(a) => format!("1.0 / r{a}"),
            Unary(f, a) => self.unary(f, &format!("r{a}")),
            Min(a, b) => binary("fmin", "min", a, b),
            Max(a, b) => binary("fmax", "max", a, b),
            Atan2(a, b) => binary("atan2", "atan2", a, b),
            CopySign(a, b) => binary("copysign", "copysign", a, b),
            Power(a, b) => binary("pow", "powf", a, b),
            Fma(a, b, c) => match self {
                Self::C => format!("fma(r{a},r{b},r{c})"),
                Self::Rust => format!("r{a}.mul_add(r{b},r{c})"),
            },
        }
    }

    fn unary(self, f: Func, x: &str) -> String {
        use Func::*;
        let name = match f {
            ArcTan => "atan",
            ArcSin => "asin",
            ArcCos => "acos",
            ArcSinh => "asinh",
            ArcCosh => "acosh",
            ArcTanh => "atanh",
            ArcCoth => return self.unary(ArcTanh, &format!("(1.0 / {x})")),
            LogAbs => return self.unary(Log, &self.unary(Abs, x)),
            Abs if matches!(self, Self::C) => "fabs",
            Log if matches!(self, Self::Rust) => "ln",
            _ => f.name(),
        };
        match self {
            Self::C => format!("{name}({x})"),
            Self::Rust => format!("{x}.{name}()"),
        }
    }

    fn test(self, guard: Guard, r: usize) -> String {
        use SymbolAssumptionKind::*;
        let x = format!("r{r}");
        let abs = || self.unary(Func::Abs, &x);
        match guard {
            Guard::Sign(kind, truth) => {
                let test = match kind {
                    Real => {
                        return match self {
                            Self::Rust => truth.to_string(),
                            Self::C => u8::from(truth).to_string(),
                        };
                    }
                    Positive => format!("{x} > 0.0"),
                    Negative => format!("{x} < 0.0"),
                    NonNegative => format!("{x} >= 0.0"),
                    NonPositive => format!("{x} <= 0.0"),
                    NonZero => format!("{x} != 0.0"),
                    Integer => match self {
                        Self::Rust => format!("{x}.trunc() == {x}"),
                        Self::C => format!("trunc({x}) == {x}"),
                    },
                };
                if truth { test } else { format!("!({test})") }
            }
            Guard::AtLeastOne => format!("{x} >= 1.0"),
            Guard::Inside => format!("{} < 1.0", abs()),
            Guard::Outside => format!("{} > 1.0", abs()),
        }
    }
}
