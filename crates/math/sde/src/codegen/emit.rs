//! Standalone Monte Carlo kernel templates and their model-specific bindings.

use std::fmt::Write;

pub(super) fn emit(
    rust: bool,
    dimensions: usize,
    drivers: usize,
    parameters: usize,
    weighted: bool,
    evaluators: &str,
) -> String {
    let (mut source, template, step_argument) = if rust {
        (
            format!(
                "const SDE_DIMENSIONS: usize = {dimensions};
const SDE_PARAMETERS: usize = {parameters};
const SDE_DRIVERS: usize = {drivers};
const SDE_PREFIX: usize = SDE_DIMENSIONS + 1 + SDE_PARAMETERS;
const SDE_STEP_LEN: usize = SDE_PREFIX + 1 + SDE_DRIVERS;

"
            ),
            include_str!("emit/kernel.rs.in"),
            "&values",
        )
    } else {
        (
            format!(
                "#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {{
    SDE_DIMENSIONS = {dimensions},
    SDE_PARAMETERS = {parameters},
    SDE_DRIVERS = {drivers},
    SDE_PREFIX = SDE_DIMENSIONS + 1 + SDE_PARAMETERS,
    SDE_STEP_LEN = SDE_PREFIX + 1 + SDE_DRIVERS
}};

"
            ),
            include_str!("emit/kernel.c.in"),
            "values",
        )
    };
    source.push_str(evaluators.trim_end());
    source.push_str("\n\n");
    let mut active = true;
    for line in template.lines() {
        match line {
            "@weighted" => active = weighted,
            "@unweighted" => active = !weighted,
            "@end" => active = true,
            "@next_states" => {
                for i in 0..dimensions {
                    writeln!(source, "                sde_step_{i}({step_argument}),")
                        .expect("writing to a String cannot fail");
                }
            }
            _ if active => {
                source.push_str(line);
                source.push('\n');
            }
            _ => {}
        }
    }
    source
}
