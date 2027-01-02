//! Source packaging, sparse coordinate metadata, and the common batch layout.

use std::fmt::Write as _;

use super::super::ad::SparsityPattern;
use super::{Entry, KernelError, KernelLanguage, SparseStorage, bound};

pub(super) struct Emitter<'a> {
    language: KernelLanguage,
    namespace: &'a str,
    source: String,
    batch: String,
    max_source_bytes: usize,
}

impl<'a> Emitter<'a> {
    pub(super) fn new(
        language: KernelLanguage,
        namespace: &'a str,
        inputs: usize,
        nnz: usize,
        max_source_bytes: usize,
    ) -> Self {
        let mut source = String::new();
        let batch = match language {
            KernelLanguage::C99 => begin_c(&mut source, namespace, inputs, nnz),
            KernelLanguage::Rust => begin_rust(&mut source, namespace),
        };
        let mut emitter = Self {
            language,
            namespace,
            source,
            batch,
            max_source_bytes,
        };
        emitter.count("inputs", inputs);
        emitter.count("nnz", nnz);
        emitter
    }

    pub(super) fn metadata(&mut self, pattern: &SparsityPattern, storage: SparseStorage) {
        self.count("rows", pattern.rows());
        self.count("cols", pattern.cols());
        self.indices("column_indices", pattern.column_indices());
        match storage {
            SparseStorage::Csr => self.indices("row_offsets", pattern.row_offsets()),
            SparseStorage::Coo => {
                let rows = pattern
                    .row_offsets()
                    .windows(2)
                    .enumerate()
                    .flat_map(|(row, offsets)| std::iter::repeat_n(row, offsets[1] - offsets[0]))
                    .collect::<Vec<_>>();
                self.indices("row_indices", &rows);
            }
        }
    }

    pub(super) fn entry(&mut self, entry: Entry) -> Result<(), KernelError> {
        let suffix = format!("value_{}", entry.index);
        let name = match self.language {
            KernelLanguage::C99 => format!("{}_{suffix}", self.namespace),
            KernelLanguage::Rust => suffix.clone(),
        };
        let args = self.emit_scalar(&entry, &suffix, &name);
        let output = point_index("output", entry.index);
        let batch = &mut self.batch;
        match (self.language, entry.optimized) {
            (KernelLanguage::C99, true) => writeln!(
                batch,
                "    for (size_t point = 0; point < points; ++point) {{\n        {output} = {name}({args});\n    }}\n    for (size_t point = 0; point < points; ++point) {{\n        if (!isfinite({output})) return SYMRS_CODEGEN_NONFINITE_RESULT;\n    }}"
            ),
            (KernelLanguage::C99, false) => {
                let separator = if args.is_empty() { "" } else { ", " };
                writeln!(
                    batch,
                    "    for (size_t point = 0; point < points; ++point) {{\n        const int status = {name}({args}{separator}&{output});\n        if (status != SYMRS_CODEGEN_OK) return status;\n    }}"
                )
            }
            (KernelLanguage::Rust, true) => writeln!(
                batch,
                "    for point in 0..points {{\n        {output} = {name}({args});\n    }}\n    for point in 0..points {{\n        if !{output}.is_finite() {{ return Err(KernelRuntimeError::NonFiniteResult); }}\n    }}"
            ),
            (KernelLanguage::Rust, false) => writeln!(
                batch,
                "    for point in 0..points {{\n        {output} = {name}({args})?;\n    }}"
            ),
        }
        .expect("writing to String cannot fail");
        bound(
            "generated source bytes",
            self.source.len() + self.batch.len(),
            self.max_source_bytes,
        )
    }

    pub(super) fn finish(mut self) -> Result<String, KernelError> {
        self.source.push_str(&self.batch);
        match self.language {
            KernelLanguage::C99 => {
                let name = self.namespace;
                writeln!(self.source, "    return SYMRS_CODEGEN_OK;\n}}\n\nint {name}_values(const double *restrict input, size_t input_len, double *restrict output, size_t output_len) {{\n    return {name}_batch(input, input_len, 1, output, output_len);\n}}")
                    .expect("writing to String cannot fail");
            }
            KernelLanguage::Rust => self.source.push_str(
                "    Ok(())\n}\n\npub fn values(input: &[f64], output: &mut [f64]) -> Result<(), KernelRuntimeError> {\n    batch(input, 1, output)\n}\n}\n",
            ),
        }
        bound(
            "generated source bytes",
            self.source.len(),
            self.max_source_bytes,
        )?;
        Ok(self.source)
    }

    fn emit_scalar(&mut self, entry: &Entry, suffix: &str, name: &str) -> String {
        let source = &mut self.source;
        let function = if entry.optimized {
            suffix
        } else {
            "symrs_codegen_evaluate"
        };
        let (_, body) = entry
            .source
            .split_once(&format!("{function}("))
            .expect("documented scalar emitter entrypoint");
        match self.language {
            KernelLanguage::C99 => {
                let result = if entry.optimized { "double" } else { "int" };
                write!(source, "\nstatic inline {result} {name}(")
            }
            KernelLanguage::Rust => write!(source, "\n#[inline]\nfn {name}("),
        }
        .expect("writing to String cannot fail");

        // C99 guarantees 127 parameters, including the checked output pointer.
        // Wider entries bind the same scalar locals from symbol-major storage.
        if entry.inputs.len() <= 126 {
            source.push_str(body);
            return entry
                .inputs
                .iter()
                .map(|&i| point_index("input", i))
                .collect::<Vec<_>>()
                .join(", ");
        }
        let (_, tail) = body.split_once(')').expect("scalar parameter list");
        let (result, statements) = tail.split_once('{').expect("scalar function body");
        match self.language {
            KernelLanguage::C99 => {
                source.push_str("const double *input, size_t points, size_t point");
                if !entry.optimized {
                    source.push_str(", double *out");
                }
            }
            KernelLanguage::Rust => source.push_str("input: &[f64], points: usize, point: usize"),
        }
        writeln!(source, "){result}{{").expect("writing to String cannot fail");
        let binding = match self.language {
            KernelLanguage::C99 => "const double",
            KernelLanguage::Rust => "let",
        };
        for (slot, &column) in entry.inputs.iter().enumerate() {
            let input = point_index("input", column);
            writeln!(source, "    {binding} x{slot} = {input};")
                .expect("writing to String cannot fail");
        }
        source.push_str(statements);
        "input, points, point".to_owned()
    }

    fn count(&mut self, key: &str, value: usize) {
        match self.language {
            KernelLanguage::C99 => writeln!(
                self.source,
                "enum {{ {}_{key} = {value} }};",
                self.namespace
            ),
            KernelLanguage::Rust => writeln!(
                self.source,
                "pub const {}: usize = {value};",
                key.to_ascii_uppercase()
            ),
        }
        .expect("writing to String cannot fail");
    }

    fn indices(&mut self, key: &str, values: &[usize]) {
        match self.language {
            KernelLanguage::C99 => {
                let length = values.len().max(1);
                write!(
                    self.source,
                    "const size_t {}_{key}[{length}] = {{",
                    self.namespace
                )
                .expect("writing to String cannot fail");
                if values.is_empty() {
                    self.source.push('0');
                }
                write_indices(&mut self.source, values);
                self.source.push_str("};\n");
            }
            KernelLanguage::Rust => {
                write!(
                    self.source,
                    "pub const {}: [usize; {}] = [",
                    key.to_ascii_uppercase(),
                    values.len()
                )
                .expect("writing to String cannot fail");
                write_indices(&mut self.source, values);
                self.source.push_str("];\n");
            }
        }
    }
}

fn begin_c(source: &mut String, name: &str, inputs: usize, nnz: usize) -> String {
    source.push_str(concat!(
        "#include <math.h>\n#include <stddef.h>\n#include <stdint.h>\n\n",
        "#ifndef SYMRS_SPARSE_RUNTIME_STATUS_DEFINED\n#define SYMRS_SPARSE_RUNTIME_STATUS_DEFINED\n",
        "enum symrs_codegen_status {\n",
        "    SYMRS_CODEGEN_OK = 0, SYMRS_CODEGEN_DOMAIN_ERROR = 1,\n",
        "    SYMRS_CODEGEN_INVALID_INPUT = 2, SYMRS_CODEGEN_NONFINITE_RESULT = 3,\n",
        "    SYMRS_CODEGEN_BAD_OUTPUT = 4\n};\n#endif\n\n",
    ));
    let mut batch = format!(
        "\nint {name}_batch(const double *restrict input, size_t input_len, size_t points, double *restrict output, size_t output_len) {{\n"
    );
    let width = inputs.max(nnz);
    if width != 0 {
        writeln!(
            batch,
            "    if (points > SIZE_MAX / {width}) return SYMRS_CODEGEN_BAD_OUTPUT;"
        )
        .expect("writing to String cannot fail");
    }
    writeln!(batch, "    if (input_len != {inputs} * points || output_len != {nnz} * points ||\n        (input_len != 0 && input == NULL) || (output_len != 0 && output == NULL)) return SYMRS_CODEGEN_BAD_OUTPUT;")
        .expect("writing to String cannot fail");
    batch.push_str(
        "    for (size_t i = 0; i < input_len; ++i) {\n        if (!isfinite(input[i])) return SYMRS_CODEGEN_INVALID_INPUT;\n    }\n",
    );
    batch
}

fn begin_rust(source: &mut String, name: &str) -> String {
    writeln!(source, "pub mod {name} {{").expect("writing to String cannot fail");
    source.push_str(concat!(
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]\n",
        "pub enum KernelRuntimeError { BadShape, DomainViolation, NonFiniteInput, NonFiniteResult }\n",
        "#[allow(dead_code)]\ntype CodegenRuntimeError = KernelRuntimeError;\n\n",
    ));
    concat!(
        "\npub fn batch(input: &[f64], points: usize, output: &mut [f64]) -> Result<(), KernelRuntimeError> {\n",
        "    if points.checked_mul(INPUTS) != Some(input.len()) || points.checked_mul(NNZ) != Some(output.len()) {\n",
        "        return Err(KernelRuntimeError::BadShape);\n    }\n",
        "    if input.iter().any(|value| !value.is_finite()) { return Err(KernelRuntimeError::NonFiniteInput); }\n",
    ).to_owned()
}

fn point_index(buffer: &str, column: usize) -> String {
    if column == 0 {
        format!("{buffer}[point]")
    } else {
        format!("{buffer}[{column} * points + point]")
    }
}

fn write_indices(source: &mut String, values: &[usize]) {
    for chunk in values.chunks(16) {
        source.push_str("\n    ");
        for value in chunk {
            write!(source, "{value}, ").expect("writing to String cannot fail");
        }
    }
    if !values.is_empty() {
        source.push('\n');
    }
}
