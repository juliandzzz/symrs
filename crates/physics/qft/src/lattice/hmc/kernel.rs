//! Standalone matrix-kernel source for a fixed staple plan and color count.

use std::alloc::Layout;
use std::fmt::Write;

use super::GaugeError;
use super::action::{GaugeForce, weight};
use super::geometry::OrientedLink;
use super::path::MultiplicationSide;

impl GaugeForce {
    /// Emits C99 `void name(const double *links, double beta, double *out)`.
    /// Links follow [`Self::links`], with row-major interleaved real/imaginary
    /// pairs. Output has the same layout for one matrix. The caller supplies
    /// correctly sized buffers, finite data, and a finite coupling.
    pub fn to_c(&self, colors: usize, name: &str) -> Result<String, GaugeError> {
        self.render(colors, name, Language::C99)
    }

    /// Emits Rust `pub fn name(links: &[f64; INPUT_LEN], beta: f64) -> [f64; 2*N*N]`.
    /// Uses the same input ordering and numeric conventions as [`Self::to_c`].
    pub fn to_rust(&self, colors: usize, name: &str) -> Result<String, GaugeError> {
        self.render(colors, name, Language::Rust)
    }

    fn render(&self, colors: usize, name: &str, language: Language) -> Result<String, GaugeError> {
        validate_name(name)?;
        let cells = colors
            .checked_mul(colors)
            .and_then(|n| n.checked_mul(2))
            .filter(|_| colors >= 2)
            .ok_or(GaugeError::KernelSize)?;
        let input = cells
            .checked_mul(self.links().len())
            .ok_or(GaugeError::KernelSize)?;
        Layout::array::<f64>(input).map_err(|_| GaugeError::KernelSize)?;
        let offset = |index| {
            cells
                * self
                    .links()
                    .binary_search(&index)
                    .expect("stencil link collected")
        };
        let mut source = language.open(name, colors, cells, input);
        if matches!(language, Language::Rust) {
            source.push_str(if self.staples().is_empty() {
                "    let sum = [0.0; M];\n"
            } else {
                "    let mut sum = [0.0; M];\n    let mut product = [0.0; M];\n"
            });
        }
        for term in self.staples() {
            if let Some((first, rest)) = term.links.split_first() {
                language.seed(&mut source, *first, offset(first.index));
                for link in rest {
                    language.multiply(&mut source, name, offset(link.index), link.dagger);
                }
            } else {
                language.identity(&mut source);
            }
            language.accumulate(&mut source, weight(&term.coefficient)?);
        }
        language.finish(&mut source, name, offset(self.target_link()), self.side());
        Ok(source)
    }
}

#[derive(Clone, Copy)]
enum Language {
    C99,
    Rust,
}

impl Language {
    fn open(self, name: &str, colors: usize, cells: usize, input: usize) -> String {
        match self {
            Self::C99 => C_HEADER
                .replace("$NAME", name)
                .replace("$COLORS", &colors.to_string())
                .replace("$CELLS", &cells.to_string()),
            Self::Rust => RUST_HEADER
                .replace("$NAME", name)
                .replace("$COLORS", &colors.to_string())
                .replace("$CELLS", &cells.to_string())
                .replace("$INPUT", &input.to_string()),
        }
    }

    fn seed(self, source: &mut String, link: OrientedLink, offset: usize) {
        let (index, sign) = if link.dagger {
            ("2 * (c*N + r)", "-")
        } else {
            ("i", "")
        };
        match self {
            Self::C99 => writeln!(
                source,
                concat!(
                    "    for (size_t r = 0; r < N; ++r) for (size_t c = 0; c < N; ++c) {{
",
                    "        size_t i = 2 * (r*N + c), j = {0} + {1};
",
                    "        product[i] = links[j]; product[i+1] = {2}links[j+1];
",
                    "    }}"
                ),
                offset, index, sign
            ),
            Self::Rust => writeln!(
                source,
                concat!(
                    "    for r in 0..N {{ for c in 0..N {{
",
                    "        let i = 2 * (r*N + c); let j = {0} + {1};
",
                    "        product[i] = links[j]; product[i+1] = {2}links[j+1];
",
                    "    }}}}"
                ),
                offset, index, sign
            ),
        }
        .expect("writing to String cannot fail");
    }

    fn identity(self, source: &mut String) {
        source.push_str(match self {
            Self::C99 => {
                "    for (size_t i = 0; i < M; ++i) product[i] = 0.0;
    for (size_t r = 0; r < N; ++r) product[2*r*(N+1)] = 1.0;
"
            }
            Self::Rust => {
                "    product.fill(0.0);
    for r in 0..N { product[2*r*(N+1)] = 1.0; }
"
            }
        });
    }

    fn multiply(self, source: &mut String, name: &str, offset: usize, dagger: bool) {
        match self {
            Self::C99 => writeln!(
                source,
                "    {name}_multiply(product, product, links + {offset}, {});",
                i32::from(dagger)
            ),
            Self::Rust => writeln!(
                source,
                "    product = multiply(&product, &links[{offset}..], {dagger});"
            ),
        }
        .expect("writing to String cannot fail");
    }

    fn accumulate(self, source: &mut String, coefficient: f64) {
        match self {
            Self::C99 => writeln!(
                source,
                "    for (size_t i = 0; i < M; ++i) sum[i] += ({coefficient:.17e}) * product[i];"
            ),
            Self::Rust => writeln!(
                source,
                "    for i in 0..M {{ sum[i] += ({coefficient:.17e}) * product[i]; }}"
            ),
        }
        .expect("writing to String cannot fail");
    }

    fn finish(self, source: &mut String, name: &str, target: usize, side: MultiplicationSide) {
        match self {
            Self::C99 => {
                let link = format!("links + {target}");
                let (a, b) = ordered(side, link.as_str(), "sum");
                writeln!(source, "    {name}_multiply(product, {a}, {b}, 0);")
                    .expect("writing to String cannot fail");
                source.push_str(C_FINISH);
            }
            Self::Rust => {
                let link = format!("&links[{target}..]");
                let (a, b) = ordered(side, link.as_str(), "&sum");
                writeln!(source, "    let product = multiply({a}, {b}, false);")
                    .expect("writing to String cannot fail");
                source.push_str(RUST_FINISH);
            }
        }
    }
}

fn ordered<T>(side: MultiplicationSide, link: T, staple: T) -> (T, T) {
    match side {
        MultiplicationSide::Left => (link, staple),
        MultiplicationSide::Right => (staple, link),
    }
}

fn validate_name(name: &str) -> Result<(), GaugeError> {
    const RESERVED: &str = concat!(
        "as async auto await become bool box break case char const continue crate default do ",
        "double dyn else enum extern false final float fn for gen goto if impl in inline int let ",
        "long loop macro match mod move mut override priv pub ref register restrict return Self ",
        "self short signed sizeof static struct super switch trait true try type typedef typeof ",
        "union unsafe unsized unsigned use virtual void volatile where while yield ",
        "main size_t ptrdiff_t max_align_t wchar_t NULL offsetof"
    );
    let mut bytes = name.bytes();
    if bytes.next().is_some_and(|b| b.is_ascii_alphabetic())
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !RESERVED
            .split_ascii_whitespace()
            .any(|keyword| keyword == name)
    {
        Ok(())
    } else {
        Err(GaugeError::KernelName(name.to_owned()))
    }
}

const C_HEADER: &str = concat!(
    "#include <stddef.h>

",
    "static void $NAME_multiply(double *out, const double *left, const double *right, int dagger) {
",
    "    const size_t n = $COLORS;
",
    "    double product[$CELLS];
",
    "    for (size_t r = 0; r < n; ++r) for (size_t c = 0; c < n; ++c) {
",
    "        double re = 0.0, im = 0.0;
",
    "        for (size_t k = 0; k < n; ++k) {
",
    "            size_t i = 2*(r*n+k), j = 2*(dagger ? c*n+k : k*n+c);
",
    "            double a = left[i], b = left[i+1], x = right[j], y = dagger ? -right[j+1] : right[j+1];
",
    "            re += a*x - b*y; im += a*y + b*x;
",
    "        }
",
    "        size_t i = 2*(r*n+c); product[i] = re; product[i+1] = im;
",
    "    }
",
    "    for (size_t i = 0; i < $CELLS; ++i) out[i] = product[i];
",
    "}

",
    "void $NAME(const double *links, double beta, double *out) {
",
    "    const size_t N = $COLORS, M = $CELLS;
",
    "    double sum[$CELLS] = {0}, product[$CELLS];
",
    "    (void)M;
",
);

const C_FINISH: &str = concat!(
    "    double scale = -beta / (double)N, mean = 0.0;
",
    "    for (size_t r = 0; r < N; ++r) mean += product[2*r*(N+1)+1] / (double)N;
",
    "    for (size_t r = 0; r < N; ++r) for (size_t c = 0; c < N; ++c) {
",
    "        size_t i = 2*(r*N+c), j = 2*(c*N+r);
",
    "        out[i] = r == c ? 0.0 : scale*(0.5*product[i] - 0.5*product[j]);
",
    "        out[i+1] = scale*(r == c ? product[i+1] - mean : 0.5*product[i+1] + 0.5*product[j+1]);
",
    "    }
",
    "}
",
);

const RUST_HEADER: &str = concat!(
    "pub fn $NAME(links: &[f64; $INPUT], beta: f64) -> [f64; $CELLS] {
",
    "    const N: usize = $COLORS;
",
    "    const M: usize = $CELLS;
",
    "    fn multiply(left: &[f64], right: &[f64], dagger: bool) -> [f64; M] {
",
    "        let mut product = [0.0; M];
",
    "        for r in 0..N { for c in 0..N {
",
    "            let i = 2*(r*N+c);
",
    "            for k in 0..N {
",
    "                let l = 2*(r*N+k); let j = 2*(if dagger { c*N+k } else { k*N+c });
",
    "                let (a, b, x, y) = (left[l], left[l+1], right[j], if dagger { -right[j+1] } else { right[j+1] });
",
    "                product[i] += a*x - b*y; product[i+1] += a*y + b*x;
",
    "            }
",
    "        }}
",
    "        product
",
    "    }
",
);

const RUST_FINISH: &str = concat!(
    "    let scale = -beta / N as f64;
",
    "    let mean: f64 = (0..N).map(|r| product[2*r*(N+1)+1] / N as f64).sum();
",
    "    let mut out = [0.0; M];
",
    "    for r in 0..N { for c in 0..N {
",
    "        let (i, j) = (2*(r*N+c), 2*(c*N+r));
",
    "        out[i] = if r == c { 0.0 } else { scale*(0.5*product[i] - 0.5*product[j]) };
",
    "        out[i+1] = scale*(if r == c { product[i+1] - mean } else { 0.5*product[i+1] + 0.5*product[j+1] });
",
    "    }}
",
    "    out
",
    "}
",
);
