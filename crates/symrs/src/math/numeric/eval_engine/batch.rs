//! Slot-recycled execution for straight-line, infallible packed binary64 batches.

use crate::math::numeric::eval::binary64_integer_power;
use num_complex::Complex64;
use rayon::prelude::*;

use super::ir::{Func, Op, PackedStep as Step, Program};

const LANES: usize = 16;
// Keep the maximum gap between cancellation polls independent of batch size.
pub(super) const MAX_TILE_POINTS: usize = 1024;
const MIN_PARALLEL_WORK: usize = 500_000;
// At most 1 MiB of real or 2 MiB of complex scratch per worker.
const MAX_PACKED_SLOTS: usize = 8192;
type Word = [u8; size_of::<f64>()];

pub(super) struct PackedProgram {
    inputs: usize,
    steps: Vec<Step>,
    scratch: usize,
    outputs: Vec<u32>,
    supports_real: bool,
    supports_complex: bool,
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        any(target_os = "macos", target_os = "linux")
    ))]
    jit: Option<super::jit::Kernel>,
}

/// A live, infallible schedule specialized to the caller’s batch shape.
pub struct PackedBatch<'a> {
    batch: &'a PackedProgram,
    complex: bool,
    count: usize,
}

impl PackedBatch<'_> {
    /// Buffers hold native-endian, row-major f64 or complex128 values.
    pub fn run(&self, inputs: &[u8], outputs: &mut [u8]) -> Result<(), String> {
        let bytes = if self.complex {
            size_of::<Complex64>()
        } else {
            size_of::<f64>()
        };
        let length = |width: usize| width.checked_mul(self.count)?.checked_mul(bytes);
        if length(self.batch.inputs) != Some(inputs.len())
            || length(self.batch.outputs.len()) != Some(outputs.len())
        {
            return Err("packed batch shape mismatch".into());
        }
        if self.complex {
            self.batch.evaluate_complex(inputs, outputs)
        } else {
            self.batch.evaluate_real(inputs, outputs)
        }
    }
}

impl PackedProgram {
    pub(super) fn bind(&self, complex: bool, count: usize) -> Option<PackedBatch<'_>> {
        let supported = if complex {
            self.supports_complex
        } else {
            self.supports_real
        };
        supported.then_some(PackedBatch {
            batch: self,
            complex,
            count,
        })
    }

    pub(super) fn compile(program: &Program, live: &[usize]) -> Option<Self> {
        // Checked operations must retain the scalar error order. Bound storage
        // by simultaneous live values, not the total number of definitions.
        if !program.conditions.is_empty() || program.output_count == 0 {
            return None;
        }
        let (slots, scratch) = program.allocate_slots(live.iter().copied());
        if scratch > MAX_PACKED_SLOTS {
            return None;
        }
        let slot = |reg: u32| slots[reg as usize];
        let mut steps = Vec::with_capacity(live.len());
        let mut supports_real = true;
        let mut supports_complex = true;
        for &register in live {
            let dst = slots[register];
            let op = &program.instructions[register - program.input_count].op;
            steps.push(match *op {
                Op::Constant(index) => Step::Constant(dst, program.constants[index as usize]),
                Op::ImaginaryUnit => {
                    supports_real = false;
                    Step::ImaginaryUnit(dst)
                }
                Op::Add(a, b) => Step::Add(dst, slot(a), slot(b)),
                Op::Mul(a, b) => Step::Multiply(dst, slot(a), slot(b)),
                Op::Min(a, b) | Op::Max(a, b) => {
                    // Complex inputs need the checked scalar schedule to reject nonreal values.
                    supports_complex = false;
                    let compare = if matches!(op, Op::Min(..)) {
                        Step::Min
                    } else {
                        Step::Max
                    };
                    compare(dst, slot(a), slot(b))
                }
                Op::Pow(a, n) => Step::Power(dst, slot(a), n),
                Op::Func(f, a) => Step::Apply(dst, f, slot(a)),
                _ => return None,
            });
        }
        let outputs: Vec<_> = program.outputs.iter().copied().map(slot).collect();
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            any(target_os = "macos", target_os = "linux")
        ))]
        let jit = super::jit::Kernel::compile(program.input_count, scratch, &steps, &outputs);
        Some(Self {
            inputs: program.input_count,
            steps,
            scratch,
            outputs,
            supports_real,
            supports_complex,
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                any(target_os = "macos", target_os = "linux")
            ))]
            jit,
        })
    }

    pub(super) fn evaluate_real(&self, inputs: &[u8], outputs: &mut [u8]) -> Result<(), String> {
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            any(target_os = "macos", target_os = "linux")
        ))]
        if let Some(jit) = &self.jit {
            return self.chunks(
                inputs,
                outputs,
                1,
                self.scratch + self.outputs.len(),
                |rows, out, slots| jit.run(rows, out, slots),
            );
        }
        self.portable::<RealBatch>(inputs, outputs)
    }

    pub(super) fn evaluate_complex(&self, inputs: &[u8], outputs: &mut [u8]) -> Result<(), String> {
        self.portable::<ComplexBatch>(inputs, outputs)
    }

    fn portable<B: Block>(&self, inputs: &[u8], outputs: &mut [u8]) -> Result<(), String> {
        self.chunks(
            inputs,
            outputs,
            B::WORDS,
            self.scratch,
            |rows, out, slots: &mut [B]| {
                let stride = B::WORDS * self.inputs;
                let width = B::WORDS * self.outputs.len();
                for (index, block) in out.chunks_mut(LANES * width).enumerate() {
                    let rows = &rows[index * LANES * stride..];
                    let count = block.len() / width;
                    for (column, input) in slots[..self.inputs].iter_mut().enumerate() {
                        *input = B::load(&rows[column * B::WORDS..], stride, count);
                    }
                    B::execute(&self.steps, slots);
                    for (column, &source) in self.outputs.iter().enumerate() {
                        let values = &slots[source as usize];
                        for (lane, row) in block.chunks_exact_mut(width).enumerate() {
                            values.store(lane, &mut row[column * B::WORDS..]);
                        }
                    }
                }
            },
        )
    }

    fn chunks<B: Copy + Default + Send>(
        &self,
        inputs: &[u8],
        outputs: &mut [u8],
        words: usize,
        slots: usize,
        run: impl Fn(&[Word], &mut [Word], &mut [B]) + Sync,
    ) -> Result<(), String> {
        let inputs = inputs.as_chunks::<8>().0;
        let outputs = outputs.as_chunks_mut::<8>().0;
        let width = words * self.outputs.len();
        let count = outputs.len() / width;
        if count == 0 {
            return symrs_core::check_cancelled().map_err(|error| error.to_string());
        }
        let parallel = count >= parallel_min_points(self.steps.len());
        let chunk = if parallel {
            chunk_size(count)
        } else {
            count.min(MAX_TILE_POINTS)
        };
        let scratch = || vec![B::default(); slots];
        let tile = |registers: &mut [B], index, out: &mut [Word]| {
            symrs_core::check_cancelled_now().map_err(|error| error.to_string())?;
            let offset = index * chunk * words * self.inputs;
            run(&inputs[offset..], out, registers);
            Ok(())
        };
        if !parallel || count <= chunk {
            let mut registers = scratch();
            for (index, out) in outputs.chunks_mut(chunk * width).enumerate() {
                tile(&mut registers, index, out)?;
            }
            return Ok(());
        }
        let active = symrs_core::ActiveCancellation::snapshot();
        outputs
            .par_chunks_mut(chunk * width)
            .enumerate()
            .try_for_each_init(scratch, |registers, (index, out)| {
                active.enter(|| tile(registers, index, out))
            })
    }
}

trait Block: Copy + Default + Send {
    const WORDS: usize;

    fn load(column: &[Word], stride: usize, count: usize) -> Self;
    fn store(&self, lane: usize, cell: &mut [Word]);
    fn execute(steps: &[Step], registers: &mut [Self]);
}

type RealBatch = [f64; LANES];

impl Block for RealBatch {
    const WORDS: usize = 1;

    fn load(column: &[Word], stride: usize, count: usize) -> Self {
        std::array::from_fn(|lane| f64::from_ne_bytes(column[lane.min(count - 1) * stride]))
    }

    fn store(&self, lane: usize, cell: &mut [Word]) {
        cell[0] = self[lane].to_ne_bytes();
    }

    fn execute(steps: &[Step], registers: &mut [Self]) {
        for step in steps {
            match *step {
                Step::ImaginaryUnit(_) => unreachable!("real schedule checked before dispatch"),
                Step::Constant(dst, value) => registers[dst as usize] = [value; LANES],
                Step::Add(dst, a, b) => {
                    let (x, y) = (registers[a as usize], registers[b as usize]);
                    registers[dst as usize] = std::array::from_fn(|i| x[i] + y[i]);
                }
                Step::Multiply(dst, a, b) => {
                    let (x, y) = (registers[a as usize], registers[b as usize]);
                    registers[dst as usize] = std::array::from_fn(|i| x[i] * y[i]);
                }
                Step::Min(dst, a, b) | Step::Max(dst, a, b) => {
                    let (x, y) = (registers[a as usize], registers[b as usize]);
                    let compare = if matches!(step, Step::Min(..)) {
                        minimum
                    } else {
                        maximum
                    };
                    registers[dst as usize] = std::array::from_fn(|i| compare(x[i], y[i]));
                }
                Step::Power(dst, base, n) => {
                    registers[dst as usize] =
                        registers[base as usize].map(|x| binary64_integer_power(x, n));
                }
                Step::Apply(dst, f, a) => registers[dst as usize] = apply(f, registers[a as usize]),
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ComplexBatch {
    re: RealBatch,
    im: RealBatch,
}

impl Block for ComplexBatch {
    const WORDS: usize = 2;

    fn load(column: &[Word], stride: usize, count: usize) -> Self {
        Self {
            re: RealBatch::load(column, stride, count),
            im: RealBatch::load(&column[1..], stride, count),
        }
    }

    fn store(&self, lane: usize, cell: &mut [Word]) {
        cell[0] = self.re[lane].to_ne_bytes();
        cell[1] = self.im[lane].to_ne_bytes();
    }

    fn execute(steps: &[Step], registers: &mut [Self]) {
        for step in steps {
            match *step {
                Step::Min(..) | Step::Max(..) => {
                    unreachable!("complex schedule checked before dispatch")
                }
                Step::Constant(dst, value) => {
                    registers[dst as usize] = Self {
                        re: [value; LANES],
                        im: [0.0; LANES],
                    };
                }
                Step::ImaginaryUnit(dst) => {
                    registers[dst as usize] = Self {
                        re: [0.0; LANES],
                        im: [1.0; LANES],
                    };
                }
                Step::Add(dst, a, b) => {
                    let (x, y) = (registers[a as usize], registers[b as usize]);
                    registers[dst as usize] = Self {
                        re: std::array::from_fn(|i| x.re[i] + y.re[i]),
                        im: std::array::from_fn(|i| x.im[i] + y.im[i]),
                    };
                }
                Step::Multiply(dst, a, b) => {
                    let (x, y) = (registers[a as usize], registers[b as usize]);
                    registers[dst as usize] = Self {
                        re: std::array::from_fn(|i| x.re[i] * y.re[i] - x.im[i] * y.im[i]),
                        im: std::array::from_fn(|i| x.re[i] * y.im[i] + x.im[i] * y.re[i]),
                    };
                }
                Step::Power(dst, base, n) => {
                    registers[dst as usize] = registers[base as usize].map(|z| complex_power(z, n));
                }
                Step::Apply(dst, f, a) => {
                    registers[dst as usize] = registers[a as usize].map(|z| apply_complex(f, z));
                }
            }
        }
    }
}

impl ComplexBatch {
    fn map(&self, f: impl Fn(Complex64) -> Complex64) -> Self {
        let mut result = Self::default();
        for lane in 0..LANES {
            let z = f(Complex64::new(self.re[lane], self.im[lane]));
            result.re[lane] = z.re;
            result.im[lane] = z.im;
        }
        result
    }
}

/// Keep the existing cutoff for cheap kernels; large kernels can amortize
/// parallel scheduling over far fewer points. Also exported in the native ABI.
pub(super) fn parallel_min_points(instructions: usize) -> usize {
    MIN_PARALLEL_WORK
        .div_ceil(instructions.max(1))
        .clamp(2, 4096)
}

// Leave several blocks per worker available for stealing on asymmetric CPUs.
pub(super) fn chunk_size(count: usize) -> usize {
    let threads = rayon::current_num_threads();
    if threads == 1 {
        return count.clamp(1, MAX_TILE_POINTS);
    }
    count
        .div_ceil(4 * threads)
        .clamp(1, MAX_TILE_POINTS)
        .next_multiple_of(LANES)
}

pub(super) fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || a <= b { a } else { b }
}

pub(super) fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || a >= b { a } else { b }
}

pub(super) fn apply<const N: usize>(function: Func, values: [f64; N]) -> [f64; N] {
    match function {
        Func::Sin => values.map(f64::sin),
        Func::Cos => values.map(f64::cos),
        Func::Tan => values.map(f64::tan),
        Func::Exp => values.map(f64::exp),
        Func::Log => values.map(f64::ln),
        Func::Sqrt => values.map(f64::sqrt),
        Func::Sinh => values.map(f64::sinh),
        Func::Cosh => values.map(f64::cosh),
        Func::Tanh => values.map(f64::tanh),
        Func::ArcTan => values.map(f64::atan),
        Func::ArcSin => values.map(f64::asin),
        Func::ArcCos => values.map(f64::acos),
        Func::ArcSinh => values.map(f64::asinh),
        Func::ArcCosh => values.map(f64::acosh),
        Func::ArcTanh => values.map(f64::atanh),
        Func::ArcCoth => values.map(|x| (1.0 / x).atanh()),
        Func::Abs => values.map(f64::abs),
        Func::LogAbs => values.map(|x| x.abs().ln()),
    }
}

pub(super) fn complex_power(z: Complex64, exponent: i32) -> Complex64 {
    if exponent < 0 {
        let scale = z.re.abs().max(z.im.abs());
        let normalized = z / scale;
        (normalized.conj() / normalized.norm_sqr() / scale).powu(exponent.unsigned_abs())
    } else {
        z.powu(exponent.unsigned_abs())
    }
}

pub(super) fn apply_complex(function: Func, z: Complex64) -> Complex64 {
    match function {
        Func::Sin => z.sin(),
        Func::Cos => z.cos(),
        Func::Tan => z.tan(),
        Func::Exp => z.exp(),
        Func::Log => z.ln(),
        Func::Sqrt => z.sqrt(),
        Func::Sinh => z.sinh(),
        Func::Cosh => z.cosh(),
        Func::Tanh => z.tanh(),
        Func::ArcTan => z.atan(),
        Func::ArcSin if z.im == 0.0 && !z.re.is_nan() => {
            if z.re.abs() <= 1.0 {
                Complex64::new(z.re.asin(), z.im)
            } else {
                Complex64::new(
                    std::f64::consts::FRAC_PI_2.copysign(z.re),
                    z.re.abs().acosh().copysign(z.im),
                )
            }
        }
        Func::ArcCos if z.im == 0.0 && !z.re.is_nan() => {
            if z.re.abs() <= 1.0 {
                Complex64::new(z.re.acos(), -z.im)
            } else {
                let real = if z.re > 0.0 {
                    0.0
                } else {
                    std::f64::consts::PI
                };
                Complex64::new(real, z.re.abs().acosh().copysign(-z.im))
            }
        }
        Func::ArcSin => z.asin(),
        Func::ArcCos => z.acos(),
        Func::ArcSinh if z.im == 0.0 => Complex64::new(z.re.asinh(), z.im),
        Func::ArcSinh if z.re == 0.0 && z.im.abs() > 1.0 => Complex64::new(
            z.im.abs().acosh().copysign(z.re),
            std::f64::consts::FRAC_PI_2.copysign(z.im),
        ),
        Func::ArcSinh if z.re == 0.0 => Complex64::new(z.re, z.im.asin()),
        Func::ArcSinh if z.re.is_sign_negative() => -(-z).asinh(),
        Func::ArcSinh => z.asinh(),
        Func::ArcCosh if z.im == 0.0 && z.re >= 1.0 => Complex64::new(z.re.acosh(), z.im),
        Func::ArcCosh if z.im == 0.0 && z.re >= -1.0 => {
            Complex64::new(0.0, z.re.acos().copysign(z.im))
        }
        Func::ArcCosh if z.im == 0.0 && z.re < -1.0 => {
            Complex64::new((-z.re).acosh(), std::f64::consts::PI.copysign(z.im))
        }
        Func::ArcCosh => z.acosh(),
        Func::ArcTanh if z.im == 0.0 && z.re.abs() > 1.0 => Complex64::new(
            z.re.recip().atanh(),
            std::f64::consts::FRAC_PI_2.copysign(z.im),
        ),
        Func::ArcTanh if z.im == 0.0 => Complex64::new(z.re.atanh(), z.im),
        Func::ArcTanh => z.atanh(),
        Func::ArcCoth if z.im == 0.0 => {
            apply_complex(Func::ArcTanh, Complex64::new(z.re.recip(), -z.im))
        }
        Func::ArcCoth => (Complex64::new(1.0, 0.0) / z).atanh(),
        Func::Abs => z.norm().into(),
        Func::LogAbs => z.norm().ln().into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::numeric::eval_engine::execute::LinearProgram;
    use crate::math::numeric::eval_engine::ir::{Instr, RealFunction};
    use crate::{DomainCondition, Expr, Symbol};

    const COUNTS: [usize; 9] = [0, 1, 2, 3, 7, 15, 16, 17, 513];

    fn program(ops: Vec<Op>) -> Program {
        let outputs = (0..ops.len() as u32 + 2).chain([0, 2]).collect::<Vec<_>>();
        Program {
            input_count: 2,
            inputs: super::super::ir::InputSlots::new(
                &[Symbol::new("x"), Symbol::new("y")],
                "input variable",
            )
            .unwrap(),
            conditions: Vec::new(),
            output_count: outputs.len(),
            constants: vec![-1.0, -0.0],
            exact_constants: Vec::new(),
            instructions: ops.into_iter().map(|op| Instr { op }).collect(),
            outputs,
            sub_evaluators: Vec::new(),
        }
    }

    fn arithmetic() -> Vec<Op> {
        // Negation, subtraction and division retain the actual lowered order.
        let mut ops = vec![
            Op::Constant(0),
            Op::Mul(0, 1),
            Op::Add(3, 2),
            Op::Mul(1, 2),
            Op::Add(0, 5),
            Op::Pow(1, -1),
            Op::Mul(0, 7),
            Op::Constant(1),
        ];
        ops.extend(
            [i32::MIN, -9, -3, -2, -1, 0, 1, 2, 3, 4, 6, 13, i32::MAX].map(|n| Op::Pow(0, n)),
        );
        ops
    }

    fn point(index: usize) -> [f64; 2] {
        let d = 2.0_f64.powi(-27);
        match index {
            0 => [1.0 + d, 1.0 - d], // product rounds to one before addition
            1 => [-0.0, 0.0],
            2 => [0.0, -0.0],
            3 => [f64::from_bits(1), -0.5],
            4 => [-f64::MIN_POSITIVE, 0.25],
            5 => [1e155, -2.0],
            6 => [f64::NEG_INFINITY, 1.0],
            7 => [f64::INFINITY, 0.0],
            8 => [f64::from_bits(0x7ff8_0000_0000_0123), 1.25],
            9 => [1.0 + f64::EPSILON, -3.0],
            10 => [-2.0, -0.0],
            i => [0.99 - i as f64 / 256.0, i as f64 / 383.0],
        }
    }

    fn assert_bits(actual: &[u8], expected: impl Iterator<Item = f64>) {
        let mut words = actual.as_chunks::<8>().0.iter();
        for (index, value) in expected.enumerate() {
            let actual = f64::from_ne_bytes(*words.next().unwrap());
            assert_eq!(
                actual.to_bits(),
                value.to_bits(),
                "word {index}: {actual} vs {value}"
            );
        }
        assert!(words.next().is_none());
    }

    fn compare_real(program: &Program, counts: impl IntoIterator<Item = usize>) {
        program.validate().unwrap();
        let live: Vec<_> = (program.input_count..program.register_count()).collect();
        let packed = PackedProgram::compile(program, &live).unwrap();
        let linear = LinearProgram::new(program).unwrap();
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            any(target_os = "macos", target_os = "linux")
        ))]
        assert!(packed.jit.is_some(), "arithmetic should compile to NEON");
        for count in counts {
            let rows: Vec<_> = (0..count).map(point).collect();
            let inputs: Vec<_> = rows
                .as_flattened()
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect();
            let expected = linear
                .evaluate::<f64>(program, count, |i, dst| {
                    dst.copy_from_slice(&rows[i]);
                    Ok(())
                })
                .unwrap();
            let mut portable = vec![0; expected.len() * 8];
            packed
                .portable::<RealBatch>(&inputs, &mut portable)
                .unwrap();
            assert_bits(&portable, expected.iter().copied());
            let mut actual = vec![0; portable.len()];
            packed.evaluate_real(&inputs, &mut actual).unwrap();
            assert_bits(&actual, expected.into_iter());
        }
    }

    #[test]
    fn packed_batches_poll_cancellation_between_serial_tiles() {
        let program = program(vec![Op::Mul(0, 1)]);
        let packed = PackedProgram::compile(&program, &[2]).unwrap();
        let count = 4_095;
        let mut out = vec![0; count * packed.outputs.len() * 8];
        let token = symrs_core::CancellationToken::new();
        let result = symrs_core::with_cancellation(&token, || {
            packed.chunks(
                &vec![0; count * 16],
                &mut out,
                1,
                1,
                |_, tile, _: &mut [RealBatch]| {
                    tile.fill([1; 8]);
                    token.cancel();
                },
            )
        });
        assert_eq!(result.unwrap_err(), "computation cancelled");
        assert_eq!(out[0], 1);
        assert_eq!(out.last(), Some(&0));
    }

    #[test]
    fn packed_workers_observe_the_callers_cancellation_scope() {
        let program = program(vec![Op::Mul(0, 1)]);
        let packed = PackedProgram::compile(&program, &[2]).unwrap();
        let count = 16_387;
        let token = symrs_core::CancellationToken::new();
        let mut out = vec![0; count * packed.outputs.len() * 8];
        let result = symrs_core::with_cancellation(&token, || {
            packed.chunks(
                &vec![0; count * 16],
                &mut out,
                1,
                1,
                |_, _, _: &mut [RealBatch]| {
                    if let Some(active) = symrs_core::cancel::current_token() {
                        active.cancel();
                    }
                },
            )
        });
        assert!(token.is_cancelled());
        assert_eq!(result.unwrap_err(), "computation cancelled");
    }

    #[test]
    fn arithmetic_matches_scalar_and_portable_bits_for_partial_blocks() {
        compare_real(&program(arithmetic()), COUNTS);
    }

    #[test]
    fn high_slots_spill_and_reload_exactly_up_to_the_packing_limit() {
        // Keep every intermediate live so both scratch and output addressing
        // cross the 4096-pair immediate boundary.
        let chain = |slots: u32| program((1..slots - 1).map(|i| Op::Add(i, 0)).collect());
        compare_real(&chain(MAX_PACKED_SLOTS as u32), [3]);
        let over = chain(MAX_PACKED_SLOTS as u32 + 1);
        let scalar = LinearProgram::new(&over).unwrap();
        assert!(scalar.packed(false, 1).is_none());
        assert!(scalar.packed(true, 1).is_none());
    }

    #[test]
    fn complex_lanes_match_scalar_for_all_elementary_functions_and_branch_lips() {
        let mut ops = arithmetic();
        let imaginary = 2 + ops.len() as u32;
        ops.extend([
            Op::ImaginaryUnit,
            Op::Mul(0, imaginary),
            Op::Add(1, imaginary),
        ]);
        let functions = [
            Func::Sin,
            Func::Cos,
            Func::Tan,
            Func::Exp,
            Func::Log,
            Func::Sqrt,
            Func::Sinh,
            Func::Cosh,
            Func::Tanh,
            Func::ArcTan,
            Func::ArcSin,
            Func::ArcCos,
            Func::ArcSinh,
            Func::ArcCosh,
            Func::ArcTanh,
            Func::ArcCoth,
            Func::Abs,
            Func::LogAbs,
        ];
        ops.extend(functions.map(|f| Op::Func(f, 0)));
        let program = program(ops);
        program.validate().unwrap();
        let linear = LinearProgram::new(&program).unwrap();
        assert!(linear.packed(false, 1).is_none());
        for count in COUNTS {
            let rows: Vec<_> = (0..count)
                .map(|i| {
                    let [a, b] = point(i);
                    [Complex64::new(a, b), Complex64::new(b, -0.25)]
                })
                .collect();
            let inputs: Vec<_> = rows
                .as_flattened()
                .iter()
                .flat_map(|z| [z.re, z.im])
                .flat_map(f64::to_ne_bytes)
                .collect();
            let expected = linear
                .evaluate::<Complex64>(&program, count, |i, dst| {
                    dst.copy_from_slice(&rows[i]);
                    Ok(())
                })
                .unwrap();
            let mut out = vec![0; expected.len() * 16];
            linear
                .packed(true, count)
                .unwrap()
                .run(&inputs, &mut out)
                .unwrap();
            assert_bits(&out, expected.into_iter().flat_map(|z| [z.re, z.im]));
        }
    }

    #[test]
    fn packed_shapes_are_checked_before_the_kernel_runs() {
        let program = program(vec![Op::Add(0, 1)]);
        let evaluator = crate::math::numeric::eval_engine::execute::Evaluator::new(program);
        let batch = evaluator.packed(false, 1).unwrap();
        let mut output = [0x55; 8];
        assert!(batch.run(&[0; 15], &mut output).is_err());
        assert_eq!(output, [0x55; 8]);
        assert!(batch.run(&[0; 16], &mut output[..7]).is_err());
        assert_eq!(output, [0x55; 8]);
        assert!(
            evaluator
                .packed(false, usize::MAX)
                .unwrap()
                .run(&[], &mut [])
                .is_err()
        );
    }

    #[test]
    fn complex_recycles_operands_across_parallel_chunks() {
        let mut ops = vec![Op::Mul(0, 1)];
        for src in 2..1100 {
            ops.push(if src % 2 == 0 {
                Op::Mul(src, 1)
            } else {
                Op::Add(src, 0)
            });
        }
        let mut program = program(ops);
        program.outputs = vec![1100, 0, 1100];
        program.output_count = program.outputs.len();
        let linear = LinearProgram::new(&program).unwrap();
        let count = 513;
        let rows: Vec<_> = (0..count)
            .map(|i| [Complex64::new(i as f64, -2.5), Complex64::new(0.9, 0.25)])
            .collect();
        let inputs: Vec<_> = rows
            .as_flattened()
            .iter()
            .flat_map(|z| [z.re, z.im])
            .flat_map(f64::to_ne_bytes)
            .collect();
        let expected = linear
            .evaluate::<Complex64>(&program, count, |i, dst| {
                dst.copy_from_slice(&rows[i]);
                Ok(())
            })
            .unwrap();
        let mut out = vec![0; expected.len() * 16];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| {
            linear
                .packed(true, count)
                .unwrap()
                .run(&inputs, &mut out)
                .unwrap()
        });
        assert_bits(&out, expected.into_iter().flat_map(|z| [z.re, z.im]));
    }

    #[test]
    fn guards_and_fallible_steps_never_reach_a_packed_kernel() {
        let mut guarded = program(vec![Op::Add(0, 1)]);
        guarded
            .conditions
            .push(DomainCondition::NonZero(Expr::symbol("x")));
        let special = program(vec![Op::RealFunc(RealFunction::Heaviside, 0)]);
        for program in [guarded, special] {
            let linear = LinearProgram::new(&program).unwrap();
            assert!(linear.packed(false, 1).is_none());
            assert!(linear.packed(true, 1).is_none());
        }
    }
}
