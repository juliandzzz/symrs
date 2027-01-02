//! AArch64 leaf kernels for the infallible real arithmetic subset. The only
//! memory operands are compile-time offsets into four bounded arrays.

use std::ffi::c_void;
use std::ptr;

use super::ir::PackedStep as Step;

type Pair = [f64; 2];
type Word = [u8; size_of::<f64>()];
type Entry = unsafe extern "C" fn(*const Pair, *const Pair, *mut Pair, *mut Pair);

pub(super) struct Kernel {
    code: Executable,
    constants: Vec<Pair>,
    inputs: usize,
    scratch: usize,
    outputs: usize,
}

impl Kernel {
    pub(super) fn compile(
        inputs: usize,
        scratch: usize,
        steps: &[Step],
        outputs: &[u32],
    ) -> Option<Self> {
        if inputs > scratch
            || scratch > MAX_PAIRS
            || outputs.is_empty()
            || outputs.len() > MAX_PAIRS
            || steps.len() >= MAX_CODE_WORDS
        {
            return None;
        }
        let (words, constants) =
            Emitter::new(inputs, scratch, steps.len()).assemble(steps, outputs)?;
        // SAFETY: only the fixed leaf instruction set below is emitted. All
        // addressing was range-checked against the lengths retained here.
        let code = unsafe { Executable::new(&words) }?;
        Some(Self {
            code,
            constants,
            inputs,
            scratch,
            outputs: outputs.len(),
        })
    }

    pub(super) fn run(&self, inputs: &[Word], outputs: &mut [Word], storage: &mut [Pair]) {
        let (slots, result) = storage.split_at_mut(self.scratch);
        assert_eq!(result.len(), self.outputs);
        for (index, out) in outputs.chunks_mut(2 * self.outputs).enumerate() {
            let first = index * 2 * self.inputs;
            let second = if out.len() == self.outputs {
                first
            } else {
                first + self.inputs
            };
            for (column, input) in slots[..self.inputs].iter_mut().enumerate() {
                *input = [
                    f64::from_ne_bytes(inputs[first + column]),
                    f64::from_ne_bytes(inputs[second + column]),
                ];
            }
            // Inputs occupy a read-only prefix of the recycled slot file.
            let base = slots.as_mut_ptr();
            // SAFETY: all four buffers are sized as at compilation; stores to
            // scratch are confined to slots >= inputs. The mapping is immutable
            // and borrowed for the call, and each worker owns its storage.
            unsafe { (self.code.entry)(base, self.constants.as_ptr(), base, result.as_mut_ptr()) };
            for (lane, row) in out.chunks_exact_mut(self.outputs).enumerate() {
                for (word, pair) in row.iter_mut().zip(result.iter()) {
                    *word = pair[lane].to_ne_bytes();
                }
            }
        }
    }
}

// Limit a single mapping to 16 MiB. ADD (shifted immediate) reaches 2^12
// pages of 2^8 pairs each; larger arrays stay on the portable path.
const MAX_CODE_WORDS: usize = 1 << 22;
const MAX_PAIRS: usize = 1 << 20;

// AAPCS64: x0..x3 are arguments, x9 is volatile. Avoid v8..v15 entirely.
const INPUTS: u32 = 0;
const CONSTANTS: u32 = 1;
const SCRATCH: u32 = 2;
const OUTPUTS: u32 = 3;
const ADDRESS: u32 = 9;
const VECTORS: [u32; 24] = [
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
];

const FADD_2D: u32 = 0x4e60_d400;
const FMUL_2D: u32 = 0x6e60_dc00;
const FDIV_2D: u32 = 0x6e60_fc00;
const LDR_Q: u32 = 0x3dc0_0000;
const STR_Q: u32 = 0x3d80_0000;
const ADD_PAGE: u32 = 0x9140_0000;
const RET: u32 = 0xd65f_03c0;

struct Emitter {
    words: Vec<u32>,
    constants: Vec<Pair>,
    inputs: usize,
    locations: Vec<Option<usize>>,
    registers: [Register; VECTORS.len()],
    clock: usize,
}

#[derive(Clone, Copy, Default)]
struct Register {
    slot: Option<usize>,
    dirty: bool,
    last_use: usize,
}

impl Emitter {
    fn new(inputs: usize, scratch: usize, steps: usize) -> Self {
        Self {
            words: Vec::with_capacity((2 * steps).min(MAX_CODE_WORDS)),
            constants: vec![[1.0; 2]],
            inputs,
            locations: vec![None; scratch],
            registers: [Register::default(); VECTORS.len()],
            clock: 0,
        }
    }

    fn assemble(mut self, steps: &[Step], outputs: &[u32]) -> Option<(Vec<u32>, Vec<Pair>)> {
        for &step in steps {
            self.emit(step)?;
            if self.words.len() >= MAX_CODE_WORDS {
                return None;
            }
        }
        for (index, &slot) in outputs.iter().enumerate() {
            let source = self.read(slot)?;
            self.memory(STR_Q, source, OUTPUTS, index);
            if self.words.len() >= MAX_CODE_WORDS {
                return None;
            }
        }
        self.words.push(RET);
        Some((self.words, self.constants))
    }

    fn emit(&mut self, step: Step) -> Option<()> {
        match step {
            Step::Constant(dst, value) => {
                let dst = self.write(dst)?;
                let index = self.constants.len();
                if index == MAX_PAIRS {
                    return None;
                }
                self.constants.push([value; 2]);
                self.memory(LDR_Q, dst, CONSTANTS, index);
            }
            Step::Add(dst, a, b) | Step::Multiply(dst, a, b) => {
                // Read before replacing the destination: either operand can
                // share its slot with the result on its last use.
                let a = self.read(a)?;
                let b = self.read(b)?;
                let dst = self.write(dst)?;
                let op = if matches!(step, Step::Add(..)) {
                    FADD_2D
                } else {
                    FMUL_2D
                };
                self.binary(op, dst, a, b);
            }
            Step::Power(dst, base, n) => {
                let base = self.read(base)?;
                let dst = self.write(dst)?;
                self.power(dst, base, n);
            }
            Step::Apply(..) | Step::ImaginaryUnit(..) | Step::Min(..) | Step::Max(..) => {
                return None;
            }
        }
        Some(())
    }

    // Match binary64_integer_power: reciprocal first, then multiply selected
    // powers from low to high bits. MIN uses MAX followed by one more factor.
    fn power(&mut self, dst: u32, mut base: u32, n: i32) {
        if n == 0 {
            self.memory(LDR_Q, dst, CONSTANTS, 0);
            return;
        }
        if n == 1 || n < 0 {
            let one = self.temporary();
            self.memory(LDR_Q, one, CONSTANTS, 0);
            if n == 1 {
                self.binary(FMUL_2D, dst, one, base);
                return;
            }
            if n == -1 {
                self.binary(FDIV_2D, dst, one, base);
                return;
            }
            self.binary(FDIV_2D, one, one, base);
            base = one;
        }
        if n == 2 || n == -2 {
            self.binary(FMUL_2D, dst, base, base);
            return;
        }
        let mut remaining = n.saturating_abs();
        let mut product = (remaining & 1 != 0).then_some(base);
        let mut factor = base;
        let square = self.temporary();
        while remaining > 1 {
            remaining >>= 1;
            let take = remaining & 1 != 0;
            let target = if take && product.is_none() {
                dst
            } else {
                square
            };
            self.binary(FMUL_2D, target, factor, factor);
            factor = target;
            if take {
                if let Some(acc) = product {
                    self.binary(FMUL_2D, dst, acc, factor);
                }
                product = Some(dst);
            }
        }
        if n == i32::MIN {
            self.binary(FMUL_2D, dst, dst, base);
        }
    }

    fn read(&mut self, slot: u32) -> Option<u32> {
        let slot = slot as usize;
        if let Some(index) = *self.locations.get(slot)? {
            return Some(self.touch(index));
        }
        let index = self.assign(slot);
        let reg = self.touch(index);
        let src = if slot < self.inputs { INPUTS } else { SCRATCH };
        self.memory(LDR_Q, reg, src, slot);
        Some(reg)
    }

    fn write(&mut self, slot: u32) -> Option<u32> {
        let slot = slot as usize;
        if slot < self.inputs {
            return None;
        }
        let index = match *self.locations.get(slot)? {
            Some(index) => index,
            None => self.assign(slot),
        };
        self.registers[index].dirty = true;
        Some(self.touch(index))
    }

    fn assign(&mut self, slot: usize) -> usize {
        let index = self.evict();
        self.registers[index].slot = Some(slot);
        self.locations[slot] = Some(index);
        index
    }

    // One operation touches at most four distinct registers. Strict LRU thus
    // keeps every operand, destination and power temporary live until emitted.
    fn temporary(&mut self) -> u32 {
        let index = self.evict();
        self.touch(index)
    }

    fn touch(&mut self, index: usize) -> u32 {
        self.clock += 1;
        self.registers[index].last_use = self.clock;
        VECTORS[index]
    }

    fn evict(&mut self) -> usize {
        let index = (0..VECTORS.len())
            .min_by_key(|&i| self.registers[i].last_use)
            .expect("nonempty caller-saved register set");
        let previous = std::mem::take(&mut self.registers[index]);
        if let Some(slot) = previous.slot {
            self.locations[slot] = None;
            if previous.dirty {
                self.memory(STR_Q, VECTORS[index], SCRATCH, slot);
            }
        }
        index
    }

    fn binary(&mut self, opcode: u32, dst: u32, a: u32, b: u32) {
        self.words.push(opcode | (b << 16) | (a << 5) | dst);
    }

    fn memory(&mut self, opcode: u32, reg: u32, mut base: u32, index: usize) {
        debug_assert!(index < MAX_PAIRS);
        let index = index as u32;
        if index >= 4096 {
            // A 4096-pair bank occupies sixteen 4 KiB pages.
            let pages = (index >> 12) << 4;
            self.words
                .push(ADD_PAGE | (pages << 10) | (base << 5) | ADDRESS);
            base = ADDRESS;
        }
        self.words
            .push(opcode | ((index & 4095) << 10) | (base << 5) | reg);
    }
}

struct Executable {
    entry: Entry,
    len: usize,
}

impl Executable {
    /// # Safety
    /// `words` must implement Entry with the C ABI, preserving callee-saved
    /// registers and returning after accesses within the supplied buffers.
    unsafe fn new(words: &[u32]) -> Option<Self> {
        let len = size_of_val(words);
        #[cfg(target_os = "macos")]
        let (protection, flags) = (READ | WRITE | EXEC, PRIVATE | ANON | JIT);
        #[cfg(target_os = "linux")]
        let (protection, flags) = (READ | WRITE, PRIVATE | ANON);

        // SAFETY: anonymous private mapping; the kernel chooses its address.
        let ptr = unsafe { mmap(ptr::null_mut(), len, protection, flags, -1, 0) };
        if ptr.addr() == usize::MAX {
            return None;
        }
        if ptr.is_null() {
            // SAFETY: a successful mapping at address zero cannot be an Entry.
            unsafe { munmap(ptr, len) };
            return None;
        }
        // SAFETY: the mapping is fresh, page-aligned and exactly len bytes
        // are copied. Do not call fallible Rust code while JIT writes are enabled.
        unsafe {
            #[cfg(target_os = "macos")]
            pthread_jit_write_protect_np(0);
            ptr::copy_nonoverlapping(words.as_ptr(), ptr.cast::<u32>(), words.len());
            #[cfg(target_os = "macos")]
            {
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(ptr, len);
            }
            #[cfg(target_os = "linux")]
            {
                if mprotect(ptr, len, READ | EXEC) != 0 {
                    munmap(ptr, len);
                    return None;
                }
                __clear_cache(ptr, ptr.byte_add(len));
            }
        }
        // SAFETY: the caller guarantees the code conforms to Entry, and the
        // executable mapping is owned until Drop. Function pointers are Send + Sync.
        let entry = unsafe { std::mem::transmute::<*mut c_void, Entry>(ptr) };
        Some(Self { entry, len })
    }
}

impl Drop for Executable {
    fn drop(&mut self) {
        // SAFETY: no call can outlive its shared borrow of this unique mapping.
        unsafe { munmap(self.entry as *mut c_void, self.len) };
    }
}

const READ: i32 = 1;
const WRITE: i32 = 2;
const EXEC: i32 = 4;
const PRIVATE: i32 = 2;
#[cfg(target_os = "macos")]
const ANON: i32 = 0x1000;
#[cfg(target_os = "macos")]
const JIT: i32 = 0x800;
#[cfg(target_os = "linux")]
const ANON: i32 = 0x20;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
    -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;

    #[cfg(target_os = "macos")]
    fn pthread_jit_write_protect_np(enabled: i32);
    #[cfg(target_os = "macos")]
    fn sys_icache_invalidate(addr: *mut c_void, len: usize);
    #[cfg(target_os = "linux")]
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn __clear_cache(begin: *mut c_void, end: *mut c_void);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::numeric::eval_engine::ir::Func;

    #[test]
    fn neon_words_encode_register_fields_and_scaled_address_banks() {
        let mut emitter = Emitter::new(0, 0, 0);
        emitter.binary(FADD_2D, 0, 1, 2);
        emitter.binary(FMUL_2D, 31, 16, 7);
        emitter.binary(FDIV_2D, 17, 31, 16);
        emitter.memory(LDR_Q, 18, INPUTS, 4095);
        emitter.memory(STR_Q, 19, SCRATCH, 4096);
        emitter.memory(LDR_Q, 31, CONSTANTS, 8195);
        emitter.memory(STR_Q, 0, OUTPUTS, MAX_PAIRS - 1);
        let (words, _) = emitter.assemble(&[], &[]).unwrap();
        assert_eq!(
            words,
            [
                0x4e62_d420, // fadd v0.2d, v1.2d, v2.2d
                0x6e67_de1f, // fmul v31.2d, v16.2d, v7.2d
                0x6e70_fff1, // fdiv v17.2d, v31.2d, v16.2d
                0x3dff_fc12, // ldr q18, [x0, #65520]
                0x9140_4049, // add x9, x2, #16, lsl #12
                0x3d80_0133, // str q19, [x9]
                0x9140_8029, // add x9, x1, #32, lsl #12
                0x3dc0_0d3f, // ldr q31, [x9, #48]
                0x917f_c069, // add x9, x3, #4080, lsl #12
                0x3dbf_fd20, // str q0, [x9, #65520]
                0xd65f_03c0, // ret
            ]
        );
    }

    #[test]
    fn invalid_addresses_and_unsupported_steps_decline_compilation() {
        for step in [
            Step::ImaginaryUnit(1),
            Step::Apply(1, Func::Sqrt, 0),
            Step::Constant(0, 1.0),
            Step::Power(1, 2, 0),
            Step::Add(2, 0, 0),
        ] {
            assert!(Kernel::compile(1, 2, &[step], &[1]).is_none());
        }
        assert!(Kernel::compile(1, 1, &[], &[1]).is_none());
        assert!(Kernel::compile(1, MAX_PAIRS + 1, &[], &[0]).is_none());
    }

    #[test]
    fn spilled_values_survive_high_offsets_and_aliased_power_destinations() {
        const SLOTS: usize = 4146;
        let mut steps = vec![Step::Add(4096, 0, 1)];
        steps.extend((4097..4145).map(|i| Step::Constant(i, f64::from(i - 4096))));
        steps.push(Step::Multiply(4145, 4096, 4144));
        steps.push(Step::Power(4145, 4145, 7));
        let mut outputs = vec![0; 4097];
        outputs[4096] = 4145;
        let kernel = Kernel::compile(2, SLOTS, &steps, &outputs).expect("JIT mapping");
        let inputs = [1.0_f64, 0.25, 2.0, -2.5, 3.0, -0.5].map(f64::to_ne_bytes);
        let mut out = vec![[0; 8]; 3 * outputs.len()];
        let mut storage = vec![[0.0; 2]; SLOTS + outputs.len()];
        kernel.run(&inputs, &mut out, &mut storage);
        for (row, base) in out
            .chunks_exact(outputs.len())
            .zip([60.0_f64, -24.0, 120.0])
        {
            assert_eq!(row[4096], base.powi(7).to_ne_bytes());
        }
    }
}
