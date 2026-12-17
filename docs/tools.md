# Development tools

Notes on the tools used to develop and check tt-lab.

## A/B device timing (`tools/ab.py`)

To decide whether a change is faster, compare the two builds with `tools/ab.py`, fixing the
pair count and the smallest effect worth having before running:

```sh
python3 tools/ab.py a/tt-lab b/tt-lab --min-effect 0.5 --pairs 10 --ledger ab.jsonl -- \
    run --hf ~/models/gpt-oss-20b-hf --device -p "Hi" --chips 1 -n 4
```

Every run adds `--check --profile`, so each timed run must also match the proxy exactly. The
verdict is faster, slower, no difference, or inconclusive, from a bootstrap interval over
interleaved pairs of device cycles/token. The ledger records hashes of both binaries and all
input files with the raw cycles, and refuses to repeat a comparison it already holds. Both
builds must be made with `./make.py --env PROFILE=1`: a normal build has no stage marks and
refuses `--profile`.

## Resetting a Blackhole device (`tools/bh_reset.rs`)

`_out/bh-reset` (built by `./make.py :build`) checks a set of Blackhole chips and, when asked, resets
their Tensix tiles without an ASIC reset, in about 0.6 s for four chips where `tt-smi -r` takes about
20 s:

```sh
_out/bh-reset                     # check: reads only
_out/bh-reset healthy             # the check, then a four-instruction BRISC program on every Tensix
_out/bh-reset reset               # healthy, the reset, healthy again
_out/bh-reset asic                # an ASIC reset, then reset
```

`--device 0,1` names the chips (`/dev/tenstorrent/N`; default every one present). Chips linked by
Ethernet are reset together, every step on all of them before the next, so name all of them or none.
It holds every chip it names open exclusively for its whole run, so a chip another process has open is
refused before anything is touched. While it runs it asks the driver for the power tt-lab asks for:
the maximum AI clock, the GDDR PHYs awake and the Tensix tiles enabled, not the L2CPU. The check never
reads a RISC register of a tile whose clock is off.

The reset is the ARC firmware's whole-grid Tensix tile reset, with every RISC held and the NOC drained
first. It clears each Tensix's thread state, semaphores, pending waits, configuration, NIU, overlay
and command FIFOs; Dst, L1 and DRAM survive it, so a small BRISC program zeroes them. It never resets
the ASIC or touches firmware.

`asic` first resets the ASIC through the driver, as tt-umd does, then waits until each chip is back on
the bus and its firmware has booted, trained DRAM and restarted its heartbeat; Ethernet links may
still be training (`check` shows them).

It needs tt-kmd 2.11.0 or later: its ARC messages go through the driver, which owns the ARC's queue.

Exit 0 healthy, 2 not (the last line says why), 3 a PCIe path that doesn't answer, 1 an error.

## SFPU kernel compiler (`tools/sfpu.py`)

The firmware's SFPU code is written in `src/fw/kernels.sfpu` and compiled by `tools/sfpu.py` (Python
3.12 or later, standard library only) into Rust: one function per kernel, a straight-line sequence
of SFPU instructions written with `src/fw/isa.rs`'s instruction structs. `./make.py` runs it as

```sh
python3 tools/sfpu.py src/fw/kernels.sfpu src/fw/isa.rs -o _out/fw/gen/sfpu.rs
```

and the firmware includes the result as its `sfpu` module (without `-o`, the Rust goes to stdout).
`./make.py :test` runs the compiler's self-test, `python3 tools/sfpu.py --self-test`.

**The input.** Python syntax, parsed and never executed. Each `@sfpu(...)` function is a kernel, and
each `@sfpu_helper()` function a vector-valued helper (plain arguments, one returned vector) inlined
where it is called, named arguments and nested expressions included; helpers have no register ABI,
and recursion and helper compile-time parameters are unsupported. Expressions emit left to right and
stores stay in source order. A kernel's options:

- `inputs={'x': 4}` binds an argument to an LReg on entry, `outputs={'y': 5}` a result on exit (the
  function's return names must match), and `preserve=(6,)` keeps writable LRegs unchanged. An input
  that isn't preserved may be clobbered after its last use.
- `templates=('base',)`: u32 const generic Dst offsets. `offsets=('row',)`: run-time u32 Dst
  offsets, in the function's arguments with its vectors. Both take affine expressions (`+`, `-`,
  integer multipliers) and can't be assigned or used as vectors; template values are checked to be
  0..1023 by const assertions, while a run-time offset and every address made from it are the
  caller's to keep in 0..1023 (no run-time check).
- `addrmods=('step',)`: compile-time AddrMod numbers, after the templates in the const generic list,
  usable only as a load's or store's `addrmod` and checked to be 0..3.
- `bits=('pattern',)`: run-time u32 values for `sfploadi` and scalar arithmetic, after the offsets
  in the arguments; each is loaded with two halfword loads at run time.
- `constants={11: 0x3F800000}`: exact bit patterns the caller has placed in LRegs 11..14. An
  `sfploadi` of a matching value (in an inlined helper too) reads the register instead; nothing sets
  them up. Inputs can't be bound to them, and no other register is assumed to hold any value.
- `replay=True`: the body is at most 32 constant instructions (no run-time parameters or scalar
  assignments), and `NAME_INSTRUCTION_COUNT` gives its length with any copies or NOPs the compiler
  added. The caller records and replays it and owns its LReg inputs and RWC and configuration
  effects; the compiler emits no REPLAY.

The operations:

- `sfpload(offset, fmt='fp32'|'bf16', addrmod=0)` and `sfpstore(value, offset, ...)`: Dst
  instruction offsets 0..1023, not byte addresses (BH ignores the field's upper bits, so larger
  offsets alias); the caller configures the AddrMod.
- `sfpadd(a, b, negate_b=True)` (subtracts b), `sfpmul(a, b)`, `sfpmad(a, b, c,
  negate_product=True)` (c - a*b), `sfpmuli(a, imm)` (a raw BF16 immediate; `sfpmul` of a loaded
  constant is not folded into it), `sfpiadd(a, imm)` (a signed 12-bit immediate added to the raw
  bits, flags unchanged).
- `sfploadi(bits)`: the raw 32 bits in every lane, reading LReg 8, 9 or 10 on an exact match, else
  one BF16-immediate load when the low 16 bits are zero and two halfword loads otherwise. `ZERO`
  names the zero constant.
- `sfpabs(a)`, `sfpneg(a)`, `sfpsetsgn(a, sign=0|1)` (the sign bit alone, NaN payloads kept),
  `sfpsetexp(a, exponent)` (a's exponent from exponent's low eight bits), `sfprecip(a)` (BH's
  approximate reciprocal), `sfpmin(a, b)` and `sfpmax(a, b)` (SFPSWAP; b is a constant register or a
  vector that dies there, since SFPSWAP leaves the other extreme in it), `sfpround(a, fmt='bf16',
  rounding='nearest')` (SFPSTOCHRND's nearest BF16 conversion, ties away from zero; stochastic
  rounding is not exposed), `sfpshft2(a, mode='rotate')` (each eight-lane group rotated right a
  lane).
- `a, b, c, d = sfptransp(a, b, c, d)` transposes four vectors, and an eight-vector form both
  groups: operands are moved into LRegs 0..3 or 0..7 (a cyclic shuffle with no free register is
  refused), all eight are clobbered, the results come out in the matching registers, and a preserved
  or live-through value, or an output binding that doesn't fit, is refused. It is unconditional
  only.
- `setrwc(dst=0)` sets the Dst RWC and its carry to 0..15, in source order, with no wait; it isn't
  an SFPU cycle and leaves the other RWC fields and the dependency tracking alone.
- `add32(a, b)` and `sub32(a, b)`: u32 arithmetic, wrapping, on scalar parameters, literals and
  scalar results; scalar assignments are pure Rust expressions (never inside a predicate) that can
  feed `sfploadi` or Dst addresses. Python's own arithmetic operators are for offsets only.
- `with sfpsetcc(test, cc='lt0'|'gte0'|'eq0'|'ne0'):` (the raw signed bits against zero; -0 is
  `lt0`) or `with sfpiadd(test, -1, cc='gte0'|'lt0'):` (the signed integer sum) runs a region in the
  lanes it selects. Regions don't nest. A name assigned inside keeps its old value in the other
  lanes (a new name is local to the region), stores inside are masked, and leaving disables
  predication and clears the flags (as SFPENCC(0,0,0,10)).

Not supported: loops, other Python, scheduling, `sfpnop` (the compiler adds the gaps BH needs), load
macros, and scalar parameters to helpers.

**The output.** Each kernel becomes an `#[inline(always)]` Rust function taking its run-time
parameters (with const generics for its templates and AddrMods), headed by a comment with its
register contract (inputs, outputs, preserved and written LRegs) and what the caller owns; each
instruction carries its source line. Constant instructions are emitted with `tti!` and the rest
built at run time through `hw::push`. Only LRegs 0..7 are allocated; 8, 9 and 10 are the hardware's
constants (0.8373, 0 and 1), 11..14 the caller's, and the rest are untouched. The caller provides
Dst, configuration, enabled lanes and condition codes, the synchronization with the other engines,
and the bound inputs.

**What it checks.** Registers are allocated with no spills, inserting the copies inputs, tied
operands and masked merges need; the allocator is deliberately simple, so a block that could fit may
still be refused. Every kernel is checked against the LReg reads BH's interlock misses after a late
write: a rotate that reads the previous ADD's, MUL's or MAD's result (or a kernel input,
conservatively) gets an SFPNOP, and an instruction or mode outside the modeled set is refused.
Arithmetic is never reassociated; the one fusion is an `sfpadd` of a finite BF16-exact constant into
SFPADDI, when the other operand dies there and its output binding allows it (or removing a
single-use constant load pays for the copy). Each kernel's effects (the LRegs whose entry values
reach a result, its outputs and clobbers, its Dst accesses in order, its net RWC change) are read
from the emitted instructions, not from the allocator's view: a result that depends on an LReg not
declared, or a write to a preserved one, fails the compilation, and the self-test checks them.
Engine hazards and configuration beyond that are the caller's.

## Cross-tile protocol check (`tools/fwcheck`)

fwcheck checks the protocols between tiles, chips and the host: the command handshake, barriers and
gathers, the exchange between chips, the strip chains, the helper tiles' tasks, and the KV cache and
prefill staging in DRAM. It reads them from the Rust source itself rather than from a hand-written
model, so a change to a protocol is checked as written.

**How it works.** fwcheck parses the firmware (`src/fw`) and compiles every function `brisc_main`
reaches into Python. It then runs every tile of an image's mapping, plus the host, on a model of
the hardware the firmware drives: L1 words, the NoC's command buffers and counters, the PCIe windows
between chips, DRAM, and BRISC's store buffer and L0 data cache. The host's side (the words it
writes before the firmware starts, the commands, the handshake) comes from source too
(`src/host/tt_backend.rs`), with each scenario's placement and DRAM plan. The scenarios cover
prefill and decode commands on each image, with the firmware's helper count (`TT_HELPERS`, a
build-time constant), and one starts the strip chain's counts just short of 2^32 so anything that
wraps wrong fails.

One replay covers every interleaving, not just the one a test run happens to see. That's the Kahn
process network argument: tiles block only on counters that only grow, and no branch depends on
timing, so every schedule computes the same values. fwcheck enforces those conditions as it runs,
and the engine tracks the order between accesses with vector clocks.

**What it catches**, by category:

- **Progress:** deadlocks, waits that can never be satisfied, waits for a value that can be missed,
  and posts nobody waits for.
- **Synchronization discipline:** counters that don't count up by one from one writer, and
  increments a wait could count in place of another agent's.
- **Races and ordering:** two accesses to the same bytes (L1, DRAM, host memory), one a write, with
  nothing ordering them; this covers NoC transfers in flight, the Tensix's unpacks and packs while
  their jobs are unwaited, NoC reads still in flight when a tile moves on to its next command, and
  host stores read back without a fence between (the hazard on hosts with weaker memory ordering
  than x86). A pack outside a typed job's view (a `Pacr` written here, `pack_row_groups`, a
  `TileJob`'s) writes where the packer's base, output format, strides and destination counters put
  it, followed through the instructions and config writes that set them; one it can't place is
  refused.
- **Stale data:** NoC reads of bytes BRISC stored without draining them, and BRISC loads that hit
  an L0 cache line from before another agent's write.
- **Layout:** accesses outside the image's L1 map (`layout.rs`'s `L1_MAP`, evaluated from the
  source) and overlapping buffers within one phase.
- **Arithmetic:** what a debug build would panic on, though the firmware is built without overflow
  checks: overflow of `+ - *`, unary `-`, `abs`, `pow`, `next_multiple_of` and integer sums,
  oversized shifts, a `clamp` whose bounds cross, out-of-range buffer accesses. An intended wrap
  says so (`wrapping_add` and the rest).
- **Coverage:** a branch on data the replay doesn't model (values the Tensix computes) is an
  error, so nothing goes unreplayed. The router's choice is the one such value, supplied per
  scenario.

**Running it.** `./make.py :test` runs it on every image, then its planted-bug tests and
regression cases (`test_fwcheck.py`), with the report in `_out/fwcheck.log`. By hand:

```sh
python3 tools/fwcheck/fwcheck.py --src src/fw --gen _out/fw/gen --host src/host
```

`--image NAME` and `--only TEXT` narrow it to one image or the scenarios whose label contains
TEXT.

**Reading a finding.** Each scenario prints one line, `ok` or `FAIL`, followed by up to 20
findings. A finding names the tile (or `host`), the call path into the firmware with file:line,
and what went wrong: e.g. the wait that never finishes and the word it reads, or for a race, the
region, the bytes and the two unordered accesses. The fix is usually a missing wait, fence or
drain at one of the two sites named. Code outside the subset fwcheck reads is refused at its
file:line before anything runs.

**Adding a check.** The checker has three parts. The Rust-subset front end (`rs_parse.py`,
`rs_compile.py`, `rs_rt.py`, with `rs_run.py` and `regress.rs`) and the replay engine
with its hardware model (`engine.py`) know nothing of this firmware. `host_model.py` is the
firmware's part: the tiles and the host as `main.rs` sets them up, the trusted layer's functions as
the checker's primitives, the scenarios and the router oracle. A new hazard goes in `engine.py`; a
new scenario or primitive in `host_model.py`. Each comes with a planted-bug test in
`test_fwcheck.py`: an in-memory edit of the source that reintroduces the bug, and the message the
replay must fail with. A front-end bug found by fuzzing against rustc becomes a minimized case in
`regress.rs`, with rustc's answer in its header.

Prior art: like Miri, Rust's MIR interpreter, it runs the program's own code rather than a model of
it. That makes it a lighter alternative to model checking a separate model of the protocol with
TLA+ or SPIN. Aeneas (Rust to Lean via Charon's MIR) is the route from checking these properties
mapping by mapping to proving them for all mappings.

### The subset it reads

Anything else is refused at its file:line.

- The trusted layer, `hw.rs` and `tensix.rs`, with `isa.rs` and the generated `sfpu` module, are
  primitives, not compiled. A `tensix.rs` function is Tensix instructions and config words to the
  replay unless it touches BRISC's memory, waits or calls outside `tensix.rs`; then it needs its
  own primitive (`PRIMITIVE_FNS` in `rs_compile.py`). The host's trusted layer is `platform.rs`'s
  primitives, read as their signatures alone (stores and loads through a tile's window, the
  fences), and `tt_backend.rs`'s wait for a command's end.
- Items: `fn` and `const fn` (const generics, unbounded type parameters, `impl FnMut(..)` closure
  parameters); `const`; `static` only as `AtomicU32`/`AtomicBool` or constant tables; structs with
  named fields or a tuple newtype; enums without fields or with named ones; inherent `impl`
  blocks; `type`; `use`; `mod`. No traits or `macro_rules` outside the trusted layer.
- Statements: `let` with identifier, tuple, slice and struct patterns; `if`, `if let`, `match`
  (with guards), `while`, `loop` with `break value`, and `for` over ranges, arrays and slices with
  the common iterator adapters; `return`, `continue`. No labels, `?`, `let`-`else` or `@`
  patterns.
- Expressions: integer, float and bool arithmetic with Rust's rules per type; `as` casts;
  `record as *const T as usize` for an L1 record's address (the only pointer form); closures; the
  integer, `Option`, slice and atomic methods the firmware uses. No `unsafe` or `asm!`, and no
  macros but `cfg!`, `assert!` in const context, `offset_of!`, the Tensix-word macros and
  `unroll8!`. A Tensix word `push`ed outside the trusted layer is an instruction's struct literal,
  so the replay reads its fields.
- L1 records: a `#[repr(C)]` struct of `Vol` words placed with `hw::at`; its fields are addresses
  by C layout, `.get()`/`.set()` loads and stores.
- Waits: `while COND {}` or `while COND { fence(); }`, reading only L1 words and NoC registers.

## Running the tools in a sandbox

WebAssembly is a portable bytecode with no access to the machine it runs on beyond what its host
grants, and WASI is the system interface such a program gets: files in the directories it is handed,
and nothing else. fwcheck, `sfpu.py` and the router test run unchanged on CPython built for WASI
(under wasmtime), with the same outputs. That matters more as agents write and run more of a
project's tooling: in that sandbox a tool sees only the directories it is given, with no network, no
other files and no subprocesses, so a tool an agent wrote, or one an agent runs, can't reach beyond
what it was handed.
