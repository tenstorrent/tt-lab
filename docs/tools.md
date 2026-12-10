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

## Cross-tile protocol check (`tools/fwcheck`)

`tools/fwcheck/fwcheck.py` replays the firmware's protocols between tiles, chips and the host (the
command handshake, the barriers and gathers, the exchange across chips, the strip chains, the decode
helper's task and the prefill helpers' tasks, the KV cache and prefill staging in DRAM) from the
Rust source itself: it parses that source, compiles every function `brisc_main` reaches into Python,
and runs every tile of each image's mapping, with one to eleven helpers, on a model of the hardware
the firmware drives (L1 words, the NoC's command buffers and counters, the PCIe windows, DRAM,
BRISC's store buffer and its L0 data cache). The host's side is the one part written by hand. Over
decode and prefill commands it checks for deadlock, waits that can't be satisfied or can miss their
value, counters that don't count up by one, posts nobody awaits, unordered accesses to the same bytes
(L1, DRAM, host memory), NoC reads of bytes BRISC stored without draining them, BRISC loads of
lines its L0 cache held from before another agent's write, accesses outside the L1 map, and branches
on data the replay doesn't model (the router's choice is supplied per scenario). `make.py :test` runs
it with one and seven helpers (`--quick`), its planted-bug tests (`test_fwcheck.py`) and its
regression cases from fuzzing its front end against rustc (`regress.py`); `python3
tools/fwcheck/fwcheck.py --src src/fw --gen _out/fw/gen` runs every helper count.

Prior art: like Miri, Rust's MIR interpreter, it runs the program's own code rather than a
hand-written model, and its claim that one replay covers every interleaving is the Kahn process
network argument: tiles block only on counters that only grow and no branch depends on timing, so
every schedule computes the same values. That makes it a lighter alternative to model checking a
separate model of the protocol with TLA+ or SPIN, and Aeneas (Rust to Lean via Charon's MIR) is the
route from checking these properties mapping by mapping to proving them for all mappings.

The subset it reads; anything else is refused at its file:line. The trusted layer, hw.rs and
tensix.rs, with `isa.rs` and the generated `sfpu` module, are its primitives, not compiled. A
tensix.rs function (its trait impls' too: Writer's waits, Drop) is Tensix instructions and config
words to the replay (not modeled) unless it touches BRISC's memory, waits or calls outside tensix.rs
(the NoC, `hw::at`), and then it needs its own primitive (`PRIMITIVE_FNS` in rs_compile.py): the
Tensix waits (`tensix::wait`, `Queued::wait`; `Queued::wait_fenced`: the wait, then a fence), the L1
buffer views (`Buf`, `View`: their addresses, and `get`/`set` as BRISC loads and stores; two buffers
of one phase may not overlap), and the typed jobs' footprints: an SFPU or add job's unpack reads its
view and its pack writes its view; a matvec or token-group block reads its strip (the first block of
a job its inputs too) and writes its output rows. They stay in flight until a wait for the packer (a
wait for unpacker 0 completes only the unpacks), and an unpack of bytes BRISC stored without a drain
is reported. An unwaited `Queued` has nothing to model: a path that drops one doesn't link.
- Items: `fn` and `const fn` (const generics; type parameters without bounds; closure parameters,
  `impl FnMut(..)`, whose calls run the caller's closure); `const`; `static` only as
  `AtomicU32`/`AtomicBool` or constant tables; structs with named fields or a tuple newtype; enums
  without fields or with named ones; inherent `impl` blocks; `type`; `use`; `mod`. No traits or
  `macro_rules` outside the trusted layer.
- Statements: `let` with identifier, tuple, slice and struct patterns; `if`, `if let`, `match` (with
  guards), `while`, `loop` with `break value`, `for` over ranges, arrays and slices with `zip`,
  `enumerate`, `rev`, `skip`, `take`, `map`, `any`, `all`; `return`, `continue`. No labels, `?`,
  `let`-`else` or `@` patterns.
- Expressions: integer, float and bool arithmetic with Rust's wrapping rules per type; `as` casts;
  `record as *const T as usize` for an L1 record's address (the only pointer form); closures; the
  integer, `Option`, slice and atomic methods the firmware uses. No `unsafe` or `asm!`, and no
  macros but `cfg!`, `assert!` in const context, `offset_of!`, the Tensix-word macros and
  `unroll8!`.
- L1 records: a `#[repr(C)]` struct of `Vol` words placed with `hw::at`; its fields are addresses by
  C layout, `.get()`/`.set()` loads and stores.
- Waits: `while COND {}` or `while COND { fence(); }` reading only L1 words and NoC registers.

## Running the tools in a sandbox

WebAssembly is a portable bytecode with no access to the machine it runs on beyond what its host
grants, and WASI is the system interface such a program gets: files in the directories it is handed,
and nothing else. fwcheck, `sfpu.py`, `constants_h.py` and the router test run unchanged on CPython
built for WASI (under wasmtime), with the same outputs. That matters more as agents write and run
more of a project's tooling: in that sandbox a tool sees only the directories it is given, with no
network, no other files and no subprocesses, so a tool an agent wrote, or one an agent runs, can't
reach beyond what it was handed.
