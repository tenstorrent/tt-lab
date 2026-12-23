# tt-lab

`tt-lab` runs OpenAI's gpt-oss-20b and gpt-oss-120b on Tenstorrent Blackhole chips, with no
framework or compute library between the model and the hardware. One program holds the whole stack:
a host runtime in Rust, persistent BRISC firmware in Rust on every Tensix tile (its SFPU code from a
small kernel compiler at build time), a bit-exact host model of the device's arithmetic (the device
proxy), and a CPU reference. It is meant to stay small enough to read in a sitting: with the public
ttsim source beside it, the whole path from a prompt to the chip's registers is source you can read
line by line.

| Model | Chips | Tiles |
|---|---|---|
| gpt-oss-20b | one Blackhole (`--chips 1`) | 96: 8 workers with 11 helpers each |
| gpt-oss-20b or -120b | four Blackhole (`--chips 4`) | 88 a chip: 8 workers with 10 helpers each |

Attention, the expert matvecs, norms and activations all run on the Tensix tiles; four-chip runs
exchange activations over PCIe peer-to-peer, not through the host. The host tokenizes, samples, and
serves. Scope: Linux (x86-64 first), the gpt-oss checkpoints, one sequence at a time. This is an
inference and hardware experimentation project, not a production serving framework.

## Build

Prerequisites: Python 3.12 or later (for the build only), a C compiler driver as `cc` (rustc links
through it), and four components of Rust 1.100.1: `rustc`, `rust-std` (the host's prebuilt
standard library), `rust-src` (the firmware, embedded in the executable, builds Rust's base
libraries from it) and `rustfmt` (`:test` checks the formatting). Unpack Rust's official tarballs
into `~/rust-1.100.1` (no installer, nothing written outside that directory):

```sh
cd ~
curl -fLO https://static.rust-lang.org/dist/2026-11-27/rustc-1.100.1-x86_64-unknown-linux-gnu.tar.xz
curl -fLO https://static.rust-lang.org/dist/2026-11-27/rust-src-1.100.1.tar.xz
curl -fLO https://static.rust-lang.org/dist/2026-11-27/rust-std-1.100.1-x86_64-unknown-linux-gnu.tar.xz
curl -fLO https://static.rust-lang.org/dist/2026-11-27/rustfmt-1.100.1-x86_64-unknown-linux-gnu.tar.xz
echo "e8e8f0a79da23a7526aea34f2da59e96ea8f51e4ef5e5a3831f71f41e63a495e  rustc-1.100.1-x86_64-unknown-linux-gnu.tar.xz" | sha256sum -c
echo "7fa2b6310c255785f6567c5745b38a7c75070703f777d0c8c53a867019b31128  rust-src-1.100.1.tar.xz" | sha256sum -c
echo "27c6ff8ce7d6a968dc98c74e0c214a92a1e7b61d7c2b027189040bc649a4bdc1  rust-std-1.100.1-x86_64-unknown-linux-gnu.tar.xz" | sha256sum -c
echo "26c96dbf9253c9be9c340233d91ca9e385095335fd8a97a2698373e188620461  rustfmt-1.100.1-x86_64-unknown-linux-gnu.tar.xz" | sha256sum -c

mkdir ~/rust-1.100.1
tar -C ~/rust-1.100.1 --strip-components=2 -xf rustc-1.100.1-x86_64-unknown-linux-gnu.tar.xz rustc-1.100.1-x86_64-unknown-linux-gnu/rustc
tar -C ~/rust-1.100.1 --strip-components=2 -xf rust-src-1.100.1.tar.xz rust-src-1.100.1/rust-src
tar -C ~/rust-1.100.1 --strip-components=2 -xf rust-std-1.100.1-x86_64-unknown-linux-gnu.tar.xz rust-std-1.100.1-x86_64-unknown-linux-gnu/rust-std-x86_64-unknown-linux-gnu
tar -C ~/rust-1.100.1 --strip-components=2 -xf rustfmt-1.100.1-x86_64-unknown-linux-gnu.tar.xz rustfmt-1.100.1-x86_64-unknown-linux-gnu/rustfmt-preview

rm rustc-1.100.1-x86_64-unknown-linux-gnu.tar.xz rust-src-1.100.1.tar.xz rust-std-1.100.1-x86_64-unknown-linux-gnu.tar.xz \
    rustfmt-1.100.1-x86_64-unknown-linux-gnu.tar.xz
```

These are the x86-64 tarballs, and x86-64 is the only host tt-lab is built and tested on. The
build also knows the aarch64 and riscv64 host triples (the same four components, from those hosts'
tarballs), but tt-lab hasn't been built or run natively on either.

Then, from the tt-lab directory:

```sh
./make.py :build
```

The binary is `_out/tt-lab`; Rust is expected at `~/rust-1.100.1` (`--env RUST_PATH=DIR`
overrides it). The default build targets x86-64-v3 (AVX2). On a host with AVX-512,
`./make.py --env X86_64_V4=1 :build` loads the weights and runs the device proxy faster, with
identical results. On riscv64 the build targets RVA23U64, as LLVM's `sifive-p870-d` (a
superset at VLEN 128).

## Get the weights

`tt-lab` reads OpenAI's published checkpoints from a local directory (`config.json`,
`tokenizer.json`, `model.safetensors.index.json` and the shards it names). It downloads nothing
itself. The revisions tested:

```sh
rev=6cee5e81ee83917806bbde320786a8fb61efebee  # openai/gpt-oss-20b
mkdir -p ~/models/gpt-oss-20b-hf
for f in config.json tokenizer.json model.safetensors.index.json \
        model-0000{0..2}-of-00002.safetensors; do
    wget -O ~/models/gpt-oss-20b-hf/$f https://huggingface.co/openai/gpt-oss-20b/resolve/$rev/$f
done
```

For gpt-oss-120b, use `openai/gpt-oss-120b` at revision
`b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, shards `model-000{00..14}-of-00014.safetensors`, into
`~/models/gpt-oss-120b-hf`. The files take about 13 GiB (20b) and 61 GiB (120b).

## Run

```sh
_out/tt-lab run --hf ~/models/gpt-oss-20b-hf --device --chips 1 -p "Implement strdup()" -n 256
_out/tt-lab run --hf ~/models/gpt-oss-120b-hf --device --chips 4 -p "Implement strdup()" -n 256
```

`--chips 1` (the default) runs 20b on one chip; `--chips 4` runs either model on four chips and is
required for 120b. The weights are converted for the device as they load. `run` applies the gpt-oss
Harmony chat format, streams the reply (reasoning included), decodes greedily, and stops at the end
of the reply, at `-n` tokens, or when the context is full. It prints prefill and decode speeds at
the end. Without `--device` (or `--sim`), the same command runs the CPU reference instead, which is
single-threaded and slow.

`--device` takes the first one or four `/dev/tenstorrent` devices and needs them idle and to itself:
it resets their RISCs and overwrites their memory. The KMD must support exclusive opens, `PIN_PAGES`
and, for four chips, `MAP_PEER_BAR`. The host IOMMU must translate the chips' DMA (not off, not
`iommu=pt`): without it, code on a Blackhole chip can read and write all host memory. Host DMA must
be cache-coherent, and four chips need working PCIe peer-to-peer between them. If a run leaves a
chip in a bad state, `_out/bh-reset reset` resets its Tensix tiles in under a second, much faster
than `tt-smi -r` ([docs/tools.md](docs/tools.md)).

To keep tt-lab off a Tensix column you don't trust, set `TTLAB_EXTRA_HARVEST` to comma-separated
`DEVICE:COLUMN` pairs: DEVICE is the `/dev/tenstorrent` index (with `--sim`, the simulator's chip
index) and COLUMN a physical Tensix column (1-7, 10-16, as in `tt-smi`'s `ENABLED_TENSIX_COL`), e.g.
`TTLAB_EXTRA_HARVEST=1:2`. Those columns are treated as harvested on top of the firmware's
harvesting, so workers, helpers and idle tiles use the rest; it can't enable a column the firmware
turned off. Startup prints each affected chip's mask, and refuses a malformed value or one that
leaves too few columns.

Other commands: `tokenize` shows a prompt's tokens and `harmony` the Harmony prompt `serve` would
render for a request; `_out/tt-lab --help` lists every command and option.

## Serve

`serve` puts the model behind an HTTP server with OpenAI Chat Completions
(`/v1/chat/completions`) and Anthropic Messages (`/v1/messages`) endpoints, streaming or not:

```sh
_out/tt-lab serve --hf ~/models/gpt-oss-120b-hf --device --chips 4
```

It listens on 127.0.0.1:8000 (`--host`, `--port`) and holds one context of up to 131,072 positions
(`--context`) on the device. Requests run one at a time; one whose prompt extends the context
already held continues from it rather than prefilling it again. Point a client at it as you would
at any compatible endpoint, with the model name `gpt-oss`:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "gpt-oss", "messages": [{"role": "user", "content": "Hi"}]}'
```

OpenAI SDK clients take the base URL `http://127.0.0.1:8000/v1`, Anthropic ones
`http://127.0.0.1:8000`. With `--api-key-file FILE`, requests must carry that key (as a bearer token
or `x-api-key`). Sampling follows the request's `temperature`, `top_p` and `seed`, and
`reasoning_effort` sets the Harmony reasoning level. A request may offer tools: the model's calls
come back as `tool_calls` (Chat Completions) or `tool_use` blocks (Messages), and the results go
back in the next request, which continues from the held context. `serve --fake` answers with a
fixed reply and needs no model; `--stdio` serves one connection on stdin and stdout.

After 2 seconds with no request waiting, serve rests the chips (firmware stopped, lowest power, the context
kept) until the next request: about 108 W less per chip at the card's input, or about 430 W saved across a QB2's
four chips.

opencode takes it as a provider in `~/.config/opencode/opencode.json`, run with
`--model ttlab/gpt-oss`; its tools work, and `limit.context` (serve's `--context`) has it compact
the conversation before it outgrows the context:

```json
{
  "provider": {
    "ttlab": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {"baseURL": "http://127.0.0.1:8000/v1"},
      "models": {"gpt-oss": {"tool_call": true, "limit": {"context": 131072, "output": 32000}}}
    }
  }
}
```

## Check and simulate

`--check` runs a prompt on the device or simulator and compares it bit for bit with the device
proxy: the KV cache rows each prefill command and decode token writes, the logits, and the final
residual. Any difference is a bug. Keep `-n` small:

```sh
_out/tt-lab run --hf ~/models/gpt-oss-120b-hf --device --chips 4 -p "Hi" -n 5 --check
```

`--sim PATH` runs the same firmware on [ttsim](https://github.com/tenstorrent/ttsim) instead of
silicon: `libttsim.so` from its `release_bh` build for one chip, `release_bh_x4` for four. This
tree is tested with ttsim v1.19.0.

```sh
_out/tt-lab run --hf ~/models/gpt-oss-20b-hf --sim ~/ttsim/src/_out/release_bh/libttsim.so \
    --chips 1 -p "Hi" -n 1 --check
```

Options for this work:

- `--debug-layers N` (with `--check`): run only the first N layers, for quick iteration.
- `-n 0` (with `--check` on `--sim` or `--device`): no output norm, LM head or logits, so a run of a
  few layers on a slow simulator spends nothing past them; each command's KV cache rows and its last
  token's residual after the last layer are checked instead. Use `-n 1` to check the LM head too.
- `--device-proxy`: generate with the proxy on the host; with `--check`, compare the proxy with
  the CPU reference over the prompt and print the divergence.
- `--profile`: per-stage device cycles and host timings, with `--sim` or `--device`; needs a
  `./make.py --env PROFILE=1` build (a normal build leaves the firmware's stage marks out).
- `--prefill-chunk N`: prompt tokens per prefill command (default 2,048, the most a command takes).
- `-p` given more than once, with `--sim`: load the weights once and run each prompt in a process
  forked from the loaded simulator, `-j N` at a time.

## Performance

Tokens a second on a TT QuietBox 2 (two P300c boards: four Blackhole chips; Ryzen 7 9700X host,
KMD 2.12.0), x86-64-v4 build of this tree, with:

```sh
_out/tt-lab run --hf ~/models/gpt-oss-MODEL-hf --device --chips N -p PROMPT -n 128
```

| Model | Chips | Prefill, 1K | 8K | 32K | 128K |
|---|---:|---:|---:|---:|---:|
| gpt-oss-20b | 1 | 2,456 | 2,174 | 1,458 | 626 |
| gpt-oss-20b | 4 | 3,524 | 3,390 | 2,797 | 1,697 |
| gpt-oss-120b | 4 | 2,008 | 2,077 | 1,750 | 1,090 |

| Model | Chips | Decode, short | at 1K | at 8K | at 32K | at 128K |
|---|---:|---:|---:|---:|---:|---:|
| gpt-oss-20b | 1 | 95.5 | 93.6 | 83.4 | 60.9 | 29.1 |
| gpt-oss-20b | 4 | 299.6 | 291.9 | 278.3 | 242.2 | 156.8 |
| gpt-oss-120b | 4 | 210.8 | 205.9 | 195.8 | 168.9 | 107.7 |

Each 1K and 8K figure is what `run` prints, the median of three runs that agree within 0.2%: wall
clock with the host's work included, one sequence, greedy. The prompts are real text: 1,013 tokens
of English prose and 8,169 of C++ source, the Harmony wrapper included. "Decode at 1K" and "at 8K"
are the 127 tokens that follow those prompts; "short" is the reply to `Hi` (37 tokens for 20b, 102
for 120b). Loading the weights, not counted above, takes about 8 s for 20b and 45 s for 120b.

The 32K and 128K prompts (32,640 and 130,900 tokens: the C++ source repeated) don't fit on a
command line, so those figures come from `serve --context 131072`, one sequence each: prefill timed
as `run` times it, decode without the host's argmax (at 8K the two agree within 0.7%). The
four-chip 128K figures are from a cool start (every chip at or below 55 C). This system's chips
can throttle as they warm (the hottest dropping from about 850 to 735 mV), which lowers long runs'
figures, decode most.

## Numerics

Simulator and silicon must match the device proxy bit for bit (`--check` above); any mismatch is a
bug. The proxy differs from the published model by its precision choices: BF16 activations into
every matvec with FP32 accumulation; BF16 weights as published at two fidelity phases, experts as
BFP8 (which holds MXFP4 exactly) at one; a BF16 KV cache, Q.K^T with exact products and an FP32
online softmax; BF16 RMSNorm outputs, FP32 residual and logits.

Measured teacher-forced against the CPU path (`src/host/model.rs`: the checkpoint's values, FP32
arithmetic) on 16 chat prompts, each followed by a fixed greedy continuation of 384 tokens (the
first 192 for 120b): KL(CPU || device) of the next-token distribution in nats, how often the top
token and the top five agree, and the share of layers that pick the same four experts; means over
the prompts, with 95% intervals. Silicon returned the proxy's logits bit for bit at every position.

| Model | Chips | Positions | KL | Top-1 | Top-5 | Routing |
|---|---|---|---|---|---|---|
| 20b | 1 | 6,144 | 0.00091 [0.00072, 0.00113] | 98.8% | 98.1% | 96.6% |
| 20b | 4 | 6,144 | 0.00092 [0.00072, 0.00113] | 98.9% | 98.0% | 96.5% |
| 120b | 4 | 3,072 | 0.00183 [0.00142, 0.00216] | 98.2% | 97.6% | 93.4% |

Nothing the chip computes is taken on faith: `--check` holds it bit for bit to a host model of the
same arithmetic and to a simulator you can read and rebuild yourself.

## How the firmware is checked

The BRISC firmware (`src/fw`, Rust) is checked by tools that read the source itself, not a
hand-written model of it. rustc checks its types and borrows, and `#![deny(unsafe_code)]` keeps
every raw memory and register access in one trusted file, `hw.rs`. Compile-time assertions check
the L1 layout (no two buffers one stage uses overlap, none lies in the image or the control block
the host writes), and the linker refuses an image that outgrows its space. `tools/fwcheck` replays
the firmware's own Rust on every tile of each mapping with the host, and shows its cross-tile
protocol (barriers, gathers, the exchange between chips, the helper tiles' tasks) free of
deadlocks, races and stale reads across every interleaving, not just the one a test run happens to
see. So the firmware can change quickly, by people or agents, and stay checkable. See
[docs/tools.md](docs/tools.md).

## Tests

```sh
./make.py :test
```

needs no model or hardware: the host's Rust tests (arithmetic, weight conversion, sampling, JSON,
Harmony), the SFPU compiler, the router networks, and fwcheck on the firmware's cross-tile
protocols. fwcheck also needs Charon and the nightly Rust it runs on: see "Running it" in
[docs/tools.md](docs/tools.md). `./make.py :test-model` adds the tokenizer and Harmony checks and
serve's HTTP handling (on the fake engine), against the 20b checkpoint's `config.json` and
`tokenizer.json` (`--env GPT_OSS_TEST_CHECKPOINT=DIR` if they aren't in `~/models/gpt-oss-20b-hf`).

## Security

See the [Security Policy](SECURITY.md) to report vulnerabilities. Use trusted checkpoints; this
experimental runner has not had a dedicated malformed-input security audit. `--sim` loads and runs
the shared library it is given.

## Contributing

This project does not accept pull requests. Report bugs and send questions or suggestions through
GitHub Issues. See [CONTRIBUTING.md](CONTRIBUTING.md) for details and the
[Code of Conduct](CODE_OF_CONDUCT.md).

## License

- [LICENSE](LICENSE): Overall license for this project, except where specified (Apache-2.0).
- `make.py`: MIT license, as stated in the file header.

See also [NOTICE](NOTICE) and [LICENSE_understanding.txt](LICENSE_understanding.txt). Downloaded
model weights are separate artifacts governed by their own licenses and terms.
