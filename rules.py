# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

def rules(ctx):
    # One BRISC image per mapping, with its shard and expert counts built in as features.
    brisc_images = {'20b_1chip': [], '20b_4chips': ['shards32'], '120b_4chips': ['shards32', 'experts128']}
    profile = ['profile'] if ctx.env.get('PROFILE') == '1' else []

    def cfgs(names):
        return [a for c in names for a in ('--cfg', c)]

    def features(names):
        return cfgs([f'feature="{n}"' for n in names])

    def link_args(opts):
        return [a for o in opts for a in ('-C', f'link-arg={o}')]

    # The Rust toolchain at RUST_PATH (README, Build), no cargo: one rustc call per crate. The firmware's target (a
    # JSON file) and its core, compiled from rust-src, need -Z options a stable rustc keeps for Rust's own builds;
    # RUSTC_BOOTSTRAP=1 lets it take them, as the Linux kernel builds its Rust. The source uses no unstable features.
    rust_path = ctx.env.get('RUST_PATH', ctx.path.expanduser('~/rust-1.100.1'))
    host_triple = {'x86_64': 'x86_64-unknown-linux-gnu', 'aarch64': 'aarch64-unknown-linux-gnu',
                   'riscv64': 'riscv64gc-unknown-linux-gnu'}[ctx.host.arch]
    rustc = ['/usr/bin/env', 'RUSTC_BOOTSTRAP=1', f'{rust_path}/bin/rustc']
    rust_lld = f'{rust_path}/lib/rustlib/{host_triple}/bin/rust-lld'
    # rust-objcopy in 1.100.1 has no RUNPATH to the toolchain's lib/ (rust-lld has one).
    rust_objcopy = ['/usr/bin/env', f'LD_LIBRARY_PATH={rust_path}/lib',
                    f'{rust_path}/lib/rustlib/{host_triple}/bin/rust-objcopy']
    library = f'{rust_path}/lib/rustlib/src/rust/library'
    rust_target = 'src/fw/riscv32imf-tt-none-elf.json'
    # rocket-rv32: the Rocket core's in-order schedule (LLVM has no BRISC model; the generic one puts a load's use
    # right after it).
    rust_opts = ['--edition=2024', '--target', rust_target, '-Zunstable-options', '-C', 'opt-level=2',
                 '-C', 'panic=abort', '-C', 'codegen-units=1', '-C', 'target-cpu=rocket-rv32',
                 '-C', 'strip=debuginfo', '-C', 'embed-bitcode=no', '-L', 'dependency=_out/fw/core']

    # One rustc call building OUTPUT, its dep-info as OUTPUT.d cut to its first rule, the one make.py reads (the rest
    # are rustc's empty rules for each source and env-dep comments).
    def rust(output, inputs, args):
        argv = [*rustc, *args, '--out-dir', output.rsplit('/', 1)[0], f'--emit=dep-info={output}.d,link={output}']
        ctx.rule(output, inputs, depfile=f'{output}.d',
                 cmd=['/bin/sh', '-c', ' '.join(ctx.shlex.quote(a) for a in argv) + f' && sed -i 1q {output}.d'])

    # The firmware (src/fw) for BRISC, a target Rust doesn't ship: core and compiler_builtins from rust-src, then a
    # static library per image, linked by rust-lld with src/fw/brisc.ld.
    std_opts = [*rust_opts, '--crate-type', 'lib', '-Zforce-unstable-if-unmarked', '--cap-lints', 'allow']
    core = '_out/fw/core/libcore.rlib'
    rust(core, rust_target, ['--crate-name', 'core', *std_opts, f'{library}/core/src/lib.rs'])
    # The cfgs compiler_builtins' build.rs prints for this target (memcpy and memset are the image's only uses).
    builtins = '_out/fw/compiler_builtins/libcompiler_builtins.rlib'
    rust(builtins, [rust_target, core],
         ['--crate-name', 'compiler_builtins', *std_opts,
          *features(['compiler-builtins', 'mem', 'unmangled-names']),
          *cfgs(['intrinsics_enabled', 'optimizations_enabled', 'f16_enabled', 'f128_enabled']),
          '--extern', f'core={core}', f'{library}/compiler-builtins/compiler-builtins/src/lib.rs'])
    # The SFPU kernels: tools/sfpu.py compiles src/fw/kernels.sfpu to Rust with isa.rs's instruction structs.
    ctx.rule('_out/fw/gen/sfpu.rs', ['tools/sfpu.py', 'src/fw/kernels.sfpu', 'src/fw/isa.rs'],
             cmd=['python3', 'tools/sfpu.py', 'src/fw/kernels.sfpu', 'src/fw/isa.rs', '-o', '_out/fw/gen/sfpu.rs'])

    for name, image_features in brisc_images.items():
        image = f'_out/brisc_{name}'
        # Each image's library in its own directory: rustc names its temporaries by crate.
        lib = f'_out/fw/{name}/libbrisc.a'
        rust(lib, ['src/fw/lib.rs', rust_target, core, builtins, '_out/fw/gen/sfpu.rs'],
             [*rust_opts, '--crate-name', 'brisc', '--crate-type', 'staticlib', *features([*image_features, *profile]),
              '--extern', f'noprelude:core={core}', '--extern', f'noprelude,nounused:compiler_builtins={builtins}',
              'src/fw/lib.rs'])
        ctx.rule(f'{image}.elf', ['src/fw/brisc.ld', lib],
                 cmd=[rust_lld, '-flavor', 'gnu', '-T', 'src/fw/brisc.ld', '--gc-sections', '-o', f'{image}.elf',
                      lib])
        ctx.rule(f'{image}.bin', f'{image}.elf', cmd=[*rust_objcopy, '-O', 'binary', f'{image}.elf', f'{image}.bin'])

    # The host (src/host): main.rs, the program and its modules, which embeds the BRISC images; against the toolchain's
    # prebuilt standard library, for x86-64-v3 (X86_64_V4=1: v4, AVX-512). A PROFILE=1 build takes --profile.
    host_cpu = 'x86-64-v4' if ctx.env.get('X86_64_V4') == '1' else 'x86-64-v3'
    host_opts = ['--edition=2024', '-C', 'opt-level=3', '-C', 'panic=abort', '-C', 'codegen-units=1',
                 '-C', 'strip=debuginfo', '-C', 'embed-bitcode=no',
                 *(['-C', f'target-cpu={host_cpu}'] if ctx.host.arch == 'x86_64' else []),
                 *features(profile), '--crate-name', 'tt_lab']
    host_inputs = ['src/host/main.rs', *[f'_out/brisc_{name}.bin' for name in brisc_images]]
    # --gc-sections and -S (no debug sections) keep out what the prebuilt standard library brings and the program
    # doesn't use: its unused code and its debuginfo.
    host_link = link_args(['-Wl,--gc-sections', '-Wl,-S'])
    # Its tests (#[cfg(test)] in src/host's files): the crate as a test program, with the same options (a failing
    # test's panic aborts the process the test runs in alone: -Z panic-abort-tests).
    rust('_out/host/test/tt_lab', host_inputs,
         [*host_opts, '--test', '-Z', 'panic-abort-tests', *host_link, 'src/host/main.rs'])
    # tt-lab, linked by rustc (through the system's cc).
    rust('_out/tt-lab', host_inputs,
         [*host_opts, '--crate-type', 'bin', *link_args(['-ldl']), *host_link, 'src/host/main.rs'])

    # bh-reset (docs/tools.md), a program of its own: one file, no code shared with tt-lab.
    rust('_out/bh-reset', 'tools/bh_reset.rs',
         ['--edition=2024', '-C', 'opt-level=2', '-C', 'panic=abort', '-C', 'strip=debuginfo', '-C', 'embed-bitcode=no',
          '--crate-type', 'bin', '--crate-name', 'bh_reset', *host_link, 'tools/bh_reset.rs'])

    ctx.rule(':build', ['_out/tt-lab', '_out/host/test/tt_lab', '_out/bh-reset'])

    # A test step: the shell command CMD, its output in _out/NAME.log, printed only when it fails; _out/NAME.stamp marks
    # a pass.
    tests = []

    def test(name, inputs, cmd, depfile=None):
        tests.append(f'_out/{name}.stamp')
        ctx.rule(tests[-1], inputs, depfile=depfile,
                 cmd=['/bin/sh', '-c', f'{{ {cmd}; }} > _out/{name}.log 2>&1 && touch {tests[-1]} || '
                                       f'{{ cat _out/{name}.log; exit 1; }}'])
    test('core-test', ['_out/host/test/tt_lab', 'tests/harmony_cases.jsonl'], '_out/host/test/tt_lab')
    test('sfpu-test', ['tools/sfpu.py', 'src/fw/kernels.sfpu', 'src/fw/isa.rs'], 'python3 tools/sfpu.py --self-test')
    test('router-test', ['tools/test_router_top4.py'], 'python3 tools/test_router_top4.py')
    test('ab-test', ['tools/ab.py'], 'python3 tools/ab.py --self-test')
    # The firmware's cross-tile protocols, replayed from its source (tools/fwcheck; docs/tools.md), on every image's
    # mapping; then the checker's own planted bugs and its regression cases.
    fwcheck = [f'tools/fwcheck/{f}.py' for f in ('fwcheck', 'host_model', 'engine', 'rs_parse', 'rs_compile', 'rs_rt',
                                                 'test_fwcheck', 'rs_run')] + ['tools/fwcheck/regress.rs']
    host_rs = [f'src/host/{f}.rs' for f in ('main', 'platform', 'tt_backend')]  # host_model.HOST_PROTOCOL_FILES
    test('fwcheck', [*fwcheck, *host_rs, *[f'_out/fw/{name}/libbrisc.a' for name in brisc_images]],
         'python3 tools/fwcheck/fwcheck.py --src src/fw --gen _out/fw/gen --host src/host && '
         'python3 tools/fwcheck/test_fwcheck.py src/fw _out/fw/gen src/host')
    # The Rust's formatting: the toolchain's rustfmt with rustfmt.toml, from the crate roots (rustfmt follows their
    # modules; the generated sfpu.rs is #[rustfmt::skip]), and fwcheck's regression cases, a file no crate includes.
    # The depfile lists the files it read.
    test('rustfmt', ['rustfmt.toml', 'src/fw/lib.rs', 'src/host/main.rs', 'tools/bh_reset.rs',
                     'tools/fwcheck/regress.rs'],
         f"{ctx.shlex.quote(f'{rust_path}/bin/rustfmt')} --check src/fw/lib.rs src/host/main.rs tools/bh_reset.rs "
         "tools/fwcheck/regress.rs && "
         "{ printf '_out/rustfmt.stamp:'; printf ' %s' src/fw/*.rs src/host/*.rs tools/bh_reset.rs "
         "tools/fwcheck/regress.rs; echo; } > _out/rustfmt.d",
         depfile='_out/rustfmt.d')
    ctx.rule(':test', tests)

    checkpoint = ctx.env.get('GPT_OSS_TEST_CHECKPOINT', ctx.path.expanduser('~/models/gpt-oss-20b-hf'))
    ctx.rule('_out/model-test.stamp',
             ['_out/tt-lab', 'tests/run.sh', 'tests/serve.py', f'{checkpoint}/config.json',
              f'{checkpoint}/tokenizer.json'],
             cmd=['/usr/bin/env', f'GPT_OSS_TEST_CHECKPOINT={checkpoint}', '/bin/sh', '-c',
                  'tests/run.sh && touch _out/model-test.stamp'])
    ctx.rule(':test-model', [':test', '_out/model-test.stamp'])
