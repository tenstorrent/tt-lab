# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

def rules(ctx):
    # The bit-exact proxies fuse a multiply and add only where they call std::fma; GNU modes would let GCC fuse others.
    compile_opts = [
        '-O3', '-std=gnu++20', '-ffp-contract=off', '-I_out',
        '-Wall', '-Wextra', '-Wpedantic', '-Wconversion', '-Wshadow', '-Werror', '-Wno-unused-parameter',
        # Vector types stay inside one translation unit, so GCC's notes on how they would be passed don't apply.
        '-Wno-psabi',
    ]
    # PROFILE=1: a measurement build, whose firmware records --profile's stage cycles; releases never set it.
    profile_opts = ['-DTT_PROFILE=1' if ctx.env.get('PROFILE') == '1' else '-DTT_PROFILE=0']
    compile_opts += profile_opts
    if ctx.host.arch == 'x86_64':
        # X86_64_V4=1: AVX-512, for hosts that have it (the default stays x86-64-v3)
        compile_opts += ['-march=x86-64-v4' if ctx.env.get('X86_64_V4') == '1' else '-march=x86-64-v3']

    # One BRISC image per mapping, with its shard and expert counts built in: (name, shards, experts).
    brisc_images = [('20b_1chip', 8, 32), ('20b_4chips', 32, 32), ('120b_4chips', 32, 128)]

    # The constants the host shares with the firmware, from the firmware's Rust (src/constants.h includes them).
    ctx.rule('_out/fw/constants.h', ['tools/constants_h.py', 'src/fw/constants.rs'],
             cmd=['python3', 'tools/constants_h.py', 'src/fw/constants.rs', '-o', '_out/fw/constants.h'])

    cpp_files = ['main.cpp', 'tokenizer.cpp', 'tensor.cpp', 'model.cpp', 'requant.cpp',
                 'tt_backend.cpp', 'tt_matvec.cpp', 'json.cpp', 'hf.cpp', 'safetensors.cpp', 'sampling.cpp',
                 'harmony.cpp', 'serve.cpp']
    o_files = []
    for file in cpp_files:
        src_file = f'src/{file}'
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        d_file = o_file.replace('.o', '.d')
        inputs = [src_file]
        inputs += ['_out/fw/constants.h']
        if file == 'tt_backend.cpp':
            inputs += [f'_out/brisc_{name}.inc' for name, _, _ in brisc_images]
        cmd = ['g++', *compile_opts, '-MMD', '-c', src_file, '-o', o_file]
        ctx.rule(o_file, inputs, cmd=cmd, depfile=d_file)
        o_files += [o_file]

    target = '_out/tt-lab'
    ctx.rule(target, o_files, cmd=['g++', *compile_opts, *o_files, '-o', target, '-ldl'])

    test_o_files = ['_out/tests.o', '_out/tensor.o', '_out/requant.o', '_out/json.o',
                    '_out/sampling.o', '_out/harmony.o', '_out/tokenizer.o', '_out/tt_matvec.o']
    ctx.rule('_out/tests.o', ['src/tests.cpp', '_out/fw/constants.h'],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/tests.cpp', '-o', '_out/tests.o'],
             depfile='_out/tests.d')

    target = '_out/test-core'
    ctx.rule(target, test_o_files, cmd=['g++', *compile_opts, *test_o_files, '-o', target])


    # The BRISC firmware (src/fw) is Rust, built by the toolchain unpacked at RUST_PATH (README, Build): Rust's
    # compiler, rustc, and rust-src, the source of Rust's own base libraries. No cargo (Rust's package manager): one
    # plain rustc call per crate (Rust's unit of compilation, here a library). First the base libraries, core and
    # compiler_builtins, compiled from rust-src for BRISC, a target Rust doesn't ship, described by
    # src/fw/riscv32imf-tt-none-elf.json; then the firmware, a static library per image, linked by the toolchain's
    # rust-lld with src/brisc.ld. A target described in a file and compiling core are options a stable rustc keeps
    # for Rust's own nightly builds (the -Z flags); RUSTC_BOOTSTRAP=1 lets it take them, as the Linux kernel builds
    # its Rust. The firmware's source uses no unstable features.
    rust_path = ctx.env.get('RUST_PATH', ctx.path.expanduser('~/rust-1.100.1'))
    host_triple = {'x86_64': 'x86_64-unknown-linux-gnu', 'aarch64': 'aarch64-unknown-linux-gnu'}[ctx.host.arch]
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

    # One rustc call writing into OUT_DIR; its dep-info is cut to its first rule, the one make.py reads (the rest are
    # rustc's empty rules for each source and env-dep comments).
    def rust(out_dir, args):
        return ['/bin/sh', '-c', ' '.join(f"'{a}'" for a in [*rustc, *rust_opts, *args, '--out-dir', out_dir]) +
                f" && sed -i 1q {out_dir}/*.d"]
    std_opts = ['--crate-type', 'lib', '-Zforce-unstable-if-unmarked', '--cap-lints', 'allow', '--emit=dep-info,link']
    ctx.rule('_out/fw/core/libcore.rlib', rust_target,
             cmd=rust('_out/fw/core', ['--crate-name', 'core', *std_opts, f'{library}/core/src/lib.rs']),
             depfile='_out/fw/core/core.d')
    # The cfgs compiler_builtins' build.rs prints for this target (memcpy and memset are the image's only uses).
    cb_cfgs = ['feature="compiler-builtins"', 'feature="mem"', 'feature="unmangled-names"', 'intrinsics_enabled',
               'optimizations_enabled', 'f16_enabled', 'f128_enabled']
    ctx.rule('_out/fw/compiler_builtins/libcompiler_builtins.rlib', [rust_target, '_out/fw/core/libcore.rlib'],
             cmd=rust('_out/fw/compiler_builtins',
                      ['--crate-name', 'compiler_builtins', *std_opts, *[f for c in cb_cfgs for f in ('--cfg', c)],
                       '--extern', 'core=_out/fw/core/libcore.rlib',
                       f'{library}/compiler-builtins/compiler-builtins/src/lib.rs']),
             depfile='_out/fw/compiler_builtins/compiler_builtins.d')
    # The SFPU kernels: tools/sfpu.py compiles src/fw/kernels.sfpu to Rust with isa.rs's instruction structs.
    ctx.rule('_out/fw/gen/sfpu.rs', ['tools/sfpu.py', 'src/fw/kernels.sfpu', 'src/fw/isa.rs'],
             cmd=['python3', 'tools/sfpu.py', 'src/fw/kernels.sfpu', 'src/fw/isa.rs', '-o', '_out/fw/gen/sfpu.rs'])
    rust_gen = ['_out/fw/gen/sfpu.rs']
    rust_libs = ['_out/fw/core/libcore.rlib', '_out/fw/compiler_builtins/libcompiler_builtins.rlib']
    rust_externs = ['--extern', f'noprelude:core={rust_libs[0]}',
                    '--extern', f'noprelude,nounused:compiler_builtins={rust_libs[1]}']

    for name, shards, experts in brisc_images:
        image = f'_out/brisc_{name}'
        features = (['shards32'] if shards == 32 else []) + (['experts128'] if experts == 128 else []) + \
            (['profile'] if ctx.env.get('PROFILE') == '1' else [])
        cfgs = [f for feature in features for f in ('--cfg', f'feature="{feature}"')]
        # Each image's library in its own directory: rustc names its temporaries by crate.
        lib = f'_out/fw/{name}/libbrisc.a'
        ctx.rule(lib, ['src/fw/lib.rs', rust_target, *rust_libs, *rust_gen],
                 cmd=rust(f'_out/fw/{name}', ['--emit=dep-info,link', '--crate-name', 'brisc', '--crate-type',
                                                'staticlib', *cfgs, *rust_externs, 'src/fw/lib.rs']),
                 depfile=f'_out/fw/{name}/brisc.d')
        ctx.rule(f'{image}.elf', ['src/brisc.ld', lib],
                 cmd=[rust_lld, '-flavor', 'gnu', '-T', 'src/brisc.ld', '--gc-sections', '-o', f'{image}.elf', lib])
        ctx.rule(f'{image}.bin', f'{image}.elf', cmd=[*rust_objcopy, '-O', 'binary', f'{image}.elf', f'{image}.bin'])
        ctx.rule(f'{image}.inc', f'{image}.bin',
                 cmd=['/bin/sh', '-c', f"od -An -v -t x1 {image}.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > {image}.inc"])

    ctx.rule(':build', ['_out/tt-lab', '_out/test-core'])

    ctx.rule('_out/core-test.stamp', ['_out/test-core', 'tests/harmony_cases.jsonl'],
             cmd=['/bin/sh', '-c', '_out/test-core && touch _out/core-test.stamp'])
    checkpoint = ctx.env.get('GPT_OSS_TEST_CHECKPOINT', ctx.path.expanduser('~/models/gpt-oss-20b-hf'))
    ctx.rule('_out/model-test.stamp',
             ['_out/tt-lab', 'tests/run.sh', 'tests/serve.py', f'{checkpoint}/config.json',
              f'{checkpoint}/tokenizer.json'],
             cmd=['/usr/bin/env', f'GPT_OSS_TEST_CHECKPOINT={checkpoint}', '/bin/sh', '-c',
                  'tests/run.sh && touch _out/model-test.stamp'])
    ctx.rule('_out/sfpu-test.stamp', ['tools/sfpu.py', 'src/fw/kernels.sfpu', 'src/fw/isa.rs'],
             cmd=['/bin/sh', '-c', 'python3 tools/sfpu.py --self-test && touch _out/sfpu-test.stamp'])
    ctx.rule('_out/router-test.stamp', 'tools/test_router_top4.py',
             cmd=['/bin/sh', '-c', 'python3 tools/test_router_top4.py && touch _out/router-test.stamp'])
    ctx.rule('_out/ab-test.stamp', 'tools/ab.py',
             cmd=['/bin/sh', '-c', 'python3 tools/ab.py --self-test && touch _out/ab-test.stamp'])
    # The firmware's cross-tile protocols, replayed from its source (tools/fwcheck; docs/tools.md), on every image's
    # mapping with one and seven helpers; then the checker's own planted bugs and its regression cases. Its report goes
    # to _out/fwcheck.log, printed only when something fails.
    fwcheck = ['tools/fwcheck/fwcheck.py', 'tools/fwcheck/rs_parse.py', 'tools/fwcheck/rs_compile.py',
               'tools/fwcheck/rs_rt.py', 'tools/fwcheck/test_fwcheck.py', 'tools/fwcheck/regress.py',
               'tools/fwcheck/rs_run.py']
    ctx.rule('_out/fwcheck.stamp', [*fwcheck, *[f'_out/fw/{name}/libbrisc.a' for name, _, _ in brisc_images]],
             cmd=['/bin/sh', '-c',
                  '{ python3 tools/fwcheck/fwcheck.py --src src/fw --gen _out/fw/gen --quick && '
                  'python3 tools/fwcheck/test_fwcheck.py src/fw _out/fw/gen && '
                  'python3 tools/fwcheck/regress.py --checker tools/fwcheck; } > _out/fwcheck.log 2>&1 && '
                  'touch _out/fwcheck.stamp || { cat _out/fwcheck.log; exit 1; }'])
    ctx.rule(':test', ['_out/core-test.stamp', '_out/sfpu-test.stamp', '_out/router-test.stamp',
                       '_out/ab-test.stamp', '_out/fwcheck.stamp'])
    ctx.rule(':test-model', [':test', '_out/model-test.stamp'])
