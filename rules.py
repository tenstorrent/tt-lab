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

    sfpi_path = ctx.env.get('SFPI_PATH', ctx.path.expanduser('~/sfpi-8.2.0'))
    sfpi_gxx = f'{sfpi_path}/compiler/bin/riscv-tt-elf-g++'
    sfpi_objcopy = f'{sfpi_path}/compiler/bin/riscv-tt-elf-objcopy'

    # One BRISC image per mapping, with its shard and expert counts built in: (name, shards, experts).
    brisc_images = [('20b_1chip', 8, 32), ('20b_4chips', 32, 32), ('120b_4chips', 32, 128)]

    cpp_files = ['main.cpp', 'tokenizer.cpp', 'tensor.cpp', 'model.cpp', 'requant.cpp',
                 'tt_backend.cpp', 'tt_matvec.cpp', 'json.cpp', 'hf.cpp', 'safetensors.cpp', 'sampling.cpp',
                 'harmony.cpp', 'serve.cpp']
    o_files = []
    for file in cpp_files:
        src_file = f'src/{file}'
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        d_file = o_file.replace('.o', '.d')
        inputs = [src_file]
        if file == 'tt_backend.cpp':
            inputs += [f'_out/brisc_{name}.inc' for name, _, _ in brisc_images]
        cmd = ['g++', *compile_opts, '-MMD', '-c', src_file, '-o', o_file]
        ctx.rule(o_file, inputs, cmd=cmd, depfile=d_file)
        o_files += [o_file]

    target = '_out/tt-lab'
    ctx.rule(target, o_files, cmd=['g++', *compile_opts, *o_files, '-o', target, '-ldl'])

    test_o_files = ['_out/tests.o', '_out/tensor.o', '_out/requant.o', '_out/json.o',
                    '_out/sampling.o', '_out/harmony.o', '_out/tokenizer.o', '_out/tt_matvec.o']
    ctx.rule('_out/tests.o', 'src/tests.cpp',
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/tests.cpp', '-o', '_out/tests.o'],
             depfile='_out/tests.d')

    target = '_out/test-core'
    ctx.rule(target, test_o_files, cmd=['g++', *compile_opts, *test_o_files, '-o', target])

    sfpi_opts = [
        *profile_opts,
        '-O2', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
        '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics',
        '-ffreestanding', '-fno-builtin', '-ffp-contract=fast',
        '-mcpu=tt-bh', '-march=rv32imf_zba_zbb_zicsr_zifencei_xtttensixbh_xttzbkb', '-mabi=ilp32f',
    ]
    ctx.rule('_out/kernels_sfpu.inc', ['src/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/kernels.sfpu', '-o', '_out/kernels_sfpu.inc'])
    ctx.rule('_out/kernels_sfpu.effects', ['src/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/kernels.sfpu', '--effects', '-o', '_out/kernels_sfpu.effects'])
    for name, shards, experts in brisc_images:
        image = f'_out/brisc_{name}'
        ctx.rule(f'{image}.elf', ['src/brisc_entry.S', 'src/brisc.cpp', 'src/brisc.ld', '_out/kernels_sfpu.inc'],
                 cmd=[sfpi_gxx, *sfpi_opts, f'-DTT_FW_SHARDS={shards}u', f'-DTT_FW_EXPERTS={experts}u', '-I_out',
                      '-MMD', '-MF', f'{image}.d', '-nostdlib', '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
                      '-o', f'{image}.elf', 'src/brisc_entry.S', 'src/brisc.cpp'],
                 depfile=f'{image}.d')
        ctx.rule(f'{image}.bin', f'{image}.elf', cmd=[sfpi_objcopy, '-O', 'binary', f'{image}.elf', f'{image}.bin'])
        ctx.rule(f'{image}.inc', f'{image}.bin',
                 cmd=['/bin/sh', '-c', f"od -An -v -t x1 {image}.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > {image}.inc"])

    ctx.rule(':build', ['_out/tt-lab', '_out/test-core', '_out/kernels_sfpu.effects'])

    ctx.rule('_out/core-test.stamp', ['_out/test-core', 'tests/harmony_cases.jsonl'],
             cmd=['/bin/sh', '-c', '_out/test-core && touch _out/core-test.stamp'])
    checkpoint = ctx.env.get('GPT_OSS_TEST_CHECKPOINT', ctx.path.expanduser('~/models/gpt-oss-20b-hf'))
    ctx.rule('_out/model-test.stamp',
             ['_out/tt-lab', 'tests/run.sh', 'tests/serve.py', f'{checkpoint}/config.json',
              f'{checkpoint}/tokenizer.json'],
             cmd=['/usr/bin/env', f'GPT_OSS_TEST_CHECKPOINT={checkpoint}', '/bin/sh', '-c',
                  'tests/run.sh && touch _out/model-test.stamp'])
    ctx.rule('_out/sfpu-test.stamp', ['tools/sfpu.py', 'src/kernels.sfpu', 'src/ckernel_ops.h'],
             cmd=['/bin/sh', '-c', 'python3 tools/sfpu.py --self-test && touch _out/sfpu-test.stamp'])
    ctx.rule('_out/router-test.stamp', 'tools/test_router_top4.py',
             cmd=['/bin/sh', '-c', 'python3 tools/test_router_top4.py && touch _out/router-test.stamp'])
    ctx.rule('_out/ab-test.stamp', 'tools/ab.py',
             cmd=['/bin/sh', '-c', 'python3 tools/ab.py --self-test && touch _out/ab-test.stamp'])
    ctx.rule('_out/collectives-test.stamp',
             ['tools/collectives.py', 'src/constants.h', 'src/brisc.cpp', 'rules.py',
              *[f'_out/brisc_{name}.elf' for name, _, _ in brisc_images]],
             cmd=['/bin/sh', '-c',
                  'python3 tools/collectives.py --self-test --out _out && touch _out/collectives-test.stamp'])
    ctx.rule('_out/typestate-lint.stamp', ['tools/typestate_lint.py', 'src/brisc.cpp'],
             cmd=['/bin/sh', '-c',
                  'python3 tools/typestate_lint.py --self-test && python3 tools/typestate_lint.py src/brisc.cpp && '
                  'touch _out/typestate-lint.stamp'])
    ctx.rule(':test', ['_out/core-test.stamp', '_out/sfpu-test.stamp', '_out/router-test.stamp',
                       '_out/ab-test.stamp', '_out/collectives-test.stamp', '_out/typestate-lint.stamp'])
    ctx.rule(':test-model', [':test', '_out/model-test.stamp'])
