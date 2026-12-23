// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The front end's regression cases from fuzzing against rustc (test_fwcheck.py runs them): each a minimized program,
// `mod NAME { ... pub fn fuzz_main() -> u64 }`, after a comment whose header records rustc's answer (`// rustc: VALUE;`
// or `// rustc: PANIC;`), or `// expect: refused LINE` for a construct the checker must refuse at that line of this
// file. rustc's answers were recorded for a 32-bit target with -C overflow-checks=off, or =on where the header says
// `// overflow-checks: on`, as fwcheck replays the firmware. Each case runs alone (so names may repeat) at its own
// lines: line!() and a refusal's line are this file's.

// An array repeat indexed: `[x; 4][2]` compiled to Python `[x] * 4[2]` (precedence). Was: crash.
// rustc: 7; (fuzz seed 0 program 1, batch 10)
mod p1 {
    type Al1 = u16;
    const C2: Al1 = 7u16.rotate_left(0u32);
    pub fn fuzz_main() -> u64 {
        let mut h: u64 = 0;
        if true {
            let v265: [u16; 1] = [[C2; 4][2]];
            h = v265[0] as u64;
        }
        h
    }
}

// saturating_add on a signed type clamped to the unsigned maximum (9i8.saturating_add(127) gave 136). Was: mismatch.
// rustc: 6901164428846249819; checker: ('ok', '4930201332038411425')
// from seed 1 program 7 (557 tries)
mod p7 {
    const C2: u8 = 29u8.wrapping_sub(36u8);
    struct St3 {
        f0: u8,
        f1: i8,
        f2: u8,
    }
    fn mix(h: u64, v: u64) -> u64 {
        (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
    }
    impl St3 {
        fn new(a1: i8) -> Self {
            St3 { f0: 0, f1: ((9i8).saturating_add(a1) | a1), f2: C2 }
        }
    }
    pub fn fuzz_main() -> u64 {
        let o159 = {
            let a158 = (0 | i8::MAX);
            St3::new(a158)
        };
        let mut s: u64 = 11;
        s = mix(s, 0 as u64);
        s = mix(s, (o159.f1) as u64);
        s = mix(s, 0 as u64);
        s
    }
}

// rotate_left of a negative value: the result was left as its unsigned bits, not sign-extended. Was: mismatch.
// rustc: 7312766800441983491; checker: ('ok', '3296734716336572801')
// from seed 3 program 2 (215 tries)
mod p2 {
    fn mix(h: u64, v: u64) -> u64 {
        (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
    }
    pub fn fuzz_main() -> u64 {
        let mut h: u64 = 0;
        h = mix(h, ((-548272671i32).rotate_left(2278543298u32)) as u64);
        h
    }
}

// A shift amount past the width (or negative) is taken modulo the width, as rustc does without overflow checks. Was: 0 / ValueError.
// rustc: 20496379688964032;
mod p {
    fn sh(x: u32, n: u32, m: i8) -> u64 {
        ((x << n) as u64) ^ (((x >> (n + 1)) as u64) << 32) ^ ((x << m) as u64).rotate_left(7)
    }
    pub fn fuzz_main() -> u64 {
        let mut v: u64 = 3;
        v <<= 70u32;
        sh(0x1234_5678, 37, -3) ^ v
    }
}

// A signed /= and %= divided as unsigned (Python floor division of a negative). Was: mismatch.
// rustc: 253;
mod p {

    pub fn fuzz_main() -> u64 {
        let mut a: i32 = -7;
        a /= 2;
        let mut b: i64 = -7;
        b %= 3;
        (a as u64) ^ ((b as u64) << 8)
    }
}

// MIN / -1 panics in Rust whatever the overflow checks; it gave 2^31. Was: panic-rs.
// rustc: PANIC;
mod p {
    fn d(a: i32, b: i32) -> i32 {
        a / b
    }
    pub fn fuzz_main() -> u64 {
        d(i32::MIN, -1) as u64
    }
}

// iter().sum() wraps (overflow checks off); the checker's sum was unbounded. Was: mismatch.
// expect: refused 114 (rustc: 884763263182; outside the subset, which no firmware needs: Iterator::copied)
mod p {

    pub fn fuzz_main() -> u64 {
        let a = [u8::MAX, 200u8, 7u8];
        let s: u8 = a.iter().copied().sum();
        let t: u32 = a.iter().map(|&x| (x as u32) << 24).sum();
        (s as u64) ^ ((t as u64) << 8)
    }
}

// A pure function using a closure adapter (any, map, from_fn, Option::map_or) compiled to a generator; its caller got a generator object. Was: crash.
// expect: refused 125 (rustc: 14; outside the subset, which no firmware needs: Iterator::map)
mod p {
    fn f(a: [u32; 3]) -> u32 {
        let b: [u32; 3] = core::array::from_fn(|i| a[i] * 2);
        let s: u32 = b.iter().map(|&x| x + 1).sum();
        if b.iter().any(|&x| x > 5) { Some(s).map_or(0, |v| v ^ 1) } else { s }
    }
    pub fn fuzz_main() -> u64 {
        f([1, 2, 3]) as u64
    }
}

// Exclusive range patterns (a..b) didn't parse. Was: refused.
// rustc: 2;
mod p {

    pub fn fuzz_main() -> u64 {
        let x = 5u32;
        let y = match x {
            0..5 => 1u64,
            5..9 => 2,
            _ => 3,
        };
        y
    }
}

// A block-bodied match arm followed by an arm whose pattern starts with - parsed as a subtraction. Was: refused.
// rustc: 2;
mod p {

    pub fn fuzz_main() -> u64 {
        let x: i32 = -5;
        let mut y = 0u64;
        match x {
            3 => {
                y = 1;
            }
            -5 => {
                y = 2;
            }
            _ => {}
        }
        y
    }
}

// T::MIN / T::MAX / T::BITS for every integer type (only five were in a table). Was: refused.
// rustc: 18446744069414649740;
mod p {

    pub fn fuzz_main() -> u64 {
        (i8::MIN as u64)
            ^ (u16::MAX as u64)
            ^ (i64::MIN as u64).rotate_left(3)
            ^ (u8::BITS as u64)
            ^ (usize::MAX as u64)
    }
}

// Untyped closure parameters (|&x| in map/any, |i| in from_fn) had no type, so ! on one crashed. Was: crash.
// expect: refused 187 (rustc: 72057593953911025; outside the subset, which no firmware needs: Iterator::map)
mod p {

    pub fn fuzz_main() -> u64 {
        let a = [3u16, 9, 0xff00];
        let s: u16 = a.iter().map(|&x| !x).sum();
        let b: [u8; 2] = core::array::from_fn(|i| !(i as u8));
        let c = Some(5u32).map(|v| !v).unwrap_or(0);
        (s as u64) ^ ((b[1] as u64) << 16) ^ ((c as u64) << 24)
    }
}

// array.map / Option::map results had no element type (a later ! crashed). Was: crash.
// rustc: 18446744065119616775;
mod p {

    pub fn fuzz_main() -> u64 {
        let [x, y] = [7u32, 9].map(|k| k.count_ones() as u32);
        let o = Some(3u8).map(|v| v + 1);
        ((!x) as u64) ^ ((!y as u64) << 32) ^ (!o.unwrap_or(0)) as u64
    }
}

// Fields bound by an enum variant pattern had no type (! crashed). Was: crash.
// rustc: 65531;
mod p {
    #[derive(Clone, Copy)]
    enum Ev {
        A { x: u16, y: i8 },
        B,
    }
    pub fn fuzz_main() -> u64 {
        let e = Ev::A { x: 5, y: -2 };
        match e {
            Ev::A { x: a, y: b } => ((!a) as u64) ^ ((!b) as u64),
            Ev::B => 0,
        }
    }
}

// A loop's break value had no type (! of the loop's value crashed). Was: crash.
// rustc: 65529;
mod p {

    pub fn fuzz_main() -> u64 {
        let mut c = 0u32;
        let v = !(loop {
            c += 1;
            if c > 2 {
                break 6u16;
            }
        });
        v as u64
    }
}

// A const generic inferred from an array argument (sum(a) for sum<const N>) was refused. Was: refused.
// rustc: 2;
mod p {
    fn gsum<const N: usize>(a: [u32; N]) -> u32 {
        let mut s = 0u32;
        let mut i = 0;
        while i < N {
            s = s.wrapping_add(a[i]);
            i += 1;
        }
        s
    }
    pub fn fuzz_main() -> u64 {
        gsum([1, 2, u32::MAX]) as u64
    }
}

// f32 arithmetic ran in double without rounding; / by zero raised; int as f32 wasn't rounded; f32::min with NaN; f32 as int of inf. Was: mismatch, panic-ck.
// rustc: 14934055110519134565;
mod p {
    fn ob(x: f32) -> u64 {
        if x != x { 1 } else { x.to_bits() as u64 }
    }
    pub fn fuzz_main() -> u64 {
        let a = 0.1f32;
        let b = a * 3.0f32 + 1e-8f32;
        let z = 0.0f32;
        let c = 1.0f32 / z;
        let d = 16777217u32 as f32;
        let e = (z / z).min(2.5f32);
        let f = (c as i32) as f32;
        ob(b)
            ^ ob(c).rotate_left(8)
            ^ ob(d).rotate_left(16)
            ^ ob(e).rotate_left(24)
            ^ ob(f).rotate_left(32)
            ^ ob(-c * 0.5f32).rotate_left(40)
    }
}

// An integer local without a type (let mut v = -7;) is i32 unless a use says otherwise; the checker treated it as u32 (unsigned division of a negative). Was: mismatch.
// rustc: 18446744067565679880;
mod p {

    pub fn fuzz_main() -> u64 {
        let mut v = -1360068810;
        v /= 7;
        let mut n = 0;
        n += 3000000000u64;
        let mut k = 0;
        k -= 1;
        k += 1u8;
        (v as u64) ^ n.rotate_left(1) ^ ((k as u64) << 40)
    }
}

// leading_zeros/count_ones/trailing_zeros/abs/checked_div/checked_rem of signed or narrow types. Was: mismatch (by inspection, then confirmed here).
// rustc: 9187623602416524544;
mod p {

    pub fn fuzz_main() -> u64 {
        let a: i32 = -8;
        let b: u8 = 0;
        (a.leading_zeros() as u64)
            ^ ((a.count_ones() as u64) << 8)
            ^ ((b.trailing_zeros() as u64) << 16)
            ^ ((i32::MIN.abs() as u64) << 24)
            ^ (((-7i32).checked_div(2).unwrap_or(0) as u64) << 32)
            ^ ((i32::MIN.checked_div(-1).is_none() as u64) << 40)
            ^ (((-7i32).checked_rem(2).unwrap_or(0) as u64) << 48)
            ^ ((i8::MIN.abs() as u64) << 56)
    }
}

// String literals: "abc".len() was 5 (the quotes counted). Now refused. Was: accepted-diff.
// expect: refused 316
mod p {
    fn xf() -> usize {
        let s = "abc"; // OUT
        s.len()
    }
    pub fn fuzz_main() -> u64 {
        xf() as u64
    }
}

// impl Trait parameter types were accepted with the closure's result mis-typed, then refused. A closure parameter
// (`impl Fn(..)`) is accepted again, its calls typed from the declared signature. Was: accepted-diff.
// rustc: 63;
mod p {
    fn xf(f: impl Fn(u32) -> u32) -> u32 {
        f(3)
    }
    pub fn fuzz_main() -> u64 {
        xf(|x| x + 60) as u64
    }
}

// where clauses were skipped, so a generic T: Add was computed as u32. Now refused at the Add. Was: accepted-diff.
// expect: refused 343
mod p {
    fn xf<T>(a: T, b: T) -> T
    where
        T: core::ops::Add<Output = T>,
    {
        a + b
    }
    pub fn fuzz_main() -> u64 {
        xf::<u64>(5000000000, 7)
    }
}

// A closure assigning a captured variable (c += 2) failed in Python (UnboundLocalError), or silently left it unchanged. Now refused. Was: crash.
// expect: refused 355
mod p {
    fn xf(x: u32) -> u32 {
        let mut c = x;
        let mut inc = || c += 2; // OUT
        inc();
        c
    }
    pub fn fuzz_main() -> u64 {
        xf(3) as u64
    }
}

// Iterator max()/min() with no argument crashed the compiler (IndexError). Now refused. Was: crash.
// expect: refused 368
mod p {
    fn xf(a: [u32; 3]) -> u32 {
        *a.iter().max().unwrap() // OUT
    }
    pub fn fuzz_main() -> u64 {
        xf([1, 7, 3]) as u64
    }
}

// A runtime assert! (outside a constant) was ignored; it stops the tile when it fails, as a panic would. Was: panic-rs.
// rustc: PANIC;
mod p {
    fn xf(x: u32) -> u32 {
        assert!(x < 2);
        x
    }
    pub fn fuzz_main() -> u64 {
        xf(3) as u64
    }
}

// A call inside an argument reset the outer call's argument types, so map_or lost its closure's return type. Was: mismatch.
// rustc: 533945664178370645; checker: ('ok', '1290550401580785043')
// from seed 3 program 9 (397 tries)
mod p9 {
    fn mix(h: u64, v: u64) -> u64 {
        (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
    }
    pub fn fuzz_main() -> u64 {
        let mut h: u64 = 0;
        let v72 =
            ((2i32 as i32).checked_div(i32::MIN).map_or(0.clamp(0, 665799752i32), |z73| i32::MIN)).wrapping_sub(-13i32);
        h = mix(h, (v72 * 5) as u64);
        h
    }
}

// A negative constant inlined bare: K.pow(0) with K = -2^31 compiled to -2147483648 ** 0 = -1. Was: mismatch.
// rustc: 15906614094783781820; checker: ('ok', '2540129978934158403')
// from seed 49 program 6 (625 tries)
mod p6 {
    const K4: i32 = (-2147483648i32);
    fn mix(h: u64, v: u64) -> u64 {
        (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
    }
    pub fn fuzz_main() -> u64 {
        let mut h: u64 = 0;
        h = mix(h, ((K4).pow(0) % (K4)) as u64);
        h
    }
}

// An untyped integer local defaulted to i32 already in the inference pass, so an assignment's value was compiled
// expecting i32 and its i8 type was read back as i32. Was: mismatch.
// rustc: 18446744073709524429;
mod p {
    pub fn fuzz_main() -> u64 {
        let mut v80 = (-17);
        if true {
            v80 %= (({
                let mut c = 0u32;
                loop {
                    c += 1;
                    if c > 2 {
                        break (-9i8);
                    }
                }
            }) & 0x3f
                | 2);
        }
        v80 *= 3i8;
        (v80 as u64) ^ ((v80 * 9) as u64).rotate_left(9)
    }
}

// f32 max/min of -0.0 and +0.0: Python's max kept its first argument; RISC-V's fmax.s orders -0 < +0. Was: mismatch.
// rustc: 9259541571362095232;
mod p {
    fn ob(x: f32) -> u64 {
        x.to_bits() as u64
    }
    fn g(z: f32) -> u64 {
        let m = (z * (-525.0f32)).max(z + z);
        let n = (z + z).min(z * (-2.0f32));
        ob(m) ^ ob(n).rotate_left(32) ^ ob(m / (-0.001f32)).rotate_left(16)
    }
    pub fn fuzz_main() -> u64 {
        g(0.0f32) ^ g(-0.0f32).rotate_left(8)
    }
}

// Untyped integer locals typed only through another local or a later pass, a shadowing `let` of the same name, and
// `let b = a;` (one type for both): the inference missed them (i32 where rustc has u32/usize), which the type
// checks then refused. Was: refused (firmware groups.rs/layout.rs shapes) and a mismatch.
// rustc: 4194303998961704;
mod p {
    fn take(x: usize) -> u64 {
        x as u64
    }
    fn f(k_tiles: u32) -> u64 {
        let mut k = 0;
        let mut n = 0u64;
        while k + 8 < k_tiles {
            k += 4;
            n += 1;
        }
        let mut row = 0;
        while row < 3u8 {
            row += 1;
        }
        let mut row = 0;
        while row < k_tiles {
            row += 5;
        }
        let a = 4000000000 - 1;
        let b = a;
        n ^ (k as u64) ^ ((row as u64) << 8) ^ take(b).rotate_left(20)
    }
    pub fn fuzz_main() -> u64 {
        f(37)
    }
}

// An `if` used as a statement whose blocks end in a call without a semicolon (`if a { f() } else { g() }`): the
// calls were dropped (their unit values unused), so the firmware's waits and writes written that way didn't run in
// the replay. Was: 0.
// rustc: 11;
mod p {

    fn bump(n: &mut [u64; 1]) {
        n[0] += 1;
    }
    fn other(n: &mut [u64; 1]) {
        n[0] += 10;
    }
    pub fn fuzz_main() -> u64 {
        let mut n = [0u64; 1];
        let a = n[0] == 0;
        if a {
            bump(&mut n)
        } else {
            other(&mut n)
        }
        if !a {
            bump(&mut n)
        } else if a {
            other(&mut n)
        } else {
            bump(&mut n)
        }
        n[0]
    }
}

// An untyped integer local takes its type from `.min(x)` on it (`n.min(m)`: n is m's type) and from a later local
// computed from it (`let k = n % 2;` then a u32 use of k: n is u32 too), as rustc infers. Was: refused (i32 == u32).
// rustc: 4294967295;
mod p {

    fn wait(k: u32) -> u64 {
        k as u64
    }
    pub fn fuzz_main() -> u64 {
        let (zl, hrl) = (3u32, 0u32);
        let npc = if zl > 0 { 2 } else { 1 };
        let navail = npc.min(hrl + 1);
        let mut acc = 0u64;
        for q in 0..npc {
            if q == hrl || q < navail {
                acc += 1 << q;
            }
        }
        let mut staged = 0;
        for _ in 0..5 {
            let k = staged % 2;
            acc += wait(k) * 100;
            staged += 1;
        }
        let w = staged - 6;
        acc + wait(w) - 201
    }
}

// An array repeat whose count is a const generic parameter (`[0u32; N]` in `fn f<const N: usize>`), line!(), and
// .fill() on a local array. Was: refused (each).
// expect: refused 567 (rustc: 57203312; outside the subset, which no firmware needs: slice fill)
mod p {

    fn sum_n<const N: usize>(base: u32) -> u64 {
        let mut v = [0u32; N];
        for i in 0..N {
            v[i] = base + i as u32;
        }
        let mut s = 0u64;
        for x in v.iter() {
            s += *x as u64;
        }
        s
    }
    pub fn fuzz_main() -> u64 {
        let mut a = [7u32; 4];
        a.fill(3);
        let mut s = 0u64;
        for x in a.iter() {
            s += *x as u64;
        }
        s + sum_n::<3>(10) * 100 + (line!() as u64) * 100000
    }
}

// A #[cfg(..)] on a statement inside a function (a `let`, a block statement): a false one drops the statement, as
// rustc does. Was: 116 (every statement ran, whatever its cfg).
// rustc: 101;
mod p {

    pub fn fuzz_main() -> u64 {
        let mut n = 1u64;
        #[cfg(any())]
        {
            n += 10;
        }
        #[cfg(not(any()))]
        {
            n += 100;
        }
        #[cfg(any())]
        let n = n + 5;
        n
    }
}

// An iterator's map is lazy: `.take(1)` runs its closure once, but the replay mapped every element first, so the
// closure's effects ran four times (likewise before any/all, zip, rev, skip and a for loop's break). Now refused
// unless .sum() or .count() takes every element. Was: 401 (rustc: 101).
// expect: refused 608
mod p {
    fn bump(n: &mut [u32; 1], i: u32) -> u32 {
        n[0] += 1;
        i
    }
    pub fn fuzz_main() -> u64 {
        let mut n = [0u32; 1];
        let c = (0..4u32).map(|i| bump(&mut n, i)).take(1).count();
        (n[0] as u64) * 100 + c as u64
    }
}

// A false #[cfg(..)] on an impl block, a method, a `use` or a type alias was ignored, so the checker kept code rustc
// drops. Was: 3790.
// rustc: 1548;
mod p {
    pub fn five() -> u64 {
        5
    }
    pub fn seven() -> u64 {
        7
    }
    #[cfg(not(any()))]
    use self::five as pick;
    #[cfg(any())]
    use self::seven as pick;
    #[cfg(not(any()))]
    type W = u8;
    #[cfg(any())]
    type W = u32;
    struct S;
    #[cfg(not(any()))]
    impl S {
        fn a(&self) -> u64 {
            1
        }
    }
    #[cfg(any())]
    impl S {
        fn a(&self) -> u64 {
            3
        }
    }
    impl S {
        #[cfg(not(any()))]
        fn b(&self) -> u64 {
            4
        }
        #[cfg(any())]
        fn b(&self) -> u64 {
            6
        }
    }
    pub fn fuzz_main() -> u64 {
        let w: W = 200;
        S.a() * 1000 + pick() * 100 + S.b() * 10 + (w.wrapping_add(100) as u64 % 10) + (w.wrapping_add(100) as u64 / 10)
    }
}

// A cfg name rustc sets from the build (debug_assertions) was taken as unset, whatever the build did. The LLBC has
// rustc's own: unset, as Charon builds every crate (rules.py) and the release builds do.
// rustc: 7;
mod p {

    #[cfg(debug_assertions)]
    fn f() -> u64 {
        5
    }
    #[cfg(not(debug_assertions))]
    fn f() -> u64 {
        7
    }
    pub fn fuzz_main() -> u64 {
        f()
    }
}

// With overflow checks, an integer pow that overflows panics, as + - * do; it wrapped.
// overflow-checks: on
// rustc: PANIC;
mod p {
    fn f(b: u32, e: u32) -> u32 {
        b.pow(e)
    }
    pub fn fuzz_main() -> u64 {
        f(3, 21) as u64
    }
}

// pow with overflow checks at its edges: (-2)^31 is i32::MIN (fits), 0, 1 and -1 to any power, and a power that
// only just fits; a huge exponent is decided without computing the power.
// overflow-checks: on
// rustc: 18430645862681746604;
mod p {
    fn f(b: i32, e: u32) -> i32 {
        b.pow(e)
    }
    fn g(b: u32, e: u32) -> u32 {
        b.pow(e)
    }
    fn mix(h: u64, v: u64) -> u64 {
        (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
    }
    pub fn fuzz_main() -> u64 {
        let mut h: u64 = 0;
        h = mix(h, f(-2, 31) as u64);
        h = mix(h, f(-1, 4000000001) as u64);
        h = mix(h, g(0, 4000000000) as u64);
        h = mix(h, g(1, 4000000000) as u64);
        h = mix(h, g(2, 31) as u64);
        h = mix(h, g(65535, 2) as u64);
        h
    }
}

// Without overflow checks pow wraps; a huge exponent must not compute the whole power (it hung).
// rustc: 13463968471794720769;
mod p {
    fn f(b: u32, e: u32) -> u32 {
        b.pow(e)
    }
    fn g(b: i32, e: u32) -> i32 {
        b.pow(e)
    }
    pub fn fuzz_main() -> u64 {
        (f(3, 4000000000) as u64) ^ ((g(-3, 4000000001) as u32 as u64) << 32)
    }
}

// With overflow checks, -i32::MIN panics; it wrapped to i32::MIN.
// overflow-checks: on
// rustc: PANIC;
mod p {
    fn f(x: i32) -> i32 {
        -x
    }
    pub fn fuzz_main() -> u64 {
        f(i32::MIN) as u64
    }
}

// With overflow checks, i32::MIN.abs() panics; it wrapped to i32::MIN.
// overflow-checks: on
// rustc: PANIC;
mod p {
    fn f(x: i32) -> i32 {
        x.abs()
    }
    pub fn fuzz_main() -> u64 {
        f(i32::MIN) as u64
    }
}

// With overflow checks, next_multiple_of past u32::MAX panics; it wrapped to 0.
// overflow-checks: on
// rustc: PANIC;
mod p {
    fn f(x: u32, m: u32) -> u32 {
        x.next_multiple_of(m)
    }
    pub fn fuzz_main() -> u64 {
        f(u32::MAX - 2, 8) as u64
    }
}

// With overflow checks, a sum panics when a partial sum overflows, even when the total would fit; it compared only
// the total, and wrapped.
// overflow-checks: on
// expect: refused 772 (rustc: PANIC; outside the subset, which no firmware needs: Iterator::copied)
mod p {
    fn s(a: [i8; 3]) -> i8 {
        a.iter().copied().sum()
    }
    pub fn fuzz_main() -> u64 {
        s([127, 1, -1]) as u64
    }
}

// With overflow checks, an add of untyped literals (rustc's default, i32) panics past i32::MAX; it wrapped.
// overflow-checks: on
// rustc: PANIC;
mod p {
    #[allow(arithmetic_overflow)]
    pub fn fuzz_main() -> u64 {
        (2147483647 + 1) as u64
    }
}

// clamp panics when min > max, whatever the overflow checks; it returned max.
// rustc: PANIC;
mod p {
    fn f(x: i32, lo: i32, hi: i32) -> i32 {
        x.clamp(lo, hi)
    }
    pub fn fuzz_main() -> u64 {
        f(5, 3, 1) as u64
    }
}

// A shift of untyped literals is rustc's default, i32 (an arithmetic right shift); it was u32. Was: mismatch.
// rustc: 18446744073709551615;
mod p {
    pub fn fuzz_main() -> u64 {
        let s = 1 << 31;
        (s >> 31) as u64
    }
}

// An f32 literal is rounded once from its decimal text; through f64 it landed on the midpoint 1 + 2^-24 and rounded
// to even, one bit low. Was: mismatch.
// rustc: 1065353217;
mod p {
    pub fn fuzz_main() -> u64 {
        1.0000000596046447753906250000001f32.to_bits() as u64
    }
}

// An integer cast to f32 is rounded once; through f64, 2^60 + 2^36 + 1 landed on a midpoint and rounded to even, one
// bit low. Was: mismatch.
// rustc: 1568669697;
mod p {
    fn f(x: u64) -> f32 {
        x as f32
    }
    pub fn fuzz_main() -> u64 {
        f((1 << 60) + (1 << 36) + 1).to_bits() as u64
    }
}

// A float literal past its type's range is a rustc error (overflowing_literals); it read as infinity. Now refused. Was:
// accepted-diff.
// expect: refused 835
mod p {
    pub fn fuzz_main() -> u64 {
        1e39f32.to_bits() as u64
    }
}

// An unsuffixed float `let` with no other constraint is f64 (rustc's default); it was f32, so the literal rounded to
// f32 at once, 1 + 2^-23 instead of 1 after the cast. Was: mismatch (1065353217); the LLBC front end has rustc's types.
// rustc: 1065353216;
mod p {
    pub fn fuzz_main() -> u64 {
        let x = 1.0000000596046447753906250000001;
        (x as f32).to_bits() as u64
    }
}

// The .fill() case's other two subjects, which its refusal now stops first: an array repeat whose count is a const
// generic parameter, and line!().
// rustc: 86503300;
mod p {
    fn sum_n<const N: usize>(base: u32) -> u64 {
        let mut v = [0u32; N];
        for i in 0..N {
            v[i] = base + i as u32;
        }
        let mut s = 0u64;
        for x in v.iter() {
            s += *x as u64;
        }
        s
    }
    pub fn fuzz_main() -> u64 {
        sum_n::<3>(10) * 100 + (line!() as u64) * 100000
    }
}

// A variant with fields took its index as its discriminant, not the one written (`A(u32) = 5`), so a match on it reached
// no arm (undefined behavior). Was: panic.
// rustc: 3;
mod p {
    #[repr(u8)]
    enum E {
        A(u32) = 5,
        B = 7,
    }
    fn pick(n: u32) -> E {
        if n > 0 { E::A(n) } else { E::B }
    }
    pub fn fuzz_main() -> u64 {
        match pick(3) {
            E::A(x) => x as u64,
            E::B => 9,
        }
    }
}

// size_of an enum was 4 whatever rustc's layout; this one is a byte. Was: mismatch.
// rustc: 1;
mod p {
    #[allow(dead_code)]
    enum E {
        A,
        B,
    }
    pub fn fuzz_main() -> u64 {
        core::mem::size_of::<E>() as u64
    }
}
