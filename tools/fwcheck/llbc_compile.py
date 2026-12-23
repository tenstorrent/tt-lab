# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fwcheck's front end on Charon's LLBC. A crate as Charon writes it (docs/tools.md): rustc's MIR of every function,
typed and borrow-checked, as JSON (`charon rustc --no-dedup-serialized-ast`), read with the stdlib (Python 3.12+).
Items are named by their Rust paths, the crate's own as `crate::...` and an inherent impl's functions as
`crate::module::Type::name`, as fwcheck's trusted layer names them. A function's MIR is compiled to Python, into
rs_compile.py's runtime and with its conventions (names, generators for functions that yield, peek copies for wait
conditions, sites, the runtime's values), for the rs_compile Compiler whose `llbc` this is (Llbc). rustc has typed every
operation and resolved every call, so nothing is inferred here.
"""

import json
import math
import struct
import types
from collections import Counter

import rs_compile

INT_NAMES = {t.capitalize(): t for t in rs_compile.INT}  # Charon's 'U32' -> 'u32'
COMPARE = {'Eq': '==', 'Ne': '!=', 'Lt': '<', 'Le': '<=', 'Gt': '>', 'Ge': '>='}
ARITH = {'Add': '+', 'Sub': '-', 'Mul': '*'}
BITS = {'BitAnd': '&', 'BitOr': '|', 'BitXor': '^'}
FLOAT_OPS = {**ARITH, 'Div': '/', 'Rem': '%'}  # rs_compile's fop


def load(path):
    """The crate's items (Charon's `translated`), without Charon's {"Untagged": value} wrappers."""
    def unwrap(d):
        return d['Untagged'] if len(d) == 1 and 'Untagged' in d else d
    with open(path) as f:
        return json.load(f, object_hook=unwrap)['translated']


def decls(items, kind):
    """id -> declaration of one kind ('fun_decls', 'type_decls', 'global_decls', 'trait_impls', 'trait_decls'), those
    Charon translated."""
    return {i: d['Ok'] for i, d in enumerate(items[kind]) if d and 'Ok' in d}


def path(meta, types):
    """An item's Rust path (its item_meta)."""
    segs = []
    n = meta['name']
    while n:
        e = n['elem']
        if 'Ident' in e:
            segs.append(e['Ident'][0])
        elif 'Ty' in e.get('Impl', {}) and 'Adt' in e['Impl']['Ty']['skip_binder']:
            segs.append(path(types[e['Impl']['Ty']['skip_binder']['Adt']['id']]['item_meta'], types).rsplit('::')[-1])
        else:
            segs.append('{impl}')
        n = n['parent']
    if meta['is_local']:
        segs[-1] = 'crate'
    return '::'.join(reversed(segs))


def int_name(ty):
    """An integer type's rs_compile name ('u32'), or None."""
    s = ty.get('Scalar') if isinstance(ty, dict) else None
    if isinstance(s, dict) and 'Integer' in s:
        return INT_NAMES[next(iter(s['Integer'].values()))]
    return None


def rs_type(ty):
    """A scalar's type as rs_compile names it ('u32', 'f32', 'bool'), or None."""
    s = ty.get('Scalar') if isinstance(ty, dict) else None
    if isinstance(s, dict) and 'Float' in s:
        return s['Float'].lower()
    if s == 'Bool':
        return 'bool'
    return int_name(ty)


def is_bool(ty):
    return isinstance(ty, dict) and ty.get('Scalar') == 'Bool'


def operand_type(o):
    (kind, v), = o.items()
    if kind == 'Const':
        return v['ty']
    return (v[0] if kind == 'Copy' else v)['ty']  # Copy: [place, its Copy impl]


class Llbc:
    """A crate's LLBC: every function it has, by path (a path two functions share, as trait impls' can, is left
    out, so a function of it is refused)."""

    def __init__(self, items):
        self.types = decls(items, 'type_decls')
        self.globals = decls(items, 'global_decls')
        self.fns = decls(items, 'fun_decls')
        self.path = {i: path(f['item_meta'], self.types) for i, f in self.fns.items()}
        shared = {p for p, n in Counter(self.path.values()).items() if n > 1}
        self.by_path = {p: i for i, p in self.path.items() if p not in shared}
        root = items['files'][0]['name']['Local'].rsplit('/', 1)[0] + '/'
        # Files by their path in the crate (a generated one's starts `../`)
        self.files = {i: f['name'].get('Local', '?').removeprefix(root) for i, f in enumerate(items['files'])}
        # Its trusted layer's files, functions and modules (rs_compile.trusted_layer)
        crate = items['crate_name']
        self.trusted = rs_compile.TRUSTED_FILES.get(crate, set())
        self.primitive_fns = rs_compile.PRIMITIVE_FNS.get(crate, {})
        self.primitive_modules = rs_compile.PRIMITIVE_MODULES.get(crate, {})
        self.taken = set()  # the functions it compiled
        # Named constants and statics, and types, by path
        self.global_ids = {path(g['item_meta'], self.types): i for i, g in self.globals.items()
                           if g['global_kind'] != 'AnonConst'}
        self.type_ids = {path(d['item_meta'], self.types): i for i, d in self.types.items()}
        self.values = {}  # global id, or (global id, args_of) -> value
        self.items = {}  # type id -> the crate's struct or enum (Gen.type_item)
        self.fn_items = {}  # function id -> the crate's function (Gen.fn_item)
        # The crate's functions (not a trait impl's) by the path rs_compile names them by: a fn item inside a function
        # (one level) is `module::name@line`, its parent's module
        self.fq = {}
        for i, f in self.fns.items():
            impl = isinstance(f['src'], dict) and 'InherentImpl' in f['src']
            if self.path[i].startswith('crate::') and (f['src'] == 'Normal' or impl):
                parent, name = self.path[i].rsplit('::', 1)
                up = self.fns[self.by_path[parent]]['src'] if parent in self.by_path else None
                if up is not None:
                    module = parent.rsplit('::', 2 if isinstance(up, dict) and 'InherentImpl' in up else 1)[0]
                    name = f"{name}@{f['item_meta']['span']['data']['beg']['line']}"
                    parent = module
                self.fq[i] = f'{parent}::{name}'
        self.by_fq = {fq: i for i, fq in self.fq.items() if self.path[i] in self.by_path}
        self.traits = traits = decls(items, 'trait_decls')
        self.impls = impls = decls(items, 'trait_impls')
        # The #[derive(..)]s. A written impl can carry #[automatically_derived] too; a crate's derive is of a core
        # trait (the firmware has no proc macros) and its span only the derive's name, where a written impl's covers
        # `impl .. { .. }` and a macro's expansion has the span it came from
        derived = {i for i, d in impls.items() if is_derive(d, path(traits[d['impl_trait']['id']]['item_meta'],
                                                                     self.types), path(d['item_meta'], self.types))}
        self.derives = derived
        # (trait path, type id) of each #[derive(..)]: a call of the trait's own (default) method runs as the derive
        self.derived_for = {(path(traits[impls[i]['impl_trait']['id']]['item_meta'], self.types),
                             impls[i]['impl_trait']['generics']['types'][0].get('Adt', {}).get('id')) for i in derived}
        # A closure's body (its call, call_mut or call_once)
        self.closures = {d['src']['Closure']['info']['closure_body']['id'] for d in self.types.values()
                         if is_closure(d)}
        # A #[derive(..)] impl's function -> the trait's path (what rs_compile runs for it)
        self.derived = {i: path(traits[f['src']['TraitImpl']['trait_ref']['id']]['item_meta'], self.types)
                        for i, f in self.fns.items() if isinstance(f.get('src'), dict) and
                        f['src'].get('TraitImpl', {}).get('impl_ref', {}).get('id') in derived}

    def check_items(self):
        """The crate's traits and trait impls outside the trusted layer, refused; a #[derive(..)], a primitive module's
        (isa's encoders) and rustc's own (a closure's Fn impls) aren't written impls."""
        def where(d):
            span = d['item_meta']['span']['data']
            return self.files.get(span['file_id'], '?'), span['beg']['line']

        for d in self.traits.values():
            file, line = where(d)
            if path(d['item_meta'], self.types).startswith('crate::') and file not in self.trusted:
                raise rs_compile.Refusal(f'{file}:{line}: trait items are outside the subset (the trusted layer only)')
        for i, d in self.impls.items():
            file, line = where(d)
            p = path(d['item_meta'], self.types)
            if p.startswith('crate::') and file not in self.trusted and d['src'] == 'Normal' and \
                    i not in self.derives and p.rsplit('::', 1)[0] not in self.primitive_modules:
                trait = path(self.traits[d['impl_trait']['id']]['item_meta'], self.types)
                raise rs_compile.Refusal(f'{file}:{line}: trait impls are outside the subset (impl {trait})')

    def item(self, c, fq):
        """The crate's function (by the path rs_compile names it by) or struct or enum at fq, an rs_compile Item (c: the
        Compiler)."""
        if fq in self.by_fq:
            fid = self.by_fq[fq]
            return Gen(self, c, self.fns[fid], None, False).fn_item(fid)
        d = self.types[self.type_ids[fq]]
        return Gen(self, c, d, None, False).type_item(self.type_ids[fq], d['item_meta']['span'])

    def source(self, c, fn, peek):
        """Function fn's Python (rs_compile.Fn; c: the Compiler)."""
        src = Gen(self, c, self.fns[self.by_fq[fn.item.fq]], fn, peek).compile()
        self.taken.add(fn.item.fq)
        return src

    def effect(self, c, item):
        """Whether a crate function may yield (rs_compile's fn_effect; c: the Compiler)."""
        fn = types.SimpleNamespace(item=item, name=None, effect=False)
        return Gen(self, c, self.fns[self.by_fq[item.fq]], fn, False).effect()

    def value(self, c, gid, tti=False, args_of=None):
        """A constant's value, or a static's that holds no atomics: its initializer (Charon's --raw-consts) compiled
        from here and run once. tti: a tti! site's, whose X (the instruction) is the value: `word` and `swizzle` give
        back what they take. args_of: the path of a function the initializer calls, whose arguments are the value."""
        key = (gid, args_of) if args_of else gid
        if key not in self.values:
            fid = self.globals[gid]['value']['kind']['Call'][0]['kind']['Fun']
            fn = types.SimpleNamespace(item=types.SimpleNamespace(fq=self.path[fid]), name=c.fresh('init'),
                                       effect=False)
            n0 = len(c.pending)
            src = Gen(self, c, self.fns[fid], fn, False, tti, args_of).compile()
            # A generic constant's const arguments: None, as its callers take only one that never uses them
            cgs = [None] * len(self.fns[fid]['generics']['const_generics'])
            self.values[key] = c.run_now(src, fn.name, n0)(None, *cgs)
        return self.values[key]

    def const(self, c, fq):
        """Constant fq's value (or a static's that holds no atomics)."""
        return self.value(c, self.global_ids[fq])

    def consts(self, c, module):
        """The named constants of module (not its submodules', nor a `const _`) by name, with their values."""
        return {name: self.value(c, i) for i, g in self.globals.items() if g['global_kind'] == 'NamedConst' and
                (p := path(g['item_meta'], self.types).rsplit('::', 1))[0] == module and (name := p[1]) != '_'}

    def size(self, fq):
        """Struct fq's size, as rustc lays it out for the firmware's target."""
        return constant_int(self.types[self.type_ids[fq]]['layout'][0]['value']['size']['chosen'])

    def discriminant(self, fq, variant):
        """Enum fq's variant's discriminant."""
        variants = self.types[self.type_ids[fq]]['kind']['Enum']
        return next(integer(v['discriminant']) for v in variants if v['name'] == variant)

    def tti_sites(self, fq):
        """Function fq's tti! sites' constants (global ids), in order."""
        body = self.fns[self.by_path[fq]]['body']['Structured']['body']
        gids = [v['asm']['operands'][0].get('Const', {}).get('kind', {}).get('Global', {}).get('id')
                for kind, v in map(kind_of, statements(body)) if kind == 'InlineAsm']
        if None in gids:
            raise rs_compile.Refusal(f'{fq}: inline asm other than a tti! of a constant')
        return gids

    def calls(self, gid):
        """The paths of the functions a constant's initializer calls."""
        body = self.fns[self.globals[gid]['value']['kind']['Call'][0]['kind']['Fun']]['body']['Structured']['body']
        return {self.path[v['call']['func']['Regular']['kind']['Fun']]
                for kind, v in map(kind_of, statements(body)) if kind == 'Call' and 'Regular' in v['call']['func']}

    def tensix_fns(self):
        """rs_compile's facts of tensix.rs's functions (TensixFn by fq, a trait impl's as `module::Type::name`), from
        the calls rustc resolved; a closure built in a function is part of it. Refused: a function with no body, two
        with one fq, and a call the readers can't follow (tensix_call)."""
        ids = [i for i in self.fq if self.file_of(i) == 'tensix.rs'] + \
            [i for i, f in self.fns.items() if isinstance(f['src'], dict) and 'TraitImpl' in f['src'] and
             i not in self.derived and i not in self.closures and 'Builtin' not in f['item_meta']['name']['elem'] and
             not path(self.traits[f['src']['TraitImpl']['trait_ref']['id']]['item_meta'], self.types)
             .startswith('core::ops::function::Fn') and self.file_of(i) == 'tensix.rs']
        # (not a derived impl's, a closure's body or its Fn impls, or Charon's drop glue)
        key = {i: self.fq.get(i) or self.impl_name(i) for i in ids}
        fns = {}
        for i in ids:
            fq = key[i]
            if fq in fns:
                raise rs_compile.Refusal(f'tensix.rs:{self.fns[i]["item_meta"]["span"]["data"]["beg"]["line"]}: two '
                                         f'functions {fq}, which the trusted layer\'s check can\'t tell apart')
            events, flags = [], {'base': False, 'counters': False}
            pending = [self.fns[i]]
            while pending:
                f = pending.pop(0)
                if not isinstance(f['body'], dict) or 'Structured' not in f['body']:
                    raise rs_compile.Refusal(f'tensix.rs:{f["item_meta"]["span"]["data"]["beg"]["line"]}: {fq} has no '
                                             f'body in the LLBC')
                pending += self.tensix_events(fq, f['body']['Structured'], key, events, flags)
            fns[fq] = rs_compile.TensixFn(fq, self.fns[i]['item_meta']['span']['data']['beg']['line'],
                                          self.path[i].rsplit('::', 1)[1], i not in self.fq, tuple(events),
                                          flags['base'], flags['counters'])
        return fns

    def tensix_events(self, fq, body, key, events, flags):
        """tensix_fns' events and flags of one body of tensix.rs's function fq; returns the closures it builds."""
        sts = [(st, *kind_of(st)) for st in statements(body['body'])]
        # A literal argument: through MIR's temporaries (unnamed locals) written once, never borrowed
        written = Counter(base_local(v[0] if kind == 'Assign' else v['dest']) for _, kind, v in sts
                          if kind in ('Assign', 'Call'))
        written.update(2 * [base_local(v[1][r]['place']) for _, kind, v in sts if kind == 'Assign'
                            for r in ('Ref', 'RawPtr') if r in v[1]])
        temps = {n for n, local in enumerate(body['locals']['locals']) if local['name'] is None and written[n] == 1}
        once = {v[0]['kind']['Local']: v[1] for _, kind, v in sts
                if kind == 'Assign' and v[0]['kind'].get('Local') in temps}

        def arg(o):
            while 'Const' not in o and (o['Copy'][0] if 'Copy' in o else o['Move'])['kind'].get('Local') in once:
                rv = once[(o['Copy'][0] if 'Copy' in o else o['Move'])['kind']['Local']]
                if 'Use' not in rv:
                    k = rv.get('Aggregate', [{}])[0].get('Adt')
                    variant = self.types[k[0]['id']]['kind']['Enum'][k[1]]['name'] if k and k[1] is not None and \
                        isinstance(k[0].get('id'), int) and 'Enum' in self.types[k[0]['id']]['kind'] else None
                    op = rv.get('UnaryOp', [None])[0]
                    return rs_compile.Arg(None, isinstance(op, dict) and 'Cast' in op, variant)
                o = rv['Use'][0]
            k = o.get('Const', {}).get('kind', {})
            return rs_compile.Arg(integer(k['Integer']) if 'Integer' in k else k.get('Bool'), False, None)

        # A match on a Base (`Base::Pack => ..`): a switch on its discriminant, which names the variants
        discriminants = {v[0]['kind'].get('Local') for _, kind, v in sts if kind == 'Assign' and
                         isinstance(t := v[1].get('Discriminant', {}).get('ty', {}).get('Adt', {}).get('id'), int) and
                         path(self.types[t]['item_meta'], self.types) == 'crate::tensix::Base'}
        closures = []
        for st, kind, v in sts:
            line = st['span']['data']['beg']['line']
            if kind == 'Switch':
                o = v['data'].get('scrutinee', {}).get('Value', {})
                flags['base'] |= (o['Copy'][0] if 'Copy' in o else o.get('Move', {})).get('kind', {}).get('Local') \
                    in discriminants
            named = {path(self.globals[g]['item_meta'], self.types) for g in globals_in(st['kind'])}
            flags['counters'] |= any(g.rsplit('::', 1)[1] == 'ADC_PACK' for g in named)
            flags['base'] |= any(g.startswith('crate::tensix::Base::') for g in named)
            if kind == 'InlineAsm':
                g = v['asm']['operands'][0].get('Const', {}).get('kind', {}).get('Global', {}).get('id')
                name, fields = (g is not None and self.instruction(g)) or (None, {})
                flags['counters'] |= name == 'Pacr' or any('ADC_PACK' in n for n in fields.values()) or \
                    g is not None and 'crate::isa::PackAddrMod::setc16' in self.calls(g)
            if kind == 'Assign' and 'Adt' in v[1].get('Aggregate', [{}])[0]:
                d = self.types.get(v[1]['Aggregate'][0]['Adt'][0].get('id'))
                if d is not None and is_closure(d):
                    closures.append(self.fns[d['src']['Closure']['info']['closure_body']['id']])
                elif d is not None:
                    flags['base'] |= path(d['item_meta'], self.types) == 'crate::tensix::Base'
                    flags['counters'] |= path(d['item_meta'], self.types).endswith('::Pacr')
            if kind == 'Call':
                events += self.tensix_call(fq, line, v, key, arg)
            if kind in ('Assign', 'Call'):
                events += [rs_compile.Named(line, self.path[j].rsplit('::', 1)[1]) for j in fn_values(v)]
        return closures

    def tensix_call(self, fq, line, v, key, arg):
        """tensix_events' events of one call: none for MIR's own (a derived impl's, an operator's, a panic, a for loop's
        into_iter and next), else the call and the path it names; its callees: the tensix.rs function called, or a
        trait method's impls. Refused: a call the readers can't follow (a function pointer, a trait method with a
        default body, with no impl or with one outside tensix.rs)."""
        func = v['call']['func'].get('Regular', {}).get('kind', {})
        if 'Fun' in func:
            j = func['Fun']
            p = self.path[j]
            name = p.rsplit('::', 1)[1]
            if j in self.closures:  # a closure built here, called (its body is walked as this function's)
                return [rs_compile.TensixCall(line, '{closure}', False, '{closure}', (), ())]
            if j in self.derived or \
                    p.startswith(('core::ops::arith::', 'core::panicking::')) or \
                    p.startswith('core::') and name in ('into_iter', 'next'):
                return []
            method = isinstance(self.fns[j]['src'], dict) and \
                bool({'InherentImpl', 'TraitImpl', 'TraitDefault'} & set(self.fns[j]['src']))  # an impl's or a trait's
            text = f'.{name}()' if method else p.removeprefix('crate::')
            if method and p.startswith('crate::') and self.file_of(j) != 'tensix.rs':
                # rustc's call doesn't say if it was written `x.f()` or `Type::f(x)`: the readers' method names are
                # tensix.rs's and core's, so another crate function is named by its path, which neither matches
                # (tensix_check takes a primitive module's, isa's encoders, by it)
                name = p
            call = rs_compile.TensixCall(line, name, method, text, (key[j],) if j in key else (),
                                         tuple(map(arg, v['call']['args'])))
            return [call] if method else [call, rs_compile.Named(line, name)]
        if 'Trait' in func:
            tid, index = func['Trait'][0]['trait_decl_ref']['id'], func['Trait'][1]
            trait = path(self.traits[tid]['item_meta'], self.types)
            if trait.startswith('core::ops::function::Fn'):  # a closure passed in, called as `f(x)`
                return [rs_compile.TensixCall(line, '{closure}', False, '{closure}', (), ())]
            method = self.traits[tid]['methods'][index]['skip_binder']
            impls = [j for j, f in self.fns.items() if isinstance(f['src'], dict) and
                     f['src'].get('TraitImpl', {}).get('trait_ref', {}).get('id') == tid and
                     f['src']['TraitImpl']['item_id'] == index]
            if method['default'] is None and impls and all(j in key for j in impls):
                name = method['name']
                return [rs_compile.TensixCall(line, name, True, f'.{name}()', tuple(key[j] for j in impls), ())]
        raise rs_compile.Refusal(f'tensix.rs:{line}: {fq} makes a call the checker can\'t follow to its functions')

    def file_of(self, i):
        return self.files.get(self.fns[i]['item_meta']['span']['data']['file_id'])

    def impl_name(self, i):
        """A trait impl's function's name as rs_compile's: `module::Type::name`."""
        n = self.fns[i]['item_meta']['name']
        ty = n['parent']['elem'].get('Impl', {}).get('Trait', {}).get('impl_trait', {}).get('skip_binder', {})
        ty = ty.get('generics', {}).get('types', [{}])[0] if ty else {}
        if 'Adt' not in ty or '::{impl}::' not in self.path[i]:
            return self.path[i]
        module, name = self.path[i].rsplit('::{impl}::', 1)
        return f'{module}::{path(self.types[ty["Adt"]["id"]]["item_meta"], self.types).rsplit("::", 1)[1]}::{name}'

    def static_init(self, c, gid):
        """A static of atomics' first value: `Atomic*::new(x)` (x), an array `[const { Atomic*::new(x) }; N]` (N of x),
        x a literal or a constant; None for another."""
        body = self.fns[self.globals[gid]['value']['kind']['Call'][0]['kind']['Fun']]['body']['Structured']['body']
        for kind, v in map(kind_of, statements(body)):
            if kind == 'Call' and self.path.get(v['call']['func'].get('Regular', {}).get('kind', {}).get('Fun'), '') \
                    .startswith('core::sync::atomic::') and len(v['call']['args']) == 1:
                x = v['call']['args'][0].get('Const', {}).get('kind', {})
                if 'Global' in x:
                    return self.value(c, x['Global']['id'])
                return integer(x['Integer']) if 'Integer' in x else x.get('Bool')
            if kind == 'Assign' and 'Repeat' in v[1].get('Use', [{}])[0].get('Const', {}).get('kind', {}):
                rep = v[1]['Use'][0]['Const']['kind']['Repeat']
                inner = rep['value']['kind'].get('Global')
                x = self.static_init(c, inner['id']) if inner else None
                return None if x is None else [x] * constant_int({'Constant': rep['count']})
        return None

    def instruction(self, gid):
        """A tti! site's instruction, from its anonymous constant `swizzle(X { .. }.word())`: X's name and each field's
        constant names; None for another form."""
        body = self.fns[self.globals[gid]['value']['kind']['Call'][0]['kind']['Fun']]['body']
        if not isinstance(body, dict) or 'Structured' not in body:
            return None
        stmts = [kind_of(s) for s in body['Structured']['body']['statements']]
        assigns = {v[0]['kind'].get('Local'): v[1] for kind, v in stmts if kind == 'Assign'}
        words = [v for kind, v in stmts if kind == 'Call' and
                 self.path.get(v['call']['func'].get('Regular', {}).get('kind', {}).get('Fun'), '').endswith('::word')]
        if len(words) != 1 or len(words[0]['call']['args']) != 1:
            return None
        name = self.path[words[0]['call']['func']['Regular']['kind']['Fun']].split('::')[-2]
        (kind, arg), = words[0]['call']['args'][0].items()
        agg = assigns.get((arg[0] if kind == 'Copy' else arg)['kind'].get('Local')) if kind != 'Const' else None
        if agg is None or 'Aggregate' not in agg or 'Adt' not in agg['Aggregate'][0]:
            return name, {}
        decl = self.types[agg['Aggregate'][0]['Adt'][0]['id']]['kind'].get('Struct', [])
        return name, {f['name']: self.const_names(o, assigns) for f, o in zip(decl, agg['Aggregate'][1])}

    def const_names(self, o, assigns):
        """The named constants (capitalized, as the macro's tokens show them) operand o of a constant's code is made
        of."""
        (kind, v), = o.items()
        if kind == 'Const':
            if 'Global' not in v['kind']:
                return set()
            name = path(self.globals[v['kind']['Global']['id']]['item_meta'], self.types).rsplit('::', 1)[1]
            return {name} if name[:1].isupper() else set()
        rv = assigns.get((v[0] if kind == 'Copy' else v)['kind'].get('Local'), {})
        if 'BinaryOp' in rv:
            return self.const_names(rv['BinaryOp'][1], assigns) | self.const_names(rv['BinaryOp'][2], assigns)
        if 'Use' in rv:
            return self.const_names(rv['Use'][0], assigns)
        if 'UnaryOp' in rv:
            return self.const_names(rv['UnaryOp'][1], assigns)
        return set()


class Gen:
    """One function's code."""

    def __init__(self, lb, c, f, fn, peek, tti=False, args_of=None):
        """tti: a tti! site's constant; args_of: the function a constant's value is the arguments of (Llbc.value)."""
        self.lb, self.c, self.f, self.fn, self.peek, self.tti, self.args_of = lb, c, f, fn, peek, tti, args_of
        self.inst = getattr(fn, 'inst', None) or {}  # a type-generic instance's types, by parameter name
        body = f.get('body')  # f: a function, or a type for its Item (Llbc.item)
        self.body = body['Structured'] if isinstance(body, dict) and 'Structured' in body else None
        self.lines = []
        self.span = f['item_meta']['span']
        self.loops = []  # enclosing loops' flag names, innermost last
        self.fn_peek, self.in_wait = peek, False

    # Sites and refusals.
    def where(self, span):
        d = span['data']
        return f"{self.lb.files.get(d['file_id'], '?')}:{d['beg']['line']}"

    def refuse(self, message, span=None):
        self.c.refuse(self.node(span or self.span), message)

    def node(self, span):
        """What rs_compile's primitive code takes for a call (its site)."""
        path, line = self.where(span).rsplit(':', 1)
        return types.SimpleNamespace(path=path, line=int(line), args=[])

    def emit(self, indent, line):
        self.lines.append('    ' * indent + line)

    # The function.
    def compile(self):
        if self.body is None:
            self.refuse(f'{self.fn.item.fq}: no body')
        closures = fn_params(self.lb, self.f['generics'])
        if any(g['name'] not in self.inst and g['index'] not in closures for g in self.f['generics']['types']):
            self.refuse('a generic function')
        locs = self.body['locals']
        params = ['T'] + [f'cg{i}' for i in range(len(self.f['generics']['const_generics']))] + \
            [f'v{i}' for i in range(1, locs['arg_count'] + 1)]
        self.emit(0, f'def {self.fn.name}({", ".join(params)}):')
        saved = self.c.peek_mode, self.c.cur_effect
        self.c.peek_mode, self.c.cur_effect = self.peek, self.fn.effect
        try:
            self.block(self.body['body'], 1)
        finally:
            self.c.peek_mode, self.c.cur_effect = saved
        if self.fn.effect and not any('yield' in line for line in self.lines):
            self.emit(1, 'if False: yield')
        return '\n'.join(self.lines)

    def effect(self):
        """Whether the function may yield."""
        if any(is_fn_trait(self.lb, t['trait_']['skip_binder']['id']) for t in self.f['generics']['trait_clauses']):
            return True
        return self.body is not None and self.body_effect(self.body['body'])

    def body_effect(self, blk):
        for st in statements(blk):
            kind, v = kind_of(st)
            if kind == 'Call' and self.call_effect(v['call']['func'], st['span']):
                return True
            if kind == 'Loop' and self.wait_parts(v):
                return True
            if kind == 'InlineAsm' and self.where(st['span']).rsplit(':', 1)[0] not in self.lb.trusted:
                g = v['asm']['operands'][0].get('Const', {}).get('kind', {}).get('Global')  # a tti!'s (inline_asm)
                ins = g and self.lb.instruction(g['id'])
                if ins and ins[0] in (*rs_compile.RAW_L1, rs_compile.RAW_STALL, *rs_compile.PACK_WORDS):
                    return True
            for fid in fn_values(v) if kind in ('Assign', 'Call') else ():
                item = self.crate_fn(fid, st['span'])
                if item is not None and not self.c.primitive(item) and self.c.fn_effect(item):
                    return True
            if kind == 'Assign' and 'Aggregate' in v[1] and 'Adt' in v[1]['Aggregate'][0]:
                d = self.lb.types.get(v[1]['Aggregate'][0]['Adt'][0].get('id'), {})
                body = is_closure(d) and self.lb.fns[d['src']['Closure']['info']['closure_body']['id']]
                if body and Gen(self.lb, self.c, body, self.fn, False).effect():
                    return True
        return False

    def call_effect(self, func, span):
        fid = func.get('Regular', {}).get('kind', {}).get('Fun')
        if fid is None or fid in self.lb.closures:
            return False
        fq = self.lb.path[fid]
        if fq.startswith('core::sync::atomic::'):
            return fq.rsplit('::', 1)[1] in ('load', 'store', 'swap', 'fetch_add')
        item = self.crate_fn(fid, span)
        if item is None:
            return False
        if fq == 'crate::hw::push' and self.where(span).rsplit(':', 1)[0] not in self.lb.trusted:
            tid = func['Regular']['generics']['types'][0].get('Adt', {}).get('id')
            if isinstance(tid, int) and \
                    path(self.lb.types[tid]['item_meta'], self.lb.types).rsplit('::', 1)[1] in rs_compile.PACK_WORDS:
                return True  # a pack or a packer counter write: the replay follows it
        prim = self.c.primitive(item)
        return prim not in rs_compile.PURE_PRIMITIVES if prim else self.c.fn_effect(item)

    def crate_fn(self, fid, span):
        """Function fid's Item for its effect, or None for another crate's, a derived impl's or the trusted layer's
        trait impls'; a crate function with no Item otherwise is refused, as call_code refuses its call."""
        item = self.fn_item(fid)
        f = self.lb.fns[fid]
        if item is None and self.lb.path[fid].startswith('crate::') and fid not in self.lb.derived and \
                self.lb.files.get(f['item_meta']['span']['data']['file_id']) not in self.lb.trusted:
            self.refuse(f'a call of {self.lb.path[fid]}', span)
        return item

    def fn_item(self, fid):
        """A crate function's Item, made from its declaration, or None for a trait impl's or another crate's."""
        if fid not in self.lb.fn_items:
            f, item = self.lb.fns[fid], None
            if fid in self.lb.fq:
                impl = f['src'].get('InherentImpl') if isinstance(f['src'], dict) else None
                owner = impl and self.type_item(impl['self_ty']['Adt']['id'], f['item_meta']['span'])
                item = rs_compile.Item('fn', FnDecl(self.lb, f, impl), None, self.lb.fq[fid], owner=owner)
            self.lb.fn_items[fid] = item
        return self.lb.fn_items[fid]

    # Statements.
    def block(self, blk, ind):
        start = len(self.lines)
        for st in blk['statements']:
            self.stmt(st, ind)
        if len(self.lines) == start:
            self.emit(ind, 'pass')

    def stmt(self, st, ind):
        k = st['kind']
        span = self.span = st['span']  # also the site of what an operand refuses
        (kind, v), = k.items() if isinstance(k, dict) else ((k, None),)
        if kind in ('StorageLive', 'StorageDead', 'Borrowck', 'Drop', 'Nop'):
            return
        self.emit(ind, f'pass  # @{self.where(span)}')
        if kind == 'Return':
            self.emit(ind, 'return v0')
        elif kind == 'Assign':
            place, rv = v
            self.store(place, self.rvalue(rv, span, ind), ind, span)
        elif kind == 'Call':
            self.call(v, span, ind)
        elif kind == 'Switch':
            self.switch(v, span, ind)
        elif kind == 'Loop':
            self.loop(v, span, ind)
        elif kind in ('Break', 'Continue'):
            self.jump(kind, v, ind)
        elif kind == 'Assert':
            want = 'True' if v['assert']['expected'] else 'False'
            self.emit(ind, f'if truth({self.operand(v["assert"]["cond"])}) != {want}:')
            self.emit(ind + 1, f'raise FirmwareError({self.c.site(self.node(span))}, '
                               f'"assert! failed (the tile would stop)")')
        elif kind == 'InlineAsm':
            self.inline_asm(v['asm'], span, ind)
            self.block(v['fallthrough'], ind)
        elif kind in ('Abort', 'Panic'):
            self.emit(ind, f'raise FirmwareError({self.c.site(self.node(span))}, "a panic (the tile stops)")')
        elif kind == 'UndefinedBehavior':
            self.emit(ind, f'raise FirmwareError({self.c.site(self.node(span))}, "undefined behavior (a path rustc '
                           f'assumes is never taken)")')
        else:
            self.refuse(f'statement {kind}', span)

    def inline_asm(self, asm, span, ind):
        """A tti! site (`.4byte` of a constant instruction word) outside the trusted layer: a raw STALLWAIT, a pack word
        the replay follows, or an unpack or pack on its unit's base."""
        ops = asm['operands']
        if [t.get('Text') for t in asm['template']][:1] != ['.4byte '] or len(ops) != 1 or 'Const' not in ops[0] or \
                'Global' not in ops[0]['Const']['kind']:
            self.refuse('inline asm other than tti!', span)
        g = ops[0]['Const']['kind']['Global']
        if self.where(span).rsplit(':', 1)[0] in self.lb.trusted:
            return
        instruction = self.lb.instruction(g['id'])
        if instruction is None:
            self.refuse('a tti! whose constant is not `swizzle(X { .. }.word())`', span)
        name, fields = instruction
        # A constant that uses its generic arguments has no value here: refused for the instructions whose value the
        # replay reads
        init = self.lb.fns[self.lb.globals[g['id']]['value']['kind']['Call'][0]['kind']['Fun']]
        if (g['generics']['types'] or g['generics']['const_generics']) and \
                name in (rs_compile.RAW_STALL, *rs_compile.PACK_WORDS, *rs_compile.RAW_L1) and \
                names_generic(init['body']):
            self.refuse(f'a tti! of {name} in a generic function (its constant uses the generic arguments)', span)
        if name == rs_compile.RAW_STALL:
            stall, wait = (sorted(fields.get(f, ())) for f in ('stall', 'wait'))
            code = f'T.tensix_stall({stall!r}, {wait!r}, {self.c.site(self.node(span))})'
        elif name in rs_compile.PACK_WORDS:
            x = self.c.global_value(self.lb.value(self.c, g['id'], tti=True))
            code = f'T.tensix_word({name!r}, {x}, {self.c.site(self.node(span))})'
        elif name in rs_compile.RAW_L1_REFUSED:
            self.refuse(f'{name} outside the trusted layer: its L1 accesses have no footprint in the replay', span)
        elif name in rs_compile.RAW_L1:
            units = rs_compile.RAW_L1[name]
            unit = next(iter(units.values())) if len(units) == 1 else \
                units.get(str(getattr(self.lb.value(self.c, g['id'], tti=True), units['field'])))
            if unit is None:
                self.refuse(f'{name}: which unit it runs on is not one the checker knows', span)
            code = f'T.tensix_raw({unit!r}, {self.c.site(self.node(span))})'
        else:
            return
        if not self.fn.effect or self.peek:
            self.refuse(f'{name} inside a constant, a pure function or a wait condition', span)
        self.emit(ind, f'yield from {code}')

    def jump(self, kind, depth, ind):
        """break or continue `depth` loops out: Python's own for the innermost; outer ones through the loops' flags."""
        if self.in_wait:
            self.emit(ind, 'return False')  # a wait's condition leaves only by its loop's break
            return
        if depth > 0:
            self.emit(ind, f'{self.loops[-1]} = {(kind, depth)!r}')
        self.emit(ind, 'break' if kind == 'Break' or depth > 0 else 'continue')

    def switch(self, v, span, ind):
        d = v['data']
        if 'scrutinee' not in d:
            self.refuse(f'switch {list(d)}', span)
        s = self.operand(d['scrutinee']['Value'])
        boolean = is_bool(operand_type(d['scrutinee']['Value']))
        first = True
        for lit, idx in d['branches']:
            value = lit['kind']
            test = (f'truth({s})' if value['Bool'] else f'not truth({s})') if boolean else \
                f'{s} == {int(next(iter(value["Integer"].values()))[1])}'
            self.emit(ind, f'{"if" if first else "elif"} {test}:')
            self.block(v['branches'][idx], ind + 1)
            first = False
        if first:
            self.block(v['branches'][d['fallback']], ind)
            return
        self.emit(ind, 'else:')
        self.block(v['branches'][d['fallback']], ind + 1)

    def loop(self, body, span, ind):
        if [kind_of(st) for st in body['statements'] if not is_unit(st)] == [('Continue', 0)]:
            # `loop {}`: the firmware stops this tile here on purpose.
            self.emit(ind, f'raise FirmwareError({self.c.site(self.node(span))}, "the tile stops (an empty loop)")')
            return
        wait = self.wait_parts(body)
        if wait:
            self.wait(*wait, span, ind)
            return
        # A jump out of more than this loop sets its flag, (kind, levels), and leaves it; after it, the next loop out
        # takes the jump on.
        flag = f'ctl_{len(self.lines)}'
        deep = any(self.deep_jumps(body, 0))
        if deep:
            self.emit(ind, f'{flag} = None')
        trips, count = self.c.trip_counter(self.node(span))
        self.emit(ind, f'{trips} = 0')
        self.emit(ind, 'while True:')
        self.emit(ind + 1, count)
        self.loops.append(flag)
        try:
            self.block(body, ind + 1)
        finally:
            self.loops.pop()
        if deep:
            self.emit(ind, f'if {flag} is not None:')
            self.emit(ind + 1, f'if {flag}[1] > 1:')
            self.emit(ind + 2, f'{self.loops[-1]} = ({flag}[0], {flag}[1] - 1)')
            self.emit(ind + 2, 'break')
            self.emit(ind + 1, f'if {flag}[0] == "Break":')
            self.emit(ind + 2, 'break')
            self.emit(ind + 1, 'continue')

    def wait_parts(self, body):
        """A wait loop's condition and whether it fences, or None: MIR's form of the two the subset takes,
        `while c {}` and `while c { fence(); }`. The condition's statements end in the switch
        that leaves by `break`; after it, only `fence()` or `pause()` and `continue`; and the condition assigns no local
        read after the loop."""
        sts = [st for st in body['statements'] if not is_unit(st)]
        last = max((i for i, st in enumerate(sts) if kind_of(st)[0] == 'Switch'), default=None)
        if last is None or sts[-1]['kind'] != {'Continue': 0}:
            return None
        cond, fenced = sts[:last + 1], False
        for kind, v in map(kind_of, sts[last + 1:-1]):
            func = v['call']['func'] if kind == 'Call' else {}
            name = self.lb.path.get(func.get('Regular', {}).get('kind', {}).get('Fun'), '').rsplit('::', 1)[-1]
            if name not in ('fence', 'pause') or v['call']['args']:
                return None
            fenced |= name == 'fence'
        if any(kind not in ('Assign', 'Call', 'Switch', 'Break', 'StorageLive', 'StorageDead', 'Nop') or
               kind == 'Break' and v != 0 for kind, v in map(kind_of, statements({'statements': cond}))):
            return None
        outside = set(locals_in(self.body['body'], skip=body))
        if assigned_in({'statements': cond}) & outside:
            return None
        return cond, fenced

    def wait(self, cond, fenced, span, ind):
        """The condition as a function the engine calls without yielding (peek): True while the loop goes on."""
        name = f'wait_{len(self.lines)}'
        self.emit(ind, f'def {name}():')
        saved = self.c.peek_mode, self.c.cur_effect
        self.c.peek_mode, self.c.cur_effect, self.peek, self.in_wait = True, False, True, True
        try:
            self.block({'statements': cond}, ind + 1)
            self.emit(ind + 1, 'return True')
        finally:
            (self.c.peek_mode, self.c.cur_effect), self.peek, self.in_wait = saved, self.fn_peek, False
        self.emit(ind, f'yield ("spin", {name}, {self.c.site(self.node(span))}, {fenced})')

    def deep_jumps(self, blk, level):
        """The break and continue statements in blk that leave the loop `level` levels up from it."""
        for st in blk['statements']:
            k = st['kind']
            if not isinstance(k, dict):
                continue
            (kind, v), = k.items()
            if kind in ('Break', 'Continue') and v > level:
                yield st
            elif kind == 'Loop':
                yield from self.deep_jumps(v, level + 1)
            elif kind == 'Switch':
                for b in v['branches']:
                    yield from self.deep_jumps(b, level)

    # Calls.
    def call(self, v, span, ind):
        func = v['call']['func']
        kind = func['Regular']['kind'] if 'Regular' in func else {}
        if 'Fun' in kind and self.lb.path[kind['Fun']] == 'core::panicking::panic':  # assert!'s, its message a &str
            self.emit(ind, f'raise FirmwareError({self.c.site(self.node(span))}, "a panic (the tile stops)")')
            return
        args = [self.operand(a) for a in v['call']['args']]
        # a closure called, built here (its body's function) or passed in (Fn's, FnMut's or FnOnce's method on an
        # `impl Fn` parameter): its arguments come as one tuple
        if kind.get('Fun') in self.lb.closures or \
                'Trait' in kind and is_fn_trait(self.lb, kind['Trait'][0]['trait_decl_ref']['id']):
            arity = len(operand_type(v['call']['args'][1])['Adt']['generics']['types'])
            self.store(v['dest'], self.c.gcall('call_value', args[0] + (f', *{args[1]}' if arity else '')), ind, span)
            return
        if 'Trait' in kind:  # a trait's method on a type parameter, Into::into of an `impl Into<u32>`
            trait = path(self.lb.traits[kind['Trait'][0]['trait_decl_ref']['id']]['item_meta'], self.lb.types)
            self.refuse(f'a call of a {trait} method on a type parameter', span)
        if 'Fun' not in kind:
            self.refuse(f'a call of {list(func)}', span)
        fid = kind['Fun']
        fq = self.lb.path[fid]
        if fq.startswith(('core::slice::index::{impl}::', 'core::array::{impl}::')) and \
                fq.rsplit('::', 1)[1] in ('index', 'index_mut'):  # `&a[..hi]`, `&mut a[lo..]`
            self.store(v['dest'], f'subslice({args[0]}, {self.slice_range(v["call"]["args"][1], args[1], span)})',
                       ind, span)
            return
        if self.args_of and fq == self.args_of:
            self.emit(ind, f'return ({"".join(a + ", " for a in args)})')
            return
        if self.tti and fq.rsplit('::', 1)[1] in ('word', 'swizzle'):
            self.store(v['dest'], args[0], ind, span)
            return
        code = self.library_call(fq, self.lb.fns[fid], args, func['Regular']['generics'], span)
        tys = func['Regular']['generics']['types']
        if code is None and fid in self.lb.derived:
            code = self.derived_call(self.lb.derived[fid], fq.rsplit('::', 1)[1], self.lb.fns[fid], args, span)
        elif code is None and tys and (fq.rsplit('::', 1)[0], tys[0].get('Adt', {}).get('id')) in self.lb.derived_for:
            code = self.derived_call(*fq.rsplit('::', 1), self.lb.fns[fid], args, span)
        if code is not None:
            self.store(v['dest'], code, ind, span)
            return
        code = self.call_code(fid, func['Regular']['generics'], args, span, ind)
        self.store(v['dest'], code, ind, span)

    def slice_range(self, o, code, span):
        """A slice's index `..hi` or `lo..` (operand o, its code) as a range; a `lo..` is an iterator, so its
        bound is read from the aggregate MIR built it with."""
        tid = operand_type(o).get('Adt', {}).get('id')
        fq = path(self.lb.types[tid]['item_meta'], self.lb.types) if isinstance(tid, int) else None
        if fq == 'core::ops::range::RangeTo':
            return code
        # MIR builds the range into a temporary just before the call, so its bound's local still holds that value
        local = o.get('Move', {}).get('kind', {}).get('Local')
        made = [v[1]['Aggregate'][1] for kind, v in map(kind_of, statements(self.body['body']))
                if kind == 'Assign' and v[0]['kind'] == {'Local': local} and 'Aggregate' in v[1]]
        if fq != 'core::ops::range::RangeFrom' or len(made) != 1:
            self.refuse(f'a slice indexed by {fq}', span)
        return f'slice({self.operand(made[0][0])}, None)'

    def derived_call(self, trait, name, f, args, span):
        """A #[derive(..)] impl's function, as rs_compile runs it: `==` on the values, a Default from the fields'."""
        if trait == 'core::cmp::PartialEq' and name in ('eq', 'ne'):
            return f'({args[0]} {"==" if name == "eq" else "!="} {args[1]})'
        out = f['signature']['output']
        if trait == 'core::default::Default' and isinstance(out.get('Adt', {}).get('id'), int):
            item = self.type_item(out['Adt']['id'], span)
            return f'cp({self.c.global_value(self.c.default_value(item, self.node(span)))})'
        self.refuse(f'a call of the derived {trait}::{name}', span)

    def call_code(self, fid, generics, args, span, ind):
        """A call of crate function fid, its type and const arguments in `generics`: the function's own (an impl's
        belong to its Self), one instance for each set of types."""
        c = self.c
        fq, f = self.lb.path[fid], self.lb.fns[fid]
        item = self.fn_item(fid)
        if item is None:
            question = fq in ('core::option::{impl}::branch', 'core::result::{impl}::branch')  # `x?`
            self.refuse('? is outside the subset' if question else f'a call of {fq}', span)
        types = {g['name']: t for g, t in zip(f['generics']['types'], generics['types'])}
        if any(g[0] == 'type' and g[1] not in types for g in item.node.generics):
            self.refuse(f'a call of generic {fq}', span)
        inst = {g[1]: self.type_of(types[g[1]], span) for g in item.node.generics if g[0] == 'type'} or None
        own = [g[1] for g in item.node.generics if g[0] == 'const']
        prim = c.primitive(item)
        if fq == 'crate::hw::push':  # a pack word outside the trusted layer (PACK_WORDS): the replay follows it
            tid = generics['types'][0].get('Adt', {}).get('id')
            word = path(self.lb.types[tid]['item_meta'], self.lb.types).rsplit('::', 1)[1] if \
                isinstance(tid, int) else None
            trusted = self.where(span).rsplit(':', 1)[0] in self.lb.trusted
            if (word in rs_compile.RAW_L1 or word in rs_compile.RAW_L1_REFUSED) and not trusted:
                self.refuse(f'push({word} ..) outside the trusted layer: an unpack or pack is written tti!(..), which '
                            'the replay gives its footprint', span)
            if word is None and not trusted:  # a u32 word could be a pack or a counter write the replay can't read
                self.refuse('push(..) outside the trusted layer of something other than an instruction\'s struct: the '
                            'replay reads its fields', span)
            if word in rs_compile.PACK_WORDS and not trusted:
                if not self.fn.effect or self.peek:
                    self.refuse(f'{word} inside a constant, a pure function or a wait condition', span)
                return f'(yield from T.tensix_word({word!r}, {args[0]}, {c.site(self.node(span))}))'
        if prim:
            if own and prim not in ('tensix', 'tensix_body'):  # primitive_code's 'tensix' and 'tensix_body' read none
                self.refuse(f'a call of {fq} with const arguments', span)
            lines, code, _ = c.primitive_call(prim, item, self.node(span), [], args, None,
                                              {**c.impl_generics(item), **(inst or {})}, None)
            for line in lines:
                self.emit(ind, line)
            return code
        if [g['name'] for g in f['generics']['const_generics']] != own:
            self.refuse(f'a call of {fq}, whose impl has const parameters', span)
        cgs = [self.const_generic(g, span) for g in generics['const_generics']]
        fn = c.fn_name(item, peek=self.peek, inst=inst)
        call = f'{fn.name}(T{"".join(", " + a for a in cgs + args)})'
        if fn.effect and not self.peek:
            if not self.fn.effect:
                self.refuse(f'{fq} touches memory or the NoC, inside a constant or a pure function', span)
            return f'(yield from {call})'
        return call

    def library_call(self, fq, f, args, generics, span):
        """A call of core's or of the trusted layer's generic methods, as rs_compile runs them, or None."""
        name = fq.rsplit('::', 1)[1]
        a = args
        inputs = f['signature']['inputs']
        if fq.startswith(('core::slice::iter::', 'core::array::')) and name == 'into_iter':
            by_place = inputs[0].get('Ref', [None, {}, None])[2] == 'Mut'
            return f'iter(iter_mut({a[0]}))' if by_place else f'iter(liter_any({a[0]}))'
        if fq == 'core::iter::traits::iterator::Iterator::zip':
            _, other, mut = generics['types'][1].get('Ref', (None, {}, None))
            by_place = mut == 'Mut' and ('Slice' in other or 'Array' in other)
            return f'iter(izip({a[0]}, {f"iter_mut({a[1]})" if by_place else a[1]}))'
        if fq == 'core::mem::size_of':
            return str(self.c.size_of(self.type_of(generics['types'][0], span), self.node(span)))
        if fq == 'crate::hw::Rows::new':
            return f'RowsBuf({self.const_generic(generics["const_generics"][0], span)})'
        rows = inputs and self.lb.types.get(inputs[0].get('Ref', [None, {}])[1].get('Adt', {}).get('id'))
        if rows and path(rows['item_meta'], self.lb.types) == 'crate::hw::Rows' and \
                name in ('deref', 'deref_mut', 'into_iter'):  # a RowsBuf is the slice written so far
            return f'iter({a[0]})' if name == 'into_iter' else a[0]
        if fq.startswith('core::ops::arith::') and name in ('add', 'sub', 'mul') and inputs:
            # `&x - y`, the operator's impl for a reference: as the operator (core inherits the overflow checks)
            t = rs_type(inputs[0].get('Ref', [None, inputs[0]])[1])
            if t in rs_compile.FLOAT:
                return self.c.fop(a[0], ARITH[name.capitalize()], a[1], t)
            if t in rs_compile.INT:
                return self.c.checked(f'{a[0]} {ARITH[name.capitalize()]} {a[1]}', t, self.node(span))
        # Calls that take a closure, through the runtime's helpers (Compiler.gcall).
        if fq == 'core::option::Option::map':
            return self.c.gcall('opt_map', f'{a[0]}, {a[1]}')
        if fq == 'core::option::Option::map_or':
            return self.c.gcall('opt_map_or', f'{a[0]}, {a[1]}, {a[2]}')
        if fq in ('core::iter::traits::iterator::Iterator::any', 'core::iter::traits::iterator::Iterator::all'):
            return self.c.gcall('iany', f'{a[0]}, {a[1]}, {name == "any"}')
        if fq == 'core::array::from_fn':
            return self.c.gcall('from_fn', f'{self.const_generic(generics["const_generics"][0], span)}, {a[0]}')
        if fq == 'core::array::{impl}::map':
            return self.c.gcall('map_array', f'{a[0]}, {a[1]}')
        if fq.startswith('crate::hw::Vol::') and name in ('get', 'set', 'addr'):
            node = self.node(span)
            return self.c.vol_call(node, name, a[0], a[1] if name == 'set' else None, self.c.site(node))
        if fq.startswith('core::sync::atomic::') and name in ('load', 'store'):
            return f'{a[0]}.get()' if name == 'load' else f'{a[0]}.set({a[1]})'
        if fq.startswith('core::iter::') and name == 'into_iter':
            return a[0]
        if name == 'next' and fq.startswith(('core::iter::range::', 'core::slice::iter::', 'core::array::iter::',
                                             'core::iter::adapters::')):
            return f'inext({a[0]})'
        if name in ('len', 'iter', 'iter_mut', 'at', 'at_mut', 'from', 'from_mut', 'upto') and \
                fq.startswith(('core::slice::', 'crate::hw::')) and f['generics']['types'] and \
                inputs and 'Slice' in inputs[0].get('Ref', [None, {}])[1]:
            t = ('slice', self.type_of(generics['types'][0], span))
            if isinstance(t[1], tuple) and t[1][0] in ('vol', 'lref'):  # an L1 record's array
                if name in ('at', 'at_mut'):
                    return f'lindex({a[0]}, {a[1]})'
                if name in ('iter', 'iter_mut'):
                    return f'iter(liter({a[0]}))'
                if name == 'len':
                    return f'{a[0]}.lay[2]'
                self.refuse(f'{fq} on L1 words or records', span)
        elif fq.startswith('core::iter::traits::iterator::Iterator::') and \
                name in ('enumerate', 'skip', 'take', 'rev', 'step_by'):
            t = ('iter', None)
        elif fq.startswith('core::option::Option::') and name in ('is_some', 'is_none', 'unwrap_or'):
            t = ('opt', self.type_of(generics['types'][0], span))
        elif fq.startswith(('core::num::', 'core::cmp::')) and inputs:
            t = int_name(inputs[0])
        elif fq.startswith('core::f32::') and inputs:
            t = rs_type(inputs[0])
        else:
            return None
        if t is None:
            return None
        if name in ('eq', 'ne', 'lt', 'le', 'gt', 'ge'):
            return f'({a[0]} {COMPARE[name.capitalize()]} {a[1]})'
        node = self.node(span)
        lines, code, _ = self.c.builtin_method(node, name, [], a[0], a[1:], t, None, None, self.c.site(node), None)
        if lines:
            self.refuse(f'{fq} as more than an expression', span)
        # next() takes an iterator
        return f'iter({code})' if name in ('iter', 'iter_mut', 'enumerate', 'skip', 'take', 'rev', 'step_by') else code

    def const_generic(self, g, span):
        if 'Value' in g:
            return repr(self.literal(g['Value'], span))
        if 'Var' in g:
            return f'cg{g["Var"]["Bound"][1]}'
        if 'kind' in g:  # a constant expression
            return self.constant(g, span)
        self.refuse(f'const argument {g}', span)

    # Places: each a Python expression to read, or to assign to.
    def place(self, p, span):
        k = p['kind']
        if 'Local' in k:
            return f'v{k["Local"]}'
        if 'Global' in k:
            return self.global_code(k['Global']['id'], span)
        base, elem = k['Projection']
        b = self.place(base, span)
        if elem == 'Deref':
            if 'RawPtr' in base['ty']:
                self.refuse('a read through a pointer', span)
            return b
        ty = base['ty']
        while 'Ref' in ty:
            ty = ty['Ref'][1]
        if isinstance(elem, dict) and 'Field' in elem:
            variant, index = elem['Field']
            if ty.get('Adt', {}).get('builtin') == 'Tuple':
                return f'{b}[{index}]'
            if 'Adt' in ty and is_closure(self.lb.types.get(ty['Adt']['id'], {})):
                return f'{b}[{index}]'  # a closure's captures, a list
            if 'Adt' in ty and isinstance(ty['Adt']['id'], int):
                return self.field(b, ty['Adt']['id'], variant, index, span)
            self.refuse(f'a field of {ty}', span)
        if isinstance(elem, dict) and 'Index' in elem and not elem['Index']['from_end'] and \
                ('Array' in ty or 'Slice' in ty):
            i = self.operand(elem['Index']['offset'])
            et = self.type_of((ty.get('Array') or ty['Slice'])[0], span)
            return f'lindex({b}, {i})' if isinstance(et, tuple) and et[0] in ('vol', 'lref') else f'{b}[{i}]'
        self.refuse(f'place {elem}', span)

    def field(self, base, tid, variant, index, span):
        d = self.lb.types[tid]
        kind = d['kind']
        if 'Struct' in kind:
            item = self.type_item(tid, span)
            names = [f[0] if not item.node.tuple else f'_{f[0]}' for f in item.node.fields]
            if self.c.is_record(item):
                node = self.node(span)
                off, ft = self.c.layout(item, node)[0][names[index]]
                return f'LRef({base}.addr + {off}, {self.c.lay_code(ft, node)})'
            return f'{base}.{names[index]}'
        if 'Enum' in kind and path(d['item_meta'], self.lb.types) == 'core::option::Option' and variant == 1:
            return f'{base}.v'
        if 'Enum' in kind:
            # a variant's field
            return f'{base}.fields[{kind["Enum"][variant]["fields"][index]["name"]!r}]'
        self.refuse(f'a field of {path(d["item_meta"], self.lb.types)}', span)

    def type_of(self, ty, span):
        """A type as rs_compile's emitters take one."""
        if 'Scalar' in ty:
            return rs_type(ty)
        if 'Ref' in ty:
            return ('ref', ty['Ref'][2] == 'Mut', self.type_of(ty['Ref'][1], span))
        if 'Array' in ty:
            n = ty['Array'][1]
            length = self.literal(n['kind'], span) if 'Integer' in n.get('kind', {}) else self.constant(n, span)
            return ('array', self.type_of(ty['Array'][0], span), length)
        if 'Slice' in ty:
            return ('slice', self.type_of(ty['Slice'][0], span))
        if ty.get('TypeVar', {}).get('Bound', [None])[0] == 0 and self.inst:
            return self.inst[self.f['generics']['types'][ty['TypeVar']['Bound'][1]]['name']]  # the instance's
        adt = ty.get('Adt', {})
        args = adt.get('generics', {}).get('types', [])
        if adt.get('builtin') == 'Tuple':
            if not args:
                return 'unit'
            return ('tuple', tuple(self.type_of(t, span) for t in args))
        if isinstance(adt.get('id'), int):
            fq = path(self.lb.types[adt['id']]['item_meta'], self.lb.types)
            if fq == 'core::sync::atomic::Atomic' and rs_type(args[0]) == 'u32':
                return ('atomic', 'AtomicU32')
            if fq == 'core::sync::atomic::Atomic' and rs_type(args[0]) == 'bool':
                return ('atomic', 'AtomicBool')
            if fq == 'core::option::Option':
                return ('opt', self.type_of(args[0], span))
            if fq == 'crate::hw::Vol':
                return ('vol', self.type_of(args[0], span))
            item = self.type_item(adt['id'], span)
            return ('lref', item) if item.kind == 'struct' and self.c.is_record(item) else (item.kind, item)
        self.refuse(f'type {ty}', span)

    def type_item(self, tid, span):
        """The crate's struct or enum: an rs_compile Item whose node is its declaration here (Decl), with its layout (a
        struct's field offsets and size, an enum's size) as rustc lays it out for the crate's target."""
        item = self.lb.items.get(tid)
        if item is not None:
            return item
        d = self.lb.types[tid]
        fq = path(d['item_meta'], self.lb.types)
        if not fq.startswith('crate::') or not {'Struct', 'Enum'} & set(d['kind']):
            self.refuse(f'type {fq}', span)
        item = self.lb.items[tid] = rs_compile.Item('struct' if 'Struct' in d['kind'] else 'enum', None, None, fq)
        item.cache['record'] = False  # until its fields are known (a field may point back to it)
        item.node = Decl(self, d, tid, span)
        layout = d['layout'][0]['value']  # the crate's target's, the only one
        size = constant_int(layout['size']['chosen'])  # a generic type's depends on its parameters
        if item.kind == 'struct':
            elems = []
            for _, t, _, _ in item.node.fields:
                while isinstance(t, tuple) and t[0] == 'array':
                    t = t[1]
                elems.append(t)
            item.cache['record'] = any(isinstance(t, tuple) and t[0] in ('vol', 'lref') for t in elems)
            offsets = [constant_int(o['chosen']) for o in layout['variant_layouts'][0]['field_offsets']]
            if size is not None and None not in offsets:
                item.cache['layout'] = ({f[0]: (o, f[1]) for f, o in zip(item.node.fields, offsets)}, size)
        elif size is not None:
            item.cache['layout'] = ({}, size)
        return item

    def global_code(self, gid, span):
        g = self.lb.globals[gid]
        if g['global_kind'] == 'AnonConst' and g['ty'].get('Adt', {}).get('builtin') == 'Tuple' and \
                not g['ty']['Adt']['generics']['types']:
            return 'None'  # a `const { }` block's compile-time assertions: rustc's
        fq = path(g['item_meta'], self.lb.types)
        if fq.startswith('core::') and 'Scalar' in g['ty']:  # f32::MAX, u8::BITS and the like (prim_value)
            owner = g['item_meta']['name']['parent']['elem'].get('Impl', {}).get('Ty', {}).get('skip_binder', g['ty'])
            return self.c.prim_value(f'{rs_type(owner)}::{fq.rsplit("::", 1)[1]}', self.node(span))
        if isinstance(g['global_kind'], dict) and g['global_kind']['Static']['is_mut']:
            self.refuse('unsafe outside the trusted layer: a static mut', span)
        t = self.type_of(g['ty'], span) if isinstance(g['global_kind'], dict) else None  # a static's
        elem = t[1] if isinstance(t, tuple) and t[0] == 'array' else t
        if isinstance(elem, tuple) and elem[0] == 'atomic':  # one atomic or an array; other statics are constants
            init = self.lb.static_init(self.c, gid)
            if init is None:
                self.refuse('a static initializer outside the subset', span)
            return self.c.static_slot(fq, t[0] == 'atomic', init)
        if 'Call' not in g['value']['kind']:
            self.refuse(f'constant {fq}', span)
        init = self.lb.fns[g['value']['kind']['Call'][0]['kind']['Fun']]
        if (init['generics']['types'] or init['generics']['const_generics']) and names_generic(init['body']):
            self.refuse(f'constant {fq}, which uses its function\'s generic arguments', span)
        return self.c.global_value(self.lb.value(self.c, gid))

    def store(self, p, code, ind, span):
        k = p['kind']
        if 'Projection' in k and k['Projection'][1] == 'Deref':
            self.emit(ind, f'assign_deref({self.place(k["Projection"][0], span)}, {code})')
            return
        self.emit(ind, f'{self.place(p, span)} = {code}')

    # Operands and values.
    def operand(self, o):
        (kind, v), = o.items()
        if kind in ('Copy', 'Move'):
            p = v[0] if kind == 'Copy' else v
            code = self.place(p, self.span)
            if read_through_mut(p):
                return f'deref({code})'
            return f'cp({code})' if kind == 'Copy' and ('Adt' in p['ty'] or 'Array' in p['ty']) else code
        if kind == 'Const':  # copied where it is used
            code = self.constant(v, self.span)
            return f'cp({code})' if 'Adt' in v['ty'] or 'Array' in v['ty'] else code
        self.refuse(f'operand {kind}')

    def literal(self, lit, span):
        if 'Integer' in lit:
            return integer(lit['Integer'])
        if 'Bool' in lit:
            return lit['Bool']
        self.refuse(f'literal {list(lit)}', span)

    def constant(self, v, span):
        k = v['kind']
        if 'Integer' in k or 'Bool' in k:
            x = self.literal(k, span)
            return f'({x!r})' if not isinstance(x, bool) and x < 0 else repr(x)
        if 'Float' in k and k['Float']['ty'] in ('F32', 'F64'):  # rustc's value, by its bits
            value, bits = ('<f', '<I') if k['Float']['ty'] == 'F32' else ('<d', '<Q')
            x = struct.unpack(value, struct.pack(bits, int(k['Float']['bits'])))[0]
            if math.isinf(x):  # Charon's reading of a literal past the type's range (overflowing_literals)
                self.refuse(f'a literal out of range for {k["Float"]["ty"].lower()} (rustc denies it by default)', span)
            return self.c.global_value(x)
        if 'Global' in k:
            return self.global_code(k['Global']['id'], span)
        if 'Ref' in k:  # a promoted &CONST or &literal: the value (references are erased)
            inner = k['Ref'][0]
            if 'Global' in inner['kind']:
                return self.global_code(inner['kind']['Global']['Global']['id'], span)
            return self.constant(inner, span)
        if 'Var' in k:
            return self.const_generic(k, span)
        if 'FnDef' in k and 'Fun' in k['FnDef']['kind'] and not k['FnDef']['generics']['types']:
            fq = self.lb.path[k['FnDef']['kind']['Fun']]
            item = self.fn_item(k['FnDef']['kind']['Fun'])
            if item is not None:
                return self.c.fn_value(item, self.node(span))
            if fq.startswith('core::f32::'):  # f32::to_bits as a value, from prim_value's table
                return self.c.prim_value(f'f32::{fq.rsplit("::", 1)[1]}', self.node(span))
        if 'OffsetOf' in k:  # offset_of!(Record, field)
            item = self.type_item(k['OffsetOf'][0]['id'], span)
            return str(self.c.layout(item, self.node(span))[0][item.node.fields[k['OffsetOf'][2]][0]][0])
        if 'Adt' in k and k['Adt'] == [None, []]:
            return 'None'
        self.refuse(f'constant {list(k)}', span)

    def rvalue(self, rv, span, ind):
        (kind, v), = rv.items()
        if kind == 'Use':
            return self.operand(v[0])
        if kind == 'BinaryOp':
            return self.binary(v[0], v[1], v[2], span)
        if kind == 'UnaryOp':
            return self.unary(v[0], v[1], span)
        if kind == 'Ref':  # `&*r` reads through r; `&mut *r` passes its place on
            p = v['place']
            if v['kind'] in ('Mut', 'TwoPhaseMut') and 'Scalar' in p['ty'] and \
                    p['kind'].get('Projection', (None, None))[1] != 'Deref':
                self.refuse('&mut of a scalar is outside the subset (the replay passes scalars by value)', span)
            code = self.place(p, span)
            return f'deref({code})' if v['kind'] == 'Shared' and read_through_mut(p) else code
        if kind == 'RawPtr':  # `record as *const T`: the only pointer form in the subset
            if self.type_of(v['place']['ty'], span)[0] != 'lref':
                self.refuse('a pointer to something other than an L1 record', span)
            return self.place(v['place'], span)
        if kind == 'Aggregate':
            return self.aggregate(v[0], [self.operand(o) for o in v[1]], span, ind)
        if kind == 'Discriminant':
            return f'discriminant({self.place(v, span)})'
        if kind == 'Repeat':  # [x; n]
            x, n = self.operand(v['operand']), self.constant(v['count'], span)
            return f'([{x}] * {n})' if 'Scalar' in operand_type(v['operand']) else f'[cp({x}) for _ in range({n})]'
        self.refuse(f'value {kind}', span)

    def binary(self, op, x, y, span):
        mode = None
        if isinstance(op, dict):
            (op, mode), = op.items()
        a, b = self.operand(x), self.operand(y)
        t = int_name(operand_type(x))
        if op in COMPARE:
            return f'({a} {COMPARE[op]} {b})'
        if op in BITS and (t is not None or is_bool(operand_type(x))):
            return f'({a} {BITS[op]} {b})'
        if rs_type(operand_type(x)) in rs_compile.FLOAT and op in FLOAT_OPS:
            return self.c.fop(a, FLOAT_OPS[op], b, rs_type(operand_type(x)))
        if t is None:
            self.refuse(f'{op} of {operand_type(x)}', span)
        if op in ARITH:
            code = f'{a} {ARITH[op]} {b}'
            return self.c.checked(code, t, self.node(span)) if mode == 'Panic' else self.c.mask(code, t)
        if op in ('Shl', 'Shr') and mode == ('Panic' if self.c.overflow_checks else 'Wrap'):  # as the build's
            return self.c.shift(a, '<<' if op == 'Shl' else '>>', b, t, self.node(span))
        if op in ('Div', 'Rem'):
            return self.c.divrem(a, '/' if op == 'Div' else '%', b, t)
        self.refuse(f'operator {op}', span)

    def unary(self, op, x, span):
        a = self.operand(x)
        t = int_name(operand_type(x))
        if isinstance(op, dict) and op.get('Cast') == 'FnDefToFnPtr':
            self.refuse('function pointers are outside the subset', span)
        if isinstance(op, dict) and 'Cast' in op:
            (ck, cv), = op['Cast'].items()
            source = operand_type(x)
            if ck == 'Unsize' and 'Length' in cv[1]:
                return a  # an array as a slice: both are lists
            if ck == 'Unsize':
                self.refuse('dyn types are outside the subset', span)  # a vtable's (`&dyn Fn(..)` from a closure)
            if ck == 'PtrExposeProvenance' and rs_type({'Scalar': {'Integer': cv}}) in ('usize', 'u32'):
                return f'{a}.addr'  # an L1 record's pointer as usize: its address
            code = self.c.cast_code(a, rs_type(source), rs_type({'Scalar': cv})) if ck == 'Scalar' else None
            if code is None:
                self.refuse(f'cast {op["Cast"]}', span)
            return code
        if op == 'Not':
            return f'bnot({a})' if t is None else self.c.mask(f'~{a}', t)
        if isinstance(op, dict) and 'Neg' in op and t is not None:
            return self.c.checked(f'-{a}', t, self.node(span)) if op['Neg'] == 'Panic' else self.c.mask(f'-{a}', t)
        if isinstance(op, dict) and 'Neg' in op and rs_type(operand_type(x)) in rs_compile.FLOAT:
            return f'(-{a})'
        self.refuse(f'unary {op}', span)

    def aggregate(self, agg, vals, span, ind):
        if 'Adt' in agg:
            ty, variant = agg['Adt'][0], agg['Adt'][1]
            if ty.get('builtin') == 'Tuple':
                return f'({"".join(v + ", " for v in vals)})' if vals else 'None'
            tid = ty['id']
            d = self.lb.types[tid]
            if is_closure(d):
                return self.closure(d, vals, span, ind)
            fq = path(d['item_meta'], self.lb.types)
            if fq == 'core::sync::atomic::Ordering':
                return 'None'  # an atomic's ordering: nothing to the replay
            if fq == 'core::option::Option':
                return f'Opt({vals[0]})' if variant == 1 else 'NONE'
            if fq == 'core::ops::range::Range':
                return f'iter(trips({vals[0]}, {vals[1]}, {self.c.site(self.node(span))}))'
            if fq == 'core::ops::range::RangeFrom':
                return f'count_from({vals[0]})'  # `lo..`
            if fq == 'core::ops::range::RangeTo':
                return f'slice(None, {vals[0]})'  # `..hi`
            item = self.type_item(tid, span)
            if variant is not None:
                v = d['kind']['Enum'][variant]
                if vals:  # a variant's value
                    values = ', '.join(f'{f["name"]!r}: {x}' for f, x in zip(v['fields'], vals))
                    return f'EnumVal({item.node.name!r}, {v["name"]!r}, {integer(v["discriminant"])}, {{{values}}})'
                return self.c.variant_value(item, v['name'], self.node(span))
            cls = self.c.struct_class(item)
            names = [f[0] if not item.node.tuple else f'_{f[0]}' for f in item.node.fields]
            tmp = f'o_{len(self.lines)}'
            self.emit(ind, f'{tmp} = object.__new__({cls})')
            for n, val in zip(names, vals):
                self.emit(ind, f'{tmp}.{n} = {val}')
            return tmp
        if 'Array' in agg:
            return f'[{", ".join(vals)}]'
        self.refuse(f'aggregate {list(agg)}', span)

    def closure(self, d, captures, span, ind):
        """A closure value: a function of the closure's arguments (a GenClosure in a function that may yield; call_value
        runs both), its body compiled here as a nested function of (T, captures, the arguments' tuple)."""
        if any(f['ty'].get('Ref', [None, {}, None])[2] == 'Mut' and 'Scalar' in f['ty']['Ref'][1]
               for f in d['kind']['Struct']):
            self.refuse('a closure that captures a scalar by &mut (the replay passes scalars by value)', span)
        body = d['src']['Closure']['info']['closure_body']['id']
        name = self.c.fresh('cl')
        fn = types.SimpleNamespace(item=types.SimpleNamespace(fq=self.lb.path[body]), name=name,
                                   effect=self.fn.effect and not self.peek)
        for line in Gen(self.lb, self.c, self.lb.fns[body], fn, self.peek).compile().split('\n'):
            self.emit(ind, line)
        code = f'lambda *a, st=[{", ".join(captures)}]: {name}(T, st, a)'
        return f'GenClosure({code})' if fn.effect else f'({code})'


class Decl:
    """A struct's or an enum's declaration, read as rs_compile reads a type Item's node."""

    def __init__(self, g, d, tid, span):
        self.name = path(d['item_meta'], g.lb.types).rsplit('::', 1)[1]
        derives = sorted(trait.rsplit('::', 1)[1] for trait, t in g.lb.derived_for if t == tid)
        self.attrs = [(f'derive({", ".join(derives)})', None, None)] if derives else []
        fields = d['kind'].get('Struct', [])
        self.tuple = any(f['is_positional'] for f in fields)
        self.fields = [(i if self.tuple else f['name'], None if names_generic(f['ty']) else g.type_of(f['ty'], span),
                        None, None) for i, f in enumerate(fields)]
        self.variants = [(v['name'], v['fields'], integer(v['discriminant']), None)
                         for v in d['kind'].get('Enum', [])]


class FnDecl:
    """A function's declaration, read as rs_compile reads a fn Item's node: its file and line, name, and own generic
    parameters (an inherent impl's come first in the LLBC and belong to its Self)."""

    def __init__(self, lb, f, impl):
        d = f['item_meta']['span']['data']
        self.path, self.line = lb.files.get(d['file_id'], '?'), d['beg']['line']
        self.name = lb.path[f['def_id']].rsplit('::', 1)[1]
        held = f['item_meta']['name']['parent']['elem']['Impl']['Ty']['params'] if impl else \
            {'types': [], 'const_generics': []}
        g = f['generics']
        closures = fn_params(lb, g)
        self.generics = [('type', t['name']) for t in g['types'][len(held['types']):] if t['index'] not in closures] + \
            [('const', c['name']) for c in g['const_generics'][len(held['const_generics']):]]


def fn_params(lb, g):
    """Generics g's type parameters bound by Fn, FnMut or FnOnce: `impl Fn` arguments, which rs_compile runs as
    closures and makes no instance for."""
    return {t['trait_']['skip_binder']['generics']['types'][0]['TypeVar']['Bound'][1] for t in g['trait_clauses']
            if t['origin'] == 'WhereClauseOnFn' and is_fn_trait(lb, t['trait_']['skip_binder']['id'])}


def is_fn_trait(lb, tid):
    """Whether trait tid is Fn, FnMut or FnOnce."""
    return path(lb.traits[tid]['item_meta'], lb.types).startswith('core::ops::function::')


def integer(lit):
    """An integer literal's value ({'Unsigned': ['U32', '69']})."""
    return int(next(iter(lit.values()))[1])


def constant_int(c):
    """A layout's number (Charon writes an int or the constant), or None for one that isn't a number (null where it
    depends on generic parameters)."""
    if isinstance(c, int):
        return c
    k = (c or {}).get('Constant', {}).get('kind', {})
    return integer(k['Integer']) if 'Integer' in k else None


def names_generic(x):
    """Whether LLBC x names a generic parameter (a const generic's Var, a TypeVar)."""
    if isinstance(x, dict):
        return 'Var' in x or 'TypeVar' in x or any(names_generic(v) for v in x.values())
    return isinstance(x, list) and any(names_generic(v) for v in x)


def read_through_mut(p):
    """A place `*r`, r a &mut to a scalar: a PlaceRef (iter_mut's, or at_mut's on a slice of scalars) or the value
    itself, read as deref reads it."""
    k = p['kind']
    if 'Projection' not in k or k['Projection'][1] != 'Deref':
        return False
    r = k['Projection'][0]['ty'].get('Ref', [None, {}, None])
    return r[2] == 'Mut' and 'Scalar' in r[1]


def is_derive(d, trait, at):
    """A trait impl d (of trait, at its path) that is a #[derive(..)]'s."""
    meta = d['item_meta']
    if {'Builtin': 'AutomaticallyDerived'} not in meta['attr_info']['attributes']:
        return False
    if not at.startswith('crate::'):
        return True
    span = meta['span']['data']
    name = 'PartialEq' if trait == 'core::marker::StructuralPartialEq' else trait.rsplit('::', 1)[1]
    return trait.startswith('core::') and not meta['span'].get('generated_from_span') and \
        span['beg']['line'] == span['end']['line'] and span['end']['col'] - span['beg']['col'] == len(name)


def is_closure(d):
    """A type declaration that is a closure's (its captures)."""
    return isinstance(d.get('src'), dict) and 'Closure' in d['src']


def locals_in(blk, skip=None):
    """Every local a block's statements name (skip: a block inside it left out)."""
    def walk(x):
        if isinstance(x, dict):
            if x is skip:
                return
            if 'Local' in x and isinstance(x['Local'], int) and len(x) == 1:
                yield x['Local']
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
    return walk(blk['statements'])


def assigned_in(blk):
    """The locals a block assigns (whole or in part) or calls write."""
    return {n for kind, v in map(kind_of, statements(blk)) if kind in ('Assign', 'Call')
            for n in locals_in({'statements': [v[0] if kind == 'Assign' else v['dest']]})}


def statements(blk):
    """A block's statements, and those of the blocks inside them (switches' branches, loops' bodies, inline asm's
    fallthrough)."""
    for st in blk['statements']:
        yield st
        kind, v = kind_of(st)
        if kind == 'Switch':
            for b in v['branches']:
                yield from statements(b)
        elif kind == 'Loop':
            yield from statements(v)
        elif kind == 'InlineAsm':
            yield from statements(v['fallthrough'])


def base_local(place):
    """The local a place is part of."""
    while 'Projection' in place['kind']:
        place = place['kind']['Projection'][0]
    return place['kind'].get('Local')


def globals_in(x):
    """The constants and statics LLBC x names."""
    if isinstance(x, dict):
        if isinstance(x.get('Global'), dict) and 'id' in x['Global']:
            yield x['Global']['id']
        for v in x.values():
            yield from globals_in(v)
    elif isinstance(x, list):
        for v in x:
            yield from globals_in(v)


def fn_values(x):
    """The functions LLBC x names as values (FnDef constants)."""
    if isinstance(x, dict):
        k = x['Const']['kind'] if 'Const' in x else {}
        if 'FnDef' in k and 'Fun' in k['FnDef']['kind']:
            yield k['FnDef']['kind']['Fun']
        for v in x.values():
            yield from fn_values(v)
    elif isinstance(x, list):
        for v in x:
            yield from fn_values(v)


def is_unit(st):
    """A statement with nothing to run: storage markers, and the `()` value of a block."""
    kind, v = kind_of(st)
    return kind in ('StorageLive', 'StorageDead', 'Nop') or \
        kind == 'Assign' and v[1].get('Use', [{}])[0].get('Const', {}).get('kind') == {'Adt': [None, []]}


def kind_of(st):
    """A statement's kind and its value (None for one without)."""
    k = st['kind']
    return next(iter(k.items())) if isinstance(k, dict) else (k, None)
