# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A parser for the Rust the firmware's checker reads (Python 3.10+, standard library only).

parse(text, path) -> a Module of items; every node carries (path, line). The grammar is the subset docs/tools.md
lists: items (fn, const, static, struct, enum, impl, use, mod, macro_rules, trait
only to be refused later), statements and expressions with Rust's precedence, patterns and types. Anything the
grammar lacks is a ParseError at its file:line, so nothing is skipped silently.
"""

import re


# The trusted layer's files: its functions are the checker's primitives, never compiled, so the subset's restrictions
# on types and clauses don't apply to them (the host model names them: rs_compile.trusted_layer).
TRUSTED_FILES = set()



def is_cfg(text):
    """An attribute (its tokens' texts) that can remove code: a cfg, or a cfg_attr that applies one."""
    words = text.split(' ')
    return words[0] == 'cfg' or words[0] == 'cfg_attr' and ('cfg' in words[1:] or 'cfg_attr' in words[1:])

class Refusal(Exception):
    """A construct outside the subset, at its file:line."""


class ParseError(Refusal):
    pass


class Node:
    """An AST node: a kind, where it is, and named fields."""
    __slots__ = ('kind', 'path', 'line', 'f')

    def __init__(self, kind, path, line, **fields):
        self.kind, self.path, self.line, self.f = kind, path, line, fields

    def __getattr__(self, name):
        try:
            return self.f[name]
        except KeyError:
            raise AttributeError(name) from None

    def at(self):
        return f'{self.path}:{self.line}'

    def __repr__(self):
        return f'{self.kind}@{self.line}({", ".join(f"{k}={v!r}" for k, v in self.f.items())})'


TOKEN = re.compile(r'''
    (?P<ws>[ \t\r]+) | (?P<nl>\n) |
    (?P<comment>//[^\n]*) | (?P<block>/\*) |
    (?P<float>\d[\d_]*\.\d[\d_]*(?:[eE][+-]?\d+)?(?:f32|f64)?|\d[\d_]*[eE][+-]?\d+(?:f32|f64)?|\d[\d_]*(?:f32|f64)) |
    (?P<int>0x[0-9A-Fa-f_]+(?:[ui](?:8|16|32|64|size))?|0b[01_]+(?:[ui](?:8|16|32|64|size))?|\d[\d_]*(?:[ui](?:8|16|32|64|size))?) |
    (?P<str>b?"(?:[^"\\]|\\.)*") |
    (?P<char>'(?:[^'\\]|\\.)') |
    (?P<life>'[A-Za-z_]\w*) |
    (?P<ident>r\#[A-Za-z_]\w*|[A-Za-z_]\w*) |
    (?P<punct>::|->|=>|==|!=|<=|>=|&&|\|\||\.\.=|\.\.\.|\.\.|<<=|>>=|\+=|-=|\*=|/=|%=|\^=|&=|\|=|<<|>>|[-+*/%^!&|=<>@.,;:\#$?~(){}\[\]])
''', re.X)

KEYWORDS = {'as', 'break', 'const', 'continue', 'crate', 'else', 'enum', 'extern', 'false', 'fn', 'for', 'if',
            'impl', 'in', 'let', 'loop', 'match', 'mod', 'move', 'mut', 'pub', 'ref', 'return', 'self', 'Self',
            'static', 'struct', 'super', 'trait', 'true', 'type', 'unsafe', 'use', 'where', 'while', 'dyn'}


def tokenize(text, path):
    toks = []
    i, line = 0, 1
    while i < len(text):
        m = TOKEN.match(text, i)
        if not m:
            raise ParseError(f'{path}:{line}: unexpected character {text[i]!r}')
        kind = m.lastgroup
        value = m.group()
        if kind == 'nl':
            line += 1
        elif kind == 'block':
            depth, j = 1, m.end()
            while depth:
                k = min((x for x in (text.find('/*', j), text.find('*/', j)) if x >= 0), default=-1)
                if k < 0:
                    raise ParseError(f'{path}:{line}: unterminated comment')
                depth += 1 if text.startswith('/*', k) else -1
                j = k + 2
            line += text.count('\n', m.start(), j)
            i = j
            continue
        elif kind not in ('ws', 'comment'):
            if kind == 'ident' and value in KEYWORDS:
                kind = 'kw'
            toks.append((kind, value, line))
        i = m.end()
    toks.append(('eof', '', line))
    return toks


def int_value(text):
    t = text.replace('_', '')
    suffix = None
    m = re.match(r'(0x[0-9A-Fa-f]+|0b[01]+|\d+)([ui](?:8|16|32|64|size))?$', t)
    if m[2]:
        suffix = m[2]
    return int(m[1], 0), suffix


# Binary operators: precedence (higher binds tighter) and whether comparison (non-associative).
BINARY = {
    '||': 3, '&&': 4,
    '==': 5, '!=': 5, '<': 5, '>': 5, '<=': 5, '>=': 5,
    '|': 6, '^': 7, '&': 8, '<<': 9, '>>': 9, '+': 10, '-': 10, '*': 11, '/': 11, '%': 11,
}
AS_PREC = 12
ASSIGN = {'=', '+=', '-=', '*=', '/=', '%=', '^=', '&=', '|=', '<<=', '>>='}


class Parser:
    def __init__(self, text, path):
        self.path = path
        self.toks = tokenize(text, path)
        self.i = 0
        self.no_struct = 0  # inside an if/while/match head: `x {` is a block, not a struct literal

    # Tokens.
    def peek(self, k=0):
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def line(self):
        return self.peek()[2]

    def error(self, message):
        tok = self.peek()
        raise ParseError(f'{self.path}:{tok[2]}: {message} (at {tok[1]!r})')

    def is_(self, value, k=0):
        t = self.peek(k)
        return t[1] == value and t[0] in ('punct', 'kw', 'ident')

    def accept(self, value):
        if self.is_(value):
            self.i += 1
            return True
        return False

    def expect(self, value):
        if not self.accept(value):
            self.error(f'expected {value!r}')

    def ident(self):
        t = self.peek()
        if t[0] == 'ident' or t[1] in ('self', 'Self', 'crate', 'super'):
            self.i += 1
            return t[1]
        self.error('expected an identifier')

    def node(self, kind, line=None, **f):
        return Node(kind, self.path, self.line() if line is None else line, **f)

    # Attributes: kept as raw token text.
    def attributes(self):
        attrs = []
        while self.is_('#'):
            line = self.line()
            self.i += 1
            inner = self.accept('!')
            self.expect('[')
            start = self.i
            depth = 1
            while depth:
                v = self.peek()[1]
                if self.peek()[0] == 'eof':
                    self.error('unterminated attribute')
                depth += (v in '([{') - (v in ')]}') if self.peek()[0] == 'punct' else 0
                self.i += 1
            text = ' '.join(t[1] for t in self.toks[start:self.i - 1])
            if inner and is_cfg(text):
                self.error('an inner #![cfg] is outside the subset')
            attrs.append((text, inner, line))
        return attrs

    def no_cfg(self, attrs, what):
        """Attributes the compiler doesn't evaluate: a cfg among them would be ignored, so it is refused."""
        if any(is_cfg(text) for text, _, _ in attrs):
            self.error(f'a #[cfg] on {what} is outside the subset')

    # Items.
    def module(self):
        items = []
        inner_attrs = []
        while self.peek()[0] != 'eof':
            attrs = self.attributes()
            if self.peek()[0] == 'eof':
                inner_attrs += attrs
                break
            inner_attrs += [a for a in attrs if a[1]]
            items.append(self.item([a for a in attrs if not a[1]]))
        return Node('module', self.path, 1, items=items, attrs=inner_attrs)

    def item(self, attrs):
        line = self.line()
        pub = False
        if self.accept('pub'):
            pub = True
            if self.is_('('):
                self.skip_group()
        if self.is_('use'):
            self.i += 1
            tree = self.use_tree()
            self.expect(';')
            return Node('use', self.path, line, tree=tree, attrs=attrs)
        if self.is_('mod'):
            self.i += 1
            name = self.ident()
            if self.accept(';'):
                return Node('mod', self.path, line, name=name, attrs=attrs, pub=pub, items=None)
            self.expect('{')
            items = []
            while not self.accept('}'):
                iattrs = self.attributes()
                items.append(self.item([a for a in iattrs if not a[1]]))
            return Node('mod', self.path, line, name=name, attrs=attrs, pub=pub, items=items)
        if self.is_('const') and (self.peek(1)[0] == 'ident' or self.is_('_', 1)) and not self.is_('fn', 1):
            self.i += 1
            name = self.peek()[1]
            self.i += 1
            self.expect(':')
            ty = self.type_()
            self.expect('=')
            value = self.expr()
            self.expect(';')
            return Node('const', self.path, line, name=name, ty=ty, value=value, attrs=attrs, pub=pub)
        if self.is_('static'):
            self.i += 1
            mut = self.accept('mut')
            name = self.ident()
            self.expect(':')
            ty = self.type_()
            self.expect('=')
            value = self.expr()
            self.expect(';')
            return Node('static', self.path, line, name=name, ty=ty, value=value, attrs=attrs, pub=pub, mut=mut)
        if self.is_('struct'):
            return self.struct(line, attrs, pub)
        if self.is_('enum'):
            return self.enum(line, attrs, pub)
        if self.is_('impl'):
            return self.impl(line, attrs)
        if self.is_('trait'):
            return self.trait(line, attrs, pub)
        if self.is_('type'):
            self.i += 1
            name = self.ident()
            self.expect('=')
            ty = self.type_()
            self.expect(';')
            return Node('type_alias', self.path, line, name=name, ty=ty, attrs=attrs)
        if self.peek()[1] in ('core', 'global_asm') and self.global_asm_item():
            return Node('global_asm', self.path, line, attrs=attrs)
        if self.is_('macro_rules'):
            self.i += 1
            self.expect('!')
            name = self.ident()
            body = self.token_tree()
            return Node('macro_rules', self.path, line, name=name, body=body, attrs=attrs)
        if self.is_('extern') and self.is_('crate', 1):
            # `extern crate alloc;`: a library crate brought in by name; a path into it is outside the subset
            self.i += 2
            name = self.ident()
            self.expect(';')
            return Node('extern_crate', self.path, line, name=name, attrs=attrs)
        if self.path in TRUSTED_FILES and self.is_('unsafe') and self.is_('extern', 1) and not self.extern_fn():
            self.i += 2
            if self.peek()[0] == 'str':
                self.i += 1
            self.token_tree()  # hw.rs's declaration of the symbol an unwaited tensix::Queued would reference
            return Node('extern_block', self.path, line, attrs=attrs)
        qualifiers = []
        while self.peek()[1] in ('const', 'unsafe', 'extern') and not self.is_('{', 1):
            q = self.peek()[1]
            self.i += 1
            if q == 'extern' and self.peek()[0] == 'str':
                self.i += 1
            qualifiers.append(q)
        if self.is_('fn'):
            return self.fn(line, attrs, pub, qualifiers)
        if not qualifiers and self.peek()[0] == 'ident' and self.is_('!', 1) and self.peek(2)[1] in '([{':
            # an item macro (`record! { .. }`): its tokens, for the host model's expander (rs_compile.MACRO_EXPANDERS)
            name = self.ident()
            self.i += 1
            tokens = self.token_tree()
            self.accept(';')
            return Node('item_macro', self.path, line, name=name, tokens=tokens, attrs=attrs)
        self.error('an item outside the subset')

    def global_asm_item(self):
        """`[core::arch::]global_asm!(...);` at item level: boot code that runs before the entry function, outside
        the replay (opaque, like the trusted layer). String templates and `const` operands (values for the linker,
        such as layout.rs's image limits); a `sym` operand, naming code, is refused. True when one was consumed."""
        j = self.i
        names = []
        while self.toks[j][0] == 'ident' or self.toks[j][1] in ('core', 'arch'):
            names.append(self.toks[j][1])
            if self.toks[j + 1][1] == '::':
                j += 2
                continue
            j += 1
            break
        if names not in (['global_asm'], ['core', 'arch', 'global_asm']) or self.toks[j][1] != '!':
            return False
        self.i = j + 1
        start = self.i
        self.skip_group()
        body = self.toks[start + 1:self.i - 1]
        if any(t[1] == 'sym' for t in body):
            self.i = start
            self.error('global_asm! with a sym operand is outside the subset (string templates and const operands)')
        self.accept(';')
        return True

    def skip_group(self):
        open_ = self.peek()[1]
        close = {'(': ')', '[': ']', '{': '}'}[open_]
        depth = 0
        while True:
            v = self.peek()
            if v[0] == 'eof':
                self.error('unterminated group')
            if v[0] == 'punct' and v[1] in '([{':
                depth += 1
            elif v[0] == 'punct' and v[1] in ')]}':
                depth -= 1
            self.i += 1
            if not depth:
                return

    def token_tree(self):
        start = self.i
        self.skip_group()
        return self.toks[start:self.i]

    def use_tree(self):
        path = []
        while True:
            if self.is_('{'):
                self.i += 1
                subs = []
                while not self.accept('}'):
                    subs.append(self.use_tree())
                    if not self.accept(','):
                        self.expect('}')
                        break
                return ('group', path, subs)
            if self.accept('*'):
                return ('glob', path)
            path.append(self.ident())
            if self.accept('::'):
                continue
            alias = self.ident() if self.accept('as') else None
            return ('path', path, alias)

    def generics(self):
        params = []
        if not self.accept('<'):
            return params
        while not self.accept('>'):
            if self.peek()[0] == 'life':
                self.i += 1
                params.append(('lifetime', None))
            elif self.accept('const'):
                name = self.ident()
                self.expect(':')
                params.append(('const', name, self.type_()))
            else:
                name = self.ident()
                bounds = None
                if self.accept(':'):
                    bounds = self.bounds()
                params.append(('type', name, bounds))
            if not self.accept(','):
                self.expect('>')
                break
        return params

    def bounds(self):
        out = [self.type_()]
        while self.accept('+'):
            out.append(self.type_())
        return out

    def where_clause(self):
        if self.is_('where') and self.path not in TRUSTED_FILES:
            self.error('where clauses are outside the subset')
        if self.accept('where'):
            while not self.is_('{') and not self.is_(';'):
                self.type_()
                self.expect(':')
                self.bounds()
                if not self.accept(','):
                    break

    def struct(self, line, attrs, pub):
        self.i += 1
        name = self.ident()
        generics = self.generics()
        fields = []
        if self.accept(';'):
            return Node('struct', self.path, line, name=name, fields=fields, attrs=attrs, generics=generics,
                        tuple=False, pub=pub)
        if self.accept('('):
            while not self.accept(')'):
                self.accept('pub')
                fields.append((str(len(fields)), self.type_(), self.line(), []))
                if not self.accept(','):
                    self.expect(')')
                    break
            self.where_clause()
            self.expect(';')
            return Node('struct', self.path, line, name=name, fields=fields, attrs=attrs, generics=generics,
                        tuple=True, pub=pub)
        self.where_clause()
        self.expect('{')
        while not self.accept('}'):
            fattrs = self.attributes()
            self.no_cfg(fattrs, 'a field')
            if self.accept('pub'):
                if self.is_('('):
                    self.skip_group()
            fline = self.line()
            fname = self.ident()
            self.expect(':')
            fields.append((fname, self.type_(), fline, fattrs))
            if not self.accept(','):
                self.expect('}')
                break
        return Node('struct', self.path, line, name=name, fields=fields, attrs=attrs, generics=generics,
                    tuple=False, pub=pub)

    def enum(self, line, attrs, pub):
        self.i += 1
        name = self.ident()
        generics = self.generics()
        self.expect('{')
        variants = []
        while not self.accept('}'):
            self.no_cfg(self.attributes(), 'a variant')
            vline = self.line()
            vname = self.ident()
            fields = None
            value = None
            if self.is_('{'):
                self.i += 1
                fields = []
                while not self.accept('}'):
                    fname = self.ident()
                    self.expect(':')
                    fields.append((fname, self.type_()))
                    if not self.accept(','):
                        self.expect('}')
                        break
            elif self.is_('('):
                self.error('tuple variants are outside the subset')
            if self.accept('='):
                value = self.expr()
            variants.append((vname, fields, value, vline))
            if not self.accept(','):
                self.expect('}')
                break
        return Node('enum', self.path, line, name=name, variants=variants, attrs=attrs, generics=generics, pub=pub)

    def impl(self, line, attrs):
        self.i += 1
        generics = self.generics()
        ty = self.type_()
        trait = None
        if self.accept('for'):
            trait, ty = ty, self.type_()
        self.where_clause()
        self.expect('{')
        items = []
        while not self.accept('}'):
            iattrs = self.attributes()
            items.append(self.item(iattrs))
        return Node('impl', self.path, line, ty=ty, trait=trait, items=items, attrs=attrs, generics=generics)

    def trait(self, line, attrs, pub):
        self.i += 1
        name = self.ident()
        self.generics()
        if self.path in TRUSTED_FILES:
            self.token_tree()  # the trusted layer's traits are types to the replay; its methods are primitives
            return Node('trait', self.path, line, name=name, items=[], attrs=attrs, pub=pub)
        self.expect('{')
        items = []
        while not self.accept('}'):
            iattrs = self.attributes()
            items.append(self.item(iattrs))
        return Node('trait', self.path, line, name=name, items=items, attrs=attrs, pub=pub)

    def fn(self, line, attrs, pub, qualifiers):
        self.expect('fn')
        name = self.ident()
        generics = self.generics()
        self.expect('(')
        params = []
        receiver = None
        while not self.accept(')'):
            self.no_cfg(self.attributes(), 'a parameter')
            pline = self.line()
            if self.is_('self') or (self.is_('&') and (self.is_('self', 1) or self.is_('mut', 1) and self.is_('self', 2)
                                                     or self.peek(1)[0] == 'life')):
                ref = self.accept('&')
                if self.peek()[0] == 'life':
                    self.i += 1
                mut = self.accept('mut')
                self.expect('self')
                receiver = ('ref_mut' if mut else 'ref') if ref else ('mut_value' if mut else 'value')
                if self.accept(':'):
                    self.type_()
            else:
                pat = self.pattern()
                self.expect(':')
                params.append((pat, self.type_(), pline))
            if not self.accept(','):
                self.expect(')')
                break
        ret = None
        if self.accept('->'):
            ret = self.type_()
        self.where_clause()
        body = None
        if not self.accept(';'):
            body = self.block()
        return Node('fn', self.path, line, name=name, generics=generics, params=params, receiver=receiver, ret=ret,
                    body=body, attrs=attrs, pub=pub, qualifiers=qualifiers)

    # Types: ('path', [segments], [generic args]) | ('ref', mut, T) | ('array', T, expr) | ('slice', T) |
    # ('tuple', [T]) | ('never',) | ('ptr', mut, T) | ('infer',) | ('fnptr', ...) | ('impl', ...) | ('dyn', ...)
    def type_(self):
        line = self.line()
        if self.accept('&'):
            if self.peek()[0] == 'life':
                self.i += 1
            mut = self.accept('mut')
            return ('ref', mut, self.type_())
        if self.accept('&&'):
            mut = self.accept('mut')
            return ('ref', False, ('ref', mut, self.type_()))
        if self.accept('*'):
            mut = self.accept('mut')
            if not mut:
                self.expect('const')
            return ('ptr', mut, self.type_())
        if self.accept('['):
            elem = self.type_()
            if self.accept(';'):
                n = self.expr()
                self.expect(']')
                return ('array', elem, n)
            self.expect(']')
            return ('slice', elem)
        if self.accept('('):
            elems = []
            while not self.accept(')'):
                elems.append(self.type_())
                if not self.accept(','):
                    self.expect(')')
                    break
            return ('tuple', elems)
        if self.accept('!'):
            return ('never',)
        if self.accept('_'):
            return ('infer',)
        if self.is_('impl') or self.is_('dyn'):
            kind = self.peek()[1]
            self.i += 1
            bounds = self.bounds()
            if self.path not in TRUSTED_FILES and not (kind == 'impl' and len(bounds) == 1 and
                                                       bounds[0][0] == 'fnsugar'):
                self.error(f'{kind} Trait types are outside the subset (but `impl Fn(..)`, a closure parameter)')
            return (kind, bounds)
        if self.is_('fn') and self.path in TRUSTED_FILES:
            self.i += 1  # a trusted layer's function pointer: an opaque type to the replay (`fn(..) -> T`)
            self.skip_group()
            if self.accept('->'):
                self.type_()
            return ('fnptr',)
        if self.is_('fn') or self.is_('extern') or self.is_('unsafe'):
            self.error('function pointer types are outside the subset')
        segments, args = [], []
        while True:
            segments.append(self.ident())
            if segments[-1] in ('Fn', 'FnMut', 'FnOnce') and self.is_('('):
                self.i += 1
                params = []
                while not self.accept(')'):
                    params.append(self.type_())
                    if not self.accept(','):
                        self.expect(')')
                        break
                ret = self.type_() if self.accept('->') else ('tuple', [])
                return ('fnsugar', segments[-1], params, ret)
            if self.is_('<') or self.is_('::') and self.is_('<', 1):
                self.accept('::')
                args = self.generic_args()
            if self.is_('::') and not self.is_('<', 1):
                self.i += 1
                continue
            break
        return ('path', segments, args, line)

    def generic_args(self):
        self.expect('<')
        args = []
        while not self.accept('>'):
            if self.is_('>>'):
                # Split '>>' into two '>' (nested generics).
                kind, _, line = self.peek()
                self.toks[self.i] = ('punct', '>', line)
                self.toks.insert(self.i + 1, ('punct', '>', line))
                continue
            if self.peek()[0] == 'life':
                self.i += 1
            elif self.peek()[0] in ('int',) or self.is_('{') or self.is_('true') or self.is_('false'):
                args.append(('const', self.primary()))
            else:
                args.append(self.type_())
            if not self.accept(','):
                if self.is_('>>'):
                    kind, _, line = self.peek()
                    self.toks[self.i] = ('punct', '>', line)
                    self.toks.insert(self.i + 1, ('punct', '>', line))
                self.expect('>')
                break
        return args

    # Patterns.
    def pattern(self):
        first = self.pattern1()
        if self.is_('|') and not self.no_pattern_or:
            alts = [first]
            while self.accept('|'):
                alts.append(self.pattern1())
            return self.node('p_or', first.line, alts=alts)
        return first

    no_pattern_or = False

    def pattern1(self):
        line = self.line()
        if self.accept('_'):
            return self.node('p_wild', line)
        if self.accept('&'):
            mut = self.accept('mut')
            return self.node('p_ref', line, mut=mut, pat=self.pattern1())
        if self.accept('('):
            elems = []
            while not self.accept(')'):
                elems.append(self.pattern())
                if not self.accept(','):
                    self.expect(')')
                    break
            return self.node('p_tuple', line, elems=elems)
        if self.accept('['):
            elems = []
            while not self.accept(']'):
                elems.append(self.pattern())
                if not self.accept(','):
                    self.expect(']')
                    break
            return self.node('p_slice', line, elems=elems)
        t = self.peek()
        if t[0] in ('int', 'float', 'char', 'str') or t[1] in ('true', 'false') or t[1] == '-':
            lo = self.pattern_literal()
            if self.accept('..='):
                return self.node('p_range', line, lo=lo, hi=self.pattern_literal(), exclusive=False)
            if self.accept('..'):
                return self.node('p_range', line, lo=lo, hi=self.pattern_literal(), exclusive=True)
            return self.node('p_lit', line, value=lo)
        if self.accept('ref'):
            mut = self.accept('mut')
            return self.node('p_bind', line, name=self.ident(), mut=mut, ref=True)
        if self.accept('mut'):
            return self.node('p_bind', line, name=self.ident(), mut=True, ref=False)
        segments = [self.ident()]
        while self.accept('::'):
            segments.append(self.ident())
        if self.is_('('):
            self.i += 1
            elems = []
            while not self.accept(')'):
                elems.append(self.pattern())
                if not self.accept(','):
                    self.expect(')')
                    break
            return self.node('p_tuple_struct', line, segs=segments, elems=elems)
        if self.is_('{'):
            self.i += 1
            fields = []
            rest = False
            while not self.accept('}'):
                if self.accept('..'):
                    rest = True
                    self.expect('}')
                    break
                fname = self.ident()
                fpat = self.pattern() if self.accept(':') else self.node('p_bind', name=fname, mut=False, ref=False)
                fields.append((fname, fpat))
                if not self.accept(','):
                    self.expect('}')
                    break
            return self.node('p_struct', line, segs=segments, fields=fields, rest=rest)
        if len(segments) == 1 and (segments[0][:1].islower() or segments[0][0] == '_'):
            if self.accept('@'):
                self.error('@ patterns are outside the subset')
            return self.node('p_bind', line, name=segments[0], mut=False, ref=False)
        return self.node('p_path', line, segs=segments)

    def pattern_literal(self):
        neg = self.accept('-')
        e = self.primary()
        if e.kind != 'lit':
            self.error('a literal pattern')
        if neg:
            return self.node('unary', e.line, op='-', expr=e)
        return e

    # Statements and blocks.
    def block(self):
        line = self.line()
        self.expect('{')
        saved, self.no_struct = self.no_struct, 0
        stmts = []
        tail = tail_attrs = None
        while not self.accept('}'):
            attrs = self.attributes()
            sline = self.line()
            if self.accept(';'):
                continue
            if self.is_('let'):
                self.i += 1
                pat = self.pattern()
                ty = self.type_() if self.accept(':') else None
                init = self.expr() if self.accept('=') else None
                if self.is_('else'):
                    self.error('let-else is outside the subset')
                self.expect(';')
                stmts.append(Node('let', self.path, sline, pat=pat, ty=ty, init=init, attrs=attrs))
                continue
            if self.path in TRUSTED_FILES and self.is_('unsafe') and self.is_('extern', 1) and not self.extern_fn():
                self.i += 2  # a trusted function's declaration of an outside symbol: nothing the replay runs
                if self.peek()[0] == 'str':
                    self.i += 1
                self.token_tree()
                continue
            if self.is_item_start():
                stmts.append(Node('item', self.path, sline, item=self.item(attrs), attrs=attrs))
                continue
            if self.peek()[1] in ('if', 'match', 'while', 'loop', 'for', 'unsafe', '{') and self.peek()[0] in ('kw', 'ident', 'punct') \
                    and not (self.is_('const') and self.is_('{', 1)):
                e = self.primary()
                if self.is_('.') or self.is_('?'):
                    e = self.postfix(e)
                if self.accept(';') or not self.is_('}'):
                    stmts.append(Node('expr_stmt', self.path, sline, expr=e, attrs=attrs))
                else:
                    tail, tail_attrs = e, attrs
                continue
            e = self.expr_stmt()
            if self.accept(';'):
                stmts.append(Node('expr_stmt', self.path, sline, expr=e, attrs=attrs))
            elif self.is_('}'):
                tail, tail_attrs = e, attrs
            elif e.kind in ('if', 'if_let', 'match', 'while', 'loop', 'for', 'block', 'unsafe', 'const_block') or \
                    e.kind == 'macro' and e.delim == '{':
                stmts.append(Node('expr_stmt', self.path, sline, expr=e, attrs=attrs))
            else:
                self.error('expected ; or }')
        self.no_struct = saved
        return Node('block', self.path, line, stmts=stmts, tail=tail, tail_attrs=tail_attrs or [])

    def extern_fn(self):
        """`unsafe extern "C" fn`: a function with the C ABI (an item), not an extern block."""
        return self.is_('fn', 2) or self.peek(2)[0] == 'str' and self.is_('fn', 3)

    def is_item_start(self):
        v = self.peek()[1]
        if v in ('fn', 'struct', 'enum', 'impl', 'use', 'static', 'trait', 'mod'):
            return True
        if v == 'const' and (self.peek(1)[0] == 'ident' or self.is_('_', 1) or self.is_('fn', 1)):
            return True
        if v == 'pub':
            return True
        if v == 'macro_rules':
            return True
        return False

    def expr_stmt(self):
        return self.expr()

    # Expressions.
    def expr(self):
        return self.assignment()

    def assignment(self):
        line = self.line()
        lhs = self.range_expr()
        v = self.peek()
        if v[0] == 'punct' and v[1] in ASSIGN:
            self.i += 1
            rhs = self.assignment()
            return Node('assign', self.path, line, op=v[1], target=lhs, value=rhs)
        return lhs

    def range_expr(self):
        line = self.line()
        if self.is_('..') or self.is_('..='):
            inclusive = self.peek()[1] == '..='
            self.i += 1
            hi = None if self.range_end() else self.binary(0)
            return Node('range', self.path, line, lo=None, hi=hi, inclusive=inclusive)
        lo = self.binary(0)
        if self.is_('..') or self.is_('..='):
            inclusive = self.peek()[1] == '..='
            self.i += 1
            hi = None if self.range_end() else self.binary(0)
            return Node('range', self.path, line, lo=lo, hi=hi, inclusive=inclusive)
        return lo

    def range_end(self):
        v = self.peek()[1]
        return v in (')', ']', '}', ',', ';') or (v == '{' and self.no_struct)

    def binary(self, min_prec):
        lhs = self.unary()
        while True:
            t = self.peek()
            if t[0] == 'kw' and t[1] == 'as':
                if AS_PREC < min_prec:
                    break
                self.i += 1
                lhs = Node('cast', self.path, t[2], expr=lhs, ty=self.type_())
                continue
            if t[0] != 'punct' or t[1] not in BINARY:
                break
            prec = BINARY[t[1]]
            if prec < min_prec:
                break
            self.i += 1
            rhs = self.binary(prec + 1)
            lhs = Node('binary', self.path, t[2], op=t[1], lhs=lhs, rhs=rhs)
        return lhs

    def unary(self):
        line = self.line()
        for op in ('-', '!', '*'):
            if self.accept(op):
                return Node('unary', self.path, line, op=op, expr=self.unary())
        if self.accept('&&'):
            mut = self.accept('mut')
            inner = Node('ref', self.path, line, mut=mut, expr=self.unary())
            return Node('ref', self.path, line, mut=False, expr=inner)
        if self.accept('&'):
            mut = self.accept('mut')
            return Node('ref', self.path, line, mut=mut, expr=self.unary())
        return self.postfix(self.primary())

    def postfix(self, e):
        while True:
            line = self.line()
            if self.accept('?'):
                self.error('? is outside the subset')
            if self.is_('('):
                e = Node('call', self.path, line, func=e, args=self.args('(', ')'))
                continue
            if self.is_('['):
                self.i += 1
                index = self.expr()
                self.expect(']')
                e = Node('index', self.path, line, expr=e, index=index)
                continue
            if self.accept('.'):
                t = self.peek()
                if t[0] == 'int':
                    self.i += 1
                    e = Node('tuple_field', self.path, line, expr=e, index=int(t[1]))
                    continue
                if t[0] == 'float':  # x.0.1
                    self.i += 1
                    a, b = t[1].split('.')
                    e = Node('tuple_field', self.path, line, expr=e, index=int(a))
                    e = Node('tuple_field', self.path, line, expr=e, index=int(b))
                    continue
                name = self.ident()
                targs = None
                if self.is_('::'):
                    self.i += 1
                    targs = self.generic_args()
                if self.is_('('):
                    e = Node('method', self.path, line, recv=e, name=name, args=self.args('(', ')'), targs=targs)
                else:
                    e = Node('field', self.path, line, expr=e, name=name)
                continue
            return e

    def args(self, open_, close):
        self.expect(open_)
        saved, self.no_struct = self.no_struct, 0
        out = []
        while not self.accept(close):
            out.append(self.expr())
            if not self.accept(','):
                self.expect(close)
                break
        self.no_struct = saved
        return out

    def cond(self):
        saved, self.no_struct = self.no_struct, 1
        if self.accept('let'):
            pat = self.pattern()
            self.expect('=')
            e = self.binary(5)  # let chains: `if let P = e && c`
            result = ('let', pat, e)
        else:
            result = ('expr', self.binary(0) if False else self.cond_expr())
        conds = [result]
        while self.accept('&&'):
            if self.accept('let'):
                pat = self.pattern()
                self.expect('=')
                conds.append(('let', pat, self.binary(5)))
            else:
                conds.append(('expr', self.binary(5)))
        self.no_struct = saved
        return conds

    def cond_expr(self):
        # An expression up to a top-level `&&` that is followed by `let` (a let chain); plain && stays inside.
        lhs = self.binary(4) if True else None
        while self.is_('&&') and not self.is_('let', 1):
            self.i += 1
            rhs = self.binary(5)
            lhs = Node('binary', self.path, lhs.line, op='&&', lhs=lhs, rhs=rhs)
        if self.is_('||'):
            self.i += 1
            rhs = self.binary(3)
            lhs = Node('binary', self.path, lhs.line, op='||', lhs=lhs, rhs=rhs)
        return lhs

    def primary(self):
        t = self.peek()
        line = t[2]
        kind, value = t[0], t[1]
        if kind == 'int':
            self.i += 1
            v, suffix = int_value(value)
            return Node('lit', self.path, line, value=v, ty=suffix, lit='int')
        if kind == 'float':
            self.i += 1
            m = re.match(r'([\d_.eE+-]+?)(f32|f64)?$', value)
            return Node('lit', self.path, line, value=float(m[1].replace('_', '')), ty=m[2] or 'float', lit='float')
        if kind == 'str':
            self.i += 1
            return Node('lit', self.path, line, value=value, ty='str', lit='str')
        if kind == 'char':
            self.i += 1
            return Node('lit', self.path, line, value=value, ty='char', lit='char')
        if value in ('true', 'false') and kind == 'kw':
            self.i += 1
            return Node('lit', self.path, line, value=value == 'true', ty='bool', lit='bool')
        if self.accept('('):
            saved, self.no_struct = self.no_struct, 0
            if self.accept(')'):
                self.no_struct = saved
                return Node('tuple', self.path, line, elems=[])
            first = self.expr()
            if self.accept(')'):
                self.no_struct = saved
                return Node('paren', self.path, line, expr=first)
            elems = [first]
            while self.accept(','):
                if self.is_(')'):
                    break
                elems.append(self.expr())
            self.expect(')')
            self.no_struct = saved
            return Node('tuple', self.path, line, elems=elems)
        if self.accept('['):
            saved, self.no_struct = self.no_struct, 0
            if self.accept(']'):
                self.no_struct = saved
                return Node('array', self.path, line, elems=[])
            first = self.expr()
            if self.accept(';'):
                n = self.expr()
                self.expect(']')
                self.no_struct = saved
                return Node('array_repeat', self.path, line, value=first, count=n)
            elems = [first]
            while self.accept(','):
                if self.is_(']'):
                    break
                elems.append(self.expr())
            self.expect(']')
            self.no_struct = saved
            return Node('array', self.path, line, elems=elems)
        if self.is_('{'):
            return Node('block', self.path, line, **self.block().f) if False else self.block()
        if self.accept('unsafe'):
            return Node('unsafe', self.path, line, body=self.block())
        if self.is_('const') and self.is_('{', 1):
            self.i += 1
            return Node('const_block', self.path, line, body=self.block())
        if self.accept('if'):
            return self.if_rest(line)
        if self.accept('match'):
            saved, self.no_struct = self.no_struct, 1
            scrutinee = self.expr()
            self.no_struct = saved
            self.expect('{')
            arms = []
            while not self.accept('}'):
                aline = self.line()
                pat = self.pattern()
                guard = None
                if self.accept('if'):
                    saved, self.no_struct = self.no_struct, 0
                    guard = self.expr()
                    self.no_struct = saved
                self.expect('=>')
                if self.peek()[1] in ('if', 'match', 'while', 'loop', 'for', 'unsafe', '{') and \
                        self.peek()[0] in ('kw', 'ident', 'punct'):
                    # A block-like arm body ends the arm (`0 => { a }` then `-1 => ...` is the next arm).
                    body = self.primary()
                    block_like = True
                    if self.is_('.') or self.is_('?'):
                        body = self.postfix(body)
                        block_like = False
                else:
                    body = self.expr()
                    block_like = False
                arms.append((pat, guard, body, aline))
                if not self.accept(','):
                    if not block_like and not self.is_('}'):
                        self.expect(',')
            return Node('match', self.path, line, expr=scrutinee, arms=arms)
        if self.accept('while'):
            cond = self.cond()
            body = self.block()
            return Node('while', self.path, line, cond=cond, body=body)
        if self.accept('loop'):
            return Node('loop', self.path, line, body=self.block())
        if self.accept('for'):
            pat = self.pattern()
            self.expect('in')
            saved, self.no_struct = self.no_struct, 1
            it = self.expr()
            self.no_struct = saved
            return Node('for', self.path, line, pat=pat, iter=it, body=self.block())
        if self.accept('return'):
            value = None if self.range_end() or self.is_(';') else self.expr()
            return Node('return', self.path, line, value=value)
        if self.accept('break'):
            if self.peek()[0] == 'life':
                self.error('labeled break is outside the subset')
            value = None if self.range_end() or self.is_(';') else self.expr()
            return Node('break', self.path, line, value=value)
        if self.accept('continue'):
            return Node('continue', self.path, line)
        if self.is_('move') or self.is_('|') or self.is_('||'):
            return self.closure(line)
        if kind == 'life':
            self.error('labels are outside the subset')
        if kind in ('ident',) or value in ('self', 'Self', 'crate', 'super'):
            return self.path_expr(line)
        if self.is_('<'):
            self.error('qualified paths are outside the subset')
        self.error('an expression outside the subset')

    def if_rest(self, line):
        cond = self.cond()
        then = self.block()
        other = None
        if self.accept('else'):
            eline = self.line()
            if self.accept('if'):
                other = self.if_rest(eline)
            else:
                other = self.block()
        return Node('if', self.path, line, cond=cond, then=then, other=other)

    def closure(self, line):
        self.accept('move')
        params = []
        if not self.accept('||'):
            self.expect('|')
            saved, self.no_pattern_or = self.no_pattern_or, True
            while not self.accept('|'):
                pat = self.pattern()
                ty = self.type_() if self.accept(':') else None
                params.append((pat, ty))
                if not self.accept(','):
                    self.expect('|')
                    break
            self.no_pattern_or = saved
        ret = None
        if self.accept('->'):
            ret = self.type_()
            body = self.block()
        else:
            body = self.expr()
        return Node('closure', self.path, line, params=params, body=body, ret=ret)

    def path_expr(self, line):
        segments = [self.ident()]
        targs = []
        while True:
            if self.is_('::') and self.is_('<', 1):
                self.i += 1
                targs = self.generic_args()
                continue
            if self.is_('::'):
                self.i += 1
                segments.append(self.ident())
                continue
            break
        if self.is_('!') and not self.is_('=', 1):
            self.i += 1
            delim = self.peek()[1]
            tree = self.token_tree()
            return Node('macro', self.path, line, segs=segments, tokens=tree, delim=delim)
        if self.is_('{') and not self.no_struct and (segments[-1][:1].isupper() or segments[-1] == 'Self'):
            return self.struct_lit(line, segments, targs)
        return Node('path', self.path, line, segments=segments, targs=targs)

    def struct_lit(self, line, segments, targs):
        self.expect('{')
        saved, self.no_struct = self.no_struct, 0
        fields, base = [], None
        while not self.accept('}'):
            if self.accept('..'):
                base = self.expr()
                self.expect('}')
                break
            fline = self.line()
            name = self.ident()
            value = self.expr() if self.accept(':') else Node('path', self.path, fline, segments=[name], targs=[])
            fields.append((name, value))
            if not self.accept(','):
                self.expect('}')
                break
        self.no_struct = saved
        return Node('struct_lit', self.path, line, segs=segments, fields=fields, base=base, targs=targs)


def parse(text, path):
    return Parser(text, path).module()


def parse_tokens(toks, path):
    """An expression from a macro's token list (its outer delimiters stripped)."""
    p = Parser('', path)
    p.toks = list(toks) + [('eof', '', toks[-1][2] if toks else 0)]
    p.i = 0
    return p
