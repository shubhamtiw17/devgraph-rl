from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from tree_sitter_language_pack import get_parser

TYPE_DECLS = {
    "class_declaration", "interface_declaration", "enum_declaration",
    "record_declaration", "annotation_type_declaration",
}
CALLABLES = {"method_declaration", "constructor_declaration", "compact_constructor_declaration"}
BODIES = {"class_body", "interface_body", "enum_body", "annotation_type_body", "enum_body_declarations"}
TEST_ANNOTATIONS = {"Test", "ParameterizedTest", "RepeatedTest", "TestFactory", "TestTemplate", "Theory"}


@dataclass
class Call:
    name: str                 # invoked method name, or "<init>" for `new T(...)`
    receiver: str | None      # text before the dot (`list` in list.add), the type for `new`
    n_args: int               # -1 = unknown (method reference such as Foo::bar)
    line: int
    inner: "Call | None" = None   # receiver is itself a call: getFoo().bar() -> inner = getFoo()


@dataclass
class Method:
    name: str
    class_fqn: str            
    params: list[str]      
    param_names: list[str]
    return_type: str | None   
    modifiers: list[str]
    annotations: list[str]  
    start_line: int
    end_line: int
    is_constructor: bool
    calls: list[Call] = field(default_factory=list)
    locals: dict[str, str] = field(default_factory=dict)
    local_inits: dict[str, Call] = field(default_factory=dict)
    @property
    def id(self) -> str:
        return f"{self.class_fqn}#{self.name}"

    @property
    def signature(self) -> str:
        return f"{self.id}({','.join(self.params)})"

    @property
    def is_test(self) -> bool:
        if TEST_ANNOTATIONS & set(self.annotations):
            return True
        return self.name.startswith("test") and self.class_fqn.split(".")[-1].endswith("Test")


@dataclass
class TypeDecl:
    name: str
    fqn: str
    kind: str                 
    start_line: int
    end_line: int
    superclass: str | None
    interfaces: list[str]
    fields: list[tuple[str, str]]   


@dataclass
class JavaFile:
    path: str
    package: str
    imports: list[str]
    types: list[TypeDecl]
    methods: list[Method]
    has_errors: bool          # tree-sitter found syntax errors (parse still best-effort)

    def method_ids(self) -> set[str]:
        return {m.id for m in self.methods}

    def type_fqns(self) -> set[str]:
        return {t.fqn for t in self.types}


@lru_cache(maxsize=1)
def _parser():
    return get_parser("java")


def _text(node, src: bytes) -> str:
    return " ".join(src[node.start_byte:node.end_byte].decode("utf-8", "replace").split())


def _line(node) -> int:
    return node.start_point[0] + 1


def _end_line(node) -> int:
    return node.end_point[0] + 1


def _annotation_name(node, src: bytes) -> str:
    name = node.child_by_field_name("name")
    return _text(name, src).split(".")[-1] if name is not None else _text(node, src).lstrip("@")


JAVA_MODIFIERS = {
    "public", "private", "protected", "static", "final", "abstract", "default",
    "synchronized", "native", "transient", "volatile", "strictfp", "sealed", "non-sealed",
}


def _modifiers(decl, src: bytes) -> tuple[list[str], list[str]]:
    mods, anns = [], []
    for child in decl.children:
        if child.type != "modifiers":
            continue
        text = src[child.start_byte:child.end_byte].decode("utf-8", "replace")
        for a in child.named_children:
            if a.type in ("marker_annotation", "annotation"):
                anns.append(_annotation_name(a, src))
                a_text = src[a.start_byte:a.end_byte].decode("utf-8", "replace")
                text = text.replace(a_text, " ", 1)
        mods.extend(w for w in text.split() if w in JAVA_MODIFIERS)
    return mods, anns


def _type_list(node, src: bytes) -> list[str]:
    """Types inside `implements A, B` / `extends A, B` clauses."""
    out = []
    for child in node.named_children:
        if child.type == "type_list":
            out.extend(_text(t, src) for t in child.named_children)
        else:
            out.append(_text(child, src))
    return out


def _params(decl, src: bytes) -> tuple[list[str], list[str]]:
    plist = decl.child_by_field_name("parameters")
    types, names = [], []
    if plist is None:
        return types, names
    for p in plist.named_children:
        if p.type == "formal_parameter":
            t = p.child_by_field_name("type")
            n = p.child_by_field_name("name")
            types.append(_text(t, src) if t is not None else "?")
            names.append(_text(n, src) if n is not None else "?")
        elif p.type == "spread_parameter":       # varargs: String... args
            t = next((c for c in p.named_children if c.type not in ("modifiers", "variable_declarator")), None)
            d = next((c for c in p.named_children if c.type == "variable_declarator"), None)
            n = d.child_by_field_name("name") if d is not None else None
            types.append((_text(t, src) if t is not None else "?") + "...")
            names.append(_text(n, src) if n is not None else "?")
    return types, names


def _call_of(n, src: bytes) -> Call | None:
    if n.type == "method_invocation":
        name = n.child_by_field_name("name")
        obj = n.child_by_field_name("object")
        args = n.child_by_field_name("arguments")
        if name is None:
            return None
        inner = _call_of(obj, src) if obj is not None and obj.type in (
            "method_invocation", "object_creation_expression") else None
        return Call(_text(name, src), _text(obj, src) if obj is not None else None,
                    args.named_child_count if args is not None else 0, _line(n), inner)
    if n.type == "object_creation_expression":
        t = n.child_by_field_name("type")
        args = n.child_by_field_name("arguments")
        return Call("<init>", _text(t, src) if t is not None else None,
                    args.named_child_count if args is not None else 0, _line(n))
    if n.type == "method_reference":                  # Foo::bar, this::bar, x::bar, Foo::new
        text = _text(n, src)
        if "::" not in text:
            return None
        recv, name = (s.strip() for s in text.rsplit("::", 1))
        name = name.split(">")[-1].strip()           
        if name == "new":
            return Call("<init>", recv, -1, _line(n))
        return Call(name, recv, -1, _line(n))
    if n.type == "explicit_constructor_invocation":   # this(...) / super(...)
        ctor = n.child_by_field_name("constructor")
        args = n.child_by_field_name("arguments")
        return Call("<init>", _text(ctor, src) if ctor is not None else None,
                    args.named_child_count if args is not None else 0, _line(n))
    return None


def _scan_body(body, src: bytes) -> tuple[list[Call], dict[str, str], dict[str, Call]]:
    calls: list[Call] = []
    local_types: dict[str, str] = {}
    local_inits: dict[str, Call] = {}
    if body is None:
        return calls, local_types, local_inits
    stack = [body]
    while stack:
        n = stack.pop()
        c = _call_of(n, src)
        if c is not None:
            calls.append(c)
        elif n.type == "local_variable_declaration":
            t = n.child_by_field_name("type")
            for d in n.named_children:
                if d.type != "variable_declarator" or t is None:
                    continue
                v = d.child_by_field_name("name")
                if v is None:
                    continue
                ttext, val = _text(t, src), d.child_by_field_name("value")
                if ttext == "var" and val is not None:
                    if val.type == "object_creation_expression" and val.child_by_field_name("type") is not None:
                        ttext = _text(val.child_by_field_name("type"), src)
                    elif val.type == "cast_expression" and val.child_by_field_name("type") is not None:
                        ttext = _text(val.child_by_field_name("type"), src)
                    elif (vc := _call_of(val, src)) is not None:
                        local_inits[_text(v, src)] = vc
                local_types[_text(v, src)] = ttext
        elif n.type in ("enhanced_for_statement", "catch_formal_parameter", "resource"):
            t = n.child_by_field_name("type")
            v = n.child_by_field_name("name")
            if t is not None and v is not None:
                local_types[_text(v, src)] = _text(t, src)
        stack.extend(reversed(n.named_children))
    calls.sort(key=lambda c: c.line)
    return calls, local_types, local_inits


def _method(decl, class_fqn: str, class_name: str, src: bytes) -> Method:
    is_ctor = decl.type != "method_declaration"
    name_node = decl.child_by_field_name("name")
    name = _text(name_node, src) if name_node is not None else class_name
    ret = decl.child_by_field_name("type")
    mods, anns = _modifiers(decl, src)
    ptypes, pnames = _params(decl, src)
    calls, local_types, local_inits = _scan_body(decl.child_by_field_name("body"), src)
    return Method(
        name=name, class_fqn=class_fqn, params=ptypes, param_names=pnames,
        return_type=None if is_ctor else (_text(ret, src) if ret is not None else None),
        modifiers=mods, annotations=anns, start_line=_line(decl), end_line=_end_line(decl),
        is_constructor=is_ctor, calls=calls, locals=local_types, local_inits=local_inits,
    )


def _type_decl(node, prefix: str, src: bytes) -> TypeDecl:
    name = _text(node.child_by_field_name("name"), src)
    sup = node.child_by_field_name("superclass")
    superclass = _text(sup, src).removeprefix("extends ").strip() if sup is not None else None
    interfaces: list[str] = []
    for child in node.children:
        if child.type in ("super_interfaces", "extends_interfaces"):
            interfaces.extend(_type_list(child, src))
    return TypeDecl(
        name=name, fqn=f"{prefix}.{name}" if prefix else name,
        kind=node.type.removesuffix("_declaration").replace("annotation_type", "annotation"),
        start_line=_line(node), end_line=_end_line(node),
        superclass=superclass, interfaces=interfaces, fields=[],
    )


def _walk_members(body, td: TypeDecl, jf: JavaFile, src: bytes) -> None:
    for member in body.named_children:
        if member.type in CALLABLES:
            jf.methods.append(_method(member, td.fqn, td.name, src))
        elif member.type in TYPE_DECLS:
            _visit_type(member, td.fqn, jf, src)
        elif member.type in BODIES:                       # enum_body_declarations
            _walk_members(member, td, jf, src)
        elif member.type in ("field_declaration", "constant_declaration"):
            t = member.child_by_field_name("type")
            for d in member.named_children:
                if d.type == "variable_declarator":
                    n = d.child_by_field_name("name")
                    if n is not None:
                        td.fields.append((_text(t, src) if t is not None else "?", _text(n, src)))


def _visit_type(node, prefix: str, jf: JavaFile, src: bytes) -> None:
    td = _type_decl(node, prefix, src)
    jf.types.append(td)
    body = node.child_by_field_name("body")
    if body is not None:
        _walk_members(body, td, jf, src)

def parse_java(source: str, path: str = "") -> JavaFile:
    src = source.encode("utf-8")
    root = _parser().parse(src).root_node
    jf = JavaFile(path=path, package="", imports=[], types=[], methods=[], has_errors=root.has_error)
    for child in root.named_children:
        if child.type == "package_declaration":
            for c in child.named_children:
                if c.type in ("scoped_identifier", "identifier"):
                    jf.package = _text(c, src)
        elif child.type == "import_declaration":
            jf.imports.append(_text(child, src).removeprefix("import").removesuffix(";").strip())
        elif child.type in TYPE_DECLS:
            _visit_type(child, jf.package, jf, src)
    return jf