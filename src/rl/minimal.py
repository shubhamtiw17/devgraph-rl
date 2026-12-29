from __future__ import annotations

import re
from pathlib import Path

from src.agents.prompts import _remap_to_tree
from src.kg.graph import CodeKG
from src.kg.impact import ImpactSet
from src.kg.java_parser import parse_java

MOVE_TYPES = {"Move Method", "Move And Rename Method"}
_PRELUDE = ("@", "*", "/**", "/*", "//")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _reindent(lines: list[str], src: int, tgt: int) -> list[str]:
    out = []
    for l in lines:
        if not l.strip():
            out.append("")
        elif _indent(l) >= src:
            out.append(" " * tgt + l[src:])
        else:
            out.append(" " * tgt + l.lstrip(" "))
    return out


def _rename(lines: list[str], old: str, new: str) -> list[str]:
    out, done = list(lines), False
    for k, l in enumerate(out):
        if not done and not l.strip().startswith(_PRELUDE) and re.search(rf"\b{old}\s*\(", l):
            out[k] = re.sub(rf"\b{old}(\s*\()", rf"{new}\1", l, count=1)
            done = True
    return out


def minimal_move(inst, kg: CodeKG, imp: ImpactSet, root: Path) -> tuple[dict[str, str] | None, str]:
    if inst.type not in MOVE_TYPES:
        return None, "not a move"
    t = imp.target
    name = inst.methodNameBefore.rsplit("#", 1)[-1]
    src_cls = t.source_class or inst.methodNameBefore.rsplit("#", 1)[0]
    tgt_cls, new_name = t.target_class, t.new_name or name
    if not tgt_cls or f"type:{tgt_cls}" not in kg.g:
        return None, "target class not in the graph"
    cache: dict = {}
    src_file = inst.filePathBefore
    tgt_file = _remap_to_tree(root, kg.g.nodes[f"type:{tgt_cls}"]["file"], inst.filePathBefore, cache)
    texts: dict[str, list[str]] = {}

    def lines_of(p: str) -> list[str]:
        if p not in texts:
            texts[p] = (root / p).read_text(errors="replace").splitlines()
        return texts[p]

    jf = parse_java("\n".join(lines_of(src_file)), src_file)
    ms = [m for m in jf.methods if m.class_fqn == src_cls and m.name == name]
    if len(ms) != 1:
        return None, f"{len(ms)} methods named {name} in the source class"
    m = ms[0]
    src_type = next((ty for ty in jf.types if ty.fqn == src_cls), None)

    callers = [n for n, role in imp.methods.items() if role == "caller"]
    if callers and "static" not in m.modifiers:
        return None, "instance method with callers (not built)"
    tgt_simple, src_simple = tgt_cls.rsplit(".", 1)[-1], src_cls.rsplit(".", 1)[-1]
    for nid in callers:
        cm = kg.methods[nid]
        p = _remap_to_tree(root, kg.g.nodes[nid]["file"], inst.filePathBefore, cache)
        if cm.class_fqn == tgt_cls:
            repl = f"{new_name}("
        else:
            repl = f"{tgt_simple}.{new_name}("
        ls = lines_of(p)
        for k in range(cm.start_line - 1, min(cm.end_line, len(ls))):
            ls[k] = re.sub(rf"\b{src_simple}\.{name}\s*\(", repl, ls[k])
            ls[k] = re.sub(rf"(?<![\w.]){name}\s*\(", repl, ls[k])

    src = lines_of(src_file)
    lo, hi = m.start_line - 1, m.end_line
    while lo > 0 and (src[lo - 1].strip().startswith(_PRELUDE) or src[lo - 1].strip().endswith("*/")):
        lo -= 1
    body = src[lo:hi]
    cut_hi = hi + 1 if hi < len(src) and not src[hi].strip() else hi
    if cut_hi == hi and lo > 0 and not src[lo - 1].strip():
        lo_cut = lo - 1
    else:
        lo_cut = lo

    tjf = parse_java("\n".join(lines_of(tgt_file)), tgt_file)
    ttype = next((ty for ty in tjf.types if ty.fqn == tgt_cls), None)
    if ttype is None:
        return None, "target class not found in its file"
    tgt = lines_of(tgt_file)
    brace = ttype.end_line - 1
    if "}" not in tgt[brace]:
        return None, "target class does not end on a brace line"
    m_ind = _indent(body[next(k for k, l in enumerate(body) if l.strip())])
    unit = m_ind - _indent(src[src_type.end_line - 1]) if src_type else 2
    unit = unit if unit > 0 else 2
    moved = _rename(_reindent(body, m_ind, _indent(tgt[brace]) + unit), name, new_name)
    insert = ([] if not tgt[brace - 1].strip() or tgt[brace - 1].strip().endswith("{") else [""]) + moved

    if src_file == tgt_file:
        ls = texts[src_file]
        if lo_cut <= brace < cut_hi:
            return None, "target brace inside the moved method"
        edits = sorted([(brace, brace, insert), (lo_cut, cut_hi, [])], key=lambda e: -e[0])
        for a, b, new in edits:
            ls[a:b] = new
    else:
        texts[tgt_file][brace:brace] = insert
        texts[src_file][lo_cut:cut_hi] = []

    originals = {p: (root / p).read_text(errors="replace") for p in texts}
    out = {}
    for p, ls in texts.items():
        new = "\n".join(ls) + ("\n" if originals[p].endswith("\n") else "")
        if new != originals[p]:
            out[p] = new
    return (out, "ok") if out else (None, "no change")


def _unique_window(lines: list[str], lo: int, hi: int, shown: set[str], whole: str) -> tuple[int, int] | None:
    while "\n".join(lines[lo:hi]).strip() == "" or whole.count("\n".join(lines[lo:hi])) != 1:
        grew = False
        if lo > 0 and lines[lo - 1].strip() in shown:
            lo, grew = lo - 1, True
        if hi < len(lines) and lines[hi].strip() in shown and whole.count("\n".join(lines[lo:hi])) != 1:
            hi, grew = hi + 1, True
        if not grew:
            return None
    return lo, hi


def minimal_move_edits(inst, kg: CodeKG, imp: ImpactSet, root: Path,
                       shown: set[str]) -> tuple[list[tuple[str, list[str], list[str]]] | None, str]:
    files, why = minimal_move(inst, kg, imp, root)
    if not files:
        return None, why
    name = inst.methodNameBefore.rsplit("#", 1)[-1]
    t = imp.target
    src_cls = t.source_class or inst.methodNameBefore.rsplit("#", 1)[0]
    src_file = inst.filePathBefore
    cache: dict = {}
    tgt_file = _remap_to_tree(root, kg.g.nodes[f"type:{t.target_class}"]["file"], inst.filePathBefore, cache)
    cur = {p: (root / p).read_text(errors="replace") for p in files}
    edits: list[tuple[str, list[str], list[str]]] = []

    def edit(path: str, a: int, b: int, new: list[str]) -> bool:
        ls = cur[path].split("\n")
        win = _unique_window(ls, a, b, shown, cur[path])
        if win is None or any(l.strip() and l.strip() not in shown for l in ls[win[0]:win[1]]):
            return False
        lo, hi = win
        replace = ls[lo:a] + new + ls[b:hi]
        edits.append((path, ls[lo:hi], replace))
        cur[path] = "\n".join(ls[:lo] + replace + ls[hi:])
        return True

    for p, new_text in files.items():
        old_ls, new_ls = cur[p].split("\n"), new_text.split("\n")
        if p not in (src_file, tgt_file) and len(old_ls) == len(new_ls):
            for k, (o, n) in enumerate(zip(old_ls, new_ls)):
                if o != n and not edit(p, k, k + 1, [n]):
                    return None, "a caller line is not shown in the prompt"
    jf = parse_java(cur[src_file], src_file)
    m = next((x for x in jf.methods if x.class_fqn == src_cls and x.name == name), None)
    if m is None:
        return None, "source method not found"
    ls = cur[src_file].split("\n")
    lo, hi = m.start_line - 1, m.end_line
    while lo > 0 and ls[lo - 1].strip().startswith(_PRELUDE) and ls[lo - 1].strip() in shown:
        lo -= 1
    body = ls[lo:hi]
    m_ind = _indent(next(l for l in body if l.strip()))
    tjf = parse_java(cur[tgt_file], tgt_file)
    tt = next((x for x in tjf.types if x.fqn == t.target_class), None)
    if tt is None:
        return None, "target class not found in its file"
    tls = cur[tgt_file].split("\n")
    brace = tt.end_line - 1
    src_type = next((x for x in jf.types if x.fqn == src_cls), None)
    unit = (m_ind - _indent(ls[src_type.end_line - 1])) if src_type else 2
    unit = unit if unit > 0 else 2
    moved = _rename(_reindent(body, m_ind, _indent(tls[brace]) + unit), name, t.new_name or name)
    gap = [] if not tls[brace - 1].strip() or tls[brace - 1].strip().endswith("{") else [""]
    same = src_file == tgt_file
    if same and lo <= brace < hi:
        return None, "target brace inside the moved method"
    steps = [("insert", brace), ("cut", lo)]
    if same and lo > brace:
        steps.reverse()
    for kind, _ in steps:
        if kind == "insert":
            tls = cur[tgt_file].split("\n")
            tt = next(x for x in parse_java(cur[tgt_file], tgt_file).types if x.fqn == t.target_class)
            b = tt.end_line - 1
            if not edit(tgt_file, b, b, gap + moved):
                return None, "insert anchor not shown in the prompt"
        else:
            ls = cur[src_file].split("\n")
            mm = next((x for x in parse_java(cur[src_file], src_file).methods
                       if x.class_fqn == src_cls and x.name == name), None)
            if mm is None:
                return None, "source method not found"
            a, z = mm.start_line - 1, mm.end_line
            while a > 0 and ls[a - 1].strip().startswith(_PRELUDE) and ls[a - 1].strip() in shown:
                a -= 1
            if z < len(ls) and not ls[z].strip():
                z += 1
            if not edit(src_file, a, z, []):
                return None, "method lines not shown in the prompt"
    return edits, "ok"
