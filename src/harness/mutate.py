from __future__ import annotations

from pathlib import Path

from src.kg.java_parser import _parser

MUTANT_BODY = b'{ throw new UnsupportedOperationException("graft-mutant"); }'

def mutate_method(path: Path, name: str, start_line: int) -> bool:
    src = path.read_bytes()
    root = _parser().parse(src).root_node
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == "method_declaration" and n.start_point[0] + 1 == start_line:
            nm = n.child_by_field_name("name")
            body = n.child_by_field_name("body")
            if nm is None or src[nm.start_byte:nm.end_byte].decode() != name or body is None:
                return False
            path.write_bytes(src[:body.start_byte] + MUTANT_BODY + src[body.end_byte:])
            return True
        stack.extend(n.named_children)
    return False