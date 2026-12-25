"""Small AST static checker for local helper tuple returns, call arity/keywords,
Blender 5.2 node type names and math op enums.  Run:
  .venv/bin/python src/check_forest_calls.py src/render.py src/forest_*.py src/valley_*.py src/canopy_mist.py
"""
from __future__ import annotations
import ast, glob, os, sys

API = os.environ.get("BPY_API_DOCS", "bpy_api")  # folder with the Blender Python API reference as .rst files
ENUM = os.path.join(API, "bpy_types_enum_items")


def parse_enum(name):
    p = os.path.join(ENUM, name)
    vals = set()
    if os.path.exists(p):
        for line in open(p):
            if line.startswith(":") and ":" in line[1:]:
                vals.add(line[1:line.index(":", 1)])
    return vals


MATH_OPS = parse_enum("node_math_items.rst")
VEC_OPS = parse_enum("node_vec_math_items.rst")


class FuncInfo:
    def __init__(self, node):
        self.name = node.name
        self.args = [a.arg for a in node.args.args]
        self.vararg = node.args.vararg is not None
        self.kwarg = node.args.kwarg is not None
        self.defaults = len(node.args.defaults)
        self.min_args = len(self.args) - self.defaults
        self.tuple_returns = set()
        self.node = node


def collect(files):
    funcs = {}
    trees = {}
    for f in files:
        with open(f) as fh:
            tree = ast.parse(fh.read(), f)
        trees[f] = tree
        fmap = {}
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if n.col_offset == 0:
                    fi = FuncInfo(n)
                    for sub in ast.walk(n):
                        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Tuple):
                            fi.tuple_returns.add(len(sub.value.elts))
                    fmap[n.name] = fi
        funcs[f] = fmap
    return funcs, trees


def check(files):
    allfuncs, trees = collect(files)
    errors = []
    for f, tree in trees.items():
        funcs = allfuncs[f]
        for n in ast.walk(tree):
            # local helper tuple unpack / call args
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funcs:
                fi = funcs[n.func.id]
                pos = len(n.args)
                kw = [k.arg for k in n.keywords if k.arg]
                if not fi.vararg and pos > len(fi.args):
                    errors.append(f"{f}:{n.lineno}: {fi.name} too many positional args ({pos}>{len(fi.args)})")
                if not fi.kwarg:
                    bad = [k for k in kw if k not in fi.args]
                    if bad:
                        errors.append(f"{f}:{n.lineno}: {fi.name} unknown keyword(s) {bad}")
                got = pos + len(kw)
                if got < fi.min_args:
                    errors.append(f"{f}:{n.lineno}: {fi.name} too few args ({got}<{fi.min_args})")
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name):
                fn = n.value.func.id
                if fn in funcs and funcs[fn].tuple_returns:
                    lens = funcs[fn].tuple_returns
                    for tgt in n.targets:
                        if isinstance(tgt, ast.Tuple):
                            if len(tgt.elts) not in lens:
                                errors.append(f"{f}:{n.lineno}: {fn} returns tuple len {sorted(lens)}, unpacked {len(tgt.elts)}")

            # node types exist in Blender 5.2 API docs
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "new":
                if isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "nodes" and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                    nt = n.args[0].value
                    if nt.startswith("ShaderNode") or nt.startswith("GeometryNode"):
                        if not os.path.exists(os.path.join(API, f"bpy.types.{nt}.rst")):
                            errors.append(f"{f}:{n.lineno}: node type {nt} not found in Blender 5.2 API docs")
            # math/vector op enum names
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("_node_math", "_node_vmath"):
                if len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                    op = n.args[1].value
                    allowed = MATH_OPS if n.func.id == "_node_math" else VEC_OPS
                    if allowed and op not in allowed:
                        errors.append(f"{f}:{n.lineno}: {n.func.id} invalid op {op!r}")
            # local function return tuple inconsistency
            if isinstance(n, ast.FunctionDef):
                lens = set()
                for sub in ast.walk(n):
                    if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Tuple):
                        lens.add(len(sub.value.elts))
                if len(lens) > 1:
                    errors.append(f"{f}:{n.lineno}: {n.name} returns different tuple lengths {sorted(lens)}")
    return errors


def main():
    files = sys.argv[1:]
    if not files:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        files = []
        for pat in ("src/render.py", "src/forest_*.py", "src/valley_*.py", "src/canopy_mist.py"):
            files.extend(glob.glob(os.path.join(root, pat)))
    files = sorted(set(files))
    errors = check(files)
    if errors:
        print(f"AST CHECK FAILED ({len(errors)}):")
        for e in errors:
            print("  " + e)
        raise SystemExit(1)
    print(f"AST CHECK OK: {len(files)} files, tuple returns/call args/node names/math ops")


if __name__ == "__main__":
    main()
