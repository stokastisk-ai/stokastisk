"""Every notebook must use only what stokastisk 0.1.0 (build 7) really provides.

``sdk/`` is the Python package inside the published wheel and is frozen. For each code cell this checks imports from ``stokastisk``,
attributes read from its modules, classes and objects, and the arguments of calls to them. It is a static check against the real
signatures: it does not run a model and proves nothing about GPU behaviour."""
from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk"))
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def code_of(path: Path) -> ast.Module:
    cells = ["".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    lines = "\n".join(cells).split("\n")
    return ast.parse("\n".join(re.sub(r"^(\s*)[!%].*$", r"\1pass", x) for x in lines))


def imported(tree: ast.Module) -> tuple[dict, list[str]]:
    """name -> stokastisk object bound by an import, and the imports that do not resolve."""
    bound, problems = {}, []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "stokastisk":
            module = importlib.import_module(node.module)
            for a in node.names:
                obj = getattr(module, a.name, None)
                if obj is None:
                    try:
                        obj = importlib.import_module(f"{node.module}.{a.name}")
                    except ImportError:
                        problems.append(f"{node.module} has no {a.name!r}")
                        continue
                bound[a.asname or a.name] = obj
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "stokastisk":
                    importlib.import_module(a.name)
                    bound[a.asname or "stokastisk"] = importlib.import_module(a.name if a.asname else "stokastisk")
    return bound, problems


def members(cls: type) -> set[str]:
    """Class attributes, dataclass fields and everything assigned to ``self`` anywhere in the class or its bases."""
    out = set(dir(cls))
    if dataclasses.is_dataclass(cls):
        out |= {f.name for f in dataclasses.fields(cls)}
    for base in cls.__mro__:
        if base.__module__.startswith("stokastisk"):
            out |= set(re.findall(r"self\.(\w+)\s*(?::[^=\n]+)?=[^=]", inspect.getsource(base)))
    return out


def resolve(node: ast.expr, bound: dict):
    if isinstance(node, ast.Name):
        return bound.get(node.id)
    if isinstance(node, ast.Attribute):
        base = resolve(node.value, bound)
        return None if base is None or isinstance(base, Instance) else getattr(base, node.attr, None)
    return None


class Instance:
    def __init__(self, cls: type):
        self.cls = cls


def problems_in(tree: ast.Module) -> list[str]:
    bound, problems = imported(tree)
    # names holding an instance: ``x = SdkClass(...)`` and ``with SdkClass(...) as x``
    for node in ast.walk(tree):
        pairs = []
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            pairs = [(node.targets[0], node.value)]
        elif isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name):
            pairs = [(node.optional_vars, node.context_expr)]
        for target, value in pairs:
            cls = resolve(value.func, bound) if isinstance(value, ast.Call) else None
            if inspect.isclass(cls):
                bound[target.id] = Instance(cls)
    own = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)}     # set by the notebook itself
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            base = resolve(node.value, bound)
            if isinstance(base, Instance):
                if node.attr not in members(base.cls) | own:
                    problems.append(f"{base.cls.__name__} object has no {node.attr!r} (line {node.lineno})")
            elif (inspect.ismodule(base) or inspect.isclass(base)) and str(getattr(base, "__name__", "")) and not hasattr(base, node.attr):
                problems.append(f"{base.__name__} has no {node.attr!r} (line {node.lineno})")
        if isinstance(node, ast.Call):
            target, drop_self = resolve(node.func, bound), False
            if target is None and isinstance(node.func, ast.Attribute):
                base = resolve(node.func.value, bound)
                if isinstance(base, Instance):
                    target, drop_self = inspect.getattr_static(base.cls, node.func.attr, None), True
                    if isinstance(target, (staticmethod, classmethod)):
                        drop_self, target = isinstance(target, classmethod), target.__func__
            if not (inspect.isclass(target) or inspect.isfunction(target) or inspect.ismethod(target)):
                continue
            if not str(getattr(target, "__module__", "")).startswith("stokastisk"):
                continue
            if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
                continue
            signature = inspect.signature(target)
            if drop_self:
                signature = signature.replace(parameters=list(signature.parameters.values())[1:])
            try:
                signature.bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords})
            except TypeError as e:
                problems.append(f"{target.__qualname__}{signature}: {e} (line {node.lineno})")
    return problems


class NotebookSdkApiTests(unittest.TestCase):
    def test_notebooks_use_only_the_released_api(self):
        self.assertGreaterEqual(len(NOTEBOOKS), 10)
        for path in NOTEBOOKS:
            with self.subTest(path.name):
                self.assertEqual(problems_in(code_of(path)), [])

    def test_the_checker_rejects_wrong_use(self):
        bad = ("from stokastisk import StokastiskConfig, serving, no_such_thing\nfrom stokastisk.serving import ServerProcess\n"
               "StokastiskConfig(tensor_parallel=2)\nserving.stream_chats\ns = ServerProcess('m', StokastiskConfig())\ns.nope\ns.stop(now=True)\n")
        found = " | ".join(problems_in(ast.parse(bad)))
        for expected in ("no_such_thing", "tensor_parallel", "stream_chats", "'nope'", "now"):
            self.assertIn(expected, found)


if __name__ == "__main__":
    unittest.main()
