"""Generate the packed CPU kernel from the reference process without changing its equations."""

import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "rbench/task/tasks"
SOURCE = HERE / "pickle_iron_oxygen_process.py"
source = SOURCE.read_text()
tree = ast.parse(source)
method = next(
    n
    for cl in tree.body
    if isinstance(cl, ast.ClassDef) and cl.name == "PickleIronOxygenProcess"
    for n in cl.body
    if isinstance(n, ast.FunctionDef) and n.name == "_advance"
)
fields = ["metal", "rust", "jar_oxide", "air_oxide", "water", "acid_h", "chloride"]
config_names = sorted(
    {"maximum_preparation_rust_fraction", "maximum_preparation_chloride_mol"}
    | {
        n.slice.value
        for n in ast.walk(method)
        if isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Name)
        and n.value.id == "c"
        and isinstance(n.slice, ast.Constant)
    }
)
state_names = sorted(
    {
        "initial_old_rust_iron_g",
        "acid_bath_chloride_mol",
        "rinse_bath_water_g",
        "rinse_bath_h_mol",
        "rinse_bath_chloride_mol",
    }
    | {
        n.attr
        for n in ast.walk(method)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"
    }
    - {"config", "_groups", "_remove_from_sections", "preparation_quality_ok", "oxygen_fraction"}
)


def parse(s):
    return ast.parse(s).body


class Lower(ast.NodeTransformer):
    def visit_Attribute(self, n):
        if isinstance(n.value, ast.Name) and n.value.id == "self":
            if n.attr == "config":
                return ast.copy_location(ast.Name(id="c", ctx=n.ctx), n)
            if n.attr == "preparation_quality_ok":
                return ast.copy_location(
                    ast.parse(
                        "(_weighted_sum(cells,counts,1)/s[INITIAL_RUST] <= c[MAX_RUST] and _weighted_sum(cells,counts,6) <= c[MAX_CHLORIDE])",
                        mode="eval",
                    ).body,
                    n,
                )
            if n.attr == "oxygen_fraction":
                return ast.copy_location(
                    ast.parse(
                        "(s[OXYGEN]/(s[OXYGEN]+s[INERT]) if s[OXYGEN]+s[INERT]>0 else 0.)",
                        mode="eval",
                    ).body,
                    n,
                )
            if n.attr in state_names:
                return ast.copy_location(
                    ast.Subscript(
                        value=ast.Name(id="s", ctx=ast.Load()),
                        slice=ast.Constant(state_names.index(n.attr)),
                        ctx=n.ctx,
                    ),
                    n,
                )
        if isinstance(n.value, ast.Name) and n.value.id in ("old", "cell"):
            if n.attr in fields:
                return ast.copy_location(
                    ast.parse(
                        f"{'cells' if n.value.id == 'old' else 'chem'}[g,{fields.index(n.attr)}]",
                        mode="eval",
                    ).body,
                    n,
                )
        return self.generic_visit(n)

    def visit_Subscript(self, n):
        if (
            isinstance(n.value, ast.Name)
            and n.value.id == "c"
            and isinstance(n.slice, ast.Constant)
            and isinstance(n.slice.value, str)
        ):
            return ast.copy_location(
                ast.Subscript(
                    value=n.value, slice=ast.Constant(config_names.index(n.slice.value)), ctx=n.ctx
                ),
                n,
            )
        return self.generic_visit(n)

    def bath_slot(self, expr):
        suffix = expr.right.value
        return ast.parse(
            f"({state_names.index('acid' + suffix)} if kind=='acid' else {state_names.index('rinse' + suffix)})",
            mode="eval",
        ).body

    def visit_Call(self, n):
        if (
            isinstance(n.func, ast.Name)
            and n.func.id == "getattr"
            and isinstance(n.args[0], ast.Name)
            and n.args[0].id == "self"
        ):
            return ast.Subscript(
                value=ast.Name(id="s", ctx=ast.Load()),
                slice=self.bath_slot(n.args[1]),
                ctx=ast.Load(),
            )
        if (
            isinstance(n.func, ast.Name)
            and n.func.id == "len"
            and len(n.args) == 1
            and isinstance(n.args[0], ast.Name)
            and n.args[0].id == "indices"
        ):
            return ast.copy_location(ast.parse("counts[g]", mode="eval").body, n)
        if (
            isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "self"
            and n.func.attr == "_remove_from_sections"
        ):
            args = [self.visit(x) for x in n.args]
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_remove_sections", ctx=ast.Load()),
                    args=args
                    + [
                        ast.Name(id=x, ctx=ast.Load())
                        for x in [
                            "starts",
                            "section_ids",
                            "section_counts",
                            "metal_sections",
                            "solid_sections",
                        ]
                    ],
                    keywords=[],
                ),
                n,
            )
        return self.generic_visit(n)

    def visit_Assign(self, n):
        if len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            name = n.targets[0].id
            if name in ("groups", "proposed", "updated"):
                return None
            if (
                name == "cell"
                and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Name)
                and n.value.func.id == "_Cell"
            ):
                return [
                    ast.copy_location(
                        ast.Assign(
                            targets=[ast.parse(f"chem[g,{i}]", mode="eval").body],
                            value=self.visit(v),
                        ),
                        n,
                    )
                    for i, v in enumerate(n.value.args)
                ]
        if (
            len(n.targets) == 1
            and isinstance(n.targets[0], ast.Attribute)
            and n.targets[0].attr == "_groups"
        ):
            if isinstance(n.value, ast.ListComp):
                return parse("for g in range(cells.shape[0]):\n    cells[g,4] *= 1-fraction")
            return None
        return self.generic_visit(n)

    def visit_Expr(self, n):
        if (
            isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id == "setattr"
        ):
            call = n.value
            return ast.Assign(
                targets=[
                    ast.Subscript(
                        value=ast.Name(id="s", ctx=ast.Load()),
                        slice=self.bath_slot(call.args[1]),
                        ctx=ast.Store(),
                    )
                ],
                value=self.visit(call.args[2]),
            )
        if (
            isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr == "append"
        ):
            owner = n.value.func.value
            if isinstance(owner, ast.Name):
                if owner.id == "groups":
                    return parse("for column in range(7):\n    chem[g,column]=cells[g,column]")
                if owner.id == "proposed":
                    return [
                        ast.Assign(
                            targets=[
                                ast.Subscript(
                                    value=ast.Name(id="proposed", ctx=ast.Load()),
                                    slice=ast.Name(id="g", ctx=ast.Load()),
                                    ctx=ast.Store(),
                                )
                            ],
                            value=self.visit(n.value.args[0]),
                        )
                    ]
                if owner.id == "updated":
                    values = n.value.args[0].elts[0].args
                    return [
                        ast.Assign(
                            targets=[
                                ast.Subscript(
                                    value=ast.Name(id="cells", ctx=ast.Load()),
                                    slice=ast.Tuple(
                                        elts=[ast.Name(id="g", ctx=ast.Load()), ast.Constant(i)],
                                        ctx=ast.Load(),
                                    ),
                                    ctx=ast.Store(),
                                )
                            ],
                            value=self.visit(v),
                        )
                        for i, v in enumerate(values)
                    ]
        return self.generic_visit(n)

    def visit_For(self, n):
        # All three group loops are lowered to explicit row iteration. The original
        # count/group order and per-group finite-bath updates are unchanged.
        target = n.target
        if (
            isinstance(target, ast.Tuple)
            and any(isinstance(x, ast.Name) and x.id in ("old", "cell") for x in target.elts)
            or (
                isinstance(target, ast.Tuple)
                and len(target.elts) == 2
                and isinstance(target.elts[0], ast.Tuple)
            )
        ):
            body = []
            for x in n.body:
                result = self.visit(x)
                if result is not None:
                    body.extend(result if isinstance(result, list) else [result])
            header = parse("indices=g\na=acid_weights[g]\nr=rinse_weights[g]")
            if len(target.elts) == 2:
                header += parse("amount=proposed[g]")
            return ast.For(
                target=ast.Name(id="g", ctx=ast.Store()),
                iter=ast.parse("range(cells.shape[0])", mode="eval").body,
                body=header + body,
                orelse=[],
            )
        return self.generic_visit(n)


# Remove only the provisional group copy on the normal chemistry path. It must
# not overwrite freshly computed chem rows; dry fast-path copy stays necessary.
# Mark the two different groups.append sites before lowering.
for node in ast.walk(method):
    if (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "groups"
    ):
        arg = node.value.args[0]
        if (
            isinstance(arg, ast.Tuple)
            and isinstance(arg.elts[0], ast.Name)
            and arg.elts[0].id == "cell"
        ):
            node.value = ast.Constant(None)
method = Lower().visit(method)
method.name = "_kernel"
method.args = ast.arguments(
    posonlyargs=[],
    args=[
        ast.arg(arg=x)
        for x in [
            "h",
            "c",
            "s",
            "cells",
            "chem",
            "proposed",
            "counts",
            "acid_weights",
            "rinse_weights",
            "starts",
            "section_ids",
            "section_counts",
            "metal_sections",
            "solid_sections",
        ]
    ],
    kwonlyargs=[],
    kw_defaults=[],
    defaults=[],
)
method.decorator_list = []
# Fix AST store contexts introduced from expressions.
for node in ast.walk(method):
    if isinstance(node, ast.Assign):
        for target in node.targets:
            target.ctx = ast.Store()
ast.fix_missing_locations(method)
constants = {
    "INITIAL_RUST": state_names.index("initial_old_rust_iron_g"),
    "MAX_RUST": config_names.index("maximum_preparation_rust_fraction"),
    "MAX_CHLORIDE": config_names.index("maximum_preparation_chloride_mol"),
    "OXYGEN": state_names.index("jar_oxygen_mol"),
    "INERT": state_names.index("jar_inert_mol"),
}
helpers = """from math import exp, expm1, sqrt

from numba import njit
SEGMENT_COUNT=80
PATCH_COUNT=32
@njit(cache=True, fastmath=False)
def _weighted_sum(cells,counts,column):
    value=0.
    for g in range(cells.shape[0]):
        value+=cells[g,column]*counts[g]
    return value
@njit(cache=True, fastmath=False)
def _remove_sections(group,metal_loss,solid_loss,starts,section_ids,section_counts,metal_sections,solid_sections):
    if metal_loss==0 and solid_loss==0:return
    for p in range(starts[group],starts[group+1]):
        section=section_ids[p];count=section_counts[p]
        metal_sections[section]=max(0.,metal_sections[section]-metal_loss*count)
        solid_sections[section]=max(0.,solid_sections[section]-solid_loss*count)
"""
code = (
    "# AUTO-GENERATED FROM FROZEN _advance; inspect generator and array field constants.\n"
    + helpers
    + "\n"
    + "".join(f"{k}={v}\n" for k, v in constants.items())
    + "\n@njit(cache=True, fastmath=False)\n"
    + ast.unparse(method)
    + "\n"
)
metadata = {
    "SOURCE_AST_SHA256": hashlib.sha256(
        ast.dump(ast.parse(source), include_attributes=False).encode()
    ).hexdigest(),
    "STATE_NAMES": state_names,
    "CONFIG_NAMES": config_names,
    "CELL_FIELDS": fields,
}
code += "\n" + "".join(f"{name} = {value!r}\n" for name, value in metadata.items())
generated_ast_sha256 = hashlib.sha256(
    ast.dump(ast.parse(code), include_attributes=False).encode()
).hexdigest()
code += f"GENERATED_AST_SHA256 = {generated_ast_sha256!r}\n"
(HERE / "pickle_iron_oxygen_kernel.py").write_text(code)
print("generated", len(state_names), "state scalars,", len(config_names), "configuration scalars")
