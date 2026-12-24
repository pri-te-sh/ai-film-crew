"""Offline AST static checker for Blender-dependent forest-zoom modules.

Catches bugs that py_compile misses when Blender cannot run locally:
  1. Call-signature validation (positional arg counts, keyword names, missing
     required args, duplicate args) across intra-module and cross-module calls.
  2. Tuple-unpacking arity validation against function return tuples, module
     tuple-sequence constants, local literal sequences, list comprehensions,
     `enumerate(...)`, and `zip(...)`.
  3. Blender 5.2 ShaderNode / GeometryNode socket-name validation (inputs &
     outputs checked against Blender 5.2 node definitions).
  4. Zero per-frame random calls in per-frame update functions.

Run:
    python3 src/static_check.py
"""

from __future__ import annotations

import ast
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
MODULES = ("stage_forest", "moss_island", "conifer_bough", "render", "path", "look")

# Known Blender 5.2 node socket names (inputs, outputs). None means dynamic/custom sockets.
BLENDER_52_NODE_SOCKETS: Dict[str, Tuple[Optional[Set[str]], Optional[Set[str]]]] = {
    "ShaderNodeOutputMaterial": ({"Surface", "Volume", "Displacement", "Thickness"}, set()),
    "ShaderNodeOutputWorld": ({"Surface", "Volume"}, set()),
    "ShaderNodeOutputLight": ({"Surface"}, set()),
    "ShaderNodeBsdfPrincipled": (
        {
            "Base Color", "Metallic", "Roughness", "IOR", "Alpha", "Normal", "Weight",
            "Subsurface Weight", "Subsurface Radius", "Subsurface Scale", "Subsurface IOR",
            "Subsurface Anisotropy", "Specular IOR Level", "Specular Tint", "Anisotropic",
            "Anisotropic Rotation", "Tangent", "Transmission Weight", "Coat Weight",
            "Coat Roughness", "Coat IOR", "Coat Tint", "Coat Normal", "Sheen Weight",
            "Sheen Roughness", "Sheen Tint", "Emission Color", "Emission Strength",
            "Thin Film Thickness", "Thin Film IOR",
        },
        {"BSDF"},
    ),
    "ShaderNodeBsdfTranslucent": ({"Color", "Normal", "Weight"}, {"BSDF"}),
    "ShaderNodeBsdfTransparent": ({"Color", "Weight"}, {"BSDF"}),
    "ShaderNodeMixShader": ({"Fac", "Shader"}, {"Shader"}),
    "ShaderNodeBackground": ({"Color", "Strength", "Weight"}, {"Background"}),
    "ShaderNodeEmission": ({"Color", "Strength", "Weight"}, {"Emission"}),
    "ShaderNodeBlackbody": ({"Temperature"}, {"Color"}),
    "ShaderNodeTexSky": ({"Vector"}, {"Color"}),
    "ShaderNodeTexCoord": (set(), {"Generated", "Normal", "UV", "Object", "Camera", "Window", "Reflection"}),
    "ShaderNodeNewGeometry": (
        set(),
        {"Position", "Normal", "Tangent", "True Normal", "Incoming", "Parametric", "Backfacing", "Pointiness", "Random Per Island"},
    ),
    "ShaderNodeObjectInfo": (set(), {"Location", "Color", "Alpha", "Object Index", "Material Index", "Random"}),
    "ShaderNodeLightPath": (
        set(),
        {
            "Is Camera Ray", "Is Shadow Ray", "Is Diffuse Ray", "Is Glossy Ray",
            "Is Singular Ray", "Is Reflection Ray", "Is Transmission Ray",
            "Is Volume Scatter Ray", "Ray Length", "Ray Depth", "Diffuse Depth",
            "Glossy Depth", "Transparent Depth", "Transmission Depth",
        },
    ),
    "ShaderNodeLayerWeight": ({"Blend", "Normal"}, {"Fresnel", "Facing"}),
    "ShaderNodeAttribute": (set(), {"Color", "Vector", "Fac", "Alpha"}),
    "ShaderNodeSeparateXYZ": ({"Vector"}, {"X", "Y", "Z"}),
    "ShaderNodeCombineXYZ": ({"X", "Y", "Z"}, {"Vector"}),
    "ShaderNodeSeparateColor": ({"Color"}, {"Red", "Green", "Blue"}),
    "ShaderNodeRGBToBW": ({"Color"}, {"Val"}),
    "ShaderNodeMapping": ({"Vector", "Location", "Rotation", "Scale"}, {"Vector"}),
    "ShaderNodeTexNoise": (
        {"Vector", "W", "Scale", "Detail", "Roughness", "Lacunarity", "Offset", "Gain", "Distortion"},
        {"Fac", "Color"},
    ),
    "ShaderNodeTexVoronoi": (
        {"Vector", "W", "Scale", "Detail", "Roughness", "Lacunarity", "Smoothness", "Exponent", "Randomness"},
        {"Distance", "Color", "Position", "W", "Radius"},
    ),
    "ShaderNodeTexWave": (
        {"Vector", "Scale", "Distortion", "Detail", "Detail Scale", "Detail Roughness", "Phase Offset"},
        {"Color", "Fac"},
    ),
    "ShaderNodeValToRGB": ({"Fac"}, {"Color", "Alpha"}),
    "ShaderNodeMapRange": (
        {"Value", "From Min", "From Max", "To Min", "To Max", "Steps", "Vector"},
        {"Result", "Vector"},
    ),
    "ShaderNodeMix": ({"Factor", "A", "B"}, {"Result"}),
    "ShaderNodeMath": ({"Value"}, {"Value"}),
    "ShaderNodeVectorMath": ({"Vector", "Scale"}, {"Vector", "Value"}),
    "ShaderNodeBump": ({"Strength", "Distance", "Filter Width", "Height", "Normal"}, {"Normal"}),
    "ShaderNodeVolumeScatter": ({"Color", "Density", "Anisotropy", "IOR", "Backscatter", "Alpha", "Diameter", "Weight"}, {"Volume"}),
    "NodeGroupInput": (None, None),
    "NodeGroupOutput": (None, None),
    "GeometryNodeCollectionInfo": ({"Collection", "Separate Children", "Reset Children"}, {"Instances"}),
    "GeometryNodeInstanceOnPoints": (
        {"Points", "Selection", "Instance", "Pick Instance", "Instance Index", "Rotation", "Scale"},
        {"Instances"},
    ),
    "GeometryNodeInputNamedAttribute": ({"Name"}, {"Attribute", "Exists"}),
}


@dataclass
class FuncSig:
    module: str
    name: str
    lineno: int
    pos_only: List[str]
    pos_or_kw: List[str]
    kw_only: List[str]
    n_pos_defaults: int
    kw_defaults: Set[str]
    has_vararg: bool
    has_kwarg: bool
    return_tuple_arity: Optional[int] = None
    return_elem_arities: Optional[List[Optional[int]]] = None


@dataclass
class ModuleInfo:
    name: str
    path: str
    tree: ast.Module
    imports: Dict[str, str] = field(default_factory=dict)          # alias -> module name
    from_imports: Dict[str, Tuple[str, str]] = field(default_factory=dict)  # local -> (mod, attr)
    funcs: Dict[str, FuncSig] = field(default_factory=dict)
    const_seq_elem_arity: Dict[str, int] = field(default_factory=dict)  # name -> tuple arity of items
    const_tuple_arity: Dict[str, int] = field(default_factory=dict)     # name -> tuple arity of value


def _extract_return_info(fn: ast.FunctionDef) -> Tuple[Optional[int], Optional[List[Optional[int]]]]:
    """Inspect top-level Return nodes inside `fn` (not nested defs) for tuple return arity."""
    arities: Set[Optional[int]] = set()
    elem_arities_list: List[List[Optional[int]]] = []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.Return):
            if isinstance(node.value, ast.Tuple):
                arities.add(len(node.value.elts))
                ea: List[Optional[int]] = []
                for e in node.value.elts:
                    if isinstance(e, ast.Tuple):
                        ea.append(len(e.elts))
                    else:
                        ea.append(None)
                elem_arities_list.append(ea)
            elif node.value is not None:
                arities.add(1)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for stmt in fn.body:
        _walk(stmt)

    if len(arities) == 1:
        ar = next(iter(arities))
        if ar is not None and ar > 1:
            return ar, elem_arities_list[0] if len(elem_arities_list) == 1 else None
        return ar, None
    return None, None


def _seq_literal_elem_arity(node: ast.AST) -> Optional[int]:
    """If `node` is a non-empty list/tuple literal of tuples all of equal length k, return k."""
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) > 0:
        lens = set()
        for e in node.elts:
            if isinstance(e, ast.Tuple):
                lens.add(len(e.elts))
            else:
                return None
        if len(lens) == 1:
            return next(iter(lens))
    if isinstance(node, ast.ListComp) and isinstance(node.elt, ast.Tuple):
        return len(node.elt.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        la = _seq_literal_elem_arity(node.left)
        ra = _seq_literal_elem_arity(node.right)
        if la is not None and la == ra:
            return la
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple"):
        if len(node.args) == 1:
            return _seq_literal_elem_arity(node.args[0])
    return None


def parse_module(mod_name: str) -> ModuleInfo:
    path = os.path.join(SRC_DIR, f"{mod_name}.py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    info = ModuleInfo(name=mod_name, path=path, tree=tree)

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                info.imports[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                info.from_imports[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.FunctionDef):
            args = node.args
            pos_only = [a.arg for a in args.posonlyargs]
            pos_or_kw = [a.arg for a in args.args]
            kw_only = [a.arg for a in args.kwonlyargs]
            kw_defaults = {
                a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None
            }
            ret_ar, ret_elem = _extract_return_info(node)
            info.funcs[node.name] = FuncSig(
                module=mod_name,
                name=node.name,
                lineno=node.lineno,
                pos_only=pos_only,
                pos_or_kw=pos_or_kw,
                kw_only=kw_only,
                n_pos_defaults=len(args.defaults),
                kw_defaults=kw_defaults,
                has_vararg=args.vararg is not None,
                has_kwarg=args.kwarg is not None,
                return_tuple_arity=ret_ar,
                return_elem_arities=ret_elem,
            )
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else (
                node.target if isinstance(node, ast.AnnAssign) else None
            )
            val = node.value
            if isinstance(target, ast.Name) and val is not None:
                ea = _seq_literal_elem_arity(val)
                if ea is not None:
                    info.const_seq_elem_arity[target.id] = ea
                elif isinstance(val, ast.Tuple):
                    info.const_tuple_arity[target.id] = len(val.elts)

    return info


def _resolve_func(
    call: ast.Call,
    mod: ModuleInfo,
    local_funcs: Dict[str, FuncSig],
    all_mods: Dict[str, ModuleInfo],
) -> Optional[FuncSig]:
    if isinstance(call.func, ast.Name):
        fn = call.func.id
        if fn in local_funcs:
            return local_funcs[fn]
        if fn in mod.funcs:
            return mod.funcs[fn]
        if fn in mod.from_imports:
            src_m, attr = mod.from_imports[fn]
            if src_m in all_mods and attr in all_mods[src_m].funcs:
                return all_mods[src_m].funcs[attr]
    elif isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        alias = call.func.value.id
        src_m = mod.imports.get(alias)
        if src_m in all_mods and call.func.attr in all_mods[src_m].funcs:
            return all_mods[src_m].funcs[call.func.attr]
    return None


def _check_call_sig(call: ast.Call, sig: FuncSig, mod_name: str, errors: List[str]) -> None:
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return
    n_pos = len(call.args)
    all_pos = sig.pos_only + sig.pos_or_kw
    max_pos = len(all_pos)
    n_req_pos = max_pos - sig.n_pos_defaults

    if not sig.has_vararg and n_pos > max_pos:
        errors.append(
            f"{mod_name}.py:{call.lineno}: call to {sig.module}.{sig.name}() passes {n_pos} "
            f"positional args (max {max_pos})"
        )
        return

    bound_pos = set(all_pos[: min(n_pos, max_pos)])
    allowed_kw = set(sig.pos_or_kw) | set(sig.kw_only)
    seen_kw: Set[str] = set()
    for kw in call.keywords:
        assert kw.arg is not None
        if kw.arg in seen_kw:
            errors.append(f"{mod_name}.py:{call.lineno}: duplicate keyword '{kw.arg}' in {sig.name}()")
        seen_kw.add(kw.arg)
        if kw.arg in bound_pos:
            errors.append(
                f"{mod_name}.py:{call.lineno}: multiple values for argument '{kw.arg}' in {sig.module}.{sig.name}()"
            )
        elif not sig.has_kwarg and kw.arg not in allowed_kw:
            errors.append(
                f"{mod_name}.py:{call.lineno}: unexpected keyword '{kw.arg}' in {sig.module}.{sig.name}()"
            )

    # Check required positional & keyword-only arguments
    for idx, pname in enumerate(all_pos):
        if idx < n_req_pos and pname not in bound_pos and pname not in seen_kw:
            errors.append(
                f"{mod_name}.py:{call.lineno}: missing required argument '{pname}' in {sig.module}.{sig.name}()"
            )
    for kname in sig.kw_only:
        if kname not in sig.kw_defaults and kname not in seen_kw:
            errors.append(
                f"{mod_name}.py:{call.lineno}: missing required kw-only argument '{kname}' in {sig.module}.{sig.name}()"
            )


def _target_tuple_len(target: ast.AST) -> Optional[int]:
    if isinstance(target, (ast.Tuple, ast.List)):
        if any(isinstance(e, ast.Starred) for e in target.elts):
            return None
        return len(target.elts)
    return None


def check_module(mod: ModuleInfo, all_mods: Dict[str, ModuleInfo], errors: List[str]) -> Tuple[int, int, int]:
    """Run all checks on `mod`. Returns (calls_checked, unpacks_checked, sockets_checked)."""
    calls_checked = 0
    unpacks_checked = 0
    sockets_checked = 0

    def _collect_local_funcs(stmts: Sequence[ast.stmt]) -> Dict[str, FuncSig]:
        lf: Dict[str, FuncSig] = {}
        for s in stmts:
            if isinstance(s, ast.FunctionDef):
                args = s.args
                ret_ar, ret_elem = _extract_return_info(s)
                lf[s.name] = FuncSig(
                    module=mod.name,
                    name=s.name,
                    lineno=s.lineno,
                    pos_only=[a.arg for a in args.posonlyargs],
                    pos_or_kw=[a.arg for a in args.args],
                    kw_only=[a.arg for a in args.kwonlyargs],
                    n_pos_defaults=len(args.defaults),
                    kw_defaults={a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None},
                    has_vararg=args.vararg is not None,
                    has_kwarg=args.kwarg is not None,
                    return_tuple_arity=ret_ar,
                    return_elem_arities=ret_elem,
                )
        return lf

    def _infer_expr_tuple_arity(
        expr: ast.AST,
        local_funcs: Dict[str, FuncSig],
        local_tuple_arity: Dict[str, int],
    ) -> Optional[int]:
        if isinstance(expr, ast.Tuple):
            return len(expr.elts)
        if isinstance(expr, ast.Name):
            if expr.id in local_tuple_arity:
                return local_tuple_arity[expr.id]
            return mod.const_tuple_arity.get(expr.id)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            src_m = mod.imports.get(expr.value.id)
            if src_m in all_mods:
                return all_mods[src_m].const_tuple_arity.get(expr.attr)
        if isinstance(expr, ast.Call):
            sig = _resolve_func(expr, mod, local_funcs, all_mods)
            if sig is not None and sig.return_tuple_arity is not None:
                return sig.return_tuple_arity
        return None

    def _infer_iter_elem_arity(
        iter_expr: ast.AST,
        local_funcs: Dict[str, FuncSig],
        local_seq_arity: Dict[str, int],
        local_tuple_arity: Dict[str, int],
    ) -> Tuple[Optional[int], Optional[str]]:
        """Return (elem_arity, warning_if_iterating_fixed_return_tuple)."""
        ea = _seq_literal_elem_arity(iter_expr)
        if ea is not None:
            return ea, None
        if isinstance(iter_expr, ast.Name):
            if iter_expr.id in local_seq_arity:
                return local_seq_arity[iter_expr.id], None
            if iter_expr.id in mod.const_seq_elem_arity:
                return mod.const_seq_elem_arity[iter_expr.id], None
            if iter_expr.id in local_tuple_arity and local_tuple_arity[iter_expr.id] > 1:
                return None, f"iterating directly over a {local_tuple_arity[iter_expr.id]}-tuple '{iter_expr.id}' (forgot to unpack?)"
            return None, None
        if isinstance(iter_expr, ast.Attribute) and isinstance(iter_expr.value, ast.Name):
            src_m = mod.imports.get(iter_expr.value.id)
            if src_m in all_mods and iter_expr.attr in all_mods[src_m].const_seq_elem_arity:
                return all_mods[src_m].const_seq_elem_arity[iter_expr.attr], None
            return None, None
        if isinstance(iter_expr, ast.Call) and isinstance(iter_expr.func, ast.Name):
            if iter_expr.func.id == "enumerate":
                return 2, None
            if iter_expr.func.id == "zip":
                return len(iter_expr.args), None
            if iter_expr.func.id in ("list", "tuple", "reversed") and len(iter_expr.args) == 1:
                return _infer_iter_elem_arity(iter_expr.args[0], local_funcs, local_seq_arity, local_tuple_arity)
        return None, None

    def _walk_scope(
        stmts: Sequence[ast.stmt],
        parent_funcs: Dict[str, FuncSig],
        fn_name: str,
    ) -> None:
        local_funcs = dict(parent_funcs)
        local_funcs.update(_collect_local_funcs(stmts))
        local_seq_arity: Dict[str, int] = {}
        local_tuple_arity: Dict[str, int] = {}
        node_types: Dict[str, str] = {}

        def _visit_expr(e: ast.AST) -> None:
            nonlocal calls_checked, unpacks_checked, sockets_checked
            if isinstance(e, ast.Call):
                sig = _resolve_func(e, mod, local_funcs, all_mods)
                if sig is not None:
                    calls_checked += 1
                    _check_call_sig(e, sig, mod.name, errors)
                # Check zero random calls in per-frame functions
                if fn_name in (
                    "apply_frame_state",
                    "apply_non_keyframed_frame_state",
                    "update_moss_island_sway",
                    "update_moss_island_lights",
                ):
                    if isinstance(e.func, ast.Attribute) and isinstance(e.func.value, ast.Name):
                        if e.func.value.id in ("random", "rng"):
                            errors.append(
                                f"{mod.name}.py:{e.lineno}: forbidden per-frame random call in {fn_name}()"
                            )
            elif isinstance(e, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
                for gen in e.generators:
                    _visit_expr(gen.iter)
                    tlen = _target_tuple_len(gen.target)
                    elem_ar, bad_iter = _infer_iter_elem_arity(
                        gen.iter, local_funcs, local_seq_arity, local_tuple_arity
                    )
                    if bad_iter and tlen is not None:
                        errors.append(f"{mod.name}.py:{e.lineno}: {bad_iter}")
                    if tlen is not None and elem_ar is not None:
                        unpacks_checked += 1
                        if tlen != elem_ar:
                            errors.append(
                                f"{mod.name}.py:{e.lineno}: comprehension unpacks {tlen} values "
                                f"from sequence of {elem_ar}-tuples"
                            )
                    for ifc in gen.ifs:
                        _visit_expr(ifc)
                _visit_expr(e.elt)
                return
            elif isinstance(e, ast.Subscript):
                # Check Blender node.inputs["SocketName"] / node.outputs["SocketName"]
                if (
                    isinstance(e.value, ast.Attribute)
                    and e.value.attr in ("inputs", "outputs")
                    and isinstance(e.value.value, ast.Name)
                    and isinstance(e.slice, ast.Constant)
                    and isinstance(e.slice.value, str)
                ):
                    nvar = e.value.value.id
                    if nvar in node_types:
                        ntype = node_types[nvar]
                        if ntype not in BLENDER_52_NODE_SOCKETS:
                            errors.append(
                                f"{mod.name}.py:{e.lineno}: unknown Blender 5.2 node type '{ntype}'"
                            )
                        else:
                            in_s, out_s = BLENDER_52_NODE_SOCKETS[ntype]
                            allowed = in_s if e.value.attr == "inputs" else out_s
                            if allowed is not None:
                                sockets_checked += 1
                                if e.slice.value not in allowed:
                                    errors.append(
                                        f"{mod.name}.py:{e.lineno}: invalid {e.value.attr} socket "
                                        f"'{e.slice.value}' on {ntype} (allowed: {sorted(allowed)})"
                                    )
            for child in ast.iter_child_nodes(e):
                _visit_expr(child)

        def _visit_stmts(body: Sequence[ast.stmt]) -> None:
            nonlocal unpacks_checked
            for st in body:
                if isinstance(st, ast.FunctionDef):
                    _walk_scope(st.body, local_funcs, st.name)
                    continue
                if isinstance(st, ast.ClassDef):
                    continue
                if isinstance(st, (ast.Assign, ast.AnnAssign)):
                    val = st.value
                    if val is not None:
                        _visit_expr(val)
                    targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                    for tgt in targets:
                        if val is None:
                            continue
                        # Track Blender nodes.new("ShaderNode...")
                        if (
                            isinstance(tgt, ast.Name)
                            and isinstance(val, ast.Call)
                            and isinstance(val.func, ast.Attribute)
                            and val.func.attr == "new"
                            and len(val.args) == 1
                            and isinstance(val.args[0], ast.Constant)
                            and isinstance(val.args[0].value, str)
                            and (
                                val.args[0].value.startswith("ShaderNode")
                                or val.args[0].value.startswith("GeometryNode")
                                or val.args[0].value.startswith("NodeGroup")
                            )
                        ):
                            node_types[tgt.id] = val.args[0].value
                            if val.args[0].value not in BLENDER_52_NODE_SOCKETS:
                                errors.append(
                                    f"{mod.name}.py:{st.lineno}: unverified Blender 5.2 node '{val.args[0].value}'"
                                )

                        # Track local sequence-of-tuples or fixed return-tuple arity
                        if isinstance(tgt, ast.Name):
                            ea = _seq_literal_elem_arity(val)
                            if ea is not None:
                                local_seq_arity[tgt.id] = ea
                                local_tuple_arity.pop(tgt.id, None)
                            else:
                                ta = _infer_expr_tuple_arity(val, local_funcs, local_tuple_arity)
                                if ta is not None:
                                    local_tuple_arity[tgt.id] = ta
                                    local_seq_arity.pop(tgt.id, None)
                        else:
                            tlen = _target_tuple_len(tgt)
                            val_ar = _infer_expr_tuple_arity(val, local_funcs, local_tuple_arity)
                            if tlen is not None and val_ar is not None:
                                unpacks_checked += 1
                                if tlen != val_ar:
                                    errors.append(
                                        f"{mod.name}.py:{st.lineno}: tuple unpack expects {tlen} values "
                                        f"but RHS returns {val_ar}"
                                    )
                    # Visit subscript targets (e.g. node.inputs["X"].default_value = ...)
                    for tgt in targets:
                        _visit_expr(tgt)
                elif isinstance(st, ast.For):
                    _visit_expr(st.iter)
                    tlen = _target_tuple_len(st.target)
                    elem_ar, bad_iter = _infer_iter_elem_arity(
                        st.iter, local_funcs, local_seq_arity, local_tuple_arity
                    )
                    if bad_iter and tlen is not None:
                        errors.append(f"{mod.name}.py:{st.lineno}: {bad_iter}")
                    if tlen is not None and elem_ar is not None:
                        unpacks_checked += 1
                        if tlen != elem_ar:
                            errors.append(
                                f"{mod.name}.py:{st.lineno}: for-loop unpacks {tlen} values "
                                f"from sequence of {elem_ar}-tuples"
                            )
                    # Also check nested enumerate((idx, (a, b, ...)))
                    if (
                        isinstance(st.iter, ast.Call)
                        and isinstance(st.iter.func, ast.Name)
                        and st.iter.func.id == "enumerate"
                        and len(st.iter.args) >= 1
                        and isinstance(st.target, (ast.Tuple, ast.List))
                        and len(st.target.elts) == 2
                    ):
                        inner_tlen = _target_tuple_len(st.target.elts[1])
                        inner_ar, _ = _infer_iter_elem_arity(
                            st.iter.args[0], local_funcs, local_seq_arity, local_tuple_arity
                        )
                        if inner_tlen is not None and inner_ar is not None:
                            unpacks_checked += 1
                            if inner_tlen != inner_ar:
                                errors.append(
                                    f"{mod.name}.py:{st.lineno}: enumerate unpacks {inner_tlen} inner values "
                                    f"from sequence of {inner_ar}-tuples"
                                )
                    _visit_stmts(st.body)
                    _visit_stmts(st.orelse)
                elif isinstance(st, ast.If):
                    _visit_expr(st.test)
                    _visit_stmts(st.body)
                    _visit_stmts(st.orelse)
                elif isinstance(st, ast.With):
                    for item in st.items:
                        _visit_expr(item.context_expr)
                    _visit_stmts(st.body)
                elif isinstance(st, ast.Try):
                    _visit_stmts(st.body)
                    for h in st.handlers:
                        _visit_stmts(h.body)
                    _visit_stmts(st.orelse)
                    _visit_stmts(st.finalbody)
                elif isinstance(st, ast.While):
                    _visit_expr(st.test)
                    _visit_stmts(st.body)
                else:
                    for child in ast.iter_child_nodes(st):
                        _visit_expr(child)

        _visit_stmts(stmts)

    _walk_scope(mod.tree.body, {}, "<module>")
    return calls_checked, unpacks_checked, sockets_checked


def main() -> int:
    all_mods = {m: parse_module(m) for m in MODULES}
    errors: List[str] = []
    tot_calls = 0
    tot_unpacks = 0
    tot_sockets = 0
    for m in MODULES:
        c, u, s = check_module(all_mods[m], all_mods, errors)
        tot_calls += c
        tot_unpacks += u
        tot_sockets += s
        print(f"[static_check] {m:<14}: calls={c:3d}, unpacks={u:3d}, sockets={s:3d}")

    if errors:
        print(f"\n[static_check] FAILED with {len(errors)} error(s):")
        for e in errors:
            print(f"  ERROR: {e}")
        return 1

    print(
        f"[static_check] PASS ({len(MODULES)} modules, {tot_calls} calls, "
        f"{tot_unpacks} tuple unpacks, {tot_sockets} Blender 5.2 node sockets verified)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
