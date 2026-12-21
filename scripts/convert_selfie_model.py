#!/usr/bin/env python3
"""Convert the pinned PaddleSeg PP-HumanSegV2-Lite portrait model to .dseg v1.

Offline provenance tool, not part of application startup or the build:
  python -m pip install numpy onnx onnxruntime paddle2onnx==1.3.1
  python scripts/convert_selfie_model.py /path/to/portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip

The source is restricted to the verified Apache-2.0 PaddleSeg inference archive:
  portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip
Its 62 BatchNorms are folded into Conv weights/biases, adaptive pyramid pools
are resolved for fixed 256x144 NCHW input, no-op resizes are removed, Conv+Relu
and Conv+HardSwish patterns are fused, and Conv weights are packed as IEEE-754
binary16 while biases remain binary32.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import importlib.util
import json
import pathlib
import struct
import tempfile
import zipfile

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference
import onnxruntime as ort

SOURCE_ZIP_SHA256 = "d7b6835ce8faec098d8286a53d91eed8ad22186fae9322acc653d0a0943d4b1b"
PDMODEL_SHA256 = "ee1875b702eae345acefba6f75ec21f4b16c97e096be7f5bd770876b139bd556"
PDIPARAMS_SHA256 = "9f0dec9caaf3c105f47476cd9a8069ecc662210f69bb69161ae8a270c914aafa"
SOURCE_URL = (
    "https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2/"
    "portrait_pp_humansegv2_lite_256x144_smaller/"
    "portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip"
)
RESOURCE = pathlib.Path(__file__).resolve().parents[1]

INPUT_H = 144
INPUT_W = 256
DSEG_MAGIC = b"DSEG"
DSEG_VERSION = 1
UNUSED = 0xFFFFFFFF

OP_CONV2D = 1
OP_RELU = 2
OP_HARDSIGMOID = 3
OP_HARDSWISH = 4
OP_MUL = 5
OP_ADD = 6
OP_RESIZE_BILINEAR = 7
OP_GLOBAL_AVG_POOL = 8
OP_AVG_POOL = 9
OP_CONCAT = 10
OP_SOFTMAX_2CH = 11

ACT_NONE = 0
ACT_RELU = 1
ACT_HARDSWISH = 2


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_paddle2onnx_cpp():
    """Load paddle2onnx's standalone C++ converter binding without requiring paddlepaddle."""
    import site

    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    for root in roots:
        matches = glob.glob(str(pathlib.Path(root) / "paddle2onnx" / "paddle2onnx_cpp2py_export*.so"))
        if matches:
            spec = importlib.util.spec_from_file_location("paddle2onnx_cpp2py_export", matches[0])
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
            return module
    raise RuntimeError("Could not locate paddle2onnx_cpp2py_export shared library")


def extract_and_verify_paddle(source: pathlib.Path, workdir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    if source.is_file() and source.suffix == ".zip":
        zip_bytes = source.read_bytes()
        require(hashlib.sha256(zip_bytes).hexdigest() == SOURCE_ZIP_SHA256, "Unsupported source zip SHA256")
        with zipfile.ZipFile(source) as zf:
            zf.extractall(workdir)
        pdmodel = next(workdir.rglob("model.pdmodel"))
        pdiparams = next(workdir.rglob("model.pdiparams"))
    elif source.is_dir():
        pdmodel = source / "model.pdmodel"
        pdiparams = source / "model.pdiparams"
    else:
        raise ValueError(f"Unsupported source path: {source}")

    require(hashlib.sha256(pdmodel.read_bytes()).hexdigest() == PDMODEL_SHA256, "Unexpected model.pdmodel SHA256")
    require(hashlib.sha256(pdiparams.read_bytes()).hexdigest() == PDIPARAMS_SHA256, "Unexpected model.pdiparams SHA256")
    return pdmodel, pdiparams


def export_static_folded_onnx(pdmodel: pathlib.Path, pdiparams: pathlib.Path, workdir: pathlib.Path) -> onnx.ModelProto:
    c_p2o = load_paddle2onnx_cpp()
    raw_bytes = c_p2o.export(
        str(pdmodel),
        str(pdiparams),
        13,
        True,
        False,
        True,
        True,
        True,
        {},
        "onnxruntime",
        "",
        "",
        False,
    )
    raw_path = workdir / "raw.onnx"
    raw_path.write_bytes(raw_bytes)

    model = onnx.load(str(raw_path))
    inp = model.graph.input[0]
    for i, dim in enumerate([1, 3, INPUT_H, INPUT_W]):
        inp.type.tensor_type.shape.dim[i].ClearField("dim_param")
        inp.type.tensor_type.shape.dim[i].dim_value = dim

    # Resolve the two SPPM adaptive AveragePool layers (9x16 -> 2x2 and 9x16 -> 4x4).
    adaptive_nodes = []
    for node in model.graph.node:
        if node.op_type == "AveragePool":
            ks = [a.ints for a in node.attribute if a.name == "kernel_shape"][0]
            if ks[0] < 0:
                adaptive_nodes.append(node)
                for a in node.attribute:
                    if a.name in ("kernel_shape", "strides"):
                        a.ints[:] = [1, 1]
    require(len(adaptive_nodes) == 2, f"Expected 2 adaptive AveragePool nodes, found {len(adaptive_nodes)}")

    inferred = shape_inference.infer_shapes(model)
    vmap = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in inferred.graph.value_info
    }
    for node in adaptive_nodes:
        in_shape = vmap[node.input[0]]
        require(in_shape == [1, 112, 9, 16], f"Unexpected SPPM pool input shape {in_shape}")
        if node.output[0] == "pool2d_9.tmp_0":
            target = 2
        elif node.output[0] == "pool2d_10.tmp_0":
            target = 4
        else:
            raise ValueError(f"Unexpected adaptive pool output {node.output[0]}")
        sh, sw = in_shape[2] // target, in_shape[3] // target
        kh, kw = in_shape[2] - (target - 1) * sh, in_shape[3] - (target - 1) * sw
        for a in node.attribute:
            if a.name == "kernel_shape":
                a.ints[:] = [kh, kw]
            elif a.name == "strides":
                a.ints[:] = [sh, sw]

    static_path = workdir / "static.onnx"
    onnx.save(shape_inference.infer_shapes(model), str(static_path))

    # Fold BatchNormalization into Conv weights/biases and fold shape constants via ORT basic optimizer.
    opt_path = workdir / "folded.onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = str(opt_path)
    ort.InferenceSession(str(static_path), opts, providers=["CPUExecutionProvider"])

    folded = shape_inference.infer_shapes(onnx.load(str(opt_path)), strict_mode=True)
    onnx.checker.check_model(folded, full_check=True)
    return folded


def node_attrs(node: onnx.NodeProto) -> dict:
    attrs = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INTS:
            attrs[a.name] = tuple(a.ints)
        elif a.type == onnx.AttributeProto.INT:
            attrs[a.name] = a.i
        elif a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = float(a.f)
        elif a.type == onnx.AttributeProto.STRING:
            attrs[a.name] = a.s.decode("utf-8")
    return attrs


def build_dseg(model: onnx.ModelProto) -> tuple[bytes, dict]:
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    inits[n.output[0]] = numpy_helper.to_array(a.t)

    shapes: dict[str, list[int]] = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if dims and all(d > 0 for d in dims):
            shapes[vi.name] = dims

    # Build consumer counts for safe fusion and dead-op elimination.
    nodes = list(model.graph.node)
    consumers: dict[str, list[int]] = collections.defaultdict(list)
    for idx, n in enumerate(nodes):
        for inp in n.input:
            if inp:
                consumers[inp].append(idx)

    # First pass: build high-level IR ops, eliminating no-op Resizes and fusing:
    #   - HardSigmoid(1/6, 0.5) + Mul -> HardSwish
    #   - Conv2d + Relu / HardSwish -> fused Conv2d
    #   - Add + Relu -> fused Add
    alias: dict[str, str] = {}

    def resolve(name: str) -> str:
        while name in alias:
            name = alias[name]
        return name

    ir_ops: list[dict] = []
    skip: set[int] = set()

    for idx, n in enumerate(nodes):
        if idx in skip:
            continue
        op = n.op_type
        attrs = node_attrs(n)

        if op == "Resize":
            require(attrs.get("mode") == "linear" and attrs.get("coordinate_transformation_mode") == "half_pixel",
                    f"Unsupported Resize attrs {attrs}")
            src = resolve(n.input[0])
            dst = n.output[0]
            if shapes[src] == shapes[dst]:
                alias[dst] = src
                continue
            ir_ops.append({"kind": OP_RESIZE_BILINEAR, "ins": [src], "out": dst})

        elif op == "Conv":
            src = resolve(n.input[0])
            dst = n.output[0]
            w = inits[n.input[1]].astype(np.float32)
            b = inits[n.input[2]].astype(np.float32) if len(n.input) >= 3 and n.input[2] else np.zeros(w.shape[0], dtype=np.float32)
            require(np.isfinite(w).all() and np.isfinite(b).all(), f"Non-finite Conv weights in {n.name}")
            kh, kw = attrs["kernel_shape"]
            sh, sw = attrs.get("strides", (1, 1))
            dil = attrs.get("dilations", (1, 1))
            require(dil == (1, 1), f"Unsupported dilation {dil}")
            groups = attrs.get("group", 1)
            if "pads" in attrs:
                pad_t, pad_l, pad_b, pad_r = attrs["pads"]
            else:
                require(attrs.get("auto_pad") == "SAME_UPPER", f"Unsupported auto_pad {attrs}")
                in_sh = shapes[src]
                out_sh = shapes[dst]
                ph = max(0, (out_sh[2] - 1) * sh + kh - in_sh[2])
                pw = max(0, (out_sh[3] - 1) * sw + kw - in_sh[3])
                pad_t, pad_b = ph // 2, ph - ph // 2
                pad_l, pad_r = pw // 2, pw - pw // 2

            fuse_act = ACT_NONE
            # Check Conv -> Relu fusion
            c_list = consumers[dst]
            if len(c_list) == 1 and nodes[c_list[0]].op_type == "Relu":
                fuse_act = ACT_RELU
                skip.add(c_list[0])
                dst = nodes[c_list[0]].output[0]
            # Check Conv -> (HardSigmoid(1/6, 0.5) & Mul) -> HardSwish fusion
            elif len(c_list) == 2:
                n_a, n_b = nodes[c_list[0]], nodes[c_list[1]]
                if n_a.op_type == "HardSigmoid" and n_b.op_type == "Mul":
                    hs_idx, mul_idx = c_list[0], c_list[1]
                elif n_b.op_type == "HardSigmoid" and n_a.op_type == "Mul":
                    hs_idx, mul_idx = c_list[1], c_list[0]
                else:
                    hs_idx = mul_idx = -1
                if hs_idx >= 0:
                    hs_n, mul_n = nodes[hs_idx], nodes[mul_idx]
                    hs_a = node_attrs(hs_n)
                    if (
                        abs(hs_a.get("alpha", 0.0) - 1.0 / 6.0) < 1e-4
                        and abs(hs_a.get("beta", 0.0) - 0.5) < 1e-4
                        and set(mul_n.input) == {dst, hs_n.output[0]}
                        and len(consumers[hs_n.output[0]]) == 1
                    ):
                        fuse_act = ACT_HARDSWISH
                        skip.add(hs_idx)
                        skip.add(mul_idx)
                        dst = mul_n.output[0]

            ir_ops.append({
                "kind": OP_CONV2D,
                "ins": [src],
                "out": dst,
                "w": w,
                "b": b,
                "kh": kh,
                "kw": kw,
                "sh": sh,
                "sw": sw,
                "pads": (pad_t, pad_l, pad_b, pad_r),
                "groups": groups,
                "fuse_act": fuse_act,
            })

        elif op == "Relu":
            ir_ops.append({"kind": OP_RELU, "ins": [resolve(n.input[0])], "out": n.output[0]})

        elif op == "HardSigmoid":
            src = resolve(n.input[0])
            dst = n.output[0]
            alpha = attrs.get("alpha", 0.2)
            beta = attrs.get("beta", 0.5)
            # Check standalone HardSigmoid + Mul -> HardSwish
            c_list = consumers[dst]
            if (
                len(c_list) == 1
                and nodes[c_list[0]].op_type == "Mul"
                and abs(alpha - 1.0 / 6.0) < 1e-4
                and abs(beta - 0.5) < 1e-4
                and set(resolve(x) for x in nodes[c_list[0]].input) == {src, dst}
            ):
                skip.add(c_list[0])
                ir_ops.append({"kind": OP_HARDSWISH, "ins": [src], "out": nodes[c_list[0]].output[0]})
            else:
                ir_ops.append({"kind": OP_HARDSIGMOID, "ins": [src], "out": dst, "param0": alpha, "param1": beta})

        elif op == "Mul":
            in0, in1 = resolve(n.input[0]), resolve(n.input[1])
            s0, s1 = shapes[in0], shapes[in1]
            # Normalize broadcast order so in0 is [1,C,H,W] and in1 is [1,C,1,1] (or equal)
            if s0[2] == 1 and s0[3] == 1 and (s1[2] > 1 or s1[3] > 1):
                in0, in1 = in1, in0
            ir_ops.append({"kind": OP_MUL, "ins": [in0, in1], "out": n.output[0]})

        elif op == "Add":
            in0, in1 = resolve(n.input[0]), resolve(n.input[1])
            dst = n.output[0]
            fuse_act = ACT_NONE
            c_list = consumers[dst]
            if len(c_list) == 1 and nodes[c_list[0]].op_type == "Relu":
                fuse_act = ACT_RELU
                skip.add(c_list[0])
                dst = nodes[c_list[0]].output[0]
            ir_ops.append({"kind": OP_ADD, "ins": [in0, in1], "out": dst, "fuse_act": fuse_act})

        elif op == "GlobalAveragePool":
            ir_ops.append({"kind": OP_GLOBAL_AVG_POOL, "ins": [resolve(n.input[0])], "out": n.output[0]})

        elif op == "AveragePool":
            kh, kw = attrs["kernel_shape"]
            sh, sw = attrs["strides"]
            require(attrs.get("pads", (0, 0, 0, 0)) == (0, 0, 0, 0), f"Unsupported AvgPool pads {attrs}")
            ir_ops.append({"kind": OP_AVG_POOL, "ins": [resolve(n.input[0])], "out": n.output[0],
                           "kh": kh, "kw": kw, "sh": sh, "sw": sw})

        elif op == "Concat":
            require(attrs.get("axis") == 1 and len(n.input) in (2, 3), f"Unsupported Concat {attrs} len={len(n.input)}")
            ir_ops.append({"kind": OP_CONCAT, "ins": [resolve(x) for x in n.input], "out": n.output[0]})

        elif op == "Softmax":
            require(attrs.get("axis") == 1, f"Unsupported Softmax axis {attrs}")
            src = resolve(n.input[0])
            require(shapes[src] == [1, 2, INPUT_H, INPUT_W], f"Unexpected Softmax shape {shapes[src]}")
            dst = n.output[0]
            # Output person probability channel [1, 1, H, W] directly
            shapes[dst] = [1, 1, INPUT_H, INPUT_W]
            ir_ops.append({"kind": OP_SOFTMAX_2CH, "ins": [src], "out": dst})

        else:
            raise ValueError(f"Unsupported ONNX operator: {op}")

    # Assign sequential tensor IDs starting with graph input = 0
    input_name = model.graph.input[0].name
    output_name = model.graph.output[0].name
    tensor_ids: dict[str, int] = {input_name: 0}
    tensor_shapes: list[tuple[int, int, int]] = [(3, INPUT_H, INPUT_W)]

    def get_tid(name: str) -> int:
        if name not in tensor_ids:
            sh = shapes[name]
            require(len(sh) == 4 and sh[0] == 1, f"Expected NCHW N=1 tensor {name}: {sh}")
            tensor_ids[name] = len(tensor_shapes)
            tensor_shapes.append((sh[1], sh[2], sh[3]))
        return tensor_ids[name]

    for op_d in ir_ops:
        op_d["in_ids"] = [get_tid(x) for x in op_d["ins"]]
        op_d["out_id"] = get_tid(op_d["out"])
    output_tid = get_tid(output_name)
    require(tensor_shapes[output_tid] == (1, INPUT_H, INPUT_W), "Output tensor must be 1x144x256")

    # Liveness-based slot allocation so peak activation memory stays minimal.
    num_tensors = len(tensor_shapes)
    last_use = [-1] * num_tensors
    last_use[output_tid] = len(ir_ops)
    for op_idx, op_d in enumerate(ir_ops):
        for tid in op_d["in_ids"]:
            last_use[tid] = max(last_use[tid], op_idx)

    tensor_slots = [-1] * num_tensors
    # Slot 0 is dedicated to graph input, and slot 1 is dedicated to graph output.
    tensor_slots[0] = 0
    tensor_slots[output_tid] = 1
    slot_free_after: dict[int, int] = {0: last_use[0], 1: len(ir_ops)}
    slot_max_elems: dict[int, int] = {
        0: 3 * INPUT_H * INPUT_W,
        1: 1 * INPUT_H * INPUT_W,
    }
    next_slot = 2

    for op_idx, op_d in enumerate(ir_ops):
        out_id = op_d["out_id"]
        if tensor_slots[out_id] != -1:
            continue
        elems = tensor_shapes[out_id][0] * tensor_shapes[out_id][1] * tensor_shapes[out_id][2]
        in_slots = {tensor_slots[tid] for tid in op_d["in_ids"]}
        # Find a reusable slot whose previous occupant died strictly before this op (and isn't an input slot of this op).
        best_slot = None
        best_waste = None
        for s, free_at in slot_free_after.items():
            if s in (0, 1) or s in in_slots:
                continue
            if free_at < op_idx:
                waste = abs(slot_max_elems[s] - elems)
                if best_slot is None or waste < best_waste:
                    best_slot = s
                    best_waste = waste
        if best_slot is None:
            best_slot = next_slot
            next_slot += 1
            slot_max_elems[best_slot] = elems
        else:
            slot_max_elems[best_slot] = max(slot_max_elems[best_slot], elems)
        tensor_slots[out_id] = best_slot
        slot_free_after[best_slot] = max(last_use[out_id], op_idx)

    # Pack FP16 weights and FP32 biases
    f16_chunks: list[np.ndarray] = []
    f32_chunks: list[np.ndarray] = []
    f16_cursor = 0
    f32_cursor = 0
    op_records = bytearray()

    for op_d in ir_ops:
        kind = op_d["kind"]
        fuse_act = op_d.get("fuse_act", ACT_NONE)
        kh = op_d.get("kh", 0)
        kw = op_d.get("kw", 0)
        sh = op_d.get("sh", 0)
        sw = op_d.get("sw", 0)
        pad_t, pad_l, pad_b, pad_r = op_d.get("pads", (0, 0, 0, 0))
        groups = op_d.get("groups", 0)
        ins = op_d["in_ids"]
        in0 = ins[0] if len(ins) > 0 else UNUSED
        in1 = ins[1] if len(ins) > 1 else UNUSED
        in2 = ins[2] if len(ins) > 2 else UNUSED
        out_id = op_d["out_id"]
        w_off = w_cnt = b_off = b_cnt = 0
        if kind == OP_CONV2D:
            w16 = np.ascontiguousarray(op_d["w"].astype("<f2")).view("<u2").ravel()
            require(np.isfinite(w16.view("<f2")).all(), "FP16 conversion produced non-finite weights")
            b32 = np.ascontiguousarray(op_d["b"].astype("<f4")).ravel()
            w_off, w_cnt = f16_cursor, int(w16.size)
            b_off, b_cnt = f32_cursor, int(b32.size)
            f16_chunks.append(w16)
            f32_chunks.append(b32)
            f16_cursor += w_cnt
            f32_cursor += b_cnt
        param0 = float(op_d.get("param0", 0.0))
        param1 = float(op_d.get("param1", 0.0))
        op_records += struct.pack(
            "<10BH8I2f",
            kind,
            fuse_act,
            kh,
            kw,
            sh,
            sw,
            pad_t,
            pad_l,
            pad_b,
            pad_r,
            groups,
            in0,
            in1,
            in2,
            out_id,
            w_off,
            w_cnt,
            b_off,
            b_cnt,
            param0,
            param1,
        )

    assert len(op_records) == len(ir_ops) * 52

    header = struct.pack(
        "<4s9I",
        DSEG_MAGIC,
        DSEG_VERSION,
        INPUT_W,
        INPUT_H,
        num_tensors,
        next_slot,
        len(ir_ops),
        f16_cursor,
        f32_cursor,
        output_tid,
    )
    assert len(header) == 40

    tensor_table = bytearray()
    for tid in range(num_tensors):
        c, h, w = tensor_shapes[tid]
        tensor_table += struct.pack("<4I", tensor_slots[tid], c, h, w)

    f16_bytes = np.concatenate(f16_chunks).tobytes() if f16_chunks else b""
    f32_bytes = np.concatenate(f32_chunks).tobytes() if f32_chunks else b""
    blob = bytes(header) + bytes(tensor_table) + bytes(op_records) + f16_bytes + f32_bytes

    op_counts = collections.Counter(op_d["kind"] for op_d in ir_ops)
    stats = {
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "num_tensors": num_tensors,
        "num_slots": next_slot,
        "peak_arena_bytes": sum(slot_max_elems.values()) * 4,
        "num_ops": len(ir_ops),
        "f16_weights": f16_cursor,
        "f32_biases": f32_cursor,
        "op_counts": dict(op_counts),
    }
    return blob, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path,
                        help="Path to portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip or extracted dir")
    parser.add_argument("--output", type=pathlib.Path,
                        default=RESOURCE / "portrait_pp_humansegv2_lite.dseg")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing differing output file")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        workdir = pathlib.Path(td)
        pdmodel, pdiparams = extract_and_verify_paddle(args.source, workdir)
        folded = export_static_folded_onnx(pdmodel, pdiparams, workdir)
        content, stats = build_dseg(folded)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and args.output.read_bytes() != content and not args.force:
        raise ValueError("Output differs from existing file; pass --force or remove it explicitly")
    args.output.write_bytes(content)
    stats["output"] = str(args.output)
    stats["source_zip_sha256"] = SOURCE_ZIP_SHA256
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
