"""Feed RIFE frames to FFmpeg as 10-bit YUV4MPEG2."""
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

RUNTIME = (Path(__file__).resolve().parent / "runtime").resolve()
PLUGINS = RUNTIME / "plugins"
SCENE_CUT = 0.13  # mean luma difference above which RIFE does not interpolate across a frame pair


def protect_lite_frames(result, original, ratio):
    import vapoursynth as vs

    # A failed Lite frame can contain patches of zeroed Y, U and V samples.
    # Sample a small grid so checking for those patches does not copy the 4K frame.
    sample = result.resize.Point(width=128, height=72)
    planes = [sample.std.ShufflePlanes(planes=plane, colorfamily=vs.GRAY) for plane in range(3)]
    planes[0] = planes[0].resize.Point(width=64, height=36)
    invalid = vs.core.std.Expr(planes, expr="x 8 <= y 8 <= and z 8 <= and 1023 0 ?")
    scores = invalid.std.PlaneStats()

    def select(n, f):
        tick = n * ratio.denominator
        if tick % ratio.numerator and f.props["PlaneStatsAverage"] >= 0.01:
            source_index = min(tick // ratio.numerator, original.num_frames - 1)
            print(f"RIFE Lite output frame {n} has zeroed color samples. Using source frame {source_index}.",
                  file=sys.stderr, flush=True)
            return original[source_index]
        return result

    return result.std.FrameEval(select, prop_src=scores, clip_src=[result, original])


# RIFE's warp coordinates need full precision in an fp16 engine. The first two lines are vsmlrt's own list:
# https://github.com/AmusementClub/vs-mlrt/issues/66#issuecomment-1791986979
FAST_PRECISION = ("/Cast_2:fp32,/Cast_3:fp32,/Cast_5:fp32,/Cast_7:fp32,/Reciprocal:fp32,/Reciprocal_1:fp32,"
                  "/Mul:fp32,/Mul_1:fp32,/Mul_8:fp32,/Mul_10:fp32,/Sub_5:fp32,/Sub_6:fp32,ONNXTRT_Broadcast_*:fp32,"
                  "fast/scaled:fp32,fast/shifted_x:fp32,fast/shifted:fp32,fast/grid:fp32,fast/grid0:fp32")


EXACT_BLEND = False  # see pair_precision
CODE_MAX = 1023  # packed frames hold 10-bit code / CODE_MAX

# Kr and Kb for each matrix the app passes to VapourSynth.
LUMA_WEIGHTS = {"709": (0.2126, 0.0722), "170m": (0.299, 0.114), "470bg": (0.299, 0.114),
                "2020ncl": (0.2627, 0.0593), "240m": (0.212, 0.087), "fcc": (0.30, 0.11)}


def pair_precision(count, exact_blend=True):
    """Layer precisions for pair_model: full precision for every sampling position, and with exact_blend for
    the warp and blend too. Sampling positions need it: in half floats a position near the right edge of a 4K
    frame is off by up to a pixel. Pixel values do not: half floats hold every 10-bit code exactly, and a blend
    lands within half a code of the full-precision one before rounding."""
    names = ["fast/cscaled", "fast/cshifted_x", "fast/cshifted", "fast/cgrid", "fast/cgrid0"]
    for i in range(count if exact_blend else 0):
        names += [f"fast/{prefix}{part}{i}" for prefix in ("", "c") for part in (
            "warped", "difference", "weighted", "frame", "tocode", "finite", "rounded", "clipped", "codes")]
    return FAST_PRECISION + "".join(f",{name}:fp32" for name in names)


def _wrap_rife(model, path, count, small_size, head, tail, input_channels, output_channels):
    """Save the RIFE network wrapped by new nodes: head() turns "input" into the network's input "small",
    tail() turns its motion ("small_flow", "small_mask") into "output". Unused network parts are dropped."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    network = onnx.load(model)
    graph = network.graph
    for item in graph.node:
        item.input[:] = ["small" if name == "input" else name for name in item.input]
        item.output[:] = ["small_output" if name == "output" else name for name in item.output]
    original = list(graph.node)
    base = len(original)

    def const(name, values, kind=np.int64):
        graph.initializer.append(numpy_helper.from_array(np.asarray(values, kind), name))
        return name

    def node(kind, inputs, outputs, **attributes):
        outputs = [outputs] if isinstance(outputs, str) else outputs
        graph.node.append(helper.make_node(kind, inputs, outputs, name="fast/" + outputs[0], **attributes))

    made = {name: item for item in original for name in item.output}
    for item in original:  # the model's reshapes assume one frame pair per call: [2, 3, h, w], [1, 8, h, w], ...
        shape = made.get(item.input[1]) if item.op_type == "Reshape" else None
        if shape is not None and shape.op_type == "Concat" and len(shape.input) == 4:
            lead = numpy_helper.to_array(made[shape.input[0]].attribute[0].t)
            shape.input[0] = const(f"fast_lead_{item.name}", lead * count)

    head(const, node)
    head_nodes = list(graph.node)[base:]
    if count > 1:
        # Every in-between frame of a call sees the same two pictures, so their encoder features are identical.
        # Encode the first copy of the pair and tile the features; the rest of the network is unchanged.
        first = next(i for i, item in enumerate(original) if item.name == "/encode/cnn0/Conv")
        last = next(i for i, item in enumerate(original) if item.name == "/encode/cnn3/ConvTranspose")
        features = original[last].output[0]
        unique = helper.make_node(
            "Slice", [original[first].input[0], const("fast_unique_start", [0]), const("fast_unique_end", [2]),
                      const("fast_unique_axis", [0])], ["fast/unique_pictures"], name="fast/unique_pictures")
        tiled = helper.make_node("Tile", ["fast/unique_features", const("fast_unique_repeats", [count, 1, 1, 1])],
                                 [features], name="fast/tiled_features")
        original[first].input[0] = "fast/unique_pictures"
        original[last].output[0] = "fast/unique_features"
        original[last + 1:last + 1] = [tiled]
        original[first:first] = [unique]

    axes = const("fast_axes", [2, 3])
    origin = const("fast_origin", [0, 0])
    small = const("fast_small", list(small_size))
    # The model pads its input on the right and bottom. Drop that margin from the motion and the blend mask.
    node("Slice", ["/Add_7_output_0", origin, small, axes], "small_flow")
    node("Slice", ["/Sigmoid_output_0", origin, small, axes], "small_mask")
    tail(const, node)

    ordered = [*head_nodes, *original, *list(graph.node)[base + len(head_nodes):]]
    needed, kept = {"output"}, []
    for item in reversed(ordered):  # drop the small-picture warp and everything else the output no longer uses
        if needed.intersection(item.output):
            kept.append(item)
            needed.update(item.input)
    del graph.node[:], graph.value_info[:], graph.input[:], graph.output[:]
    graph.node.extend(reversed(kept))
    # trtexec is given the frame size on its command line and refuses it for a model that declares one.
    graph.input.append(helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, input_channels, "height", "width"]))
    graph.output.append(helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, output_channels, "height", "width"]))
    onnx.save(network, path)
    return path


def _sampling_grid(const, node, prefix, flows, count, size, step):
    """GridSample positions [2 * count, h, w, 2] for flows [2 * count, 2, h, w] measured in small-picture pixels."""
    import numpy as np

    height, width = size
    # Sampling positions run from -1 to 1 across the picture, so a small-picture pixel is 2 / small size.
    node("Mul", [flows, step], f"{prefix}scaled")
    centers_x = np.zeros((1, 2, 1, width), np.float32)
    centers_x[0, 0, 0] = (2 * np.arange(width) + 1) / width - 1
    centers_y = np.zeros((1, 2, height, 1), np.float32)
    centers_y[0, 1, :, 0] = (2 * np.arange(height) + 1) / height - 1
    node("Add", [f"{prefix}scaled", const(f"fast_{prefix}x", centers_x, np.float32)], f"{prefix}shifted_x")
    node("Add", [f"{prefix}shifted_x", const(f"fast_{prefix}y", centers_y, np.float32)], f"{prefix}shifted")
    node("Transpose", [f"{prefix}shifted"], f"{prefix}grid", perm=[0, 2, 3, 1])
    node("Split", [f"{prefix}grid", const(f"fast_{prefix}grids", [2] * count)],
         [f"{prefix}grid{i}" for i in range(count)], axis=0)


def _upsampled_grid(const, node, prefix, flows, count, size, step):
    """GridSample positions [2 * count, h, w, 2] from small-picture flows [2 * count, 2, sh, sw].

    The flows are scaled to grid units and turned to x,y-last order while small; one linear upsample then writes
    the grid layout directly, and only the pixel centres, in full precision, are added at full size. At 4K that
    avoids two full-size passes per in-between frame over writing a channels-first field and transposing it."""
    import numpy as np

    height, width = size
    node("Mul", [flows, step], f"{prefix}scaled")
    node("Transpose", [f"{prefix}scaled"], f"{prefix}small_grid", perm=[0, 2, 3, 1])
    node("Resize", [f"{prefix}small_grid", "", "", const(f"fast_{prefix}grid_size", [2 * count, height, width, 2])],
         f"{prefix}offsets", mode="linear", coordinate_transformation_mode="half_pixel")
    centers_x = np.zeros((1, 1, width, 2), np.float32)
    centers_x[0, 0, :, 0] = (2 * np.arange(width) + 1) / width - 1
    centers_y = np.zeros((1, height, 1, 2), np.float32)
    centers_y[0, :, 0, 1] = (2 * np.arange(height) + 1) / height - 1
    node("Add", [f"{prefix}offsets", const(f"fast_{prefix}x", centers_x, np.float32)], f"{prefix}shifted_x")
    node("Add", [f"{prefix}shifted_x", const(f"fast_{prefix}y", centers_y, np.float32)], f"{prefix}grid")
    node("Split", [f"{prefix}grid", const(f"fast_{prefix}grids", [2] * count)],
         [f"{prefix}grid{i}" for i in range(count)], axis=0)


def _blend(node, prefix, pictures, grid, mask, i, each):
    """Warp both pictures of the pair to the in-between time and mix them with the blend mask."""
    node("GridSample", [pictures, grid], f"{prefix}warped{i}", mode="bilinear", padding_mode="border",
         align_corners=0)
    node("Split", [f"{prefix}warped{i}", each], [f"{prefix}before{i}", f"{prefix}after{i}"], axis=0)
    node("Sub", [f"{prefix}before{i}", f"{prefix}after{i}"], f"{prefix}difference{i}")
    node("Mul", [f"{prefix}difference{i}", mask], f"{prefix}weighted{i}")
    node("Add", [f"{prefix}after{i}", f"{prefix}weighted{i}"], f"{prefix}frame{i}")


def fast_model(model, width, height, shrink):
    """Write a RIFE variant that estimates motion on a 1/shrink-size picture and warps the full-size frames.

    Televisions interpolate this way: cheap low-resolution motion, full-resolution pixels.
    The input carries its own time plane, as RIFE's does, so vsmlrt's RIFE() can schedule any rate with it.
    """
    import numpy as np

    path = model.with_name(f"{model.stem}_fast{shrink}_anyx_{width}x{height}.onnx")
    if path.is_file():
        return path
    if width % shrink or height % shrink:
        raise ValueError(f"{width}x{height} is not divisible by {shrink}.")
    small_h, small_w = height // shrink, width // shrink

    def head(const, node):
        node("AveragePool", ["input"], "small", kernel_shape=[shrink, shrink], strides=[shrink, shrink])

    def tail(const, node):
        node("Concat", ["small_flow", "small_mask"], "small_motion", axis=1)
        node("Resize", ["small_motion", "", "", const("fast_size", [1, 5, height, width])], "motion",
             mode="linear", coordinate_transformation_mode="half_pixel")
        node("Split", ["motion", const("fast_parts", [4, 1])], ["flow", "mask"], axis=1)
        node("Reshape", ["flow", const("fast_pairs", [2, 2, height, width])], "flows")
        step = const("fast_step", np.reshape([2 / small_w, 2 / small_h], (1, 2, 1, 1)), np.float32)
        _sampling_grid(const, node, "", "flows", 1, (height, width), step)
        node("Slice", ["input", const("fast_first", [0]), const("fast_last", [6]), const("fast_channel", [1])],
             "pictures")
        node("Reshape", ["pictures", const("fast_pair", [2, 3, height, width])], "pair")
        _blend(node, "", "pair", "grid0", "mask", 0, const("fast_each", [1, 1]))
        node("Concat", ["frame0"], "output", axis=1)

    return _wrap_rife(model, path, 1, (small_h, small_w), head, tail, 7, 3)


def pair_model(model, width, height, times, matrix="709", full_range=False, shrink=2, guard=True, shared=False):
    """Write a RIFE variant that takes one frame pair as packed 10-bit YUV 4:2:0 and returns every in-between
    frame in the same layout.

    Each frame is a single plane of code values: Y on top, U and V side by side below it. With shrink 2 (the
    Fast model) motion is estimated on a half-size RGB picture made from 2x2-averaged Y and the chroma planes,
    which are already half size. With shrink 1 the network sees the full-size picture, with chroma upsampled
    as VapourSynth's Bicubic resize does it. Y is warped at full size and U and V at their own size, so chroma
    is resampled once, as in a source frame. The result is rounded to whole codes in full precision, which half
    floats then carry exactly. Compared with RGB, half as many bytes cross PCIe and the CPU does no colour
    conversion.

    With shared, the network runs once per pair, for the moment halfway between, as televisions do: each
    in-between frame scales that motion to its own time (linear motion) and moves the blend toward the nearer
    source frame. One network pass instead of one per in-between frame.
    """
    import numpy as np

    count = len(times)
    net_times = [0.5] if shared else list(times)
    net_count = len(net_times)
    path = model.with_name(f"{model.stem}_yuv{shrink}_{count + 1}x_{width}x{height}_"
                           f"{matrix}{'_full' if full_range else ''}{'' if guard else '_noguard'}{'_shared' if shared else ''}_n2.onnx")
    if path.is_file():
        return path
    if width % max(2, shrink) or height % max(2, shrink):
        raise ValueError(f"{width}x{height} is not divisible by {max(2, shrink)}.")
    chroma_h, chroma_w = height // 2, width // 2
    small_h, small_w = height // shrink, width // shrink
    # Limited or full range 10-bit codes to RGB, folded into one 1x1 convolution per frame of the pair.
    y0, y_range, c0, c_range = (0, 1023, 512, 1023) if full_range else (64, 876, 512, 896)
    kr, kb = LUMA_WEIGHTS[matrix]
    kg = 1 - kr - kb
    to_rgb = ((0, 2 * (1 - kr)), (-2 * kb * (1 - kb) / kg, -2 * kr * (1 - kr) / kg), (2 * (1 - kb), 0))
    weight = np.zeros((6, 6, 1, 1), np.float32)
    bias = np.zeros(6, np.float32)
    for frame in range(2):  # inputs: Y A, Y B, U A, U B, V A, V B; outputs: R G B of A, then of B
        for color, (from_u, from_v) in enumerate(to_rgb):
            out = 3 * frame + color
            weight[out, frame], weight[out, 2 + frame], weight[out, 4 + frame] = (
                1 / y_range, from_u / c_range, from_v / c_range)
            bias[out] = -y0 / y_range - (from_u + from_v) * c0 / c_range
    weight *= CODE_MAX  # packed frames hold code / 1023

    def head(const, node):
        planes = const("fast_plane_axes", [2, 3])
        for name, start, end in (("y", [0, 0], [height, width]),
                                 ("u", [height, 0], [height + chroma_h, chroma_w]),
                                 ("v", [height, chroma_w], [height + chroma_h, width])):
            node("Slice", ["input", const(f"fast_{name}_start", start), const(f"fast_{name}_end", end), planes], name)
        if shrink == 2:
            node("AveragePool", ["y"], "small_y", kernel_shape=[2, 2], strides=[2, 2])
            node("Concat", ["small_y", "u", "v"], "small_yuv", axis=1)
        elif shrink > 2:  # Y averaged over shrink x shrink pixels, chroma over half as many in each direction
            node("AveragePool", ["y"], "small_y", kernel_shape=[shrink, shrink], strides=[shrink, shrink])
            half = shrink // 2
            for plane in ("u", "v"):
                node("AveragePool", [plane], f"small_{plane}", kernel_shape=[half, half], strides=[half, half])
            node("Concat", ["small_y", "small_u", "small_v"], "small_yuv", axis=1)
        else:
            # Catmull-Rom like VapourSynth's Bicubic: centred between rows, on every other column (left siting).
            cubic = dict(mode="cubic", cubic_coeff_a=-0.5)
            node("Concat", ["u", "v"], "chroma", axis=1)
            node("Resize", ["chroma", "", "", const("fast_tall", [1, 4, height, chroma_w])], "tall_chroma",
                 coordinate_transformation_mode="half_pixel", **cubic)
            node("Resize", ["tall_chroma", "", "", const("fast_wide", [1, 4, height, width])], "full_chroma",
                 coordinate_transformation_mode="asymmetric", **cubic)
            node("Concat", ["y", "full_chroma"], "small_yuv", axis=1)
        node("Conv", ["small_yuv", const("fast_rgb", weight, np.float32), const("fast_rgb_bias", bias, np.float32)],
             "small_pair")
        if net_count > 1:  # one copy of the pair per in-between time
            node("Expand", ["small_pair", const("fast_batch", [net_count, 6, small_h, small_w])], "small_pairs")
        moments = np.broadcast_to(np.reshape(net_times, (net_count, 1, 1, 1)), (net_count, 1, small_h, small_w))
        node("Concat", ["small_pairs" if net_count > 1 else "small_pair", const("fast_times", moments, np.float32)],
             "small", axis=1)

    def tail(const, node):
        # Motion is measured in network pixels; a sampling grid spans -1 to 1, so one pixel is 2 / its size.
        step = const("fast_step", np.reshape([2 / small_w, 2 / small_h], (1, 2, 1, 1)), np.float32)
        each = const("fast_each", [1, 1])
        small_flow, small_mask = "small_flow", "small_mask"
        if shared:
            # Motion measured from the halfway moment, scaled to each time t: toward the earlier frame by 2t,
            # toward the later one by 2(1 - t).
            moments = np.reshape(times, (count, 1, 1, 1))
            scale = np.concatenate([2 * moments, 2 * moments, 2 * (1 - moments), 2 * (1 - moments)], axis=1)
            node("Mul", ["small_flow", const("fast_shared_scale", scale, np.float32)], "shared_flow")
            # The mask is the earlier frame's share at t = 0.5; shift its odds by (1 - t) / t for each time.
            node("Mul", ["small_mask", const("fast_shared_early", 1 - moments, np.float32)], "shared_early")
            node("Sub", [const("fast_shared_one", 1.0, np.float32), "small_mask"], "shared_rest")
            node("Mul", ["shared_rest", const("fast_shared_late", moments, np.float32)], "shared_late")
            node("Add", ["shared_early", "shared_late"], "shared_total")
            node("Div", ["shared_early", "shared_total"], "shared_mask")
            small_flow, small_mask = "shared_flow", "shared_mask"
        if shrink >= 2:
            # Y and U, V each get grids and masks upsampled from the small motion. The grids are scaled and put
            # in x,y-last order at the small size, so at full size only the upsample and the pixel centres remain.
            node("Reshape", [small_flow, const("fast_small_pairs", [2 * count, 2, small_h, small_w])],
                 "small_flows")
            for prefix, size in (("", (height, width)), ("c", (chroma_h, chroma_w))):
                _upsampled_grid(const, node, prefix, "small_flows", count, size, step)
                masks = small_mask
                if size != (small_h, small_w):
                    masks = f"{prefix}masks"
                    node("Resize", [small_mask, "", "", const(f"fast_{prefix}mask_size", [count, 1, *size])],
                         masks, mode="linear", coordinate_transformation_mode="half_pixel")
                node("Split", [masks, const(f"fast_{prefix}masks", [1] * count)],
                     [f"{prefix}mask{i}" for i in range(count)], axis=0)
        else:  # Y uses the motion as made; U and V use it averaged down to their size.
            pool = dict(kernel_shape=[2, 2], strides=[2, 2])
            node("AveragePool", [small_flow], "pooled_flow", **pool)
            node("AveragePool", [small_mask], "pooled_mask", **pool)
            node("Reshape", [small_flow, const("fast_pairs", [2 * count, 2, height, width])], "flows")
            _sampling_grid(const, node, "", "flows", count, (height, width), step)
            node("Split", [small_mask, const("fast_masks", [1] * count)], [f"mask{i}" for i in range(count)],
                 axis=0)
            node("Reshape", ["pooled_flow", const("fast_chroma_pairs", [2 * count, 2, chroma_h, chroma_w])],
                 "cflows")
            _sampling_grid(const, node, "c", "cflows", count, (chroma_h, chroma_w), step)
            node("Split", ["pooled_mask", const("fast_cmasks", [1] * count)], [f"cmask{i}" for i in range(count)],
                 axis=0)
        node("Reshape", ["y", const("fast_luma_pair", [2, 1, height, width])], "luma_pair")
        node("Concat", ["u", "v"], "chroma_planes", axis=0)
        node("Transpose", ["chroma_planes"], "chroma_pair", perm=[1, 0, 2, 3])  # [frame, U/V, h, w]
        low, high = const("fast_low", 0.0, np.float32), const("fast_high", 1023.0, np.float32)
        to_codes = const("fast_to_codes", float(CODE_MAX), np.float32)
        to_normal = const("fast_to_normal", 1 / CODE_MAX, np.float32)

        def whole_codes(prefix, i):
            node("Mul", [f"{prefix}frame{i}", to_codes], f"{prefix}tocode{i}")
            frame = f"{prefix}tocode{i}"
            if guard:
                # Lite can return NaN or infinity in fp16 on some cards. Make those samples 0, as the RGB path's
                # conversion did, so protect_lite_frames still recognises the failed frame.
                node("IsNaN", [frame], f"{prefix}nan{i}")
                node("IsInf", [frame], f"{prefix}inf{i}")
                node("Or", [f"{prefix}nan{i}", f"{prefix}inf{i}"], f"{prefix}invalid{i}")
                node("Where", [f"{prefix}invalid{i}", low, frame], f"{prefix}finite{i}")
                frame = f"{prefix}finite{i}"
            node("Round", [frame], f"{prefix}rounded{i}")
            node("Clip", [f"{prefix}rounded{i}", low, high], f"{prefix}clipped{i}")
            node("Mul", [f"{prefix}clipped{i}", to_normal], f"{prefix}codes{i}")

        for i in range(count):
            _blend(node, "", "luma_pair", f"grid{i}", f"mask{i}", i, each)
            whole_codes("", i)
            _blend(node, "c", "chroma_pair", f"cgrid{i}", f"cmask{i}", i, each)
            whole_codes("c", i)
            node("Split", [f"ccodes{i}", each], [f"cb{i}", f"cr{i}"], axis=1)
            node("Concat", [f"cb{i}", f"cr{i}"], f"chroma_row{i}", axis=3)
            node("Concat", [f"codes{i}", f"chroma_row{i}"], f"packed{i}", axis=2)
        node("Concat", [f"packed{i}" for i in range(count)], "output", axis=1)

    return _wrap_rife(model, path, net_count, (small_h, small_w), head, tail, 2, count)


def pack_yuv(clip):
    """A YUV420P10 clip as one half-float plane of code / 1023: Y on top, U and V side by side below it.

    Normalized values let unpack_yuv crop and convert each plane in one pass of the resizer, which reads
    floats as 0 to 1. Half floats carry every code / 1023 within a quarter code, so rounding restores it."""
    import vapoursynth as vs

    core = vs.core
    y, u, v = (clip.std.ShufflePlanes(plane, vs.GRAY) for plane in range(3))
    return core.std.Expr(core.std.StackVertical([y, core.std.StackHorizontal([u, v])]), f"x {CODE_MAX} /",
                         format=vs.GRAYH)


def unpack_yuv(plane, props, bits=10):
    """The YUV420P10 clip in a packed plane of whole codes / 1023, with the frame properties of props.

    bits=8 writes YUV420P8 in the same pass, for live playback: the screen shows 8 bits, and at 4K mpv's upload of
    each frame takes half as long. Codes scale by 255/1023, within a code of the 10-bit value divided by 4."""
    import vapoursynth as vs

    core = vs.core
    width, height = plane.width, plane.height * 2 // 3
    # One pass per plane: the resizer reads its region of the packed frame and writes 10-bit codes. Crops
    # would copy each plane first; at 4K that halved the frames a second the CPU could unpack.
    exact = dict(format=vs.GRAY10 if bits == 10 else vs.GRAY8, range_in_s="full", range_s="full",
                 dither_type="none" if bits == 10 else "ordered")
    planes = [plane.resize.Point(width, height, src_height=height, **exact)]
    for left in (0, width // 2):
        planes.append(plane.resize.Point(width // 2, height // 2, src_top=height, src_height=height // 2,
                                         src_left=left, src_width=width // 2, **exact))
    frame = core.std.ShufflePlanes(planes, [0, 0, 0], vs.YUV)
    # Source frame properties keep FFmpeg from seeing a colour or format change between frames.
    return core.std.CopyFrameProps(frame, props)


def interpolate_pairs(original, scores, multiplier, matrix, full_range, backend, model, shrink, packed=None,
                      bits=10, shared=False):
    """Every in-between frame of each source pair from one engine call, in packed 10-bit YUV.

    packed is original already in packed form, as the upscaling engine returns it."""
    import vapoursynth as vs
    import vsmlrt

    core = vs.core
    width, height = original.width, original.height
    times = [i / multiplier for i in range(1, multiplier)]
    lite = "lite" in Path(model).stem  # only Lite needs the guard against invalid samples
    network = pair_model(model, width, height, times, matrix, full_range, shrink, guard=lite, shared=shared)
    backend.custom_args = ["--precisionConstraints=obey",
                           "--layerPrecisions=" + pair_precision(len(times), exact_blend=EXACT_BLEND)]
    packed = pack_yuv(original) if packed is None else packed
    shown = original  # the source frames as output, in the output bit depth
    if original.format.bits_per_sample != bits:
        shown = original.resize.Point(format=vs.YUV420P8 if bits == 8 else vs.YUV420P10, dither_type="ordered")
    # vsmlrt's flexible_inference splits the frames with std.PropToClip, which reads a frame while the graph is
    # built. mpv's player hands out black stand-ins at that point and they stay cached, so take each plane from
    # its frame property with ModifyFrame, which reads nothing until a frame is requested.
    tile = (packed.width, packed.height)
    result = vsmlrt._inference(
        clips=[packed, packed[1:] + packed[-1]], network_path=str(network), overlap=(0, 0), tilesize=tile,
        backend=vsmlrt.init_backend(backend=backend, trt_opt_shapes=tile), flexible_output_prop="vsmlrt_flexible")
    carrier, shape = result["clip"], packed.std.BlankClip(keep=True)
    outputs = [shape.std.ModifyFrame(carrier, lambda n, f, i=i: f.props[f"vsmlrt_flexible{i}"])
               for i in range(result["num_planes"])]
    between = []
    for plane in outputs:
        frame = unpack_yuv(plane, original, bits)
        # Across a cut the pair has nothing in common: repeat the earlier frame and skip the engine call.
        between.append(frame.std.FrameEval(
            lambda n, f, frame=frame: shown if f.props["PlaneStatsDiff"] > SCENE_CUT else frame, prop_src=scores))
    return core.std.Interleave([shown, *between])


def lookahead(job):
    """Output frames requested ahead of the encoder."""
    # A Fast engine call returns several 4K frames at once; with fewer than 16 in flight the GPU idles.
    return max(2, round((16 if job.get("fast") else 8) * float(job.get("parallel", 1))))


def physical_memory_mb():
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    *((name, ctypes.c_ulonglong) for name in (
                        "total", "available", "total_page", "available_page", "total_virtual",
                        "available_virtual", "available_extended"))]

    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 0
    return status.total // 2**20


def cache_budget(job, width, height):
    """VapourSynth frame cache in MB.

    Each source frame is read by two RIFE pairs and by the output. If the cache evicts it in between,
    VapourSynth recomputes it and FFMS2 decodes again from the previous keyframe. The base budgets were tuned
    at 3840x1586. At 3840x2160 the 4 GB budget decoded every frame about four times and halved Lite's speed
    on an RTX 3090; 6 GB and up decoded each frame once. So grow the budget with the frame area.
    """
    scale = float(job.get("parallel", 1))
    # Fast keeps every in-between frame of a pair until all are encoded, so it starts from twice the budget.
    base = (8192 if job.get("fast") else 4096) * scale
    wanted = base * width * height / (3840 * 1600) * 1.25
    # Never below the tuned budget; above it, use at most half the RAM.
    ceiling = max(base, physical_memory_mb() / 2)
    return max(768, round(max(base, min(wanted, ceiling))))


def frames(job):
    import vapoursynth as vs

    core = vs.core
    scale = float(job.get("parallel", 1))  # the app's Parallel processing setting
    core.std.LoadPlugin(str(PLUGINS / "ffms2.dll"))
    print("Indexing the movie for frame-accurate decodingâ€¦", file=sys.stderr, flush=True)
    source = core.ffms2.Source(
        job["source"], track=job["track"], threads=8, cachefile=job["index"]
    )
    nominal_rate = Fraction(job["source_rate"])
    # FFMS2 retains exact frame count for CFR inputs. Snap tiny container FPS rounding.
    if abs(float(source.fps - nominal_rate)) > 0.02:
        raise ValueError(f"Source timing differs from its reported rate ({source.fps} vs {nominal_rate}).")
    source = source.std.AssumeFPS(fpsnum=nominal_rate.numerator, fpsden=nominal_rate.denominator)
    if job["sample_seconds"]:
        frame_count = max(2, round(job["sample_seconds"] * nominal_rate))
        source = source[:frame_count]
    if source.num_frames < 2:
        raise ValueError("The source needs at least two frames.")
    return enhance(source, job)


def enhance(source, job):
    """Cleanup, upscaling and frame generation for decoded source frames, from FFMS2 or from mpv's player."""
    import vapoursynth as vs

    core = vs.core
    scale = float(job.get("parallel", 1))  # the app's Parallel processing setting
    nominal_rate = Fraction(job["source_rate"])
    if job.get("dovi_map"):
        core.std.LoadPlugin(str(PLUGINS / "vszip.avx2.dll"))
        source = core.vszip.Tonemap(source, src_csp=3, dst_csp=1, dst_max=1000.0,
                                    dst_min=0.005, dynamic_peak_detection=False)

        def normalize_range(n, f):
            frame = f.copy()
            # R73's resize filters read _ColorRange. Tonemap writes the newer _Range.
            frame.props["_ColorRange"] = 1 - int(frame.props["_Range"])
            return frame

        source = core.std.ModifyFrame(source, clips=source, selector=normalize_range)

    matrix = job["matrix"]
    range_in = job["range"]
    chroma = job["chroma"]
    width, height = job.get("size", (source.width, source.height))
    # AI upscaling runs only when the output is bigger than the source. Cleanup then runs at the source size.
    upscaling = job.get("upscale") if width > source.width or height > source.height else None
    core.max_cache_size = cache_budget(job, width, height)
    original = source.resize.Spline36(
        width=source.width if upscaling else width, height=source.height if upscaling else height,
        format=vs.YUV420P10, matrix_in_s=matrix,
        range_in_s=range_in, range_s=range_in, chromaloc_in_s=chroma, chromaloc_s=chroma,
        dither_type="ordered",
    )
    sys.path.insert(0, str(RUNTIME))
    runtime = PLUGINS / "vsmlrt-cuda"
    os.environ["PATH"] = str(runtime) + os.pathsep + os.environ["PATH"]
    with os.add_dll_directory(str(runtime)):
        core.std.LoadPlugin(str(PLUGINS / "vstrt.dll"))

    import vsmlrt
    from vsmlrt import Backend, DPIR, DPIRModel, RIFE, RIFEModel

    vsmlrt.trtexec_path = str(runtime / "trtexec.exe")

    def trt(half_io=False):
        return Backend.TRT(fp16=True, num_streams=max(1, round(2 * scale)), workspace=2048,
                           builder_optimization_level=3, output_format=int(half_io), use_cuda_graph=half_io)

    # Clean up before RIFE so real and generated frames get the same treatment.
    if strength := job.get("deblock"):
        print("Preparing DPIR deblocking (TensorRT)...", file=sys.stderr, flush=True)
        clean = original.resize.Bicubic(format=vs.RGBS, matrix_in_s=matrix, range_in_s=range_in,
                                        chromaloc_in_s=chroma)
        pad_w, pad_h = (-clean.width) % 8, (-clean.height) % 8
        # TensorRT cannot build DPIR for a whole 4K frame in this workspace; split big frames into tiles.
        tiles = (-(-clean.width // 1920), -(-clean.height // 1088))
        clean = DPIR(clean.std.AddBorders(right=pad_w, bottom=pad_h), strength=strength,
                     tiles=None if tiles == (1, 1) else tiles,
                     model=DPIRModel.drunet_deblocking_color, backend=trt())
        original = clean.std.Crop(right=pad_w, bottom=pad_h).resize.Bicubic(
            format=vs.YUV420P10, matrix_s=matrix, range_s=range_in, chromaloc_s=chroma,
            dither_type="ordered")
    if job.get("denoise") or job.get("bm3d"):
        if not hasattr(core, "vszip"):
            core.std.LoadPlugin(str(PLUGINS / "vszip.avx2.dll"))
        if sigma := job.get("bm3d"):
            original = core.vszip.BM3D(original.resize.Point(format=vs.YUV420PS), sigma=sigma, radius=1)
            original = original.resize.Point(format=vs.YUV420P10, dither_type="ordered")
        else:
            original = core.vszip.NLMeans(original, d=1, a=2, s=4, h=job["denoise"])
    # Cut detection compares neighbouring frames; before upscaling it reads a quarter of the pixels.
    scores = core.std.PlaneStats(original, original[1:] + original[-1], plane=0)
    packed = None
    if upscaling:
        from upscale import upscale_packed

        print(f"Preparing {upscaling} upscaling to {width}x{height} (TensorRT)...", file=sys.stderr, flush=True)
        backend = trt(half_io=True)
        packed, original = upscale_packed(original, upscaling, width, height, matrix, range_in, chroma, backend,
                                          PLUGINS / "models/upscale", bits=job.get("bits", 10))
    lite_model = job.get("lite_model", False)
    model = RIFEModel.v4_25_lite if lite_model else RIFEModel.v4_25
    print(f"Preparing RIFE 4.25{' Lite' if lite_model else ''} (TensorRT)...", file=sys.stderr, flush=True)
    ratio = Fraction(job["output_rate"]) / nominal_rate
    # Fast runs the Standard model. Lite returns invalid frames in fp16 on some cards.
    base = PLUGINS / "models/rife_v2/rife_v4.25.onnx"
    shrink = job.get("fast")
    if shrink == 4 and (original.width % 4 or original.height % 4):
        shrink = 2  # quarter-size motion needs a size divisible by 4
    # Whole multipliers get every in-between frame of a pair from one call. A Fast call returns at most five
    # frames; above 6x its engine and 4K output get too big. A full-size network fills VRAM sooner, so it stops
    # at 3x. Other rates run one frame per call through vsmlrt's RIFE(). Raise the limits if VRAM allows.
    if ratio.denominator == 1 and ratio <= {None: 3, 0: 3, 2: 6, 4: 6}.get(shrink, 0):
        weights = base.with_name("rife_v4.25_lite.onnx") if lite_model else base
        result = interpolate_pairs(original, scores, int(ratio), matrix, range_in == "full", trt(half_io=True),
                                   weights, shrink or 1, packed, bits=job.get("bits", 10),
                                   shared=bool(job.get("shared")))
        return protect_lite_frames(result, original, ratio) if lite_model else result

    # Half-float frames: the engine is fp16 inside anyway, and they halve the data moved per frame.
    rgb = original.resize.Bicubic(format=vs.RGBH, matrix_in_s=matrix, range_in_s=range_in,
                                  chromaloc_in_s=chroma)

    def mark_cut(n, f):
        frame = f[0].copy()
        frame.props["_SceneChangeNext"] = int(f[1].props["PlaneStatsDiff"] > SCENE_CUT)
        return frame

    rgb = core.std.ModifyFrame(rgb, clips=[rgb, scores], selector=mark_cut)
    if ratio.denominator != 1:
        core.std.LoadPlugin(str(PLUGINS / "akarin.dll"))
    pad_w, pad_h = (-rgb.width) % 64, (-rgb.height) % 64
    padded = rgb.std.AddBorders(right=pad_w, bottom=pad_h)
    if shrink:
        fast = trt(half_io=matrix == "709")
        fast.custom_args = ["--precisionConstraints=obey", "--layerPrecisions=" + FAST_PRECISION + ",fast/warped0:fp32"]
        network = str(fast_model(base, padded.width, padded.height, shrink))
        # RIFE() keeps its fractional frame scheduling; only the network behind it changes.
        vsmlrt.RIFEMerge = lambda clipa, clipb, mask, **_: vsmlrt.inference(
            [clipa, clipb, mask], network, backend=fast)
    result = RIFE(padded, multi=ratio, model=model, backend=trt(half_io=matrix == "709"), _implementation=2)
    result = result.std.Crop(right=pad_w, bottom=pad_h)
    result = result.resize.Bicubic(format=vs.YUV420P10, matrix_s=matrix, range_s=range_in, chromaloc_s=chroma)
    if lite_model:
        result = protect_lite_frames(result, original, ratio)
    if ratio.denominator == 1:
        # Preserve the resized original frames at each integer source timestamp.
        step = int(ratio)
        result = core.std.Interleave([original, *(result[i::step] for i in range(1, step))])
    return result


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as pipe:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        output = frames(job)
        output.output(pipe, y4m=True, prefetch=lookahead(job))
