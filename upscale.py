"""AI super resolution for live-action film, as ONNX networks for TensorRT.

- Realtime: PULSE fast by Philip Hofmann (MIT, trained on CC0 images), a 162K-parameter 2x network of 32-channel
  convolutions and ReLU over a fixed upsampled base, trained with a pixel loss only. Its 16 middle convolutions
  run in INT8 (see int8_model): 9.7 ms per frame from 1920x956 to 3840x1912 on an RTX 3090, against 12.4 ms in
  half floats and 51 ms for Film, at the same VMAF. https://huggingface.co/Phips/PULSE
- Film and Restore use the Compact architecture (SRVGGNetCompact): 3x3 convolutions of 64 channels at the input
  size, each followed by PReLU, then a pixel shuffle added to a nearest-neighbour copy of the input.
- Film: 2xBHI_small_compact_pretrain by Philip Hofmann (CC BY 4.0), 16 convolutions at 2x. It was trained only
  with pixel losses (L1 and MS-SSIM) on clean downscaled photographs, so it sharpens without inventing texture;
  a 1080p film release is itself a downscale of the master. https://github.com/Phhofm/models
- Restore: Real-ESRGAN's realesr-general-x4v3 and realesr-general-wdn-x4v3 by Xintao Wang (BSD-3-Clause), blended
  half and half as Real-ESRGAN's default denoise strength does. 32 convolutions at 4x, GAN-trained to repair
  real-world damage; for 2x the engine averages each 2x2 block of the 4x output. https://github.com/xinntao/Real-ESRGAN

On a 3832x1908 film scene downscaled to half size and encoded at 8 Mb/s, 4K VMAF against the real frames was
94.61 for Film, 94.30 for a Spline36 resize, 94.02 for Realtime and 90.56 for Restore, which removes grain and
fine texture. Realtime and Film both keep the texture; Realtime is a little softer.

The weights ship as PyTorch checkpoints. torch is not part of the runtime, so a checkpoint is read here with a
restricted unpickler that only rebuilds tensors and dictionaries; it never imports or runs other code.
"""
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

PULSE = "https://huggingface.co/Phips/PULSE/resolve/main/onnx"
ESRGAN = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0"
# Checkpoints: file name -> (download URL, SHA-256)
CHECKPOINTS = {
    "2xBHI_small_compact_pretrain.pth": (
        "https://github.com/Phhofm/models/releases/download/2xBHI_small_compact_pretrain/"
        "2xBHI_small_compact_pretrain.pth", "17135b91d28e6e11583c96ec6d0d8e05f89a1c7dc0906234ff16a43d633f9ddc"),
    "realesr-general-x4v3.pth": (
        f"{ESRGAN}/realesr-general-x4v3.pth", "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"),
    "realesr-general-wdn-x4v3.pth": (
        f"{ESRGAN}/realesr-general-wdn-x4v3.pth", "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca"),
    "2x_pulse_fast.onnx": (
        f"{PULSE}/2x_pulse_fast.onnx", "66c8905a7671901623a1f74333a259c39e4b6238069b1fc2c64036672d8421fc"),
}
# Upscaling setting -> a 2x ONNX network, or {checkpoint: blend weight}. Blending interpolates the weights of two
# trainings of one network: general cleans up, general-wdn keeps texture.
# INT8 ranges for a network's body convolutions (see int8_model): the 99.99th percentile of each input's absolute
# value over 48 crops of 16 frames, at 1080p, from four web films (Hercules 1997, Runner, Teenage Sex and Death at
# Camp Miasma, You Can See Everything), taken with calibrate().
INT8_RANGES = {
    "2x_pulse_fast.onnx": {
        "conv2d_1": 0.5802, "relu": 0.4611, "add_32": 0.4815, "relu_1": 0.6898, "add_53": 0.4141, "relu_2": 0.4452,
        "add_74": 0.4181, "relu_3": 0.3918, "add_95": 0.4468, "relu_4": 0.3924, "add_116": 0.4591,
        "relu_5": 0.4966, "add_137": 0.5674, "relu_6": 0.5417, "add_158": 0.7251, "relu_7": 0.8546},
}
MODELS = {
    "Realtime": "2x_pulse_fast.onnx",
    "Film": {"2xBHI_small_compact_pretrain.pth": 1.0},
    "Restore": {"realesr-general-x4v3.pth": 0.5, "realesr-general-wdn-x4v3.pth": 0.5},
}


def read_checkpoint(path):
    """The tensors of a PyTorch zip checkpoint as float32 numpy arrays, by name."""
    import numpy as np

    kinds = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64}

    with zipfile.ZipFile(path) as archive:
        root = archive.namelist()[0].split("/")[0]

        def rebuild_tensor(storage, offset, size, stride, *_):
            if not size:
                return storage[offset:offset + 1].reshape(())
            item = storage.itemsize
            return np.lib.stride_tricks.as_strided(
                storage[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)).copy()

        class Checkpoint(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return rebuild_tensor
                if (module, name) == ("torch._utils", "_rebuild_parameter"):
                    return lambda data, *_: data
                if (module, name) == ("collections", "OrderedDict"):
                    return OrderedDict
                if module == "torch" and name in kinds:
                    return name
                raise pickle.UnpicklingError(f"Unexpected object in checkpoint: {module}.{name}")

            def persistent_load(self, pid):
                _, kind, key, _location, _count = pid
                data = archive.read(f"{root}/data/{key}")
                return np.frombuffer(data, dtype=kinds[kind])

        with archive.open(f"{root}/data.pkl") as data:
            state = Checkpoint(data).load()
    for key in ("params_ema", "params"):
        if isinstance(state.get(key), dict):
            state = state[key]
            break
    return {name: np.asarray(value, np.float32) for name, value in state.items()}


def input_size(source, target):
    """The picture size the 2x engine runs on. Up to 2x that is the source size, and the engine's output is
    resized down to the target. Beyond 2x the source is first resized to about half the target."""
    if target[0] <= 2 * source[0] and target[1] <= 2 * source[1]:
        return source
    return tuple(2 * -(-side // 4) for side in target)  # half the target, rounded up to even for 4:2:0


def model_files(mode):
    """The downloaded files a setting needs."""
    model = MODELS[mode]
    return [model] if isinstance(model, str) else list(model)


def rgb_network(mode, folder):
    """A 2x network from RGB in 0-1 to RGB, written from the checkpoints on first use."""
    if not all((Path(folder) / name).is_file() for name in model_files(mode)):
        raise FileNotFoundError("Run Set Up RIFE.cmd to install the upscaling models.")
    model = MODELS[mode]
    if isinstance(model, str):
        if model not in INT8_RANGES:
            return Path(folder) / model
        network = Path(folder) / f"{Path(model).stem}_int8.onnx"
        if not network.is_file():
            int8_model(Path(folder) / model, network, INT8_RANGES[model])
        return network
    blend = {Path(folder) / name: weight for name, weight in model.items()}
    network = Path(folder) / ("+".join(f"{path.stem}@{weight:g}" for path, weight in blend.items()) + "_2x.onnx")
    if not network.is_file():
        compact_model(blend, network, 2)
    return network


def body_convolutions(model):
    """The square convolutions between a network's first and last layer, which INT8 can run."""
    from onnx import numpy_helper

    weights = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    return [node for node in model.graph.node if node.op_type == "Conv" and node.input[1] in weights
            and weights[node.input[1]].shape[0] == weights[node.input[1]].shape[1] > 3]


def int8_model(rgb_model, path, ranges):
    """Write rgb_model with its body convolutions in INT8: each input scaled by its calibrated range (largest
    absolute value), each weight per output channel. TensorRT reads the quantize and dequantize pairs and runs
    those convolutions on INT8 tensor cores; everything else stays in half floats. INT8 halves the bytes the
    32-channel layers move, and the upscaler is limited by memory traffic rather than arithmetic."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(rgb_model)
    graph = model.graph
    weights = {item.name: item for item in graph.initializer}
    dequantized = {}  # quantized tensor -> its dequantized copy
    zero = numpy_helper.from_array(np.int8(0), "int8_zero")
    graph.initializer.append(zero)
    nodes = []
    for node in graph.node:
        if node in body_convolutions(model):
            source, weight = node.input[0], numpy_helper.to_array(weights[node.input[1]])
            scale = np.float32(ranges[source] / 127)
            graph.initializer.append(numpy_helper.from_array(scale, f"int8/{node.name}/x_scale"))
            nodes += [helper.make_node("QuantizeLinear", [source, f"int8/{node.name}/x_scale", "int8_zero"],
                                       [f"int8/{node.name}/xq"], name=f"int8/{node.name}/quantize"),
                      helper.make_node("DequantizeLinear", [f"int8/{node.name}/xq", f"int8/{node.name}/x_scale",
                                                            "int8_zero"], [f"int8/{node.name}/x"],
                                       name=f"int8/{node.name}/dequantize")]
            channel = np.abs(weight).reshape(weight.shape[0], -1).max(axis=1) / 127
            channel = np.maximum(channel, 1e-12).astype(np.float32)
            codes = np.clip(np.round(weight / channel[:, None, None, None]), -127, 127).astype(np.int8)
            graph.initializer.extend([numpy_helper.from_array(codes, f"int8/{node.name}/w"),
                                      numpy_helper.from_array(channel, f"int8/{node.name}/w_scale"),
                                      numpy_helper.from_array(np.zeros(len(channel), np.int8),
                                                              f"int8/{node.name}/w_zero")])
            nodes.append(helper.make_node("DequantizeLinear", [f"int8/{node.name}/w", f"int8/{node.name}/w_scale",
                                                               f"int8/{node.name}/w_zero"],
                                          [f"int8/{node.name}/weight"], name=f"int8/{node.name}/weights", axis=0))
            dequantized[source] = f"int8/{node.name}/x"
            node.input[0], node.input[1] = f"int8/{node.name}/x", f"int8/{node.name}/weight"
        nodes.append(node)
    # Residual additions read the same dequantized tensor as the convolution they skip over. TensorRT then keeps
    # the residual stream in INT8 and writes each convolution's sum in INT8 instead of quantizing it again.
    for node in nodes:
        if node.op_type == "Add":
            node.input[:] = [dequantized.get(name, name) for name in node.input]
    del graph.node[:]
    graph.node.extend(nodes)
    used = {name for node in graph.node for name in node.input}
    kept = [item for item in graph.initializer if item.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return Path(path)


def calibrate(rgb_model, pictures, percentile=99.99):
    """The range of each body convolution's input over RGB pictures [1, 3, h, w] in 0-1: the percentile of
    absolute values, so a few outliers do not coarsen every step."""
    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = onnx.load(rgb_model)
    names = [node.input[0] for node in body_convolutions(model)]
    run = ReferenceEvaluator(model)
    samples = {name: [] for name in names}
    for picture in pictures:
        for name, value in zip(names, run.run(names, {"input": picture})):
            samples[name].append(np.abs(value).ravel()[::7])
    return {name: float(np.percentile(np.concatenate(values), percentile)) for name, values in samples.items()}


PACKED_PRECISION = "yuv/*:fp32"  # the conversion back to whole 10-bit codes runs in full precision


def packed_network(rgb_model, path, size, target, matrix="709", full_range=False, chroma="left", canvas=None):
    """Wrap a 2x RGB network so it takes and returns packed 10-bit YUV 4:2:0 (see render.pack_yuv).

    The input is size (width, height), the output target. With canvas (width, height) the input frame is that
    big and the picture sits in its top-left corner: vs-mlrt needs the output to be a whole multiple of the
    input, which a 1.33x upscale such as 1080p to 1440p is not. Chroma is upsampled as VapourSynth's Bicubic does,
    the network runs on RGB in 0-1, its output is resized to target if needed, converted back to Y, U and V,
    the chroma is averaged down at its siting, and every sample is rounded to a whole code. The frame crosses
    PCIe at a quarter of the RGB half-float size and the CPU does no colour conversion.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, compose, helper, numpy_helper

    from render import LUMA_WEIGHTS

    width, height = size
    out_w, out_h = target
    if width % 2 or height % 2 or out_w % 2 or out_h % 2:
        raise ValueError("Packed 4:2:0 frames need even sizes.")
    network = compose.add_prefix(onnx.load(rgb_model), "sr/")
    graph = network.graph
    rgb_in, rgb_out = graph.input[0].name, graph.output[0].name
    y0, y_range, c0, c_range = (0, 1023, 512, 1023) if full_range else (64, 876, 512, 896)
    kr, kb = LUMA_WEIGHTS[matrix]
    kg = 1 - kr - kb
    nodes = []

    def const(name, values, kind=np.float32):
        graph.initializer.append(numpy_helper.from_array(np.asarray(values, kind), name))
        return name

    def node(kind, inputs, output, prefix="rgb/", **attributes):
        nodes.append(helper.make_node(kind, inputs, [prefix + output], name=prefix + output, **attributes))
        return prefix + output

    # Packed codes to RGB.
    axes = const("rgb/axes", [2, 3], np.int64)
    planes = {}
    canvas_w, canvas_h = canvas or size
    for name, start, end in (("y", [0, 0], [height, width]),
                             ("u", [canvas_h, 0], [canvas_h + height // 2, width // 2]),
                             ("v", [canvas_h, canvas_w // 2], [canvas_h + height // 2, canvas_w // 2 + width // 2])):
        planes[name] = node("Slice", ["input", const(f"rgb/{name}0", start, np.int64),
                                      const(f"rgb/{name}1", end, np.int64), axes], name)
    cubic = dict(mode="cubic", cubic_coeff_a=-0.5)
    uv = node("Concat", [planes["u"], planes["v"]], "uv", axis=1)
    centred = chroma in ("left", "center")  # vertical siting between rows; otherwise on the top row
    tall = node("Resize", [uv, "", "", const("rgb/tall", [1, 2, height, width // 2], np.int64)], "tall_uv",
                coordinate_transformation_mode="half_pixel" if centred else "asymmetric", **cubic)
    cosited = chroma in ("left", "top_left", "bottom_left")  # horizontal siting on even columns
    full = node("Resize", [tall, "", "", const("rgb/wide", [1, 2, height, width], np.int64)], "full_uv",
                coordinate_transformation_mode="asymmetric" if cosited else "half_pixel", **cubic)
    yuv = node("Concat", [planes["y"], full], "yuv", axis=1)
    to_rgb = np.array([[1, 0, 2 * (1 - kr)],
                       [1, -2 * kb * (1 - kb) / kg, -2 * kr * (1 - kr) / kg],
                       [1, 2 * (1 - kb), 0]]) / [y_range, c_range, c_range]
    bias = -to_rgb @ [y0, c0, c0]
    # The input holds code / 1023 (render.pack_yuv), so the weights take the factor back.
    node("Conv", [yuv, const("rgb/m", (to_rgb * 1023).reshape(3, 3, 1, 1)), const("rgb/b", bias)], "picture")
    nodes[-1].output[0] = rgb_in

    # RGB back to packed codes.
    picture = rgb_out
    rgb_shape = (2 * height, 2 * width)
    if rgb_shape != (out_h, out_w):
        picture = node("Resize", [picture, "", "", const("yuv/size", [1, 3, out_h, out_w], np.int64)], "resized",
                       prefix="yuv/", coordinate_transformation_mode="half_pixel", **cubic)
    luma = np.array([kr, kg, kb])
    to_yuv = np.stack([luma * y_range, (np.array([0, 0, 1]) - luma) / (2 * (1 - kb)) * c_range,
                       (np.array([1, 0, 0]) - luma) / (2 * (1 - kr)) * c_range])
    codes = node("Conv", [picture, const("yuv/m", to_yuv.reshape(3, 3, 1, 1)), const("yuv/b", [y0, c0, c0])],
                 "codes", prefix="yuv/")
    y, uv = (f"yuv/{name}" for name in ("y_full", "uv_full"))
    nodes.append(helper.make_node("Split", [codes, const("yuv/parts", [1, 2], np.int64)], [y, uv],
                                  name="yuv/split", axis=1))
    # Each chroma sample averages the full-size samples around its position: [1 2 1] / 4 where it sits on a
    # row or column, [1 1] / 2 where it sits between two.
    taps_x = [0.25, 0.5, 0.25] if cosited else [0.5, 0.5]
    taps_y = [0.5, 0.5] if centred else [0.25, 0.5, 0.25]
    kernel = np.outer(taps_y, taps_x)
    pads = [0, 0, 0 if centred else 1, 1 if cosited else 0, 0, 0, 0, 0]  # top and left edge for 3-tap axes
    padded = node("Pad", [uv, const("yuv/pads", pads, np.int64)], "uv_padded", prefix="yuv/", mode="edge")
    small = node("Conv", [padded, const("yuv/k", np.stack([kernel[None]] * 2))], "uv_small", prefix="yuv/",
                 group=2, strides=[2, 2], kernel_shape=list(kernel.shape))
    low, high = const("yuv/low", 0.0), const("yuv/high", 1023.0)
    finals = []
    for name, value in (("y", y), ("uv", small)):
        rounded = node("Round", [value], f"{name}_rounded", prefix="yuv/")
        clipped = node("Clip", [rounded, low, high], f"{name}_codes", prefix="yuv/")
        finals.append(node("Mul", [clipped, const(f"yuv/{name}_scale", 1 / 1023)], f"{name}_normal",
                           prefix="yuv/"))
    u, v = "yuv/u", "yuv/v"
    nodes.append(helper.make_node("Split", [finals[1], const("yuv/halves", [1, 1], np.int64)], [u, v],
                                  name="yuv/uv_split", axis=1))
    row = node("Concat", [u, v], "chroma_row", prefix="yuv/", axis=3)
    node("Concat", [finals[0], row], "packed", prefix="yuv/", axis=2)
    nodes[-1].output[0] = "output"

    head = [n for n in nodes if n.name.startswith("rgb/")]
    tail = [n for n in nodes if n.name.startswith("yuv/")]
    body = list(graph.node)
    del graph.node[:], graph.input[:], graph.output[:], graph.value_info[:]
    graph.node.extend(head + body + tail)
    # trtexec is given the frame size on its command line and refuses it for a model that declares one.
    graph.input.append(helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, "height", "width"]))
    graph.output.append(helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, "out_height", "out_width"]))
    onnx.checker.check_model(network)
    onnx.save(network, path)
    return Path(path)


def upscale_packed(clip, mode, width, height, matrix, range_in, chroma, backend, folder, bits=10):
    """Upscale a YUV420P10 clip to width x height on the GPU in packed YUV.

    Returns the packed clip, ready for the packed RIFE engine, and the same frames as YUV420P10."""
    import vapoursynth as vs
    import vsmlrt

    from render import pack_yuv, unpack_yuv

    work = input_size((clip.width, clip.height), (width, height))
    if work != (clip.width, clip.height):
        clip = clip.resize.Spline36(width=work[0], height=work[1], dither_type="ordered")
    props = clip
    canvas = None
    if width % work[0] or height % work[1]:  # vs-mlrt: the output must be a whole multiple of the input
        canvas = (width, height)
        clip = clip.std.AddBorders(right=width - work[0], bottom=height - work[1])
    rgb_model = rgb_network(mode, folder)
    network = Path(folder) / (f"{rgb_model.stem}_yuv_{work[0]}x{work[1]}_to_{width}x{height}_{matrix}_"
                              f"{range_in}_{chroma}{'_canvas' if canvas else ''}_n.onnx")
    if not network.is_file():
        packed_network(rgb_model, network, work, (width, height), matrix, range_in == "full", chroma, canvas)
    backend.custom_args = ["--precisionConstraints=obey", "--layerPrecisions=" + PACKED_PRECISION,
                           *(["--int8"] if rgb_model.stem.endswith("_int8") else [])]
    packed = vsmlrt.inference(pack_yuv(clip), str(network), backend=backend)
    return packed, unpack_yuv(packed, props, bits)


def compact_model(blend, path, scale):
    """Write a Compact network with dynamic height and width that upscales by scale, its native scale or half
    of it. Half averages each 2x2 block of the native output. blend maps checkpoints to weights summing to 1."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if abs(sum(blend.values()) - 1) > 1e-6:
        raise ValueError("Blend weights must add up to 1.")
    parts = [(read_checkpoint(checkpoint), share) for checkpoint, share in blend.items()]
    weights = {name: sum(part[name] * share for part, share in parts) for name in parts[0][0]}
    layers = sorted({int(name.split(".")[1]) for name in weights if name.startswith("body.")})
    channels = weights[f"body.{layers[-1]}.weight"].shape[0]
    native = int(round((channels / 3) ** 0.5))
    if 3 * native * native != channels or scale not in (native, native / 2):
        raise ValueError(f"A {native}x model cannot upscale by {scale}.")
    initializers, nodes = [], []

    def const(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value, np.float32), name))
        return name

    current = "input"
    for index in layers:
        weight = weights[f"body.{index}.weight"]
        if weight.ndim == 4:  # convolution
            output = f"conv{index}"
            nodes.append(helper.make_node(
                "Conv", [current, const(f"w{index}", weight), const(f"b{index}", weights[f"body.{index}.bias"])],
                [output], name=output, kernel_shape=list(weight.shape[2:]), pads=[1, 1, 1, 1]))
        else:  # PReLU with one slope per channel
            output = f"prelu{index}"
            nodes.append(helper.make_node(
                "PRelu", [current, const(f"slope{index}", weight.reshape(-1, 1, 1))], [output], name=output))
        current = output
    nodes.append(helper.make_node("DepthToSpace", [current], ["detail"], name="detail", blocksize=native, mode="CRD"))
    nodes.append(helper.make_node("Resize", ["input", "", const("base_scales", [1, 1, native, native])], ["base"],
                                  name="base", mode="nearest"))
    nodes.append(helper.make_node("Add", ["detail", "base"], ["output" if scale == native else "upscaled"],
                                  name="upscaled"))
    if scale != native:
        nodes.append(helper.make_node("AveragePool", ["upscaled"], ["output"], name="supersampled",
                                      kernel_shape=[2, 2], strides=[2, 2]))
    graph = helper.make_graph(
        nodes, Path(path).stem,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "height", "width"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "out_height", "out_width"])],
        initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="rife-app")
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return Path(path)
