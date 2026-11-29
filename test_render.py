import io
import unittest
from contextlib import redirect_stderr
from fractions import Fraction

import vapoursynth as vs

from render import PLUGINS, fast_model, pair_model, protect_lite_frames


def pixels(clip, index):
    with clip.get_frame(index) as frame:
        return tuple(memoryview(frame[plane]).tobytes() for plane in range(frame.format.num_planes))


class LiteFrameProtectionTests(unittest.TestCase):
    def setUp(self):
        self.black = vs.core.std.BlankClip(width=128, height=72, length=1, format=vs.YUV420P10,
                                           color=[0, 512, 512])
        self.green = self.black.std.BlankClip(color=[690, 166, 104])
        self.invalid = self.black.std.BlankClip(color=[0, 0, 0])
        self.patch = vs.core.std.StackHorizontal([self.invalid.std.Crop(right=96),
                                                   self.green.std.Crop(left=32)])

    def test_repairs_only_invalid_interpolated_frames(self):
        original = self.black + self.green + self.black
        candidate = self.black + self.invalid + self.green + self.patch + self.black + self.green
        protected = protect_lite_frames(candidate, original, Fraction(2))
        expected = self.black + self.black + self.green + self.green + self.black + self.green
        log = io.StringIO()
        with redirect_stderr(log):
            for index in range(expected.num_frames):
                self.assertEqual(pixels(protected, index), pixels(expected, index))
        self.assertIn("output frame 1", log.getvalue())
        self.assertIn("output frame 3", log.getvalue())

    def test_fractional_mapping_keeps_exact_source_timestamps(self):
        original = self.black + self.green + self.black
        candidate = self.black + self.green + self.invalid + self.green + self.patch + self.invalid
        protected = protect_lite_frames(candidate, original, Fraction(5, 2))
        with redirect_stderr(io.StringIO()):
            self.assertEqual(pixels(protected, 2), pixels(original, 0))
            self.assertEqual(pixels(protected, 4), pixels(original, 1))
            self.assertEqual(pixels(protected, 5), pixels(candidate, 5))


@unittest.skipUnless((PLUGINS / "models/rife_v2/rife_v4.25.onnx").is_file(), "Run Set Up RIFE.cmd first.")
class FastModelTests(unittest.TestCase):
    def test_writes_a_valid_model_for_each_input_layout(self):
        import onnx

        model = PLUGINS / "models/rife_v2/rife_v4.25.onnx"
        lite = model.with_name("rife_v4.25_lite.onnx")
        for make, channels in ((lambda: fast_model(model, 256, 128, 2), (7, 3)),
                               (lambda: pair_model(model, 256, 128, [0.25, 0.5, 0.75]), (2, 3)),
                               (lambda: pair_model(model, 256, 130, [0.5], "2020ncl", True), (2, 1)),
                               (lambda: pair_model(lite, 256, 128, [1 / 3, 2 / 3], shrink=1), (2, 2)),
                               (lambda: pair_model(model, 256, 128, [1 / 3, 2 / 3], shrink=4), (2, 2))):
            path = make()
            try:
                onnx.checker.check_model(str(path))
                graph = onnx.load(path).graph
                shape = lambda value: value.type.tensor_type.shape.dim[1].dim_value
                self.assertEqual((shape(graph.input[0]), shape(graph.output[0])), channels)
                names = [node.name for node in graph.node]
                self.assertNotIn("/GridSample_4", names)  # small-picture warp removed
                # Several in-between frames share one pass of the per-image encoder.
                self.assertEqual("fast/tiled_features" in names, channels[1] > 1 and channels[0] == 2)
            finally:
                path.unlink()

    def test_shared_motion_runs_the_network_once_per_pair(self):
        import onnx

        path = pair_model(PLUGINS / "models/rife_v2/rife_v4.25.onnx", 256, 128, [0.25, 0.5, 0.75], shrink=4,
                          guard=False, shared=True)
        try:
            onnx.checker.check_model(str(path))
            graph = onnx.load(path).graph
            names = [node.name for node in graph.node]
            self.assertEqual(graph.output[0].type.tensor_type.shape.dim[1].dim_value, 3)
            self.assertNotIn("fast/small_pairs", names)  # one copy of the pair, at t = 0.5
            self.assertNotIn("fast/tiled_features", names)
            self.assertIn("fast/shared_mask", names)
        finally:
            path.unlink()

    def test_rejects_sizes_the_small_picture_cannot_cover(self):
        with self.assertRaises(ValueError):
            fast_model(PLUGINS / "models/rife_v2/rife_v4.25.onnx", 255, 128, 2)
        with self.assertRaises(ValueError):
            pair_model(PLUGINS / "models/rife_v2/rife_v4.25.onnx", 256, 127, [0.5])


UPSCALE = PLUGINS / "models/upscale"


class PackedFrameTests(unittest.TestCase):
    def test_every_10_bit_code_survives_packing_and_unpacking(self):
        from render import pack_yuv, unpack_yuv

        if not hasattr(vs.core, "akarin"):
            vs.core.std.LoadPlugin(str(PLUGINS / "akarin.dll"))
        codes = vs.core.std.BlankClip(width=1024, height=2, format=vs.GRAY10, length=1)
        ramp = codes.akarin.Expr("X")  # 0 to 1023 along each row
        chroma = ramp.resize.Point(512, 1)
        clip = vs.core.std.ShufflePlanes([ramp, chroma, chroma.std.Invert()], [0, 0, 0], vs.YUV)
        # Half floats of code / 1023 (see pack_yuv), as an engine returns them.
        packed = pack_yuv(clip).std.Expr("x", format=vs.GRAYH)
        self.assertEqual(pixels(unpack_yuv(packed, clip), 0), pixels(clip, 0))


class UpscaleSizeTests(unittest.TestCase):
    def test_output_size_only_grows_with_upscaling(self):
        from app import output_size

        video = {"width": 1920, "height": 800}
        self.assertEqual(output_size(video, "2160p"), (1920, 800))
        self.assertEqual(output_size(video, "2160p", upscale=True), (3840, 1600))
        self.assertEqual(output_size(video, "1440p", upscale=True), (2560, 1068))
        self.assertEqual(output_size({"width": 1916, "height": 954}, "1440p", upscale=True), (2560, 1276))
        self.assertEqual(output_size({"width": 3840, "height": 2160}, "2160p", upscale=True), (3840, 2160))
        self.assertEqual(output_size({"width": 4096, "height": 2160}, "1080p", upscale=True), (1920, 1012))

    def test_movie_settings_follow_source_and_screen(self):
        from app import movie_settings

        def pick(width, height, mbps, codec="h264", rate=24, display=(3840, 2160, 144), *names):
            video = {"width": width, "height": height, "bits": mbps * 1e6, "codec_name": codec}
            settings = movie_settings(video, rate, display)[0]
            return tuple(settings[name] for name in names or ("grain", "deblock"))

        self.assertEqual(pick(3840, 2160, 2), ("Off", "Off"))              # 4K: no cleanup
        self.assertEqual(pick(1280, 720, 0.9), ("Off", "Medium"))          # small web rip
        self.assertEqual(pick(1920, 1080, 4), ("Off", "Light"))
        self.assertEqual(pick(1920, 1080, 2, "hevc"), ("Off", "Light"))    # HEVC counts double
        self.assertEqual(pick(1920, 1080, 25), ("Light", "Off"))           # Blu-ray grade keeps its grain
        self.assertEqual(pick(1920, 1080, 0), ("Off", "Off"))              # bitrate unknown
        size = ("resolution", "upscale", "model", "rate")
        self.assertEqual(pick(1920, 800, 8, "h264", 24, (3840, 2160, 144), *size),
                         ("Display", "Realtime", "Fast", "3"))             # 1080p film on a 4K 144 Hz screen
        self.assertEqual(pick(1920, 1080, 8, "h264", 24, (1920, 1080, 60), *size),
                         ("Source", "Off", "Standard", "2"))               # fills a 60 Hz 1080p screen
        self.assertEqual(pick(1920, 1080, 8, "h264", 30, None, *size), ("Source", "Off", "Standard", "2"))
        self.assertEqual(pick(1280, 720, 8, "h264", 23.976, (2560, 1440, 240), *size),
                         ("Display", "Realtime", "Standard", "3"))

    def test_engine_input_is_the_source_up_to_twice_its_size(self):
        from upscale import input_size

        self.assertEqual(input_size((1920, 800), (3840, 1600)), (1920, 800))
        self.assertEqual(input_size((2560, 1440), (3840, 2160)), (2560, 1440))
        self.assertEqual(input_size((1280, 720), (3840, 2160)), (1920, 1080))
        self.assertEqual(input_size((1916, 954), (3840, 1912)), (1920, 956))


@unittest.skipUnless((UPSCALE / "2xBHI_small_compact_pretrain.pth").is_file(), "Run Set Up RIFE.cmd first.")
class UpscaleModelTests(unittest.TestCase):
    @staticmethod
    def reference(weights, picture, native):
        """SRVGGNetCompact written out in numpy, independent of the ONNX graph."""
        import numpy as np

        x = picture
        for index in sorted({int(name.split(".")[1]) for name in weights if name.startswith("body.")}):
            weight = weights[f"body.{index}.weight"]
            if weight.ndim == 4:
                padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
                h, w = x.shape[1:]
                windows = np.stack([padded[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], 1)
                # PyTorch convolution is cross-correlation: kernel tap (ky, kx) reads offset (dy, dx).
                x = (np.einsum("oik,ikhw->ohw", weight.reshape(*weight.shape[:2], 9), windows)
                     + weights[f"body.{index}.bias"][:, None, None])
            else:
                x = np.where(x >= 0, x, x * weight[:, None, None])
        c, h, w = x.shape
        shuffled = x.reshape(3, native, native, h, w).transpose(0, 3, 1, 4, 2).reshape(3, h * native, w * native)
        return shuffled + picture.repeat(native, 1).repeat(native, 2)

    def run_model(self, blend, scale, picture):
        import onnx
        from onnx.reference import ReferenceEvaluator

        from upscale import compact_model

        path = UPSCALE / f"test-{scale}x.onnx"
        try:
            compact_model(blend, path, scale)
            graph = onnx.load(path)
            return ReferenceEvaluator(graph).run(None, {"input": picture[None]})[0][0]
        finally:
            path.unlink(missing_ok=True)

    def test_film_network_matches_the_architecture(self):
        import numpy as np

        from upscale import read_checkpoint

        checkpoint = UPSCALE / "2xBHI_small_compact_pretrain.pth"
        picture = np.random.default_rng(1).random((3, 6, 5), np.float32)
        output = self.run_model({checkpoint: 1.0}, 2, picture)
        self.assertEqual(output.shape, (3, 12, 10))
        np.testing.assert_allclose(output, self.reference(read_checkpoint(checkpoint), picture, 2), atol=1e-4)

    @unittest.skipUnless((UPSCALE / "realesr-general-wdn-x4v3.pth").is_file(), "Run Set Up RIFE.cmd first.")
    def test_restore_blends_weights_and_supersamples_to_2x(self):
        import numpy as np

        from upscale import read_checkpoint

        clean, keep = UPSCALE / "realesr-general-x4v3.pth", UPSCALE / "realesr-general-wdn-x4v3.pth"
        a, b = read_checkpoint(clean), read_checkpoint(keep)
        blended = {name: (a[name] + b[name]) / 2 for name in a}
        picture = np.random.default_rng(2).random((3, 4, 6), np.float32)
        output = self.run_model({clean: 0.5, keep: 0.5}, 2, picture)
        native = self.reference(blended, picture, 4)
        expected = native.reshape(3, 8, 2, 12, 2).mean(axis=(2, 4))
        np.testing.assert_allclose(output, expected, atol=1e-4)

    @unittest.skipUnless((UPSCALE / "2x_pulse_fast.onnx").is_file(), "Run Set Up RIFE.cmd first.")
    def test_packed_network_matches_converting_around_the_rgb_network(self):
        import numpy as np
        import onnx
        from onnx.reference import ReferenceEvaluator

        from render import LUMA_WEIGHTS
        from upscale import packed_network

        rgb_model = UPSCALE / "2x_pulse_fast.onnx"
        w, h = 12, 8
        rng = np.random.default_rng(3)
        y = rng.integers(64, 941, (h, w)).astype(np.float32)
        u, v = (rng.integers(64, 961, (h // 2, w // 2)).astype(np.float32) for _ in range(2))
        packed = np.concatenate([y, np.concatenate([u, v], axis=1)])[None, None] / 1023  # see pack_yuv
        path = UPSCALE / "test-packed.onnx"
        try:
            packed_network(rgb_model, path, (w, h), (2 * w, 2 * h), chroma="center")
            output = ReferenceEvaluator(onnx.load(path)).run(None, {"input": packed})[0][0, 0] * 1023
            # The RGB picture the graph hands to the network; checked below, then run through the network alone.
            rgb_in =ReferenceEvaluator(onnx.load(path)).run(["sr/input"], {"input": packed})[0]
        finally:
            path.unlink(missing_ok=True)
        kr, kb = LUMA_WEIGHTS["709"]
        kg = 1 - kr - kb
        # The decoded luma must be the codes' own value: R, G and B combine back to (Y - 64) / 876.
        luma = kr * rgb_in[0, 0] + kg * rgb_in[0, 1] + kb * rgb_in[0, 2]
        np.testing.assert_allclose(luma * 876 + 64, y, atol=1e-3)
        rgb_out = ReferenceEvaluator(onnx.load(rgb_model)).run(None, {"input": rgb_in})[0][0]
        r, g, b = rgb_out
        luma = kr * r + kg * g + kb * b
        expected_y = np.clip(np.round(64 + 876 * luma), 0, 1023)
        cb = 512 + 896 * (b - luma) / (2 * (1 - kb))
        cr = 512 + 896 * (r - luma) / (2 * (1 - kr))
        box = lambda plane: plane.reshape(h, 2, w, 2).mean(axis=(1, 3))  # centre-sited 2x2 average
        expected_uv = np.clip(np.round(np.concatenate([box(cb), box(cr)], axis=1)), 0, 1023)
        self.assertEqual(output.shape, (3 * h, 2 * w))
        np.testing.assert_allclose(output[:2 * h], expected_y, atol=1)
        np.testing.assert_allclose(output[2 * h:], expected_uv, atol=1)

    @unittest.skipUnless((UPSCALE / "2x_pulse_fast.onnx").is_file(), "Run Set Up RIFE.cmd first.")
    def test_canvas_input_reads_the_picture_from_its_top_left_corner(self):
        import numpy as np
        import onnx
        from onnx.reference import ReferenceEvaluator

        from upscale import packed_network

        w, h, cw, ch = 12, 8, 24, 16
        rng = np.random.default_rng(4)
        y = rng.integers(64, 941, (h, w))
        u, v = (rng.integers(64, 961, (h // 2, w // 2)) for _ in range(2))
        plain = np.concatenate([y, np.concatenate([u, v], axis=1)]) / 1023
        canvas = np.zeros((ch * 3 // 2, cw))  # the picture in the top-left corner of each plane, zeros elsewhere
        canvas[:h, :w] = y
        canvas[ch:ch + h // 2, :w // 2] = u
        canvas[ch:ch + h // 2, cw // 2:cw // 2 + w // 2] = v
        canvas /= 1023
        outputs = []
        for name, picture, extra in (("plain", plain, None), ("canvas", canvas, (cw, ch))):
            path = UPSCALE / f"test-{name}.onnx"
            try:
                packed_network(UPSCALE / "2x_pulse_fast.onnx", path, (w, h), (cw, ch), canvas=extra)
                feed = {"input": picture[None, None].astype(np.float32)}
                outputs.append(ReferenceEvaluator(onnx.load(path)).run(None, feed)[0])
            finally:
                path.unlink(missing_ok=True)
        np.testing.assert_array_equal(outputs[0], outputs[1])

    def test_rejects_unsupported_scales_and_blends(self):
        from upscale import compact_model

        checkpoint = UPSCALE / "2xBHI_small_compact_pretrain.pth"
        with self.assertRaises(ValueError):
            compact_model({checkpoint: 1.0}, UPSCALE / "unused.onnx", 4)
        with self.assertRaises(ValueError):
            compact_model({checkpoint: 0.7}, UPSCALE / "unused.onnx", 2)


if __name__ == "__main__":
    unittest.main()
