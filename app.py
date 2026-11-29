"""RIFE Movie Converter for Windows."""
import csv
import hashlib
import json
import math
import msvcrt
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import uuid
from fractions import Fraction
from functools import cache, lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent
RUNTIME = (ROOT / "runtime").resolve()
FFMPEG = RUNTIME / "probe" / "ffmpeg.exe"
FFPROBE = FFMPEG.with_name("ffprobe.exe")
PYTHON = RUNTIME / "work-python" / "Scripts" / "python.exe"
PLAYER = RUNTIME / "mpv" / "mpv.exe"
CACHE = RUNTIME / "cache"
CACHE.mkdir(exist_ok=True)
HIDDEN = {"creationflags": subprocess.CREATE_NO_WINDOW}
PREFERRED_MOVIE = CACHE / "preferred-movie.txt"
STATS = RUNTIME / "benchmarks.csv"
GPU_DEFAULTS = CACHE / "gpu-defaults.json"
SETTINGS = CACHE / "settings.json"  # the options table from the last session
GPU_QUERY = ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits"]
# Task Manager's "3D" graph: the 3D engine summed over every process on the adapter the encoder runs on.
# Prints one whole number every two seconds. English counter names only; elsewhere the column stays 0.
ENGINE_3D = (
    "while ($true) { $s = (Get-Counter '\\GPU Engine(*engtype_3D)\\Utilization Percentage' -ErrorAction "
    "SilentlyContinue).CounterSamples; $luid = $null; foreach ($x in $s) { if ($x.InstanceName -match "
    "'pid_%d_luid_(0x[0-9a-f]+_0x[0-9a-f]+)') { $luid = $Matches[1]; break } }; if ($luid) { [int]($s | "
    "Where-Object { $_.InstanceName -like ('*luid_' + $luid + '*') } | Measure-Object CookedValue -Sum).Sum }; "
    "Start-Sleep -Seconds 1 }"
)
# key, heading, width. One row per export; megapixels/s compares runs at different sizes.
STAT_COLUMNS = (
    ("when", "When", 105), ("gpu", "GPU", 110), ("output", "Output", 85), ("multiplier", "Rate / model", 85),
    ("cleanup", "Cleanup", 130), ("parallel", "Parallel", 55), ("fps", "Output fps", 70),
    ("speed", "Playback speed", 95), ("mps", "Megapixels/s", 80), ("gpu_load", "GPU %", 50),
    ("gpu_3d", "3D %", 45), ("encoder_load", "Encoder %", 65), ("vram", "VRAM GB", 60),
    ("encoder", "Encoder", 70),
)

def display_mode():
    """Width, height and refresh rate of the primary display in physical pixels, or None."""
    import ctypes

    class Mode(ctypes.Structure):  # DEVMODEW
        _fields_ = [("name", ctypes.c_wchar * 32), ("spec", ctypes.c_ushort), ("driver", ctypes.c_ushort),
                    ("size", ctypes.c_ushort), ("extra", ctypes.c_ushort), ("fields", ctypes.c_ulong),
                    ("union", ctypes.c_byte * 16), ("color", ctypes.c_short * 5), ("form", ctypes.c_wchar * 32),
                    ("log_pixels", ctypes.c_ushort), ("bits", ctypes.c_ulong), ("width", ctypes.c_ulong),
                    ("height", ctypes.c_ulong), ("flags", ctypes.c_ulong), ("frequency", ctypes.c_ulong),
                    ("rest", ctypes.c_ulong * 8)]

    mode = Mode(size=ctypes.sizeof(Mode))
    try:
        if not ctypes.windll.user32.EnumDisplaySettingsW(None, -1, ctypes.byref(mode)):  # current settings
            return None
    except (AttributeError, OSError):
        return None
    return (mode.width, mode.height, mode.frequency) if mode.width and mode.height else None


DISPLAY = display_mode()
RESOLUTIONS = {
    "Source": (None, 15.5),
    "2160p": ((3840, 2160), 15.5),
    "1440p": ((2560, 1440), 12.0),
    "1080p": ((1920, 1080), 8.0),
    "720p": ((1280, 720), 5.0),
}
if DISPLAY:  # the monitor's own size: upscaling further only for mpv to shrink it again wastes the GPU
    RESOLUTIONS["Display"] = (DISPLAY[:2], next(rate for height, rate in (
        (2160, 15.5), (1440, 12.0), (1080, 8.0), (0, 5.0)) if DISPLAY[1] >= height))
GRAIN = {"Off": (0, 0), "Light": (1.2, 3), "Medium": (2.5, 5), "Strong": (4.0, 8)}  # (NLMeans h, BM3D sigma)
GRAIN_METHODS = ("Fast (NLMeans)", "Best (BM3D)")
MODELS = ("Standard", "Lite", "Fast", "Fastest")
MOTION_SHRINK = {"Fast": 2, "Fastest": 4}  # motion picture size: half or quarter of the output
SHARED_MOTION = {"Fastest"}  # one motion estimate per source pair, scaled to each in-between time
# AI upscaling before RIFE; the models are described in upscale.py.
UPSCALERS = ("Off", "Realtime", "FSR", "NIS", "RTX Video", "Film", "Restore")
# NVIDIA RTX Video Super Resolution, the driver's tensor-core video upscaler, applied by mpv's d3d11vpp filter at
# display time. Frames are generated at the source size and never cross back to the CPU at 4K, so live 4K keeps up:
# 143.86 fps (6x) with no dropped frames on an RTX 3090. mpv's encoder has no D3D11 device, so it is live only.
RTX_VIDEO = "RTX Video"
# Game upscalers that mpv runs as shaders while drawing each frame, as games do: AMD FidelityFX Super Resolution 1
# (EASU edge-adaptive upscaling, RCAS sharpening) and NVIDIA Image Scaling, both MIT-licensed, in mpv ports by
# agyild (shaders/). Frames are generated at the source size; the shaders upscale to the window or screen. Over
# every frame of three film scenes upscaled 2x to 4K, mean VMAF against the real frames was 97.07 for FSR and 96.98
# for NIS at their defaults, 95.61 for Film, 95.12 for Realtime and 95.06 for Spline36. Live only, like RTX Video.
BARS = ("Crop", "Keep")  # black bars that come and go, on ultrawide screens during live playback
SHADERS = {"FSR": ROOT / "shaders" / "FSR.glsl", "NIS": ROOT / "shaders" / "NVScaler.glsl"}
LIVE_UPSCALERS = (RTX_VIDEO, *SHADERS)
SHARPNESS = ("Auto", "0", "0.25", "0.5", "0.75", "1")  # Auto keeps each shader's own default
SHARPNESS_ERROR = "Sharpness: pick Auto or enter a number from 0 to 1."
# One click to the fastest tested settings for 1080p to 4K with 3x frames: 1.54x realtime on an RTX 3090.
REALTIME_PRESET = {"resolution": "2160p", "upscale": "Realtime", "model": "Fastest", "rate": "3", "grain": "Off",
                   "deblock": "Off", "parallel": "1", "encoder": "Fastest (P3 single-pass)"}
# Game mode: upscale to the display and fill its refresh rate with generated frames, then play live. On the RTX 3090
# with a 2560x1440 144 Hz screen, 1080p film plays at 143.9 fps (6x) with no dropped frames after startup.
# FSR upscales while mpv draws, so frames are generated at the source size, where Fast's half-size motion is cheap.
GAME_PRESET = {"resolution": "Display", "upscale": "FSR", "model": "Fast", "grain": "Off", "deblock": "Off",
               "parallel": "1", "sharpness": "Auto", "encoder": "Fastest (P3 single-pass)"}
UPSCALE_MODELS = RUNTIME / "plugins" / "models" / "upscale"
# NVENC preset and multipass mode. Fast is the RTX 3090 tuning; Best is free only where the encoder has headroom.
# On the 3090 at 3840x2160, P5 topped out near 70 fps and P4 near 94, with equal 4K VMAF at 15.5 Mb/s.
ENCODERS = {"Fast (P4 single-pass)": ("p4", "disabled"), "Best (P7 two-pass)": ("p7", "fullres"),
            "Fastest (P3 single-pass)": ("p3", "disabled")}  # P3: about 128 fps at 4K on the 3090, same VMAF
# Upload frames to the GPU and convert them to P010 there instead of in system memory (bit-identical result).
GPU_UPLOAD = ("hwupload_cuda", "scale_cuda=format=p010le")
LIVE_BUFFER = (24, 48)  # source frames mpv keeps decoded ahead, output frames it requests at once
DEBLOCK = {"Off": 0, "Light": 20, "Medium": 35, "Strong": 50}  # DPIR strength
FRAME_RATES = ("2", "2.5", "3", "4", "6", "10", "60 fps")  # suggestions; any multiplier above 1, up to 32
RATE_ERROR = "Enter a frame multiplier above 1 and up to 32 (for example 2 or 2.5), or 60 fps."
GRAIN_ERROR = "Grain reduction: pick a level or enter a strength from 0 to 20."
DEBLOCK_ERROR = "Deblocking: pick a level or enter a strength from 0 to 100."
PARALLEL_ERROR = "Parallel processing: enter a number from 0.25 to 4."
BITRATE_ERROR = "Enter Auto or a video bitrate from 1 to 120 Mb/s."
BITRATE_NOTE = (
    "Auto, or a number from 1 to 120. Guide at 2×: about 5 Mb/s for 720p, 8 for 1080p, 12 for 1440p and 16 for 4K looks good on clean "
    "video. Below that, expect blocking in dark, grainy or fast scenes. Around double those values the picture "
    "is close to what the filters produce. Higher multipliers need more: roughly +50% at 4× and double at 10×. "
    "Auto does not rise with the multiplier, and no bitrate can add detail the source lacks."
)


def output_size(video, resolution, upscale=False):
    """The export size: the source fitted inside the resolution. Only upscaling makes it bigger."""
    width, height = video["width"], video["height"]
    bounds, _ = RESOLUTIONS[resolution]
    if bounds is None or (not upscale and width <= bounds[0] and height <= bounds[1]):
        return width, height
    scale = min(Fraction(bounds[0], width), Fraction(bounds[1], height))
    if scale == 1:
        return width, height
    # 4:2:0 HEVC requires even dimensions. An upscaled picture is rounded to a multiple of 4, at most 2 pixels
    # off, so Fastest can find motion on a quarter-size picture.
    step = 4 if scale > 1 else 2
    return tuple(max(step, step * int(n * scale / step + Fraction(1, 2))) for n in (width, height))


def output_sar(video, size):
    sar = video.get("sample_aspect_ratio", "1:1")
    if sar in ("1:1", "N/A", "0:1", None):
        return Fraction(1)
    width, height = size
    return (Fraction(sar.replace(":", "/")) * Fraction(video["width"], video["height"])
            * Fraction(height, width))


def best_encoder(gpu):
    """Default Encoder setting for this card. Measured once per GPU, then read from the cache."""
    try:
        saved = json.loads(GPU_DEFAULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if gpu not in saved:
        def seconds(split):
            started = time.monotonic()
            done = subprocess.run(
                [FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=s=3840x2160:r=60", "-frames:v", "120",
                 "-c:v", "hevc_nvenc", "-profile:v", "main10", "-pix_fmt", "p010le", "-preset", "p7",
                 "-multipass", "fullres", "-split_encode_mode", split, "-f", "null", "-"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **HIDDEN)
            return math.inf if done.returncode else time.monotonic() - started

        plain, split = seconds("disabled"), seconds("forced")
        if plain == math.inf:
            return next(iter(ENCODERS))  # no working NVENC to measure; keep the fast preset and retry next start
        # Split encoding is only much faster with a second encoder chip, and then the slow preset is nearly free.
        saved[gpu] = split < 0.75 * plain
        GPU_DEFAULTS.write_text(json.dumps(saved), encoding="utf-8")
    return list(ENCODERS)[saved[gpu]]


@cache
def embedded_python():
    """Check the local FFmpeg/Python combination once. Older installs use the pipe."""
    if not FFMPEG.with_name("portable.vs").is_file():
        return {}
    settings = dict(PYTHONHOME=sys.base_prefix, PYTHONPATH=str(PYTHON.parent.parent / "Lib/site-packages"),
                    PYTHONNOUSERSITE="1")
    script = b"import vapoursynth as vs\nvs.core.std.BlankClip(length=1).set_output()\n"
    try:
        probe = subprocess.run([FFMPEG, "-v", "error", "-f", "vapoursynth", "-i", "pipe:0", "-f", "null", "-"],
                               input=script, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               env=dict(os.environ, **settings), timeout=10, **HIDDEN)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return settings if probe.returncode == 0 else {}


def timecode(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def probe_movie(path):
    path = Path(path).resolve()
    stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    video, rate, duration = _probe_movie(path, identity)
    return video.copy(), rate, duration


@lru_cache(maxsize=16)
def _probe_movie(path, _identity):
    result = subprocess.run(
        [FFPROBE, "-v", "error", "-show_format", "-show_streams", "-of", "json", path],
        **HIDDEN, capture_output=True, encoding="utf-8", errors="replace", check=True,
    )
    data = json.loads(result.stdout)
    video = next((s for s in data["streams"]
                  if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")), None)
    if video is None:
        raise ValueError("Choose a file with a video track.")
    rate = Fraction(video.get("avg_frame_rate", "0/1").replace("0/0", "0/1"))
    if not rate:
        rate = Fraction(video["r_frame_rate"])
    duration = float(video.get("duration") or data["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0 or rate <= 0:
        raise ValueError("The video needs a known duration and frame rate.")
    start = video.get("start_time", "0")
    container_start = data["format"].get("start_time", "0")
    video["offset"] = float(start if start != "N/A" else 0) - float(
        container_start if container_start != "N/A" else 0)
    # Matroska keeps the video bitrate in a tag; the container's total (audio included) is the last resort.
    tags = video.get("tags", {})
    video["bits"] = float(video.get("bit_rate") or tags.get("BPS") or tags.get("BPS-eng")
                          or data["format"].get("bit_rate") or 0)
    stream_types = {stream.get("codec_type") for stream in data["streams"]}
    video["split_track_inputs"] = {"audio", "subtitle"} <= stream_types
    inspect_color(path, video, duration)
    return video, rate, duration


def movie_settings(video, rate, display):
    """Options suited to this movie on this screen, and the reasons, for the status line.
    shortcut: the compression thresholds are rules of thumb in H.264 bits per pixel, not measured; tune them
    against exports."""
    settings, reasons = {}, []
    width, height = video["width"], video["height"]
    # Size: enlarge to the screen only when the movie is smaller than it in both directions.
    if display and width < display[0] and height < display[1]:
        settings.update(resolution="Display", upscale="Realtime")
        reasons.append(f"{height}p on a {display[0]}×{display[1]} screen: Realtime upscaling")
        out_width = min(display[0], width * display[1] // height)
    else:
        settings.update(resolution="Source", upscale="Off")
        reasons.append(f"{height}p fills the screen: no upscaling")
        out_width = width
    # Frames: the whole multiplier that reaches 60 fps, but no faster than the screen shows.
    fps = float(rate)
    multiplier = math.ceil(60 / fps - 0.01)
    if display:
        multiplier = min(multiplier, int(display[2] / fps + 0.01))
    multiplier = max(2, multiplier)
    settings["rate"] = str(multiplier)
    # Fast estimates motion at half size: Standard's full-size motion is too slow at 4K.
    settings["model"] = "Fast" if out_width >= 3200 else "Standard"  # 4K-class, widescreen included
    reasons.append(f"{multiplier}x frames with {settings['model']} RIFE")
    # Cleanup: starved encodes show blocks and have already lost their grain; well-fed sub-4K encodes keep film
    # grain, which flickers between real and generated frames. 4K sources need neither.
    settings.update(grain="Off", deblock="Off")
    efficiency = 2 if video.get("codec_name") in ("hevc", "av1", "vp9") else 1  # about twice H.264's
    bpp = video.get("bits", 0) * efficiency / (width * height * fps)
    if width >= 3200:
        reasons.append("4K source: no cleanup")
    elif not bpp:
        reasons.append("unknown bitrate: no cleanup")
    elif bpp < 0.05:
        settings["deblock"] = "Medium"
        reasons.append(f"heavily compressed ({bpp:.3f} bits/pixel): Medium deblocking")
    elif bpp < 0.1:
        settings["deblock"] = "Light"
        reasons.append(f"compressed ({bpp:.3f} bits/pixel): Light deblocking")
    else:
        settings["grain"] = "Light"
        reasons.append(f"clean source ({bpp:.2f} bits/pixel): Light grain reduction")
    return settings, reasons


@lru_cache(maxsize=32)
def supports_split_encode(ffmpeg, size):
    # The app uses FFmpeg's default GPU. Recheck when its process or encoder resolution changes.
    probe = subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s={}x{}".format(*size), "-frames:v", "1",
         "-c:v", "hevc_nvenc", "-profile:v", "main10", "-pix_fmt", "p010le",
         "-split_encode_mode", "forced", "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **HIDDEN)
    return probe.returncode == 0


@lru_cache(maxsize=32)
def supports_gpu_upload(ffmpeg, size):
    """Whether this FFmpeg and GPU can convert 10-bit frames to P010 on the GPU for NVENC."""
    probe = subprocess.run(
        [ffmpeg, "-v", "error", "-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu", "-f", "lavfi",
         "-i", "color=s={}x{},format=yuv420p10le".format(*size), "-frames:v", "1", "-vf", ",".join(GPU_UPLOAD),
         "-c:v", "hevc_nvenc", "-profile:v", "main10", "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **HIDDEN)
    return probe.returncode == 0


def inspect_color(path, video, duration):
    stream_data = video.get("side_data_list", [])
    dovi = next((item for item in stream_data if item.get("side_data_type") == "DOVI configuration record"), None)
    transfer = video.get("color_transfer")
    video["export_color"] = {"smpte2084": "HDR10", "arib-std-b67": "HLG"}.get(transfer, "SDR")
    if dovi is None and transfer != "smpte2084":
        return

    # Container Dolby Vision declarations can outlive the frame metadata after a transcode.
    points = (0, int(duration / 3), int(2 * duration / 3)) if dovi else (0,)
    intervals = ",".join(f"{point}%+#12" for point in dict.fromkeys(points))
    result = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", str(video["index"]), "-read_intervals", intervals,
         "-show_frames", "-show_entries",
         "frame=color_transfer,color_space,color_primaries:frame_side_data=side_data_type,red_x,red_y,"
         "green_x,green_y,blue_x,blue_y,white_point_x,white_point_y,max_luminance,min_luminance,max_content,max_average",
         "-of", "json", path],
        **HIDDEN, capture_output=True, encoding="utf-8", errors="replace", check=True, timeout=20,
    )
    frames = json.loads(result.stdout).get("frames", [])
    frame_data = [side for frame in frames for side in frame.get("side_data_list", [])]
    if dovi:
        profile = dovi.get("dv_profile")
        has_rpu = any(item.get("side_data_type") == "Dolby Vision RPU Data" for item in frame_data)
        if has_rpu and video["codec_name"] == "hevc" and profile in (5, 8):
            video.update(dovi_map=True, export_color="HDR10 (from Dolby Vision)",
                         color_space="bt2020nc", color_transfer="smpte2084",
                         color_primaries="bt2020", color_range="tv", chroma_location="left",
                         mastering_display="G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50)")
            return
        if profile == 7 and (has_rpu or transfer == "smpte2084"):
            video.update(export_color="HDR10 base layer", color_space="bt2020nc",
                         color_transfer="smpte2084", color_primaries="bt2020", color_range="tv")
        elif profile == 8 and not has_rpu and frames and all(
            frame.get("color_transfer") in ("bt709", "smpte170m", "bt470bg", "iec61966-2-1")
            for frame in frames
        ):
            video["export_color"] = "SDR (Dolby Vision tag only)"
        elif video["export_color"] == "SDR" or profile == 5:
            video["color_error"] = "This Dolby Vision profile needs supported per-frame color metadata."
            return

    if video.get("color_transfer") == "smpte2084":
        for side in stream_data + frame_data:
            if side.get("side_data_type") == "Mastering display metadata":
                try:
                    primaries = "".join(
                        f"{name}({round(Fraction(side[key + '_x']) * 50000)},"
                        f"{round(Fraction(side[key + '_y']) * 50000)})"
                        for name, key in (("G", "green"), ("B", "blue"), ("R", "red"), ("WP", "white_point"))
                    )
                    high, low = (round(Fraction(side[key + "_luminance"]) * 10000)
                                 for key in ("max", "min"))
                    video["mastering_display"] = f"{primaries}L({high},{low})"
                except (KeyError, ValueError, ZeroDivisionError):
                    continue
                break


class Preview:
    """Serve the growing export on loopback and wait for the writer at temporary EOF."""

    def __init__(self, job):
        token = "/" + uuid.uuid4().hex + ".mkv"

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != token:
                    self.send_error(404)
                    return
                self.connection.settimeout(10)
                self.send_response(200)
                self.send_header("Content-Type", "video/x-matroska")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                position = 0
                try:
                    while True:
                        with job.file_lock:
                            with job.path.open("rb") as stream:
                                stream.seek(position)
                                block = stream.read(128 * 1024)
                            done = job.done.is_set()
                        if block:
                            self.wfile.write(block)
                            position += len(block)
                        elif done:
                            break
                        else:
                            job.done.wait(0.2)
                except (ConnectionError, TimeoutError, FileNotFoundError):
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}{token}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Export:
    def __init__(self, source, output, video, source_rate, target, duration, bitrate, sample, events,
                 resolution="Source", denoise=0, bm3d=0, deblock=0, parallel=1, labels=None,
                 encoder=("p5", "disabled"), lite_model=False, fast=0, upscale=None, display=None, shared=False):
        self.lite_model, self.fast, self.upscale, self.shared = lite_model, fast, upscale, shared
        # Live only: (upscaler, output size, sharpness or None) for an upscaler that runs at display time.
        self.display = display
        self.denoise, self.bm3d, self.deblock, self.parallel = denoise, bm3d, deblock, parallel
        self.preset, self.multipass = encoder
        self.labels = dict(labels or {}, when=time.strftime("%Y-%m-%d %H:%M"),
                           encoder=self.preset.upper() + ("" if self.multipass == "disabled" else " 2-pass"))
        self.stats = None
        self.first = None  # (time, frame) of the first encoded frame, so engine builds do not count
        self.samples = []
        self.engine = []
        self.source, self.output = source, output
        self.path = output.with_suffix(".partial.mkv")
        self.video, self.source_rate, self.target = video, source_rate, target
        self.duration = min(duration, 30) if sample else duration
        self.sample, self.bitrate, self.events = sample, bitrate, events
        self.size = output_size(video, resolution, bool(upscale))
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.file_lock = threading.Lock()
        self.preview = None
        key = uuid.uuid4().hex[:10]
        self.log = CACHE / f"export-{key}.log"
        self.config = CACHE / f"export-{key}.json"
        self.encoder = None

    def color(self):
        """VapourSynth matrix name, whether the range is full, and FFmpeg's chroma location."""
        matrices = {"bt709": "709", "smpte170m": "170m", "bt470bg": "470bg",
                    "bt2020nc": "2020ncl", "fcc": "fcc", "smpte240m": "240m"}
        matrix = matrices.get(self.video.get("color_space"), "709" if self.video["height"] >= 720 else "170m")
        full = self.video.get("color_range") == "pc" or self.video.get("pix_fmt", "").startswith("yuvj")
        chroma = self.video.get("chroma_location", "left")
        if chroma not in ("left", "center", "topleft", "top", "bottomleft", "bottom"):
            chroma = "left"
        return matrix, full, chroma

    def job(self):
        """The settings render.py reads, for an export or for live playback."""
        stat = self.source.stat()
        index_key = hashlib.sha256(f"{self.source}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:24]
        matrix, full, chroma = self.color()
        chroma_map = {"topleft": "top_left", "bottomleft": "bottom_left"}
        return dict(
            source=str(self.source), index=str(CACHE / f"{index_key}.ffindex"),
            track=self.video["index"], source_rate=str(self.source_rate),
            output_rate=str(self.target), sample_seconds=self.duration if self.sample else 0,
            matrix=matrix, range="full" if full else "limited",
            chroma=chroma_map.get(chroma, chroma), size=self.size,
            dovi_map=self.video.get("dovi_map", False), denoise=self.denoise,
            bm3d=self.bm3d, deblock=self.deblock, parallel=self.parallel, lite_model=self.lite_model, fast=self.fast,
            upscale=self.upscale, shared=self.shared,
        )

    def play_live(self, fullscreen=False, crop_bars=False):
        """Play the source in mpv with the same processing, live. Returns the mpv process."""
        if self.video.get("dovi_map"):
            raise ValueError("Live playback does not map Dolby Vision. Export this movie instead.")
        embedded = embedded_python()
        if not embedded:
            raise ValueError("Live playback needs the portable VapourSynth host. Run Set Up RIFE.cmd once.")
        # The screen shows 8 bits; 8-bit frames halve mpv's upload of each frame at 4K.
        self.config.write_text(json.dumps(dict(self.job(), bits=8)), encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", RIFE_JOB=str(self.config), RIFE_APP=str(ROOT),
                   PATH=str(FFMPEG.parent) + os.pathsep + os.environ.get("PATH", ""), **embedded)
        script = str(ROOT / "live.vpy")
        # mpv reads a length-prefixed value literally, so the colon in C:\ does not end the option.
        live = (f"vapoursynth=file=%{len(script)}%{script}:buffered-frames={LIVE_BUFFER[0]}"
                f":concurrent-frames={LIVE_BUFFER[1]}")
        extra = [f"--fs={'yes' if fullscreen else 'no'}"]
        if crop_bars and DISPLAY and DISPLAY[0] > 2 * DISPLAY[1]:  # ultrawide: crop bars while a scene has them
            live = "@bars:lavfi=[cropdetect=round=2:reset=48]," + live  # 48 source frames: 2 s of film
            extra.append(f"--script={ROOT / 'live-crop.lua'}")
        if self.display:
            name, (width, height), sharpness = self.display
            extra.append(f"--geometry={width}x{height}")  # mpv shrinks a window larger than the screen to fit
            if name == RTX_VIDEO:
                scale = min(Fraction(width, self.size[0]), Fraction(height, self.size[1]))
                # mpv uploads the generated frames to the GPU for d3d11vpp, which needs its D3D11 interop loaded.
                live += f",d3d11vpp=scale={float(scale):.6f}:scaling-mode=nvidia"
                extra.append("--gpu-hwdec-interop=d3d11va")
            elif name == "FSR":
                shader = SHADERS["FSR"]
                if sharpness is not None:
                    # RCAS counts stops of reduction from full sharpness: 0 is the most, 2 the least.
                    stops = round(2 * (1 - sharpness), 3)
                    text = shader.read_text(encoding="utf-8").replace(
                        "#define SHARPNESS 0.2 ", f"#define SHARPNESS {stops} ", 1)
                    shader = CACHE / f"FSR-sharpness-{stops}.glsl"
                    shader.write_text(text, encoding="utf-8")
                extra.append(f"--glsl-shaders={shader}")
            else:
                extra.append(f"--glsl-shaders={SHADERS[name]}")
                if sharpness is not None:
                    extra.append(f"--glsl-shader-opts=Sharpness={sharpness}")
        return subprocess.Popen(
            [PLAYER, "--no-config", "--hwdec=auto-copy", "--force-media-title=Live: " + self.source.name,
             "--keep-open=yes", "--osd-level=1", f"--log-file={self.log}", *extra, f"--vf={live}", "--",
             self.source], env=env, **HIDDEN)

    def cancel_render(self):
        if self.cancel.is_set():
            return
        self.cancel.set()
        if self.encoder:
            threading.Thread(target=self.stop_worker, args=(self.encoder,), daemon=True).start()

    def sample_gpu(self, monitor):
        for line in monitor.stdout:
            try:
                sample = [float(value) for value in line.split(",")]
            except ValueError:
                continue
            if self.first and len(sample) == 3:
                self.samples.append(sample)

    def sample_3d(self, counters):
        for line in counters.stdout:
            if self.first and line.strip().isdigit():
                self.engine.append(int(line))

    def measure(self, frame):
        now = time.monotonic()
        if frame and self.first is None:
            self.first = (now, frame)
        started, first = self.first or (now, frame)
        if now - started < 2:
            return
        fps = (frame - first) / (now - started)
        width, height = self.size
        gpu, encoder, memory = zip(*self.samples) if self.samples else ((0,), (0,), (0,))
        self.stats = dict(
            self.labels, fps=round(fps, 1), speed=round(fps / float(self.target), 2),
            mps=round(fps * width * height / 1e6), gpu_load=round(sum(gpu) / len(gpu)),
            gpu_3d=round(sum(self.engine) / len(self.engine)) if self.engine else 0,
            encoder_load=round(sum(encoder) / len(encoder)), vram=round(max(memory) / 1024, 1),
        )

    def stop_worker(self, worker):
        if worker and worker.poll() is None:
            subprocess.run(["taskkill", "/PID", str(worker.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **HIDDEN)
            worker.wait()

    def run(self):
        started = time.monotonic()
        worker = None
        monitor = counters = None
        lock = None
        try:
            lock = (CACHE / "export.lock").open("a+b")
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another RIFE export is running in this app folder.") from error
            if self.video.get("color_error"):
                raise ValueError(self.video["color_error"])
            _, full, chroma = self.color()
            self.config.write_text(json.dumps(self.job()), encoding="utf-8")
            input_tags = []
            if master := self.video.get("mastering_display"):
                input_tags += ["-mastering_display:v:0", master]
            track_input = ["-i", self.source]
            if self.sample:
                track_input = ["-t", str(self.duration), *track_input]
            # Sparse subtitles can pull a shared input far ahead of its copied audio.
            subtitle_input = 2 if self.video.get("split_track_inputs", True) else 1
            source_inputs = track_input * subtitle_input
            split_encode = ["-split_encode_mode", "forced"] if supports_split_encode(FFMPEG, self.size) else []
            gpu_upload = supports_gpu_upload(FFMPEG, self.size)
            embedded = embedded_python()
            # FFmpeg can otherwise exit successfully after a frame request fails mid-stream.
            video_input = ["-xerror", "-f", "vapoursynth", "-i", ROOT / "export.vpy"] if embedded else [
                "-f", "yuv4mpegpipe", "-i", "pipe:0"]
            args = [FFMPEG, "-hide_banner", "-loglevel", "warning", "-nostdin", "-n",
                    "-progress", "pipe:1", "-stats_period", "1",
                    *(("-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu") if gpu_upload else ()),
                    "-itsoffset", str(self.video["offset"]), *input_tags, *video_input,
                    *source_inputs,
                    "-map", "0:v:0", "-map", "1:a?", "-map", f"{subtitle_input}:s?", "-map", f"{subtitle_input}:t?",
                    "-map_metadata", "1", "-map_chapters", "-1" if self.sample else "1",
                    "-c:a", "copy", "-c:s", "copy", "-c:t", "copy", "-c:v", "hevc_nvenc", "-profile:v", "main10",
                    *(() if gpu_upload else ("-pix_fmt", "p010le")),
                    "-preset", self.preset, "-tune", "hq", "-multipass", self.multipass,
                    "-spatial-aq", "1", "-temporal-aq", "1",
                    "-rc-lookahead", "32", *split_encode, "-rc", "vbr", "-b:v", f"{self.bitrate}M",
                    "-maxrate", f"{self.bitrate * 2}M", "-bufsize", f"{self.bitrate * 2}M",
                    "-g", str(round(self.target * 2)), "-color_range", "pc" if full else "tv"]
            tags = [f"range={'full' if full else 'limited'}", f"chroma_location={chroma}"]
            for option, key in (("colorspace", "color_space"), ("color_trc", "color_transfer"),
                                ("color_primaries", "color_primaries")):
                if self.video.get(key) not in (None, "unknown", "reserved"):
                    args += [f"-{option}", self.video[key]]
                    tags.append(f"{option}={self.video[key]}")
            filters = ["setparams=" + ":".join(tags)]
            sar = output_sar(self.video, self.size)
            if sar != 1:
                filters.append(f"setsar=sar={sar}:max=65535")
            if gpu_upload:
                filters += GPU_UPLOAD
            args += ["-vf", ",".join(filters), "-chroma_sample_location", chroma]
            args += ["-flush_packets", "1", "-cluster_time_limit", "1000",
                     "-max_interleave_delta", "1000000", self.path]
            env = dict(os.environ, PYTHONIOENCODING="utf-8", RIFE_JOB=str(self.config), **embedded)
            with self.log.open("wb") as log:
                log.write(b"Frame transport: embedded VapourSynth\n" if embedded else b"Frame transport: Y4M pipe\n")
                log.write(b"Encoder input: P010 converted on the GPU\n" if gpu_upload
                          else b"Encoder input: P010 converted in system memory\n")
                log.flush()
                if not embedded:
                    worker = subprocess.Popen([PYTHON, ROOT / "render.py", self.config],
                                              stdout=subprocess.PIPE, stderr=log, env=env, **HIDDEN)
                with subprocess.Popen(args, stdin=worker.stdout if worker else subprocess.DEVNULL,
                                      env=env, stdout=subprocess.PIPE,
                                      stderr=log, encoding="utf-8", errors="replace", **HIDDEN) as encoder:
                    self.encoder = encoder
                    if worker:
                        worker.stdout.close()
                    if self.cancel.is_set():
                        self.stop_worker(encoder)
                    try:
                        monitor = subprocess.Popen(
                            [*GPU_QUERY, "--query-gpu=utilization.gpu,utilization.encoder,memory.used", "-l", "2"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, **HIDDEN)
                        threading.Thread(target=self.sample_gpu, args=(monitor,), daemon=True).start()
                        counters = subprocess.Popen(
                            ["powershell", "-NoProfile", "-Command", ENGINE_3D % encoder.pid],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, **HIDDEN)
                        threading.Thread(target=self.sample_3d, args=(counters,), daemon=True).start()
                    except OSError:
                        pass  # no nvidia-smi: the stats table shows zeros for GPU load
                    progress = {}
                    for line in encoder.stdout:
                        key, _, val = line.strip().partition("=")
                        progress[key] = val
                        if key == "progress":
                            frame = int(progress.get("frame", "0"))
                            self.measure(frame)
                            # FFmpeg's own average counts the wait for the first frame; prefer ours.
                            fps = self.stats["fps"] if self.stats else float(progress.get("fps", "0"))
                            self.events.put(("progress", (frame / float(self.target), fps)))
                            progress.clear()
                    encoded = encoder.wait()
                if encoded or self.cancel.is_set():
                    self.stop_worker(worker)
                produced = worker.wait() if worker else 0
                if self.first:
                    log.write(f"First encoded progress after {self.first[0] - started:.2f} s\n".encode("ascii"))
                log.write(f"Export process elapsed {time.monotonic() - started:.2f} s\n".encode("ascii"))
            if self.cancel.is_set():
                self.events.put(("cancelled", None))
            elif encoded or produced:
                raise RuntimeError("Video processing failed.")
            else:
                with self.file_lock:
                    self.path.rename(self.output)
                    self.path = self.output
                self.events.put(("complete", self.output))
        except Exception as error:
            self.events.put(("error", str(error)))
        finally:
            try:
                for sampler in (monitor, counters):
                    if sampler:
                        sampler.kill()
                self.stop_worker(worker)
                self.config.unlink(missing_ok=True)
            finally:
                if lock is not None:
                    lock.close()
                self.done.set()

    def watch(self):
        if self.done.is_set():
            url = str(self.path)
        else:
            if self.preview is None:
                self.preview = Preview(self)
            url = self.preview.url
        subprocess.Popen([PLAYER, "--no-config", "--hwdec=auto-safe", "--force-media-title=RIFE export",
                          "--cache=yes", "--cache-secs=10", "--cache-pause=yes", "--cache-pause-wait=2",
                          "--", url], **HIDDEN)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RIFE Movie Converter")
        self.geometry("1130x1030")
        self.minsize(1120, 1010)
        self.source = None
        self.job = None
        self.player = None  # the live playback mpv process
        self.events = queue.Queue()
        self.rate = tk.StringVar(value="2")
        self.model = tk.StringVar(value="Standard")
        self.resolution = tk.StringVar(value="Source")
        self.upscale = tk.StringVar(value="Off")
        self.sharpness = tk.StringVar(value="Auto")
        self.bitrate = tk.StringVar(value="Auto")
        self.grain = tk.StringVar(value="Off")
        self.grain_method = tk.StringVar(value=GRAIN_METHODS[0])
        self.deblock = tk.StringVar(value="Off")
        self.bars = tk.StringVar(value=BARS[0])
        self.parallel = tk.StringVar(value="1")
        self.encoder_quality = tk.StringVar(value=next(iter(ENCODERS)))
        # The options table, by its name in settings.json. Saved on close and when an export starts.
        self.settings = {"resolution": self.resolution, "upscale": self.upscale, "sharpness": self.sharpness,
                         "model": self.model, "rate": self.rate,
                         "bitrate": self.bitrate, "grain": self.grain, "grain_method": self.grain_method,
                         "deblock": self.deblock, "parallel": self.parallel, "encoder": self.encoder_quality,
                         "bars": self.bars}
        self.live = None
        try:
            self.gpu = subprocess.run([*GPU_QUERY, "--query-gpu=name"], capture_output=True, text=True,
                                      **HIDDEN).stdout.strip().removeprefix("NVIDIA ").removeprefix("GeForce ")
        except OSError:
            self.gpu = ""
        self.detected = None
        restored = self.restore_settings()
        # First run on this PC: export at the screen's own size, enlarged with Realtime, the AI upscaler that
        # keeps up with playback. Saved choices win.
        if DISPLAY:
            for name, value in (("resolution", "Display"), ("upscale", "Realtime")):
                if name not in restored:
                    self.settings[name].set(value)
        if self.gpu:
            if "encoder" not in restored:  # the encoder last used on this card wins over its measured default
                threading.Thread(target=lambda: setattr(self, "detected", best_encoder(self.gpu)), daemon=True).start()
            self.title(f"RIFE Movie Converter — {self.gpu}")
        self.movie = tk.StringVar(value="Choose a movie to get started.")
        self.description = tk.StringVar()
        self.estimate = tk.StringVar()
        self.status = tk.StringVar(value="Ready")
        self.detail = tk.StringVar(value="Play the converted file in mpv while the export runs.")
        self.percent = tk.DoubleVar()
        self.build()
        self.rate.trace_add("write", self.update_estimate)
        self.resolution.trace_add("write", self.update_estimate)
        self.upscale.trace_add("write", self.upscale_changed)
        self.bitrate.trace_add("write", self.update_estimate)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(250, self.poll)

    def build(self):
        panel = ttk.Frame(self, padding=24)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="RIFE Movie Converter", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        pick = ttk.Frame(panel)
        pick.pack(fill="x", pady=(16, 4))
        self.pick = ttk.Button(pick, text="Choose movie…", command=self.choose)
        self.pick.pack(side="left", padx=(0, 12))
        ttk.Label(pick, textvariable=self.movie, wraplength=500).pack(side="left", fill="x")
        ttk.Label(panel, textvariable=self.description).pack(anchor="w", pady=(0, 10))
        table = ttk.Frame(panel)
        table.pack(fill="x", pady=6)
        table.columnconfigure(2, weight=1)
        for column, heading in enumerate(("Option", "Value", "Description")):
            ttk.Label(table, text=heading, font=("Segoe UI", 9, "bold")).grid(
                row=0, column=column, sticky="w", padx=(0, 16), pady=(0, 4))
        ttk.Separator(table).grid(row=1, column=0, columnspan=3, sticky="ew", pady=(0, 4))
        self.resolution_option = ttk.Combobox(table, textvariable=self.resolution, values=tuple(RESOLUTIONS),
                                              state="readonly", width=14)
        self.upscale_option = ttk.Combobox(table, textvariable=self.upscale, values=UPSCALERS,
                                           state="readonly", width=14)
        self.sharpness_option = ttk.Combobox(table, textvariable=self.sharpness, values=SHARPNESS, width=14)
        self.fps_option = ttk.Combobox(table, textvariable=self.rate, values=FRAME_RATES, width=14)
        self.model_option = ttk.Combobox(table, textvariable=self.model, values=MODELS,
                                         state="readonly", width=14)
        self.bitrate_entry = ttk.Entry(table, textvariable=self.bitrate, width=17)
        self.grain_option = ttk.Combobox(table, textvariable=self.grain, values=tuple(GRAIN), width=14)
        self.method_option = ttk.Combobox(table, textvariable=self.grain_method, values=GRAIN_METHODS,
                                          state="readonly", width=14)
        self.deblock_option = ttk.Combobox(table, textvariable=self.deblock, values=tuple(DEBLOCK), width=14)
        self.parallel_entry = ttk.Entry(table, textvariable=self.parallel, width=17)
        self.bars_option = ttk.Combobox(table, textvariable=self.bars, values=BARS, state="readonly", width=14)
        self.encoder_option = ttk.Combobox(table, textvariable=self.encoder_quality, values=tuple(ENCODERS),
                                           state="readonly", width=20)
        rows = (
            ("Resolution", self.resolution_option,
             "Output size. Source keeps the original size. Without upscaling the others only scale down; with "
             "upscaling the picture is enlarged to fit, for example 1080p to 2160p."),
            ("Upscaling", self.upscale_option,
             "Realtime, Film and Restore are AI upscalers for exports and live playback (Realtime: about 100 fps "
             "from 1080p to 4K on an RTX 3090). FSR (AMD), NIS (NVIDIA) and RTX Video (NVIDIA's tensor-core video "
             "upscaler) are game upscalers that mpv runs while drawing, for Play live and Game mode only; frames "
             "are generated at the source size, so live 4K keeps up at 144 fps. FSR scored highest in a film test."),
            ("Sharpness", self.sharpness_option,
             "For FSR and NIS: 0 is the softest, 1 the sharpest. Auto keeps each upscaler's own setting (FSR "
             "0.9, NIS 0.25). Too sharp shows halos around edges and makes grain crawl."),
            ("RIFE model", self.model_option,
             "Fast finds motion on a half-size picture and moves the full-size pixels, as televisions do. More "
             "than twice the speed of Standard at 4K; best at 1080p and above. Fastest finds motion once per "
             "pair of source frames on a quarter-size picture and scales it to each in-between frame, as "
             "televisions do: at 4K 6x its engine is 3x faster than Fast, and it scored 0.5 VMAF lower on "
             "withheld film frames. Lite is a smaller model at full size."),
            ("Frame multiplier", self.fps_option,
             "How many times the frame rate is multiplied. Type any number above 1, up to 32 (2.5 turns 24 fps "
             "into 60), or pick 60 fps. Whole numbers keep every original frame; other values regenerate most "
             "frames. Higher is smoother but slower, and interpolation errors show more."),
            ("Video bitrate (Mb/s)", self.bitrate_entry, BITRATE_NOTE),
            ("Grain reduction", self.grain_option,
             "Removes film grain before interpolation so it does not pulse. Pick a level or type a strength "
             "from 0 to 20. Too strong looks waxy."),
            ("Grain method", self.method_option,
             "Fast is NLMeans. Best is BM3D, which keeps more fine detail but is slower."),
            ("Deblocking", self.deblock_option,
             "Repairs blocky compression damage in low-bitrate sources with the DPIR model. Pick a level or type "
             "a strength from 0 to 100. Much slower."),
            ("Black bars", self.bars_option,
             "Ultrawide screens, Play live and Game mode only. Some films are letterboxed in some scenes and "
             "full frame in others. Crop removes the bars while a scene has them, so the picture fills the screen's "
             "height. Keep shows the frame as it is."),
            ("Parallel processing", self.parallel_entry,
             "Scales how many frames are worked on at once. 1 is the tested default. Lower it (0.5) if memory "
             "runs out; raise it (1.5 or 2) if the GPU and CPU are not busy. From 0.25 to 4."),
            ("Encoder", self.encoder_option,
             "Fastest (P3), Fast (P4) and Best (P7 two-pass) scored within 0.1 4K VMAF of each other in a film "
             "test; P3 files are about 4% bigger. On an RTX 3090 at 4K, P3 encodes about 128 fps and P4 about 94. "
             "Best is nearly free on cards with two encoder chips. The default comes from a one-time encoder test."),
        )
        for row, (name, control, description) in enumerate(rows, start=2):
            ttk.Label(table, text=name).grid(row=row, column=0, sticky="nw", padx=(0, 16), pady=4)
            control.grid(row=row, column=1, sticky="nw", padx=(0, 16), pady=4)
            ttk.Label(table, text=description, wraplength=560, justify="left", foreground="#555555").grid(
                row=row, column=2, sticky="w", pady=4)
        ttk.Label(panel, textvariable=self.estimate).pack(anchor="w", pady=(1, 12))
        actions = ttk.Frame(panel)
        actions.pack(fill="x", pady=(0, 15))
        self.start = ttk.Button(actions, text="Export movie…", state="disabled", command=lambda: self.export(False))
        self.sample = ttk.Button(actions, text="Export first 30 sec…", state="disabled", command=lambda: self.export(True))
        self.watch = ttk.Button(actions, text="Watch export", state="disabled", command=self.watch_export)
        self.play = ttk.Button(actions, text="Play live", state="disabled", command=self.play_live)
        self.preset = ttk.Button(actions, text="Realtime 4K settings", command=self.realtime_preset)
        self.game = ttk.Button(actions, text="Game mode", state="disabled", command=self.game_mode)
        self.stop = ttk.Button(actions, text="Cancel export", state="disabled", command=self.stop_export)
        for button in (self.start, self.sample, self.play, self.game, self.watch, self.stop, self.preset):
            button.pack(side="left", padx=(0, 8))
        ttk.Progressbar(panel, variable=self.percent, maximum=100).pack(fill="x", pady=(0, 10))
        ttk.Label(panel, textvariable=self.status, font=("Segoe UI", 10, "bold"), wraplength=610).pack(anchor="w")
        ttk.Label(panel, textvariable=self.detail, wraplength=610).pack(anchor="w", pady=(4, 12))
        self.tree = ttk.Treeview(panel, columns=[key for key, _, _ in STAT_COLUMNS], show="headings", height=6)
        for key, heading, width in STAT_COLUMNS:
            self.tree.heading(key, text=heading)
            self.tree.column(key, width=width, anchor="w", stretch=key == "cleanup")
        self.tree.pack(fill="x", pady=(0, 10))
        if STATS.is_file():
            with STATS.open(newline="", encoding="utf-8") as file:
                for row in list(csv.DictReader(file))[-30:]:
                    self.tree.insert("", 0, values=[row.get(key, "") for key, _, _ in STAT_COLUMNS])
        buttons = ttk.Frame(panel)
        buttons.pack(fill="x")
        self.log_button = ttk.Button(buttons, text="Open export log", state="disabled",
                                     command=lambda: os.startfile(self.job.log))
        self.log_button.pack(side="left", padx=(0, 8))
        self.stats_button = ttk.Button(buttons, text="Open stats file", command=lambda: os.startfile(STATS),
                                       state="normal" if STATS.is_file() else "disabled")
        self.stats_button.pack(side="left")

    def restore_settings(self):
        """Sets the options table to the last session's values. Returns the names it set."""
        try:
            saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        if not isinstance(saved, dict):
            return set()
        if saved.get("gpu") != self.gpu:
            saved.pop("encoder", None)  # a different card: let its own encoder test pick the default
        offered = {"resolution": RESOLUTIONS, "upscale": UPSCALERS, "model": MODELS, "grain_method": GRAIN_METHODS, "encoder": ENCODERS,
                   "bars": BARS}
        restored = set()
        for name, variable in self.settings.items():
            value = saved.get(name)
            # Typed values are checked at export. A pick list keeps its default if it no longer offers the value.
            if isinstance(value, str) and (name not in offered or value in offered[name]):
                variable.set(value)
                restored.add(name)
        return restored

    def save_settings(self):
        values = {name: variable.get() for name, variable in self.settings.items()}
        try:
            SETTINGS.write_text(json.dumps({"gpu": self.gpu, **values}, indent=1), encoding="utf-8")
        except OSError:
            pass  # remembering the options must never stop an export or block closing the app

    def choose(self):
        folder = self.source.parent if self.source else Path.home() / "Videos"
        name = filedialog.askopenfilename(initialdir=folder, title="Choose a movie",
            filetypes=[("Video files", "*.mkv *.mp4 *.mov *.m4v *.avi *.webm *.ts *.m2ts"), ("All files", "*.*")])
        if name:
            self.load_movie(Path(name))

    def load_movie(self, path):
        try:
            video, self.source_rate, self.duration = probe_movie(path)
        except (subprocess.SubprocessError, OSError, ValueError, KeyError, ZeroDivisionError) as error:
            messagebox.showerror("Could not open movie", str(error))
            return
        self.source = path
        self.video = video
        self.movie.set(path.name)
        self.description.set(
            f"{video['width']} × {video['height']}   ·   {float(self.source_rate):.3f} fps   ·   "
            f"{timecode(self.duration)}   ·   Export as {video['export_color']}"
        )
        for button in (self.start, self.sample, self.play, self.game):
            button.configure(state="normal" if button is not self.game or DISPLAY else "disabled")
        settings, reasons = movie_settings(video, self.source_rate, DISPLAY)
        for name, value in settings.items():
            self.settings[name].set(value)
        self.detail.set("Picked for this movie: " + "; ".join(reasons) + ". Change any option to override.")
        self.update_estimate()

    def target(self):
        entered = self.rate.get().strip().lower()
        if entered == "60 fps":
            return Fraction(60)
        try:
            multiplier = Fraction(entered.rstrip("x× ").replace(",", "."))
        except (ValueError, ZeroDivisionError):
            raise ValueError(RATE_ERROR) from None
        if not 1 < multiplier <= 32:
            raise ValueError(RATE_ERROR)
        return self.source_rate * multiplier

    @staticmethod
    def number(variable, low, high, error, presets=()):
        entered = variable.get().strip()
        if entered.title() in presets:
            return presets[entered.title()]
        try:
            value = float(entered.replace(",", "."))
        except ValueError:
            raise ValueError(error) from None
        if not low <= value <= high:
            raise ValueError(error)
        return value

    def get_bitrate(self):
        if self.bitrate.get().strip().lower() == "auto":
            return RESOLUTIONS[self.resolution.get()][1]
        return self.number(self.bitrate, 1, 120, BITRATE_ERROR)

    def upscale_changed(self, *_):
        # Upscaling needs a target size; 2160p is the usual one.
        if self.upscale.get() != "Off" and self.resolution.get() == "Source":
            self.resolution.set("2160p")
        self.update_estimate()

    def update_estimate(self, *_):
        if self.source:
            try:
                bitrate = self.get_bitrate()
                size = self.duration * bitrate / 8000
                upscale = self.upscale.get()
                width, height = output_size(self.video, self.resolution.get(), upscale != "Off")
                enlarged = width > self.video["width"] or height > self.video["height"]
                self.estimate.set(
                    f"{width} × {height}{f' ({upscale} upscaling)' if enlarged else ''} at "
                    f"{float(self.target()):.3f} fps   ·   "
                    f"{bitrate:g} Mb/s video   ·   About {size:.1f} GB plus audio and subtitles"
                )
            except ValueError as error:
                self.estimate.set(str(error))

    def set_busy(self, busy):
        for control in (self.pick, self.start, self.sample, self.play, self.game, self.preset, self.sharpness_option,
                        self.bitrate_entry, self.fps_option,
                        self.grain_option, self.deblock_option, self.parallel_entry):
            control.configure(state="disabled" if busy else "normal")
        for control in (self.resolution_option, self.upscale_option, self.method_option, self.encoder_option,
                        self.model_option, self.bars_option):
            control.configure(state="disabled" if busy else "readonly")
        self.stop.configure(state="normal" if busy else "disabled")

    def checked(self, live=False):
        """The options table, checked. Shows the first problem and returns None."""
        try:
            bitrate, target = self.get_bitrate(), self.target()
            model = self.model.get()
            lite_model = model == "Lite"
            if lite_model and not (RUNTIME / "plugins/models/rife_v2/rife_v4.25_lite.onnx").is_file():
                raise ValueError("Run Set Up RIFE.cmd to install the Lite model.")
            upscale = self.upscale.get()
            if upscale in LIVE_UPSCALERS and not live:
                raise ValueError(f"{upscale} upscaling runs while mpv draws the picture, so it works in Play live "
                                 "and Game mode only. For an export, choose Realtime.")
            sharpness = None
            if self.sharpness.get().strip().lower() != "auto":
                sharpness = self.number(self.sharpness, 0, 1, SHARPNESS_ERROR)
            if upscale != "Off":
                from upscale import model_files

                if self.resolution.get() == "Source":
                    raise ValueError("Upscaling: choose the output resolution, for example 2160p.")
                if upscale not in LIVE_UPSCALERS and not all((UPSCALE_MODELS / name).is_file()
                                                    for name in model_files(upscale)):
                    raise ValueError("Run Set Up RIFE.cmd to install the upscaling models.")
            if target <= self.source_rate:
                raise ValueError("The output rate must be higher than the source rate. Use a multiplier above 1.")
            grain = self.number(self.grain, 0, 20, GRAIN_ERROR, GRAIN)
            deblock = self.number(self.deblock, 0, 100, DEBLOCK_ERROR, DEBLOCK)
            parallel = self.number(self.parallel, 0.25, 4, PARALLEL_ERROR)
            if self.video.get("field_order") not in (None, "unknown", "progressive"):
                raise ValueError("This app currently supports progressive video. Deinterlace this movie first.")
            if self.video.get("color_error"):
                raise ValueError(self.video["color_error"])
        except ValueError as error:
            messagebox.showerror("Check export settings", str(error))
            return None
        return dict(bitrate=bitrate, target=target, model=model, lite_model=lite_model, upscale=upscale,
                    grain=grain, deblock=deblock, parallel=parallel, sharpness=sharpness)

    def make_job(self, options, path, sample):
        """An Export of the source with the checked options."""
        resolution, upscale, model = self.resolution.get(), options["upscale"], options["model"]
        grain, deblock, parallel = options["grain"], options["deblock"], options["parallel"]
        width, height = output_size(self.video, resolution, upscale != "Off")
        enlarged = width > self.video["width"] or height > self.video["height"]
        at_display = upscale in LIVE_UPSCALERS and enlarged
        if at_display:  # frames are generated at the source size; mpv upscales them on the GPU while drawing
            resolution = "Source"
        h, sigma = grain if isinstance(grain, tuple) else (grain, grain)  # a typed number is used as is
        fast = self.grain_method.get() == GRAIN_METHODS[0]
        cleanup = [f"{upscale} upscale"] if enlarged else []
        cleanup += [f"{'NLMeans' if fast else 'BM3D'} {h if fast else sigma:g}"] if h else []
        cleanup += [f"DPIR {deblock:g}"] if deblock else []
        target = options["target"]
        return Export(self.source, path, self.video, self.source_rate, target,
                      self.duration, options["bitrate"], sample, self.events, resolution=resolution,
                      deblock=deblock, denoise=h if fast else 0, bm3d=0 if fast else sigma,
                      parallel=parallel, encoder=ENCODERS[self.encoder_quality.get()],
                      lite_model=options["lite_model"], fast=MOTION_SHRINK.get(model, 0),
                      shared=model in SHARED_MOTION,
                      upscale=upscale if enlarged and not at_display else None,
                      display=(upscale, (width, height), options["sharpness"]) if at_display else None,
                      labels=dict(
                          gpu=self.gpu, output=f"{width}x{height}", parallel=f"{parallel:g}",
                          multiplier=f"{float(target / self.source_rate):.3g}x" + ("" if model == "Standard" else f" {model}"),
                          cleanup=" + ".join(cleanup) or "none"))

    def realtime_preset(self):
        """Realtime upscaling to 4K, Fastest frame generation at 3x and the P3 encoder."""
        for name, value in REALTIME_PRESET.items():
            self.settings[name].set(value)
        self.status.set("Realtime 4K settings")
        self.detail.set("1080p to 4K with 3x frames. On an RTX 3090 this exports at 1.54x playback speed and plays "
                        "live in mpv. Choose 2 as the multiplier for more headroom.")

    def game_mode(self):
        """Upscale to the display, generate frames up to its refresh rate, and play live."""
        width, height, refresh = DISPLAY
        # Whole multipliers only: the packed engines make every in-between frame of a pair in one call, up to 6x.
        multiplier = max(2, min(6, int(refresh / float(self.source_rate) + 0.01)))
        for name, value in GAME_PRESET.items():
            self.settings[name].set(value)
        self.rate.set(str(multiplier))
        self.play_live(fullscreen=True)
        self.status.set(f"Game mode: {width} × {height} at {float(self.source_rate) * multiplier:.2f} fps "
                        f"({multiplier}x) for a {refresh} Hz display")

    def play_live(self, fullscreen=False):
        options = self.checked(live=True)
        if options is None:
            return
        if self.player and self.player.poll() is None:
            self.player.terminate()  # one live player at a time; both would share the GPU
        self.save_settings()
        try:
            self.player = self.make_job(options, CACHE / "live.mkv", False).play_live(fullscreen, self.bars.get() == BARS[0])
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not start live playback", str(error))
            return
        self.status.set("Live playback started in mpv")
        self.detail.set("The first time at a new size or setting, mpv shows a black picture for a few minutes while "
                        "the GPU engines are built. Exporting a 30-second sample with the same settings builds them too.")

    def export(self, sample):
        options = self.checked()
        if options is None:
            return
        bitrate, target, upscale = options["bitrate"], options["target"], options["upscale"]
        resolution = self.resolution.get()
        width, height = output_size(self.video, resolution, upscale != "Off")
        enlarged = width > self.video["width"] or height > self.video["height"]
        size_tag = ("" if resolution == "Source" else f"{resolution}-") + (f"{upscale}-" if enlarged else "")
        suffix = f".RIFE-{size_tag}{float(target):.3f}fps" + (".sample" if sample else "")
        name = filedialog.asksaveasfilename(initialdir=self.source.parent,
            initialfile=f"{self.source.stem}{suffix}.mkv", defaultextension=".mkv",
            filetypes=[("Matroska movie", "*.mkv")], confirmoverwrite=False, title="Save interpolated movie")
        if not name:
            return
        path = Path(name)
        if path.suffix.lower() != ".mkv" or path.exists() or path.with_suffix(".partial.mkv").exists():
            messagebox.showerror("Choose a new MKV name", "Use a new .mkv name. A movie or partial export with that name may already exist.")
            return
        expected = min(self.duration, 30) if sample else self.duration
        if shutil.disk_usage(path.parent).free < (expected * bitrate * 125000 * 1.25 + 100_000_000):
            messagebox.showerror("Disk space", "Choose a drive with more free space for this bitrate.")
            return
        self.save_settings()
        if self.job and self.job.preview:
            self.job.preview.close()
        self.live = None
        self.job = self.make_job(options, path, sample)
        self.percent.set(0)
        self.set_busy(True)
        self.watch.configure(state="disabled")
        self.status.set("Preparing upscaling and RIFE…" if enlarged else "Preparing RIFE…")
        self.detail.set("The first export at a resolution can take a few minutes to prepare the GPU engines.")
        threading.Thread(target=self.job.run, daemon=True).start()

    def stop_export(self):
        self.job.cancel_render()
        self.stop.configure(state="disabled")
        self.status.set("Cancelling…")

    def watch_export(self):
        try:
            self.job.watch()
        except OSError as error:
            messagebox.showerror("Could not open player", str(error))

    def poll(self):
        if self.detected:
            if self.encoder_quality.get() == next(iter(ENCODERS)) and not (self.job and not self.job.done.is_set()):
                self.encoder_quality.set(self.detected)
            self.detected = None
        while not self.events.empty():
            event, data = self.events.get_nowait()
            if event == "progress":
                rendered, fps = data
                if stats := self.job.stats:
                    values = [stats[key] for key, _, _ in STAT_COLUMNS]
                    if self.live:
                        self.tree.item(self.live, values=values)
                    else:
                        self.live = self.tree.insert("", 0, values=values)
                self.percent.set(min(99.9, rendered * 100 / self.job.duration))
                self.status.set(f"Exporting   {timecode(rendered)} / {timecode(self.job.duration)}")
                speed = fps / float(self.job.target)
                if rendered >= 5 and self.job.path.is_file():
                    self.watch.configure(state="normal")
                if speed > 0:
                    left = max(0, self.job.duration - rendered)
                    bank = max(0, self.job.duration * (1 - speed))
                    hint = (f"   ·   For uninterrupted playback, wait for about {timecode(bank)} rendered."
                            if bank > rendered else "   ·   Playback can start with the current buffer.")
                    self.detail.set(f"{speed:.2f}× playback speed   ·   {timecode(left / speed)} estimated remaining{hint}")
            else:
                self.set_busy(False)
                if stats := self.job.stats:
                    # Rewrite the whole (small) file so rows from older versions gain any new columns.
                    rows = []
                    if STATS.is_file():
                        with STATS.open(newline="", encoding="utf-8") as file:
                            rows = list(csv.DictReader(file))
                    with STATS.open("w", newline="", encoding="utf-8") as file:
                        writer = csv.DictWriter(file, [key for key, _, _ in STAT_COLUMNS], restval="",
                                                extrasaction="ignore")
                        writer.writeheader()
                        writer.writerows([*rows, stats])
                    self.stats_button.configure(state="normal")
                if event == "complete":
                    self.percent.set(100)
                    self.status.set("Export complete")
                    self.detail.set(f"{data.name}   ·   {data.stat().st_size / 1e9:.2f} GB")
                    self.watch.configure(state="normal")
                elif event == "cancelled":
                    self.status.set("Export cancelled")
                    self.detail.set("Any frames already written are in the .partial.mkv file.")
                else:
                    self.status.set("Export stopped")
                    self.detail.set(data + (" See the export log for details." if self.job.log.exists() else ""))
            if self.job.log.exists():
                self.log_button.configure(state="normal")
        self.after(250, self.poll)

    def close(self):
        self.save_settings()
        if self.job and not self.job.done.is_set():
            if not messagebox.askyesno("Export is running", "Cancel the export and close the app?"):
                return
            self.job.cancel_render()
            self.after(100, self.wait_to_close)
            return
        self.destroy()

    def wait_to_close(self):
        if self.job.done.is_set():
            self.destroy()
        else:
            self.after(100, self.wait_to_close)


if __name__ == "__main__":
    # "app.py --game <movie>": Game mode from Explorer's right-click menu, without showing the app.
    if len(sys.argv) == 3 and sys.argv[1] == "--game":
        app = App()
        app.withdraw()
        app.save_settings = lambda: None  # a shortcut launch leaves the app's own options as they were
        if not DISPLAY:
            messagebox.showerror("Game mode", "Windows did not report the screen's size and refresh rate.")
        else:
            app.load_movie(Path(sys.argv[2]))  # shows its own error if the file is not a movie
            if app.source:
                app.game_mode()  # mpv keeps playing after this process exits
        app.destroy()
        sys.exit()
    app = App()
    if PREFERRED_MOVIE.is_file():
        movie = Path(PREFERRED_MOVIE.read_text(encoding="utf-8").strip())
        if movie.is_file():
            app.after(100, lambda: app.load_movie(movie))
    app.mainloop()
