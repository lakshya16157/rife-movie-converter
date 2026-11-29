"""Live playback: mpv's VapourSynth filter runs the export graph (cleanup, upscaling, frame generation) on the
frames it decodes. mpv provides video_in; the app passes the settings in RIFE_JOB and its folder in RIFE_APP."""
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, os.environ["RIFE_APP"])
from render import enhance

job = json.loads(Path(os.environ["RIFE_JOB"]).read_text(encoding="utf-8"))
rate = Fraction(job["source_rate"])
clip = video_in.std.AssumeFPS(fpsnum=rate.numerator, fpsden=rate.denominator)  # noqa: F821 (set by mpv)
enhance(clip, job).set_output()
