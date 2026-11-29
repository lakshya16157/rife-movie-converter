# RIFE Movie Converter

A Windows desktop app for generating intermediate video frames with RIFE 4.25 on an NVIDIA GPU, optionally after upscaling the movie with AI super resolution (for example 1080p to 4K). It exports a 10-bit HEVC MKV, copies audio and subtitles, and can play the growing export in mpv.

This RTX 3090 build starts with source resolution, 2× interpolation, and both cleanup filters off. After that it opens with the options you last used, saved in `runtime/cache/settings.json` when you close the app or start an export. Delete that file to go back to the defaults. See the [RTX 3090 benchmark results](RTX-3090-benchmarks.md) for the tested settings and quality comparison.

1. Install [64-bit Python 3.12](https://www.python.org/downloads/release/python-31210/), [7-Zip](https://www.7-zip.org/), and a current NVIDIA driver.
2. Clone or download this repository. Run **Set Up RIFE.cmd** once to download the model, FFmpeg, mpv and the GPU runtime.
3. Open **Open RIFE Movie Converter.cmd**, choose a movie, and try **Export first 30 sec**.

See [SETUP.md](SETUP.md) for GPU requirements, download sizes, and troubleshooting. Conversion and playback work offline after setup.

## Game mode

**Game mode** plays the movie the way games run with DLSS or FSR and frame generation: frames are generated at the movie's own size, then a game upscaler enlarges them to the monitor while mpv draws, fullscreen, at the monitor's refresh rate. It reads the primary display's size and refresh rate from Windows and picks the whole multiplier that fits, up to 6× (6× for 23.976 fps film on a 144 Hz screen, 5× on 120 Hz), with **FSR** and the Fast RIFE model.

On an RTX 3090 with a 2560×1440 144 Hz monitor, Game mode played 1916×954 film fullscreen at 143.86 fps with no dropped frames in 5,000. mpv reported 0.069 ms for FSR's upscaling pass and 0.035 ms for its sharpening pass per frame at 1440p; at 4K they would take about 0.23 ms together, and the frames mpv uploads stay at the source size.


**From Explorer.** Double-click **Add Game Mode to Right-Click.cmd** once. Then right-click a movie and choose **Play in Game mode** (on Windows 11, under **Show more options** or with Shift+right-click) to play it in Game mode without opening the app. It uses the options saved in the app, such as **Black bars**, and leaves them unchanged. Run the script again after moving the folder; run `"Add Game Mode to Right-Click.cmd" remove` to take the entry away. The same thing from a shortcut or a command line: `pythonw.exe app.py --game "movie.mkv"` with the Python in `runtimework-pythonScripts`.
**Live 4K with the app's own models.** Realtime upscaling (PULSE fast in INT8) and Fastest frame generation (shared motion) played 1916×954 film at 3840×1912 and 143.86 fps (6×) in mpv's normal renderer with 6 dropped frames in the first second and none in the 52 seconds after; 5× (119.88 fps) dropped 10 at startup and none after. Two changes made that possible: live playback hands mpv 8-bit frames, which halved mpv's upload of each 4K frame (its drawing fell from 2.5 to 1.0 ms per frame), and Fastest estimates motion once per source pair (the 6× engine fell from 18.9 to 10.6 ms per call). Before them, 4K 5× dropped about 30 frames a second and 6× most of them. Repeated: two more 59-second runs of the same clip dropped 7 and 9 frames at startup and none after, and a 2-minute clip of a second film (1920×800 to 3840×1600, 17,000 frames) dropped 17 at startup and none in the two minutes after.

Three game upscalers run while mpv draws. They work in Play live and Game mode only; exports use the app's own upscalers.

- **FSR**: AMD FidelityFX Super Resolution 1 (EASU upscaling, RCAS sharpening), MIT, mpv port by agyild.
- **NIS**: NVIDIA Image Scaling, MIT, mpv port by agyild.
- **RTX Video**: NVIDIA RTX Video Super Resolution in the driver, through mpv's `d3d11vpp` filter. Live 4K 6× played at 143.86 fps with no dropped frames in 7,500.

Quality: every frame of three film scenes from three movies (311, 96 and 96 frames), 1080p sources made from the 4K frames and encoded at 8 Mb/s, upscaled 2× to 4K and scored against the real 4K frames, all decoded the same way. FSR and NIS ran in FFmpeg's libplacebo filter (the renderer mpv uses), the app's models in their TensorRT engines. Sharpness is the app's 0–1 setting:

| Upscaler (sharpness) | Dark interior | 2.4:1 | 4:3 | Mean VMAF | Mean luma PSNR |
|---|---:|---:|---:|---:|---:|
| FSR (1) | 95.97 | 99.93 | 96.60 | 97.50 | 48.83 dB |
| NIS (0.5) | 95.44 | 99.99 | 95.92 | 97.12 | 47.71 dB |
| **FSR (Auto, 0.9)** | 95.40 | 99.74 | 96.08 | **97.07** | 49.77 dB |
| NIS (Auto, 0.25) | 95.14 | 99.95 | 95.85 | 96.98 | 50.52 dB |
| NIS (1) | 95.02 | 100.00 | 95.28 | 96.77 | 44.23 dB |
| FSR (0.5) | 94.35 | 99.21 | 94.94 | 96.17 | 50.92 dB |
| FSR (0) | 93.93 | 98.96 | 94.43 | 95.77 | 51.25 dB |
| Film | 93.45 | 98.75 | 94.64 | 95.61 | 51.98 dB |
| Realtime | 92.87 | 98.42 | 94.06 | 95.12 | 51.20 dB |
| Spline36 | 92.96 | 98.41 | 93.81 | 95.06 | 51.92 dB |
| NIS (0) | 92.40 | 98.38 | 92.88 | 94.55 | 51.89 dB |

More sharpening raises VMAF and lowers PSNR: VMAF rewards crisp edges, PSNR counts every changed pixel. NIS at 1 drops to 44 dB and shows halos. FSR at Auto is the default as a balance; 0.5 is closer to the source. In FFmpeg's libplacebo filter, FSR and NIS rendered 4K output at 454 frames per second or more (the decoder was the limit), against 144 needed.

**Sharpness** (Auto, or 0 to 1) sets FSR's and NIS's sharpening from the app; Auto keeps their defaults (FSR 0.9 on this scale, NIS 0.25). RTX Video's quality level (1 to 4, or Auto) is a driver setting in the NVIDIA App under RTX Video; NVIDIA documents no other way to set it. Auto lowers the level as GPU load rises, and frame generation keeps the GPU busy, so a fixed level 4 may score better than the default measured here.

**Black bars** (Crop or Keep; ultrawide screens wider than 2:1 only) handles films that are letterboxed in some shots and full frame in others, such as IMAX releases. With Crop, Play live and Game mode run cropdetect on the decoded source frames and `live-crop.lua` crops mpv's picture to the bars while they last, so the film fills the screen's height. It follows the film one to two seconds behind: cropdetect keeps the largest picture of the last 2 seconds, a crop changes only after two matching readings half a second apart, and only bars of equal height at top and bottom count, so a dark sky or floor is never cut off. On Street Fighter (2026), letterboxed 1920×824 shots inside a 1920×1040 frame, it cropped and uncropped with each switch and left a dark scene alone. Exports are never cropped.

## Realtime 1080p to 4K

Click **Realtime 4K settings**: Realtime upscaling to 2160p, the Fastest RIFE model at 3×, and the Fastest (P3) encoder. On an RTX 3090 a 60-second 1916×954 clip of a web film exported to 3840×1912 at 71.93 fps in 110.5 output frames per second, **1.54× playback speed**, with the GPU at 100% and the encoder at 93%. Without an encoder or a screen, the processing alone reached 159 fps at 6× and 152 fps at 5×.

How the time was cut, per source frame of 1080p film, from 0.49× (Film upscaling and Fast) to 1.54×:

- Upscaling with PULSE fast takes 12.4 ms of GPU time instead of 51 ms for Film, at 0.6 VMAF lower. Its 16 middle convolutions run in INT8 (9.7 ms): the 32-channel layers are limited by memory traffic, and INT8 halves it. The ranges come from film frames of four other movies; on the test scene INT8 scored 94.03 VMAF against 94.02 in half floats.
- Both engines take and return packed 10-bit YUV, the format of the frame-generation engine, as code / 1023 in half floats. Colour conversion, chroma resampling and rounding to whole codes run on the GPU; the CPU unpacks each plane in one resizer pass (289 4K frames a second against 138 with crops). Every code survives the round trip exactly.
- Fastest estimates motion on a quarter-size picture: the 3× engine computes in 8.2 ms instead of 22.6 ms for Fast at 3832×1908. On 3× withheld film frames it scored 82.46 4K VMAF against 82.78 for Fast.
- The frame-generation engine keeps full precision only for sampling positions; pixel values blend in half floats, which hold every 10-bit code exactly (luma PSNR on withheld frames changed by under 0.01 dB). Its sampling grids are scaled and reordered while small, so at 4K only the upsample and the pixel centres remain. The 6× engine went from 31 to 18.9 ms per call.
- Cut detection reads the source frames before upscaling, a quarter of the pixels, and the frame-generation outputs are taken from frame properties without reading a frame while the graph is built.
- P3 lifts the encoder limit from about 94 to about 128 fps at 4K.

## Play live

**Play live** opens the movie in mpv and runs the same processing on the frames mpv decodes: upscaling, frame generation and cleanup, with play, pause and seek. mpv requests 48 frames ahead and keeps 24 source frames decoded; with 12 the GPU idled and 4K 6× reached 110 fps instead of 145 in an untimed test. The first play at a new size or setting shows black for a few minutes while TensorRT builds engines; exporting a 30-second sample with the same settings builds them too. Live playback does not map Dolby Vision. Games and capture cards, which Veyra also enhances, are not supported: the app processes movie files.

## Export settings

- **RIFE model** defaults to **Standard**. **Lite** uses the RIFE 4.25 Lite weights at the selected output size. To keep 4K, leave **Resolution** on **Source**. Existing installations can get the weights by running **Set Up RIFE.cmd** once.
- **Fastest** works like Fast but estimates motion on a quarter-size picture, and only once per source pair: each in-between frame scales that motion to its own time and moves the blend toward the nearer source frame, as televisions do. At 4K 6× its engine takes 10.6 ms per call against 31 ms for Fast before this work. On 3× withheld film frames it scored 82.32 4K VMAF and 36.97 dB luma PSNR against 82.78 and 37.46 dB for Fast; with withheld frames the motion is three times larger than in real playback, where moving linearly between two frames fits better. It needs an output size divisible by 4 and otherwise uses half size. It is meant for 4K output; below that the quarter-size motion picture gets small.
- **Fast** estimates motion with the Standard weights on a half-size picture and uses it to move the full-size pixels, the approach televisions use. At whole multipliers up to 6 it produces every in-between frame of a source pair in one GPU call. On an RTX 3090 at 3840×2160 it exports 3× at 83 to 86 fps (1.15 to 1.19× playback speed, held over a 10-minute export) and 2× at 87 fps (1.8×); Standard exports 2× at 39 fps. An earlier build on an RTX 5070 Ti at 3840×1586 exported 3× at 109 fps (1.5×, Standard 59 fps) and 5× at 107 to 115 fps (0.9 to 0.96×, Standard 49 fps). Reconstructing withheld film frames scored 82.98 4K VMAF against 82.93 for Standard on a 30-second scene. Below 1080p the half-size motion picture gets small; prefer Standard there. The first export at a new size and multiplier builds an engine for a few minutes. Fast keeps more frames in memory: these exports peaked at 8.6 to 12.2 GiB of RAM, against 6.6 to 7.2 GiB for Standard. At 5× on the 5070 Ti the encoder mattered too: **Best** (P7 two-pass) held the same export to 86 fps, P5 single-pass reached 112.
- At whole multipliers (up to 6× with Fast, up to 3× with Standard and Lite) frames go to the GPU and back as packed 10-bit YUV, and the engine converts colour itself. Half as many bytes cross PCIe as with RGB, the CPU does no colour conversion, and the in-between frames' chroma is resampled once, as in a source frame. Against withheld film frames these frames matched or slightly beat the earlier RGB path. Other rates use RGB frames.
- Lite checks generated frames for patches of zeroed color samples that can cause green flicker. If it finds that pattern, it uses the preceding source frame at that timestamp and records the replacement in the export log.
- **Source**, **Display** (the primary monitor's size), **2160p**, **1440p**, **1080p**, and **720p** control the export resolution. Without upscaling they only scale down; downsampling uses VapourSynth Spline36 before inference and preserves the aspect ratio.
- **Picked for each movie.** Choosing a movie sets the options from the movie and the main screen, and the status line says why. A movie smaller than the screen gets **Display** with **Realtime** upscaling; one that fills it stays at **Source**. The multiplier is the whole number that reaches 60 fps without passing the refresh rate (3x for film). 4K-wide output uses **Fast** RIFE, smaller output **Standard**. Cleanup follows compression, in bits per pixel with HEVC, AV1 and VP9 counted as twice as efficient as H.264: 4K sources get none, starved encodes get Medium (under 0.05) or Light (under 0.1) deblocking, and cleaner sub-4K sources get Light grain reduction. These are rules of thumb, not measured; change any option afterwards.
- **Upscaling** (Off by default) enlarges the picture with a super-resolution network on the GPU to fit the chosen resolution, before frame generation, so RIFE interpolates the upscaled frames. Choosing it with **Source** switches the resolution to 2160p. Grain reduction and deblocking then run at the smaller source size. All choices are 2× TensorRT networks; up to 2× they read the source as is and the result is resized to the exact output on the GPU, and beyond 2× (720p to 4K) the source is first resized to half the output.
  - **FSR**, **NIS** and **RTX Video** (live only) are game upscalers that mpv runs while drawing; see [Game mode](#game-mode).
  - **Realtime** uses [PULSE fast](https://huggingface.co/Phips/PULSE) (MIT, trained on CC0 images), a 162K-parameter network trained with a pixel loss only, with its middle layers in INT8. 9.7 ms per frame from 1920×956 to 3840×1912 on an RTX 3090, a fifth of Film's time. It keeps grain and texture and is a little softer than Film.
  - **Film** uses [2xBHI_small_compact_pretrain](https://github.com/Phhofm/models/releases/tag/2xBHI_small_compact_pretrain) (CC BY 4.0), trained only with pixel losses on clean downscaled photographs. It sharpens without inventing texture and keeps grain. On an RTX 3090 it upscales 1916×954 to 3832×1908 at 19.5 fps on its own. A 60-second 1916×954 clip exported with Film to 3840×1912 and Fast RIFE at 3× (71.93 fps) ran at 35.5 fps, 0.49× playback speed, with the GPU at 99%: about 51 ms of upscaling and 35 ms of interpolation per source frame. Engine builds took 3.7 minutes before the first frame.
  - **Restore** blends Real-ESRGAN's [realesr-general-x4v3 and realesr-general-wdn-x4v3](https://github.com/xinntao/Real-ESRGAN) half and half, its default denoise strength. It repairs blur, noise and compression damage but paints over grain and fine texture. 9.8 fps for the same frames.
  - Quality test: a 10-second scene of a 3832×1908 web film was downscaled to half size with Spline36, encoded at 8 Mb/s, and upscaled back. 4K VMAF against the real frames: Film 94.61, a plain Spline36 resize 94.30, Realtime 94.02, Restore 90.56. The larger PULSE model scored 93.99 at twice Realtime's cost and was not adopted. Two other GAN-trained models, 2xNomosUni_compact_multijpg and Real-ESRGAN general alone, scored 87.93 and 90.20 and were not adopted. On a clean source no network can recover much detail that is not there; Film's gain over a resize is real but modest. Use Restore for damaged sources, and compare a 30-second sample.
  - The checkpoints are PyTorch files. The app reads them with a restricted loader that only rebuilds tensors, writes the ONNX network on first use, and TensorRT builds an engine for each input size.
- **Frame multiplier** defaults to **2**: a 23.976 fps movie becomes 47.952 fps. Type any number above 1, up to 32 (2.5 turns 23.976 fps into 59.94), or pick **60 fps**. Whole numbers keep every original frame; other values regenerate most frames. Higher multipliers take longer and need more bitrate; the app shows a bitrate guide in the settings table. RIFE skips interpolation across detected cuts.
- **Auto** uses a video bitrate based on the resolution. Enter a number to override it. The app shows an estimated size before export.
- **Grain reduction** (Off by default; Light, Medium, Strong, or a typed strength from 0 to 20) denoises before interpolation so real and generated frames match. **Method** picks **Fast (NLMeans)** or the slower, more detail-preserving **Best (BM3D)**.
- **Deblocking** (Off by default; Light, Medium, Strong, or a typed strength from 0 to 100) runs the DPIR model on the GPU to repair blocky compression damage in low-bitrate sources. It slows exports and builds its own TensorRT engine on first use.
- **Encoder** picks the NVENC preset: **Fastest (P3 single-pass)** for realtime 4K, about 128 fps on the RTX 3090 with files about 4% bigger, **Fast (P4 single-pass)**, tuned for single-encoder cards such as the RTX 3090, or **Best (P7 two-pass)**, which costs almost nothing on cards with two encoder chips. On the RTX 3090 at 3840×2160, P5 topped out near 70 fps and P4 near 94, while P3, P4, P5 and P7 two-pass scored within 0.1 4K VMAF of each other at 15.5 Mb/s. On first start the app times the card's encoder for a few seconds and picks the default; the answer is cached in `runtime/cache/gpu-defaults.json`.
- **Parallel processing** scales how many frames are worked on at once. 1 is the tested default; lower it if memory runs out.
- With the current runtime, the CPU decodes and prepares upcoming frames in RAM while TensorRT interpolates and NVENC encodes. FFmpeg reads the VapourSynth frames directly, uploads them to the GPU and converts them to P010 for NVENC there, with the same result as converting in system memory. Each export log identifies the frame transport and where P010 is made.
- The VapourSynth frame cache grows with the frame size, up to half the RAM. At 3840×2160 the former 4 GB budget evicted frames that were still needed, so FFMS2 decoded each source frame about four times and Lite ran at half speed.
- The app reuses media and encoder probe results during a session. It uses separate source readers when both audio and subtitles are present, so sparse subtitles cannot pull audio ahead of the video during export.
- The app supports progressive, constant-frame-rate SDR, HDR10, and HLG. Supported Dolby Vision Profile 5 and 8 video is mapped to HDR10. Profile 7 uses its HDR10 base layer.

## Performance table

Each export adds a row with the GPU, output size, settings, output fps, playback speed, megapixels per second, average GPU load, Task Manager's 3D load, encoder load, peak video memory, and the encoder preset. Timing starts at the first encoded frame, so engine builds do not count. Megapixels per second compares runs at different resolutions. Rows are saved to `runtime/benchmarks.csv`; copy that file between PCs to compare GPUs.

Exports use both NVENC chips on cards that have two, after a one-frame probe confirms the card accepts split encoding.

The export log records time to first encoded progress and total render and encode time. The performance table shows the rate after startup.

## Watch while exporting

Click **Watch export** to play the growing file in mpv over a local connection. If playback catches up with the export, it buffers. The app estimates how much of the movie should be ready before you start. Reopen the finished MKV for normal seeking.

## Upstream projects

[RIFE](https://github.com/hzwer/Practical-RIFE), [AMD FidelityFX Super Resolution](https://github.com/GPUOpen-Effects/FidelityFX-FSR) and [NVIDIA Image Scaling](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling) in [agyild's mpv ports](https://gist.github.com/agyild), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), [Phhofm's upscaling models](https://github.com/Phhofm/models) and [PULSE](https://huggingface.co/Phips/PULSE), [vs-mlrt](https://github.com/AmusementClub/vs-mlrt), [VapourSynth](https://www.vapoursynth.com/), [FFMS2](https://github.com/FFMS/ffms2), [Akarin](https://github.com/AkarinVS/vapoursynth-plugin), [vszip](https://github.com/dnjulek/vapoursynth-zip), [FFmpeg](https://ffmpeg.org/), [mpv](https://mpv.io/), and [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt).
