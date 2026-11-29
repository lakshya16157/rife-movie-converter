# RTX 3090 export benchmarks

This Windows build was tested with an RTX 3090 (24 GB), a Ryzen 9 5950X, and the runtime used by upstream commit `a16c08f`. The [native 3840×2160 section](#native-38402160-exports) covers the later 4K tuning. The desktop shortcut is named **RIFE Movie Converter - RTX 3090**.

## Method

Two clips from the same Blu-ray encode of *Troy*, taken near 00:24:00 and 01:30:00, were remuxed without re-encoding. Both were 3840×1586, BT.709, at 24000/1001 fps. Tests used the source resolution, RIFE 4.25 at 2×, 10-bit HEVC, a 15.5 Mb/s video target, copied AAC audio, and disabled cleanup filters.

The timing covers the complete export, including worker startup and writing the MKV. The final comparison uses cached TensorRT engines and source indexes. Compiling an engine for a new frame size can add time to the first export. A speed of 1.00× means one second of movie exported per second of wall time.

For the quality comparison, every seventh frame of each 12-second segment was saved losslessly from the upstream renderer before encoding. This samples both original and interpolated frames. The decoded exports were compared to these same 83 reference frames per scene with SSIM and the 4K VMAF model `vmaf_4k_v0.6.1`.

## Final 30-second exports

The actual upstream and tuned app builds each exported 1,438 video frames per scene plus AAC audio. Scene A ran upstream first, and scene B ran the tuned build first.

| Scene | Upstream time | RTX 3090 time | Upstream playback speed | RTX 3090 playback speed |
|---|---:|---:|---:|---:|
| A | 40.25 s | 31.22 s | 0.745× | 0.961× |
| B | 41.00 s | 30.22 s | 0.731× | 0.992× |
| Combined | **81.25 s** | **61.44 s** | **0.738×** | **0.976×** |

The tuned build used **24.4% less wall time** for the same output, a **32.2% throughput increase**. Output sizes were 59.61 and 62.46 MB, compared with 59.25 and 62.70 MB upstream. Results apply to these two scenes and this GPU.

## Selected 12-second trials

| Configuration | Scene A wall time | Scene B wall time | Scene A SSIM | Scene B SSIM |
|---|---:|---:|---:|---:|
| Upstream P7, full-resolution multipass | 17.44 s | 17.33 s | 0.993852 | 0.994935 |
| P6 single-pass | 16.94 s | 16.66 s | 0.993775 | 0.994736 |
| P6 single-pass with CUDA graphs and FP16 RGB input/output | 13.83 s | 13.88 s | 0.993775 | 0.994736 |
| P7 full-resolution multipass with CUDA graphs and FP16 RGB input/output | 17.22 s | 17.25 s | 0.993852 | 0.994935 |
| P5 single-pass with CUDA graphs, FP16 RGB input/output, temporal AQ and 32-frame lookahead | 13.17 s | 13.20 s | 0.993726 | 0.994690 |
| Same P5 configuration with temporal AQ and lookahead disabled | 12.62 s | 12.47 s | 0.993702 | 0.994494 |

The tuned renderer uses two TensorRT streams and eight prefetched frames. Testing three streams, twelve prefetched frames, or a larger Windows pipe buffer yielded little benefit. The FP16 RGB input/output path is enabled for BT.709 2× exports. Encoding uses 10-bit HEVC.

Raising the TensorRT builder optimization level from 3 to 5 took over six minutes for a new 4K engine. With otherwise identical P6 settings, scene A changed from 13.83 to 13.80 seconds and scene B from 13.88 to 13.84 seconds. Level 3 is used in the launcher.

## Quality of the deployed preset

| 4K VMAF | Upstream | RTX 3090 launcher | P5 with temporal AQ and lookahead off |
|---|---:|---:|---:|
| Scene A | 99.765 | 99.730 | 99.676 |
| Scene B | 98.532 | 98.465 | 98.487 |
| Mean across all 166 sampled frames | 99.148 | 99.098 | 99.082 |
| Lowest sampled frame | 95.998 | 94.827 | 94.316 |

The largest paired VMAF drop for an individual sampled frame was 2.0 points. The launcher keeps both spatial and temporal adaptive quantization and 32-frame lookahead. Its scene B export was 24.43 MB versus 24.47 MB upstream. The two local MKVs in the **Benchmark samples** folder can be viewed at native resolution for a visual comparison.

## Running RIFE differently on the RTX 3090

The baseline for this comparison was the Standard model on `main` at `b2619f9`. The same PC exported three 12-second scenes near 24:00, 1:30:00 and 1:50:30 from the 3840×1586 film. Each export produced 576 frames at 2×, using 10-bit HEVC P5 at 15.5 Mb/s with AAC audio copied. The table sums the elapsed times with warm engines. Each scene used a different model order. A first export at a new size can also include engine compilation. [Published Standard and Lite weights](https://github.com/AmusementClub/vs-mlrt/releases/tag/external-models)

| Model and execution method | Time for 36 s of film | 4K VMAF against withheld film frames |
|---|---:|---:|
| Standard RIFE 4.25, mixed FP16/FP32 | 39.60 s | 87.29 |
| RIFE 4.25 Lite, same precision and full resolution | 36.47 s | 87.11 |
| Half-resolution motion estimation, native-resolution warp with FP32 coordinates | 36.53 s | 86.77 |
| Standard with 40 residual convolutions quantized to INT8 | 41.05 s | 81.99 |

The desktop app also exported the same 30-second scene with each selectable model. Standard took 29.55 s and Lite took 27.42 s. The app displayed 52.6 and 57.0 output frames/s respectively after startup. Both files contained 1,438 Main 10 video frames at 3840×1586 and 1,409 AAC packets.

To measure interpolation accuracy, every other film frame was withheld. Each model reconstructed the missing frames from their neighbors. The scores above use 72 generated frames before video encoding, in three short sequences per scene. Lite averaged 0.18 VMAF points below Standard. Its worst paired drop was 3.19 points. A crop of that frame showed a tightly spaced pattern of vertical ridges, with softer and displaced detail in Lite. In the ordinary 23.976 → 47.952 fps exports, 81 sampled generated frames from the encoded Lite output scored 99.97 on average against encoded Standard, with a minimum of 99.14. That second comparison measures agreement between models. Only the withheld frames provide a real reference for interpolation accuracy.

The INT8 experiment used symmetric activation scales calibrated on 36 frame pairs from separate timestamps, per-output-channel weight scales, and explicit ONNX quantize/dequantize operations. The motion heads and warping operations kept their existing precision. These results apply to that calibration and layer selection on this 3090. [TensorRT quantization documentation](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html)

The motion experiment ran the Standard model's flow and blend-mask prediction at half width and height, upsampled those predictions, and used them to warp and blend the original 4K RGB frames. Precision in the final sampling coordinates mattered. The first implementation scored 74.50 on the withheld frames. Explicit FP32 coordinate math and final sampling raised that to 86.77. The corrected version used about 5.1 GB of total reported GPU memory during export, versus about 7.0 GB with Lite, and scored 99.78 against the ordinary encoded Standard output.

With Lite, switching NVENC from P5 to P4 saved 0.39 seconds across the three exports combined. A 4 MiB Windows pipe saved 0.19 seconds on the single Lite scene tested. Across all three test segments, none of the 861 adjacent source-frame pairs had matching decoded-frame checksums, so an exact-duplicate shortcut would have skipped no inference on this sample.

On scene B, Lite's elapsed export times at parallel settings 1, 1.5 and 2 were 12.42, 12.69 and 12.80 seconds. Total GPU memory reported rose from 7.0 to 8.4 and 9.9 GB. The half-resolution motion prototype also finished fastest at 1 on this scene.

A separate 2.5× compatibility check used a 24-frame, 24 fps input. Both Standard and Lite produced 59 frames tagged at 60 fps. The bundled fractional scheduler stops after the first repeated final source frame. All 2× exports in the comparison produced the full expected frame count.

## Distributing work on the Ryzen 5950X and RTX 3090

The CPU decodes the source and prepares frames, TensorRT runs interpolation on the GPU, and NVENC encodes the result. At 3840×1586 and 47.952 fps, passing planar 10-bit output through a pipe moves about 876 MB of picture data per second of playback. The updated app lets FFmpeg read frames directly from VapourSynth in host RAM. It requests eight upcoming output frames at the default parallel setting, allowing the stages to overlap. FFmpeg still transfers frames to the GPU for encoding. [FFmpeg VapourSynth input implementation](https://github.com/FFmpeg/FFmpeg/blob/master/libavformat/vapoursynth.c)

These experiments used Lite, source resolution, 2×, P5 and warm engines unless indicated. Elapsed times include encoding and muxing except for the explicitly marked inference and hashing trials.

In the final app test, the same 30-second section of scene B was exported four times in direct, pipe, pipe, direct order. CPU use is the summed converter process-tree load expressed in logical cores, sampled after the first encoded frame. Host memory is the peak summed process working set during that interval. The app's fps measurement also starts at the first encoded frame.

| Final 30-second Lite runs | Elapsed | Output fps | Average logical cores | Peak host memory |
|---|---:|---:|---:|---:|
| Y4M pipe | 27.23 / 27.13 s | 57.5 / 57.7 | 11.58 / 11.74 | 6.18 / 6.16 GiB |
| Direct frames, eight requested ahead | 25.96 / 25.90 s | 61.1 / 61.1 | 7.19 / 7.01 | 6.72 / 6.71 GiB |

The direct path delivered 4.8% higher end-to-end throughput and used 39% less CPU on average. Each export had 1,438 Main 10 video frames and 1,409 AAC packets, with matching video presentation timestamps and audio packet timing. The Lite 12-second scene A export took 11.65 s versus 12.10 s through the pipe. Standard gained less on the 12-second scene B export, at 13.12 s versus 13.31 s. Sixteen queued frames gave a fast short run but took 27.08 s and 7.37 GiB in the 30-second test, so the app uses eight at the default parallel setting.

Across the two 30-second Lite comparisons, the direct output scored 99.94 and 99.95 mean 4K VMAF against the corresponding pipe output. Each comparison sampled the same 71 frame positions, mostly interpolated frames. The lowest score was 99.11. The 12-second scene A comparison averaged 99.86 over 32 positions with a minimum of 98.74. These scores measure agreement between encoded exports of the same model. A separate 2.5× HDR test with BM3D retained PQ and BT.2020 tags, 10-bit video, non-square pixels, the subtitle track, audio and a chapter.

| Alternative tested | Measured outcome |
|---|---|
| Two simultaneous workers splitting one 12-second clip on the 3090 | 16.22 s including joining, versus 14.81 s with one worker in the same harness. Rendering and hashing without encoding took 12.31 s versus 13.30 s. Both splits retained all 576 frames. |
| CPU inference alongside GPU work | A CPU-only ONNX Runtime FP32 trial using 12 inference threads produced 0.23 full-resolution Lite midpoints/s after warmup. |
| More CPU threads, decoder threads and prefetch on the pipe | 12.66 s on scene B with 24 VapourSynth threads, 12 decoder threads and 20 frames requested ahead, versus 12.35 s with the existing pipe settings. |
| One TensorRT stream | 14.48 s on scene B versus 12.35 s with two. |
| NVDEC through BestSource | With indexes cached, scene B improved from 12.35 to 11.80 s and scene A took 12.59 s versus 12.58 s. First-time indexing added about 23 s in these trials. |
| NVDEC and GPU color conversion feeding TensorRT, then downloading frames for FFmpeg | 29.91 s for 30 s of film versus 28.32 s through the original pipe. Average CPU use fell from 11.46 to 2.75 logical cores. Direct GPU-surface handoff to NVENC remains untested. |
| Half-resolution motion with a full-resolution warp and direct frame transport | 10.39 s versus 11.93 s for full-resolution Lite with the same transport on scene B. The earlier withheld-frame results above show the interpolation tradeoff. |

The two-worker experiment cut at output frame 283. Each worker could read the neighboring source frames, and the original-frame checksums matched the single-worker render. Of the generated frames, 195 had different checksums. Independently encoding the two pieces also restarted rate control. The joined output scored 99.32 mean 4K VMAF against the single-worker encode over 32 sampled frames, with a minimum of 93.31.

## Remaining optimizations for native 4K

The current build already reads VapourSynth frames directly in system RAM, reuses media and encoder probes during the app session, opens the source once when its track layout permits, and logs time to first encoded progress and total export time. The comparison point for the remaining experiments is the RTX 3090 running Lite, source resolution, 2×, P5 and direct frame transport. Measure the individual stages before choosing between the model and transport experiments.

| Priority | Candidate | How to decide |
|---|---|---|
| First measurement | Trace a short clip and a sustained export. Time indexing, engine loading, decoding, color conversion, PCIe transfers, inference, encoder waits and muxing. Record source and output fps, clock speed, temperature, power and other GPU activity. | Compare the same scene, model, cleanup, multiplier and encoder. Use the existing startup and total timings alongside the new stage timings to isolate speed drops. [NVIDIA performance measurement guide](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/measurement-techniques.html) |
| First model experiment | Cache each source frame's features in VRAM. In consecutive pairs A–B and B–C, frame B enters the Lite model's four-layer image encoder twice. Extract that subgraph and retain B's features for the next pair. Higher multipliers can also reuse features for several timepoints. | Profile the four layers first. Benchmark the saved computation against extra VRAM traffic, engine calls and possible loss of TensorRT fusion. Compare generated frames before encoding. |
| First transport experiment | Feed GPU-resident 10-bit P010 surfaces to NVENC. Start with the encoder handoff alone. Keep the same P5 options, timestamps and FFmpeg track muxing. | Compare the final MKV time against direct VapourSynth. The previous GPU prototype still downloaded frames and lost on wall time. Validate chroma location, 10-bit range, SDR and HDR ramps. [NVIDIA encoder resource guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvenc-video-encoder-api-prog-guide/index.html) |

| Part of the process | Other experiments worth testing | Where they could pay off or change the picture |
|---|---|---|
| Starting a batch | Index the next queued movie on the CPU while the current one renders. Try a persistent render worker for consecutive jobs of the same model and shape. | Measure queue completion and disk contention. A persistent worker must release the prior movie's frames, filters and metadata. |
| Reading and decoding | Try NVDEC on long or CPU-heavy sources. On slow network storage, compare direct reading with staging the compressed source on a local SSD. | Include staging and cold indexing in the timer. The previous hardware-decoder test had mixed warm results and roughly 23 s of initial indexing. |
| Preparing frames | Reuse decoded neighbor frames and packed model inputs on the GPU. For supported formats, test one kernel for color conversion, padding and writing the input tensor. | Verify matrix, range, chroma siting, dither and edge pixels. Preserve the original YUV frames for integer-rate output. |
| CPU, RAM and PCIe | Tune decoder threads, TensorRT streams, prefetch depth and cache budget independently. Where host transfers remain, try a bounded ring of reusable pinned buffers with asynchronous copies. | The current Parallel setting couples several controls. Keep eight frames ahead as the baseline and measure stalls, peak memory and complete export time. [NVIDIA transfer measurement guide](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html) |
| TensorRT execution | Try a fixed midpoint engine for 2× with the timepoint fixed at 0.5. Inspect the compiled engine for remaining grid construction, tensor reformatting and launch gaps. Try two adjacent pairs per batch only if the trace shows spare execution capacity. | Compare engine build cost, steady throughput, memory and output against the current two-stream engine. Some constant operations may already be folded. |
| Fractional rates | Generate frame indices and timepoints in bounded windows for long 2.5× and exact-60-fps exports. The bundled fractional scheduler builds four movie-length Python lists. | Targets startup and RAM. Match the existing rational timestamps, scene-cut behavior, frame count and final-frame convention. |
| Scene cuts and repeats | Verify that a detected cut really avoids a model invocation. For animation, slides and freezes, test an exact-repeat fast path after enabled cleanup, using all planes and confirming equality on hash hits. | Measure the fraction of eligible pairs and the cost of detection. The earlier film sample had zero exact repeats in 861 pairs. Avoid approximate freezes on slow pans, grain and fades. |
| Cleanup filters | For DPIR, sweep tile size and overlap and reuse buffers. For BM3D or NLMeans, profile a cleanup-enabled film separately and compare CPU and GPU implementations only at matched settings. | Only exports with cleanup enabled can benefit. Check temporal neighbors, tile seams, texture and grain at native resolution. |
| Black bars | For sources with encoded letterboxing, test computing motion only in the active picture, with a border for context, then restore the complete original canvas. | Conditional, with visual risk at the boundary. Check subtitles, overlays and changes of aspect ratio. The measured 3840×1586 film is already cropped. |
| Model precision | Profile the expensive layers before trying selective lower precision. Keep motion coordinates, warps and blending at validated precision. Also test CUDA graph capture independently of half-precision I/O on the HDR path. | Separate scheduling gains from precision changes. The earlier 40-convolution INT8 trial was slower and lost over five withheld-frame VMAF points versus Standard. |
| Adaptive interpolation | Try half-resolution motion estimation with a full-resolution warp on easier shots and full-resolution inference on difficult shots. Use a consistent choice across a shot. | Highest measured speed opportunity involving a picture tradeoff. Test hair, railings, occlusions, credits and pans. Score the worst shots and inspect switches in motion. |
| HEVC encoding | If the encoder is limiting throughput, try 16-frame lookahead against the current 32 while retaining temporal AQ, P5 and the same bitrate. | Check grain, dark scenes, file size and bitrate spikes. P4 saved only 0.39 s across three earlier clips, so it is a low priority. |
| Muxing, disk writes and preview | Try buffered writes for unattended exports and retain frequent flushing while watching a growing file. Measure with preview both open and closed. | Greatest potential on slow disks or shares. Preserve sparse-subtitle interleaving, track timing, chapters and seekability. |
| Several GPUs or PCs | Assign whole movies to separate GPUs first. For a single long movie, prototype scene-aligned frame ranges with neighboring source frames for RIFE and temporal cleanup. Stage the compressed source once per worker and mux original tracks centrally. | Measure transfer, slowest-worker and join time. Verify frame ordering, timestamps and quality around every join. Two workers sharing the tested 3090 already lost time. |
| Interrupted jobs | For long exports, test resumable completed segments with a manifest keyed by source and settings. | Saves repeated work after interruption. Measure the cost of restarting encoder rate control at segment boundaries and inspect the joins. |

### How to judge a candidate

Use identical source frames and settings, alternate execution order and record cold and warm timings. Include a sustained run with the GPU at operating temperature. Use the existing baseline's run-to-run variation to judge small gains. Track first-frame delay, full-export wall time, steady output fps, CPU consumption and peak RAM/VRAM separately.

For scheduling and transport changes, compare original and generated frames separately before encoding and check the finished MKV's presentation timestamps, audio, subtitles, chapters and color metadata. For model or precision changes, withhold real frames and reconstruct them. Record average and worst-scene quality, then watch those scenes at native size and playback speed. Include full-height 3840×2160 material, HDR gradients, grain, fast motion, fades and credits alongside the cropped SDR film used for the current speed baseline.

## General update and Lite green-frame verification

With the green-frame check enabled, a 30-second 3840×1586 Lite export took 25.20 and 25.27 s. The previous published Y4M build at `1dceb17` took 28.00 and 27.38 s on the same input. The finished files matched on video presentation timestamps and AAC packet bytes and timestamps. Each contained 1,438 video frames and 1,409 audio packets. The test used warm TensorRT engines, 2× and P5. The updated output scored 99.96 and 100.00 mean 4K VMAF against the prior build across 71 sampled positions per run.

Across five checks, the median media probe took 38 ms before caching and 0.32 ms when reopening the same file. The median NVENC split-mode capability probe took 320 ms. Subsequent exports at that resolution reused the in-session result. Separate tests covered audio-only, subtitle-only, combined audio and subtitles, and video-only inputs. They compared copied audio, subtitles, attachments, chapter metadata, video timestamps and HDR tags.

The reported five-second 4K clip had 114 affected frames, all at interpolated timestamps. Of those, 112 were almost entirely green and two had smaller green patches. Fresh Lite exports of the same source opening came out clean through both frame transports. Applying the production detection and frame-selection logic to the decoded faulty sample replaced all 114 frames with their preceding source frames. The other 128 frames matched pixel for pixel. Synthetic checks also covered fractional timing and valid saturated green and black frames.

### What produced the green color

FFmpeg decoded the original HEVC video in software with strict error checking and no decode errors. The bad frames contained patches where all three 10-bit YUV channels were zero. For example, about 16% of the sampled area was affected on each of frames 13 and 15, and the whole sampled area was affected on frame 17, using zero-based frame numbers. Normal limited-range black in this clip has codes `(64, 512, 512)`. The zero triplet pushes both chroma channels to their minimum, which displays as green.

A controlled test passed black, NaN and infinity through the same VapourSynth BT.709 conversion used after inference. Finite RGB black became `(64, 512, 512)`. NaN and infinity became `(0, 0, 0)` with both half- and full-precision RGB inputs. That reproduces the color signature. The encoded file alone cannot distinguish invalid floating-point model output from another fault that produces the same zeroed samples.

The Lite TensorRT path is the leading suspect because the corruption affects only generated frames. A separate system with an RTX 5070 Ti was reported to have produced the audio. Confirm whether that system also rendered the video before attributing the trigger to it. The RTX 5070 Ti and RTX 3090 have different compute capabilities, and the RTX 3090 runs did not reproduce the original failure. FP16 overflow can produce infinity and NaN. The exact failing operation and execution mode remain unconfirmed. [NVIDIA GPU compute capabilities](https://developer.nvidia.com/cuda/gpus) · [TensorRT precision and overflow](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/accuracy-considerations.html)

To isolate the trigger, use the same source frames, model, build and settings on the machine that rendered the video. Record the driver and TensorRT versions. Inspect Lite's raw RGB output for NaN and infinity before color conversion and compare it with the converted YUV before NVENC. If RGB is already invalid, repeat with CUDA Graphs disabled while keeping FP16, then test FP32 with CUDA Graphs still disabled. If the pre-encode frames are clean, compare them with a software decode of the encoded stream to narrow the investigation to the encoder handoff or encoding.

## Native 3840×2160 exports

Measured on 2026-11-22 on the same RTX 3090 and Ryzen 9 5950X, with 96 GB of DDR4-3600, TensorRT 10.16 and FFmpeg 9.0. The source was a 4K WEB release of *Hercules* (1997): HEVC Main 10, 3840×2160 SDR BT.709, 24000/1001 fps, about 6.4 Mb/s. Exports used the source resolution, 15.5 Mb/s, copied AAC and subtitles, warm engines and the first 30 seconds unless stated. Output fps is the app's own figure, counted from the first encoded frame.

Before these changes, a full-movie Fast 2× export ran at 44 fps (0.92×) and a Lite 2× export at 26.3 fps (0.55×), both with the GPU 59% busy. Measured one stage at a time, nothing in the pipeline should have been that slow:

| Stage, measured alone | Rate |
|---|---:|
| FFMS2 HEVC decoding, 8 threads | 155 fps |
| TensorRT Lite engine at 3840×2176, compute only | 31.6 frame pairs/s (63 output fps at 2×) |
| TensorRT Fast 2× engine at 3840×2176, compute only | 65 frame pairs/s |
| NVENC HEVC Main 10 at P5 | 70 fps |

### Frame cache

Wrapping the source in a counter showed FFMS2 delivering 2,186 frames for 530 source frames in a Lite 2× run: VapourSynth's 4 GB cache evicted 4K frames before the second frame pair or the output read them, and each eviction decoded again from the previous keyframe. Lite ran at 28.8 fps with the GPU 56% busy. With 6, 8, 12 or 24 GB each frame was decoded once and Lite reached 49 to 52 fps at 99 to 100% GPU. At 3840×1586 the same working set fits in 4 GB, which is why the earlier tests never hit this. The budget now grows with the frame area (6.9 GB for Standard and Lite at 3840×2160, 13.8 GB for Fast) and never exceeds half the RAM. Lite 2× in the app went from 27.6 to 48.8 fps.

### Encoder preset

With a cheap 50% blend in place of RIFE, so that only FFmpeg and NVENC limit the rate, 3× at 3840×2160 encoded at:

| Preset | fps | 4K VMAF at 15.5 Mb/s, Fast 3× | Size of 10 s |
|---|---:|---:|---:|
| P3 | 128.1 | 84.868 | 23.4 MB |
| P4 | 93.8 | 84.769 | 22.4 MB |
| P5 | 70.5 | 84.774 | 22.4 MB |
| P7 two-pass | not measured | 84.801 | 22.1 MB |

VMAF compared each encode with the uncompressed output of a 10-second scene from 10:00. A 16-frame lookahead, or turning off temporal AQ, left P5 at 70.5 and 70.7 fps, and forcing split encoding changed nothing on this single-encoder card. P5 cannot pass 72 fps at this size, so the Fast encoder choice is now P4.

### P010 on the GPU

NVENC takes P010, so FFmpeg converted every frame in system memory and NVENC then copied it again, roughly 350 MB of RAM traffic per output frame. Uploading the planar frame with `hwupload_cuda` and converting with `scale_cuda` produced the same P010 checksums on 24 decoded film frames. Fast 3× at P4 went from 57.7 to 69.1 fps.

### Packed YUV frames

With host transfers included, the 3× Fast engine fell from 36 to 29 calls/s in trtexec, with one or two streams alike: on this Windows setup the 100 MB uploads and 100 MB downloads of each call did not overlap with computation. The Fast engine now takes the frame pair as packed 10-bit YUV codes and returns packed YUV, so each frame moves 25 MB instead of 50. The engine builds the half-size RGB picture for motion from averaged Y and the chroma planes, warps Y at full size and chroma at half size, and rounds to whole codes in full precision. Calls that produce several in-between frames run the per-image encoder once instead of once per frame; the reference ONNX evaluator gave identical outputs with and without this sharing. Without encoding, Fast 3× went from 76.3 to 101.3 fps.

To check quality, every second or third source frame of a 4- or 6-second scene from 10:00 was withheld and reconstructed. Luma PSNR against the real frames, averaged over 48 or 96 generated frames:

| Model and rate | Packed YUV | Previous RGB path | YUV against RGB |
|---|---:|---:|---:|
| Fast 2× | 43.66 dB | 43.65 dB | 70.0 dB |
| Fast 3× | 38.22 dB | 38.22 dB | 65.5 dB |
| Lite 2× | 42.66 dB | 42.44 dB | 57.3 dB |
| Lite 3× | 37.63 dB | 37.50 dB | 54.2 dB |
| Standard 2× | 43.02 dB | 42.80 dB | 58.1 dB |

Chroma scores moved by less than 0.1 dB, and source frames passed through bit for bit. The 3× minimum of 15.3 dB was the same scene change in both paths.

Standard and Lite use the same packed frames at 2× and 3×. Their transfers fell from about 5 to 2 ms per call, but building the full-size network input on the GPU added about 3 ms, so 2× speed did not change: Lite ran at 48.8 fps against 49.1 on the RGB path with the new cache, Standard at 39.3 against 40.0. At 3× uploading each pair once helps: Lite ran at 40.3 fps against 37.5.

### Results

| Model and rate | Before | Now | Playback speed |
|---|---:|---:|---:|
| Fast 2× | 51.7 fps | 86.9 fps | 1.81× |
| Fast 3× | 57.3 fps | 84.5 fps | 1.17× |
| Lite 2× | 27.6 fps | 48.8 fps | 1.02× |
| Lite 3× | not measured | 40.3 fps | 0.56× |
| Standard 2× | not measured | 39.3 fps | 0.82× |
| Standard 3× | not measured | 31.9 fps | 0.44× |

"Before" is the previous build with its P5 default on the same 30 seconds; Fast 3× was measured without the audio and subtitle tracks. A 10-minute Fast 3× export held 82.9 fps (1.15×) over 43,157 frames. The GPU averaged 68.6 °C (71.3 °C at most), 1,675 MHz and 299 W, with the driver reporting its power cap, and the encoder stayed at 99%. Lite cannot reach 72 fps at this size: its engine alone needs 31.6 ms per in-between frame.

### Tried without gain

- Parallel processing 1.5 or 2 (more TensorRT streams and frames ahead): 51.6 and 51.5 fps for Fast 2×, against 51.7.
- TensorRT builder optimization level 5: 0.6% more engine throughput after an 11-minute build.
- Letting FFmpeg's CUDA filters share TensorRT's CUDA context: 69.0 against 69.1 fps.
- Skipping repeated frames, since hand-drawn animation is often held for two frames: none of 4,200 consecutive frame pairs in seven scenes were identical, and the most similar 2.7% still had local motion.

## AI upscaling before RIFE

Measured on 2026-11-28. Source: a 10-second scene (311 frames) of a 3832×1908 SDR web film, downscaled to 1916×954 with Spline36 and encoded with NVENC HEVC 10-bit at 8 Mb/s, the way a 1080p release is made from a 4K master. Each method upscaled it back to 3832×1908; VMAF compared every sixth frame (52 frames) with the real 4K frames, before video encoding. Speed is the upscaling stage alone, two TensorRT streams, fp16.

| Method | Network | Speed | 4K VMAF |
|---|---|---:|---:|
| Film | 2xBHI_small_compact_pretrain (Compact, 16 conv, 2×, pixel losses only) | 19.5 fps | **94.61** |
| Spline36 resize | — | — | 94.30 |
| Restore | Real-ESRGAN general-x4v3 + general-wdn-x4v3, 50/50, 4× averaged to 2× | 9.8 fps | 90.56 |
| not adopted | Real-ESRGAN general-x4v3 alone | 9.8 fps | 90.20 |
| not adopted | 2xNomosUni_compact_multijpg (Compact, 16 conv, 2×, GAN) | 18.8 fps | 87.93 |
| not adopted | Real-ESRGAN general-wdn-x4v3 alone | 9.6 fps | 87.87 |

In crops of a patterned quilt, the GAN-trained models replaced the weave and grain with smooth or painterly strokes; Film was sharper than Spline36 and kept the texture. In trtexec at 1920×1080 input, the 32-convolution Real-ESRGAN engine took 113 ms per frame and the 16-convolution Compact engines 58 ms, close to the 3090's fp16 tensor throughput for 64-channel 3×3 convolutions.

End to end through the app's export path, a 60-second clip of the same film at 1916×954, Film upscaling to 3840×1912, Fast RIFE 3× and P4: 35.5 fps output (0.49× playback speed), GPU 99%, encoder 41%, 7.5 GB VRAM, 4,314 frames. The time per source frame adds up as upscaling (about 51 ms) plus Fast 3× interpolation (about 35 ms), so a faster upscaling network is the only way to raise it.

### Realtime 1080p to 4K

Measured on 2026-11-28 with the same 60-second 1916×954 clip, output 3840×1912 at 71.93 fps (3×) or 47.95 fps (2×), through the app's export path.

| Upscaling | Frame generation | Encoder | Output fps | Playback speed | GPU | Encoder load |
|---|---|---|---:|---:|---:|---:|
| Film, RGB frames | Fast 3× | P4 | 35.5 | 0.49× | 99% | 41% |
| Realtime, packed YUV | Fast 3× | P4 | 66.9 | 0.93× | 100% | 76% |
| Realtime, packed YUV | Fast 2× | P4 | 63.9 | 1.33× | 100% | 75% |
| Realtime, packed YUV | Fastest 3× | P4 | 89.6 | 1.25× | 95% | 99% |
| Realtime, packed YUV | Fastest 3× | P3 | 99.7 | **1.39×** | 100% | 86% |

The last row also extracts the frame-generation outputs with `ModifyFrame` instead of `std.PropToClip`; with PropToClip the same settings ran at 95.5 fps.

Components, in trtexec at 3832×1908 output with fp16 frames: PULSE fast 2× upscaling 12.5 ms per frame (full PULSE 27.0 ms, Film 51.2 ms, Restore 100 ms); the packed 3× frame-generation engine 22.6 ms of compute per call with half-size motion and 8.2 ms with quarter-size motion, 11.3 ms with host transfers.

Quality: Realtime scored 94.02 4K VMAF on the upscaling test above (Film 94.61, Spline36 94.30, full PULSE 93.99). Its packed-YUV engine matched the RGB path at 65.4 dB PSNR. For frame generation, every third frame of the 4K scene was withheld and rebuilt at 3×: quarter-size motion scored 82.69 VMAF and 37.23 dB luma PSNR, half-size 82.97 and 37.46 dB, over 206 generated frames.

Live playback in mpv with the Realtime 4K settings, untimed with no video output: 1,200 output frames in 14.3 s including startup, 84 fps.

### Game-like playback

Measured on 2026-11-28 with the same 1916×954 clip on a 2560×1440 144 Hz monitor. "Processing" is the VapourSynth graph alone with 32 frames requested ahead; "live untimed" is mpv with no video output as fast as it can go; "live" is mpv's normal renderer (gpu-next) at real speed, counting dropped frames with an mpv script.

Changes, in order, each measured at 4K 5× and 6× (processing, output fps):

| Change | 5× | 6× |
|---|---:|---:|
| Before (mpv requested 12 frames at a time; live 6×: 80 fps) | 127 | 143 |
| Frame-generation blend in half floats, NaN guard only for Lite (engine 19.4 → 15.0 ms at 5×) | 132 | 138 |
| Unpack each plane in one resizer pass from code / 1023 (CPU unpack 138 → 289 4K frames/s) | 136 | 142 |
| Upscaler body in INT8 (12.4 → 9.7 ms) | 143 | 149 |
| Sampling grids built while small (6× engine 22.0 → 18.9 ms) | 152 | 159 |

Interpolation alone on a native 4K source, before the unpack change, stopped at 131 fps at 5× with the GPU 68% busy: the CPU unpack was the limit, which is why the one-pass unpack mattered.

Quality of each change: INT8 upscaling 94.03 VMAF against 94.02; half-float blending and the new grids changed withheld-frame luma PSNR by under 0.01 dB (quarter-size motion 37.223 dB, half-size 37.455 dB) and VMAF by about 0.2 (82.46 and 82.78).

Live, after all changes:

| Output | Rate | Live untimed | Live, real speed |
|---|---|---:|---:|
| 2560×1276 (Display) | 6× (143.86 fps) | 219 fps processing | 143.86 fps, 4–7 drops at startup, none in the next 52 s |
| 3840×1912 | 4× (95.90 fps) | — | smooth, 3 drops |
| 3840×1912 | 5× (119.88 fps) | about 136 fps | about 30 drops per second |
| 3840×1912 | 6× (143.86 fps) | about 145 fps | about 80 % of frames dropped |

At 4K the renderer's upload and drawing of every frame compete with the pipeline for the GPU; mpv's fast profile reduced 5× drops only from 538 to 451 in 25 seconds. Export at 4K 3× with P3: 110.5 fps, 1.54× playback speed.

### RTX Video Super Resolution for live 4K

mpv's `d3d11vpp=scaling-mode=nvidia` filter runs NVIDIA RTX Video Super Resolution (driver 621.01; mpv logs "NVIDIA RTX Super Resolution enabled" and accepts P010 directly). Chain for live playback: decode, VapourSynth frame generation at 1916×954 with Fast, automatic upload to D3D11, RTX VSR to 3840×1912, display.

| Live 6× (143.86 fps), real speed, gpu-next | Dropped frames |
|---|---:|
| Realtime upscaling to 3840×1912 in VapourSynth, Fastest | about 80 % |
| Frame generation at 1916×954, RTX VSR to 3840×1912 | 0 of 7,500 |

Quality, from 30 consecutive frames screenshotted in mpv at 3832×1908 (same RGB conversion for every method) and scored against the real 4K frames:

| Upscaler | 4K VMAF | Luma PSNR |
|---|---:|---:|
| Film | 92.67 | 50.46 dB |
| Spline36 | 92.07 | 50.77 dB |
| Realtime (PULSE fast, INT8) | 91.93 | 49.79 dB |
| RTX VSR (driver default quality level) | 86.22 | 50.07 dB |

The absolute VMAF here is lower than in the Y4M tests above because the frames pass through mpv's RGB screenshots; the order is what matters. RTX VSR smooths fine texture slightly, which VMAF penalizes.

### Game upscalers in mpv: FSR and NIS

FSR 1 (EASU + RCAS) and NVIDIA Image Scaling run as mpv user shaders while drawing. Quality: 30 frames rendered by mpv's `gpu` filter at 3832×1908 (same renderer, no dithering) against the real 4K frames:

| Upscaler | 4K VMAF | Luma PSNR |
|---|---:|---:|
| FSR (sharpness 0.2 stops, the port's default) | 95.19 | 47.64 dB |
| NIS (sharpness 0.25) | 92.12 | 50.20 dB |
| Realtime (PULSE fast, INT8) | 91.85 | 49.37 dB |
| Spline36 | 91.83 | 50.24 dB |

Game mode with FSR, fullscreen 2560×1440, 6× (Fast at 1916×954): 143.86 fps, 0 dropped frames in 5,000. mpv's pass timings per frame: upload 7.1 ms (overlapped, source-size frame), FSR EASU 0.069 ms, FSR RCAS 0.035 ms.

### Live upscalers on three scenes, one harness

24 frames of each of three scenes (Your Monster, dark interior; Runner, 2.4:1; You Can See Everything, 4:3), 1080p sources made from the 4K frames and encoded at 8 Mb/s, upscaled 1.25× into an mpv window of exactly the output size (gpu-next, no dithering, OSD off) and captured with window screenshots. The reference is the 4K source shown in the same window (lanczos downscale). VMAF / luma PSNR:

| Upscaler | Dark interior | 2.4:1 | 4:3 | Mean |
|---|---|---|---|---|
| FSR | 88.15 / 42.94 | 100.00 / 52.85 | 98.67 / 49.43 | 95.61 / 48.41 |
| NIS | 87.25 / 44.02 | 100.00 / 52.89 | 97.63 / 51.13 | 94.96 / 49.35 |
| Film | 85.17 / 44.83 | 99.23 / 51.48 | 96.06 / 51.31 | 93.49 / 49.21 |
| Spline36 | 84.82 / 44.93 | 99.36 / 53.95 | 95.52 / 51.63 | 93.23 / 50.17 |
| Realtime | 84.53 / 44.67 | 98.80 / 51.65 | 95.41 / 50.64 | 92.91 / 48.99 |
| RTX Video | 82.36 / 44.86 | 98.47 / 53.42 | 93.09 / 51.39 | 91.31 / 49.89 |

The first Realtime capture of the 2.4:1 scene started late while its engine built and was compared with the wrong frames (VMAF 8.5); it was captured again with the engine cached.

mpv's render passes during 4K Realtime 5× playback took 2.5 ms per frame (1.6 ms upload), about 30 % of the GPU at 120 fps on top of a pipeline that reaches 152 fps only with the GPU to itself. That is why live 4K with the app's own upscalers stops at 4×, and why the game upscalers, which run after frame generation at the source size, keep up.

### Live 4K with the app's own models

Realtime upscaling to 3840×1912 and Fastest frame generation, live in mpv's normal renderer at real speed, dropped frames counted with an mpv script:

| Change | 4K 5× (119.88 fps) | 4K 6× (143.86 fps) |
|---|---|---|
| Before | about 30 dropped per second | about 80 % dropped |
| 8-bit frames to mpv (drawing 2.5 → 1.0 ms per frame, upload 1.6 → 0.5 ms) | 10 dropped at startup, none in 4,000 frames after | 36 % dropped |
| Fastest with shared motion (6× engine 18.9 → 10.6 ms per call) | — | 6 dropped at startup, none in 7,500 frames after |

Shared motion runs RIFE once per source pair, at t = 0.5, scales the flow by 2t and 2(1 − t) for each in-between time and shifts the blend mask's odds by (1 − t)/t. On every third frame of the 4K scene withheld and rebuilt at 3×: quarter-size motion 82.32 VMAF / 36.97 dB shared against 82.46 / 37.22 dB per frame; half-size 82.70 / 37.10 dB against 82.78 / 37.46 dB. Exports with Fastest at 4K 3× and P3: 110.3 fps, 1.53× playback speed, limited by the encoder.

### Full-frame sweep at 4K

Every frame of the three scenes (311, 96 and 96), upscaled 2× to 4K. FSR and NIS ran in FFmpeg's libplacebo filter (Vulkan) with the mpv shaders, at each sharpness; Realtime and Film in their packed TensorRT engines. Sources and references were decoded with FFMS2 for every method: decoding the 2.4:1 reference with FFmpeg instead lowered every score on that scene to 72–76 VMAF, and comparing FFMS2 output with an FFmpeg-decoded reference misaligned frames. VMAF / luma PSNR:

| Upscaler | Dark interior | 2.4:1 | 4:3 |
|---|---|---|---|
| Spline36 | 92.96 / 53.30 | 98.41 / 51.10 | 93.81 / 51.38 |
| FSR 0 / 0.5 / 0.9 / 1 | 93.93 / 52.56, 94.35 / 52.11, 95.40 / 50.52, 95.97 / 49.29 | 98.96 / 50.07, 99.21 / 49.75, 99.74 / 48.60, 99.93 / 47.66 | 94.43 / 51.12, 94.94 / 50.90, 96.08 / 50.18, 96.60 / 49.55 |
| NIS 0 / 0.25 / 0.5 / 1 | 92.40 / 53.10, 95.14 / 51.32, 95.44 / 48.05, 95.02 / 44.24 | 98.38 / 51.28, 99.95 / 49.43, 99.99 / 45.70, 100.00 / 41.57 | 92.88 / 51.30, 95.85 / 50.82, 95.92 / 49.37, 95.28 / 46.88 |
| Realtime | 92.87 / 52.12 | 98.42 / 50.92 | 94.06 / 50.56 |
| Film | 93.45 / 53.12 | 98.75 / 51.62 | 94.64 / 51.20 |

Speed in the same filter, 1,555 frames from 1916×954 (looped clip), output to GPU frames: 3840×1912 in 3.25 s for Spline36, 3.43 s with FSR and 3.23 s with NIS (454 fps or more, limited by decoding).

### Repeatability of live 4K 6× with the app's own models

Realtime upscaling and Fastest frame generation at 6× (143.86 fps), mpv gpu-next at real speed, 8-bit frames:

| Clip | Output | Frames | Dropped |
|---|---|---:|---|
| Your Monster, 1916×954, run 1 | 3840×1912 | 7,500 | 6 at startup, then none |
| Your Monster, run 2 | 3840×1912 | 8,500 | 7 at startup, then none |
| Your Monster, run 3 | 3840×1912 | 8,500 | 9 at startup, then none |
| Runner, 1920×800, 2 minutes | 3840×1600 | 17,000 | 17 at startup, then none |
