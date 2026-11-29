# To-do ideas

Written 2026-11-21, after the Fast model landed in `e63c096`. Numbers are from an RTX 5070 Ti with a Ryzen 7 9800X3D at 3840×1586 unless marked as an estimate.

## 1. Get the RTX 3090 above realtime with Fast

Nothing below has run on the 3090 yet. The estimates assume it is 30–40% slower than the 5070 Ti at interpolation, and that its encoder tops out near 75 fps at 4K P5 (it showed 67% load at 50 fps).

| 3090, Fast, 4K | Interpolation can supply | Encoder can take | Likely result |
|---|---|---|---|
| 3× (72 fps) | about 80 fps | about 75 fps | about 1.0× |
| 5× (120 fps) | about 83 fps | about 75 fps | about 0.65× |

Done on 2026-11-22 at 3840×2160: Fast 3× exports at 83 to 86 fps (1.15 to 1.19×) and 2× at 87 fps. See the [native 3840×2160 benchmarks](RTX-3090-benchmarks.md#native-38402160-exports).

- [x] Measured Fast at 3× on the 3090. P5 capped the encoder near 70 fps at 3840×2160, so the Fast encoder choice is now P4 (94 fps, same 4K VMAF).
- [x] Removed the host-side limits: frame cache sized to the frame, P010 made on the GPU, packed 10-bit YUV frames to and from the engine.
- [ ] Both GPU (96 to 99%) and encoder (99%) are now full at 3×. P3 would take the encoder to about 128 fps, but the GPU would then stop Fast 3× near 100 fps. Quarter-size motion (`fast=4`) scored 76.4 VMAF on withheld frames against 82.98 for half-size, so it stays a last resort.

## 2. Realtime playback with play, pause and seek

Build this on mpv. The mpv in `runtime/mpv` already lists a VapourSynth filter, so it can run the Fast engine live. VLC has no such hook and would need a native C plugin with its own TensorRT integration.

Playback has no encoder, which is the 3090's expected weak spot. Without encoding the 5070 Ti ran 5× at 145 fps; scaled down, the 3090 would reach roughly 105 to 110 fps. That is short of 120 but enough for 3× and 2.5×.

- [x] Write a playback script that reads mpv's `video_in`, runs the Fast engine and returns the clip. Done 2026-11-28 as `live.vpy` with upscaling; vsmlrt's `PropToClip` read frames during mpv's init and cached black frames, so plane extraction now uses `ModifyFrame`.
- [ ] Pick the rate from the display: 2.5× for a 60 Hz screen, 5× for 120 Hz. Frames above the refresh rate are wasted.
- [x] Add a **Play with frame generation** button that starts mpv with the filter (**Play live**).
- [ ] Measure seek delay and dropped frames. Engines must be built before playback starts, since a first build takes minutes.
- [ ] Check HDR sources. Their path uses full-precision frames and ran 3× at only 49 fps in a short test.

## 3. Borrow more from how televisions do it

Televisions reach 120 fps with a dedicated chip in the display path. What they do, and what Fast already copies:

| Television technique | In Fast today |
|---|---|
| Frames never leave the chip: no copies to RAM, no upload, download or encode | Partly. Frames cross PCIe as packed 10-bit YUV and P010 is made on the GPU, but they still pass through system RAM |
| Block matching with a few candidate vectors per block, a few operations per pixel | No. RIFE spends thousands of operations per pixel |
| Motion found on a small brightness-only picture, applied to the full picture | Yes, at half size, on RGB |
| One motion field per frame pair, scaled for each in-between frame | No. Motion is estimated again for every in-between frame |
| Blend or repeat frames where vectors look unreliable | Only at detected scene cuts |

- [ ] Reuse one motion field per source pair for all in-between frames. Expect halos at moving edges, as on televisions. Measure against withheld frames before keeping it.
- [ ] Cut the copies: keep decoded frames, the engine and the encoder input on the GPU. An earlier NVDEC prototype that still downloaded frames lost on wall time, so the encoder handoff is the part to prove first. On the 3090 under Windows, host transfers did not overlap with computation (the 3× Fast engine fell from 36 to 29 calls/s in trtexec once transfers were included), so every byte that stays on the GPU is throughput.
- [ ] Upload each source frame once. vstrt calls are independent, so a frame crosses PCIe twice: as the second picture of one pair and the first of the next.
- [x] Move the 10-bit colour conversion into the engine. Done for whole multipliers (up to 6× for Fast, 3× for Standard and Lite).

## 4. Known problems

- [ ] **Lite on the RTX 5070 Ti.** 2,842 of 2,880 generated frames came back invalid and were replaced by the preceding source frame, so its exports are mostly duplicated frames and its speed figures on that card mean nothing. Find the failing layer (fp16 overflow is the suspect) or hide Lite on affected cards.
- [ ] **Fast memory use.** Exports peaked at 8.6 to 10.8 GiB of RAM against 6.6 for Standard at 3840×1586, and at 10.2 to 12.2 GiB at 3840×2160 with the 13.8 GB cache budget. A 6 GB frame cache dropped 5× from 145 to 113 fps without encoding. The budget is capped at half the RAM; check behaviour on a 16 GB machine.
- [ ] **Fast above 6×, Standard and Lite above 3×, and fractional rates** still run one frame per GPU call on RGB frames. Fast 2.5× reached 70 fps on the 5070 Ti; the whole-multiplier path reaches about 110.
- [ ] **Full-size input on packed YUV.** For Standard and Lite at 4K, building the network input on the GPU (the model's own padding to 2176 rows, the 7-channel concatenation, cubic chroma upsampling) costs about 3 ms per call and cancels the transfer savings at 2×. Fusing these steps would make both models faster.
- [ ] **Fast below 1080p** is untested. The half-size motion picture gets small there.
- [ ] **Orphaned engines.** Each size, multiplier and (for packed YUV) colour matrix writes its own model and engine files under `runtime/plugins/models/rife_v2`. Nothing removes old ones. The 2026-11-22 change left the earlier RGB Fast models for whole multipliers unused, for example `rife_v4.25_fast2_2x_3840x2176.onnx`.
