# Krea 2 Regional LoRA 0.5.0.1

## Queued prompts

For paragraph queues, separate requests with a blank line. Each regional request needs its own scene and one ordered pair of [L] and [R] markers. Apply updates the selected side in every marked request, skips existing triggers and leaves unmarked requests untouched. An invalid pair blocks the entire edit and identifies the request.

## Character management

Expand Krea 2 Regional LoRA. Refresh LoRAs rescans the local Krea 2 folder, including subfolders. Select a file to inspect trigger and strength suggestions. Each field shows its source. Saved overrides take precedence over adjacent JSON and embedded metadata. Unknown values stay blank.

Apply uses the selected strength and prepends the trigger to the Turbo character prompt. Check for a previous trigger when changing characters. For a range, enter one value first. Raw uses the main prompt, so add its trigger manually. Save defaults writes the two fields to a separate `<stem>.regions.json` beside the adapter. Blank fields fall back to other metadata. Refresh keeps current prompts and slider settings. Requires Wan2GP with plugin web app support.

Turbo now uses five native settings. Both character prompts and identity separation are stored inside the regional editor. Older queue/API requests with separate prompt fields are accepted. When reloading older images through the form, check both prompts and the separation mode before generating.

## New in 0.4

Version 0.4.1 uses the transformer's clean image estimate (`x0`) for intermediate face detection. This reuses the current prediction without another transformer pass. Look for `"source": "x0"` and `applied_at_step` in the protection report. Final overlay rectangles alone do not confirm that protection ran during sampling.

- **Adaptive Safe** limits attention-driven movement on preset layouts. Default strength is 0.5 and maximum displacement is 4% of the image width. Custom boxes keep their original placement.
- **Face Protected** checks a decoded preview halfway through Turbo sampling and retries near 75% only for missing, enabled faces when steps remain. Requires two prompts, batch 1 and at least four steps. At eight steps the checks run at steps 4 and 6. Face assignment controls set the intermediate thresholds (0.65 and 0.75). YuNet still uses 0.85 on final images, YOLO uses 0.55 and Haar has no confidence scores. Intermediate checks reject implausible sizes, aspect ratios, duplicates and weak regional matches. See `k2_execution.protection.attempts` for scores and assignments. Each check costs an extra VAE decode. Thresholds are experimental.
- **Voronoi extension** expands custom box influence into unused space toward the nearest rectangle. Try 0.20. Priority resolves overlapping interiors. **Box framing hints** append position and apparent distance to regional descriptions based on box position and height.
- **Face assignment** uses mask coverage and distance. Check numbered detections with Output mask overlay. Assign Face 1 or 2 from left to right, or skip a side. Conflicting assignments skip both. Face multipliers stack with the shared detail multiplier. Detection order can change between the intermediate preview, final image and body passes.
- **Optional local models** require Ultralytics and trusted weights beside plugin.py. Select YOLOv8 to use face_yolov8m.pt with OpenCV fallback. Person silhouettes use yolov8n-seg.pt when present, otherwise OpenCV GrabCut estimates foreground. Inspect masks before relying on them.
- **Save debug files** writes private originals, masks, crop comparisons, differences and a report under the application's krea_regions_debug folder. Disabled by default. Changed pixels describe each crop before output encoding, not identity quality.

Place two character LoRAs in one composition. This is an experimental Wan2GP plugin. Identity separation depends on framing, the adapters and the base model.

## Installation

Install from the repository URL in the Wan2GP plugin manager, or run this command from the Wan2GP application directory:

```sh
git clone https://github.com/Javier-bat/wangp-krea2-regional-LoRA.git plugins/krea2_regions
```

Enable one copy of the plugin. Use a Wan2GP build with five available custom settings, plugin JavaScript support and the Krea 2 native LoRA preprocessor.

Optional face refinement requires OpenCV. For builds without Haar cascades (including OpenCV 5), place the [YuNet ONNX file](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) named `face_detection_yunet_2023mar.onnx` beside `plugin.py`. No model is downloaded automatically. If detection is unavailable, completed body passes are preserved.

## Detail progress and memory

The plugin releases sampling-only routing buffers before refinement. It does not unload the model, adapters or prompt cache. Below 1.5 GiB of free RAM it collects unreachable objects and checks again. The crop pixel budget drops from 768² to 512² below 1.5 GiB and to 384² below 1 GiB. Below 0.75 GiB the current crop is skipped. These thresholds are experimental and cannot prevent every allocation failure.

Watch the Wan2GP progress line during refinement. The console summary and the `k2_execution` output metadata field distinguish requested settings from completed operations. For example, `face_left` can show an applied crop with its size and denoise, or a reason such as low RAM or no unique face. Metadata requires a host and output format that preserve generation settings.

Restart WanGP and select Krea 2 Turbo in the generation form. No separate tab is required. Select two adapters in Left character LoRA and Right character LoRA. Leave both Off for normal inference. Do not also load them globally. Disable NAG, prompt rewriting, compilation and CUDA graph capture. Use batch size 1.

## Example

| Field | Value |
|---|---|
| Main prompt | A single candid photo of exactly two adult friends in a side hug, both looking at the camera, waist-up, soft daylight in a garden. |
| Left prompt | On the left, triggerA wearing a white cotton sweater. |
| Right prompt | On the right, triggerB wearing a black denim jacket. |
| Krea regions | Hug |
| Identity separation | Adaptive |

The shared prompt sets the composition, lighting and location. Each character field should describe one person and include the trigger. Use the same framing on both sides. Alternatively write `scene [L] left [R] right` in the main prompt to override both character fields. Apply targets the corresponding marked section. Removing the markers restores the separate fields. Without either form of regional text only spatial image adapters are applied. Raw supports spatial mode only. Edit models are excluded.

## Modes

- Fixed regions uses the selected layout. Hug reduces lower-body influence to leave room for crossed arms.
- Adaptive adjusts the boundary of a preset once after two steps using sampled query/key similarities. Overlap, extra people and mixing remain possible.
- Adaptive + individual finish adds two sequential predictions on the last step. Each uses just one regional adapter and hides the other character's text from image attention. Predictions are blended into the shared update. This costs extra time and is not a face swap.

## Placement

Select Custom boxes to place people above or below each other or at different distances. Select 1 or 2, then drag inside to move, drag a corner to resize or draw outside to replace. The selected overlap priority wins shared pixels. Boxes stay fixed even in Adaptive mode. The canvas uses the resolution selector when readable and otherwise shows a square. Coordinates are relative to the final image. Wan2GP stores these controls in `custom_settings.k2_layout`. Old preset values remain valid.

## Optional Turbo controls

Start with all extra passes off. Enable one at a time and compare at the same seed.

| Control | Effect |
|---|---|
| Early attention boost | Adds a fading bias toward the matching character text during the first half of sampling. Requires both character prompts and efficient SDPA with attention bias support. |
| Output mask overlay | Replaces the output with a tinted view of regional influence. Skips detail passes. Switch off for the final image. |
| Body denoise | Reprocesses each whole region, including any background or faces inside it. Start at 0.30. |
| Face denoise | After body refinement, looks for one unambiguous frontal face per region. Start at 0.40. Profiles, occlusions and ambiguous matches may be skipped. |
| Detail LoRA multiplier | Scales the active regional adapter during crop passes only. Starts at 0.70. |

Detail passes use the same Turbo model and masked image conditioning. Each crop runs separately with a budget of 768 × 768 pixels. Global LoRAs remain active. A failed detail operation returns the original generation. Check the console for skipped faces and errors. These passes can change expression or clothing and increase runtime. The default strengths are starting points, not calibrated recommendations.

## Compatibility

Requires PyTorch with efficient or flash SDPA. Wan2GP converts adapter keys in memory, including PEFT default adapters. Only compatible linear pairs in transformer blocks and regional text fusion are routed. Global input, time and output projections are excluded. DoRA is unsupported. Results may differ from loading the same adapter globally.

The layout and separate refinement controls were inspired by [CliffNodes](https://github.com/CliffNodes/Krea2-Multi-Character-Lora-Node-with-bounding-box-Scene-and-Outfit-Edit). This plugin runs directly in Wan2GP.

## Troubleshooting

The console reports regional pairs, skipped global pairs and active projections for each side. A pinned RAM warning can affect transfer speed. If the loader reports missing matrices, check the adapter format. If the GPU backend rejects attention bias, the plugin retries without the boost. Set a character strength to zero to disable its adapter.

## Planned improvements

- Improve face assignment for profiles, hugs and partial occlusion.
- Explore more characters and scene or outfit references in Krea 2 Edit.

