# Krea 2 Regional LoRA 0.7.1

**New since 0.6.0**: Three-character layouts, pairwise swaps, shared adapter weights, experimental batch face refinement and a Performance panel.

**Compatibility fix** — Unified Regional now supports LoRAs that train the Krea 2 text fusion projector. Previously these could fail with `Unexpected Krea 2 text shape`. Existing prompts and strengths can be reused.

Place two or three characters in one scene. [Installation](#installation) · [Prompting guide](#basic-prompting-guide) · [Turbo settings](#generation-method-in-turbo)

## Three characters

Select **3 characters** in the regional toolbar. Use the Left, Center and Right buttons to edit one card at a time. The active strength takes effect directly. Apply copies the saved strength and inserts the trigger. Each position supports up to four active LoRAs, including the primary identity.

In Turbo use Unified Regional, batch size 1 and a landscape canvas. Give each character a distinct position in the shared scene. Fill the three prompt fields or include all three markers in order in each queued request.

```text
A waist-up studio portrait of exactly three friends facing the camera. White shirt on the left, green in the center, blue on the right. [L] triggerA [C] triggerB [R] triggerC
```

- Side by side starts with equal thirds. Use Custom boxes and Fast Preview for uneven placements. Box priority wins overlaps, then the earlier position wins. Presets are separate for pairs and trios.
- Auto Composition only adjusts unambiguous detections. By default face and body refinement run sequentially and start off for a new trio. Use Skip in Face assignment to avoid unnecessary passes.
- Select any two positions and click **Swap**. The third character and all boxes stay in place. Switching back to two restores the previous layout. Remove the center marker and its description from any inline prompt.
- Raw uses spatial LoRAs only. Put all descriptions and triggers in the main prompt without markers. Classic, Hug and asymmetric split presets remain available for pairs.
- GPU staging leaves 5 GiB of reported free VRAM for the pipeline. It uses up to 512 MiB for partial staging or up to 768 MiB when the entire stack fits. Later allocations can still exhaust VRAM. See `budget_mib`, `staged_mib` and `adapter_mib` in execution metadata.

## Basic prompting guide

Start with **Krea 2 Turbo → Unified Regional (Recommended)** and batch size 1. Pick a different LoRA for each side. Load each only once, in its character card. Check the trigger and use the strength that worked for that LoRA in a solo portrait.

Describe the scene, clothing and actions once in the main prompt. Assign details by position. Start with **only the identity triggers** in the two character fields. Replace `triggerA` and `triggerB` with your own triggers.

| Field | Example |
|---|---|
| Main prompt | A waist-up photo of two friends sharing a side hug in a garden, both facing the camera. The person on the left wears a white sweater. The person on the right wears a black denim jacket. |
| Left prompt | triggerA |
| Right prompt | triggerB |
| Regional layout | Hug |

**One-field alternative.** Paste this into the main prompt. The markers override the two character fields. Removing the markers restores those fields.

```text
A candid photo of two friends at a café, seated side by side. The person on the left wears a green shirt and holds a cup. The person on the right wears a navy jacket and smiles. [L] triggerA [R] triggerB
```

- **Extra person?** Mention the pair once in the shared scene. Remove repeated subject counts such as “one woman” and “single woman” from the character descriptions. Keep the same seed while testing. Boxes guide placement but cannot guarantee a head count.
- **Weak likeness?** Check each trigger, remove conflicting hair or eye descriptions and keep both faces visible. Leave individual face refinement on and output mask overlay off. Check `face_left` and `face_right` in the console summary to see whether each pass ran.
- **Multiple requests?** In paragraph queue mode, include a full scene and one ordered `[L]` and `[R]` pair per paragraph, separated by a blank line.
- **Raw** uses the main prompt and spatial LoRAs only. Use Turbo for separate character prompts and face refinement.

### Prompt routing (Turbo)

Both switches are optional and off by default. Use the example above without either switch for the most control.

- **Off** (default) keeps your scene and all character prompts unchanged.
- **Smart** moves descriptions to the shared scene before encoding. For example, `Two friends. [L] triggerA wearing red [R] triggerB wearing blue` becomes `Two friends. Person on the left: wearing red. Person on the right: wearing blue [L] triggerA [R] triggerB`. Local rules handle each queue item individually. Previously enabled routing uses this mode.
- **Smart + AI** runs Smart first, then asks WanGP's configured Prompt Enhancer to simplify the scene. The plugin reattaches the original triggers. Enable Prompt Enhancer in WanGP and use on-demand mode to avoid double enhancement. A remote provider receives the scene if configured. A local engine may temporarily offload models. Missing support or an unusable response falls back to Smart.
- **Preview processed prompt** displays each prompt including optional box framing. Original fields stay editable. The last 64 scene and trigger combinations are cached across seeds. In image metadata, `k2_execution.processed_prompt.combined` contains the copyable prompt with all markers alongside the shared and per-character fields. `AI returned unchanged prompt` means the enhancer returned the Smart scene unchanged apart from possible whitespace differences. Smart may still have moved descriptions. Review AI output for changed attributes or swapped sides.
- Enter missing triggers in the **Trigger** boxes. Saving defaults is optional. Each description must start with its trigger, optionally after “On the left,” or “On the right,” respectively. If either match fails, both prompts stay intact. Check `prompt_routing` in the console. Put extra activation words in the shared scene if you need them there. With several triggers per region, prefer manual placement and leave routing off.
- **Individual face prompt** uses each matched trigger with a short single-person description during face refinement only. Use it experimentally if the full scene appears inside a face. Keep denoise around 0.45–0.50. Higher values can change expression, scale and lighting. If a face looks pasted on, reduce denoise or turn refinement off.

## Generation method in Turbo

**Unified Regional (Recommended)** encodes one scene and applies each character's text LoRA to its own description. Fill every character field or write `scene [L] left [R] right` (insert `[C] center` before `[R]` for trios) in each request. Use batch size 1. Spatial strength still comes from each character card. Advanced settings → Text Fusion Strength controls the text projections independently.

Selecting Unified or clicking **Restore recommended settings** sets text fusion to 1.3, face denoise to 0.45, automatic face assignment and detail multipliers to 1.0. Body refinement and early boost start off. This preserves prompts, character strengths and layout. Turn off **Refine faces individually** for faster sampling. Two extra face passes can roughly double runtime and may change expressions. Detection can skip unclear faces.

**Classic Regional (Legacy)** keeps the original routing and early attention controls. Use this for spatial-only generation with empty character descriptions. Previously saved layouts without a method use Classic. Raw remains spatial only.

## Composition in Turbo

Fast Preview filenames start with `PREVIEW_Krea2_` and include the date, time, resolution, step count and seed. Final generations keep the filename settings from the main form.

**Auto Composition** is optional in Unified Regional. It checks the predicted clean image halfway through sampling (step 4 of 8) and retries at step 6 if needed. When all faces have unique assignments it protects their local regions during the remaining steps. Ambiguous detections leave the original regions in place. This is independent of final face refinement. See `protection.attempts` in the console. It cannot remove an extra person.

**Fast Preview** is available under Custom boxes on current WanGP versions with shared generation queues. Tested with WanGP 21.33.

1. Set the main prompt, adapters, strengths and resolution. Choose **Preview steps** and click **Generate Fast Preview**. Try 1 for rough silhouettes, 2 for manual placement, 3 for more detail or 4 (default) for clearer faces. WanGP queues only the first request without detail passes. The draft is saved like a normal gallery image. A random seed becomes a fixed seed in the form. Preview steps do not change the final sampling steps or Auto Composition timing.
2. Draw directly, even if no faces are detected. With one detection per character you can click **Suggest boxes**. The leftmost detected face goes to slot 1. **Prevent face overlap** splits suggested regions between the faces along their strongest separation axis for pairs or horizontally for trios. Toggle it and suggest again to compare. Manual boxes remain editable. Use **Show detected faces** to check the detector.
3. Click WanGP **Generate** for the final image. The draft estimates placement. Changing boxes can change the result even at the same seed. Boxes control adapter influence and do not move subjects reliably.

Changing the main prompt, seed, resolution or characters may invalidate the draft. Recheck it after changing any generation settings. **Clear preview** detaches the canvas only. **Reset boxes** returns to equal halves. Neither action cancels the queue or deletes images.

## Swap and composition presets

Swap characters exchanges adapters, strengths, face multipliers and separate descriptions while keeping boxes in place. Turbo also swaps each marked request in the main prompt. Check explicit words like left and right after swapping. Raw keeps the shared prompt unchanged.

Composition presets save layout, overlap priority, boundaries and routing in this browser, separately for each server address and model mode. Loading keeps the current characters, prompts and resolution.

## Character management

Expand Krea 2 Regional LoRA. Refresh LoRAs rescans the local Krea 2 folder, including subfolders. Select a file to inspect trigger and strength suggestions. Each field shows its source. Saved overrides take precedence over adjacent JSON and embedded metadata. Unknown values stay blank.

Apply uses the selected strength and prepends the trigger to the Turbo character prompt. Check for a previous trigger when changing characters. For a range, enter one value first. Raw uses the main prompt, so add its trigger manually. Save defaults writes the two fields to a separate `<stem>.regions.json` beside the adapter. Blank fields fall back to other metadata. Refresh keeps current prompts and slider settings. Requires Wan2GP with plugin web app support.

### Multiple LoRAs per character (0.6.0)

Choose **+ Add LoRA** in either character card. Select a file and edit its strength directly. A single saved strength is suggested automatically. Use **×** to remove a row. Start with a fixed seed, separated subjects and Side by side. Test each extra alone before combining them. Follow the slider author's range. Signed strength controls the adapter, but the model may still change the other character through shared attention. Keep body sliders out of face refinement.

The primary identity uses 0 to 2. Extras accept −10 to +10. For a signed slider LoRA, compare −1, 0 and +1 with a fixed seed. Zero skips the file. Remove any manually inserted trigger for a clean baseline. Negative values reverse the adapter contribution. The visual result depends on its training.

All adapters share the character's mask and prompt. Unified keeps the original Text Fusion Strength for the primary identity. Each extra multiplies that setting by its signed strength when it includes text fusion layers. In Turbo, click the person icon beside an extra to include it in individual face refinement. Gray means off (default), blue means on. Enable it for effects such as makeup or braces. The main generation and body passes still use the extra either way. Existing tasks retain their saved face settings. Stacking adds active projections and can increase memory use or change likeness. It does not create extra character regions. The initial UI allows four active adapters per character; if the first slot is Off, up to four additional slots can be active.

Turbo now uses five native settings. Character prompts and identity separation are stored inside the regional editor. Older queue/API requests with separate prompt fields are accepted. When reloading older images through the form, check both prompts and the separation mode before generating.

## Detection and diagnostics

Version 0.4.1 uses the transformer's clean image estimate (`x0`) for intermediate face detection. This reuses the current prediction without another transformer pass. Look for `"source": "x0"` and `applied_at_step` in the protection report. Final overlay rectangles alone do not confirm that protection ran during sampling.

- **Adaptive Safe** limits attention-driven movement on preset layouts. Default strength is 0.5 and maximum displacement is 4% of the image width. Custom boxes keep their original placement.
- **Face Protected** checks a decoded preview halfway through Turbo sampling and retries near 75% only for missing, enabled faces when steps remain. Requires two prompts, batch 1 and at least four steps. At eight steps the checks run at steps 4 and 6. Face assignment controls set the intermediate thresholds (0.65 and 0.75). YuNet still uses 0.85 on final images, YOLO uses 0.55 and Haar has no confidence scores. Intermediate checks reject implausible sizes, aspect ratios, duplicates and weak regional matches. See `k2_execution.protection.attempts` for scores and assignments. Each check costs an extra VAE decode. Thresholds are experimental.
- **Voronoi extension** expands custom box influence into unused space toward the nearest rectangle. Try 0.20. Priority resolves overlapping interiors. **Box framing hints** append position and apparent distance to regional descriptions based on box position and height.
- **Face assignment** uses mask coverage and distance. Check numbered detections with Output mask overlay. Assign Face 1, 2 or 3 (trios) from left to right, or skip a side. Conflicting assignments skip face refinement. Face multipliers stack with the shared detail multiplier. Detection order can change between the intermediate preview, final image and body passes.
- **Optional local models** require Ultralytics and trusted weights beside plugin.py. Select YOLOv8 to use face_yolov8m.pt with OpenCV fallback. Person silhouettes use yolov8n-seg.pt when present, otherwise OpenCV GrabCut estimates foreground. Inspect masks before relying on them.
- **Save debug files** writes private originals, masks, crop comparisons, differences and a report under the application's krea_regions_debug folder. Disabled by default. Changed pixels describe each crop before output encoding, not identity quality.

Place two or three characters in one composition. This is an experimental Wan2GP plugin. Identity separation depends on framing, the adapters and the base model.

## Installation

Install from the repository URL in the Wan2GP plugin manager, or run this command from the Wan2GP application directory:

```sh
git clone https://github.com/Javier-bat/wangp-krea2-regional-LoRA.git plugins/krea2_regions
```

Enable one copy of the plugin. Use a Wan2GP build with five available custom settings, plugin JavaScript support and the Krea 2 native LoRA preprocessor.

Optional face refinement requires OpenCV. For builds without Haar cascades (including OpenCV 5), place the [YuNet ONNX file](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) named `face_detection_yunet_2023mar.onnx` beside `plugin.py`. No model is downloaded automatically. If detection is unavailable, completed body passes are preserved.

## Detail progress and memory

The plugin releases sampling-only routing buffers before refinement. It does not unload the model, adapters or prompt cache. Below 1.5 GiB of free RAM it collects unreachable objects and checks again. The crop pixel budget drops from 768² to 512² below 1.5 GiB and to 384² below 1 GiB. Below 0.75 GiB the current crop is skipped. These thresholds are experimental and cannot prevent every allocation failure.

**Face assignment > Batch faces (experimental)** is off by default. With Face denoise enabled, it runs two or three assigned faces in one Turbo batch. Each row has its own prompt, crop, mask and enabled adapters. Crops fit inside 640 x 640 with padding. Seeds increment from the generation seed in processing order, so expect differences from sequential refinement. Leave it off for the original crop resolution. Body denoise, overlays and debug mode bypass batching. With fewer than two eligible faces, less than 3 GiB of available RAM or an incompatible pipeline the plugin attempts sequential refinement. Check `face_batch_seconds` or `batch_fallback` in `k2_execution`.

Open **Performance** and click **Refresh timings** after a request. The panel shows the latest completed regional request across the server, including drafts. Only numeric statistics are exposed.

Shared LoRAs reuse the same weights within one request. Each region retains its own signed strength and face setting. Check `k2_execution.unique_adapters` for the number of distinct files. The `seconds` field reports wall time inside the plugin, including the native base pipeline and finishing passes. Queue time, initial model loading and output saving are excluded. GPU work can overlap phases.

Watch the Wan2GP progress line during refinement. The console summary and the `k2_execution` output metadata field distinguish requested settings from completed operations. For example, `face_left` can show an applied crop with its size and denoise, or a reason such as low RAM or no unique face. Metadata requires a host and output format that preserve generation settings.

Restart WanGP and select Krea 2 Turbo in the generation form. No separate tab is required. Select a primary LoRA for each active position. Disable all primary and extra adapters for normal inference. Do not also load them globally. Disable NAG, prompt rewriting, compilation and CUDA graph capture. Use batch size 1.

## Classic Regional modes

- Fixed regions uses the selected layout. Hug reduces lower-body influence to leave room for crossed arms.
- Adaptive adjusts the boundary of a preset once after two steps using sampled query/key similarities. Overlap, extra people and mixing remain possible.
- Adaptive + individual finish adds two sequential predictions on the last step. Each uses just one regional adapter and hides the other character's text from image attention. Predictions are blended into the shared update. This costs extra time and is not a face swap.

## Placement

Select Custom boxes to place people above or below each other or at different distances. Select 1 or 2, then drag inside to move, drag a corner to resize or draw outside to replace. The selected overlap priority wins shared pixels. Boxes stay fixed even in Adaptive mode. The canvas uses the resolution selector when readable and otherwise shows a square. Coordinates are relative to the final image. Wan2GP stores these controls in `custom_settings.k2_layout`. Old preset values remain valid.

## Optional Turbo controls

Change one setting at a time and compare at the same seed.

| Control | Effect |
|---|---|
| Early attention boost (Classic) | Adds a fading bias toward the matching character text during the first half of sampling. Requires both character prompts and efficient SDPA with attention bias support. |
| Output mask overlay | Replaces the output with a tinted view of regional influence. Skips detail passes. Switch off for the final image. |
| Body denoise | Reprocesses each whole region, including any background or faces inside it. Start at 0.30. |
| Face denoise | After body refinement, looks for one unambiguous frontal face per region. Unified starts at 0.45. Profiles, occlusions and ambiguous matches may be skipped. |
| Detail LoRA multiplier | Scales all active regional adapters during crop passes only. Unified uses 1.0 by default. Classic defaults to 0.70. |

Detail passes use the same Turbo model and masked image conditioning. Each crop runs separately with a budget of 768 × 768 pixels. Global LoRAs remain active. A failed detail operation returns the original generation. Check the console for skipped faces and errors. These passes can change expression or clothing and increase runtime. The default strengths are starting points, not calibrated recommendations.

## Compatibility

Requires PyTorch with efficient or flash SDPA. Wan2GP converts adapter keys in memory, including PEFT default adapters. Only compatible linear pairs in transformer blocks and regional text fusion are routed. Global input, time and output projections are excluded. DoRA is unsupported. Results may differ from loading the same adapter globally.

The layout and separate refinement controls were inspired by [CliffNodes](https://github.com/CliffNodes/Krea2-Multi-Character-Lora-Node-with-bounding-box-Scene-and-Outfit-Edit). This plugin runs directly in Wan2GP.

## Troubleshooting

The console reports regional pairs, skipped global pairs and active projections for each side. A pinned RAM warning can affect transfer speed. If the loader reports missing matrices, check the adapter format. If the GPU backend rejects attention bias, the plugin retries without the boost. Set one adapter's strength to zero to disable it; other adapters for that character remain active.

## Planned improvements

- Evaluate batch refinement with overlapping faces, varied crop sizes and more LoRA stacks before expanding beyond three characters.

