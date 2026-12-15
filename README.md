# Krea 2 Regional LoRA 0.3.1

Place two character LoRAs in one composition. This is an experimental Wan2GP plugin. Identity separation depends on framing, the adapters and the base model.

## Installation

Install from the repository URL in the Wan2GP plugin manager, or run this command from the Wan2GP application directory:

```sh
git clone https://github.com/Javier-bat/wangp-krea2-regional-LoRA.git plugins/krea2_regions
```

Enable one copy of the plugin. Use a Wan2GP build with eight custom settings per model, plugin JavaScript support and the Krea 2 native LoRA preprocessor.

Optional face refinement requires OpenCV. For builds without Haar cascades (including OpenCV 5), place the [YuNet ONNX file](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) named `face_detection_yunet_2023mar.onnx` beside `plugin.py`. No model is downloaded automatically. If detection is unavailable, completed body passes are preserved. If available system RAM falls below 1.5 GiB before a crop, the plugin returns the original generation.

Restart WanGP and select Krea 2 Turbo in the generation form. No separate tab is required. Select two adapters in Left character LoRA and Right character LoRA. Leave both Off for normal inference. Do not also load them globally. Disable NAG, prompt rewriting, compilation and CUDA graph capture. Use batch size 1.

## Example

| Field | Value |
|---|---|
| Main prompt | A single candid photo of exactly two adult friends in a side hug, both looking at the camera, waist-up, soft daylight in a garden. |
| Left prompt | On the left, triggerA wearing a white cotton sweater. |
| Right prompt | On the right, triggerB wearing a black denim jacket. |
| Krea regions | Hug |
| Identity separation | Adaptive |

The shared prompt sets the composition, lighting and location. Each character field should describe one person and include the trigger. Use the same framing on both sides. Alternatively write `scene [L] left [R] right` in the main prompt and leave both fields blank. Without either form of regional text only spatial image adapters are applied. Raw supports spatial mode only. Edit models are excluded.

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
- Extend masks beyond box edges without mixing adjacent identities.
- Read suggested triggers and strengths from local metadata.
- Explore more characters and scene or outfit references in Krea 2 Edit.

