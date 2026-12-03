# Test-set evaluation

_Single run of `scripts/evaluate.py` at 2026-11-29T06:29:58+00:00 on CPU. Model `resnet18` was selected on validation macro-F1 (0.9749, epoch 10). These are measured numbers from this run._

## Headline (all kept test images)
- Images: **1592**
- Accuracy: **0.9221**
- Macro-F1: **0.9223**

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Glioma | 0.994 | 0.824 | 0.901 | 398 |
| Meningioma | 0.921 | 0.889 | 0.905 | 395 |
| No tumour | 0.819 | 0.995 | 0.898 | 400 |
| Pituitary tumour | 0.990 | 0.980 | 0.985 | 399 |

![Confusion matrix](confusion_matrix.png)

Rows show the dataset label and columns the predicted label. Each cell gives the count and the share of its row.

## Secondary: one image per content group
The test set has duplicate groups (see `splits_summary.md`). Counting each group once (n=1182) gives accuracy **0.9061** and macro-F1 **0.8634**.

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Glioma | 0.993 | 0.824 | 0.901 | 358 |
| Meningioma | 0.926 | 0.897 | 0.911 | 378 |
| No tumour | 0.494 | 0.987 | 0.658 | 77 |
| Pituitary tumour | 0.989 | 0.978 | 0.984 | 369 |

## Errors
- Total errors: 124 of 1592
- **Tumour images predicted as no tumour: 88** (Glioma: 47, Meningioma: 39, Pituitary tumour: 2)
- No-tumour images predicted as a tumour: 2

| dataset label | predicted | count |
|---|---|---|
| Glioma | No tumour | 47 |
| Meningioma | No tumour | 39 |
| Glioma | Meningioma | 23 |
| Pituitary tumour | Meningioma | 5 |
| Meningioma | Pituitary tumour | 4 |
| No tumour | Meningioma | 2 |
| Pituitary tumour | No tumour | 2 |
| Meningioma | Glioma | 1 |
| Pituitary tumour | Glioma | 1 |

![Sample errors](test_errors.png)

### Tumour images predicted as no tumour

| file | dataset label | p(no tumour) |
|---|---|---|
| `Testing/glioma/Te-gl_1.jpg` | Glioma | 0.540 |
| `Testing/glioma/Te-gl_102.jpg` | Glioma | 0.990 |
| `Testing/glioma/Te-gl_103.jpg` | Glioma | 0.936 |
| `Testing/glioma/Te-gl_126.jpg` | Glioma | 0.433 |
| `Testing/glioma/Te-gl_129.jpg` | Glioma | 1.000 |
| `Testing/glioma/Te-gl_133.jpg` | Glioma | 0.997 |
| `Testing/glioma/Te-gl_143.jpg` | Glioma | 0.998 |
| `Testing/glioma/Te-gl_15.jpg` | Glioma | 0.726 |
| `Testing/glioma/Te-gl_151.jpg` | Glioma | 0.862 |
| `Testing/glioma/Te-gl_159.jpg` | Glioma | 0.999 |
| `Testing/glioma/Te-gl_166.jpg` | Glioma | 0.811 |
| `Testing/glioma/Te-gl_167.jpg` | Glioma | 0.995 |
| `Testing/glioma/Te-gl_171.jpg` | Glioma | 0.779 |
| `Testing/glioma/Te-gl_187.jpg` | Glioma | 0.998 |
| `Testing/glioma/Te-gl_196.jpg` | Glioma | 0.966 |
| `Testing/glioma/Te-gl_211.jpg` | Glioma | 0.870 |
| `Testing/glioma/Te-gl_218.jpg` | Glioma | 0.790 |
| `Testing/glioma/Te-gl_228.jpg` | Glioma | 0.779 |
| `Testing/glioma/Te-gl_264.jpg` | Glioma | 0.975 |
| `Testing/glioma/Te-gl_275.jpg` | Glioma | 0.897 |
| `Testing/glioma/Te-gl_277.jpg` | Glioma | 1.000 |
| `Testing/glioma/Te-gl_278.jpg` | Glioma | 0.811 |
| `Testing/glioma/Te-gl_30.jpg` | Glioma | 0.725 |
| `Testing/glioma/Te-gl_303.jpg` | Glioma | 1.000 |
| `Testing/glioma/Te-gl_310.jpg` | Glioma | 0.994 |
| `Testing/glioma/Te-gl_313.jpg` | Glioma | 0.996 |
| `Testing/glioma/Te-gl_314.jpg` | Glioma | 0.931 |
| `Testing/glioma/Te-gl_318.jpg` | Glioma | 0.998 |
| `Testing/glioma/Te-gl_32.jpg` | Glioma | 0.926 |
| `Testing/glioma/Te-gl_323.jpg` | Glioma | 0.997 |
| `Testing/glioma/Te-gl_330.jpg` | Glioma | 0.982 |
| `Testing/glioma/Te-gl_335.jpg` | Glioma | 0.929 |
| `Testing/glioma/Te-gl_341.jpg` | Glioma | 1.000 |
| `Testing/glioma/Te-gl_350.jpg` | Glioma | 0.997 |
| `Testing/glioma/Te-gl_351.jpg` | Glioma | 0.997 |
| `Testing/glioma/Te-gl_358.jpg` | Glioma | 0.999 |
| `Testing/glioma/Te-gl_372.jpg` | Glioma | 0.999 |
| `Testing/glioma/Te-gl_389.jpg` | Glioma | 0.926 |
| `Testing/glioma/Te-gl_39.jpg` | Glioma | 0.998 |
| `Testing/glioma/Te-gl_391.jpg` | Glioma | 0.982 |
| `Testing/glioma/Te-gl_43.jpg` | Glioma | 0.996 |
| `Testing/glioma/Te-gl_47.jpg` | Glioma | 0.965 |
| `Testing/glioma/Te-gl_72.jpg` | Glioma | 0.998 |
| `Testing/glioma/Te-gl_74.jpg` | Glioma | 1.000 |
| `Testing/glioma/Te-gl_78.jpg` | Glioma | 1.000 |
| `Testing/glioma/Te-gl_86.jpg` | Glioma | 0.800 |
| `Testing/glioma/Te-gl_97.jpg` | Glioma | 0.992 |
| `Testing/meningioma/Te-me_113.jpg` | Meningioma | 0.875 |
| `Testing/meningioma/Te-me_116.jpg` | Meningioma | 0.490 |
| `Testing/meningioma/Te-me_117.jpg` | Meningioma | 0.877 |
| `Testing/meningioma/Te-me_126.jpg` | Meningioma | 0.941 |
| `Testing/meningioma/Te-me_138.jpg` | Meningioma | 0.759 |
| `Testing/meningioma/Te-me_167.jpg` | Meningioma | 1.000 |
| `Testing/meningioma/Te-me_186.jpg` | Meningioma | 0.995 |
| `Testing/meningioma/Te-me_19.jpg` | Meningioma | 0.754 |
| `Testing/meningioma/Te-me_190.jpg` | Meningioma | 0.909 |
| `Testing/meningioma/Te-me_202.jpg` | Meningioma | 0.987 |
| `Testing/meningioma/Te-me_208.jpg` | Meningioma | 0.995 |
| `Testing/meningioma/Te-me_223.jpg` | Meningioma | 0.990 |
| `Testing/meningioma/Te-me_227.jpg` | Meningioma | 0.889 |
| `Testing/meningioma/Te-me_229.jpg` | Meningioma | 0.643 |
| `Testing/meningioma/Te-me_234.jpg` | Meningioma | 0.713 |
| `Testing/meningioma/Te-me_235.jpg` | Meningioma | 0.490 |
| `Testing/meningioma/Te-me_251.jpg` | Meningioma | 0.938 |
| `Testing/meningioma/Te-me_259.jpg` | Meningioma | 0.811 |
| `Testing/meningioma/Te-me_26.jpg` | Meningioma | 0.849 |
| `Testing/meningioma/Te-me_266.jpg` | Meningioma | 0.675 |
| `Testing/meningioma/Te-me_274.jpg` | Meningioma | 0.739 |
| `Testing/meningioma/Te-me_278.jpg` | Meningioma | 0.956 |
| `Testing/meningioma/Te-me_279.jpg` | Meningioma | 0.998 |
| `Testing/meningioma/Te-me_280.jpg` | Meningioma | 0.610 |
| `Testing/meningioma/Te-me_288.jpg` | Meningioma | 0.494 |
| `Testing/meningioma/Te-me_290.jpg` | Meningioma | 0.998 |
| `Testing/meningioma/Te-me_293.jpg` | Meningioma | 0.939 |
| `Testing/meningioma/Te-me_295.jpg` | Meningioma | 0.983 |
| `Testing/meningioma/Te-me_31.jpg` | Meningioma | 0.969 |
| `Testing/meningioma/Te-me_37.jpg` | Meningioma | 0.562 |
| `Testing/meningioma/Te-me_4.jpg` | Meningioma | 0.809 |
| `Testing/meningioma/Te-me_49.jpg` | Meningioma | 0.971 |
| `Testing/meningioma/Te-me_52.jpg` | Meningioma | 0.818 |
| `Testing/meningioma/Te-me_54.jpg` | Meningioma | 0.531 |
| `Testing/meningioma/Te-me_62.jpg` | Meningioma | 0.716 |
| `Testing/meningioma/Te-me_70.jpg` | Meningioma | 0.983 |
| `Testing/meningioma/Te-me_8.jpg` | Meningioma | 0.958 |
| `Testing/meningioma/Te-me_81.jpg` | Meningioma | 0.450 |
| `Testing/meningioma/Te-me_9.jpg` | Meningioma | 0.991 |
| `Testing/pituitary/Te-pi_242.jpg` | Pituitary tumour | 0.510 |
| `Testing/pituitary/Te-pi_330.jpg` | Pituitary tumour | 0.988 |

![Tumour as no tumour](test_tumour_as_no_tumour.png)

## Scope
- These are image-level results on one public dataset. No reliable patient IDs exist, so slices from the same patient may appear in both training and test, which can inflate these numbers.
- This is an educational classifier of dataset labels. It is not a diagnostic tool.
