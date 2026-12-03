# Error review (manual, after the single test evaluation)

Based on `evaluation.md`, `test_errors.png` and `test_tumour_as_no_tumour.png`. Counts come from the recorded run. The pattern descriptions come from looking at the 16-image grid of tumour→no-tumour errors.

## Tumour images predicted as "no tumour": the most important failure
- **88 of 1,192 tumour test images (7.4%)** were predicted as no tumour: glioma 47 of 398 (11.8%), meningioma 39 of 395 (9.9%), pituitary 2 of 399 (0.5%).
- Many are high-confidence errors. 53 of the 88 have p(no tumour) ≥ 0.9.
- In the 16 shown, **10 are axial slices** and several are T2/FLAIR-weighted. The lesions are clearly visible (large ring-enhancing or cystic masses). One (`Te-gl_74`) looks like a CT slice, not MRI.
- Likely cause (a hypothesis, not proven): **source and sequence confounding**. The no-tumour class comes entirely from Br35H, which is mostly axial FLAIR/T2. Most training tumour images are contrast-enhanced T1 sagittal/coronal slices from figshare. The model seems to partly learn "axial T2/FLAIR-looking → no tumour" rather than "no lesion → no tumour". The training set's no-tumour class shrank from 1,400 to 353 after leaked copies were removed, which may make it worse.

## Other errors
- Glioma → meningioma: 23. These classes look alike and the audit found label conflicts between them.
- No tumour → tumour: only 2 of 400. The model rarely calls a no-tumour image a tumour, so precision for "no tumour" (0.819) is the weak side.

## Effect of test-set duplication
The kept test set holds 400 no-tumour images in only 77 distinct content groups. Counting each group once drops macro-F1 from 0.922 to 0.863, because no-tumour precision falls to 0.494. Headline numbers on this dataset overstate how well the model separates the classes.

## What would help (not done)
Better preprocessing (brain cropping, intensity standardisation), balancing the *source* rather than the label, adding tumour-positive axial T2/FLAIR training data, and grouping by patient if a source with patient IDs (e.g. the original figshare `.mat` files) were used.
