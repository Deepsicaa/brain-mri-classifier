# Brain MRI tumour classifier

Build an educational portfolio demo that predicts one dataset label per 2D MRI slice. The four labels are glioma, meningioma, pituitary tumour, and no tumour. Use Python, PyTorch, torchvision, scikit-learn, and Streamlit. Keep training runnable on a Kaggle GPU and inference runnable on CPU.

## Current task — audit the dataset

When asked to start, complete this milestone and stop for review before splitting data or training a model.

1. Download Masoud Nickparvar’s Brain Tumor MRI Dataset using kagglehub and the handle `masoudnickparvar/brain-tumor-mri-dataset`. Record the resolved version and inspect the actual directory tree. Keep the original files intact. Allow an existing local dataset directory as an alternative input.
2. Write `reports/manifest.csv` with one row per image candidate. Include relative path, original split, original class label, width, height, SHA-256, and decode status. Retain failed rows with the error reason.
3. Generate a class-count table by original split and a labelled sample grid from training images. Report unreadable images, exact duplicates across splits, and identical files with conflicting labels. Flag candidate near-duplicates separately for review.
4. Check dataset documentation and metadata for reliable patient identifiers. Record the evidence. Never infer patient identity from sequential filenames.
5. Summarise findings in `reports/audit.md`. In the README, give the exact install and audit commands. Verify that the manifest row count matches discovered files and that the counts reconcile with failed decodes. If download is blocked, report the blocker and leave dataset findings unverified.

## Later milestones

- **Split.** Preserve the supplied test set where feasible. Remove training-side overlap with held-out examples. Exclude unresolved label conflicts. Derive validation from training, stratifying by class where feasible and keeping confirmed duplicates and known patient groups together. Save a seeded split manifest and verify group disjointness. Without reliable patient IDs, describe results as image-level and disclose that patient overlap cannot be ruled out.
- **Train.** Compare a small CNN with pretrained ResNet-18 using identical splits. Apply random augmentation only during training. Select the checkpoint by validation macro-F1. Save the class-index mapping, preprocessing configuration, random seed, and checkpoint together.
- **Evaluate.** After model selection, evaluate once on the held-out test set. Report macro-F1, per-class recall and support, and a labelled confusion matrix. Review common errors, especially tumour images assigned the no-tumour label. Report measured results only.
- **Demo.** Build a Streamlit example picker using held-out dataset images. Run the saved preprocessing and model on CPU, display the prediction, and let users reveal the dataset label. Include correct and incorrect examples when available. Describe the app as an educational image classifier and keep outputs limited to dataset labels.

## Repository conventions

Keep reusable logic in Python scripts so the same preprocessing runs in training and in the demo. Record dependencies and runnable commands in the README. Keep credentials, downloaded images, caches, and model checkpoints out of Git. Document how to reproduce or obtain the selected checkpoint.
