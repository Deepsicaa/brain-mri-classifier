### Documentation evidence (checked 2026-11-29)
Source: the Kaggle API dataset metadata (`https://www.kaggle.com/api/v1/datasets/view/masoudnickparvar/brain-tumor-mri-dataset`).

- Title "Brain Tumor MRI Dataset", licence CC BY 4.0. Current version **2** (2026-02-13, "Update 2026-02-13"). Version 1 is dated 2021-09-24.
- The description says the dataset is a "curated combination" of the figshare brain tumour dataset, the SARTAJ dataset and Br35H. "No tumor" images come from Br35H. SARTAJ glioma images were replaced with figshare glioma images.
- Version 2 notes claim: "Removed duplicate images", "Balanced classes (1400 training / 400 testing per class)", "Eliminated overlap between training and testing sets to prevent data leakage". The audit checks these claims against file hashes. The overlap claim can only be verified for identical or perceptually near-identical files, not for patients.
- The description mentions **no patient identifiers** and no metadata file. The download has none either.
- The upstream figshare source records a patient ID (PID) per slice in its original `.mat` files. This dataset renames those slices to sequential JPEG names and gives no mapping back, and SARTAJ and Br35H have no patient IDs. So **no reliable patient identifier is available**, and none is inferred from filenames.
