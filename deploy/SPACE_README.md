---
title: Brain MRI Classifier
emoji: 🧠
colorFrom: purple
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: cc-by-4.0
short_description: Educational brain MRI slice classifier (4 dataset labels)
---

# Brain MRI Classifier: educational demo

An educational image classifier that assigns one of four **dataset labels** (glioma, meningioma, pituitary tumour, no tumour) to a single 2D brain MRI slice. **This is not a medical device and must not be used for diagnosis.**

- Model: ResNet-18 (ImageNet-pretrained) fine-tuned in PyTorch, running on CPU. Held-out test results: accuracy 0.922, macro-F1 0.922. These are image-level results, because the dataset has no patient IDs.
- Data: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar, CC BY 4.0. This Space includes only the 1,592 held-out test images used by the example viewer.
- Uploads and camera captures are classified in memory and never stored. The app cannot verify that an uploaded image is a suitable MRI slice.
