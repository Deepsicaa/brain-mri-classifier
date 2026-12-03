# Model selection (validation set only)

Selection criterion: highest validation macro-F1. The test set was not used.

| model | best epoch | epochs run | val macro-F1 | val accuracy | device |
|---|---|---|---|---|---|
| cnn | 25 | 25 | 0.9332 | 0.9259 | mps |
| resnet18 | 10 | 12 | 0.9749 | 0.9783 | mps |

**Selected: `resnet18`** → `checkpoints/selected.pt` (copy of `resnet18_best.pt`).
The checkpoint bundles the weights, class order, preprocessing config and seed.

![Validation macro-F1 by epoch](training_curves.png)
