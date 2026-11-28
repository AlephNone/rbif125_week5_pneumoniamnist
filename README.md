# PneumoniaMNIST Binary Classification (Week 5)

A PyTorch CNN classifier trained on **PneumoniaMNIST** (`medmnist`) to distinguish normal vs. pneumonia chest X-ray images ($28 \times 28$ grayscale).
## Dataset Split
- **Train:** 4,708 images
- **Validation:** 524 images
- **Test:** 624 images

## Baseline Model & Results
- **Architecture:** 2 convolutional blocks (`Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d`) followed by `Flatten`, `Dropout(0.25)`, and dense layers (`105,377` parameters).
- **Optimizer & Loss:** `Adam` (`lr=1e-3`, `weight_decay=1e-4`) with `BCEWithLogitsLoss` for 15 epochs on a T4 GPU.
- **Performance:** Best validation accuracy of **0.9733**; test accuracy of **0.8478** (test loss **0.5273**).

## Training & Error Analysis Notes
- Validation accuracy peaked at **0.9733** (reached at Epoch 6), while test accuracy was **0.8478** (`test_loss = 0.5273`).
- In a 10-sample test batch check, 8/10 predictions were correct and 2 were false positives (normal X-rays predicted as pneumonia).
