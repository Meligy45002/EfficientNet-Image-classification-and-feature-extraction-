# EfficientNet-B0 — Image Classification, Feature Extraction & Grad-CAM

**A PyTorch transfer-learning notebook: fine-tune EfficientNet-B0, explain its predictions with Grad-CAM and inspect the filters it learns.**

[Project page](https://meligy45002.github.io/EfficientNet-Image-classification-and-feature-extraction-/) · [Notebook](efficientnet%20visual%20extraction.ipynb)

## What the notebook covers

1. **Environment & reproducibility** — fixed seeds, imports and device setup.
2. **EfficientNet architecture** — explains compound scaling and plots the parameter distribution across blocks.
3. **Dataset configuration** — loads an `ImageFolder` tree (`data/train/<class>/…`, `data/val/<class>/…`) with augmentation and normalisation; plots class counts.
4. **Model construction** — ImageNet-pretrained EfficientNet-B0 with the convolutional backbone frozen and a new trainable classifier head.
5. **Training loop** — live per-epoch metrics; tracks the best validation accuracy.
6. **Evaluation suite** — classification report and confusion matrix on the validation split.
7. **Grad-CAM explainability** — overlays showing which image regions drove each prediction.
8. **Feature visualisation** — original images, intermediate feature maps and learned filters.

## Results (notebook outputs)

| Epoch | Train loss | Validation accuracy |
| --- | --- | --- |
| 1 | 1.1401 | 66.67% |
| 5 | 0.5770 | 66.67% |
| 10 | 0.3231 | 66.67% |

**Read this honestly:** the validation split used in the saved run contained only **3 images** (one per class: cat, dog, heart). Training loss fell steadily, but 66.67% accuracy on three samples is not a meaningful generalisation estimate — each correctly classified image moves the metric by 33 points. The notebook is a well-documented **learning exercise** in transfer learning and explainability, not a benchmarked classifier.

## Dataset

The notebook points `DATA_DIR` at a local folder (`…\Downloads\imagees`) containing `train/` and `val/` subfolders with one folder per class. The classes in the saved run were `cat`, `dog` and `heart`. Use your own data with the same layout:

```text
your_dataset/
├── train/
│   ├── class_a/
│   ├── class_b/
│   └── class_c/
└── val/
    ├── class_a/
    ├── class_b/
    └── class_c/
```

Update `DATA_DIR` at the top of the configuration cell (the only cell you need to edit).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook "efficientnet visual extraction.ipynb"
```

## Suggested next steps

- Use a validation split with enough images per class (at least dozens) and add a held-out test set.
- Unfreeze the top backbone blocks for a second fine-tuning stage with a smaller learning rate.
- Save the trained head/weights and compare against a linear-probe baseline.

## Tech stack

`Python` · `PyTorch` · `torchvision` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn` · `OpenCV` · `Pillow` · Jupyter

## License

[MIT](LICENSE)
