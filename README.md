# 🌾 PaddySight AI

Paddy disease detection from a photo, the paddy variety and the crop age, using a **CNN + ANN hybrid** model.

**Live app:** _add your Streamlit link here_

![Grad-CAM](gradcam.png)

## Results

| Model | Validation accuracy | Test accuracy |
|---|---|---|
| ANN (variety + age) | 39.8% | see `results.csv` |
| Simple CNN | 77.5% | see `results.csv` |
| Simple Hybrid | 81.3% | see `results.csv` |
| Pretrained CNN (EfficientNetB0) | 94.8% | **94.6%** |
| Pretrained Hybrid | 94.7% | **94.4%** |

The test set has 1,472 photos that were never used in training.

**What I learned**
- Transfer learning gave the biggest improvement.
- Variety and age helped the simple CNN (+3.8 points on validation) but gave no measurable benefit with a pretrained CNN.
- Downy mildew is the hardest class: 73 of 87 test photos were found.

![Confusion matrix](confusion_matrix.png)

## How it works

```
Photo ──► EfficientNetB0 ──────────► image features ─┐
                                                     ├─► joined ─► 10 classes
Variety + age ──► Dense(32) ─► Dense(32) ────────────┘
```

- Exact copies were removed, and very similar photos were kept in the same split to reduce data leakage.
- Grad-CAM shows where the model looked.
- Below 80% confidence, the app says it is not sure.

## Run it on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- The photos come from one area in Tamil Nadu, India. Accuracy elsewhere has not been tested.
- The model knows only 10 classes and the Indian varieties in the dataset.
- Some similar photos of the same plant may still be in different splits.
- This is a learning project, not a replacement for an agriculture officer.

## Dataset

[Paddy Doctor: Paddy Disease Classification](https://www.kaggle.com/competitions/paddy-disease-classification) (Kaggle). Petchiammal A, Briskline Kiruba S, D. Murugan, Pandarasamy A. *Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking*, CODS-COMAD 2023.
