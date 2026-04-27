"""
evaluate_model.py — FIX #2: Model Accuracy Evaluation
======================================================
Evaluates the trained model on your dataset and produces:
  - Accuracy, Precision, Recall, F1 Score
  - Confusion Matrix
  - Per-class confidence stats
  - Saves full report to evaluation_report.txt
"""

import tensorflow as tf
import numpy as np
import os
import json
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
MODEL_PATH   = "model.h5"
DATASET_DIR  = "dataset/train"   # Uses validation split from training data
IMG_SIZE     = 224
BATCH_SIZE   = 32
VAL_SPLIT    = 0.2               # Same split used during training
THRESHOLD    = 0.5               # Decision threshold
REPORT_PATH  = "evaluation_report.txt"

# ──────────────────────────────────────────────
# LOAD MODEL
# ──────────────────────────────────────────────
print("\n🔄 Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print(f"✅ Model loaded from {MODEL_PATH}")
print(f"   Total parameters: {model.count_params():,}")

# ──────────────────────────────────────────────
# LOAD VALIDATION DATA
# ──────────────────────────────────────────────
print("\n🔄 Loading validation dataset...")

from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=VAL_SPLIT
)

val_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False   # Keep order for matching labels
)

class_indices = val_generator.class_indices
print(f"   Classes found: {class_indices}")
print(f"   Validation samples: {val_generator.samples}")

# ──────────────────────────────────────────────
# COLLECT PREDICTIONS
# ──────────────────────────────────────────────
print("\n🔄 Running predictions on validation set...")

all_preds_raw = []
all_labels    = []
all_filenames = []

steps = int(np.ceil(val_generator.samples / BATCH_SIZE))
for step in range(steps):
    x_batch, y_batch = next(val_generator)
    preds = model.predict(x_batch, verbose=0).flatten()
    all_preds_raw.extend(preds.tolist())
    all_labels.extend(y_batch.tolist())

all_preds_raw = np.array(all_preds_raw[:val_generator.samples])
all_labels    = np.array(all_labels[:val_generator.samples])
all_preds_bin = (all_preds_raw > THRESHOLD).astype(int)

# Map class indices correctly
# class_indices example: {'ai': 0, 'real': 1}
# model output: sigmoid → high = real, low = ai
label_names = {v: k for k, v in class_indices.items()}

# ──────────────────────────────────────────────
# COMPUTE METRICS
# ──────────────────────────────────────────────
accuracy  = accuracy_score(all_labels, all_preds_bin)
precision = precision_score(all_labels, all_preds_bin, zero_division=0)
recall    = recall_score(all_labels, all_preds_bin, zero_division=0)
f1        = f1_score(all_labels, all_preds_bin, zero_division=0)
cm        = confusion_matrix(all_labels, all_preds_bin)
report    = classification_report(
                all_labels, all_preds_bin,
                target_names=[label_names.get(0, "Class 0"), label_names.get(1, "Class 1")]
            )

# Per-class confidence
for cls_idx, cls_name in label_names.items():
    mask = all_labels == cls_idx
    cls_confs = all_preds_raw[mask]
    print(f"\n📊 Class '{cls_name}' — {mask.sum()} samples")
    print(f"   Avg confidence: {cls_confs.mean()*100:.1f}%")
    print(f"   Min: {cls_confs.min()*100:.1f}%  Max: {cls_confs.max()*100:.1f}%")

# ──────────────────────────────────────────────
# PRINT RESULTS
# ──────────────────────────────────────────────
SEPARATOR = "=" * 55

print(f"\n{SEPARATOR}")
print("  📋  MODEL EVALUATION REPORT")
print(SEPARATOR)
print(f"  Model       : {MODEL_PATH}")
print(f"  Dataset     : {DATASET_DIR}")
print(f"  Val samples : {val_generator.samples}")
print(f"  Threshold   : {THRESHOLD}")
print(SEPARATOR)
print(f"  Accuracy    : {accuracy*100:.2f}%")
print(f"  Precision   : {precision*100:.2f}%")
print(f"  Recall      : {recall*100:.2f}%")
print(f"  F1 Score    : {f1*100:.2f}%")
print(SEPARATOR)

print("\n  📊 Confusion Matrix")
print(f"  Classes: {list(label_names.values())}")
print(f"\n              Predicted")
print(f"              {label_names[0]:<12} {label_names[1]:<12}")
print(f"  Actual {label_names[0]:<6}  {cm[0][0]:<12} {cm[0][1]:<12}")
print(f"  Actual {label_names[1]:<6}  {cm[1][0]:<12} {cm[1][1]:<12}")

print(f"\n{SEPARATOR}")
print("  📄 Full Classification Report")
print(SEPARATOR)
print(report)

# ──────────────────────────────────────────────
# THRESHOLD ANALYSIS
# ──────────────────────────────────────────────
print(f"\n{SEPARATOR}")
print("  🎯 Threshold Sensitivity Analysis")
print(SEPARATOR)
print(f"  {'Threshold':<12} {'Accuracy':<12} {'F1':<12} {'Precision':<12} {'Recall':<12}")
print(f"  {'-'*60}")
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    preds_t = (all_preds_raw > t).astype(int)
    acc_t   = accuracy_score(all_labels, preds_t)
    f1_t    = f1_score(all_labels, preds_t, zero_division=0)
    pr_t    = precision_score(all_labels, preds_t, zero_division=0)
    re_t    = recall_score(all_labels, preds_t, zero_division=0)
    marker  = " ← current" if t == THRESHOLD else ""
    print(f"  {t:<12.1f} {acc_t*100:<12.1f} {f1_t*100:<12.1f} {pr_t*100:<12.1f} {re_t*100:<12.1f}{marker}")

# ──────────────────────────────────────────────
# SAVE REPORT TO FILE
# ──────────────────────────────────────────────
report_text = f"""AI IMAGE DETECTOR — MODEL EVALUATION REPORT
Generated: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*55}
Model:          {MODEL_PATH}
Dataset:        {DATASET_DIR}
Val samples:    {val_generator.samples}
Threshold:      {THRESHOLD}
{'='*55}
Accuracy:       {accuracy*100:.2f}%
Precision:      {precision*100:.2f}%
Recall:         {recall*100:.2f}%
F1 Score:       {f1*100:.2f}%
{'='*55}
Confusion Matrix:
{cm}

Full Report:
{report}
"""

with open(REPORT_PATH, "w") as f:
    f.write(report_text)

print(f"\n✅ Full report saved to: {REPORT_PATH}")
print(f"\n{'='*55}")

# ──────────────────────────────────────────────
# QUICK VERDICT
# ──────────────────────────────────────────────
print("\n  🏆 MODEL VERDICT")
if accuracy >= 0.90:
    print("  🟢 EXCELLENT — Model accuracy is 90%+. Production-ready.")
elif accuracy >= 0.80:
    print("  🟡 GOOD — Model accuracy is 80%+. Acceptable for use.")
elif accuracy >= 0.70:
    print("  🟠 FAIR — Model accuracy is 70%+. Consider retraining.")
else:
    print("  🔴 POOR — Model accuracy below 70%. Needs retraining.")

print(f"\n  Accuracy: {accuracy*100:.1f}%  |  F1: {f1*100:.1f}%\n")
print("=" * 55)
