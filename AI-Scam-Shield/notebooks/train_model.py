import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

# ==============================
# LOAD DATA
# ==============================

X = np.load("X_features.npy")
y = np.load("y_labels.npy")

print("Dataset Shape:", X.shape)

# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==============================
# MODEL (XGBoost)
# ==============================

model = XGBClassifier(
    n_estimators=250,
    learning_rate=0.05,
    max_depth=6,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

# ==============================
# CROSS VALIDATION
# ==============================

cv_scores = cross_val_score(model, X, y, cv=5)
print("Cross Validation Accuracy:", cv_scores.mean())

# ==============================
# TRAIN MODEL
# ==============================

model.fit(X_train, y_train)

# ==============================
# EVALUATION
# ==============================

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==============================
# SAVE MODEL
# ==============================

os.makedirs(r"C:\3rdyear\VHACK\AI-Scam-Shield\models", exist_ok=True)

joblib.dump(
    model,
    r"C:\3rdyear\VHACK\AI-Scam-Shield\models\voice_model.pkl"
)

print("Model saved successfully!")