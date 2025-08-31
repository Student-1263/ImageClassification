# quick_rf_digits.py
# -------------------------------------------------------
# Minimal, ready-to-run Random Forest image classifier
# using scikit-learn's 8x8 handwritten digits dataset.
# -------------------------------------------------------

from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load tiny images (8x8) and labels 0..9
digits = load_digits()
X = digits.images.reshape(len(digits.images), -1)  # flatten 8x8 -> 64 features
y = digits.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# Train RF
rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# Evaluate
pred = rf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# Confusion matrix
disp = ConfusionMatrixDisplay.from_estimator(rf, X_test, y_test)
plt.title("Digits – Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()
