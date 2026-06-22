
# Overall Evaluation Metrics with Graph
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

model = load_model("hybrid_cnn_bilstm_tcr_model.h5")

X_seq = np.load("X_seq.npy")
X_v   = np.load("X_v.npy")
X_j   = np.load("X_j.npy")
y     = np.load("y.npy")

y_true = np.argmax(y, axis=1)

# Predictions
# ==========================================
y_pred_prob = model.predict([X_seq, X_v, X_j])
y_pred = np.argmax(y_pred_prob, axis=1)


# ==========================================
accuracy = accuracy_score(y_true, y_pred)
print(f"\nOverall Accuracy: {accuracy:.4f}")

plt.figure()
plt.bar(["Accuracy"], [accuracy])
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Overall Accuracy")
plt.show()


# ==========================================
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Healthy", "T1D", "MS"]
))

# Convert report to dataframe
report = classification_report(
    y_true,
    y_pred,
    target_names=["Healthy", "T1D", "MS"],
    output_dict=True
)
df_report = pd.DataFrame(report).transpose()

# ---- Precision ----
df_report.loc[["Healthy","T1D","MS"], "precision"].plot(kind="bar")
plt.ylim(0,1)
plt.ylabel("Precision")
plt.title("Precision per Class")
plt.show()

# ---- Recall ----
df_report.loc[["Healthy","T1D","MS"], "recall"].plot(kind="bar")
plt.ylim(0,1)
plt.ylabel("Recall")
plt.title("Recall per Class")
plt.show()

# ---- F1-score ----
df_report.loc[["Healthy","T1D","MS"], "f1-score"].plot(kind="bar")
plt.ylim(0,1)
plt.ylabel("F1-score")
plt.title("F1-score per Class")
plt.show()


cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy","T1D","MS"],
    yticklabels=["Healthy","T1D","MS"]
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

auc_score = roc_auc_score(y, y_pred_prob, multi_class="ovr")
print(f"AUC Score: {auc_score:.4f}")


n_classes = 3
y_bin = label_binarize(y_true, classes=[0,1,2])

plt.figure()

class_names = ["Healthy", "T1D", "MS"]

for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_pred_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC = {roc_auc:.2f})")

plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (One-vs-Rest)")
plt.legend()
plt.show()



























# #overall_evaluation_metrics
# import numpy as np
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
# import seaborn as sns
# import matplotlib.pyplot as plt
# from tensorflow.keras.models import load_model
# model = load_model("hybrid_cnn_bilstm_tcr_model.h5")

# X_seq = np.load("X_seq.npy")
# X_v   = np.load("X_v.npy")
# X_j   = np.load("X_j.npy")
# y     = np.load("y.npy")

# y_true = np.argmax(y, axis=1)

# y_pred_prob = model.predict([X_seq, X_v, X_j])
# y_pred = np.argmax(y_pred_prob, axis=1)


# accuracy = accuracy_score(y_true, y_pred)
# print(f"Overall Accuracy: {accuracy:.4f}")


# print("\nClassification Report:")
# print(classification_report(
#     y_true, 
#     y_pred, 
#     target_names=["Healthy","T1D","MS"]
# ))
# cm = confusion_matrix(y_true, y_pred)
# plt.figure(figsize=(6,5))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
#             xticklabels=["Healthy","T1D","MS"],
#             yticklabels=["Healthy","T1D","MS"])
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.title("Confusion Matrix")
# plt.show()

# auc = roc_auc_score(y, y_pred_prob, multi_class="ovr")
# print(f"AUC Score: {auc:.4f}")
