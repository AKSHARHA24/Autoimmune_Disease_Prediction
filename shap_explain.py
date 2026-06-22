# ===============================
# 1. Import Libraries
# ===============================
import numpy as np
import shap
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K

# ===============================
# 2. Custom Attention Layer (REQUIRED)
# ===============================
class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="att_weight",
            shape=(input_shape[-1], 1),
            initializer="normal"
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(input_shape[1], 1),
            initializer="zeros"
        )
        super(AttentionLayer, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        output = K.sum(output, axis=1)
        return output

# ===============================
# 3. Load Model
# ===============================
model = load_model(
    "attention_tcr_model.keras",
    custom_objects={"AttentionLayer": AttentionLayer}
)

print("✅ Model loaded!")

# ===============================
# 4. Load Data (use training data)
# ===============================
# X_seq = np.load("X_seq.npy")
# X_v   = np.load("X_v.npy")
# X_j   = np.load("X_j.npy")

# ===============================
# 5. Reduce Data (IMPORTANT ⚠️)
# ===============================
# SHAP is slow → use small samples
sample_size = 100
background_size = 50

Xseq_sample = X_seq[:sample_size]
Xv_sample   = X_v[:sample_size]
Xj_sample   = X_j[:sample_size]

Xseq_bg = X_seq[:background_size]
Xv_bg   = X_v[:background_size]
Xj_bg   = X_j[:background_size]

# ===============================
# 6. Create Wrapper Function (IMPORTANT)
# ===============================
def model_predict(data):
    X_seq_part = data[:, :26]
    X_v_part   = data[:, 26:52]
    X_j_part   = data[:, 52:78]
    
    return model.predict([X_seq_part, X_v_part, X_j_part])

# ===============================
# 7. Combine Inputs
# ===============================
X_combined = np.concatenate([X_seq, X_v, X_j], axis=1)

X_sample = X_combined[:100]
X_bg     = X_combined[:50]

# ===============================
# 8. Kernel SHAP Explainer
# ===============================
print("🔍 Creating SHAP Explainer...")
explainer = shap.KernelExplainer(model_predict, X_bg)

# ===============================
# 9. Compute SHAP Values
# ===============================
print("⚡ Computing SHAP values...")
shap_values = explainer.shap_values(X_sample)

print("✅ SHAP computation done!")

# ===============================
# 10. Visualization
# ===============================
feature_names = [f"Seq_{i}" for i in range(26)] + ["V_gene", "J_gene"]

shap.summary_plot(shap_values, X_sample, feature_names=feature_names)