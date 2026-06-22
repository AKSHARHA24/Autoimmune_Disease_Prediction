
#test_code
import pandas as pd
import numpy as np
import pickle
import time
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K

from tensorflow.keras.preprocessing.sequence import pad_sequences
from collections import Counter

# ===============================
# 2. Custom Attention Layer (IMPORTANT)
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
# 3. Load Model (FIXED)
# ===============================
model = load_model(
    "attention_tcr_model.keras",
    custom_objects={"AttentionLayer": AttentionLayer}
)

print("Model loaded successfully!")

# ===============================
# 4. Load Tokenizers
# ===============================
MODEL_DIR = "models"

with open(os.path.join(MODEL_DIR, "cdr3_tokenizer.pkl"), "rb") as f:
    cdr3_tokenizer = pickle.load(f)



with open(os.path.join(MODEL_DIR, "vgene_tokenizer.pkl"), "rb") as f:
    vgene_tokenizer = pickle.load(f)


with open(os.path.join(MODEL_DIR, "jgene_tokenizer.pkl"), "rb") as f:
    jgene_tokenizer = pickle.load(f)

print("Tokenizers loaded!")

# ===============================
# 5. Load New Patient Data
# ===============================
df = pd.read_csv("sam_pat.csv")
print(f" Loaded {len(df)} rows")

cdr3 = df["CDR3_seq"].astype(str).tolist()
v_gene = df["V_gene"].astype(str).tolist()
j_gene = df["J_gene"].astype(str).tolist()

# ===============================
# 6. Preprocessing (IMPORTANT)
# ===============================
MAX_LEN = 26   # MUST match training

# Sequence
X_seq = cdr3_tokenizer.texts_to_sequences(cdr3)
X_seq = pad_sequences(X_seq, maxlen=MAX_LEN, padding="post")

# V Gene
X_v = vgene_tokenizer.texts_to_sequences(v_gene)
X_v = np.array([x[0] if len(x) > 0 else 0 for x in X_v]).reshape(-1, 1)

# J Gene
X_j = jgene_tokenizer.texts_to_sequences(j_gene)
X_j = np.array([x[0] if len(x) > 0 else 0 for x in X_j]).reshape(-1, 1)

# Handle unseen values
vocab_v = model.get_layer("embedding_1").input_dim
vocab_j = model.get_layer("embedding_2").input_dim
X_v[X_v >= vocab_v] = 0
X_j[X_j >= vocab_j] = 0

# ===============================
# 7. Prediction
# ===============================
pred_probs = model.predict([X_seq, X_v, X_j], verbose=0)
pred_classes = np.argmax(pred_probs, axis=1)

labels = ["Healthy", "T1D", "MS"]
pred_labels = [labels[i] for i in pred_classes]

df["Predicted_Label"] = pred_labels

# ===============================
# 8. Results
# ===============================
print("\n Sample Predictions:")
print(df.head())

counts = Counter(pred_labels)

print("\n Prediction Counts:")
print(f"Healthy : {counts.get('Healthy', 0)}")
print(f"T1D     : {counts.get('T1D', 0)}")
print(f"MS      : {counts.get('MS', 0)}")

# Final diagnosis (majority vote)
final_diagnosis = counts.most_common(1)[0][0]
print(f"\nFINAL PATIENT DIAGNOSIS: {final_diagnosis}")

# ===============================
# 9. Save Results
# ===============================
filename = f"predicted_results_{int(time.time())}.csv"
df.to_csv(filename, index=False)

print(f" Predictions saved to {filename}")
# import pandas as pd
# import numpy as np
# import pickle
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# from collections import Counter

# model = load_model("hybrid_cnn_bilstm_tcr_model.h5")
# print(" Model loaded")

# with open("cdr3_tokenizer.pkl", "rb") as f:
#     cdr3_tokenizer = pickle.load(f)

# with open("vgene_tokenizer.pkl", "rb") as f:
#     vgene_tokenizer = pickle.load(f)

# with open("jgene_tokenizer.pkl", "rb") as f:
#     jgene_tokenizer = pickle.load(f)

# print("Tokenizers loaded")

# df = pd.read_csv("new_patient_data_clean.csv")
# print(f" Loaded {len(df)} rows")

# cdr3 = df["CDR3_seq"].astype(str).tolist()
# v_gene = df["V_gene"].astype(str).tolist()
# j_gene = df["J_gene"].astype(str).tolist()

# MAX_LEN = 26   # MUST match training

# X_seq = cdr3_tokenizer.texts_to_sequences(cdr3)
# X_seq = pad_sequences(X_seq, maxlen=MAX_LEN, padding="post")

# X_v = vgene_tokenizer.texts_to_sequences(v_gene)
# X_j = jgene_tokenizer.texts_to_sequences(j_gene)

# # Convert list → single index, unseen → 0
# X_v = np.array([x[0] if len(x) > 0 else 0 for x in X_v]).reshape(-1, 1)
# X_j = np.array([x[0] if len(x) > 0 else 0 for x in X_j]).reshape(-1, 1)

# vocab_v = model.get_layer("embedding_1").input_dim
# vocab_j = model.get_layer("embedding_2").input_dim

# X_v[X_v >= vocab_v] = 0
# X_j[X_j >= vocab_j] = 0

# pred_probs = model.predict([X_seq, X_v, X_j], verbose=0)
# pred_classes = np.argmax(pred_probs, axis=1)

# # LABEL MAPPING (FIXED)
# labels = ["Healthy", "T1D", "MS"]
# pred_labels = [labels[i] for i in pred_classes]

# df["Predicted_Label"] = pred_labels

# print("\nSample Predictions:")
# print(df.head())

# counts = Counter(pred_labels)

# print("\n Prediction Counts:")
# print(f"Healthy : {counts.get('Healthy', 0)}")
# print(f"T1D     : {counts.get('T1D', 0)}")
# print(f"MS      : {counts.get('MS', 0)}")

# final_diagnosis = counts.most_common(1)[0][0]
# print(f"\nFINAL PATIENT DIAGNOSIS: {final_diagnosis}")

# import time

# filename = f"predicted_results_{int(time.time())}.csv"
# df.to_csv(filename, index=False)
# print(f"Predictions saved to {filename}")
