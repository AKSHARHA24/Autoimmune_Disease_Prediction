# ===============================
# 1. Import Libraries
# ===============================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Flatten


from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D,
    Bidirectional, LSTM, Dense,
    Dropout, concatenate, Layer
)
import tensorflow.keras.backend as K

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)


# 2. Attention Layer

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


# 3. Load Data

X_seq = np.load("X_seq.npy")
X_v   = np.load("X_v.npy")
X_j   = np.load("X_j.npy")
y     = np.load("y.npy")

print("Data shapes:")
print("X_seq:", X_seq.shape)
print("X_v:", X_v.shape)
print("X_j:", X_j.shape)
print("y:", y.shape)


# 4. Train-Test Split

Xseq_train, Xseq_test, \
Xv_train, Xv_test, \
Xj_train, Xj_test, \
y_train, y_test = train_test_split(
    X_seq, X_v, X_j, y,
    test_size=0.2,
    random_state=42,
    stratify=np.argmax(y, axis=1)
)

# ===============================
# 5. Vocabulary Info
# ===============================
seq_len = X_seq.shape[1]
vocab_seq = int(np.max(X_seq)) + 1
vocab_v   = int(np.max(X_v)) + 1
vocab_j   = int(np.max(X_j)) + 1

# ===============================
# 6. Sequence Branch
# ===============================
input_seq = Input(shape=(seq_len,))
embed_seq = Embedding(vocab_seq, 128)(input_seq)

cnn = Conv1D(
    filters=128,
    kernel_size=5,
    activation="relu",
    padding="same"
)(embed_seq)

lstm = Bidirectional(LSTM(128, return_sequences=True))(cnn)
attn = AttentionLayer()(lstm)

seq_out = attn

# ===============================
# 7. V Gene Branch
# ===============================
input_v = Input(shape=(1,))
embed_v = Embedding(vocab_v, 32)(input_v)

v_out = Flatten()(embed_v)

# ===============================
# 8. J Gene Branch
# ===============================
input_j = Input(shape=(1,))
embed_j = Embedding(vocab_j, 32)(input_j)
j_out = Flatten()(embed_j)


# ===============================
# 9. Combine
# ===============================
combined = concatenate([seq_out, v_out, j_out])

dense = Dense(128, activation="relu")(combined)
dense = Dropout(0.4)(dense)

output = Dense(3, activation="softmax")(dense)

# ===============================
# 10. Model
# ===============================
model = Model(
    inputs=[input_seq, input_v, input_j],
    outputs=output
)

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===============================
# 11. Train
# ===============================
history = model.fit(
    [Xseq_train, Xv_train, Xj_train],
    y_train,
    epochs=15,
    batch_size=32,
    validation_data=(
        [Xseq_test, Xv_test, Xj_test],
        y_test
    )
)

# ===============================
# 12. Graphs (Loss & Accuracy)
# ===============================
plt.figure(figsize=(12,5))

# Loss
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Accuracy
plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.show()

# ===============================
# 13. Evaluation
# ===============================
y_pred_prob = model.predict([Xseq_test, Xv_test, Xj_test])
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\nAccuracy:", accuracy_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Healthy", "T1D", "MS"]
))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Healthy","T1D","MS"],
            yticklabels=["Healthy","T1D","MS"])
plt.title("Confusion Matrix")
plt.show()

# AUC
auc = roc_auc_score(y_test, y_pred_prob, multi_class="ovr")
print("AUC Score:", auc)

# ===============================
# 14. Precision / Recall / F1 Graph
# ===============================
precision = precision_score(y_true, y_pred, average=None)
recall = recall_score(y_true, y_pred, average=None)
f1 = f1_score(y_true, y_pred, average=None)

classes = ["Healthy", "T1D", "MS"]
x = np.arange(len(classes))
width = 0.25

plt.figure(figsize=(10,6))

plt.bar(x - width, precision, width, label='Precision')
plt.bar(x, recall, width, label='Recall')
plt.bar(x + width, f1, width, label='F1-score')

plt.xticks(x, classes)
plt.ylabel("Score")
plt.title("Precision, Recall, F1-score")
plt.legend()

plt.show()

# ===============================
# 15. Save Model
# ===============================
model.save("attention_tcr_model.keras")
print("✅ Model saved successfully!")




"""

# ===============================
#new
# 1. Import Libraries
# ===============================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D,
    Bidirectional, LSTM, Dense,
    Dropout, concatenate
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ===============================
# 2. Load Data
# ===============================
X_seq = np.load("X_seq.npy")
X_v   = np.load("X_v.npy")
X_j   = np.load("X_j.npy")
y     = np.load("y.npy")

print("Data shapes:")
print("X_seq:", X_seq.shape)
print("X_v:", X_v.shape)
print("X_j:", X_j.shape)
print("y:", y.shape)

# ===============================
# 3. Train-Test Split
# ===============================
Xseq_train, Xseq_test, \
Xv_train, Xv_test, \
Xj_train, Xj_test, \
y_train, y_test = train_test_split(
    X_seq, X_v, X_j, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", Xseq_train.shape[0])
print("Testing samples:", Xseq_test.shape[0])

# ===============================
# 4. Vocabulary & Sequence Info
# ===============================
seq_len = X_seq.shape[1]
vocab_seq = int(np.max(X_seq)) + 1
vocab_v   = int(np.max(X_v)) + 1
vocab_j   = int(np.max(X_j)) + 1

# ===============================
# 5. CDR3 Branch (CNN → BiLSTM)
# ===============================
input_seq = Input(shape=(seq_len,))

# Embedding
embed_seq = Embedding(vocab_seq, 128)(input_seq)

# CNN (NO pooling here!)
cnn = Conv1D(
    filters=64,
    kernel_size=5,
    activation="relu",
    padding="same"
)(embed_seq)

# BiLSTM receives CNN output
lstm = Bidirectional(LSTM(64))(cnn)

# Final sequence feature
seq_out = lstm

# ===============================
# 6. V Gene Branch
# ===============================
input_v = Input(shape=(1,))
embed_v = Embedding(vocab_v, 16)(input_v)
v_out = embed_v[:, 0, :]   # Flatten (since shape is (batch,1,16))

# ===============================
# 7. J Gene Branch
# ===============================
input_j = Input(shape=(1,))
embed_j = Embedding(vocab_j, 16)(input_j)
j_out = embed_j[:, 0, :]   # Flatten

# ===============================
# 8. Combine All Features
# ===============================
combined = concatenate([seq_out, v_out, j_out])

dense = Dense(128, activation="relu")(combined)
dense = Dropout(0.3)(dense)

output = Dense(3, activation="softmax")(dense)

# ===============================
# 9. Build Model
# ===============================
model = Model(
    inputs=[input_seq, input_v, input_j],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===============================
# 10. Train Model
# ===============================
history = model.fit(
    [Xseq_train, Xv_train, Xj_train],
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(
        [Xseq_test, Xv_test, Xj_test],
        y_test
    )
)

# ===============================
# 11. Accuracy & Loss Plots
# ===============================
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# ===============================
# 12. Predictions & Evaluation
# ===============================
y_pred_prob = model.predict([Xseq_test, Xv_test, Xj_test])
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

acc = accuracy_score(y_true, y_pred)
print("\nAccuracy:", acc)

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Healthy", "T1D", "MS"]
))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy", "T1D", "MS"],
    yticklabels=["Healthy", "T1D", "MS"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

auc = roc_auc_score(y_test, y_pred_prob, multi_class="ovr")
print("AUC Score:", auc)

# ===============================
# 13. Save Model
# ===============================
print("Saving model in:", os.getcwd())
model.save("cnn_bilstm_sequential_tcr_model.h5")
print("✅ Model saved successfully!")


(Old)
#train_code
import numpy as np
import matplotlib.pyplot as plt


from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, GlobalMaxPooling1D,
    Bidirectional, LSTM, Dense, Dropout, concatenate
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


import seaborn as sns


X_seq = np.load("X_seq.npy")
X_v   = np.load("X_v.npy")
X_j   = np.load("X_j.npy")
y     = np.load("y.npy")


print("Data shapes:")
print("X_seq:", X_seq.shape)
print("X_v:", X_v.shape)
print("X_j:", X_j.shape)
print("y:", y.shape)


Xseq_train, Xseq_test, \
Xv_train, Xv_test, \
Xj_train, Xj_test, \
y_train, y_test = train_test_split(
    X_seq, X_v, X_j, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("Training samples:", Xseq_train.shape[0])
print("Testing samples:", Xseq_test.shape[0])


seq_len = X_seq.shape[1]
vocab_seq = int(np.max(X_seq)) + 1
vocab_v   = int(np.max(X_v)) + 1
vocab_j   = int(np.max(X_j)) + 1


# ---- CDR3 Sequence Branch ----
input_seq = Input(shape=(seq_len,))
embed_seq = Embedding(vocab_seq, 128)(input_seq)


cnn = Conv1D(filters=64, kernel_size=5, activation="relu")(embed_seq)
cnn = GlobalMaxPooling1D()(cnn)


lstm = Bidirectional(LSTM(64))(embed_seq)


seq_out = concatenate([cnn, lstm])


# ---- V Gene Branch ----
input_v = Input(shape=(1,))
embed_v = Embedding(vocab_v, 16)(input_v)
v_out = GlobalMaxPooling1D()(embed_v)


# ---- J Gene Branch ----
input_j = Input(shape=(1,))
embed_j = Embedding(vocab_j, 16)(input_j)
j_out = GlobalMaxPooling1D()(embed_j)


# ---- Combine All ----
combined = concatenate([seq_out, v_out, j_out])


dense = Dense(128, activation="relu")(combined)
dense = Dropout(0.3)(dense)


output = Dense(3, activation="softmax")(dense)


model = Model(
    inputs=[input_seq, input_v, input_j],
    outputs=output
)


model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


model.summary()


history = model.fit(
    [Xseq_train, Xv_train, Xj_train],
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(
        [Xseq_test, Xv_test, Xj_test],
        y_test
    )
)


import matplotlib.pyplot as plt


plt.plot(history.history["accuracy"],label="Train Accuracy")


plt.plot(history.history["val_accuracy"], label="Val Accuracy")


plt.xlabel("Epochs")
plt.ylabel("Accuracy")


plt.legend()


plt.show()


plt.plot(history.history["loss"], label="Train Loss")


plt.plot(history.history["val_loss"],label="Val Loss")


plt.xlabel("Epochs")
plt.ylabel("Loss")


plt.legend()
plt.show()




# Predictions
y_pred_prob = model.predict([Xseq_test, Xv_test, Xj_test])
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)


# Accuracy
acc = accuracy_score(y_true, y_pred)
print("\nAccuracy:", acc)


# Classification Report
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Healthy", "T1D", "MS"]
))


cm = confusion_matrix(y_true, y_pred)


plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy", "T1D", "MS"],
    yticklabels=["Healthy", "T1D", "MS"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


auc = roc_auc_score(y_test, y_pred_prob, multi_class="ovr")
print("AUC Score:", auc)


import os
print("Saving model in:", os.getcwd())
model.save("hybrid_cnn_bilstm_tcr_model.h5")
model.summary()


print("Model saved successfully!")














































































































import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from transformers import BertTokenizer, BertModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

# ===============================
# 1. Load Dataset
# ===============================

data = pd.read_csv("tcr_reduced_30k.csv")

sequences = data["CDR3_seq"].astype(str).tolist()
labels = data["label"].values  # already 0,1,2

# Format sequences for ProtBERT (space separated amino acids)
def format_sequence(seq):
    return " ".join(list(seq))

sequences = [format_sequence(seq) for seq in sequences]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    sequences, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# ===============================
# 2. Load ProtBERT
# ===============================

MODEL_NAME = "Rostlab/prot_bert"

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
bert_model = BertModel.from_pretrained(MODEL_NAME)

# Freeze ProtBERT (safer for 30k dataset)
for param in bert_model.parameters():
    param.requires_grad = False

# ===============================
# 3. Custom Dataset
# ===============================

class TCRDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        encoding = tokenizer(
            self.sequences[idx],
            padding="max_length",
            truncation=True,
            max_length=50,
            return_tensors="pt"
        )

        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dataset = TCRDataset(X_train, y_train)
test_dataset = TCRDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

# ===============================
# 4. Classification Model
# ===============================

class ProtBERTClassifier(nn.Module):
    def __init__(self, bert_model):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(1024, 3)  # 3 classes

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        x = self.dropout(cls_embedding)
        logits = self.fc(x)
        return logits

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ProtBERTClassifier(bert_model).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ===============================
# 5. Training
# ===============================

EPOCHS = 5

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch in train_loader:
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels_batch = batch["labels"].to(device)

        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")

# ===============================
# 6. Evaluation
# ===============================

model.eval()
preds = []
true = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels_batch = batch["labels"].to(device)

        outputs = model(input_ids, attention_mask)
        probs = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(probs, dim=1)

        preds.extend(predictions.cpu().numpy())
        true.extend(labels_batch.cpu().numpy())

print("\nAccuracy:", accuracy_score(true, preds))
print("\nClassification Report:\n")
print(classification_report(true, preds))

# ===============================
# 7. Unknown Disease Detection
# ===============================

def predict_with_rejection(sequence, threshold=0.7):
    model.eval()

    formatted = format_sequence(sequence)

    encoding = tokenizer(
        formatted,
        padding="max_length",
        truncation=True,
        max_length=50,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    confidence = np.max(probs)
    pred_class = np.argmax(probs)

    labels_map = ["Healthy", "T1D", "MS"]

    if confidence < threshold:
        result = "Unknown Autoimmune Disease"
    else:
        result = labels_map[pred_class]

    print("Prediction:", result)
    print("Confidence:", confidence)
    print("Probabilities:", probs)

    return result

# Example
predict_with_rejection("CASSIRSSYEQYF")




# =====================================================
# 1. IMPORT LIBRARIES
# =====================================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D,
    Bidirectional, LSTM,
    Dense, Dropout,
    concatenate, Flatten
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# =====================================================
# 2. LOAD DATA
# =====================================================
X_seq = np.load("X_seq.npy")
X_v   = np.load("X_v.npy")
X_j   = np.load("X_j.npy")
y     = np.load("y.npy")

print("Data shapes:")
print("X_seq:", X_seq.shape)
print("X_v:", X_v.shape)
print("X_j:", X_j.shape)
print("y:", y.shape)

# =====================================================
# 3. TRAIN TEST SPLIT
# =====================================================
Xseq_train, Xseq_test, \
Xv_train, Xv_test, \
Xj_train, Xj_test, \
y_train, y_test = train_test_split(
    X_seq, X_v, X_j, y,
    test_size=0.2,
    random_state=42,
    stratify=np.argmax(y, axis=1)   # ✅ FIX (important)
)

# =====================================================
# 4. VOCABULARY INFO
# =====================================================
seq_len = X_seq.shape[1]
vocab_seq = int(np.max(X_seq)) + 1
vocab_v   = int(np.max(X_v)) + 1
vocab_j   = int(np.max(X_j)) + 1

# =====================================================
# 5. CDR3 BRANCH (CNN → BiLSTM)
# =====================================================
input_seq = Input(shape=(seq_len,), name="CDR3_Input")

# Embedding Layer
embed_seq = Embedding(
    input_dim=vocab_seq,
    output_dim=128,
    name="Embedding_Layer"
)(input_seq)

# CNN extracts LOCAL motifs
cnn = Conv1D(
    filters=64,
    kernel_size=5,
    activation="relu",
    padding="same",
    name="CNN_Motif"
)(embed_seq)

# BiLSTM learns sequence context
lstm = Bidirectional(
    LSTM(64),
    name="BiLSTM_Context"
)(cnn)

seq_out = lstm

# =====================================================
# 6. V GENE BRANCH
# =====================================================
input_v = Input(shape=(1,), name="V_Input")
embed_v = Embedding(vocab_v, 16)(input_v)
v_out = Flatten()(embed_v)

# =====================================================
# 7. J GENE BRANCH
# =====================================================
input_j = Input(shape=(1,), name="J_Input")
embed_j = Embedding(vocab_j, 16)(input_j)
j_out = Flatten()(embed_j)

# =====================================================
# 8. FEATURE FUSION
# =====================================================
combined = concatenate(
    [seq_out, v_out, j_out],
    name="Feature_Fusion"
)

dense = Dense(128, activation="relu")(combined)
dense = Dropout(0.3)(dense)

output = Dense(3, activation="softmax", name="Disease_Output")(dense)

# =====================================================
# 9. BUILD MODEL
# =====================================================
model = Model(
    inputs=[input_seq, input_v, input_j],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================================
# 10. TRAIN MODEL
# =====================================================
history = model.fit(
    [Xseq_train, Xv_train, Xj_train],
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(
        [Xseq_test, Xv_test, Xj_test],
        y_test
    )
)

# =====================================================
# 11. TRAINING CURVES
# =====================================================
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.legend()
plt.title("Accuracy")
plt.show()

plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.legend()
plt.title("Loss")
plt.show()

# =====================================================
# 12. EVALUATION
# =====================================================
y_pred_prob = model.predict([Xseq_test, Xv_test, Xj_test])
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

print("Accuracy:", accuracy_score(y_true, y_pred))

print(classification_report(
    y_true, y_pred,
    target_names=["Healthy","T1D","MS"]
))

cm = confusion_matrix(y_true, y_pred)

sns.heatmap(
    cm, annot=True, fmt="d",
    cmap="Blues",
    xticklabels=["Healthy","T1D","MS"],
    yticklabels=["Healthy","T1D","MS"]
)
plt.title("Confusion Matrix")
plt.show()

auc = roc_auc_score(y_test, y_pred_prob, multi_class="ovr")
print("AUC:", auc)

# =====================================================
# 13. SAVE MODEL
# =====================================================
model.save("cnn_bilstm_sequential_tcr_model.keras")
print("✅ Model saved")

# =====================================================
# 14. EXPLAINABLE AI FUNCTION (FIXED VERSION)
# =====================================================
import tensorflow as tf
import numpy as np

def explain_prediction(model, cdr3_seq, v_gene, j_gene):

    import tensorflow as tf
    import numpy as np

    # Convert to tensors
    cdr3_seq = tf.convert_to_tensor([cdr3_seq], dtype=tf.int32)
    v_gene = tf.convert_to_tensor([v_gene], dtype=tf.int32)
    j_gene = tf.convert_to_tensor([j_gene], dtype=tf.int32)

    # Get embedding layer (FIXED NAME)
    embedding_layer = model.get_layer("Embedding_Layer")

    with tf.GradientTape() as tape:

        # Forward pass
        preds = model([cdr3_seq, v_gene, j_gene], training=False)

        predicted_class = tf.argmax(preds[0])
        class_score = preds[:, predicted_class]

    # Compute gradients
    grads = tape.gradient(class_score, cdr3_seq)

    # Safety check
    if grads is None:
        raise ValueError("Gradients are None — check tensor dtype or layer connection.")

    importance = tf.abs(tf.cast(grads, tf.float32))[0].numpy()

    return importance, preds.numpy()[0], predicted_class.numpy()
# =====================================================
# 15. EXAMPLE EXPLANATION
# =====================================================
class_names = ["Healthy","T1D","MS"]

sample_index = 0

importance, probs, cls = explain_prediction(
    model,
    Xseq_test[sample_index],
    Xv_test[sample_index],
    Xj_test[sample_index]
)

print("Prediction:", class_names[cls])
print("Probabilities:", probs)

# =====================================================
# 16. VISUALIZATION
# =====================================================
plt.figure(figsize=(12,4))
plt.bar(range(len(importance)), importance)
plt.xlabel("Amino Acid Position")
plt.ylabel("Importance")
plt.title(f"Important Regions for {class_names[cls]}")
plt.show()


(New)
# ===============================
# 1. Import Libraries
# ===============================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D,
    Bidirectional, LSTM, Dense,
    Dropout, concatenate
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ===============================
# 2. Load Data
# ===============================
X_seq = np.load("X_seq.npy")
X_v   = np.load("X_v.npy")
X_j   = np.load("X_j.npy")
y     = np.load("y.npy")

print("Data shapes:")
print("X_seq:", X_seq.shape)
print("X_v:", X_v.shape)
print("X_j:", X_j.shape)
print("y:", y.shape)

# ===============================
# 3. Train-Test Split
# ===============================
Xseq_train, Xseq_test, \
Xv_train, Xv_test, \
Xj_train, Xj_test, \
y_train, y_test = train_test_split(
    X_seq, X_v, X_j, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# ===============================
# 14. Explain Prediction (XAI)
# ===============================

def explain_prediction(model, sample_seq, sample_v, sample_j, class_names):
    
    # Convert to tensor
    sample_seq = tf.convert_to_tensor(sample_seq[np.newaxis, :])
    sample_v   = tf.convert_to_tensor(sample_v[np.newaxis, :])
    sample_j   = tf.convert_to_tensor(sample_j[np.newaxis, :])

    with tf.GradientTape() as tape:
        tape.watch(sample_seq)

        preds = model([sample_seq, sample_v, sample_j])
        class_idx = tf.argmax(preds[0])
        class_output = preds[:, class_idx]

    # Compute gradients
    grads = tape.gradient(class_output, sample_seq)

    # Importance score
    importance = tf.abs(grads)[0].numpy()

    predicted_class = class_names[int(class_idx)]

    return importance, predicted_class, preds.numpy()[0]

print("Training samples:", Xseq_train.shape[0])
print("Testing samples:", Xseq_test.shape[0])

# ===============================
# 4. Vocabulary & Sequence Info
# ===============================
seq_len = X_seq.shape[1]
vocab_seq = int(np.max(X_seq)) + 1
vocab_v   = int(np.max(X_v)) + 1
vocab_j   = int(np.max(X_j)) + 1

# ===============================
# 5. CDR3 Branch (CNN → BiLSTM)
# ===============================
input_seq = Input(shape=(seq_len,))

# Embedding
embed_seq = Embedding(vocab_seq, 128)(input_seq)

# CNN (NO pooling here!)
cnn = Conv1D(
    filters=64,
    kernel_size=5,
    activation="relu",
    padding="same"
)(embed_seq)

# BiLSTM receives CNN output
lstm = Bidirectional(LSTM(64))(cnn)

# Final sequence feature
seq_out = lstm

# ===============================
# 6. V Gene Branch
# ===============================
input_v = Input(shape=(1,))
embed_v = Embedding(vocab_v, 16)(input_v)
v_out = embed_v[:, 0, :]   # Flatten (since shape is (batch,1,16))

# ===============================
# 7. J Gene Branch
# ===============================
input_j = Input(shape=(1,))
embed_j = Embedding(vocab_j, 16)(input_j)
j_out = embed_j[:, 0, :]   # Flatten

# ===============================
# 8. Combine All Features
# ===============================
combined = concatenate([seq_out, v_out, j_out])

dense = Dense(128, activation="relu")(combined)
dense = Dropout(0.3)(dense)

output = Dense(3, activation="softmax")(dense)

# ===============================
# 9. Build Model
# ===============================
model = Model(
    inputs=[input_seq, input_v, input_j],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===============================
# 10. Train Model
# ===============================
history = model.fit(
    [Xseq_train, Xv_train, Xj_train],
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(
        [Xseq_test, Xv_test, Xj_test],
        y_test
    )
)

# ===============================
# 11. Accuracy & Loss Plots
# ===============================
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# ===============================
# 12. Predictions & Evaluation
# ===============================
y_pred_prob = model.predict([Xseq_test, Xv_test, Xj_test])
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

acc = accuracy_score(y_true, y_pred)
print("\nAccuracy:", acc)

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Healthy", "T1D", "MS"]
))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy", "T1D", "MS"],
    yticklabels=["Healthy", "T1D", "MS"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

auc = roc_auc_score(y_test, y_pred_prob, multi_class="ovr")
print("AUC Score:", auc)

# ===============================
# 13. Save Model
# ===============================
print("Saving model in:", os.getcwd())
model.save("cnn_bilstm_sequential_tcr_model.h5")
print("✅ Model saved successfully!")

# ===============================
# 15. Example Explanation
# ===============================

class_names = ["Healthy", "T1D", "MS"]

sample_index = 0   # choose any test sample

importance, pred_class, probs = explain_prediction(
    model,
    Xseq_test[sample_index],
    Xv_test[sample_index],
    Xj_test[sample_index],
    class_names
)

print("\nPrediction:", pred_class)
print("Probabilities:", probs)
# ===============================
# 16. Visualization
# ===============================

plt.figure(figsize=(12,4))
plt.bar(range(len(importance)), importance)
plt.xlabel("Amino Acid Position")
plt.ylabel("Importance Score")
plt.title(f"Important Regions for Prediction: {pred_class}")
plt.show()





(Old)
#train_code
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, GlobalMaxPooling1D,
    Bidirectional, LSTM, Dense, Dropout, concatenate
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
X_seq = np.load("X_seq.npy")
X_v   = np.load("X_v.npy")
X_j   = np.load("X_j.npy")
y     = np.load("y.npy")

print("Data shapes:")
print("X_seq:", X_seq.shape)
print("X_v:", X_v.shape)
print("X_j:", X_j.shape)
print("y:", y.shape)

Xseq_train, Xseq_test, \
Xv_train, Xv_test, \
Xj_train, Xj_test, \
y_train, y_test = train_test_split(
    X_seq, X_v, X_j, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training samples:", Xseq_train.shape[0])
print("Testing samples:", Xseq_test.shape[0])

seq_len = X_seq.shape[1]
vocab_seq = int(np.max(X_seq)) + 1
vocab_v   = int(np.max(X_v)) + 1
vocab_j   = int(np.max(X_j)) + 1

# ---- CDR3 Sequence Branch ----
input_seq = Input(shape=(seq_len,))
embed_seq = Embedding(vocab_seq, 128)(input_seq)

cnn = Conv1D(filters=64, kernel_size=5, activation="relu")(embed_seq)
cnn = GlobalMaxPooling1D()(cnn)

lstm = Bidirectional(LSTM(64))(embed_seq)

seq_out = concatenate([cnn, lstm])

# ---- V Gene Branch ----
input_v = Input(shape=(1,))
embed_v = Embedding(vocab_v, 16)(input_v)
v_out = GlobalMaxPooling1D()(embed_v)

# ---- J Gene Branch ----
input_j = Input(shape=(1,))
embed_j = Embedding(vocab_j, 16)(input_j)
j_out = GlobalMaxPooling1D()(embed_j)

# ---- Combine All ----
combined = concatenate([seq_out, v_out, j_out])

dense = Dense(128, activation="relu")(combined)
dense = Dropout(0.3)(dense)

output = Dense(3, activation="softmax")(dense)

model = Model(
    inputs=[input_seq, input_v, input_j],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    [Xseq_train, Xv_train, Xj_train],
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(
        [Xseq_test, Xv_test, Xj_test],
        y_test
    )
)

plt.plot(history.history["accuracy"],label="Train Accuracy")

plt.plot(history.history["val_accuracy"], label="Val Accuracy")

plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()

plt.show()

plt.plot(history.history["loss"], label="Train Loss")

plt.plot(history.history["val_loss"],label="Val Loss")

plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.legend()
plt.show()


# Predictions
y_pred_prob = model.predict([Xseq_test, Xv_test, Xj_test])
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

# Accuracy
acc = accuracy_score(y_true, y_pred)
print("\nAccuracy:", acc)

# Classification Report
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Healthy", "T1D", "MS"]
))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy", "T1D", "MS"],
    yticklabels=["Healthy", "T1D", "MS"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

auc = roc_auc_score(y_test, y_pred_prob, multi_class="ovr")
print("AUC Score:", auc)

print("Saving model in:", os.getcwd())
model.save("hybrid_cnn_bilstm_tcr_model.h5")
model.summary()

print("Model saved successfully!")

























# # ===============================
# # Step 1: Import Libraries
# # ===============================
# import numpy as np
# import pandas as pd
# from tensorflow.keras.models import Model
# from tensorflow.keras.layers import (
#     Input, Embedding, Conv1D, GlobalMaxPooling1D,
#     Bidirectional, LSTM, Dense, Dropout, concatenate
# )
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.regularizers import l2
# from sklearn.model_selection import StratifiedKFold
# from sklearn.metrics import accuracy_score, classification_report

# # ===============================
# # Step 2: Load Encoded Data
# # ===============================
# X_seq = np.load("X_seq.npy")
# X_v   = np.load("X_v.npy")
# X_j   = np.load("X_j.npy")
# y     = np.load("y.npy")

# print("Data shapes:", X_seq.shape, X_v.shape, X_j.shape, y.shape)

# # ===============================
# # Step 3: Hyperparameters
# # ===============================
# n_splits = 5          # Cross-validation folds
# epochs = 10
# batch_size = 32
# dropout_rate = 0.3
# learning_rate = 0.001

# seq_len = X_seq.shape[1]
# vocab_seq = int(np.max(X_seq)) + 1
# vocab_v   = int(np.max(X_v)) + 1
# vocab_j   = int(np.max(X_j)) + 1

# y_labels = np.argmax(y, axis=1)

# # ===============================
# # Step 4: Build CNN + BiLSTM Model
# # ===============================
# def build_model(dropout_rate=0.3, lr=0.001):
#     # CDR3 sequence branch
#     input_seq = Input(shape=(seq_len,))
#     embed_seq = Embedding(vocab_seq, 128)(input_seq)
    
#     cnn = Conv1D(64, 5, activation="relu", kernel_regularizer=l2(0.001))(embed_seq)
#     cnn = GlobalMaxPooling1D()(cnn)
    
#     lstm = Bidirectional(LSTM(64, kernel_regularizer=l2(0.001)))(embed_seq)
    
#     seq_out = concatenate([cnn, lstm])
    
#     # V gene branch
#     input_v = Input(shape=(1,))
#     embed_v = Embedding(vocab_v, 16)(input_v)
#     v_out = GlobalMaxPooling1D()(embed_v)
    
#     # J gene branch
#     input_j = Input(shape=(1,))
#     embed_j = Embedding(vocab_j, 16)(input_j)
#     j_out = GlobalMaxPooling1D()(embed_j)
    
#     # Combine all features
#     combined = concatenate([seq_out, v_out, j_out])
    
#     dense = Dense(128, activation="relu", kernel_regularizer=l2(0.001))(combined)
#     dense = Dropout(dropout_rate)(dense)
#     output = Dense(3, activation="softmax")(dense)
    
#     model = Model(inputs=[input_seq, input_v, input_j], outputs=output)
#     model.compile(optimizer=Adam(learning_rate=lr),
#                   loss="categorical_crossentropy",
#                   metrics=["accuracy"])
#     return model

# # ===============================
# # Step 5: 5-Fold Cross-Validation
# # ===============================
# skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
# fold_no = 1
# acc_list = []

# for train_idx, val_idx in skf.split(X_seq, y_labels):
#     print(f"\n--- Fold {fold_no} ---")
    
#     Xseq_train, Xseq_val = X_seq[train_idx], X_seq[val_idx]
#     Xv_train, Xv_val     = X_v[train_idx], X_v[val_idx]
#     Xj_train, Xj_val     = X_j[train_idx], X_j[val_idx]
#     y_train, y_val       = y[train_idx], y[val_idx]
    
#     # Build and train model
#     model = build_model(dropout_rate=dropout_rate, lr=learning_rate)
#     model.fit([Xseq_train, Xv_train, Xj_train],
#               y_train,
#               epochs=epochs,
#               batch_size=batch_size,
#               validation_data=([Xseq_val, Xv_val, Xj_val], y_val),
#               verbose=1)
    
#     # Predict and evaluate
#     y_pred_prob = model.predict([Xseq_val, Xv_val, Xj_val])
#     y_pred = np.argmax(y_pred_prob, axis=1)
#     y_true = np.argmax(y_val, axis=1)
    
#     acc = accuracy_score(y_true, y_pred)
#     print(f"Fold {fold_no} Accuracy: {acc:.4f}")
#     acc_list.append(acc)
    
#     print("Classification Report:")
#     print(classification_report(y_true, y_pred, target_names=["Healthy","T1D","MS"]))
    
#     fold_no += 1

# print(f"\n✅ Average Cross-Validation Accuracy: {np.mean(acc_list):.4f}")

# # ===============================
# # Step 6: Save Final Model
# # ===============================
# model.save("final_cnn_bilstm_tcr_model.h5")
# print("✅ Final model saved successfully!")



"""


























