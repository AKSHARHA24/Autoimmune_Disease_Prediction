
# CROSS VALIDATION
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, GlobalMaxPooling1D,
    Bidirectional, LSTM, Dense, Dropout,
    concatenate, Flatten
)

# LOAD DATA

X_seq = np.load("X_seq.npy")
X_v   = np.load("X_v.npy")
X_j   = np.load("X_j.npy")
y     = np.load("y.npy")

print("Data shapes:")
print("X_seq:", X_seq.shape)
print("X_v:", X_v.shape)
print("X_j:", X_j.shape)
print("y:", y.shape)


# PARAMETERS

n_splits = 5
epochs = 15
batch_size = 32

seq_len = X_seq.shape[1]

vocab_seq = int(np.max(X_seq)) + 1
vocab_v   = int(np.max(X_v)) + 1
vocab_j   = int(np.max(X_j)) + 1

# Convert one-hot → labels
y_labels = np.argmax(y, axis=1)


# STRATIFIED K-FOLD

skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

fold_no = 1
acc_list = []


# TRAIN LOOP

for train_index, val_index in skf.split(X_seq, y_labels):

    print(f"\n Fold {fold_no}")

    # Split data
    Xseq_train, Xseq_val = X_seq[train_index], X_seq[val_index]
    Xv_train, Xv_val     = X_v[train_index], X_v[val_index]
    Xj_train, Xj_val     = X_j[train_index], X_j[val_index]
    y_train, y_val       = y[train_index], y[val_index]

    # MODEL BUILDING
   

    # 🔹 Sequence Input
    input_seq = Input(shape=(seq_len,))
    embed_seq = Embedding(vocab_seq, 128)(input_seq)

    # CNN → BiLSTM 
    cnn = Conv1D(128, 5, activation="relu", padding="same")(embed_seq)
    lstm = Bidirectional(LSTM(128))(cnn)

    # CNN pooling
    cnn_pool = GlobalMaxPooling1D()(cnn)

    # Combine CNN + LSTM
    seq_out = concatenate([cnn_pool, lstm])

    # 🔹 V gene branch
    input_v = Input(shape=(1,))
    embed_v = Embedding(vocab_v, 32)(input_v)
    v_out = Flatten()(embed_v)

    # 🔹 J gene branch
    input_j = Input(shape=(1,))
    embed_j = Embedding(vocab_j, 32)(input_j)
    j_out = Flatten()(embed_j)

    # 🔹 Combine all
    combined = concatenate([seq_out, v_out, j_out])

    dense = Dense(128, activation="relu")(combined)
    dense = Dropout(0.4)(dense)

    output = Dense(3, activation="softmax")(dense)

    
    # COMPILE MODEL
    
    model = Model(inputs=[input_seq, input_v, input_j], outputs=output)

    model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

    # TRAIN
   
    model.fit(
        [Xseq_train, Xv_train, Xj_train],
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=([Xseq_val, Xv_val, Xj_val], y_val),
        verbose=1
    )

    # EVALUATION
   
    y_pred_prob = model.predict([Xseq_val, Xv_val, Xj_val])
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_val, axis=1)

    acc = accuracy_score(y_true, y_pred)
    print(f" Fold {fold_no} Accuracy: {acc:.4f}")

    acc_list.append(acc)

    print("\n Classification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["Healthy", "T1D", "MS"]
    ))

    fold_no += 1

# FINAL RESULT

print("\n=================================")
print(f" Average Accuracy ({n_splits}-Fold): {np.mean(acc_list):.4f}")
print("=================================")