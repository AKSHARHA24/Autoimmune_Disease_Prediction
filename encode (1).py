
#encode
import pandas as p
import numpy as n
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
from tensorflow.keras.utils import  to_categorical

data = p.read_csv("tcr_reduced_30k.csv")

cdr3_tokenizer = Tokenizer(char_level=True)
cdr3_tokenizer.fit_on_texts(data["CDR3_seq"])

X_seq = cdr3_tokenizer.texts_to_sequences(data["CDR3_seq"])

max_seq_len = max(len(seq) for seq in X_seq)
X_seq = pad_sequences(X_seq,maxlen=max_seq_len,padding="post")

print("X_seq shape:",X_seq.shape)

vgene_tokenizer = Tokenizer()
vgene_tokenizer.fit_on_texts(data["V_gene"])

X_v=vgene_tokenizer.texts_to_sequences(data["V_gene"])
X_v = pad_sequences(X_v, maxlen=1,padding="post")

print("X_v shape:",X_v.shape)

jgene_tokenizer = Tokenizer()
jgene_tokenizer.fit_on_texts(data["J_gene"])

X_j=jgene_tokenizer.texts_to_sequences(data["J_gene"])

X_j = pad_sequences(X_j, maxlen=1,padding="post")
print("X_j shape:",X_v.shape)


y = data["label"].values

num_classes = len(n.unique(y))

y = to_categorical(y, num_classes=num_classes)
print("y shape:", y.shape)




with open("cdr3_tokenizer.pkl","wb") as f:
    pickle.dump(cdr3_tokenizer,f)
with open("jgene_tokenizer.pkl","wb") as f:
    pickle.dump(jgene_tokenizer,f)
with open("vgene_tokenizer.pkl","wb") as f:
    pickle.dump(vgene_tokenizer,f)
print("Encoding completed and tokenizers saved")


n.save("X_seq.npy",X_seq)
n.save("X_v.npy",X_v)
n.save("X_j.npy",X_j)
n.save("y.npy",y)

print("Encoded arrays saved as .npy files!!")
