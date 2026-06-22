
#reduced_dataset
import pandas as p

data = p.read_csv("tcr_preprocessed.csv")

print(data["label"].value_counts())

samples_per_class = 10000

healthy_sample = data[data["label"] == 0].sample(n=samples_per_class,random_state = 42)
t1d_sample = data[data["label"] == 1].sample(n=samples_per_class,random_state = 42)
ms_sample = data[data["label"] == 2].sample(n=samples_per_class,random_state = 42)


data_reduced = p.concat([healthy_sample, t1d_sample,ms_sample], ignore_index = True )


data_reduced = data_reduced.sample(frac=1,random_state=42).reset_index(drop=True)


data_reduced.to_csv("tcr_reduced_30k.csv",index=False)
print("Reduced Dataset Saved as tcr_reduced_30k.csv")
print(data_reduced["label"].value_counts())
