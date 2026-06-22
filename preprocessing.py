#preprocessing
import pandas as p


healthy = p.read_csv("healthy.csv")
t1d = p.read_csv("t1d.csv")
ms = p.read_csv("ms.csv")


healthy = healthy[["CDR3_seq","V_gene","J_gene"]]
healthy["label"] = 0


t1d = t1d[["CDR3_seq","V_gene","J_gene"]]
t1d["label"] = 1


ms = ms[["CDR3_seq","V_gene","J_gene"]]
ms["label"] = 2


data = p.concat([healthy,t1d,ms], ignore_index = True)


data.dropna(inplace = True)


data["CDR3_seq"] = data["CDR3_seq"].str.upper()
data["V_gene"] = data["V_gene"].str.upper()
data["J_gene"] = data["J_gene"].str.upper()


data = data[data["CDR3_seq"].str.len()>=6]


data.reset_index(drop=True, inplace=True)




data.to_csv("tcr_preprocessed.csv",index=False)
print("Preprocessing Completed. File Save as tcr_preprocessed.csv")







