import pandas as pd

lung1 = pd.read_csv("data/GSE87340.csv.zip")
lung2 = pd.read_csv("data/GSE60052.csv.zip")
lung3 = pd.read_csv("data/GSE40419.csv.zip")
lung4 = pd.read_csv("data/GSE37764.csv.zip")
lung_1_4 = pd.concat([lung1, lung2, lung3, lung4])

print(lung_1_4.iloc[:,0:10].head())