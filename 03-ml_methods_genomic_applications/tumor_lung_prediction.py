# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
# Download data from https://sbcb.inf.ufrgs.br/barracurda
# Tissu: lung, format: csv

import pandas as pd

lung1 = pd.read_csv("data/GSE87340.csv.zip")
lung2 = pd.read_csv("data/GSE60052.csv.zip")
lung3 = pd.read_csv("data/GSE40419.csv.zip")
lung4 = pd.read_csv("data/GSE37764.csv.zip")
lung_1_4 = pd.concat([lung1, lung2, lung3, lung4])

lung_1_4.iloc[:,0:10].head()

# %%
lung_1_4.isna().sum()

# %%
lung_1_4.isna().sum().sum()

# %%
lung_1_4.head()

# %%
df = lung_1_4['class'].value_counts().reset_index()

# %%
import seaborn as sns
import matplotlib.pyplot as plt
sns.barplot(x = "class", y = "count", data=df)
plt.xlabel("Number of samples")
plt.ylabel("Class")

# %%
df

# %%
set(lung_1_4['class'])

# %%
lung_1_4['class'] = lung_1_4['class'].replace(' Normal', 'Normal')
lung_1_4['class'] = lung_1_4['class'].replace(' Tumor', 'Tumor')
df = lung_1_4['class'].value_counts().reset_index()

# %%
sns.barplot(x = "class", y = "count", data=df)
plt.xlabel("Number of samples")
plt.ylabel("Class")

# %%
df

# %%
lung_1_4_m = pd.melt(lung_1_4.iloc[:,1:12], id_vars = "class")

# %%
ax = sns.boxplot(x = "variable" , y = "value", data = lung_1_4_m, hue = "class")
ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
plt.xlabel("Genes")
plt.ylabel("Expression")

# %%
x_data = lung_1_4.drop(['class', 'ID'], axis = 1).values
y_data = lung_1_4['class'].values

# %%
classes = lung_1_4['class'].unique().tolist()

# %%
import numpy as np
func = lambda x: classes.index(x)
y_data = np.asarray([func(i) for i in y_data], dtype = "float32")

# %%
y_data # 0 is the normal class and 1 is the tumor class

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x_data, y_data, random_state = 42, test_size=0.25, stratify = y_data)

# %%
X_train.shape, X_test.shape, y_train.shape, y_test.shape

# %%
model_lung1 = LogisticRegression()
model_lung1.fit(X_train, y_train)

# %%
X_test[12]

# %%
X_test[12].reshape(1,-1)

# %%
pred = model_lung1.predict(X_test[12].reshape(1,-1))

# %%
pred

# %%
y_test[12]

# %%
all_pred_lung = model_lung1.predict(X_test)

# %%
all_pred_lung

# %%
model_lung1.score(X_test, y_test)

# %%
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
cm = confusion_matrix(y_test, all_pred_lung)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
display_labels = ["Normal", 'Tumor'])
disp.plot()
plt.show()

# %%
report = classification_report(y_test, all_pred_lung, output_dict=True)

# %%
report_df = pd.DataFrame(report).transpose()

# %%
report_df

# %%
