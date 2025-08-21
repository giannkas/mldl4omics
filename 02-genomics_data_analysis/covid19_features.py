from Bio import SeqIO
from Bio.SeqUtils import gc_fraction
import matplotlib.pyplot as plt
import pandas as pd

nclt = ['A', 'T', 'C', 'G']
features_dict = {}


with open("covid19.fasta") as file_in:
	for record in SeqIO.parse(file_in, "fasta"):
		features_dict['Size'] = len(record)
		features_dict['GC_content'] = round(gc_fraction(record.seq)*100, 2)
		features_dict['A'] = round(record.seq.count('A')/len(record)*100, 2)
		features_dict['C'] = round(record.seq.count('C')/len(record)*100, 2)
		features_dict['G'] = round(record.seq.count('G')/len(record)*100, 2)
		features_dict['T'] = round(record.seq.count('T')/len(record)*100, 2)

		for n1 in nclt:
			for n2 in nclt:
				di_nclt = n1 + n2
				features_dict[di_nclt] = record.seq.count(di_nclt)

features_df = pd.DataFrame.from_dict([features_dict])
features_df['virus'] = "SARS-COV-2"
features_df.to_csv("covid19_features.csv", index=None)
