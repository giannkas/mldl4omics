from Bio import SeqIO
from Bio.SeqUtils import gc_fraction
import matplotlib.pyplot as plt

nclt = ['A', 'T', 'C', 'G']
di_nclt_dict = {}


with open("covid19.fasta") as fh_in:
	for record in SeqIO.parse(fh_in, "fasta"):
		print(f'sequence information: {record}')
		print(f'sequence length: {len(record)}')
		print(f'GC content: {gc_fraction(record.seq)*100:.2f}')
		seq_record = record.seq
		seq_length = len(record.seq)
		print(f'% of Ts: {seq_record.count("T")/seq_length*100:.2f}')
		print(f'% of As: {seq_record.count("A")/seq_length*100:.2f}')
		print(f'% of Cs: {seq_record.count("C")/seq_length*100:.2f}')
		print(f'% of Gs: {seq_record.count("G")/seq_length*100:.2f}')
		for n1 in nclt:
			for n2 in nclt:
				di_nclt = n1 + n2
				di_nclt_dict[di_nclt] = record.seq.count(di_nclt)
di_nclt = [k for k, v in di_nclt_dict.items()]
counts = [v for k, v in di_nclt_dict.items()]
print(di_nclt_dict)
plt.bar(di_nclt, counts)
plt.ylabel("Counts")
plt.show()