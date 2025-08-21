# Machine Learning and Deep Learning for Genomics

This repository contains scripts for analyzing genomic data and applying machine learning and deep learning techniques to biological datasets.

## Repository Structure

### 1. `02-genomics_data_analysis/`
This directory contains scripts and data for analyzing genomic features, particularly for COVID-19. Key files include:
- `covid19_features.py`: Extracts features from genomic data.
- `covid19_meta.py`: Processes metadata related to COVID-19 samples.
- `covid19.fasta`: FASTA file containing genomic sequences.
- `my_motif.png`: Visualization of motifs in the genomic data.

### 2. `03-ml_methods_genomic_applications/`
This directory focuses on machine learning applications in genomics, such as tumor classification:
- `tumor_lung_prediction.py`: Python script version of the paired notebook, which predicts lung tumor types using gene expression data.

### 3. `04-neural_networks/`
This directory explores the use of neural networks for genomic data analysis:
- `graph_neural_network.py`: Python script version of the paired notebook, which implements a Graph Neural Network (GNN) for multi-label node classification on biological graphs.

## Setup

To run the notebooks, you will need Python, [Jupyter](https://jupyter.org/) (either JupyterLab or Jupyter Notebook), and a number of Python librairies. The easiest way to install of this is to use [conda](https://docs.conda.io/en/latest/) and set up an environment specific to this course using the file `libraries_list.yml`. To this end, you can either:
* if you prefer graphical user interfaces: (1) [install Anaconda](https://docs.anaconda.com/anaconda/install/index.html) and (2) follow the instructions under "Importing an environment" [of the tutorial](https://docs.anaconda.com/anaconda/navigator/tutorials/manage-environments/) to import the environment in `libraries_list.yml`;
* if you prefer the command line: (1) [install conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html) and (2) use the following instructions in the command line:
```bash
   conda env create -f libraries_list.yml -n mldl4omics
   conda activate mldl4omics
```