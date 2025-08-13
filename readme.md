# Enhanced Subgraph Learning in 2-FWL GNNs via Local Connectivity, Spectral, and Distance Encodings

This repo contains the code for the paper "Enhanced Subgraph Learning in 2-FWL GNNs via Local Connectivity, Spectral, and Distance Encodings" KDD2025

## Core Contributions

### Key Limitations of Existing Graph Structural Encodings (GSEs):
1. **Ineffective Feature Capture**:
   - Existing GSEs struggle to simultaneously capture **spectral and distance-based features**, leading to suboptimal performance in 2-FWL GNNs.
   - They exhibit **coarse receptive fields** and low sensitivity to **local connectivity measures**, which are critical for detecting fine-grained structures (e.g., biconnected subgraphs, cut-nodes, cut-edges).
2. **Limitations of Power Series-Based GSEs**:
   - GSEs based on the power series of the normalized adjacency matrix, $\textbf{A}^{K} = [I, \hat{A}, \hat{A}^{2}, \dots, \hat{A}^{K}]$ (called **Mono**), capture **low- and high-frequency spectral information** and **short-range distance interactions**.
   - However, they fail to capture **middle-frequency spectral information** and **long-range distance interactions** in large graphs.
     - The monomial basis $[1, (1-\lambda), (1-\lambda)^{2}, \dots]$ becomes ineffective for $\lambda \approx 1$ (middle frequencies) and large $k$ (long-range interactions), as $(1-\lambda)^{k} \to 0$.
   - Similar limitations apply to GSEs based on the random walk probability matrix, $\textbf{W}^{K} = [I, \hat{W}, \hat{W}^{2}, \dots, \hat{W}^{K}]$ (called **RRWP**).
   - They have coarse receptive fields limited to ego subgraphs.

![image-20250225105136152](images/figure1.png)

Figure 1 shows that the limitation in capturing spectral features exists with current GSEs such as RRWP and Mono, and that this limitation can be overcome by using Cheb or Bern.

![image-20250225110124216](images/figure2.png)

Figure 2 shows that there is a theory-practice gap in capturing fine-grained structural patterns such as biconnected subgraphs, and that the local connectivity measures can improve the capture.

### Proposed Solutions:

1. **Chebyshev-Based GSE (Cheb)**:
   - Defined as $\textbf{C}^{K} = [\hat{C}^{0}, \hat{C}^{1}, \dots, \hat{C}^{K}]$, where $\hat{C}^{0} = I$, $\hat{C}^{1} = \hat{A}$, and $\hat{C}^{k} = 2 \hat{A} \hat{C}^{k-1} - \hat{C}^{k-2}$ for $k \geq 2$.
   - Captures **full spectral and distance-based features** by maintaining distinct responses across frequencies and sufficient values for varying $k$.

2. **Bernstein-Based GSE (Bern)**:
   - Defined as $\textbf{B}^{K} = [\hat{B}^{K,0}, \hat{B}^{K,1}, \dots, \hat{B}^{K,K}]$, where $\hat{B}^{K,k} = \binom{K}{k} \frac{1}{2^K} (I - \hat{A})^{k} (I + \hat{A})^{K - k}$.
   - Captures **full spectral features** but fails to capture **distance-based features**, as it is limited to ego subgraphs of radius $K$.
   - Demonstrates that **spectral features alone are insufficient** for expressive GSEs.

3. **Local Connectivity, Spectral, and Distance Encodings (CSD)**:
   - A novel GSE that incorporates **local connectivity measures** and a polynomial GSE (e.g., RRWP or Cheb) to capture **local connectivity**, **partial/full spectral**, and **distance-based features** as required by the task.


### Key Insights:
- Capturing **both spectral and distance-based features** simultaneously is crucial for effective GSEs.
- **Cheb** addresses the limitations of existing GSEs by effectively capturing **full spectral and distance-based features**.
- **Bern** highlights the importance of spectral features but underscores the need for **distance-based feature integration**, demonstrating that spectral features alone are insufficient.
- **CSD** enhances sensitivity to **local connectivity measures**, further improving GSE performance.
- **CSD with RRWP** is the most effective GSE for most real-world applications, where graphs are not large.

## Experiments

### Distinguishing Non-Isomorphic Graphs in BREC

1. Download the BREC dataset from [BREC_data_all.zip](https://github.com/GraphPKU/BREC/blob/Release/BREC_data_all.zip) and unzip it to `data/BREC/raw/`.
2. Run the following command to conduct the experiments.

```bash
for poly_method in rrwp cheb bern
do
for enc_dim in 2 4 6 8 10 12
do
for seed in 100 200 300 400 500 600 700 800 900 1000
do

python run_brec.py --cfg configs/brec.ppgn.poly.yaml --poly_method $poly_method --enc_dim $enc_dim --seed $seed

done
done
done

```

#### Results


**Pair Distinguishing Accuracies on BREC**

| GSE | Model | Basics (60) | Reg. (140) | Ext. (100) | CFIs (100) | Total (400) | Acc. (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| w/o GSE | 3-WL  | 60 | 50 | 100 | 60 | 270.0 | **67.5** |
| Spect. Feat.| EPGNN| 60| 49.98|100|5 | 214.98 | 53.75 |
| SPD | PPGN | 60 | 50 | 100 | 6 | 216 | 54.0 |
| Mono| PPGN | 60 | 50 | 100 | 52.0 | 262.0 | 65.5 |
| RRWP | PPGN | 60 | 50 | 100 | 51.9 | 261.9 | 65.5 |
| Bern| PPGN | 60 | 50 | 100 | 57.8 | 267.8 | 66.95 |
| Cheb| PPGN | 60 | 50 | 100 | 60 | 270.0 | **67.5** |


**Analysing the Effect of Polynomial Power.**

|       | Mono  | RRWP  | Bern  | Cheb  |
| :---: | :---: | :---: | :---: | :---: |
|4 | 258.8 ± 1.8 | 258.9 ± 1.9 | 256.0 ± 1.8 | 269.4 ± 0.8|
|6 | 262.0 ± 1.5 | 261.9 ± 1.4 | 266.5 ± 1.3 | 270.0 ± 0.0|
|8 | 260.0 ± 2.4 | 259.9 ± 2.3 | 267.2 ± 1.3 | 270.0 ± 0.0|
|10 | 259.3 ± 1.6 | 259.4 ± 1.7 | 267.8 ± 1.0 | 270.0 ± 0.0|
|12 | 258.2 ± 3.9 | 258.3 ± 4.0 | 267.5 ± 1.0 | 269.9 ± 0.3|
|14 | 256.5 ± 2.6 | 256.6 ± 2.7 | 267.2 ± 0.9 | 270.0 ± 0.0|
|16 | 252.9 ± 2.3 | 252.8 ± 2.4 | 265.6 ± 2.0 | 270.0 ± 0.0|
|18 | 254.2 ± 2.6 | 254.1 ± 2.7 | 259.1 ± 2.1 | 270.0 ± 0.0|
|20 | 249.2 ± 2.9 | 249.4 ± 3.0 | 240.6 ± 2.2 | 270.0 ± 0.0|


## ZINC

1. Run the following command to conduct the experiments on ZINC-subset.

```bash
## PPGN + RRWP

for enc_dim in 6 8 10 12 14
do
for poly_method in rrwp 
do

python run_zinc.py --cfg configs/zinc.ppgn.poly.yaml --poly_method $poly_method --enc_dim $enc_dim
done
done


## PPGN + CSD

for enc_dim in 12 14 16 18 20
# enc_dim = conn_dim + poly_dim
# poly_dim: 5 7 9 11 13, conn_dim = 7
do
for poly_method in rrwp 
do

python run_zinc.py --cfg configs/zinc.ppgn.connpoly.yaml --enc_dim $enc_dim 

done
done

```

2. Run the following command to conduct the experiments on ZINC-full.

```bash
for enc_dim in 16
do
for poly_method in rrwp
do

python run_zincfull.py --cfg configs/zincfull.ppgn.connpoly.yaml --poly_method $poly_method --enc_dim $enc_dim 
python run_zincfull.py --cfg configs/zincfull.ppgn.poly.yaml --poly_method $poly_method --enc_dim $enc_dim 

done
done

```


## QM9

1. Run the following command to conduct the experiments on QM9.

```bash
## PPGN + RRWP

for enc_dim in 6 8 10 12 14
do
for poly_method in rrwp 
do

python run_qm9.py --cfg configs/qm9.ppgn.poly.yaml --poly_method $poly_method --enc_dim $enc_dim
done
done


## PPGN + CSD

for enc_dim in 10 12 14 16 18
# enc_dim = conn_dim + poly_dim
# poly_dim: 5 7 9 11 13, conn_dim = 5
do
for poly_method in rrwp 
do

python run_qm9.py --cfg configs/qm9.ppgn.connpoly.yaml --enc_dim $enc_dim 

done
done

```



## Experiment environment setup

```bash
mamba create --name gnn222 python=3.11 numpy=1.26 pytorch=2.2.2  pytorch-cuda=12.1 pyg ogb torchmetrics yacs lightning sage rdkit=2024.03.5 -c conda-forge -c pytorch -c nvidia -c pyg 

mamba activate gnn222

pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.2+cu121.html
pip install swanlab fire loguru
```
