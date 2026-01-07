# MvAE
## 1. Introduction
Multi-view Autoencoder of gene local network Energy for scRNA-seq data augmentation
we introduce a novel data augmentation framework—Multi-view Autoencoder of gene local network Energy (MvAE). This method integrates two complementary sources of information: raw gene expression profiles and gene “activity levels” derived from a local network energy model. By jointly learning from these two views, the model generates higher-quality representations that more faithfully reflect the true biological state of each cell.
<div align="center">
	<img width="70%" alt="未命名绘图 drawio" src="https://github.com/user-attachments/assets/d0c4c456-3ee7-40ec-aa61-30aec0669472" />
</div>

## 2. Installation
### 2.1 Requirements
- python>=3.8
- pandas>=1.5.0
- numpy>=1.23.0
- scikit-learn>=1.2.0  
- torch>=2.0.0  
- torchvision>=0.15.0  
### 2.2 Create the environment and install dependencies
```
conda create -n mvae_env python=3.8
```
```
conda activate mvae_env
```
### 2.3 Install PyTorch (choose the CUDA version according to the GPU; if there is no GPU, use the CPU version)
```
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```
### 2.4 Install other dependencies
```
pip install numpy pandas scikit-learn matplotlib pillow
