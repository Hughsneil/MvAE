# MvAE
1. Introduction
Multi-view Autoencoder of gene local network Energy for scRNA-seq data augmentation
we introduce a novel data augmentation framework—Multi-view Autoencoder of gene local network Energy (MvAE). This method integrates two complementary sources of information: raw gene expression profiles and gene “activity levels” derived from a local network energy model. By jointly learning from these two views, the model generates higher-quality representations that more faithfully reflect the true biological state of each cell.


<img width="3107" height="2152" alt="未命名绘图 drawio" src="https://github.com/user-attachments/assets/d0c4c456-3ee7-40ec-aa61-30aec0669472" />
2. Installation
2.1 Dependencies
Most dependencies can be installed through CRAN. Some may need to be installed manually through BioConductor (https://bioconductor.org/).

Install BiocManager and Bioconductor dependency packages

install.packages("BiocManager")
install.packages("devtools")
BiocManager::install(c('mclust', 'philentropy', 'plot3D', 'reticulate', 'plyr', 'dplyr', 'ggplot2',"limma","statmod"))
2.2 Install
Install the package from GitHub.

library("devtools")
devtools::install_github("lhshuang/CellEnergy")
Load the package

library("CellEnergy")
