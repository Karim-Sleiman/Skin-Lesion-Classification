# 🩺 Skin Lesion Classification — Conventional vs Deep Learning Approaches  

## 📋 Table of Contents  
1. [Overview](#overview)  
2. [Background](#background)  
3. [Methodology](#methodology)  
   - [Conventional Approach](#conventional-approach)  
   - [Deep Learning Approach](#deep-learning-approach)  
   - [Comparison](#comparison)  
4. [Results](#results)  
5. [Challenges](#challenges)  
6. [Future Work](#future-work)  
7. [Conclusion](#conclusion)  
8. [Contributors](#contributors)  

---

## 🌐 Overview  
This project presents a comprehensive analysis of **skin lesion classification** using both **conventional machine learning** and **deep learning** techniques for:  
- 🧩 **Binary classification**: Benign vs. Malignant (Melanoma)  
- 🎨 **Multiclass classification**: Melanoma, Basal Cell Carcinoma (BCC), and Squamous Cell Carcinoma (SCC)  

The objective is to evaluate and compare these approaches in terms of accuracy, robustness, and scalability for automated dermatological diagnosis.  

---

## 🧩 Background  
Skin cancer remains one of the most common cancers worldwide, with melanoma being the most aggressive type. Accurate lesion classification from dermoscopy images is vital for early detection and treatment.  

This project explores two main paradigms:  
1. **Feature-engineered conventional machine learning**, emphasizing handcrafted descriptors.  
2. **End-to-end deep learning ensembles**, leveraging convolutional neural networks for high-level feature extraction.  

---

## ⚙️ Methodology  

### 🧠 Conventional Approach  
The pipeline involved detailed **preprocessing**, **feature extraction**, and **machine learning classification**.  

#### 🧼 Preprocessing  
- Scaling and resizing of input images.  
- Black border and hair removal.  
- Segmentation of regions of interest using **Watershed**, **Otsu (Gray)**, and **Otsu (Blue)** methods.  

#### 🎯 Feature Extraction  
Extracted features captured multiple aspects of lesions:  
- **Shape & Boundary**: Solidity, axis ratio, fractal dimension, edge metrics.  
- **Color & Histogram**: RGB, HSV, LAB statistics and chromaticity histograms.  
- **Texture & Transform**: Haralick, LBP, HOG, Gabor, DWT, and Fourier descriptors.  
- **Statistical**: Entropy, kurtosis, variance, and higher-order combinations.  

#### 🧩 Machine Learning Pipeline  
1. **Feature Normalization & Upsampling**  
2. **Feature Selection** using PCA, RDE, or mRMR.  
3. **Model Optimization** through Grid Search.  
4. **Models Evaluated**: SVM, Random Forest, and XGBoost.  

### 🤖 Deep Learning Approach  
The deep learning model was built using **PyTorch** and employed an **ensemble** of architectures, combining:  
- **VGG variants**  
- **EfficientNet versions**  

The training loop implemented a custom **Engine** class for:  
- Training and validation with **Softmax** activation and **One-hot encoding**.  
- Evaluation via accuracy, F1-score, and confusion matrices.  
- Visualization of training and validation performance using **Seaborn** and **Matplotlib**.  

Separate engines were developed for **binary** and **multiclass** tasks.  

---

## ⚖️ Comparison  
| Method | Binary Accuracy | Multiclass Kappa | Notes |  
|--------|------------------|------------------|-------|  
| **Conventional ML** | 0.82 | 0.70 | Strong handcrafted features but limited scalability |  
| **Deep Learning Ensemble** | 0.92 | 0.80 | Better generalization and representation learning |  

---

## 📊 Results  
- The **deep learning ensemble** outperformed traditional ML models, particularly for multiclass classification.  
- **Conventional methods** offered interpretability and efficiency on small datasets.  
- **Deep models** achieved higher accuracy but required greater computational resources.  

---

## ⚠️ Challenges  
- Severe **class imbalance** in the multiclass dataset.  
- Limited **GPU availability** and **training time constraints**.  
- Large dataset sizes increasing preprocessing and augmentation time.  

---

## 🔮 Future Work  
- Apply **data augmentation** and **synthetic oversampling** to mitigate imbalance.  
- Incorporate **explainable AI** (XAI) techniques for interpretability.  
- Extend the ensemble with **transformer-based vision models**.  

---

## 🎓 Conclusion  
By integrating both **conventional feature-based pipelines** and **modern deep learning architectures**, this project highlights the strengths and trade-offs of each method in **skin lesion classification**.  
The findings support the continued hybrid exploration of both domains to achieve **accurate, reliable, and explainable medical AI solutions**.  

---

## 👥 Contributors  
- [Mohamad El Zein]  
- [Karim Sleiman]  
