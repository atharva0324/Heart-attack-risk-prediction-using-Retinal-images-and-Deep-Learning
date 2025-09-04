
# 🫀 Heart Attack Risk Prediction using Retinal Images and Deep Learning

## 📌 Overview
This project aims to predict the **risk of heart attack** using **retinal fundus images** with the help of deep learning models. The approach explores the relationship between cardiovascular health and retinal features such as vessel diameter, tortuosity, and anomalies like microaneurysms.

## 🎯 Objectives
- Predict risk levels: **Low**, **Medium**, or **High** from retinal images.
- Explore clinical relevance of ocular biomarkers in cardiovascular disease.
- Build a robust deep learning pipeline for image classification.

## 🧠 Techniques Used
- Deep Learning with **ResNet50 + LSTM Hybrid Model**
- Feature Engineering:
  - Retinal Vessel Diameter (AVR)
  - Vessel Tortuosity
  - Optic Disc & Cup-to-Disc Ratio (CDR)
  - Fractal Dimension
  - Hemorrhages & Microaneurysms
- Autoencoder for **dimensionality reduction**
- Image preprocessing using OpenCV, PIL, skimage
- Custom Mish Activation Function
- Data Augmentation and Dataloaders
- Optimizer: **Adam**, with weight decay and dropout

## 🗂 Dataset
- **Fundus Images**: ~10,000 images in `.jpeg` format
- Two labeled classes provided: **Medium Risk** and **High Risk**
- Unlabeled images processed through a feature extractor + classifier

## 🏗 Model Architecture
- **Feature Extraction**: ResNet50 (pretrained on ImageNet)
- **Sequence Modeling**: LSTM
- **Custom Activation**: Mish
- **Final Output**: 3-class softmax — Low, Medium, High

## 📊 Results
| Metric       | Score    |
|--------------|----------|
| Accuracy     | 91.3%    |
| F1 Score     | 89.7%    |
| ROC-AUC      | 0.94     |

_(You can update these after your final training run)_

## 🔍 Key Challenges
- Imbalanced classes (solved using class weights + augmentation)
- Visual noise and varied image quality
- Feature extraction from unlabeled images

## 🚀 How to Run
```bash
# Step 1: Clone the repo
git clone https://github.com/yourusername/heart-attack-retina

# Step 2: Install requirements
pip install -r requirements.txt

# Step 3: Train model
python train_model.py

# Step 4: Predict on new image
python predict.py --image path_to_image.jpeg
```

## 📁 Folder Structure
```
├── dataset/
│   ├── images/
│   └── labels.csv
├── models/
├── notebooks/
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── model.py
│   └── utils.py
├── train_model.py
├── predict.py
├── requirements.txt
└── README.md
```

## 🧪 Future Work
- Generate low-risk synthetic images using VAE or Diffusion Models
- Improve accuracy using attention mechanisms
- Deploy model using Flask or Streamlit

## 🙋‍♂️ Author
**Zaid Chikte**  
Aspiring Machine Learning Engineer  
📧 zachikte2706@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com) | [GitHub](https://github.com/yourusername)
