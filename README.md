# Detecting Transaction Fraud with Random Forest

# Problem Statement:
In this project, I will use the real-world 'creditcard.csv' dataset to walk through a basic data science workflow for transaction fraud detection.

# Dataset Summary
This is an open-source dataset publicly available through platforms like Kaggle.com
All the features are PCA-Scaled except "Amount" and "Class" (the target variable- Fraud or Not-Fraud)


# Exploratory Data Analysis
Upon initial inspection of the dataset, I came across this fact that our target variable is highly imbalanced. That is to say that, 99.82% of data are Not-Fraud while 0.18% of the data are Fraud. This is a classic case of Fraud Datasets in real time.


![Average Pass Per Hour](images/1.png)

# Modelling Approach
To Handle this class imbalance, I have not used the RandomSampler Library which is readily available in python for undersampling, instead, I used manual threshold to downsample the majority class. The above results show different evaluation matrices based on the different thresholds of majority class which are [394, 394*10, 394*12, 394*14, 394*16, 394*18, 394*20, 394*40, 394*50, 394*60, 39400] in numbers. The best threshold number of majority class is 39400 as per the results above, whcih is 100 times the minority class(394 in our case),  and produces results as follows:
Precision: 0.759, Recall: 0.867, F1: 0.810, ROC-AUC: 0.933 ------------> (after undersampling)
Precision: 0.891, Recall: 0.755, F1: 0.817, ROC-AUC: 0.877 ------------> (imbalanced dataset, that is, before undersampling)
After undersampling, precision falls, which is expected, because, Undersampling removes many negative (class 0) examples -> the model learns a looser boundary and predicts positive more often -> FP increases, so Precision = TP/(TP+FP) goes down.
The trade-offs are also expected as recall jumps, in our case it is so. because by showing the model many more positives relative to negatives during training, it becomes more willing to predict “fraud,” so FN drops -> recall rises.
Further, my final model's ROC-AUC score jumped to 0.933 from 0.877, computed on the untouched test set, it means my final model’s ranking ability
improved (it’s better at giving higher scores to fraud than to non-fraud). Concretely, an AUC of 0.933 means that in ~93.3% of random fraud/non-fraud pairs, the fraud gets a higher score.


===============================================THANK YOU==================================================