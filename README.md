# Wildfire Burn Severity Prediction and Risk-Aware Decision Support Using Machine Learning

**Authors:** Shreeya Vanka and Neeraja Maulin Joshi

## Overview

Wildfires affect vegetation, habitats, watersheds, and nearby communities. Assessing burn severity helps identify areas that may require post-fire assessment or restoration.

This project develops a machine learning framework to classify wildfire burn severity into four levels using paired pre-fire and post-fire satellite imagery from the **Monitoring Trends in Burn Severity (MTBS)** program.

We investigate traditional machine learning models and a convolutional neural network (CNN). We also use Monte Carlo (MC) Dropout to estimate predictive uncertainty and explore whether uncertain predictions are more likely to be incorrect.

## Objectives

- Predict four wildfire burn-severity classes from satellite imagery.
- Compare Logistic Regression, Support Vector Machine (SVM), Random Forest, and CNN models.
- Evaluate model performance using classification metrics.
- Apply MC Dropout to estimate uncertainty in CNN predictions.
- Investigate the relationship between predictive uncertainty and classification errors.

## Dataset

The project uses data from the **Monitoring Trends in Burn Severity (MTBS)** program.

- **Source:** [Monitoring Trends in Burn Severity](https://www.mtbs.gov/)
- **Input:** Paired pre-fire and post-fire satellite imagery.
- **Prediction task:** Four-class burn-severity classification.
- **Input representation:** 12-channel image patches of size 16 × 16.

The processed dataset contains:

| Dataset | Number of samples |
|---|---:|
| Training | 8,000 |
| Testing | 2,000 |
| Total | 10,000 |

The four classes are represented by labels 1–4, with 2,000 training and 500 testing samples per class.

**Note:** The raw and processed datasets are not included in this repository. They must be obtained and prepared separately.

## Project Structure

```text
wildfire-burn-severity/
│
├── notebooks/
│   ├── 01_dataset_validation.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_extraction.ipynb
│   ├── 04_classical_models.ipynb
│   ├── 05_cnn.ipynb
│   └── 06_mc_dropout.ipynb
│
├── results/
│   └── cnn_mc_dropout/
│       └── mc_dropout_metrics.csv
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
│
└── README.md
```

The `data/` directory and trained model checkpoint are excluded from normal Git tracking.

## Methodology

### 1. Dataset Validation

The initial notebook examines the dataset and checks its structure and suitability for further processing.

### 2. Preprocessing

Satellite image patches are prepared for model training. The processed inputs have 12 channels and spatial dimensions of 16 × 16 pixels. Channel-wise normalization is applied using training-set statistics.

### 3. Feature Extraction

Statistical features are extracted from the image patches to support traditional machine learning models. The feature extraction pipeline produces 24 features per sample.

### 4. Classical Machine Learning Models

Three traditional classification algorithms are evaluated:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest

Hyperparameter selection uses GridSearchCV with macro-F1 scoring and five-fold GroupKFold cross-validation grouped by fire ID.

### 5. Convolutional Neural Network

A CNN is developed to learn spatial and spectral patterns directly from the image patches.

The architecture includes:
- Convolutional layers with 32, 64, and 128 filters.
- Batch normalization and ReLU activation.
- Max pooling.
- Adaptive average pooling.
- Dropout regularization.
- A final four-class output layer.

The model is trained using the Adam optimizer and cross-entropy loss. A validation split is used to select the best checkpoint.

### 6. Monte Carlo Dropout

MC Dropout is applied to the trained CNN to estimate predictive uncertainty.

Dropout remains active during repeated inference passes, while batch normalization layers remain in evaluation mode. The resulting predictions are used to calculate:

- Mean predictive probabilities.
- Predictive entropy.
- Expected entropy.
- Mutual information.
- Prediction variance.

We also compare uncertainty levels between correct and incorrect predictions.

## Experimental Results

### Model Performance

The following table summarizes the test-set results obtained so far.

| Model | Test Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic Regression | 59.65% | 59.74% |
| Random Forest | 55.10% | 55.19% |
| SVM | 59.75% | 59.93% |
| CNN | 64.50% | 64.89% |
| CNN + MC Dropout | 64.70% | 65.09% |

The CNN achieved higher test accuracy and macro-F1 than the classical models in these experiments.

MC Dropout produced a small improvement in the reported metrics. Its primary contribution, however, is estimating prediction uncertainty rather than substantially increasing classification accuracy.

### Uncertainty Analysis

MC Dropout was evaluated using 30 stochastic forward passes per test sample.

| Uncertainty Measure | Result |
|---|---:|
| Average predictive entropy | 0.7447 |
| Expected entropy | 0.7335 |
| Mutual information | 0.0112 |
| Average prediction variance | 0.0015 |

The average predictive entropy was higher for incorrect predictions than for correct predictions:

| Prediction Group | Average Predictive Entropy |
|---|---:|
| Correct predictions | 0.6651 |
| Incorrect predictions | 0.8907 |

This suggests that predictive entropy may provide a useful warning signal for potentially unreliable predictions. The relationship is an observed association, not proof that uncertainty can identify every incorrect prediction.

## Evaluation Considerations and Limitations

The original project objective includes evaluating generalization to wildfire events excluded from training.

The completed CNN experiment currently uses a stratified patch-level validation split. The existing test results should therefore not be interpreted as proof of generalization to entirely unseen fires.

Additional fire-level evaluation would be needed to establish how well the models perform on wildfire events not represented during training.

Other considerations include:

- MTBS severity maps are interpreted reference labels rather than perfect ground truth.
- Satellite spectral patterns can vary with vegetation, terrain, season, and image-acquisition conditions.
- The current experiments use a fixed four-class dataset and should be interpreted within that scope.
- Predictive uncertainty is informative but does not guarantee prediction correctness.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Jupyter Notebooks
- Matplotlib / Seaborn

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/Shreeyaa00/wildfire-burn-severity.git
   cd wildfire-burn-severity
   ```

2. Install the required Python packages used by the notebooks.

3. Obtain the project dataset from the MTBS source and prepare the expected raw and processed data directories.

4. Run the notebooks in numerical order, beginning with dataset validation and preprocessing.

5. Run the CNN and MC Dropout notebooks after the processed data and CNN checkpoint are available.

**Note:** The trained CNN checkpoint is not included in the standard repository files. Run the CNN notebook to generate it before running the MC Dropout experiment.

## Contributors

- Shreeya Vanka
- Neeraja Maulin Joshi

## Acknowledgment

We acknowledge the Monitoring Trends in Burn Severity (MTBS) program as the source of the wildfire burn-severity data used in this project.

