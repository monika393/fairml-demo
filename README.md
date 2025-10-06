# FairML Demo: Comprehensive Fairness in Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![Fairlearn](https://img.shields.io/badge/Fairlearn-0.12.0-green.svg)](https://fairlearn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comprehensive demonstration of fairness techniques in machine learning using the **Fairlearn** library. This project explores both in-model and post-inference fairness approaches, providing practical implementations and detailed comparisons of bias mitigation strategies.

## Table of Contents

- [Overview](#overview)
- [FairML Library & Key Features](#fairml-library--key-features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Fairness Techniques Explained](#fairness-techniques-explained)
- [Results & Visualizations](#results--visualizations)
- [Key Findings](#key-findings)
- [Contributing](#contributing)
- [License](#license)

## Overview

This project demonstrates comprehensive fairness techniques in machine learning using Microsoft's **Fairlearn** library. We explore bias mitigation through multiple approaches:

1. **In-Model Fairness**: Techniques applied during model training
2. **Post-Inference Fairness**: Techniques applied after model training
3. **Pre-processing**: Data-level interventions before training

The demo uses the Adult Census Income dataset to showcase how different fairness interventions affect model performance and bias metrics.

## FairML Library & Key Features

### What is Fairlearn?

**Fairlearn** is an open-source Python library developed by Microsoft that provides tools for assessing and mitigating unfairness in machine learning systems. It's designed to help practitioners build more equitable AI systems by providing:

### Core Features

#### 1. **Fairness Metrics**
- **Demographic Parity Difference (DPD)**: Measures difference in positive prediction rates between groups
- **Equalized Odds Difference (EOD)**: Ensures equal true positive and false positive rates across groups
- **Selection Rate**: Proportion of positive predictions for each group
- **Custom Metrics**: Framework for defining domain-specific fairness measures

#### 2. **Pre-processing Techniques**
- **Reweighing**: Adjusts sample weights to balance group representation
- **Disparate Impact Remover**: Removes bias from features while preserving utility
- **Fair Representation Learning**: Learns unbiased representations

#### 3. **In-processing (Reduction) Methods**
- **Exponentiated Gradient**: Optimizes fairness constraints during training
- **Grid Search**: Exhaustive search over fairness-accuracy trade-offs
- **Demographic Parity**: Enforces equal positive prediction rates
- **Equalized Odds**: Ensures equal error rates across groups

#### 4. **Post-processing Techniques**
- **Threshold Optimizer**: Adjusts decision thresholds per group
- **Calibrated Equalized Odds**: Post-hoc calibration for fairness
- **Reject Option Classification**: Allows abstention for uncertain cases

#### 5. **Assessment Tools**
- **MetricFrame**: Comprehensive evaluation across groups
- **Fairness Dashboard**: Interactive visualization of fairness metrics
- **Sensitive Features Analysis**: Detailed breakdown by protected attributes

### Key Advantages

- **Comprehensive Coverage**: Supports all major fairness intervention points
- **Production Ready**: Designed for real-world deployment scenarios
- **Flexible Integration**: Works with scikit-learn and other ML frameworks
- **Research Backed**: Implements state-of-the-art fairness algorithms
- **Community Driven**: Active development and extensive documentation

## Project Structure

```
fairml-demo/
├── README.md                    # This file
├── fairml-demo.ipynb           # Main comprehensive demo notebook
├── fairl-ml-demo.ipynb         # Alternative implementation
├── fairml_comparison.png       # Results visualization
└── requirements.txt            # Dependencies (to be created)
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Setup

```bash
# Clone the repository
git clone <repository-url>
cd fairml-demo

# Install dependencies
pip install fairlearn scikit-learn pandas numpy matplotlib seaborn

# Or install from requirements.txt (when available)
pip install -r requirements.txt
```

### Dependencies

The project requires the following Python packages:

- **fairlearn** (0.12.0+): Microsoft's fairness toolkit
- **scikit-learn** (1.0+): Machine learning algorithms
- **pandas** (1.3+): Data manipulation and analysis
- **numpy** (1.21+): Numerical computing
- **matplotlib** (3.5+): Plotting and visualization
- **seaborn** (0.11+): Statistical data visualization

## Usage

### Running the Demo

1. **Start Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

2. **Open the main notebook**:
   - `fairml-demo.ipynb` - Comprehensive demonstration
   - `fairl-ml-demo.ipynb` - Alternative implementation

3. **Execute cells sequentially** to follow the complete workflow

### Basic Usage Example

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.postprocessing import ThresholdOptimizer

# Load and prepare data
# ... data loading code ...

# Train baseline model
baseline_model = LogisticRegression()
baseline_model.fit(X_train, y_train)

# Apply fairness constraints
fair_model = ExponentiatedGradient(
    LogisticRegression(),
    constraints=DemographicParity()
)
fair_model.fit(X_train, y_train, sensitive_features=A_train)

# Evaluate fairness
dpd = demographic_parity_difference(y_test, y_pred, sensitive_features=A_test)
eod = equalized_odds_difference(y_test, y_pred, sensitive_features=A_test)
```

## Fairness Techniques Explained

### 1. **Demographic Parity**
- **Goal**: Equal positive prediction rates across groups
- **Formula**: P(Ŷ=1|A=0) = P(Ŷ=1|A=1)
- **Use Case**: When equal opportunity for positive outcomes is important
- **Trade-off**: May reduce overall accuracy

### 2. **Equalized Odds**
- **Goal**: Equal true positive and false positive rates
- **Formula**: TPR_A=0 = TPR_A=1 AND FPR_A=0 = FPR_A=1
- **Use Case**: When equal treatment of qualified individuals is crucial
- **Trade-off**: More restrictive than demographic parity

### 3. **In-Model vs Post-Inference**

#### In-Model Fairness
- **Advantages**: 
  - Integrated during training
  - Theoretical guarantees
  - Better accuracy-fairness balance
- **Limitations**: 
  - Requires retraining for changes
  - Computationally expensive
  - Need training pipeline access

#### Post-Inference Fairness
- **Advantages**: 
  - Works with any pre-trained model
  - No retraining required
  - Dynamic adjustment possible
- **Limitations**: 
  - May achieve worse trade-offs
  - Requires group-specific thresholds
  - Need sensitive attributes at inference

## Results & Visualizations

The project includes comprehensive comparisons showing:

### Performance Metrics
- **Accuracy**: Overall model performance
- **Demographic Parity Difference**: Fairness across groups
- **Equalized Odds Difference**: Equal treatment metrics

### Sample Results Table

| Model | Accuracy | DPD | EOD |
|-------|----------|-----|-----|
| Baseline | 0.818 | 0.076 | 0.013 |
| Pre-processing (Reweighing) | 0.819 | 0.068 | 0.013 |
| In-processing (EO) | 0.808 | 0.057 | 0.018 |
| Post-processing (DP) | 0.805 | **0.008** | 0.186 |
| Post-processing (EO) | 0.815 | 0.054 | 0.041 |

### Key Visualizations
- Fairness-accuracy trade-off plots
- Group-wise performance comparisons
- Bias mitigation effectiveness charts
- Comprehensive comparison dashboard

## Key Findings

### 1. **Pre-processing Benefits**
- Minimal accuracy impact
- Easy to implement
- Good starting point for fairness interventions

### 2. **In-processing Trade-offs**
- Moderate fairness improvements
- Small accuracy sacrifices
- Useful for balanced error rate requirements

### 3. **Post-processing Flexibility**
- Can achieve specific fairness goals
- Works with existing models
- Illustrates fairness definition trade-offs

### 4. **Fairness Definition Conflicts**
- Optimizing for one fairness metric may worsen others
- Context-dependent choice of fairness criteria
- Need for domain expertise in fairness selection

## Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest

# Format code
black .
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Microsoft Fairlearn Team** for the excellent fairness toolkit
- **UCI Machine Learning Repository** for the Adult Census dataset
- **Fairness in ML Research Community** for theoretical foundations

## Support

For questions and support:
- Open an issue on GitHub
- Check the [Fairlearn documentation](https://fairlearn.org/)
- Join the [Fairlearn community](https://fairlearn.org/about/community.html)

---

**Note**: This project is for educational and demonstration purposes. When implementing fairness techniques in production systems, consider domain-specific requirements, regulatory constraints, and stakeholder input.
