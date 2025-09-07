# Iris Flower Classification - Machine Learning Project

This project demonstrates a comprehensive machine learning workflow for classifying iris flowers using the classic Iris dataset. It showcases various skills in data science and machine learning, including data exploration, preprocessing, model training, evaluation, and visualization.

## 🚀 Skills Demonstrated

- **Data Exploration & Visualization**: Statistical analysis, correlation matrices, pair plots
- **Data Preprocessing**: Feature scaling, train-test splitting
- **Machine Learning Algorithms**: KNN, SVM, Random Forest
- **Model Evaluation**: Cross-validation, accuracy metrics, confusion matrices
- **Model Comparison**: Performance analysis across different algorithms
- **Feature Importance**: Understanding which features contribute most to predictions
- **Python Programming**: Clean, well-documented code with best practices

## 📊 Dataset

The Iris dataset contains 150 samples of iris flowers with 4 features:
- Sepal length
- Sepal width
- Petal length
- Petal width

Target classes: Setosa, Versicolor, Virginica

## 🛠️ Technologies Used

- **Python 3.8+**
- **pandas** - Data manipulation and analysis
- **scikit-learn** - Machine learning algorithms and evaluation
- **matplotlib** - Data visualization
- **seaborn** - Statistical data visualization
- **numpy** - Numerical computing
- **Jupyter Notebook** - Interactive development environment

## 📁 Project Structure

```
├── requirements.txt          # Python dependencies
├── iris_classification.py    # Main Python script
├── iris_notebook.ipynb       # Interactive Jupyter notebook
├── README.md                 # Project documentation
├── class_distribution.png    # Class distribution plot
├── pairplot.png             # Feature pair plot
├── correlation_matrix.png   # Feature correlation heatmap
├── confusion_matrix_*.png   # Confusion matrices for each model
├── model_comparison.png     # Model performance comparison
└── feature_importance.png   # Feature importance plot
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone or download this repository
2. Navigate to the project directory
3. Install required packages:

```bash
pip install -r requirements.txt
```

### Running the Project

#### Option 1: Run the Python Script

```bash
python iris_classification.py
```

This will execute the complete ML workflow and display results in the console, including plots.

#### Option 2: Interactive Jupyter Notebook

```bash
jupyter notebook iris_notebook.ipynb
```

Open the notebook in your browser and run cells interactively to explore the data and models step-by-step.

## 📈 Results

The project trains and compares three different machine learning models:

1. **K-Nearest Neighbors (KNN)**
2. **Support Vector Machine (SVM)**
3. **Random Forest**

Each model is evaluated using:
- Cross-validation scores
- Test accuracy
- Classification reports
- Confusion matrices

## 🎯 Key Findings

- All models achieve high accuracy (>95%) on the Iris dataset
- Random Forest typically performs best due to its ensemble nature
- Feature importance analysis shows petal measurements are more discriminative than sepal measurements
- Cross-validation ensures robust model evaluation

## 📚 Learning Outcomes

This project serves as a portfolio piece demonstrating:

- End-to-end ML pipeline implementation
- Best practices in data science workflows
- Model selection and evaluation techniques
- Effective data visualization
- Clean, maintainable code structure
- Documentation and reproducibility

## 🔧 Customization

You can easily modify the project to:

- Try different ML algorithms
- Experiment with hyperparameter tuning
- Apply the workflow to other datasets
- Add more advanced preprocessing techniques
- Implement model deployment

## 📄 License

This project is open-source and available under the MIT License.

## 👤 Author

[Your Name] - Machine Learning Enthusiast

Feel free to reach out for questions or collaboration opportunities!
