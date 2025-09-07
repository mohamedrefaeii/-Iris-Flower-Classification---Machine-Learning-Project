import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Create DataFrame for easier manipulation
df = pd.DataFrame(X, columns=feature_names)
df['species'] = y
df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print("Dataset Overview:")
print(f"Shape: {df.shape}")
print(f"Features: {feature_names}")
print(f"Target classes: {target_names}")
print("\nFirst 5 rows:")
print(df.head())

# Data Exploration
print("\n" + "="*50)
print("DATA EXPLORATION")
print("="*50)

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check for missing values
print(f"\nMissing values: {df.isnull().sum().sum()}")

# Class distribution
plt.figure(figsize=(8, 6))
sns.countplot(x='species_name', data=df)
plt.title('Class Distribution')
plt.xlabel('Species')
plt.ylabel('Count')
plt.savefig('class_distribution.png')
plt.show()

# Pairplot for feature relationships
sns.pairplot(df, hue='species_name', diag_kind='kde')
plt.savefig('pairplot.png')
plt.show()

# Correlation matrix
plt.figure(figsize=(8, 6))
correlation_matrix = df.drop('species_name', axis=1).corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation Matrix')
plt.savefig('correlation_matrix.png')
plt.show()

print("\n" + "="*50)
print("MODEL TRAINING AND EVALUATION")
print("="*50)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Support Vector Machine': SVC(kernel='rbf', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

# Train and evaluate models
results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")

    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Train on full training set
    model.fit(X_train_scaled, y_train)

    # Predictions
    y_pred = model.predict(X_test_scaled)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {accuracy:.4f}")

    # Classification report
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(f'confusion_matrix_{name.lower().replace(" ", "_")}.png')
    plt.show()

    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }

# Model comparison
print("\n" + "="*50)
print("MODEL COMPARISON")
print("="*50)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Test Accuracy': [results[model]['accuracy'] for model in results],
    'CV Mean Accuracy': [results[model]['cv_mean'] for model in results],
    'CV Std': [results[model]['cv_std'] for model in results]
})

print(comparison_df)

# Visualize model comparison
plt.figure(figsize=(10, 6))
x = np.arange(len(results))
width = 0.35

plt.bar(x - width/2, comparison_df['Test Accuracy'], width, label='Test Accuracy', alpha=0.8)
plt.bar(x + width/2, comparison_df['CV Mean Accuracy'], width, label='CV Mean Accuracy', alpha=0.8)

plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.title('Model Performance Comparison')
plt.xticks(x, comparison_df['Model'], rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig('model_comparison.png')
plt.show()

# Feature importance (for Random Forest)
rf_model = results['Random Forest']['model']
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(8, 6))
sns.barplot(x='importance', y='feature', data=feature_importance)
plt.title('Feature Importance (Random Forest)')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.savefig('feature_importance.png')
plt.show()

print("\nFeature Importance:")
print(feature_importance)

print("\n" + "="*50)
print("PROJECT SUMMARY")
print("="*50)
print("This project demonstrates key machine learning skills:")
print("1. Data loading and exploration")
print("2. Data preprocessing (scaling)")
print("3. Multiple algorithm implementation")
print("4. Model evaluation and comparison")
print("5. Visualization of results")
print("6. Cross-validation for robust assessment")
print("7. Feature importance analysis")

best_model = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Model']
print(f"\nBest performing model: {best_model} with {comparison_df['Test Accuracy'].max():.4f} accuracy")
