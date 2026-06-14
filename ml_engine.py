# core/ml_engine.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

def train_and_evaluate_classifier(df, target_column):
    """Cleans data, applies One-Hot Encoding, and dynamically evaluates any target classification."""
    # Clean data by dropping rows missing the target variable
    clean_df = df.dropna(subset=[target_column])
    
    # Extract features (X) and target (y)
    X = clean_df.drop(columns=[target_column]).copy()
    y = clean_df[target_column]
    
    # CHATGPT IMPROVEMENT 1: Use One-Hot Encoding instead of cat.codes
    # This turns 'Sex' into 'Sex_male' and 'Sex_female' safely with 0s and 1s
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    # Convert remaining non-numeric columns safely
    X = X.select_dtypes(include=['number'])
    
    if X.empty:
        raise ValueError("No usable features found for training.")
        
    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train our model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluation
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    
    # Extract unique, sorted class names to pass safely back to our UI table
    unique_labels = sorted(list(y_test.unique()))
    
    importances = pd.Series(model.feature_importances_, index=X.columns)
    
    return accuracy, importances, cm, unique_labels