import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import joblib 
import os

# Define the file paths relative to the project structure
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'student_success_model.pkl')
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'student_data.csv')

def train_and_visualize():
    """Loads data, cleans columns, trains the model, saves it, and displays the Confusion Matrix."""
    
    print("--- 1. Starting Data Loading and Preprocessing ---")
    
    try:
        df = pd.read_csv(DATA_PATH, sep=',') 
        print(f"Successfully loaded data from {DATA_PATH}. Shape: {df.shape}")
    except FileNotFoundError:
        print(f"ERROR: Data file not found at {DATA_PATH}. Please ensure it is in the 'data/' folder.")
        return
    except Exception as e:
        print(f"An error occurred during data loading: {e}")
        return

    # 1A. Robust Column Name Cleaning (Removes whitespace from names)
    df.columns = df.columns.str.strip()
    
    # Define Target and Features
    TARGET_COLUMN_NAME = 'target' 
    
    # 1B. Define Features based on the dataset structure
    numerical_features = [
        'Age at enrollment', 
        'Admission grade',
        'Curricular units 1st sem (approved)',
        'Curricular units 1st sem (grade)',
        'Unemployment rate',
        'Inflation rate',
        'GDP'
    ]
    
    categorical_features = [
        'Marital Status', 
        'Application mode',
        'Course',
        'Daytime/evening attendance',
        'Previous qualification',
        'Nacionality',
        "Mother's qualification",
        "Father's qualification",
        'Debtor',
        'Tuition fees up to date', 
        'Gender',
        'Scholarship holder',
        'International'
    ]

    # --- 2. DEFINE FEATURES AND TARGET ---
    X = df.drop(TARGET_COLUMN_NAME, axis=1)
    y = df[TARGET_COLUMN_NAME]

    # --- 3. PREPROCESSING PIPELINE ---
    present_numerical = [f for f in numerical_features if f in X.columns]
    present_categorical = [f for f in categorical_features if f in X.columns]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), present_numerical),
            ('cat', OneHotEncoder(handle_unknown='ignore'), present_categorical)
        ],
        remainder='passthrough'
    )

    # --- 4. MODEL TRAINING PIPELINE ---
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    # --- 5. SPLIT DATA AND TRAIN MODEL ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("--- 2. Training Random Forest Model ---")
    model_pipeline.fit(X_train, y_train)

    # Generate predictions and report
    y_pred = model_pipeline.predict(X_test)
    print("\n--- 3. Model Performance Report ---")
    print(classification_report(y_test, y_pred))

    # Save the model
    joblib.dump(model_pipeline, MODEL_PATH)
    print(f"\nModel successfully saved to {MODEL_PATH}")

    # Visualization: Confusion Matrix (Updated with new color and description positioning)
    print("\n--- 4. Generating Visualization (Confusion Matrix) ---")
    
    try:
        cm = confusion_matrix(y_test, y_pred, labels=model_pipeline.classes_)
        
        # Define class labels for explanation
        class_labels = {0: "Did Not Succeed", 1: "Succeeded"}
        display_labels = [class_labels.get(c, c) for c in model_pipeline.classes_]

        # Increase figure height to make space for the explanation
        fig, ax = plt.subplots(figsize=(9, 9)) # Increased height from 7 to 9
        
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
        disp.plot(cmap=plt.cm.viridis, xticks_rotation=45, ax=ax, values_format='d')
        
        plt.title('Confusion Matrix for Student Outcome Prediction', fontsize=16) # Slightly larger title
        plt.xlabel('Predicted Outcome', fontsize=14)
        plt.ylabel('Actual Outcome', fontsize=14)
        plt.grid(False) # Turn off grid for clarity in matrix plot
        
        # New method to add the text explanation using ax.text or ax.annotate
        explanation_text = (
            "**Matrix Explanation:**\n"
            "• **Top-Left (True Negative):** Correctly predicted as 'Did Not Succeed'.\n"
            "• **Bottom-Right (True Positive):** Correctly predicted as 'Succeeded'.\n"
            "• **Top-Right (False Positive):** Predicted 'Succeeded' but actually 'Did Not Succeed' (Type I Error).\n"
            "• **Bottom-Left (False Negative):** Predicted 'Did Not Succeed' but actually 'Succeeded' (Type II Error).\n\n"
            "The diagonal (Top-Left to Bottom-Right) shows **Correct** predictions."
        )
        
        # Position the text below the main plot within the figure, using axes coordinates for robustness
        # `transform=ax.transAxes` means coordinates are relative to the axes (0,0 is bottom-left, 1,1 is top-right)
        # `bbox` adds a background for better readability
        ax.text(0.5, -0.3, explanation_text, transform=ax.transAxes,
                fontsize=11, verticalalignment='top', horizontalalignment='center',
                bbox=dict(boxstyle='round,pad=0.5', fc='lightgoldenrodyellow', ec='gray', lw=0.5, alpha=0.7),
                wrap=True)

        plt.tight_layout(rect=[0, 0.2, 1, 1]) # Adjust rect to ensure text and plot fit without overlapping
                                           # Increased bottom margin (0.2 instead of 0.1)
        plt.show()
        
    except Exception as e:
        print(f"Could not display plot (likely due to environment constraints): {e}")

if __name__ == '__main__':
    train_and_visualize()