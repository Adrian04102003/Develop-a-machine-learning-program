import joblib
import pandas as pd
import os
import sys

# Define the file paths relative to the project structure
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'student_success_model.pkl')

# --- DEFINITIVE LIST OF ALL 36 FEATURES (Required by the trained model) ---
FULL_FEATURE_COLS = [
    'Marital Status', 'Application mode', 'Application order', 'Course', 
    'Daytime/evening attendance', 'Previous qualification', 'Previous qualification (grade)', 
    'Nacionality', "Mother's qualification", "Father's qualification", 
    "Mother's occupation", "Father's occupation", 'Admission grade', 'Displaced', 
    'Educational special needs', 'Debtor', 'Tuition fees up to date', 'Gender', 
    'Scholarship holder', 'Age at enrollment', 'International', 
    'Curricular units 1st sem (credited)', 'Curricular units 1st sem (enrolled)', 
    'Curricular units 1st sem (evaluations)', 'Curricular units 1st sem (approved)', 
    'Curricular units 1st sem (grade)', 'Curricular units 1st sem (without evaluations)', 
    'Curricular units 2nd sem (credited)', 'Curricular units 2nd sem (enrolled)', 
    'Curricular units 2nd sem (evaluations)', 'Curricular units 2nd sem (approved)', 
    'Curricular units 2nd sem (grade)', 'Curricular units 2nd sem (without evaluations)', 
    'Unemployment rate', 'Inflation rate', 'GDP'
]

# --- USER-FRIENDLY CODE MAPPINGS (Remain the same) ---
MARITAL_STATUS_MAP = {1: 'Single', 2: 'Married', 3: 'Widower', 4: 'Divorced', 5: 'Facto Union'}
COURSE_MAP = {1: 'IBM Related', 33: 'STEM Related (e.g., BSCS)', 171: 'HUMMS Related', 9003: 'Others'}
PREVIOUS_QUAL_MAP = {1: 'Secondary education (JHS)', 2: 'Higher education (SHS)', 10: 'Bachelor s degree'}
GENDER_MAP = {1: 'Male', 2: 'Female'} 

# --- UTILITY FUNCTIONS ---

def convert_gwa_to_admission_score(gwa):
    """Converts a GWA (1.0 highest, 5.0 lowest) to an estimated Admission Score (200 highest)."""
    normalized_gwa = (gwa - 1.0) / 4.0
    estimated_score = 200.0 - (normalized_gwa * 200.0)
    return max(0.0, min(200.0, estimated_score))

def convert_score_to_gwa(score):
    """Converts a 0-200 Admission Score back to a GWA (1.0 highest, 5.0 lowest)."""
    gwa = 1.0 + 4.0 * (200.0 - score) / 200.0
    return max(1.0, min(5.0, gwa))

def get_numerical_input(prompt, is_float=False):
    """Robustly prompts for and converts a single numerical input."""
    converter = float if is_float else int
    while True:
        try:
            value = input(prompt).strip()
            return converter(value)
        except ValueError:
            print("Invalid input. Please enter a valid number.")

def get_choice(prompt, mapping):
    """Asks user to select from a numbered list and returns the key (code)."""
    print(f"\n{prompt}:")
    options = {}
    i = 1
    for code, description in mapping.items():
        print(f"  [{i}] {description}")
        options[i] = code
        i += 1
    
    while True:
        try:
            choice = input("Enter the number corresponding to your choice: ").strip()
            choice = int(choice)
            if choice in options:
                return options[choice]
            else:
                print("Invalid choice. Please enter a valid number from the list.")
        except ValueError:
            print("Invalid input. Please enter a number.")

# --- MAIN INPUT FUNCTION ---

def get_user_input():
    """Gathers user data for prediction."""
    
    print("\n===============================================")
    print("STUDENT ACADEMIC OUTCOME PREDICTOR (CLI)")
    print("===============================================")
    
    # 1. Start with a dictionary of VARIED DEFAULTS for all 36 features
    final_inputs = {
        'Application order': 1, 'Daytime/evening attendance': 1, 
        'Previous qualification': 1, 'Nacionality': 1, 
        "Mother's qualification": 1, "Father's qualification": 1, 
        "Mother's occupation": 1, "Father's occupation": 1, 
        'Displaced': 0, 'Educational special needs': 0, 'Debtor': 0, 
        'Gender': 1, 'International': 0, 
        
        # Second Semester CURRICULAR UNITS: Varied Defaults
        'Curricular units 2nd sem (credited)': 0, 
        'Curricular units 2nd sem (enrolled)': 5, 
        'Curricular units 2nd sem (evaluations)': 7, 
        'Curricular units 2nd sem (approved)': 3, 
        'Curricular units 2nd sem (grade)': 105.0, 
        'Curricular units 2nd sem (without evaluations)': 0, 
        
        # First Semester CURRICULAR UNITS: Varied Defaults
        'Curricular units 1st sem (credited)': 0, 
        'Curricular units 1st sem (enrolled)': 6, 
        'Curricular units 1st sem (evaluations)': 8, 
        'Curricular units 1st sem (without evaluations)': 0,
        
        # ECONOMIC FACTORS: Varied Common Values
        'Unemployment rate': 10.5, 'Inflation rate': 2.2, 'GDP': 0.8,
        
        # Core inputs to be overwritten (neutral placeholders)
        'Admission grade': 100.0, 'Previous qualification (grade)': 100.0,
        'Age at enrollment': 20, 'Curricular units 1st sem (approved)': 12,
        'Curricular units 1st sem (grade)': 120.0, 'Tuition fees up to date': 1,
        'Scholarship holder': 0, 'Course': 1, 'Marital Status': 1
    }
    
    # 2. Get User Inputs (Overwriting Defaults)
    
    # --- ACADEMIC & FINANCIAL FOCUS ---
    print("\n--- Academic and Financial Status ---")
    
    final_inputs['Curricular units 1st sem (approved)'] = get_numerical_input("1. Number of Approved Curricular Units (1st semester, e.g., 18): ")
    
    tuition_input = input("2. Are all Tuition Fees UP-TO-DATE? (Yes/No): ").strip().lower()
    final_inputs['Tuition fees up to date'] = 1 if tuition_input == 'yes' else 0
    
    scholarship_input = input("3. Are you currently a Scholarship Holder? (Yes/No): ").strip().lower()
    final_inputs['Scholarship holder'] = 1 if scholarship_input == 'yes' else 0
    
    # --- BACKGROUND AND GENERAL CONTEXT ---
    print("\n--- Background and Context ---")
    
    # GWA INPUT BLOCK
    while True:
        try:
            gwa = float(input("4. What is your General Weighted Average (GWA) Last Grading/Year (1.0 [Highest] to 5.0 [Lowest]): ").strip())
            if 1.0 <= gwa <= 5.0:
                break
            else:
                print("GWA must be between 1.0 and 5.0.")
        except ValueError:
            print("Invalid input. Please enter a decimal number for GWA.")
    
    # PERFORM THE CONVERSION and OVERWRITE the default grade features
    admission_score = convert_gwa_to_admission_score(gwa)
    
    final_inputs['Admission grade'] = admission_score
    final_inputs['Previous qualification (grade)'] = admission_score * 0.75 # Proxy
    
    # Mapped Inputs
    final_inputs['Marital Status'] = get_choice("5. What is your Marital Status", MARITAL_STATUS_MAP)
    final_inputs['Previous qualification'] = get_choice("6. What is your Previous Academic Qualification", PREVIOUS_QUAL_MAP)
    final_inputs['Course'] = get_choice("7. What is your Primary Course", COURSE_MAP)
    
    # Use robust numerical input function
    final_inputs['Age at enrollment'] = get_numerical_input("\n8. Age (in years) at the time of enrollment (e.g., 20): ")
    final_inputs['Gender'] = get_choice("9. What is your Gender", GENDER_MAP)
    
    # Inferred/calculated 1st sem grade
    final_inputs['Curricular units 1st sem (grade)'] = final_inputs['Curricular units 1st sem (approved)'] * 0.8
    
    # 3. Create the DataFrame using the FULL_FEATURE_COLS list
    user_df = pd.DataFrame([final_inputs], columns=FULL_FEATURE_COLS)
    
    return user_df, user_df.iloc[0]

# --- (Advice and Main functions follow) ---

def provide_advice(features, prediction):
    """
    Provides personalized advice based on prediction (Outcome) and infers GWA
    based on the predicted success level.
    """
    approved_units = features['Curricular units 1st sem (approved)']
    
    # Define typical Admission Scores for each outcome (used for GWA inference)
    SCORE_MAPPING = {
        'Graduate': 150.0,
        'Enrolled': 120.0,
        'Dropout': 80.0
    }
    
    inferred_score = SCORE_MAPPING.get(prediction, 100.0)
    inferred_gwa = convert_score_to_gwa(inferred_score)
    
    print("\n--- Personalized Guidance ---")
    
    if prediction == 'Dropout':
        print("PREDICTION: HIGH RISK OF DROPOUT.")
        print(f"Based on your profile, the Inferred GWA/Grade for this outcome is approximately {inferred_gwa:.2f} (Low).")
        print("\nSTRATEGIES FOR IMMEDIATE ACTION:")
        
        if approved_units < 10:
            print(f"Academic Focus: Your low approved units ({approved_units}) are a key risk. Seek academic advising and tutoring immediately.")
        if features['Tuition fees up to date'] == 0:
            print("Financial Stability: Resolve any outstanding tuition. Financial issues severely increase dropout risk.")
        
    elif prediction == 'Enrolled':
        print("PREDICTION: CURRENTLY ENROLLED (Moderate Risk).")
        print(f"Based on your profile, the Inferred GWA/Grade for this outcome is approximately {inferred_gwa:.2f} (Medium).")
        print("\nSTRATEGIES FOR IMPROVEMENT:")
        
        print("Academic Opportunity: Focus on raising your current grades. Proactively use professor office hours.")
        print("Professional Opportunity: Start researching internships now to leverage your enrollment status.")
        
    elif prediction == 'Graduate':
        print("PREDICTION: HIGH LIKELIHOOD TO GRADUATE.")
        print(f"Based on your profile, the Inferred GWA/Grade for this outcome is approximately {inferred_gwa:.2f} (High).")
        print("\nSTRATEGIES FOR MAXIMIZING SUCCESS:")
        
        print("Academic Leadership: Seek out research assistant roles or apply for scholarships/grants.")
        print("Networking: Focus on high-value networking with industry leaders and faculty.")


def main():
    """Main function to run the CLI."""
    try:
        print(f"Loading model from {MODEL_PATH}...")
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"\nERROR: Model file '{MODEL_PATH}' not found. Please run 'python src/train_model.py' first.")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR loading model: {e}")
        sys.exit(1)

    try:
        user_df, user_features_series = get_user_input()
        
        final_prediction = model.predict(user_df)[0]
        
        # Display the high-quality categorical prediction
        print("\n===============================================")
        print(f"STUDENT ACADEMIC OUTCOME PREDICTION: {final_prediction.upper()}")
        print("===============================================")
        
        provide_advice(user_features_series, final_prediction)
        
    except Exception as e:
        print(f"\nAn unexpected error occurred during prediction: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()