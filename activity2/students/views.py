from django.shortcuts import render
from .models import PredictionHistory
from .forms import CarPricePredictionForm
import joblib
import pandas as pd
import os

# ------------------------------------------------------------------
# 1. SETUP PATHS & LOAD ML FILES
# ------------------------------------------------------------------
# Go up one level from 'predictor' to the root directory, then into 'ml'
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(BASE_DIR, 'ml')

try:
    # Load Model, Scaler, and Top 15 Feature List
    model = joblib.load(os.path.join(ML_DIR, 'carprice_gb_model.pkl'))
    scaler = joblib.load(os.path.join(ML_DIR, 'carprice_scaler.pkl'))
    top_15_features = joblib.load(os.path.join(ML_DIR, 'carprice_features.pkl'))
    
    # Scikit-Learn scalers save the exact columns they were trained on.
    # We extract this list so we can reconstruct the dataframe properly.
    full_features = scaler.feature_names_in_
except Exception as e:
    print(f"Warning: Could not load ML files. Make sure they are in the 'ml' folder. Error: {e}")
    model, scaler, top_15_features, full_features = None, None, None, None


# ------------------------------------------------------------------
# 2. MAIN VIEW LOGIC
# ------------------------------------------------------------------
def predict_car_price(request):
    context = {}
    
    # Initialize the form with POST data if submitted, otherwise an empty form
    form = CarPricePredictionForm(request.POST or None)
    
    if request.method == 'POST' and form.is_valid():
        # A. Grab data safely from the validated HTML Form
        hp = form.cleaned_data['horsepower']
        engine = form.cleaned_data['engine_size']
        weight = form.cleaned_data['curb_weight']
        
        if model and scaler:
            # B. Reconstruct a dataframe with ALL the columns the scaler expects
            # We initialize everything to 0 as a baseline
            input_df = pd.DataFrame(columns=full_features)
            input_df.loc[0] = 0  
            
            # C. Inject our form inputs into the correct columns
            # Note: The dataframe column names must match the original CSV names
            if 'horsepower' in input_df.columns: input_df['horsepower'] = hp
            if 'engine-size' in input_df.columns: input_df['engine-size'] = engine
            if 'curb-weight' in input_df.columns: input_df['curb-weight'] = weight
            
            # D. Transform (Scale) the input data to MinMax proportions (0 to 1)
            scaled_array = scaler.transform(input_df)
            scaled_df = pd.DataFrame(scaled_array, columns=full_features)
            
            # E. Filter the dataframe to ONLY include the Top 15 features the model was trained on
            final_input = scaled_df[top_15_features]
            
            # F. Make the Prediction
            prediction = model.predict(final_input)[0]
            context['prediction'] = round(prediction, 2)
            
            # G. Save to Database History
            PredictionHistory.objects.create(
                horsepower=hp, 
                engine_size=engine, 
                curb_weight=weight, 
                predicted_price=context['prediction']
            )
        else:
            context['error'] = "Machine learning models are not loaded correctly."
            
    # Send the form to the HTML template so {{ form.as_p }} can render it
    context['form'] = form
            
    # H. Fetch the most recent 10 predictions for the table
    context['history'] = PredictionHistory.objects.all().order_by('-created_at')[:10]
    
    return render(request, 'index.html', context)