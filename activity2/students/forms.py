from django import forms
from .models import PredictionHistory

class CarPricePredictionForm(forms.ModelForm):
    class Meta:
        model = PredictionHistory
        # We only want the user to fill out the inputs, NOT the predicted price
        fields = ['horsepower', 'engine_size', 'curb_weight']
        
        # Adding some basic styling and placeholders so your HTML looks clean
        widgets = {
            'horsepower': forms.NumberInput(attrs={
                'class': 'form-control', 
                'placeholder': 'e.g. 110',
                'required': True
            }),
            'engine_size': forms.NumberInput(attrs={
                'class': 'form-control', 
                'placeholder': 'e.g. 130',
                'required': True
            }),
            'curb_weight': forms.NumberInput(attrs={
                'class': 'form-control', 
                'placeholder': 'e.g. 2500',
                'required': True
            }),
        }
        
        # Optional: Custom labels for the HTML template
        labels = {
            'horsepower': 'Horsepower (HP)',
            'engine_size': 'Engine Size',
            'curb_weight': 'Curb Weight (lbs)'
        }