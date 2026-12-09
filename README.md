# Medical Appointment No-Show Prediction

## Project Overview
This project uses machine learning to predict whether a patient will miss a scheduled medical appointment.

## Objectives
- Analyse medical appointment data.
- Identify factors associated with missed appointments.
- Build a machine learning classification model.
- Evaluate model performance using accuracy and a confusion matrix.
- Visualise important patterns in patient attendance.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn

## Project Structure
- `dataset/` – Dataset files
- `graphs/` – Generated visualisations
- `main.py` – Main Python program
- `requirements.txt` – Required Python libraries

## Visualisations
- No-show distribution
- Age group analysis
- SMS reminder analysis

## How to Run

1. Install Python.
2. Install the required libraries:

   `pip install -r requirements.txt`

3. Run the project:

   `python main.py`

## Model Performance
The current model achieved approximately 66% accuracy on the test dataset.

## Disclaimer
This is an educational machine learning project and is not intended for clinical decision-making.
## Project Visualisations

### 1. No-Show Percentage by Age Group
![Age Group Analysis](graphs/age_group_analysis.png)

### 2. No-Show Distribution
![No-Show Distribution](graphs/no_show_distribution.png)

### 3. Impact of SMS Reminders
![SMS Reminder Analysis](graphs/sms_reminder_analysis.png)
