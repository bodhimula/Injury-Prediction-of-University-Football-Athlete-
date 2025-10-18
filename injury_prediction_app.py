import joblib
import streamlit as st
import pandas as pd
import numpy as np

# Load Model
model = joblib.load('./injury_risk_prediction.pkl')
scaler = joblib.load('./scaler.pkl')

st.title('Football Athlete Injury Risk Prediction')
st.text("This Risk Injury Prediction App helps Football Athlete predict risk of Injury based on your Physical and Historical Data ")
st.text("\n")
st.text("Insert your data")

Age = st.selectbox("Age",options=range(0,101))
Height = st.number_input("Height(cm)",min_value=0)
Weight = st.number_input("Weight (kg)",min_value=0)
Position = st.selectbox("Position",['Defender', 'Forward', 'Goalkeeper', 'Midfielder'])
Training_Hours = st.number_input("Training Hours/week (hour)",min_value= 0)
Matches_Played = st.number_input("How Many matches played in past seasons?",min_value=0)
Injury_Count = st.number_input("How Many Injuries in the past seasons?", min_value=0)
Knee_Score = st.number_input("Knee Strength",min_value=0)
Hamstring= st.number_input("Hamstring Flexibility ", min_value=0)
Reaction_Time= st.number_input("Reaction time in ms: ", min_value=0)
Balance_Test_Score =st.number_input("Balanced Test Score: ",min_value=0)
Sprint_Speed = st.number_input("Sprint time for 10 m (sec): ",min_value=0)
Agility_Score = st.number_input("Agility Score: ",min_value=0)
Sleep_Hours = st.number_input("Sleep Hours per Night in Average = ",min_value=0)
Stress_Level = st.number_input("Average Stress level : ",min_value=0)
Nutrition_Score = st.number_input("Nutrition Quality Score",min_value=0)
Warmup = st.number_input("Warmup Routine Adherence",min_value=0)
BMI = st.number_input("Body Mass Index (BMI) : ", min_value= 0)

Position_map =({'Defender':0,
                'Forward':1,
                'Goalkeeper':2,
                'Midfielder':3})
Position = Position_map.get(Position,-1)
input_data = pd.DataFrame([{
    'Age': Age,
    'Height': Height,
    'Weight': Weight,
    'Position': Position,
    'Training_Hours': Training_Hours,
    'Matches_Played': Matches_Played,
    'Injury_Count': Injury_Count,
    'Knee_Score': Knee_Score,
    'Hamstring': Hamstring,
    'Reaction_Time': Reaction_Time,
    'Balance_Test_Score': Balance_Test_Score,
    'Sprint_Speed': Sprint_Speed,
    'Agility_Score': Agility_Score,
    'Sleep_Hours': Sleep_Hours,
    'Stress_Level': Stress_Level,
    'Nutrition_Score': Nutrition_Score,
    'Warmup': Warmup,
    'BMI': BMI
}])

if st.button("Predict Injury Risk"):
    input_data = scaler.transform(input_data)
    try:
        # ✅ Get probability (2D array: [ [prob_class0, prob_class1] ])
        proba = model.predict_proba(input_data)[0][1]  # probability of "injury = 1"
        risk_percentage = round(proba * 100, 2)

        if risk_percentage >= 70:
            st.error(f"⚠️ High Injury Risk: {risk_percentage}%")
        elif risk_percentage >= 40:
            st.warning(f"⚠️ Moderate Injury Risk: {risk_percentage}%")
        else:
            st.success(f"✅ Low Injury Risk: {risk_percentage}%")
    except AttributeError:
        # If model doesn’t support predict_proba
        prediction = model.predict(input_data)[0]
        st.info(f"Model does not provide probabilities. Prediction: {'Injury Risk' if prediction == 1 else 'Low Risk'}")
