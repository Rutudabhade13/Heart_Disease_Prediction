# ❤️ Heart Disease Prediction

## 📌 Project Overview

Heart Disease Prediction is a Machine Learning project that predicts whether a person is likely to have heart disease based on medical information.

This project uses a **Random Forest Classifier** to analyze patient health data and predict the possibility of heart disease.

The project is developed using Python and can be executed in Google Colab and Visual Studio Code. It also provides an interactive web application using Streamlit.

## 🎯 Objectives

- Predict the possibility of heart disease using Machine Learning.
- Analyze patient medical data.
- Train and evaluate a Machine Learning model.
- Display prediction results through a user-friendly interface.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Google Colab
- Visual Studio Code
- Git & GitHub

## 📂 Project Structure

```text
Heart_Disease_Prediction/
│
├── app.py
├── heart (2).csv
├── heart_disease_model.pkl
├── train_model.py
├── requirements.txt
└── README.md
```

## 📊 Dataset Information

The dataset contains medical attributes used to predict heart disease.

**Features include:**

- Age
- Sex
- ChestPainType
- RestingBP
- Cholesterol
- FastingBS
- RestingECG
- MaxHR
- ExerciseAngina
- Oldpeak
- ST_Slope

**Target Variable:**
- HeartDisease (0 = No Heart Disease, 1 = Heart Disease)

## ⚙️ Machine Learning Algorithm

**Random Forest Classifier**

Random Forest is a supervised Machine Learning algorithm that uses multiple decision trees to improve prediction performance.

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/Heart_Disease_Prediction.git
```

### Step 2: Open Project Folder

```bash
cd Heart_Disease_Prediction
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Train the Model

```bash
python train_model.py
```

This generates the trained model file:

```text
heart_disease_model.pkl
```

### Step 5: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Project Features

- Data preprocessing
- Missing value handling
- Duplicate removal
- Data visualization
- Model training
- Model evaluation
- Heart disease prediction
- Interactive Streamlit interface

## 💻 Execution Platforms

This project can be executed using:

1. Google Colab
2. Visual Studio Code
3. Streamlit Web Application

## 📸 Application Output

The application allows users to enter patient medical details and get a machine learning-based prediction.

## 🔮 Future Enhancements

- Improve model accuracy.
- Add more Machine Learning algorithms.
- Improve the user interface.
- Deploy the application online.
- Add more medical data for better analysis.

## 👩‍💻 Author

**Rutuja Dabhade**

GitHub: https://github.com/your-username

## ⚠️ Disclaimer

This project is developed for educational purposes only. Predictions are not medical diagnoses and should not replace professional medical advice.

## ⭐ Support

If you find this project useful, please give it a star ⭐ on GitHub!
