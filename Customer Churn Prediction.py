import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from google.colab import drive
import warnings
warnings.filterwarnings('ignore')

# Mount Google Drive
drive.mount('/content/drive')

# Set path for the dataset
dataset_path='/content/drive/MyDrive/Project 2 Customer Churn Prediction/Dataset'

import os

try:
    files=os.listdir(dataset_path)
    print("Files in dataset directory:")
    for file in files:
        print(f"  - {file}")
except FileNotFoundError:
    print(f"Directory {dataset_path} not found. Creating synthetic dataset...")
    os.makedirs(dataset_path, exist_ok=True)
    np.random.seed(42)
    n_samples=5000

    data = {
        'customerID':[f'0000-{i:04d}' for i in range(n_samples)],
        'gender':np.random.choice(['Male', 'Female'], n_samples, p=[0.5, 0.5]),
        'SeniorCitizen':np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'Partner':np.random.choice(['Yes', 'No'], n_samples, p=[0.48, 0.52]),
        'Dependents':np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure':np.random.randint(1, 72, n_samples),
        'PhoneService':np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines':np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.42, 0.48, 0.1]),
        'InternetService':np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.34, 0.42, 0.24]),
        'OnlineSecurity':np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.28, 0.44, 0.28]),
        'OnlineBackup':np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.34, 0.38, 0.28]),
        'DeviceProtection':np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.34, 0.38, 0.28]),
        'TechSupport':np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.29, 0.43, 0.28]),
        'StreamingTV':np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.38, 0.34, 0.28]),
        'StreamingMovies':np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.39, 0.33, 0.28]),
        'Contract':np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.25, 0.2]),
        'PaperlessBilling':np.random.choice(['Yes','No'], n_samples, p=[0.6, 0.4]),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
                                         n_samples, p=[0.34, 0.23, 0.22, 0.21]),
        'MonthlyCharges':np.random.uniform(20, 120, n_samples).round(2),
        'TotalCharges':np.random.uniform(50, 8000, n_samples).round(2),
        'Churn':np.random.choice(['Yes','No'], n_samples, p=[0.265, 0.735])
    }

    df=pd.DataFrame(data)
    synthetic_path=os.path.join(dataset_path, 'telco_churn_synthetic.csv')
    df.to_csv(synthetic_path, index=False)
    print(f"Synthetic dataset created at: {synthetic_path}")
    file_path=synthetic_path
    
else:
    csv_files=[f for f in files if f.endswith('.csv')]
    if csv_files:
        file_path=os.path.join(dataset_path, csv_files[0])
        print(f"Using dataset: {csv_files[0]}")
    else:
        print("No CSV files found. Creating synthetic dataset...")


print(f"Loading dataset from: {file_path}")
df=pd.read_csv(file_path)

print("Dataset loaded successfully!")
print(f"\nDataset shape: {df.shape}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("First 5 rows of the dataset:")
df.head()

print("\nDataset Information:")
print("=" * 50)
df.info()
print("\nMissing values in each column:")
print("=" * 50)
missing_values=df.isnull().sum()
print(missing_values[missing_values > 0])

if missing_values.sum() == 0:
    print("No missing values found!")

print(f"\nNumber of duplicate rows: {df.duplicated().sum()}")
print("\nStatistical Summary of Numerical Features:")
print("=" * 50)
numerical_cols=df.select_dtypes(include=[np.number]).columns.tolist()

if numerical_cols:
    print(df[numerical_cols].describe())
else:
    print("No numerical columns found. Converting TotalCharges...")
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

print("\nTarget Variable Distribution (Churn):")
print("=" * 50)
churn_dist = df['Churn'].value_counts()
print(churn_dist)
print(f"\nPercentage Distribution:")
print(churn_dist / len(df) * 100)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.figure(figsize=(8, 5))
sns.countplot(x='Churn', data=df)
plt.title('Distribution of Customer Churn')
plt.xlabel('Churn Status')
plt.ylabel('Number of Customers')
for i, count in enumerate(churn_dist):
    plt.text(i, count + 50, str(count), ha='center', fontweight='bold')
plt.show()


plt.figure(figsize=(10, 5))
sns.countplot(x='Contract', hue='Churn', data=df)
plt.title('Churn Distribution by Contract Type')
plt.xlabel('Contract Type')
plt.ylabel('Number of Customers')
plt.legend(title='Churn Status')
plt.xticks(rotation=45)
plt.show()


plt.figure(figsize=(10, 5))
sns.countplot(x='InternetService', hue='Churn', data=df)
plt.title('Churn Distribution by Internet Service Type')
plt.xlabel('Internet Service Type')
plt.ylabel('Number of Customers')
plt.legend(title='Churn Status')
plt.show()


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(data=df, x='tenure', hue='Churn', element='step', stat='density', common_norm=False)
plt.title('Tenure Distribution by Churn Status')
plt.xlabel('Tenure (months)')

plt.subplot(1, 2, 2)
sns.boxplot(x='Churn', y='tenure', data=df)
plt.title('Tenure Distribution by Churn Status')
plt.xlabel('Churn Status')
plt.ylabel('Tenure (months)')

plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(data=df, x='MonthlyCharges', hue='Churn', element='step', stat='density', common_norm=False)
plt.title('Monthly Charges Distribution by Churn Status')
plt.xlabel('Monthly Charges ($)')

plt.subplot(1, 2, 2)
sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title('Monthly Charges by Churn Status')
plt.xlabel('Churn Status')
plt.ylabel('Monthly Charges ($)')

plt.tight_layout()
plt.show()


num_df=df.select_dtypes(include=[np.number])
if len(num_df.columns) > 1:
    plt.figure(figsize=(10, 6))
    correlation_matrix = num_df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap of Numerical Features')
    plt.show()

df_clean=df.copy()


if 'TotalCharges' in df_clean.columns:
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')

    total_charges_nan = df_clean['TotalCharges'].isnull().sum()
    if total_charges_nan > 0:
        print(f"TotalCharges has {total_charges_nan} NaN values after conversion")
        df_clean['TotalCharges'] = df_clean.groupby('tenure')['TotalCharges'].transform(
            lambda x: x.fillna(x.median())
        )
        df_clean['TotalCharges'].fillna(df_clean['TotalCharges'].median(), inplace=True)


if 'customerID' in df_clean.columns:
    df_clean=df_clean.drop('customerID', axis=1)

from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()
df_clean['Churn'] = label_encoder.fit_transform(df_clean['Churn'])
## 1 = Churn, 0 = No Churn

print("Target variable encoding:")
print(f"  No Churn → {label_encoder.transform(['No'])[0]}")
print(f"  Yes Churn → {label_encoder.transform(['Yes'])[0]}")


X=df_clean.drop('Churn', axis=1)
y=df_clean['Churn']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")

from sklearn.preprocessing import OneHotEncoder

encoder =OneHotEncoder(drop='first', sparse_output=False)

X_encoded= encoder.fit_transform(X[categorical_cols])

encoded_feature_names=encoder.get_feature_names_out(categorical_cols)

X_encoded_df=pd.DataFrame(X_encoded, columns=encoded_feature_names, index=X.index)

X_processed=pd.concat([X[numerical_cols], X_encoded_df], axis=1)

print(f"Processed features shape: {X_processed.shape}")


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")
print(f"\nClass distribution in training set:")
print(y_train.value_counts(normalize=True))
print(f"\nClass distribution in testing set:")
print(y_test.value_counts(normalize=True))

from imblearn.over_sampling import SMOTE

print("Before SMOTE:")
print(f"Training set class distribution: {pd.Series(y_train).value_counts().to_dict()}")

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(f"Training set class distribution: {pd.Series(y_train_balanced).value_counts().to_dict()}")


from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

dt_model=DecisionTreeClassifier(
    random_state=42,
    max_depth=5,  # Limiting depth to prevent overfitting
    min_samples_split=10,
    min_samples_leaf=5
)

print("Training Decision Tree Classifier...")
dt_model.fit(X_train_balanced, y_train_balanced)

y_pred_dt=dt_model.predict(X_test)

print("\nDecision Tree Performance:")
print("=" * 50)
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))


plt.figure(figsize=(8, 6))
cm_dt = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
plt.title('Decision Tree - Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()

feature_importance_dt=pd.DataFrame({
    'feature': X_processed.columns,
    'importance': dt_model.feature_importances_
}).sort_values('importance', ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=feature_importance_dt)
plt.title('Decision Tree - Top 15 Feature Importances')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.show()

from sklearn.ensemble import RandomForestClassifier

rf_model=RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced' 
)

print("Training Random Forest Classifier...")
rf_model.fit(X_train, y_train)  

y_pred_rf=rf_model.predict(X_test)

print("\nRandom Forest Performance:")
print("=" * 50)
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))


plt.figure(figsize=(8, 6))
cm_rf=confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens',
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
plt.title('Random Forest - Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()

feature_importance_rf = pd.DataFrame({
    'feature': X_processed.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=feature_importance_rf)
plt.title('Random Forest - Top 15 Feature Importances')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.show()

from sklearn.metrics import precision_score, recall_score, f1_score

models_comparison = pd.DataFrame({
    'Model': ['Decision Tree', 'Random Forest'],
    'Accuracy': [
        accuracy_score(y_test, y_pred_dt),
        accuracy_score(y_test, y_pred_rf)
    ],
    'Precision': [
        precision_score(y_test, y_pred_dt),
        precision_score(y_test, y_pred_rf)
    ],
    'Recall': [
        recall_score(y_test, y_pred_dt),
        recall_score(y_test, y_pred_rf)
    ],
    'F1-Score': [
        f1_score(y_test, y_pred_dt),
        f1_score(y_test, y_pred_rf)
    ]
})

print("Model Comparison:")
print("=" * 50)
print(models_comparison.round(4))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#FF6B6B', '#4ECDC4']

for idx, metric in enumerate(metrics):
    axes[idx].bar(models_comparison['Model'], models_comparison[metric], color=colors)
    axes[idx].set_title(f'{metric} Comparison')
    axes[idx].set_ylabel(metric)
    axes[idx].set_ylim([0, 1])
    axes[idx].grid(axis='y', alpha=0.3)

    for i, v in enumerate(models_comparison[metric]):
        axes[idx].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

import joblib
import os

models_dir='/content/drive/MyDrive/Project 2 Customer Churn Prediction/Models'
os.makedirs(models_dir, exist_ok=True)

model_path=os.path.join(models_dir, 'random_forest_churn_model.pkl')
joblib.dump(rf_model, model_path)
print(f"Random Forest model saved to: {model_path}")

encoder_path=os.path.join(models_dir, 'onehot_encoder.pkl')
joblib.dump(encoder, encoder_path)
print(f"OneHotEncoder saved to: {encoder_path}")

label_encoder_path=os.path.join(models_dir, 'label_encoder.pkl')
joblib.dump(label_encoder, label_encoder_path)
print(f"LabelEncoder saved to: {label_encoder_path}")

feature_names_path=os.path.join(models_dir, 'feature_names.pkl')
joblib.dump(X_processed.columns.tolist(), feature_names_path)
print(f"Feature names saved to: {feature_names_path}")

cat_cols_path = os.path.join(models_dir, 'categorical_columns.pkl')
joblib.dump(categorical_cols, cat_cols_path)
print(f"Categorical columns saved to: {cat_cols_path}")

def preprocess_new_customer(customer_data, encoder, categorical_cols, numerical_cols):
    customer_df=pd.DataFrame([customer_data])

    for col in numerical_cols:
        if col in customer_df.columns:
            customer_df[col]=pd.to_numeric(customer_df[col], errors='coerce')

    if categorical_cols:
        customer_encoded=encoder.transform(customer_df[categorical_cols])
        customer_encoded_df=pd.DataFrame(
            customer_encoded,
            columns=encoder.get_feature_names_out(categorical_cols),
            index=customer_df.index
        )

        customer_processed=pd.concat([customer_df[numerical_cols], customer_encoded_df], axis=1)
    else:
        customer_processed=customer_df[numerical_cols]

    missing_cols = set(X_processed.columns) - set(customer_processed.columns)
    for col in missing_cols:
        customer_processed[col] = 0

    customer_processed = customer_processed[X_processed.columns]

    return customer_processed


def predict_churn_cli():
    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION SYSTEM")
    print("=" * 60)
    print("\nPlease enter customer details:")

    customer_data = {}

    print("\n--- Customer Demographics ---")
    customer_data['gender'] = input("Gender (Male/Female): ").strip()
    customer_data['SeniorCitizen'] = int(input("Senior Citizen (0 for No, 1 for Yes): ").strip())
    customer_data['Partner'] = input("Partner (Yes/No): ").strip()
    customer_data['Dependents'] = input("Dependents (Yes/No): ").strip()

    print("\n--- Account Information ---")
    customer_data['tenure'] = int(input("Tenure (months, 1-72): ").strip())
    customer_data['Contract'] = input("Contract (Month-to-month/One year/Two year): ").strip()
    customer_data['PaperlessBilling'] = input("Paperless Billing (Yes/No): ").strip()
    customer_data['PaymentMethod'] = input("Payment Method (Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic)): ").strip()

    print("\n--- Services ---")
    customer_data['PhoneService'] = input("Phone Service (Yes/No): ").strip()
    customer_data['MultipleLines'] = input("Multiple Lines (Yes/No/No phone service): ").strip()
    customer_data['InternetService'] = input("Internet Service (DSL/Fiber optic/No): ").strip()
    customer_data['OnlineSecurity'] = input("Online Security (Yes/No/No internet service): ").strip()
    customer_data['OnlineBackup'] = input("Online Backup (Yes/No/No internet service): ").strip()
    customer_data['DeviceProtection'] = input("Device Protection (Yes/No/No internet service): ").strip()
    customer_data['TechSupport'] = input("Tech Support (Yes/No/No internet service): ").strip()
    customer_data['StreamingTV'] = input("Streaming TV (Yes/No/No internet service): ").strip()
    customer_data['StreamingMovies'] = input("Streaming Movies (Yes/No/No internet service): ").strip()

    print("\n--- Charges ---")
    customer_data['MonthlyCharges'] = float(input("Monthly Charges ($): ").strip())
    customer_data['TotalCharges'] = float(input("Total Charges ($): ").strip())

    print("\nProcessing customer data...")
    try:
        customer_processed = preprocess_new_customer(
            customer_data,
            encoder,
            categorical_cols,
            numerical_cols
        )

        prediction = rf_model.predict(customer_processed)[0]
        prediction_proba = rf_model.predict_proba(customer_processed)[0]

        churn_status = label_encoder.inverse_transform([prediction])[0]

        print("\n" + "=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)

        if churn_status=='Yes':
            print(f"\nPrediction: CHURN (Customer will leave)")
            print(f"Confidence: {prediction_proba[1]:.2%}")
            print(f"\nTop factors contributing to churn prediction:")
            feature_contributions = pd.DataFrame({
                'feature': X_processed.columns,
                'importance': rf_model.feature_importances_,
                'value': customer_processed.iloc[0].values
            })

            top_features=feature_contributions.sort_values('importance', ascending=False).head(5)

            for idx, row in top_features.iterrows():
                feature_name=row['feature']
                importance=row['importance']
                value =row['value']

                if 'gender' in feature_name:
                    display_name ="Gender"
                elif 'Contract' in feature_name:
                    display_name ="Contract Type"
                elif 'tenure' in feature_name:
                    display_name ="Tenure"
                elif 'MonthlyCharges' in feature_name:
                    display_name ="Monthly Charges"
                elif 'InternetService' in feature_name:
                    display_name ="Internet Service"
                else:
                    display_name = feature_name.split('_')[-1] if '_' in feature_name else feature_name

                print(f"   • {display_name}: {value}")

            print(f"\nRetention Suggestion:")
            print(f"Consider offering a loyalty discount or improved contract terms.")

        else:
            print(f"\nPrediction: NO CHURN (Customer will stay)")
            print(f"Confidence: {prediction_proba[0]:.2%}")
            print(f"\nTop factors for customer retention:")
            feature_contributions = pd.DataFrame({
                'feature': X_processed.columns,
                'importance': rf_model.feature_importances_,
                'value': customer_processed.iloc[0].values
            })

            top_features=feature_contributions.sort_values('importance', ascending=False).head(3)

            for idx, row in top_features.iterrows():
                feature_name=row['feature']
                importance=row['importance']
                value=row['value']

                if 'Contract' in feature_name:
                    display_name="Long-term contract"
                elif 'tenure' in feature_name:
                    display_name=f"Tenure ({value} months)"
                elif 'OnlineSecurity' in feature_name or 'TechSupport' in feature_name:
                    display_name="Value-added services"
                else:
                    display_name=feature_name.split('_')[-1] if '_' in feature_name else feature_name

                print(f"{display_name}")

            print(f"\nSuggestion:")
            print(f"Continue providing excellent service to maintain loyalty.")
        print("\n" + "=" * 60)

    except Exception as e:
        print(f"\nError during prediction: {str(e)}")
        print("Please check your input values and try again.")

print("Testing CLI with a sample customer...")
print("=" * 60)

sample_customer={
    'gender': 'Male',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 12,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'Yes',
    'StreamingMovies': 'Yes',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 85.5,
    'TotalCharges': 1026.0
}

customer_processed=preprocess_new_customer(
    sample_customer,
    encoder,
    categorical_cols,
    numerical_cols
)

prediction=rf_model.predict(customer_processed)[0]
prediction_proba=rf_model.predict_proba(customer_processed)[0]
churn_status=label_encoder.inverse_transform([prediction])[0]

print(f"\nSample Prediction:")
print(f"Churn Prediction: {churn_status}")
print(f"Probability: {prediction_proba.max():.2%}")

def predict_customer_churn(customer_features):
    customer_processed=preprocess_new_customer(
        customer_features,
        encoder,
        categorical_cols,
        numerical_cols
    )

    prediction=rf_model.predict(customer_processed)[0]
    prediction_proba=rf_model.predict_proba(customer_processed)[0]
    churn_status=label_encoder.inverse_transform([prediction])[0]

    result = {
        'churn_prediction': churn_status,
        'confidence': float(prediction_proba.max()),
        'probabilities': {
            'no_churn': float(prediction_proba[0]),
            'churn': float(prediction_proba[1])
        },
        'risk_factors': [],
        'retention_suggestions': []
    }

    if churn_status == 'Yes':
        feature_contributions=[]
        for feature, importance, value in zip(
            X_processed.columns,
            rf_model.feature_importances_,
            customer_processed.iloc[0].values
        ):
            if importance > 0.01:  
                feature_contributions.append({
                    'feature': feature,
                    'importance': importance,
                    'value': value
                })

        feature_contributions.sort(key=lambda x: x['importance'], reverse=True)

        for fc in feature_contributions[:3]:
            feature_name = fc['feature']
            value = fc['value']

            if 'Contract_Month-to-month' in feature_name and value == 1:
                result['risk_factors'].append("Month-to-month contract (high churn risk)")
            elif 'tenure' in feature_name and value < 12:
                result['risk_factors'].append(f"Short tenure ({value} months)")
            elif 'InternetService_Fiber optic' in feature_name and value == 1:
                result['risk_factors'].append("Fiber optic service (higher expectations)")
            elif 'OnlineSecurity_No' in feature_name and value == 1:
                result['risk_factors'].append("No online security service")

        result['retention_suggestions']=[
            "Offer loyalty discount for long-term commitment",
            "Provide personalized customer service check-in",
            "Consider adding value-added services"
        ]

    return result

print(f"\nBest Model Performance (Random Forest):")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_rf):.4f}")

print(f"\nSaved Files:")
print(f"Random Forest Model: {model_path}")
print(f"Feature Encoder: {encoder_path}")
print(f"Label Encoder: {label_encoder_path}")

from google.colab import files

notebook_path='/content/drive/MyDrive/Project 2 Customer Churn Prediction/customer_churn_prediction.ipynb'
