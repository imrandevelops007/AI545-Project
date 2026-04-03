import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from mlflow.models.signature import infer_signature
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# 1. Setup MLflow Experiment
mlflow.set_experiment("Heart_Disease_MLOps")
client = MlflowClient()
model_name = "HeartDiseaseChampion"

# 2. Data Preparation
df = pd.read_csv("Heart_disease_statlog.csv")
X = df.drop(columns=['target']) 
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Model Development (Training 3 Models)
models = [
    ("Random_Forest", RandomForestClassifier(n_estimators=150, max_depth=5)),
    ("Logistic_Regression", LogisticRegression(max_iter=1000)),
    ("AdaBoost", AdaBoostClassifier(n_estimators=100, learning_rate=0.1))
]

print("--- Starting Training Phase ---")
for name, model in models:
    with mlflow.start_run(run_name=name):
        mlflow.log_params(model.get_params())
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # Log metrics to MLflow
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred)
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")
        print(f"✅ Finished Experiment: {name}")

# 4. Automated Champion Selection
print("\n--- Identifying & Packaging Champion ---")
experiment = client.get_experiment_by_name("Heart_Disease_MLOps")
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.recall DESC"], # Logic for choosing champion
    max_results=1
)

if runs:
    best_run = runs[0]
    best_run_id = best_run.info.run_id
    champion_model = mlflow.sklearn.load_model(f"runs:/{best_run_id}/model")

    # Log with Signature for Packaging
    signature = infer_signature(X_train_scaled, champion_model.predict(X_train_scaled))
    input_example = pd.DataFrame(X_train_scaled[:3], columns=X.columns)

    with mlflow.start_run(run_name="Champion_Final_Package"):
        mlflow.sklearn.log_model(
            sk_model=champion_model,
            artifact_path="heart_disease_champion",
            signature=signature,
            input_example=input_example
        )
        
        # 5. Register and Assign Alias
        mv = mlflow.register_model(
            model_uri=f"runs:/{mlflow.active_run().info.run_id}/heart_disease_champion",
            name=model_name
        )
        client.set_registered_model_alias(name=model_name, alias="champion", version=mv.version)

    # 6. Export local model.pkl for Docker
    with open('model.pkl', 'wb') as file:
        pickle.dump(champion_model, file)
    
    print(f"SUCCESS!")
    print(f"Champion Run ID: {best_run_id}")
    print(f"Champion Registered as Version: {mv.version}")
    print(f"Local file 'model.pkl' is ready")