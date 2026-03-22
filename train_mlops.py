import os
from ultralytics import YOLO
import mlflow

# 1. Setup MLflow Tracking
os.environ["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:8080"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "Construction_Safety_Detection"

def train_pipline():
    print("🧠 Initializing YOLOv11 Training...")
    
    # NEW LOGIC: Check if we have a previous run to resume from
    checkpoint_path = "runs/detect/medium_range_run_15/weights/last.pt"
    
    if os.path.exists(checkpoint_path):
        print(f"🔄 Found previous checkpoint! Resuming from: {checkpoint_path}")
        model = YOLO(checkpoint_path)
    else:
        print("🆕 Starting fresh with base YOLOv11 Nano model.")
        model = YOLO("yolo11n.pt")

    # 2. Start Training
    model.train(
        data="data/data.yaml", 
        epochs=10,         
        imgsz=640,         
        batch=16,          
        name="medium_range_run_15",
        resume=os.path.exists(checkpoint_path) # Automatically resume if file exists
    )
    
    print("✅ Training complete! View results in MLflow at http://127.0.0.1:8080")

if __name__ == "__main__":
    train_pipline()