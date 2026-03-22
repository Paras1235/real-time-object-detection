import os
from roboflow import Roboflow

# Your API Key
API_KEY = "pS3I8cbI5ApCdiA7QKrb"

def run_ingestion():
    print("🚀 Connecting to Roboflow...")
    rf = Roboflow(api_key=API_KEY)
    
    # Access the project
    project = rf.workspace("roboflow-100").project("construction-site-safety")
    
    # Step 1: Try downloading the specific version
    print("📦 Downloading medium-range dataset...")
    version = project.version(1)
    
    # We use 'location' to force it into a clean folder
    dataset = version.download("yolov11", location="dataset_files", overwrite=True)
    
    print(f"✅ Success! Data is now in the 'dataset_files' folder.")

if __name__ == "__main__":
    run_ingestion()