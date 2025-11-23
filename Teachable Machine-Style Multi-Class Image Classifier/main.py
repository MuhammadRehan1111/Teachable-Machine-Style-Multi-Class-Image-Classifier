from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import os
import shutil
import uvicorn
import asyncio
import glob
import numpy as np
from PIL import Image
from trainers.logistic_regression_trainer import LogisticRegressionTrainer
from trainers.random_forest_trainer import RandomForestTrainer
from trainers.cnn_trainer import CNNTrainer

app = FastAPI()

# Allow CORS for frontend localhost:3000
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

DATA_DIR = "data"

# Global training status
training_status = {"status": "idle", "progress": 0, "message": ""}


def preprocess_images(data_dir):
    """Load images from class folders, resize and return X (array), y (labels)"""
    classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    if len(classes) < 2:
        raise ValueError("At least two classes required for training")
    X = []
    y = []
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    for cls in classes:
        class_dir = os.path.join(data_dir, cls)
        image_paths = glob.glob(os.path.join(class_dir, "*"))
        for img_path in image_paths:
            try:
                img = Image.open(img_path).convert("RGB")
                img = img.resize((64, 64))
                X.append(np.array(img))
                y.append(class_to_idx[cls])
            except Exception as e:
                continue  # ignore failed images

    X = np.array(X)
    y = np.array(y)
    return X, y, classes


async def train_models():
    global training_status
    training_status = {"status": "training", "progress": 0, "message": "Starting training"}

    try:
        X, y, classes = preprocess_images(DATA_DIR)
        if len(X) == 0:
            training_status = {"status": "failed", "progress": 0, "message": "No images found for training"}
            return

        # Normalize images for CNN
        X_cnn = X.astype("float32") / 255.0
        num_classes = len(classes)

        # Logistic Regression and Random Forest expect flattened vectors
        X_flat = X.reshape((X.shape[0], -1))

        # Train Logistic Regression
        training_status["message"] = "Training Logistic Regression"
        lr_trainer = LogisticRegressionTrainer()
        acc_lr, cm_lr = lr_trainer.train(X_flat, y)

        training_status["progress"] = 33

        # Train Random Forest
        training_status["message"] = "Training Random Forest"
        rf_trainer = RandomForestTrainer()
        acc_rf, cm_rf = rf_trainer.train(X_flat, y)

        training_status["progress"] = 66

        # Train CNN
        training_status["message"] = "Training CNN"
        cnn_trainer = CNNTrainer(input_shape=(64, 64, 3), num_classes=num_classes)
        history = cnn_trainer.train(X_cnn, y, epochs=5)  # reduced epochs for demo

        training_status["progress"] = 100
        training_status["message"] = "Training complete"
        training_status["status"] = "idle"

        # Save metrics to global variable (can be improved to persistent storage)
        training_status["metrics"] = {
            "logistic_regression": {"accuracy": acc_lr, "confusion_matrix": cm_lr.tolist()},
            "random_forest": {"accuracy": acc_rf, "confusion_matrix": cm_rf.tolist()},
            "cnn": {"history": history},
            "classes": classes,
        }
    except Exception as ex:
        training_status = {"status": "failed", "progress": 0, "message": f"Training failed: {str(ex)}"}


@app.post("/upload_images/")
async def upload_images(class_name: str = Form(...), files: List[UploadFile] = File(...)):
    class_dir = os.path.join(DATA_DIR, class_name)
    os.makedirs(class_dir, exist_ok=True)

    for file in files:
        extension = os.path.splitext(file.filename)[1].lower()
        if extension not in [".jpg", ".jpeg", ".png", ".bmp"]:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        save_path = os.path.join(class_dir, file.filename)
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    return {"message": f"{len(files)} files uploaded to class {class_name}"}


@app.post("/train/")
async def train(background_tasks: BackgroundTasks):
    if training_status["status"] == "training":
        return {"status": "error", "message": "Training already in progress"}

    background_tasks.add_task(train_models)
    return {"status": "started", "message": "Training started in background"}


@app.get("/training_status/")
async def get_training_status():
    return training_status


@app.get("/")
async def root():
    return {"message": "Teachable Machine Backend Running"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
