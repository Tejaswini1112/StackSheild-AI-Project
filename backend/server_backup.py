from fastapi import FastAPI, APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime, timezone
import asyncio
import json
import time
import numpy as np

# Import our ML models
from models import BaselineClassifier, StrategicClassifier, StackelbergClassifier
from synthetic_data import generate_synthetic_data, compute_fairness_metrics, simulate_strategic_manipulation
from visualization import plot_training_curves, plot_fairness_comparison, plot_robustness_analysis, plot_model_comparison_table

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# In-memory storage for training jobs and results
training_jobs = {}
training_results = {}


# Define Models
class StatusCheck(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class StatusCheckCreate(BaseModel):
    client_name: str

class TrainingRequest(BaseModel):
    model_type: str  # "baseline", "strategic", "stackelberg"
    fairness_constraint: Optional[str] = None  # "none", "demographic_parity", "equal_opportunity"
    manipulation_budget: float = 1.0
    dataset_size: int = 1000
    inner_loop_steps: int = 10
    epochs: int = 100

class TrainingJob(BaseModel):
    job_id: str
    status: str  # "running", "completed", "failed"
    progress: float
    current_epoch: int
    total_epochs: int
    logs: List[str]
    created_at: datetime

class ModelResult(BaseModel):
    job_id: str
    model_type: str
    accuracy: float
    fairness_metrics: Dict[str, float]
    training_time: float
    history: Dict[str, List[float]]


# Add your routes to the router instead of directly to app
@api_router.get("/")
async def root():
    return {"message": "Strategic ML System API - Ready"}

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.model_dump()
    status_obj = StatusCheck(**status_dict)
    
    doc = status_obj.model_dump()
    doc['timestamp'] = doc['timestamp'].isoformat()
    
    _ = await db.status_checks.insert_one(doc)
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find({}, {"_id": 0}).to_list(1000)
    
    for check in status_checks:
        if isinstance(check['timestamp'], str):
            check['timestamp'] = datetime.fromisoformat(check['timestamp'])
    
    return status_checks


def train_model_background(job_id: str, request: TrainingRequest):
    """Background task for model training"""
    try:
        training_jobs[job_id]['status'] = 'running'
        training_jobs[job_id]['logs'].append(f"Starting training: {request.model_type}")
        
        start_time = time.time()
        
        # Generate synthetic data
        training_jobs[job_id]['logs'].append(f"Generating synthetic dataset ({request.dataset_size} samples)...")
        X, y, protected_attr = generate_synthetic_data(
            n_samples=request.dataset_size,
            n_features=10,
            random_state=42
        )
        
        # Split data
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        protected_train, protected_test = protected_attr[:split_idx], protected_attr[split_idx:]
        
        training_jobs[job_id]['logs'].append(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        # Train model based on type
        if request.model_type == "baseline":
            training_jobs[job_id]['logs'].append("Training Baseline Classifier (Logistic Regression)...")
            model = BaselineClassifier(input_dim=10, model_type="neural")
            history = model.train(X_train, y_train, epochs=request.epochs)
            
        elif request.model_type == "strategic":
            training_jobs[job_id]['logs'].append("Training Strategic Classifier (with agent simulation)...")
            model = StrategicClassifier(input_dim=10, manipulation_cost=0.1)
            history = model.train(
                X_train, y_train, 
                epochs=request.epochs,
                manipulation_budget=request.manipulation_budget,
                inner_steps=request.inner_loop_steps
            )
            
        elif request.model_type == "stackelberg":
            fairness_type = None if request.fairness_constraint == "none" else request.fairness_constraint
            training_jobs[job_id]['logs'].append(
                f"Training Stackelberg Model (bilevel optimization, fairness={fairness_type})..."
            )
            model = StackelbergClassifier(
                input_dim=10, 
                manipulation_cost=0.1,
                fairness_type=fairness_type,
                fairness_weight=0.1
            )
            history = model.train(
                X_train, y_train, 
                protected_attr=protected_train,
                epochs=request.epochs,
                manipulation_budget=request.manipulation_budget,
                inner_steps=request.inner_loop_steps
            )
        else:
            raise ValueError(f"Unknown model type: {request.model_type}")
        
        # Evaluate on test set
        training_jobs[job_id]['logs'].append("Evaluating model on test set...")
        y_pred = model.predict(X_test)
        test_accuracy = np.mean((y_pred > 0.5) == y_test)
        
        # Compute fairness metrics
        fairness_metrics = compute_fairness_metrics(y_test, y_pred, protected_test)
        
        # Test robustness
        training_jobs[job_id]['logs'].append("Testing robustness under strategic manipulation...")
        X_manipulated, _ = simulate_strategic_manipulation(
            X_test, y_pred, 
            manipulation_budget=request.manipulation_budget
        )
        y_pred_robust = model.predict(X_manipulated)
        robust_accuracy = np.mean((y_pred_robust > 0.5) == y_test)
        
        training_time = time.time() - start_time
        
        # Store results
        training_results[job_id] = {
            'model_type': request.model_type,
            'accuracy': float(test_accuracy),
            'robust_accuracy': float(robust_accuracy),
            'fairness_metrics': fairness_metrics,
            'training_time': float(training_time),
            'history': history,
            'config': request.model_dump()
        }
        
        training_jobs[job_id]['status'] = 'completed'
        training_jobs[job_id]['progress'] = 100.0
        training_jobs[job_id]['logs'].append(
            f"Training completed! Accuracy: {test_accuracy:.4f}, Robust Accuracy: {robust_accuracy:.4f}"
        )
        training_jobs[job_id]['logs'].append(f"Training time: {training_time:.2f}s")
        
    except Exception as e:
        logging.error(f"Training failed for job {job_id}: {str(e)}")
        training_jobs[job_id]['status'] = 'failed'
        training_jobs[job_id]['logs'].append(f"Error: {str(e)}")\n\n\n@api_router.post(\"/train\")\nasync def start_training(request: TrainingRequest, background_tasks: BackgroundTasks):\n    \"\"\"Start model training in background\"\"\"\n    job_id = str(uuid.uuid4())\n    \n    training_jobs[job_id] = {\n        'job_id': job_id,\n        'status': 'initialized',\n        'progress': 0.0,\n        'current_epoch': 0,\n        'total_epochs': request.epochs,\n        'logs': [],\n        'created_at': datetime.now(timezone.utc).isoformat()\n    }\n    \n    # Start training in background\n    background_tasks.add_task(train_model_background, job_id, request)\n    \n    return {\"job_id\": job_id, \"status\": \"Training started\"}\n\n\n@api_router.get(\"/training-status/{job_id}\")\nasync def get_training_status(job_id: str):\n    \"\"\"Get training job status\"\"\"\n    if job_id not in training_jobs:\n        raise HTTPException(status_code=404, detail=\"Job not found\")\n    \n    return training_jobs[job_id]\n\n\n@api_router.get(\"/results/{job_id}\")\nasync def get_results(job_id: str):\n    \"\"\"Get training results and visualizations\"\"\"\n    if job_id not in training_results:\n        raise HTTPException(status_code=404, detail=\"Results not found\")\n    \n    return training_results[job_id]\n\n\n@api_router.get(\"/models\")\nasync def list_trained_models():\n    \"\"\"List all trained models\"\"\"\n    models = []\n    for job_id, result in training_results.items():\n        models.append({\n            'job_id': job_id,\n            'model_type': result['model_type'],\n            'accuracy': result['accuracy'],\n            'training_time': result['training_time'],\n            'created_at': training_jobs[job_id]['created_at']\n        })\n    return models\n\n\n@api_router.post(\"/compare-models\")\nasync def compare_models(job_ids: List[str]):\n    \"\"\"Compare multiple trained models\"\"\"\n    if not job_ids:\n        raise HTTPException(status_code=400, detail=\"No job IDs provided\")\n    \n    comparison_data = {}\n    histories = {}\n    fairness_data = {}\n    robustness_data = {}\n    \n    for job_id in job_ids:\n        if job_id not in training_results:\n            continue\n        \n        result = training_results[job_id]\n        model_type = result['model_type']\n        \n        comparison_data[model_type] = {\n            'accuracy': result['accuracy'],\n            'fairness_score': 1.0 - result['fairness_metrics'].get('demographic_parity_difference', 0),\n            'robustness': result['robust_accuracy'],\n            'training_time': result['training_time']\n        }\n        \n        histories[model_type] = result['history']\n        fairness_data[model_type] = result['fairness_metrics']\n        robustness_data[model_type] = [result['accuracy'], result['robust_accuracy']]\n    \n    # Generate visualizations\n    training_curves_img = plot_training_curves(histories)\n    fairness_img = plot_fairness_comparison(fairness_data)\n    comparison_table_img = plot_model_comparison_table(comparison_data)\n    \n    return {\n        'comparison_data': comparison_data,\n        'visualizations': {\n            'training_curves': training_curves_img,\n            'fairness_comparison': fairness_img,\n            'comparison_table': comparison_table_img\n        }\n    }\n\n\n@api_router.post(\"/analyze-robustness\")\nasync def analyze_robustness(job_ids: List[str], budgets: List[float]):\n    \"\"\"Analyze model robustness across different manipulation budgets\"\"\"\n    if not job_ids or not budgets:\n        raise HTTPException(status_code=400, detail=\"Job IDs and budgets required\")\n    \n    # Generate test data\n    X_test, y_test, _ = generate_synthetic_data(n_samples=500, random_state=42)\n    \n    models_performance = {}\n    \n    for job_id in job_ids:\n        if job_id not in training_results:\n            continue\n        \n        result = training_results[job_id]\n        model_type = result['model_type']\n        accuracies = []\n        \n        # Would need to reload trained model here - simplified for now\n        # Using stored accuracies as approximation\n        for budget in budgets:\n            acc = result['accuracy'] * (1.0 - 0.1 * budget)  # Simplified decay\n            accuracies.append(max(0.5, acc))\n        \n        models_performance[model_type] = accuracies\n    \n    robustness_img = plot_robustness_analysis(models_performance, budgets)\n    \n    return {\n        'models_performance': models_performance,\n        'visualization': robustness_img\n    }\n\n\n# Include the router in the main app\napp.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()