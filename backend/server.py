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

# Import ML models
from models import BaselineClassifier, StrategicClassifier, StackelbergClassifier
from synthetic_data import generate_synthetic_data, compute_fairness_metrics, simulate_strategic_manipulation
from visualization import plot_training_curves, plot_fairness_comparison, plot_robustness_analysis, plot_model_comparison_table

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create main app
app = FastAPI()
api_router = APIRouter(prefix="/api")

# In-memory storage for training jobs
training_jobs = {}
training_results = {}

# Pydantic Models
class StatusCheck(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class StatusCheckCreate(BaseModel):
    client_name: str

class TrainingRequest(BaseModel):
    model_type: str
    fairness_constraint: Optional[str] = None
    manipulation_budget: float = 1.0
    dataset_size: int = 1000
    inner_loop_steps: int = 10
    epochs: int = 100

# API Routes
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
    """Background training task"""
    try:
        training_jobs[job_id]['status'] = 'running'
        training_jobs[job_id]['logs'].append(f"Starting training: {request.model_type}")
        start_time = time.time()
        
        # Generate data
        training_jobs[job_id]['logs'].append(f"Generating dataset ({request.dataset_size} samples)...")
        X, y, protected_attr = generate_synthetic_data(n_samples=request.dataset_size, n_features=10, random_state=42)
        
        # Split
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        protected_train, protected_test = protected_attr[:split_idx], protected_attr[split_idx:]
        training_jobs[job_id]['logs'].append(f"Train: {len(X_train)}, Test: {len(X_test)}")
        
        # Train - all models now support fairness
        fairness_type = None if request.fairness_constraint == "none" else request.fairness_constraint
        fairness_weight = 0.1 if fairness_type else 0.0
        
        if request.model_type == "baseline":
            training_jobs[job_id]['logs'].append(f"Training Baseline (fairness={fairness_type or 'none'})...")
            model = BaselineClassifier(input_dim=10, model_type="neural", fairness_weight=fairness_weight)
            history = model.train(X_train, y_train, protected_attr=protected_train, epochs=request.epochs)
        elif request.model_type == "strategic":
            training_jobs[job_id]['logs'].append(f"Training Strategic (fairness={fairness_type or 'none'})...")
            model = StrategicClassifier(input_dim=10, manipulation_cost=0.1, fairness_weight=fairness_weight)
            history = model.train(X_train, y_train, protected_attr=protected_train, epochs=request.epochs, manipulation_budget=request.manipulation_budget, inner_steps=request.inner_loop_steps)
        elif request.model_type == "stackelberg":
            training_jobs[job_id]['logs'].append(f"Training Stackelberg (fairness={fairness_type or 'none'})...")
            model = StackelbergClassifier(input_dim=10, manipulation_cost=0.1, fairness_type=fairness_type, fairness_weight=fairness_weight)
            history = model.train(X_train, y_train, protected_attr=protected_train, epochs=request.epochs, manipulation_budget=request.manipulation_budget, inner_steps=request.inner_loop_steps)
        else:
            raise ValueError(f"Unknown model: {request.model_type}")
        
        # Evaluate
        training_jobs[job_id]['logs'].append("Evaluating...")
        y_pred = model.predict(X_test)
        test_accuracy = np.mean((y_pred > 0.5) == y_test)
        fairness_metrics = compute_fairness_metrics(y_test, y_pred, protected_test)
        
        # Robustness
        training_jobs[job_id]['logs'].append("Testing robustness...")
        X_manipulated, _ = simulate_strategic_manipulation(X_test, y_pred, manipulation_budget=request.manipulation_budget)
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
        training_jobs[job_id]['logs'].append(f"Done! Acc: {test_accuracy:.4f}, Robust: {robust_accuracy:.4f}, Time: {training_time:.2f}s")
        
    except Exception as e:
        logging.error(f"Training failed for {job_id}: {str(e)}")
        training_jobs[job_id]['status'] = 'failed'
        training_jobs[job_id]['logs'].append(f"Error: {str(e)}")

@api_router.post("/train")
async def start_training(request: TrainingRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    training_jobs[job_id] = {
        'job_id': job_id,
        'status': 'initialized',
        'progress': 0.0,
        'current_epoch': 0,
        'total_epochs': request.epochs,
        'logs': [],
        'created_at': datetime.now(timezone.utc).isoformat()
    }
    background_tasks.add_task(train_model_background, job_id, request)
    return {"job_id": job_id, "status": "Training started"}

@api_router.get("/training-status/{job_id}")
async def get_training_status(job_id: str):
    if job_id not in training_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return training_jobs[job_id]

@api_router.get("/results/{job_id}")
async def get_results(job_id: str):
    if job_id not in training_results:
        raise HTTPException(status_code=404, detail="Results not found")
    return training_results[job_id]

@api_router.get("/models")
async def list_trained_models():
    models = []
    for job_id, result in training_results.items():
        models.append({
            'job_id': job_id,
            'model_type': result['model_type'],
            'accuracy': result['accuracy'],
            'training_time': result['training_time'],
            'created_at': training_jobs[job_id]['created_at']
        })
    return models

@api_router.post("/compare-models")
async def compare_models(job_ids: List[str]):
    if not job_ids:
        raise HTTPException(status_code=400, detail="No job IDs provided")
    
    comparison_data = {}
    histories = {}
    fairness_data = {}
    
    for job_id in job_ids:
        if job_id not in training_results:
            continue
        result = training_results[job_id]
        model_type = result['model_type']
        comparison_data[model_type] = {
            'accuracy': result['accuracy'],
            'fairness_score': 1.0 - result['fairness_metrics'].get('demographic_parity_difference', 0),
            'robustness': result['robust_accuracy'],
            'training_time': result['training_time']
        }
        histories[model_type] = result['history']
        fairness_data[model_type] = result['fairness_metrics']
    
    # Generate visualizations
    training_curves_img = plot_training_curves(histories)
    fairness_img = plot_fairness_comparison(fairness_data)
    comparison_table_img = plot_model_comparison_table(comparison_data)
    
    return {
        'comparison_data': comparison_data,
        'visualizations': {
            'training_curves': training_curves_img,
            'fairness_comparison': fairness_img,
            'comparison_table': comparison_table_img
        }
    }

# Include router
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
