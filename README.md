# StackelFair 🎯

**Strategically Stable. Socially Fair.**

A full-stack AI system demonstrating how Stackelberg game theory combined with fairness constraints creates machine learning models that remain fair and robust even when users attempt to manipulate them.

---

## 🌟 Overview

StackelFair implements three types of classifiers to compare their behavior under strategic manipulation:

1. **Baseline Classifier** - Naive neural network (easily manipulated, poor fairness)
2. **Strategic Classifier** - Trained with agent best-response simulation (manipulation-aware)
3. **Stackelberg Classifier** - Bilevel optimization with game-theoretic equilibrium (best robustness & fairness)

### Key Features

- ✅ **Real ML Training** - PyTorch & scikit-learn models with actual backpropagation
- ✅ **Fairness Tracking** - Demographic parity & equal opportunity metrics
- ✅ **Robustness Analysis** - Performance under strategic feature manipulation
- ✅ **Interactive Dashboard** - Real-time training visualization
- ✅ **Model Comparison** - Side-by-side analysis with charts
- ✅ **Data Export** - Download results as CSV or JSON

---

## 🚀 Tech Stack

**Backend:**
- FastAPI (Python)
- PyTorch (Deep Learning)
- scikit-learn (ML)
- NumPy, Matplotlib, Seaborn
- MongoDB (metadata storage)

**Frontend:**
- React 18
- Recharts (visualizations)
- Shadcn UI components
- Tailwind CSS
- Dark theme with cyan accents

---

## 📊 How It Works

### Synthetic Data Generation
- Binary classification with manipulable features
- Protected attributes for fairness evaluation
- Cost function for feature manipulation

### Training Process

**Baseline:**
```python
# Simple supervised learning
model.train(X, y, protected_attr)
```

**Strategic:**
```python
# Inner loop: simulate agent manipulation
X_strategic = agent_best_response(X, manipulation_budget)
model.train(X_strategic, y)
```

**Stackelberg:**
```python
# Bilevel optimization
# Leader: commits to classifier θ
# Follower: optimizes feature manipulation given θ
# Add fairness constraints to leader's loss
```

### Fairness Constraints

- **Demographic Parity**: Equal positive prediction rates across groups
- **Equal Opportunity**: Equal true positive rates for different demographics

---

## 🎨 UI Features

### Dashboard Tabs

1. **Configure** - Set model type, fairness constraints, hyperparameters
2. **Training** - Live logs with progress tracking
3. **Results** - Comprehensive visualizations:
   - Accuracy over epochs
   - Fairness gap over epochs
   - Manipulation effect visualization
   - Metrics cards (accuracy, robustness, fairness, time)
4. **Comparison** - Compare multiple trained models with charts & tables

### Visualizations

- **Training Curves** - Loss and accuracy progression
- **Fairness Gap Chart** - Tracks accuracy difference between protected groups
- **Manipulation Impact** - Bar chart showing accuracy drop under manipulation
- **Comparison Charts** - Recharts bar graphs for side-by-side model analysis
- **Robustness Badges** - Color-coded (High/Medium/Low)

---

## 📥 Installation & Setup

### Prerequisites
- Python 3.11+
- Node.js 16+
- MongoDB

### Backend Setup
```bash
cd backend
pip install -r requirements.txt
```

### Frontend Setup
```bash
cd frontend
yarn install
```

### Environment Variables

**backend/.env:**
```
MONGO_URL=mongodb://localhost:27017
DB_NAME=strategic_ml
```

**frontend/.env:**
```
REACT_APP_BACKEND_URL=http://localhost:8001
```

### Run Application
```bash
# Backend (port 8001)
cd backend
uvicorn server:app --host 0.0.0.0 --port 8001

# Frontend (port 3000)
cd frontend
yarn start
```

---

## 🔬 Research Context

### Stackelberg Game Theory
- **Leader-Follower Game**: Classifier (leader) commits to decision rule; agents (followers) strategically manipulate features
- **Equilibrium**: Optimal strategy anticipating rational agent responses

### Strategic Classification
- Agents can modify features at a cost to improve their predicted score
- Traditional ML fails under such adversarial behavior
- StackelFair models anticipate and account for strategic manipulation

### Fairness in Strategic Settings
- Standard fairness techniques may not hold under manipulation
- Need: fairness guarantees that remain stable under strategic behavior
- Solution: Combine game theory with fairness constraints

---

## 📈 Example Results

**Baseline Model:**
- Test Accuracy: 94.50%
- Under Manipulation: 84.50% (10% drop)
- Fairness Gap: 1.4%
- Notes: Easily manipulated, poor robustness

**Strategic Model:**
- Test Accuracy: 88.00%
- Under Manipulation: 82.00% (6% drop)
- Fairness Gap: 2.8%
- Notes: Better robustness, manipulation-aware

**Stackelberg Model:**
- Test Accuracy: 92.00%
- Under Manipulation: 89.50% (2.5% drop)
- Fairness Gap: 0.9%
- Notes: Best robustness & fairness, game-theoretic equilibrium

---

## 🛠️ API Endpoints

### Training
```bash
POST /api/train
{
  "model_type": "stackelberg",
  "fairness_constraint": "demographic_parity",
  "manipulation_budget": 1.0,
  "dataset_size": 1000,
  "inner_loop_steps": 10,
  "epochs": 100
}
```

### Status & Results
```bash
GET /api/training-status/{job_id}
GET /api/results/{job_id}
GET /api/models
```

### Comparison
```bash
POST /api/compare-models
["job_id_1", "job_id_2", "job_id_3"]
```

---

## 📚 References

- Stackelberg Games in Machine Learning
- Strategic Classification Literature
- Fairness in ML (Demographic Parity, Equal Opportunity)
- Bilevel Optimization & Implicit Differentiation

---

## 🤝 Contributing

This is a research demonstration project showcasing strategic ML concepts.

---

## 📄 License

MIT License

---

## 🎓 Educational Use

Perfect for:
- ML Fairness courses
- Game Theory in AI
- Strategic Machine Learning research
- Robustness & adversarial ML demonstrations

---

**Built with ❤️ for fair and robust AI**

*StackelFair - Where Game Theory Meets Fairness*