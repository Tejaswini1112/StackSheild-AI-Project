import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
import logging

logger = logging.getLogger(__name__)

class BaselineClassifier:
    """Naive baseline classifier - Logistic Regression or small NN"""
    
    def __init__(self, input_dim: int, model_type: str = "logistic", fairness_weight: float = 0.0):
        self.input_dim = input_dim
        self.model_type = model_type
        self.fairness_weight = fairness_weight
        
        if model_type == "logistic":
            self.model = LogisticRegression(max_iter=1000, random_state=42)
        else:  # neural network
            self.model = nn.Sequential(
                nn.Linear(input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
                nn.Sigmoid()
            )
            self.optimizer = None
        
    def train(self, X: np.ndarray, y: np.ndarray, protected_attr: np.ndarray = None, epochs: int = 100) -> Dict:
        """Train the baseline model"""
        history = {'loss': [], 'accuracy': [], 'fairness_gap': []}
        
        if self.model_type == "logistic":
            self.model.fit(X, y)
            y_pred = self.model.predict(X)
            accuracy = np.mean(y_pred == y)
            history['accuracy'].append(float(accuracy))
            
            # Compute fairness gap
            if protected_attr is not None:
                group_0_acc = np.mean(y_pred[protected_attr == 0] == y[protected_attr == 0])
                group_1_acc = np.mean(y_pred[protected_attr == 1] == y[protected_attr == 1])
                fairness_gap = abs(group_0_acc - group_1_acc)
                history['fairness_gap'].append(float(fairness_gap))
            
            logger.info(f"Baseline training complete. Accuracy: {accuracy:.4f}")
        else:
            X_tensor = torch.FloatTensor(X)
            y_tensor = torch.FloatTensor(y).reshape(-1, 1)
            protected_tensor = torch.FloatTensor(protected_attr).reshape(-1, 1) if protected_attr is not None else None
            
            self.optimizer = optim.Adam(self.model.parameters(), lr=0.01)
            criterion = nn.BCELoss()
            
            for epoch in range(epochs):
                self.optimizer.zero_grad()
                outputs = self.model(X_tensor)
                loss = criterion(outputs, y_tensor)
                
                # Add fairness penalty if enabled
                if self.fairness_weight > 0 and protected_tensor is not None:
                    group_0_mask = (protected_tensor == 0).float()
                    group_1_mask = (protected_tensor == 1).float()
                    rate_0 = (outputs * group_0_mask).sum() / (group_0_mask.sum() + 1e-8)
                    rate_1 = (outputs * group_1_mask).sum() / (group_1_mask.sum() + 1e-8)
                    fairness_loss = torch.abs(rate_0 - rate_1)
                    loss = loss + self.fairness_weight * fairness_loss
                
                loss.backward()
                self.optimizer.step()
                
                with torch.no_grad():
                    predictions = (outputs > 0.5).float()
                    accuracy = (predictions == y_tensor).float().mean()
                    
                    # Track fairness gap
                    if protected_tensor is not None:
                        group_0_preds = predictions[protected_tensor[:, 0] == 0]
                        group_1_preds = predictions[protected_tensor[:, 0] == 1]
                        group_0_labels = y_tensor[protected_tensor[:, 0] == 0]
                        group_1_labels = y_tensor[protected_tensor[:, 0] == 1]
                        
                        if len(group_0_preds) > 0 and len(group_1_preds) > 0:
                            acc_0 = (group_0_preds == group_0_labels).float().mean()
                            acc_1 = (group_1_preds == group_1_labels).float().mean()
                            fairness_gap = float(torch.abs(acc_0 - acc_1).item())
                            history['fairness_gap'].append(fairness_gap)
                        else:
                            history['fairness_gap'].append(0.0)
                    else:
                        history['fairness_gap'].append(0.0)
                
                history['loss'].append(float(loss.item()))
                history['accuracy'].append(float(accuracy.item()))
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Accuracy: {accuracy.item():.4f}")
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the baseline model"""
        if self.model_type == "logistic":
            return self.model.predict_proba(X)[:, 1]
        else:
            X_tensor = torch.FloatTensor(X)
            with torch.no_grad():
                outputs = self.model(X_tensor)
            return outputs.numpy().flatten()


class StrategicClassifier:
    """Strategic classifier with inner optimization loop for agent best-response"""
    
    def __init__(self, input_dim: int, manipulation_cost: float = 0.1, fairness_weight: float = 0.0):
        self.input_dim = input_dim
        self.manipulation_cost = manipulation_cost
        self.fairness_weight = fairness_weight
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        self.optimizer = None
    
    def agent_best_response(self, X: torch.Tensor, manipulation_budget: float = 1.0, 
                           inner_steps: int = 10) -> torch.Tensor:
        """Simulate agent's best response given current classifier"""
        X_manipulated = X.clone().requires_grad_(True)
        
        # Inner optimization: agent tries to improve their score
        inner_optimizer = optim.SGD([X_manipulated], lr=0.1)
        
        for _ in range(inner_steps):
            inner_optimizer.zero_grad()
            predictions = self.model(X_manipulated)
            
            # Agent wants to maximize score while minimizing manipulation cost
            manipulation_penalty = self.manipulation_cost * torch.sum((X_manipulated - X) ** 2, dim=1, keepdim=True)
            agent_utility = predictions - manipulation_penalty
            
            loss = -agent_utility.mean()  # Maximize utility
            loss.backward()
            inner_optimizer.step()
            
            # Constrain manipulation within budget
            with torch.no_grad():
                delta = X_manipulated - X
                delta_norm = torch.norm(delta, dim=1, keepdim=True)
                delta = delta * torch.clamp(manipulation_budget / (delta_norm + 1e-8), max=1.0)
                X_manipulated.data = X + delta
        
        return X_manipulated.detach()
    
    def train(self, X: np.ndarray, y: np.ndarray, protected_attr: np.ndarray = None,
             epochs: int = 100, manipulation_budget: float = 1.0, inner_steps: int = 5) -> Dict:
        """Train with strategic agent simulation"""
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y).reshape(-1, 1)
        protected_tensor = torch.FloatTensor(protected_attr).reshape(-1, 1) if protected_attr is not None else None
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.BCELoss()
        
        history = {'loss': [], 'accuracy': [], 'fairness_gap': []}
        
        for epoch in range(epochs):
            # Simulate agent strategic behavior
            X_strategic = self.agent_best_response(X_tensor, manipulation_budget, inner_steps)
            
            # Train on strategically manipulated data
            self.optimizer.zero_grad()
            outputs = self.model(X_strategic)
            loss = criterion(outputs, y_tensor)
            
            # Add fairness penalty if enabled
            if self.fairness_weight > 0 and protected_tensor is not None:
                group_0_mask = (protected_tensor == 0).float()
                group_1_mask = (protected_tensor == 1).float()
                rate_0 = (outputs * group_0_mask).sum() / (group_0_mask.sum() + 1e-8)
                rate_1 = (outputs * group_1_mask).sum() / (group_1_mask.sum() + 1e-8)
                fairness_loss = torch.abs(rate_0 - rate_1)
                loss = loss + self.fairness_weight * fairness_loss
            
            loss.backward()
            self.optimizer.step()
            
            with torch.no_grad():
                predictions = (outputs > 0.5).float()
                accuracy = (predictions == y_tensor).float().mean()
                
                # Track fairness gap
                if protected_tensor is not None:
                    group_0_preds = predictions[protected_tensor[:, 0] == 0]
                    group_1_preds = predictions[protected_tensor[:, 0] == 1]
                    group_0_labels = y_tensor[protected_tensor[:, 0] == 0]
                    group_1_labels = y_tensor[protected_tensor[:, 0] == 1]
                    
                    if len(group_0_preds) > 0 and len(group_1_preds) > 0:
                        acc_0 = (group_0_preds == group_0_labels).float().mean()
                        acc_1 = (group_1_preds == group_1_labels).float().mean()
                        fairness_gap = float(torch.abs(acc_0 - acc_1).item())
                        history['fairness_gap'].append(fairness_gap)
                    else:
                        history['fairness_gap'].append(0.0)
                else:
                    history['fairness_gap'].append(0.0)
            
            history['loss'].append(float(loss.item()))
            history['accuracy'].append(float(accuracy.item()))
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Strategic Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Accuracy: {accuracy.item():.4f}")
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the strategic model"""
        X_tensor = torch.FloatTensor(X)
        with torch.no_grad():
            outputs = self.model(X_tensor)
        return outputs.numpy().flatten()


class StackelbergClassifier:
    """Stackelberg equilibrium model with bilevel optimization and fairness constraints"""
    
    def __init__(self, input_dim: int, manipulation_cost: float = 0.1, 
                 fairness_type: Optional[str] = None, fairness_weight: float = 0.1):
        self.input_dim = input_dim
        self.manipulation_cost = manipulation_cost
        self.fairness_type = fairness_type
        self.fairness_weight = fairness_weight
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        self.optimizer = None
    
    def agent_equilibrium_response(self, X: torch.Tensor, manipulation_budget: float = 1.0,
                                  inner_steps: int = 15) -> torch.Tensor:
        """Compute agent's equilibrium response using implicit differentiation"""
        X_manipulated = X.clone().requires_grad_(True)
        
        # Inner loop: Find agent's best response at equilibrium
        inner_optimizer = optim.Adam([X_manipulated], lr=0.05)
        
        for step in range(inner_steps):
            inner_optimizer.zero_grad()
            predictions = self.model(X_manipulated)
            
            # Agent's utility: higher prediction - manipulation cost
            manipulation_cost = self.manipulation_cost * torch.sum((X_manipulated - X) ** 2, dim=1, keepdim=True)
            agent_utility = predictions - manipulation_cost
            
            loss = -agent_utility.mean()
            loss.backward(retain_graph=(step < inner_steps - 1))
            inner_optimizer.step()
            
            # Constrain within budget
            with torch.no_grad():
                delta = X_manipulated - X
                delta_norm = torch.norm(delta, dim=1, keepdim=True)
                delta = delta * torch.clamp(manipulation_budget / (delta_norm + 1e-8), max=1.0)
                X_manipulated.data = X + delta
        
        return X_manipulated.detach()
    
    def compute_fairness_loss(self, predictions: torch.Tensor, protected_attr: torch.Tensor) -> torch.Tensor:
        """Compute fairness penalty based on demographic parity or equal opportunity"""
        if self.fairness_type is None:
            return torch.tensor(0.0)
        
        # Split by protected attribute (e.g., 0 or 1)
        group_0_mask = (protected_attr == 0).float()
        group_1_mask = (protected_attr == 1).float()
        
        if self.fairness_type == "demographic_parity":
            # Equal positive prediction rates across groups
            positive_rate_0 = (predictions * group_0_mask).sum() / (group_0_mask.sum() + 1e-8)
            positive_rate_1 = (predictions * group_1_mask).sum() / (group_1_mask.sum() + 1e-8)
            fairness_loss = torch.abs(positive_rate_0 - positive_rate_1)
        
        elif self.fairness_type == "equal_opportunity":
            # Equal true positive rates across groups (simplified)
            fairness_loss = torch.abs(
                (predictions * group_0_mask).mean() - (predictions * group_1_mask).mean()
            )
        else:
            fairness_loss = torch.tensor(0.0)
        
        return fairness_loss
    
    def train(self, X: np.ndarray, y: np.ndarray, protected_attr: Optional[np.ndarray] = None,
             epochs: int = 150, manipulation_budget: float = 1.0, inner_steps: int = 10) -> Dict:
        """Train using bilevel optimization (Stackelberg equilibrium)"""
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y).reshape(-1, 1)
        
        if protected_attr is not None:
            protected_tensor = torch.FloatTensor(protected_attr).reshape(-1, 1)
        else:
            protected_tensor = torch.zeros_like(y_tensor)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0005)
        criterion = nn.BCELoss()
        
        history = {'loss': [], 'accuracy': [], 'fairness_loss': []}
        
        for epoch in range(epochs):
            # Outer loop: Leader (classifier) anticipates follower response
            X_equilibrium = self.agent_equilibrium_response(X_tensor, manipulation_budget, inner_steps)
            
            # Leader optimizes knowing agents will respond strategically
            self.optimizer.zero_grad()
            outputs = self.model(X_equilibrium)
            
            # Classification loss
            classification_loss = criterion(outputs, y_tensor)
            
            # Fairness constraint
            fairness_loss = self.compute_fairness_loss(outputs, protected_tensor)
            
            # Combined loss
            total_loss = classification_loss + self.fairness_weight * fairness_loss
            
            total_loss.backward()
            self.optimizer.step()
            
            with torch.no_grad():
                predictions = (outputs > 0.5).float()
                accuracy = (predictions == y_tensor).float().mean()
            
            history['loss'].append(float(classification_loss.item()))
            history['accuracy'].append(float(accuracy.item()))
            history['fairness_loss'].append(float(fairness_loss.item()))
            
            if (epoch + 1) % 15 == 0:
                logger.info(f"Stackelberg Epoch {epoch+1}/{epochs}, Loss: {classification_loss.item():.4f}, "
                          f"Accuracy: {accuracy.item():.4f}, Fairness: {fairness_loss.item():.4f}")
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the Stackelberg model"""
        X_tensor = torch.FloatTensor(X)
        with torch.no_grad():
            outputs = self.model(X_tensor)
        return outputs.numpy().flatten()
