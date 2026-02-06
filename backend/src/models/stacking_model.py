# backend/src/models/stacking_model.py
import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
import joblib

class SleepStageStackingClassifier:
    """Classificateur par stacking pour les stades de sommeil"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.base_models = self._initialize_base_models()
        self.meta_model = self._initialize_meta_model()
        self.is_fitted = False
        
    def _initialize_base_models(self):
        """Initialise les modèles de base"""
        return {
            'rf': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            ),
            'xgb': XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                n_jobs=-1,
                use_label_encoder=False,
                eval_metric='mlogloss'
            ),
            'lgbm': LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            ),
            'svm': SVC(
                kernel='rbf',
                C=1.0,
                probability=True,
                random_state=self.random_state,
                class_weight='balanced'
            ),
            'mlp': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                max_iter=500,
                random_state=self.random_state,
                early_stopping=True
            )
        }
    
    def _initialize_meta_model(self):
        """Initialise le méta-modèle"""
        return LogisticRegression(
            multi_class='multinomial',
            solver='lbfgs',
            max_iter=1000,
            random_state=self.random_state,
            class_weight='balanced'
        )
    
    def fit(self, X, y, n_folds=5):
        """Entraîne le modèle par stacking avec validation croisée"""
        n_samples = X.shape[0]
        
        # Initialisation des prédictions hors-fold
        base_predictions = np.zeros((n_samples, len(self.base_models)))
        base_probabilities = np.zeros((n_samples, len(np.unique(y)) * len(self.base_models)))
        
        # Validation croisée stratifiée
        skf = StratifiedKFold(n_splits=n_folds, 
                            shuffle=True, 
                            random_state=self.random_state)
        
        print("Entraînement des modèles de base...")
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Entraînement de chaque modèle de base
            for model_idx, (name, model) in enumerate(self.base_models.items()):
                print(f"  Fold {fold_idx+1}/{n_folds} - Modèle {name}")
                
                model.fit(X_train, y_train)
                
                # Prédictions sur le set de validation
                y_pred = model.predict(X_val)
                y_proba = model.predict_proba(X_val)
                
                # Stockage des prédictions
                base_predictions[val_idx, model_idx] = y_pred
                
                # Stockage des probabilités
                start_idx = model_idx * y_proba.shape[1]
                end_idx = start_idx + y_proba.shape[1]
                base_probabilities[val_idx, start_idx:end_idx] = y_proba
        
        # Entraînement final des modèles de base sur tout le dataset
        print("\nEntraînement final des modèles de base...")
        for name, model in self.base_models.items():
            model.fit(X, y)
        
        # Préparation des features pour le méta-modèle
        meta_features = np.hstack([
            base_predictions,
            base_probabilities,
            X  # Features originales
        ])
        
        # Entraînement du méta-modèle
        print("Entraînement du méta-modèle...")
        self.meta_model.fit(meta_features, y)
        
        self.is_fitted = True
        print("Stacking model training completed!")
        
        return self
    
    def predict(self, X):
        """Prédiction avec le modèle de stacking"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Prédictions des modèles de base
        base_preds = []
        base_probas = []
        
        for name, model in self.base_models.items():
            pred = model.predict(X)
            proba = model.predict_proba(X)
            
            base_preds.append(pred)
            base_probas.append(proba)
        
        base_preds = np.column_stack(base_preds)
        base_probas = np.hstack(base_probas)
        
        # Features pour le méta-modèle
        meta_features = np.hstack([
            base_preds,
            base_probas,
            X
        ])
        
        # Prédiction finale
        return self.meta_model.predict(meta_features)
    
    def predict_proba(self, X):
        """Probabilités de prédiction"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        base_preds = []
        base_probas = []
        
        for name, model in self.base_models.items():
            pred = model.predict(X)
            proba = model.predict_proba(X)
            
            base_preds.append(pred)
            base_probas.append(proba)
        
        base_preds = np.column_stack(base_preds)
        base_probas = np.hstack(base_probas)
        
        meta_features = np.hstack([
            base_preds,
            base_probas,
            X
        ])
        
        return self.meta_model.predict_proba(meta_features)
    
    def save(self, path):
        """Sauvegarde le modèle"""
        model_data = {
            'base_models': self.base_models,
            'meta_model': self.meta_model,
            'is_fitted': self.is_fitted
        }
        joblib.dump(model_data, path)
    
    def load(self, path):
        """Charge le modèle"""
        model_data = joblib.load(path)
        self.base_models = model_data['base_models']
        self.meta_model = model_data['meta_model']
        self.is_fitted = model_data['is_fitted']
        return self