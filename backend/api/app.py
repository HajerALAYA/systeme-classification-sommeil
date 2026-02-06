# backend/api/app.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import joblib
import tempfile
import os

from src.data.loader import SleepEDFLoader
from src.data.preprocessor import PSGPreprocessor
from src.features.feature_extractor import FeatureExtractor
from src.models.stacking_model import SleepStageStackingClassifier
from src.models.lcs_sequence import LCSSequenceAnalyzer

app = FastAPI(
    title="Sleep Stage Classification API",
    description="API pour la classification des stades de sommeil multicanal EEG/EOG/EMG",
    version="1.0.0"
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # À restreindre en production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modèles de données
class PatientInfo(BaseModel):
    patient_id: str
    age: int
    sex: str
    bmi: Optional[float] = None
    medical_history: Optional[List[str]] = []

class PredictionRequest(BaseModel):
    recording_id: str
    patient_info: Optional[PatientInfo] = None

class PredictionResult(BaseModel):
    recording_id: str
    predictions: List[int]
    probabilities: List[List[float]]
    stages: List[str]
    confidence_scores: List[float]
    sequence_analysis: dict
    metrics: Optional[dict] = None

# Chargement des modèles au démarrage
MODEL_PATH = "models/stacking_model.pkl"
FEATURE_EXTRACTOR_PATH = "models/feature_extractor.pkl"

try:
    # Charger le modèle de stacking
    stacking_model = SleepStageStackingClassifier()
    if os.path.exists(MODEL_PATH):
        stacking_model.load(MODEL_PATH)
    
    # Charger l'extracteur de caractéristiques
    feature_extractor = FeatureExtractor(sampling_rate=100)
    if os.path.exists(FEATURE_EXTRACTOR_PATH):
        feature_extractor = joblib.load(FEATURE_EXTRACTOR_PATH)
    
    # Initialiser les autres composants
    preprocessor = PSGPreprocessor(sampling_rate=100)
    lcs_analyzer = LCSSequenceAnalyzer()
    
    model_loaded = True
except Exception as e:
    print(f"Error loading models: {e}")
    model_loaded = False

@app.get("/")
async def root():
    return {
        "message": "Sleep Stage Classification API",
        "version": "1.0.0",
        "status": "ready" if model_loaded else "loading"
    }

@app.post("/predict", response_model=PredictionResult)
async def predict_sleep_stages(request: PredictionRequest):
    """
    Prédit les stades de sommeil pour un enregistrement donné
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # 1. Chargement de l'enregistrement
        loader = SleepEDFLoader("data/sleep-edf-78")
        recording = loader.load_recording(request.recording_id)
        
        # 2. Prétraitement
        preprocessed = preprocessor.preprocess_recording(recording)
        
        # 3. Extraction de caractéristiques
        features = feature_extractor.extract_all_features(
            preprocessed['epochs']
        )
        
        # 4. Prédiction
        predictions = stacking_model.predict(features)
        probabilities = stacking_model.predict_proba(features)
        
        # 5. Analyse de séquence avec LCS
        if 'labels' in preprocessed:
            true_labels = preprocessed['labels']
            sequence_analysis = lcs_analyzer.compute_sequence_similarity(
                predictions.tolist(),
                true_labels.tolist()
            )
            
            # Analyse des patterns
            pattern_analysis = lcs_analyzer.analyze_sleep_patterns(
                predictions.tolist()
            )
            sequence_analysis['pattern_analysis'] = pattern_analysis
        else:
            sequence_analysis = {}
        
        # 6. Calcul des scores de confiance
        confidence_scores = np.max(probabilities, axis=1).tolist()
        
        # 7. Conversion des codes en noms de stades
        stage_names = {
            0: "Wake",
            1: "N1",
            2: "N2",
            3: "N3",
            4: "REM"
        }
        stages = [stage_names[p] for p in predictions]
        
        return PredictionResult(
            recording_id=request.recording_id,
            predictions=predictions.tolist(),
            probabilities=probabilities.tolist(),
            stages=stages,
            confidence_scores=confidence_scores,
            sequence_analysis=sequence_analysis
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/upload")
async def predict_from_upload(file: UploadFile = File(...)):
    """
    Prédit les stades de sommeil à partir d'un fichier EDF uploadé
    """
    try:
        # Sauvegarde temporaire du fichier
        with tempfile.NamedTemporaryFile(delete=False, suffix='.edf') as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        # Traitement du fichier
        # ... implémentation similaire à la route /predict
        
        os.unlink(tmp_path)
        
        return {"message": "Processing uploaded file", "filename": file.filename}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/recordings")
async def list_recordings():
    """
    Liste les enregistrements disponibles
    """
    try:
        loader = SleepEDFLoader("data/sleep-edf-78")
        recordings = []
        
        for i, rec in enumerate(loader.recordings):
            recordings.append({
                "id": i,
                "psg_file": str(rec['psg_path']),
                "hypnogram_file": str(rec['hypnogram_path'])
            })
        
        return {"recordings": recordings}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """
    Endpoint de vérification de la santé de l'API
    """
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "timestamp": datetime.now().isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)