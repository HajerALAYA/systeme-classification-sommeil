# backend/src/utils/config.py
import os
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    # Chemins de données
    DATA_PATH: Path = Path("data/sleep-edf-78")
    SAVE_PATH: Path = Path("data/processed")
    MODEL_PATH: Path = Path("models")
    
    # Paramètres de prétraitement
    SAMPLING_RATE: int = 100
    EPOCH_DURATION: int = 30  # secondes
    SIGNAL_CHANNELS: dict = {
        'eeg': ['Fpz-Cz', 'Pz-Oz'],
        'eog': ['EOG horizontal'],
        'emg': ['EMG']
    }
    
    # Paramètres LCS
    LCS_WINDOW_SIZE: int = 5  # époques
    MIN_SEQUENCE_LENGTH: int = 3
    
    # Paramètres de modèle
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    
config = Config()