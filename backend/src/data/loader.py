# backend/src/data/loader.py
import pyedflib
import numpy as np
import pandas as pd
from pathlib import Path
import warnings

class SleepEDFLoader:
    """Chargeur spécialisé pour Sleep EDF Database Expanded"""
    
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.recordings = self._discover_recordings()
        
    def _discover_recordings(self):
        """Découverte automatique des enregistrements"""
        recordings = []
        for file in self.data_path.rglob("*.edf"):
            if file.stem.endswith('PSG'):
                recordings.append({
                    'psg_path': file,
                    'hypnogram_path': file.parent / file.stem.replace('PSG', 'Hypnogram')
                })
        return recordings
    
    def load_recording(self, recording_id):
        """Charge un enregistrement spécifique"""
        rec = self.recordings[recording_id]
        
        # Chargement des signaux PSG
        with pyedflib.EdfReader(str(rec['psg_path'])) as f:
            signals = {}
            for i in range(f.signals_in_file):
                signal_label = f.getSignalLabel(i)
                signals[signal_label] = f.readSignal(i)
            
            # Métadonnées
            metadata = {
                'sample_rate': f.getSampleFrequency(0),
                'duration': f.getFileDuration(),
                'start_time': f.getStartdatetime(),
                'patient_id': f.getPatientCode()
            }
        
        # Chargement de l'hypnogramme
        hypnogram = self._load_hypnogram(rec['hypnogram_path'])
        
        return {
            'signals': signals,
            'metadata': metadata,
            'hypnogram': hypnogram
        }
    
    def _load_hypnogram(self, hyp_path):
        """Charge et parse l'hypnogramme"""
        # Implémentation selon le format des annotations
        pass