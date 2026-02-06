# backend/src/data/preprocessor.py
import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt
import pyedflib
from typing import Dict, List, Tuple
import numpy as np

class PSGPreprocessor:
    """Prétraitement des signaux polysomnographiques"""
    
    def __init__(self, sampling_rate=100):
        self.sampling_rate = sampling_rate
        self.epoch_duration = 30  # secondes
        self.epoch_samples = sampling_rate * self.epoch_duration
        
        # Définition des bandes de fréquence
        self.frequency_bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 12),
            'sigma': (12, 16),
            'beta': (16, 30),
            'gamma': (30, 45)
        }
        
    def preprocess_recording(self, recording: Dict) -> Dict:
        """Prétraitement complet d'un enregistrement"""
        
        # Extraction des canaux
        signals = recording['signals']
        
        # 1. Filtrage pour chaque canal
        filtered_signals = {}
        for channel_name, signal_data in signals.items():
            # Filtre passe-bande 0.3-45 Hz
            filtered = self.bandpass_filter(
                signal_data, 
                lowcut=0.3, 
                highcut=45
            )
            
            # Notch filter 50/60 Hz (réduction des interférences)
            filtered = self.notch_filter(filtered, freq=50)
            
            filtered_signals[channel_name] = filtered
        
        # 2. Segmentation en époques
        epochs = self.segment_into_epochs(filtered_signals)
        
        # 3. Normalisation
        normalized_epochs = self.normalize_epochs(epochs)
        
        # 4. Alignement avec l'hypnogramme
        aligned_data = self.align_with_hypnogram(
            normalized_epochs, 
            recording['hypnogram']
        )
        
        return aligned_data
    
    def bandpass_filter(self, data: np.ndarray, 
                       lowcut: float, highcut: float) -> np.ndarray:
        """Filtre passe-bande Butterworth"""
        nyquist = 0.5 * self.sampling_rate
        low = lowcut / nyquist
        high = highcut / nyquist
        
        if low <= 0:
            # Filtre passe-haut uniquement
            b, a = butter(4, high, btype='low')
        elif high >= 1:
            # Filtre passe-bas uniquement
            b, a = butter(4, low, btype='high')
        else:
            b, a = butter(4, [low, high], btype='band')
        
        return filtfilt(b, a, data)
    
    def notch_filter(self, data: np.ndarray, freq: float) -> np.ndarray:
        """Filtre coupe-bande pour les interférences réseau"""
        nyquist = 0.5 * self.sampling_rate
        freq_norm = freq / nyquist
        
        # Création du filtre notch
        b, a = signal.iirnotch(freq_norm, 30)
        return filtfilt(b, a, data)
    
    def segment_into_epochs(self, signals: Dict[str, np.ndarray]) -> Dict:
        """Segmente les signaux en époques de 30 secondes"""
        epochs = {}
        
        for channel_name, signal_data in signals.items():
            n_samples = len(signal_data)
            n_epochs = n_samples // self.epoch_samples
            
            # Redimensionner en époques
            epoch_data = signal_data[:n_epochs * self.epoch_samples]
            epoch_data = epoch_data.reshape(n_epochs, self.epoch_samples)
            
            epochs[channel_name] = epoch_data
        
        return epochs
    
    def normalize_epochs(self, epochs: Dict) -> Dict:
        """Normalisation z-score par canal et par époque"""
        normalized = {}
        
        for channel_name, epoch_data in epochs.items():
            # Calcul des statistiques par époque
            means = np.mean(epoch_data, axis=1, keepdims=True)
            stds = np.std(epoch_data, axis=1, keepdims=True)
            
            # Éviter la division par zéro
            stds[stds < 1e-6] = 1
            
            # Normalisation
            normalized[channel_name] = (epoch_data - means) / stds
        
        return normalized
    
    def align_with_hypnogram(self, epochs: Dict, hypnogram: np.ndarray) -> Dict:
        """Aligne les époques avec les labels d'hypnogramme"""
        # S'assurer que les longueurs correspondent
        min_length = min(len(hypnogram), 
                        len(next(iter(epochs.values()))))
        
        aligned_epochs = {}
        for channel_name, epoch_data in epochs.items():
            aligned_epochs[channel_name] = epoch_data[:min_length]
        
        aligned_hypnogram = hypnogram[:min_length]
        
        return {
            'epochs': aligned_epochs,
            'labels': aligned_hypnogram,
            'epoch_count': min_length
        }