# backend/src/features/feature_extractor.py
import numpy as np
from scipy import stats, signal
from scipy.integrate import simps
from typing import Dict, List
import pywt

class FeatureExtractor:
    """Extraction complète des caractéristiques pour chaque canal"""
    
    def __init__(self, sampling_rate=100):
        self.sampling_rate = sampling_rate
        self.epoch_duration = 30
        self.samples_per_epoch = sampling_rate * self.epoch_duration
        
    def extract_all_features(self, epochs: Dict) -> np.ndarray:
        """Extrait toutes les caractéristiques pour toutes les époques"""
        all_features = []
        
        for epoch_idx in range(len(epochs[next(iter(epochs.keys()))])):
            epoch_features = []
            
            # Caractéristiques par canal
            for channel_name in ['Fpz-Cz', 'Pz-Oz', 'EOG horizontal', 'EMG']:
                if channel_name in epochs:
                    signal_data = epochs[channel_name][epoch_idx]
                    channel_features = self.extract_channel_features(
                        signal_data, 
                        channel_name
                    )
                    epoch_features.extend(channel_features)
            
            # Caractéristiques croisées entre canaux
            cross_features = self.extract_cross_channel_features(epochs, epoch_idx)
            epoch_features.extend(cross_features)
            
            all_features.append(epoch_features)
        
        return np.array(all_features)
    
    def extract_channel_features(self, signal_data: np.ndarray, 
                                channel_type: str) -> List[float]:
        """Extrait les caractéristiques pour un canal spécifique"""
        features = []
        
        # 1. Caractéristiques temporelles
        features.extend(self._time_domain_features(signal_data))
        
        # 2. Caractéristiques fréquentielles
        features.extend(self._frequency_domain_features(signal_data))
        
        # 3. Caractéristiques temps-fréquence (ondelettes)
        features.extend(self._wavelet_features(signal_data))
        
        # 4. Caractéristiques non-linéaires
        features.extend(self._nonlinear_features(signal_data))
        
        # 5. Caractéristiques spécifiques au type de canal
        if 'eeg' in channel_type.lower():
            features.extend(self._eeg_specific_features(signal_data))
        elif 'eog' in channel_type.lower():
            features.extend(self._eog_specific_features(signal_data))
        elif 'emg' in channel_type.lower():
            features.extend(self._emg_specific_features(signal_data))
        
        return features
    
    def _time_domain_features(self, data: np.ndarray) -> List[float]:
        """Caractéristiques du domaine temporel"""
        features = []
        
        # Statistiques de base
        features.append(np.mean(data))
        features.append(np.std(data))
        features.append(np.var(data))
        features.append(stats.skew(data))
        features.append(stats.kurtosis(data))
        
        # Amplitude
        features.append(np.max(data) - np.min(data))
        features.append(np.percentile(data, 75) - np.percentile(data, 25))
        
        # Caractéristiques du signal
        zero_crossings = np.sum(np.diff(np.sign(data)) != 0)
        features.append(zero_crossings)
        
        # Hjorth parameters
        features.append(np.var(data))  # Activity
        features.append(np.std(np.diff(data)) / np.std(data))  # Mobility
        features.append(np.std(np.diff(np.diff(data))) / np.std(np.diff(data)) / 
                       np.std(np.diff(data)) * np.std(data))  # Complexity
        
        return features
    
    def _frequency_domain_features(self, data: np.ndarray) -> List[float]:
        """Caractéristiques du domaine fréquentiel"""
        features = []
        
        # Calcul du PSD
        freqs, psd = signal.welch(data, fs=self.sampling_rate, 
                                 nperseg=256)
        
        # Puissance dans les bandes spécifiques
        band_limits = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 12),
            'sigma': (12, 16),
            'beta': (16, 30),
            'gamma': (30, 45)
        }
        
        total_power = simps(psd, freqs)
        
        for band_name, (low, high) in band_limits.items():
            idx_band = np.logical_and(freqs >= low, freqs <= high)
            band_power = simps(psd[idx_band], freqs[idx_band])
            
            # Puissance absolue et relative
            features.append(band_power)
            features.append(band_power / total_power if total_power > 0 else 0)
        
        # Fréquence médiane et pic
        features.append(freqs[np.argmax(psd)])  # Fréquence dominante
        features.append(np.sum(freqs * psd) / total_power if total_power > 0 else 0)  # Fréquence moyenne
        
        # Entropie spectrale
        psd_norm = psd / np.sum(psd) if np.sum(psd) > 0 else psd
        spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-10))
        features.append(spectral_entropy)
        
        return features
    
    def _wavelet_features(self, data: np.ndarray, wavelet='db4', 
                         level=4) -> List[float]:
        """Caractéristiques par ondelettes"""
        features = []
        
        # Décomposition en ondelettes
        coeffs = pywt.wavedec(data, wavelet, level=level)
        
        for i, coeff in enumerate(coeffs):
            if len(coeff) > 0:
                features.append(np.mean(coeff))
                features.append(np.std(coeff))
                features.append(np.var(coeff))
                features.append(np.sum(coeff**2))  # Énergie
        
        # Ratios d'énergie entre niveaux
        if len(coeffs) >= 2:
            energy_ratio = np.sum(coeffs[0]**2) / np.sum(coeffs[1]**2) if np.sum(coeffs[1]**2) > 0 else 0
            features.append(energy_ratio)
        
        return features
    
    def _nonlinear_features(self, data: np.ndarray) -> List[float]:
        """Caractéristiques non-linéaires"""
        features = []
        
        # Entropie approximative
        features.append(self._approximate_entropy(data, m=2, r=0.2*np.std(data)))
        
        # Entropie d'échantillon
        features.append(self._sample_entropy(data, m=2, r=0.2*np.std(data)))
        
        # Détrended Fluctuation Analysis (DFA)
        features.append(self._dfa(data))
        
        return features
    
    def _approximate_entropy(self, data, m, r):
        """Calcule l'entropie approximative"""
        # Implémentation simplifiée
        N = len(data)
        
        def _phi(m):
            patterns = []
            for i in range(N - m + 1):
                pattern = data[i:i + m]
                patterns.append(pattern)
            
            patterns = np.array(patterns)
            C = np.sum(np.max(np.abs(patterns[:, np.newaxis] - patterns), axis=2) <= r)
            return np.log(C / (N - m + 1)) if C > 0 else 0
        
        return _phi(m) - _phi(m + 1)
    
    def _sample_entropy(self, data, m, r):
        """Calcule l'entropie d'échantillon"""
        N = len(data)
        
        def _count_matches(m):
            patterns = []
            for i in range(N - m + 1):
                patterns.append(data[i:i + m])
            
            patterns = np.array(patterns)
            distances = np.max(np.abs(patterns[:, np.newaxis] - patterns), axis=2)
            np.fill_diagonal(distances, np.inf)
            return np.sum(distances <= r)
        
        A = _count_matches(m + 1)
        B = _count_matches(m)
        
        return -np.log(A / B) if A > 0 and B > 0 else 0
    
    def _dfa(self, data):
        """Analyse de fluctuation sans tendance"""
        # Implémentation simplifiée
        N = len(data)
        y = np.cumsum(data - np.mean(data))
        
        scales = [10, 20, 50, 100]
        flucts = []
        
        for scale in scales:
            if scale <= N:
                n_segments = N // scale
                F = []
                
                for v in range(n_segments):
                    idx = range(v * scale, (v + 1) * scale)
                    x = np.arange(scale)
                    coeff = np.polyfit(x, y[idx], 1)
                    y_fit = np.polyval(coeff, x)
                    F.append(np.sqrt(np.mean((y[idx] - y_fit)**2)))
                
                flucts.append(np.mean(F))
        
        # Retourne l'exposant alpha approximatif
        if len(flucts) >= 2:
            coeff = np.polyfit(np.log(scales[:len(flucts)]), 
                              np.log(flucts), 1)
            return coeff[0]
        return 0
    
    def extract_cross_channel_features(self, epochs: Dict, 
                                      epoch_idx: int) -> List[float]:
        """Caractéristiques entre différents canaux"""
        features = []
        
        # Liste des canaux disponibles
        channels = list(epochs.keys())
        
        # Calcul des corrélations entre paires de canaux
        for i in range(len(channels)):
            for j in range(i + 1, len(channels)):
                sig1 = epochs[channels[i]][epoch_idx]
                sig2 = epochs[channels[j]][epoch_idx]
                
                # Corrélation de Pearson
                if len(sig1) == len(sig2):
                    corr = np.corrcoef(sig1, sig2)[0, 1]
                    features.append(corr)
                    
                    # Cohérence spectrale
                    f, Cxy = signal.coherence(sig1, sig2, 
                                             fs=self.sampling_rate)
                    features.append(np.mean(Cxy))
        
        return features