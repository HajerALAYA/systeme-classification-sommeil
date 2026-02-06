# backend/src/models/lcs_sequence.py
import numpy as np
from typing import List, Tuple

class LCSSequenceAnalyzer:
    """Analyse de séquence avec Longest Common Subsequence"""
    
    def __init__(self, window_size=5):
        self.window_size = window_size
        
    def find_lcs(self, seq1: List, seq2: List) -> Tuple[int, List]:
        """Implémentation dynamique de LCS"""
        m, n = len(seq1), len(seq2)
        
        # Initialisation de la matrice DP
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        # Remplissage de la matrice
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        # Reconstruction de la séquence
        lcs_length = dp[m][n]
        lcs_sequence = []
        
        i, j = m, n
        while i > 0 and j > 0:
            if seq1[i-1] == seq2[j-1]:
                lcs_sequence.append(seq1[i-1])
                i -= 1
                j -= 1
            elif dp[i-1][j] > dp[i][j-1]:
                i -= 1
            else:
                j -= 1
        
        return lcs_length, lcs_sequence[::-1]
    
    def compute_sequence_similarity(self, pred_seq: List, 
                                   true_seq: List) -> dict:
        """Calcule différentes mesures de similarité de séquence"""
        
        # Longueur LCS
        lcs_length, lcs_seq = self.find_lcs(pred_seq, true_seq)
        
        # Mesures de similarité
        precision = lcs_length / len(pred_seq) if len(pred_seq) > 0 else 0
        recall = lcs_length / len(true_seq) if len(true_seq) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # Similarité de Levenshtein (distance d'édition)
        edit_distance = self._levenshtein_distance(pred_seq, true_seq)
        levenshtein_sim = 1 - (edit_distance / max(len(pred_seq), len(true_seq))) if max(len(pred_seq), len(true_seq)) > 0 else 1
        
        return {
            'lcs_length': lcs_length,
            'lcs_sequence': lcs_seq,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'edit_distance': edit_distance,
            'levenshtein_similarity': levenshtein_sim
        }
    
    def _levenshtein_distance(self, seq1: List, seq2: List) -> int:
        """Calcule la distance de Levenshtein"""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
            
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    cost = 0
                else:
                    cost = 1
                dp[i][j] = min(
                    dp[i-1][j] + 1,      # Suppression
                    dp[i][j-1] + 1,      # Insertion
                    dp[i-1][j-1] + cost  # Substitution
                )
        
        return dp[m][n]
    
    def analyze_sleep_patterns(self, predictions: List, 
                              window_size: int = None) -> dict:
        """Analyse les patterns de sommeil avec fenêtre glissante"""
        if window_size is None:
            window_size = self.window_size
        
        n_epochs = len(predictions)
        patterns = []
        
        # Extraction de patterns avec fenêtre glissante
        for i in range(n_epochs - window_size + 1):
            window_pattern = predictions[i:i + window_size]
            patterns.append(tuple(window_pattern))
        
        # Détection de patterns fréquents
        pattern_counts = {}
        for pattern in patterns:
            pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
        
        # Tri par fréquence
        frequent_patterns = sorted(
            pattern_counts.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return {
            'total_patterns': len(patterns),
            'unique_patterns': len(pattern_counts),
            'most_frequent_patterns': frequent_patterns[:10],
            'pattern_entropy': self._pattern_entropy(pattern_counts)
        }
    
    def _pattern_entropy(self, pattern_counts: dict) -> float:
        """Calcule l'entropie des patterns"""
        total = sum(pattern_counts.values())
        entropy = 0
        
        for count in pattern_counts.values():
            p = count / total
            entropy -= p * np.log2(p + 1e-10)
        
        return entropy
    
    def smooth_predictions(self, predictions: List, 
                          transition_matrix: np.ndarray = None) -> List:
        """Lissage des prédictions basé sur les transitions probables"""
        
        if transition_matrix is None:
            # Matrice de transition par défaut (basée sur les règles AASM)
            transition_matrix = np.array([
                [0.7, 0.1, 0.1, 0.05, 0.05],  # Wake
                [0.1, 0.6, 0.2, 0.05, 0.05],  # N1
                [0.05, 0.2, 0.6, 0.1, 0.05],  # N2
                [0.05, 0.05, 0.1, 0.7, 0.1],  # N3
                [0.1, 0.05, 0.05, 0.1, 0.7]   # REM
            ])
        
        n_epochs = len(predictions)
        smoothed = predictions.copy()
        
        # Application de lissage avec fenêtre
        for i in range(1, n_epochs - 1):
            current = predictions[i]
            
            # Vérifier les transitions improbables
            prev = predictions[i-1]
            next_ = predictions[i+1]
            
            # Si la transition est improbable, ajuster
            if transition_matrix[prev][current] < 0.1:
                # Trouver la transition la plus probable
                possible_stages = np.argsort(transition_matrix[prev])[::-1]
                for stage in possible_stages:
                    if stage != current and transition_matrix[prev][stage] > 0.2:
                        smoothed[i] = stage
                        break
        
        return smoothed