// frontend/src/services/api.js
import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const sleepAPI = {
  // Liste des enregistrements
  getRecordings: async () => {
    const response = await api.get('/recordings');
    return response.data;
  },

  // Prédiction des stades
  predictSleepStages: async (recordingId, patientInfo = null) => {
    const requestData = {
      recording_id: recordingId,
      patient_info: patientInfo
    };
    const response = await api.post('/predict', requestData);
    return response.data;
  },

  // Upload de fichier
  uploadAndPredict: async (file) => {
    const formData = new FormData();
    formData.append('file', file);
    
    const response = await api.post('/predict/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  },

  // Vérification de santé
  checkHealth: async () => {
    const response = await api.get('/health');
    return response.data;
  }
};

export default api;