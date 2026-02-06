// frontend/src/views/Dashboard.jsx
import React, { useState, useEffect } from 'react';
import {
  Container,
  Grid,
  Paper,
  Typography,
  Box,
  Card,
  CardContent,
  Button,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  CircularProgress,
  Alert,
  Tabs,
  Tab
} from '@mui/material';
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer
} from 'recharts';
import { sleepAPI } from '../services/api';
import SignalViewer from '../components/Visualization/SignalViewer';
import HypnogramViewer from '../components/Visualization/HypnogramViewer';
import MetricsDisplay from '../components/Results/MetricsDisplay';

const Dashboard = () => {
  const [recordings, setRecordings] = useState([]);
  const [selectedRecording, setSelectedRecording] = useState('');
  const [predictionResult, setPredictionResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState(0);

  // Couleurs pour les stades de sommeil
  const sleepStageColors = {
    'Wake': '#FF6B6B',
    'N1': '#4ECDC4',
    'N2': '#45B7D1',
    'N3': '#96CEB4',
    'REM': '#FFEAA7'
  };

  useEffect(() => {
    fetchRecordings();
  }, []);

  const fetchRecordings = async () => {
    try {
      const data = await sleepAPI.getRecordings();
      setRecordings(data.recordings);
    } catch (err) {
      setError('Erreur lors du chargement des enregistrements');
    }
  };

  const handlePredict = async () => {
    if (!selectedRecording) return;

    setLoading(true);
    setError(null);

    try {
      const result = await sleepAPI.predictSleepStages(selectedRecording);
      setPredictionResult(result);
    } catch (err) {
      setError('Erreur lors de la prédiction');
    } finally {
      setLoading(false);
    }
  };

  const renderStageDistribution = () => {
    if (!predictionResult) return null;

    const stageCounts = predictionResult.stages.reduce((acc, stage) => {
      acc[stage] = (acc[stage] || 0) + 1;
      return acc;
    }, {});

    const data = Object.entries(stageCounts).map(([stage, count]) => ({
      name: stage,
      value: count,
      color: sleepStageColors[stage]
    }));

    return (
      <Paper sx={{ p: 3, height: 400 }}>
        <Typography variant="h6" gutterBottom>
          Distribution des Stades
        </Typography>
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              cx="50%"
              cy="50%"
              labelLine={false}
              label={(entry) => `${entry.name}: ${entry.value}`}
              outerRadius={80}
              fill="#8884d8"
              dataKey="value"
            >
              {data.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={entry.color} />
              ))}
            </Pie>
            <Tooltip />
            <Legend />
          </PieChart>
        </ResponsiveContainer>
      </Paper>
    );
  };

  const renderConfidenceChart = () => {
    if (!predictionResult) return null;

    const data = predictionResult.confidence_scores.map((score, index) => ({
      epoch: index,
      confidence: score * 100,
      stage: predictionResult.stages[index]
    }));

    return (
      <Paper sx={{ p: 3, height: 400 }}>
        <Typography variant="h6" gutterBottom>
          Scores de Confiance par Époque
        </Typography>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="epoch" label={{ value: 'Époque', position: 'insideBottom', offset: -5 }} />
            <YAxis label={{ value: 'Confiance (%)', angle: -90, position: 'insideLeft' }} />
            <Tooltip />
            <Legend />
            <Line
              type="monotone"
              dataKey="confidence"
              stroke="#8884d8"
              activeDot={{ r: 8 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </Paper>
    );
  };

  return (
    <Container maxWidth="xl" sx={{ mt: 4, mb: 4 }}>
      <Typography variant="h4" gutterBottom>
        Système de Classification des Stades de Sommeil
      </Typography>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      <Grid container spacing={3}>
        {/* Sélection de l'enregistrement */}
        <Grid item xs={12}>
          <Paper sx={{ p: 3 }}>
            <Grid container spacing={2} alignItems="center">
              <Grid item xs={4}>
                <FormControl fullWidth>
                  <InputLabel>Enregistrement</InputLabel>
                  <Select
                    value={selectedRecording}
                    onChange={(e) => setSelectedRecording(e.target.value)}
                    label="Enregistrement"
                  >
                    {recordings.map((rec) => (
                      <MenuItem key={rec.id} value={rec.id}>
                        {rec.psg_file.split('/').pop()}
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>
              </Grid>
              <Grid item xs={2}>
                <Button
                  variant="contained"
                  onClick={handlePredict}
                  disabled={!selectedRecording || loading}
                  fullWidth
                >
                  {loading ? <CircularProgress size={24} /> : 'Analyser'}
                </Button>
              </Grid>
            </Grid>
          </Paper>
        </Grid>

        {/* Résultats */}
        {predictionResult && (
          <>
            <Grid item xs={12}>
              <Paper sx={{ p: 3 }}>
                <Tabs value={activeTab} onChange={(e, v) => setActiveTab(v)}>
                  <Tab label="Vue d'ensemble" />
                  <Tab label="Signaux" />
                  <Tab label="Hypnogramme" />
                  <Tab label="Métriques" />
                </Tabs>

                {/* Vue d'ensemble */}
                {activeTab === 0 && (
                  <Box sx={{ mt: 3 }}>
                    <Grid container spacing={3}>
                      <Grid item xs={6}>
                        {renderStageDistribution()}
                      </Grid>
                      <Grid item xs={6}>
                        {renderConfidenceChart()}
                      </Grid>
                      <Grid item xs={12}>
                        <MetricsDisplay
                          sequenceAnalysis={predictionResult.sequence_analysis}
                        />
                      </Grid>
                    </Grid>
                  </Box>
                )}

                {/* Visualisation des signaux */}
                {activeTab === 1 && (
                  <Box sx={{ mt: 3 }}>
                    <SignalViewer
                      recordingId={selectedRecording}
                      predictions={predictionResult}
                    />
                  </Box>
                )}

                {/* Hypnogramme */}
                {activeTab === 2 && (
                  <Box sx={{ mt: 3 }}>
                    <HypnogramViewer
                      predictions={predictionResult.predictions}
                      stages={predictionResult.stages}
                      colors={sleepStageColors}
                    />
                  </Box>
                )}

                {/* Métriques détaillées */}
                {activeTab === 3 && (
                  <Box sx={{ mt: 3 }}>
                    <Grid container spacing={3}>
                      <Grid item xs={12}>
                        <Paper sx={{ p: 3 }}>
                          <Typography variant="h6" gutterBottom>
                            Analyse de Séquence LCS
                          </Typography>
                          <pre style={{ fontSize: '12px' }}>
                            {JSON.stringify(predictionResult.sequence_analysis, null, 2)}
                          </pre>
                        </Paper>
                      </Grid>
                    </Grid>
                  </Box>
                )}
              </Paper>
            </Grid>
          </>
        )}
      </Grid>
    </Container>
  );
};

export default Dashboard;