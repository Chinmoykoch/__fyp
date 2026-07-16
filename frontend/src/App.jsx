import React, { useState, useEffect, useCallback } from 'react';
import { MapContainer, TileLayer, useMap } from 'react-leaflet';
import axios from 'axios';
import 'leaflet/dist/leaflet.css';
import AOISelector from './components/AOISelector';

const BAND_INFO = [
  { band: 'B2', label: 'Blue' },
  { band: 'B3', label: 'Green' },
  { band: 'B4', label: 'Red' },
  { band: 'B8', label: 'NIR' },
];

function MapUpdater({ center, zoom }) {
  const map = useMap();
  useEffect(() => {
    map.setView(center, zoom);
  }, [center, zoom, map]);
  return null;
}

function App() {
  const [sentinelData, setSentinelData] = useState(null);
  const [aoi, setAoi] = useState(null);
  const [scenes, setScenes] = useState([]);
  const [loading, setLoading] = useState(true);
  const [fetchingScenes, setFetchingScenes] = useState(false);
  const [downloadingBands, setDownloadingBands] = useState({});
  const [error, setError] = useState(null);
  const [locationName, setLocationName] = useState('Guwahati');
  const [predictionResults, setPredictionResults] = useState({});
  const [analyzingScenes, setAnalyzingScenes] = useState({});
  const [selectedAnalysisResult, setSelectedAnalysisResult] = useState(null);
  const [selectedModel, setSelectedModel] = useState('DeepLabV3+');

  const [selectedYear, setSelectedYear] = useState(new Date().getFullYear());
  const [selectedMonth, setSelectedMonth] = useState(new Date().getMonth() + 1);

  const fetchMapId = useCallback(async (year, month) => {
    try {
      setLoading(true);
      const res = await axios.get(`http://localhost:5000/api/map-id?year=${year}&month=${month}`);
      setSentinelData(res.data);
      setLoading(false);
    } catch (err) {
      console.error('Error initializing map:', err);
      setError('Failed to connect to backend.');
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchMapId(selectedYear, selectedMonth);
  }, [fetchMapId, selectedYear, selectedMonth]);

  const fetchScenes = useCallback(async (geometry) => {
    if (!geometry) {
      setScenes([]);
      return;
    }
    try {
      setFetchingScenes(true);
      const res = await axios.post('http://localhost:5000/api/scenes', { geometry, year: selectedYear, month: selectedMonth });
      setScenes(res.data.dates);
      setFetchingScenes(false);
    } catch (err) {
      console.error('Error fetching scenes:', err);
      setFetchingScenes(false);
    }
  }, [selectedYear, selectedMonth]);

  useEffect(() => {
    if (aoi) {
      fetchScenes(aoi);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedYear, selectedMonth]);

  const handleAOIChange = useCallback((geometry) => {
    setAoi(geometry);
  }, []);

  const handleFetchScenes = () => {
    if (aoi) {
      fetchScenes(aoi);
    }
  };

  const handleDownloadBand = async (timestamp, dateStr, band, label) => {
    const key = `${timestamp}_${band}`;
    try {
      setDownloadingBands(prev => ({ ...prev, [key]: true }));
      const res = await axios.post('http://localhost:5000/api/download-band', {
        geometry: aoi,
        timestamp,
        band,
        locationName,
      });

      // Fetch the GeoTIFF and trigger download with proper filename
      const dateClean = dateStr.replace(/-/g, '');
      const filename = `S2_${locationName}_${dateClean}_${band}_${label}.tif`;

      const response = await fetch(res.data.downloadUrl);
      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.URL.revokeObjectURL(url);

      setDownloadingBands(prev => ({ ...prev, [key]: false }));
    } catch (err) {
      console.error(`Download failed for ${band}:`, err);
      alert(`Download failed for ${band}. Area might be too large.`);
      setDownloadingBands(prev => ({ ...prev, [key]: false }));
    }
  };

  const handleDownloadAll = async (timestamp, dateStr) => {
    for (const { band, label } of BAND_INFO) {
      await handleDownloadBand(timestamp, dateStr, band, label);
    }
  };

  const handleAnalyze = async (timestamp, dateStr) => {
    try {
      setAnalyzingScenes(prev => ({ ...prev, [timestamp]: true }));
      
      const formData = new FormData();
      
      // Fetch each band as a blob
      for (const { band } of BAND_INFO) {
        const res = await axios.post('http://localhost:5000/api/download-band', {
          geometry: aoi,
          timestamp,
          band,
          locationName,
        });
        
        const response = await fetch(res.data.downloadUrl);
        const blob = await response.blob();
        formData.append(band, blob, `${band}.tif`);
      }

      formData.append('model', selectedModel);

      // Send to prediction endpoint
      const predRes = await axios.post('http://localhost:5000/api/predict', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      const predData = { ...predRes.data, model: selectedModel };
      setPredictionResults(prev => ({
        ...prev,
        [timestamp]: predData
      }));
      setSelectedAnalysisResult({ timestamp, dateStr, ...predData });
      setAnalyzingScenes(prev => ({ ...prev, [timestamp]: false }));
    } catch (err) {
      console.error('Analysis failed:', err);
      alert('Analysis failed. Ensure all bands are accessible.');
      setAnalyzingScenes(prev => ({ ...prev, [timestamp]: false }));
    }
  };

  return (
    <div className="dashboard">
      <header className="header">
        <div className="title-group">
          <h1>Sentinel-2 RAW Explorer</h1>
          <p className="subtitle">Drag the rectangle to select your AOI</p>
        </div>
        <div className="header-actions">
          <div className="location-input-group">
            <label htmlFor="location-name">Location:</label>
            <input
              id="location-name"
              type="text"
              className="location-input"
              value={locationName}
              onChange={(e) => setLocationName(e.target.value)}
              placeholder="e.g. Guwahati"
            />
          </div>
          <div className="location-input-group">
            <label htmlFor="model-select">Model:</label>
            <select
              id="model-select"
              className="location-input"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              <option value="DeepLabV3+">DeepLabV3+</option>
              <option value="UNet">UNet</option>
              <option value="Segformer">Segformer</option>
            </select>
          </div>
          <div className="location-input-group">
            <label htmlFor="year-select">Year:</label>
            <select
              id="year-select"
              className="location-input"
              value={selectedYear}
              onChange={(e) => setSelectedYear(parseInt(e.target.value))}
            >
              {Array.from({ length: 10 }, (_, i) => new Date().getFullYear() - i).map((y) => (
                <option key={y} value={y}>{y}</option>
              ))}
            </select>
          </div>
          <div className="location-input-group">
            <label htmlFor="month-select">Month:</label>
            <select
              id="month-select"
              className="location-input"
              value={selectedMonth}
              onChange={(e) => setSelectedMonth(parseInt(e.target.value))}
            >
              {Array.from({ length: 12 }, (_, i) => i + 1).map((m) => (
                <option key={m} value={m}>
                  {new Date(0, m - 1).toLocaleString('default', { month: 'short' })}
                </option>
              ))}
            </select>
          </div>
          <div className="status-badge">
            {loading ? 'Connecting...' : 'Earth Engine Active'}
          </div>
        </div>
      </header>

      <main className="main-content">
        <div className="map-viewport">
          {loading && (
            <div className="loading-overlay">
              <div className="spinner"></div>
              <p>Initializing Earth Engine...</p>
            </div>
          )}

          <MapContainer
            center={[26.1445, 91.7362]}
            zoom={11}
            style={{ height: '100%', width: '100%' }}
            zoomControl={true}
          >
            <TileLayer
              attribution='&copy; OpenStreetMap'
              url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
            />

            {sentinelData && (
              <TileLayer
                attribution='&copy; Google Earth Engine'
                url={sentinelData.urlFormat}
              />
            )}

            <AOISelector onAOIChange={handleAOIChange} />

            <MapUpdater
              bounds={
                sentinelData?.bounds
                  ? [
                    sentinelData.bounds.southWest,
                    sentinelData.bounds.northEast,
                  ]
                  : null
              }
              center={sentinelData?.center || [26.1445, 91.7362]}
              zoom={sentinelData ? 11 : 10}
            />
          </MapContainer>

          <div className="aoi-hint">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7" />
            </svg>
            Drag the blue rectangle to move (Fixed 512x512px area)
          </div>
        </div>

        <div className="side-panel">
          <div className="panel-header">
            <h3>Available Scenes</h3>
            <p>Position the AOI rectangle, then fetch scenes</p>
          </div>

          <button
            className="fetch-scenes-btn"
            onClick={handleFetchScenes}
            disabled={!aoi || fetchingScenes}
          >
            {fetchingScenes ? (
              <>
                <span className="btn-spinner"></span>
                Fetching...
              </>
            ) : (
              <>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="11" cy="11" r="8" /><path d="M21 21l-4.35-4.35" />
                </svg>
                Fetch Scenes for AOI
              </>
            )}
          </button>

          <div className="scene-list">
            {fetchingScenes ? (
              <div className="panel-status">
                <div className="spinner small"></div>
                <span>Scanning satellite passes...</span>
              </div>
            ) : scenes.length > 0 ? (
              scenes.map((scene) => (
                <div key={scene.timestamp} className="scene-card">
                  <div className="scene-card-header">
                    <span className="scene-date">{scene.dateStr}</span>
                      <button
                        className="download-all-btn"
                        onClick={() => handleDownloadAll(scene.timestamp, scene.dateStr)}
                        title="Download all bands"
                      >
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                          <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3" />
                        </svg>
                        All
                      </button>
                      <button
                        className={`analyze-btn ${analyzingScenes[scene.timestamp] ? 'loading' : ''}`}
                        onClick={() => handleAnalyze(scene.timestamp, scene.dateStr)}
                        disabled={analyzingScenes[scene.timestamp]}
                        title="Run Cloud Analysis"
                        >
                        {analyzingScenes[scene.timestamp] ? (
                          <span className="btn-spinner"></span>
                        ) : (
                          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
                          </svg>
                        )}
                        Analyze
                      </button>
                      {predictionResults[scene.timestamp] && (
                        <button
                          className="analyze-btn"
                          onClick={() => setSelectedAnalysisResult({ timestamp: scene.timestamp, dateStr: scene.dateStr, ...predictionResults[scene.timestamp] })}
                          title="View Result"
                        >
                          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <path d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
                            <path d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
                          </svg>
                          View Result
                        </button>
                      )}
                  </div>
                  <div className="band-grid">
                    {BAND_INFO.map(({ band, label }) => {
                      const key = `${scene.timestamp}_${band}`;
                      const isDownloading = downloadingBands[key];
                      return (
                        <button
                          key={band}
                          className={`band-btn ${isDownloading ? 'downloading' : ''}`}
                          onClick={() => handleDownloadBand(scene.timestamp, scene.dateStr, band, label)}
                          disabled={isDownloading}
                          title={`Download ${band} (${label})`}
                        >
                          {isDownloading ? (
                            <span className="btn-spinner"></span>
                          ) : (
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                              <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3" />
                            </svg>
                          )}
                          <span className="band-name">{band}</span>
                          <span className="band-label">{label}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))
            ) : aoi && scenes.length === 0 && !fetchingScenes ? (
              <div className="panel-status">No clear scenes found. Try a different area.</div>
            ) : (
              <div className="panel-status empty">
                <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" opacity="0.3">
                  <rect x="3" y="3" width="18" height="18" rx="2" /><circle cx="8.5" cy="8.5" r="1.5" /><path d="M21 15l-5-5L5 21" />
                </svg>
                <span>Position the AOI and click "Fetch Scenes"</span>
              </div>
            )}
          </div>
        </div>
      </main>

      {selectedAnalysisResult && (
        <div className="modal-overlay" onClick={() => setSelectedAnalysisResult(null)}>
          <div className="modal-content" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <h2>[ANALYSIS RESULT] - {selectedAnalysisResult.dateStr}</h2>
              <button className="close-btn" onClick={() => setSelectedAnalysisResult(null)} title="Close">&times;</button>
            </div>
            <div className="modal-body side-by-side">
              {['DeepLabV3+', 'UNet', 'Segformer'].map(modelName => {
                const res = selectedAnalysisResult[modelName];
                if (!res) return null;
                return (
                  <div key={modelName} className="model-comparison-card">
                    <div className="modal-column data-column">
                      <div className="result-item">
                        <span className="label">Model:</span>
                        <span className="value model-badge">{modelName}</span>
                      </div>
                      <div className="result-item">
                        <span className="label">Cloud Cover:</span>
                        <span className="value">{res.cloudCover}%</span>
                      </div>
                      <div className="result-item">
                        <span className="label">Irradiance:</span>
                        <span className="value">{res.irradiance} W/m²</span>
                      </div>
                      <div className="result-item">
                        <span className="label">Dimensions:</span>
                        <span className="value">{res.dimensions?.width}x{res.dimensions?.height}</span>
                      </div>
                    </div>
                    <div className="modal-column image-column">
                      <h4>Cloud Mask</h4>
                      <div className="image-container">
                        <img 
                          src={`data:image/png;base64,${res.maskBase64}`} 
                          alt={`${modelName} Cloud Mask`} 
                          className="result-image"
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;