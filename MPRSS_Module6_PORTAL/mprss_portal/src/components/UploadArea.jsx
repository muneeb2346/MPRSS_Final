import { useState, useCallback, useRef } from 'react';
import { Upload, FileArchive, X, CheckCircle } from 'lucide-react';

const UploadArea = ({ onFileUpload, onReset, isAnalyzing }) => {
  const fileInputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [error, setError] = useState('');

  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  }, []);

  const validateFile = (file) => {
    if (!file.name.endsWith('.apk')) {
      setError('Please upload a valid .apk file');
      return false;
    }
    if (file.size > 100 * 1024 * 1024) { // 100MB limit
      setError('File size must be less than 100MB');
      return false;
    }
    setError('');
    return true;
  };

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    const file = e.dataTransfer.files[0];
    if (file && validateFile(file)) {
      setSelectedFile(file);
    }
  }, []);

  const handleChange = (e) => {
    const file = e.target.files[0];
    if (file && validateFile(file)) {
      setSelectedFile(file);
    }
  };

  const handleAnalyze = () => {
    if (selectedFile) {
      onFileUpload(selectedFile);
    } else {
      setError('Please select an APK file first');
    }
  };

  // Reset: clears the chosen file AND asks the dashboard to clear all results, logs and scores.
  const removeFile = () => {
    setSelectedFile(null);
    setError('');
    if (fileInputRef.current) fileInputRef.current.value = '';   // so the same file can be chosen again
    if (onReset) onReset();
  };

  return (
    <div className={`upload-area ${isAnalyzing ? 'scanning' : ''}`}>
      <div className="upload-container">
        <div
          className={`drop-zone ${dragActive ? 'drag-active' : ''} ${selectedFile ? 'has-file' : ''}`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
        >
          {!selectedFile ? (
            <>
              <div className="upload-icon">
                <Upload strokeWidth={1.5} />
              </div>
              <h3>Drag and drop your app here</h3>
              <p className="file-type">.apk files only</p>
              <p className="or-text">or</p>
                <label className="browse-btn">
                Choose a file
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".apk"
                  onChange={handleChange}
                  style={{ display: 'none' }}
                />
              </label>
              <p className="file-limit">Maximum file size: 100 MB</p>
            </>
          ) : (
            <div className="file-info">
              <FileArchive size={50} />
              <div className="file-details">
                <p className="file-name">{selectedFile.name}</p>
                <p className="file-size">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                </p>
              </div>
              <button className="remove-file" onClick={removeFile} disabled={isAnalyzing}
                      title={isAnalyzing ? 'Wait for the analysis to finish' : 'Reset'} aria-label="Reset">
                <X size={30} />
              </button>
            </div>
          )}
        </div>

        {error && <div className="error-message">{error}</div>}

        <button
          className={`analyze-btn ${isAnalyzing ? 'analyzing' : ''}`}
          onClick={handleAnalyze}
          disabled={!selectedFile || isAnalyzing}
        >
          {isAnalyzing ? (
            <>
              <div className="spinner"></div>
              Analyzing…
            </>
          ) : (
            <>
              <CheckCircle size={20} />
              Analyze APK
            </>
          )}
        </button>
      </div>
    </div>
  );
};

export default UploadArea;