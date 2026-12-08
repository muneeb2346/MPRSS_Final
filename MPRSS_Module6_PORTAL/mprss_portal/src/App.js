import React, { useState, useEffect } from 'react';
import Dashboard from './components/Dashboard';
import ThemeToggle from './components/ThemeToggle';
import './index.css';

function App() {
  // The page ALWAYS opens in light mode. The button switches to dark for the current visit only.
  const [theme, setTheme] = useState('light');

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // clear the choice an earlier version saved, so it can never come back
  useEffect(() => {
    try { localStorage.removeItem('mprss-theme'); } catch (e) { /* ignore */ }
  }, []);

  return (
      <div className="App">
        <ThemeToggle theme={theme} onToggle={() => setTheme(t => (t === 'dark' ? 'light' : 'dark'))} />
        <Dashboard />
      </div>
  );
}

export default App;
