import React from 'react';
import { Sun, Moon } from 'lucide-react';

// Small round button: shows a moon in light mode, a sun in dark mode.
const ThemeToggle = ({ theme, onToggle }) => {
  const dark = theme === 'dark';
  return (
    <button
      type="button"
      className="theme-toggle"
      onClick={onToggle}
      aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
      title={dark ? 'Switch to light mode' : 'Switch to dark mode'}
    >
      {dark ? <Sun size={26} /> : <Moon size={26} />}
    </button>
  );
};

export default ThemeToggle;
