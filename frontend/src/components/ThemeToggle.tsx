import { useEffect, useState } from 'react';
import { Moon, Sun } from 'lucide-react';
import {
  THEME_STORAGE_KEY,
  applyTheme,
  readStoredTheme,
  type ThemeMode,
} from '../utils/theme';
import { MorphIcon } from './MorphIcon';

/**
 * Accessible dark/light theme toggle button (dark default).
 * Syncs <meta name="color-scheme">, <meta name="theme-color">, dataset.theme,
 * localStorage, and cross-tab storage events.
 */
export function ThemeToggle() {
  const [theme, setTheme] = useState<ThemeMode>(() => readStoredTheme());

  useEffect(() => {
    applyTheme(theme, false);
  }, [theme]);

  useEffect(() => {
    const handleStorage = (event: StorageEvent) => {
      if (event.key !== THEME_STORAGE_KEY) return;
      const next: ThemeMode = event.newValue === 'light' ? 'light' : 'dark';
      setTheme(next);
      applyTheme(next, false);
    };
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, []);

  const isDark = theme === 'dark';
  const actionLabel = isDark ? 'Cambiar a tema claro' : 'Cambiar a tema oscuro';

  const handleToggle = () => {
    const next: ThemeMode = isDark ? 'light' : 'dark';
    setTheme(next);
    applyTheme(next, true);
  };

  return (
    <button
      type="button"
      onClick={handleToggle}
      aria-label={actionLabel}
      title={actionLabel}
      className="theme-toggle-btn inline-flex h-[44px] w-[44px] shrink-0 items-center justify-center rounded-full border border-white/[0.14] bg-[#12141A] text-[#F3F4F6] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
    >
      <MorphIcon stateKey={theme}>
        {isDark ? (
          <Sun className="h-4 w-4 shrink-0" aria-hidden="true" />
        ) : (
          <Moon className="h-4 w-4 shrink-0" aria-hidden="true" />
        )}
      </MorphIcon>
      <span className="side-label">{isDark ? 'Tema claro' : 'Tema oscuro'}</span>
    </button>
  );
}
