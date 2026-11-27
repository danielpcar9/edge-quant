import { useEffect, useRef, useState } from 'react';
import { Download } from 'lucide-react';

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed'; platform: string }>;
}

type NavigatorWithInstall = Navigator & {
  install?: () => Promise<void>;
};

/**
 * Progressive web app install button using the Web Install API (`navigator.install()`)
 * with `beforeinstallprompt` fallback. Stays hidden when unsupported or already installed.
 */
export function InstallAppButton() {
  const [canInstall, setCanInstall] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    if (window.matchMedia('(display-mode: standalone)').matches) return false;
    return typeof (Navigator.prototype as NavigatorWithInstall).install === 'function';
  });
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');
  const deferredPromptRef = useRef<BeforeInstallPromptEvent | null>(null);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    if (window.matchMedia('(display-mode: standalone)').matches) {
      setCanInstall(false);
      return;
    }

    const supportsWebInstall =
      typeof (Navigator.prototype as NavigatorWithInstall).install === 'function';

    const handleBeforeInstallPrompt = (event: Event) => {
      event.preventDefault();
      deferredPromptRef.current = event as BeforeInstallPromptEvent;
      if (!supportsWebInstall) {
        setCanInstall(true);
      }
    };

    const handleAppInstalled = () => {
      deferredPromptRef.current = null;
      setCanInstall(false);
      setStatusMsg('EDGE.QUANT instalada.');
    };

    window.addEventListener('beforeinstallprompt', handleBeforeInstallPrompt);
    window.addEventListener('appinstalled', handleAppInstalled);
    return () => {
      window.removeEventListener('beforeinstallprompt', handleBeforeInstallPrompt);
      window.removeEventListener('appinstalled', handleAppInstalled);
    };
  }, []);

  if (!canInstall && !statusMsg) {
    return null;
  }

  const handleInstallClick = async () => {
    if (busy) return;
    setBusy(true);
    const nav = navigator as NavigatorWithInstall;
    const supportsWebInstall = typeof (Navigator.prototype as NavigatorWithInstall).install === 'function';

    try {
      if (supportsWebInstall && nav.install) {
        // Call directly inside click handler to preserve transient user activation
        await nav.install();
        setStatusMsg('EDGE.QUANT instalada.');
        setCanInstall(false);
      } else if (deferredPromptRef.current) {
        // Clear single-use prompt reference before awaiting user choice
        const promptEvent = deferredPromptRef.current;
        deferredPromptRef.current = null;
        await promptEvent.prompt();
        const { outcome } = await promptEvent.userChoice;
        setStatusMsg(
          outcome === 'accepted'
            ? 'EDGE.QUANT instalada.'
            : 'Instalación cancelada.'
        );
        if (!deferredPromptRef.current) {
          setCanInstall(false);
        }
      }
    } catch (error) {
      if (error instanceof Error && error.name === 'AbortError') {
        setStatusMsg('Instalación cancelada.');
      } else {
        setStatusMsg('No se pudo iniciar la instalación.');
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      {canInstall && (
        <button
          type="button"
          onClick={handleInstallClick}
          aria-disabled={busy ? 'true' : undefined}
          aria-label="Instalar aplicación"
          className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-[#C8F135]/50 bg-[#C8F135]/12 px-3 text-xs font-semibold text-[#C8F135] transition-colors hover:bg-[#C8F135]/20 sm:px-3.5"
        >
          <Download className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="sm:hidden">Instalar</span>
          <span className="hidden sm:inline">Instalar app</span>
        </button>
      )}
      {statusMsg && (
        <span role="status" className="visually-hidden">
          {statusMsg}
        </span>
      )}
    </>
  );
}
