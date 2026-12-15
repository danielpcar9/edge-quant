import { useState } from 'react';
import { ArrowRight, Cloud, X } from 'lucide-react';

const SESSION_KEY = 'oddslock_cloud_notice_hidden';

function readHidden(): boolean {
  try {
    return window.sessionStorage.getItem(SESSION_KEY) === '1';
  } catch {
    return false;
  }
}

interface CloudNoticeProps {
  /** Qué se respalda en esta vista (picks y banca, o Quiniela). */
  detail: string;
  onSignup: () => void;
}

/**
 * Aviso único de «Modo local activo» (Mis picks y Quiniela). Se puede ocultar; queda oculto
 * en las dos vistas durante la sesión (sessionStorage, sin tocar llaves de localStorage).
 */
export function CloudNotice({ detail, onSignup }: CloudNoticeProps) {
  const [hidden, setHidden] = useState(readHidden);
  if (hidden) return null;

  const hide = () => {
    try {
      window.sessionStorage.setItem(SESSION_KEY, '1');
    } catch {
      /* sin sessionStorage: se oculta solo en esta vista */
    }
    setHidden(true);
  };

  return (
    <div
      role="region"
      aria-label="Modo local activo"
      className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-2xl border border-teal-400/30 bg-teal-500/[0.06] py-2 pr-1.5 pl-3.5 text-small"
    >
      <p className="flex min-w-0 flex-1 basis-56 items-start gap-2 text-[#CBD5E1]">
        <Cloud className="mt-0.5 h-4 w-4 shrink-0 text-teal-300" aria-hidden="true" />
        <span>
          <strong className="text-[#F8FAFC]">Modo local activo.</strong> {detail}
        </span>
      </p>
      <div className="flex shrink-0 items-center gap-1">
        <button
          type="button"
          onClick={onSignup}
          className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-[#C8F135] px-3.5 text-small font-extrabold text-[#080C18] transition-opacity hover:opacity-90"
        >
          <span>Guardar en la nube</span>
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
        <button
          type="button"
          onClick={hide}
          aria-label="Ocultar aviso de modo local"
          className="inline-flex h-11 w-11 items-center justify-center rounded-full text-[#8B9BB8] transition-colors hover:text-[#F8FAFC]"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
