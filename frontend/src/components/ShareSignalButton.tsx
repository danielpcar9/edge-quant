import { useEffect, useRef, useState } from 'react';
import { Check, Loader2, Share2 } from 'lucide-react';
import type { ActiveSignal } from '../types';
import { shareOrDownloadSignalCard } from '../utils/shareSignalCard';

interface ShareSignalButtonProps {
  signal: ActiveSignal;
  compact?: boolean;
}

export function ShareSignalButton({ signal, compact = false }: ShareSignalButtonProps) {
  const [state, setState] = useState<'idle' | 'generating' | 'shared' | 'copied' | 'downloaded' | 'error'>('idle');
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  const handleClick = async () => {
    if (state === 'generating') return;
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    setState('generating');
    try {
      const outcome = await shareOrDownloadSignalCard(signal);
      if (outcome === 'cancelled') {
        setState('idle');
        return;
      }
      setState(outcome === 'shared' ? 'shared' : outcome === 'copied' ? 'copied' : 'downloaded');
      timerRef.current = window.setTimeout(() => setState('idle'), 2200);
    } catch {
      setState('error');
      timerRef.current = window.setTimeout(() => setState('idle'), 2200);
    }
  };

  const isSuccess = state === 'shared' || state === 'copied' || state === 'downloaded';

  return (
    <button
      type="button"
      onClick={handleClick}
      disabled={state === 'generating'}
      aria-label={`Compartir imagen de ${signal.recommended_side}`}
      className={`inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-full border text-xs font-medium transition-colors disabled:cursor-wait disabled:opacity-70 ${
        compact ? 'px-3 py-2' : 'px-3.5 py-2'
      } ${
        isSuccess
          ? 'border-teal-400/50 bg-teal-500/15 text-teal-300'
          : state === 'error'
            ? 'border-rose-400/40 bg-rose-500/12 text-rose-200'
            : 'border-white/[0.14] bg-white/[0.04] text-[#E5E7EB] hover:border-[#C8F135]/50 hover:text-[#C8F135]'
      }`}
    >
      {state === 'generating' ? (
        <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#C8F135]" aria-hidden="true" />
      ) : isSuccess ? (
        <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      ) : (
        <Share2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      )}
      <span>
        {state === 'generating'
          ? 'Creando...'
          : state === 'copied'
            ? 'Imagen copiada'
            : state === 'shared'
              ? 'Compartida'
              : state === 'downloaded'
                ? 'PNG guardado'
                : state === 'error'
                  ? 'Reintentar'
                  : 'Compartir'}
      </span>
    </button>
  );
}
