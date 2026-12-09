/**
 * Toast compartido (App.pushToast). Se usa para el patrón «Undo, no confirm»:
 * las acciones reversibles se aplican al instante y ofrecen «Deshacer».
 */
export interface NotifyToast {
  message: string;
  actionLabel?: string;
  onAction?: () => void;
  durationMs?: number;
}

export type Notify = (toast: NotifyToast) => void;

export const UNDO_LABEL = 'Deshacer';
export const UNDO_DURATION_MS = 6000;
