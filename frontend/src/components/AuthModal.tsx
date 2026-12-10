import { useEffect, useId, useState } from 'react';
import { createPortal } from 'react-dom';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import {
  AlertCircle,
  Check,
  CloudUpload,
  KeyRound,
  Loader2,
  Mail,
  ShieldCheck,
  X,
} from 'lucide-react';
import {
  formatFirebaseAuthError,
  isFirebaseConfigured,
  requestPasswordReset,
  signInWithEmail,
  signInWithGoogle,
  signUpWithEmail,
  type AuthUserSummary,
} from '../utils/firebase';
import {
  EASE_STANDARD,
  PANEL_CLOSE_S,
  PANEL_OPEN_S,
  SCRIM_CLOSE_S,
  SCRIM_OPEN_S,
} from '../utils/motion';
import { BrandLockup } from './BrandMark';

export type AuthModalMode = 'login' | 'signup' | 'reset';

interface AuthModalProps {
  open: boolean;
  initialMode?: AuthModalMode;
  localPicksCount?: number;
  hasLocalLadder?: boolean;
  localQuinielaCount?: number;
  onClose: () => void;
  onSuccess: (user: AuthUserSummary) => void;
  onContinueGuest?: () => void;
}

export function AuthModal({
  open,
  initialMode = 'signup',
  localPicksCount = 0,
  hasLocalLadder = false,
  localQuinielaCount = 0,
  onClose,
  onSuccess,
  onContinueGuest,
}: AuthModalProps) {
  const prefersReducedMotion = useReducedMotion();
  const [mode, setMode] = useState<AuthModalMode>(initialMode);
  const [prevOpen, setPrevOpen] = useState(open);
  const [prevInitialMode, setPrevInitialMode] = useState(initialMode);
  const [displayName, setDisplayName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [touchedEmail, setTouchedEmail] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [googleLoading, setGoogleLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [resetSent, setResetSent] = useState(false);

  if (open !== prevOpen || initialMode !== prevInitialMode) {
    setPrevOpen(open);
    setPrevInitialMode(initialMode);
    if (open) {
      setMode(initialMode);
      setErrorMsg(null);
      setResetSent(false);
      setTouchedEmail(false);
    }
  }

  const idBase = useId();
  const nameId = `${idBase}-name`;
  const emailId = `${idBase}-email`;
  const passId = `${idBase}-pass`;

  useEffect(() => {
    if (!open || typeof document === 'undefined') return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !submitting && !googleLoading) {
        onClose();
      }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.body.style.overflow = prevOverflow;
      document.removeEventListener('keydown', onKey);
    };
  }, [open, submitting, googleLoading, onClose]);

  const emailValid = /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim());
  const passLenOk = password.length >= 6;
  const passHasNumber = /\d/.test(password);
  const hasLocalData = localPicksCount > 0 || hasLocalLadder || localQuinielaCount > 0;
  const localSummaryParts: string[] = [];
  if (localPicksCount > 0) {
    localSummaryParts.push(`${localPicksCount} ${localPicksCount === 1 ? 'pick' : 'picks'}`);
  }
  if (hasLocalLadder) {
    localSummaryParts.push('Escalera');
  }
  if (localQuinielaCount > 0) {
    localSummaryParts.push('Quiniela');
  }

  const handleGoogle = async () => {
    setErrorMsg(null);
    setGoogleLoading(true);
    try {
      const user = await signInWithGoogle();
      onSuccess(user);
    } catch (err) {
      setErrorMsg(formatFirebaseAuthError(err));
    } finally {
      setGoogleLoading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setTouchedEmail(true);

    if (!emailValid) {
      setErrorMsg('Ingresa un correo electrónico válido.');
      return;
    }

    if (mode === 'reset') {
      setSubmitting(true);
      try {
        await requestPasswordReset(email);
        setResetSent(true);
      } catch (err) {
        setErrorMsg(formatFirebaseAuthError(err));
      } finally {
        setSubmitting(false);
      }
      return;
    }

    if (!passLenOk) {
      setErrorMsg('La contraseña debe tener al menos 6 caracteres.');
      return;
    }

    setSubmitting(true);
    try {
      const user =
        mode === 'signup'
          ? await signUpWithEmail(email, password, displayName)
          : await signInWithEmail(email, password);
      onSuccess(user);
    } catch (err) {
      setErrorMsg(formatFirebaseAuthError(err));
    } finally {
      setSubmitting(false);
    }
  };

  if (typeof document === 'undefined') return null;

  return createPortal(
    <AnimatePresence>
      {open && (
        <div
          key="auth-modal-shell"
          className="stage-modal-open fixed inset-0 z-50 flex items-center justify-center p-3.5 sm:p-6"
        >
          {/* Dark Scrim (ui-principles #10: ~72% opacity on dark UI, fast closing) */}
          <motion.div
            aria-hidden="true"
            onClick={() => {
              if (!submitting && !googleLoading) onClose();
            }}
            initial={prefersReducedMotion ? false : { opacity: 0 }}
            animate={{
              opacity: 1,
              transition: prefersReducedMotion
                ? { duration: 0 }
                : { duration: SCRIM_OPEN_S, ease: EASE_STANDARD },
            }}
            exit={{
              opacity: 0,
              transition: prefersReducedMotion
                ? { duration: 0 }
                : { duration: SCRIM_CLOSE_S, ease: EASE_STANDARD },
            }}
            className="fixed inset-0 bg-[#020617]/75 backdrop-blur-[3px]"
          />

          {/* Dialog Shell */}
          <motion.div
            role="dialog"
            aria-modal="true"
            aria-labelledby={`${idBase}-title`}
            initial={prefersReducedMotion ? false : { opacity: 0, y: 10, scale: 0.95 }}
            animate={{
              opacity: 1,
              y: 0,
              scale: 1,
              clipPath: 'inset(0% 0% 0% 0% round 24px)',
              transition: prefersReducedMotion
                ? { duration: 0 }
                : { duration: PANEL_OPEN_S, ease: EASE_STANDARD },
              transitionEnd: { clipPath: 'none' },
            }}
            exit={
              prefersReducedMotion
                ? { opacity: 0, transition: { duration: 0 } }
                : {
                    opacity: 0,
                    y: 6,
                    scale: 0.95,
                    transition: { duration: PANEL_CLOSE_S, ease: EASE_STANDARD },
                  }
            }
            className="elevated-card depth-raised modal-dvh relative z-10 w-full max-w-[430px] overflow-hidden rounded-2xl border border-white/[0.14] p-5 shadow-2xl sm:rounded-3xl sm:p-6"
          >
            {/* Header */}
            <div className="flex items-start justify-between gap-3">
              <div>
                <BrandLockup />
                <h2
                  id={`${idBase}-title`}
                  className="font-display-condensed mt-3 text-display font-extrabold text-[#F8FAFC]"
                >
                  {mode === 'signup'
                    ? 'CREA TU CUENTA GRATIS'
                    : mode === 'login'
                      ? 'INICIA SESIÓN'
                      : 'RECUPERAR CONTRASEÑA'}
                </h2>
                <p className="mt-1 text-small text-[#8B9BB8]">
                  {mode === 'signup'
                    ? 'Sincroniza tus picks, tu banca, el Reto Escalera y tu Quiniela en la nube (gratis).'
                    : mode === 'login'
                      ? 'Accede a tu historial, tu banca, el Reto Escalera y tu Quiniela desde cualquier dispositivo.'
                      : 'Te enviaremos un enlace seguro a tu correo para restablecer tu acceso.'}
                </p>
              </div>
              <button
                type="button"
                onClick={onClose}
                disabled={submitting || googleLoading}
                aria-label="Cerrar ventana de acceso"
                className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-white/[0.14] bg-white/[0.04] text-[#CBD5E1] transition-colors hover:border-white/30 hover:text-[#F8FAFC]"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            {/* Zero-data-loss migration reassurance banner */}
            {mode !== 'reset' && (
              <div className="mt-3.5 flex items-start gap-2 rounded-xl border border-teal-400/35 bg-teal-500/10 px-3 py-2 text-caption leading-snug text-teal-200">
                <CloudUpload className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-300" aria-hidden="true" />
                <span>
                  {hasLocalData ? (
                    <>
                      Detectamos progreso local (
                      <strong>{localSummaryParts.join(' + ')}</strong>
                      ). Al entrar se migrará automáticamente a tu cuenta sin perder nada.
                    </>
                  ) : (
                    'Tu banca, Mis picks, el Reto Escalera y tu Quiniela se respaldan automáticamente entre computadora y celular.'
                  )}
                </span>
              </div>
            )}

            {!isFirebaseConfigured && (
              <div
                role="status"
                className="mt-3.5 rounded-xl border border-amber-300/40 bg-amber-400/12 p-3 text-small leading-relaxed text-amber-200"
              >
                <p className="font-bold">Configuración de Firebase pendiente en este entorno</p>
                <p className="mt-1 text-caption text-amber-100/90">
                  Agrega las variables <code className="mono-nums">VITE_FIREBASE_*</code> en{' '}
                  <code className="mono-nums">frontend/.env</code> (o Cloudflare Workers) para activar
                  Google 1-clic y sync en Firestore.
                </p>
                {onContinueGuest && (
                  <button
                    type="button"
                    onClick={() => {
                      onClose();
                      onContinueGuest();
                    }}
                    className="mt-2 inline-flex min-h-[44px] items-center rounded-full bg-[#C8F135] px-3.5 text-caption font-bold text-[#080C18]"
                  >
                    Explorar tablero sin cuenta →
                  </button>
                )}
              </div>
            )}

            {/* Google 1-Click Button */}
            {mode !== 'reset' && (
              <div className="mt-4 space-y-3">
                <button
                  type="button"
                  onClick={handleGoogle}
                  disabled={!isFirebaseConfigured || googleLoading || submitting}
                  className="btn-overshoot flex min-h-[46px] w-full items-center justify-center gap-2.5 rounded-xl border border-white/[0.18] bg-white/[0.06] px-4 py-2.5 text-body font-bold text-[#F8FAFC] transition-colors hover:border-[#C8F135]/55 hover:bg-white/[0.10] disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {googleLoading ? (
                    <Loader2 className="h-4 w-4 animate-spin text-[#C8F135]" aria-hidden="true" />
                  ) : (
                    <svg className="h-4 w-4 shrink-0" viewBox="0 0 24 24" aria-hidden="true">
                      <path
                        fill="#4285F4"
                        d="M23.49 12.27c0-.79-.07-1.54-.2-2.27H12v4.3h6.45a5.52 5.52 0 0 1-2.39 3.62v3h3.87c2.26-2.08 3.56-5.15 3.56-8.65Z"
                      />
                      <path
                        fill="#34A853"
                        d="M12 24c3.24 0 5.95-1.07 7.93-2.9l-3.87-3a7.17 7.17 0 0 1-10.68-3.76H1.39v3.1A12 12 0 0 0 12 24Z"
                      />
                      <path
                        fill="#FBBC05"
                        d="M5.38 14.34a7.2 7.2 0 0 1 0-4.68v-3.1H1.39a12 12 0 0 0 0 10.88l3.99-3.1Z"
                      />
                      <path
                        fill="#EA4335"
                        d="M12 4.75c1.76 0 3.34.61 4.59 1.8l3.44-3.44C17.95 1.19 15.24 0 12 0A12 12 0 0 0 1.39 6.56l3.99 3.1A7.16 7.16 0 0 1 12 4.75Z"
                      />
                    </svg>
                  )}
                  <span>Continuar con Google</span>
                </button>

                <div className="flex items-center gap-3 text-caption text-[#8B9BB8]">
                  <span className="h-px flex-1 bg-white/[0.10]" aria-hidden="true" />
                  <span>o con correo</span>
                  <span className="h-px flex-1 bg-white/[0.10]" aria-hidden="true" />
                </div>
              </div>
            )}

            {/* Email / Password / Reset Form */}
            <form onSubmit={handleSubmit} className="mt-3.5 space-y-3" noValidate>
              {mode === 'signup' && (
                <div>
                  <label htmlFor={nameId} className="block text-small font-medium text-[#CBD5E1]">
                    Nombre (opcional)
                  </label>
                  <input
                    id={nameId}
                    type="text"
                    autoComplete="name"
                    maxLength={80}
                    placeholder="Ej. Daniel"
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                    className="navy-inset mt-1 w-full rounded-xl px-3.5 py-2.5 text-body text-[#F8FAFC] placeholder:text-[#64748B]"
                  />
                </div>
              )}

              <div>
                <label htmlFor={emailId} className="block text-small font-medium text-[#CBD5E1]">
                  Correo electrónico
                </label>
                <div className="relative mt-1">
                  <Mail
                    className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#8B9BB8]"
                    aria-hidden="true"
                  />
                  <input
                    id={emailId}
                    type="email"
                    autoComplete="email"
                    required
                    placeholder="tu@correo.com"
                    value={email}
                    onBlur={() => setTouchedEmail(true)}
                    onChange={(e) => setEmail(e.target.value)}
                    aria-invalid={touchedEmail && !emailValid}
                    className="navy-inset w-full rounded-xl py-2.5 pr-3.5 pl-9 text-body text-[#F8FAFC] placeholder:text-[#64748B]"
                  />
                </div>
              </div>

              {mode !== 'reset' && (
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <label htmlFor={passId} className="block text-small font-medium text-[#CBD5E1]">
                      Contraseña
                    </label>
                    {mode === 'login' && (
                      <button
                        type="button"
                        onClick={() => {
                          setMode('reset');
                          setErrorMsg(null);
                          setResetSent(false);
                        }}
                        className="text-caption font-semibold text-[#C8F135] underline-offset-2 hover:underline"
                      >
                        ¿Olvidaste tu contraseña?
                      </button>
                    )}
                  </div>
                  <div className="relative mt-1">
                    <KeyRound
                      className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#8B9BB8]"
                      aria-hidden="true"
                    />
                    <input
                      id={passId}
                      type="password"
                      autoComplete={mode === 'signup' ? 'new-password' : 'current-password'}
                      required
                      minLength={6}
                      placeholder="Mínimo 6 caracteres"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      className="navy-inset w-full rounded-xl py-2.5 pr-3.5 pl-9 text-body text-[#F8FAFC] placeholder:text-[#64748B]"
                    />
                  </div>

                  {/* Inline validation checklist for signup (ui-principles #13) */}
                  {mode === 'signup' && (
                    <div className="mono-nums mt-1.5 flex flex-wrap items-center gap-3 text-caption">
                      <span
                        className={`inline-flex items-center gap-1 ${
                          passLenOk ? 'text-teal-300' : 'text-[#8B9BB8]'
                        }`}
                      >
                        <Check className="h-3 w-3 shrink-0" aria-hidden="true" />
                        <span>6+ caracteres</span>
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 ${
                          passHasNumber ? 'text-teal-300' : 'text-[#8B9BB8]'
                        }`}
                      >
                        <Check className="h-3 w-3 shrink-0" aria-hidden="true" />
                        <span>Un número (rec.)</span>
                      </span>
                    </div>
                  )}
                </div>
              )}

              {errorMsg && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-rose-400/45 bg-rose-500/14 px-3 py-2 text-small text-rose-200"
                >
                  <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{errorMsg}</span>
                </div>
              )}

              {resetSent && (
                <div
                  role="status"
                  className="flex items-start gap-2 rounded-xl border border-teal-400/45 bg-teal-500/14 px-3 py-2 text-small text-teal-200"
                >
                  <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-teal-300" aria-hidden="true" />
                  <span>
                    Listo. Revisa tu bandeja (y spam) en <strong>{email}</strong> para restablecer tu
                    contraseña.
                  </span>
                </div>
              )}

              <button
                type="submit"
                disabled={!isFirebaseConfigured || submitting || googleLoading}
                className="btn-overshoot cta-close-shadow inline-flex min-h-[46px] w-full items-center justify-center gap-2 rounded-xl bg-[#C8F135] px-4 py-2.5 text-body font-bold text-[#080C18] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
                <span>
                  {mode === 'signup'
                    ? 'Crear cuenta gratis'
                    : mode === 'login'
                      ? 'Entrar a ODDSLOCK'
                      : 'Enviar enlace de recuperación'}
                </span>
              </button>
            </form>

            {/* Footer mode switch + discrete guest link */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-3.5 text-small text-[#8B9BB8]">
              {mode === 'signup' ? (
                <button
                  type="button"
                  onClick={() => {
                    setMode('login');
                    setErrorMsg(null);
                  }}
                  className="font-semibold text-[#CBD5E1] hover:text-[#C8F135]"
                >
                  ¿Ya tienes cuenta? <span className="text-[#C8F135]">Inicia sesión</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => {
                    setMode('signup');
                    setErrorMsg(null);
                    setResetSent(false);
                  }}
                  className="font-semibold text-[#CBD5E1] hover:text-[#C8F135]"
                >
                  ¿Nuevo aquí? <span className="text-[#C8F135]">Crear cuenta gratis</span>
                </button>
              )}

              {onContinueGuest && (
                <button
                  type="button"
                  onClick={() => {
                    onClose();
                    onContinueGuest();
                  }}
                  className="text-caption font-medium text-[#8B9BB8] underline-offset-2 hover:text-[#CBD5E1] hover:underline"
                >
                  Explorar sin cuenta →
                </button>
              )}
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>,
    document.body
  );
}
