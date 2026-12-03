import { initializeApp, getApps, type FirebaseApp } from 'firebase/app';
import {
  GoogleAuthProvider,
  createUserWithEmailAndPassword,
  getAuth,
  onAuthStateChanged,
  sendPasswordResetEmail,
  signInWithEmailAndPassword,
  signInWithPopup,
  signOut,
  updateProfile,
  type Auth,
  type Unsubscribe,
  type User,
} from 'firebase/auth';
import { getFirestore, type Firestore } from 'firebase/firestore';

const firebaseConfig = {
  apiKey: (import.meta.env.VITE_FIREBASE_API_KEY ?? '').trim(),
  authDomain: (import.meta.env.VITE_FIREBASE_AUTH_DOMAIN ?? '').trim(),
  projectId: (import.meta.env.VITE_FIREBASE_PROJECT_ID ?? '').trim(),
  storageBucket: (import.meta.env.VITE_FIREBASE_STORAGE_BUCKET ?? '').trim(),
  messagingSenderId: (import.meta.env.VITE_FIREBASE_MESSAGING_SENDER_ID ?? '').trim(),
  appId: (import.meta.env.VITE_FIREBASE_APP_ID ?? '').trim(),
};

export const isFirebaseConfigured: boolean = Boolean(
  firebaseConfig.apiKey &&
    firebaseConfig.authDomain &&
    firebaseConfig.projectId &&
    firebaseConfig.appId
);

let cachedApp: FirebaseApp | null = null;
let cachedAuth: Auth | null = null;
let cachedDb: Firestore | null = null;

function ensureFirebase(): { app: FirebaseApp; auth: Auth; db: Firestore } | null {
  if (!isFirebaseConfigured) return null;
  if (!cachedApp) {
    cachedApp = getApps().length > 0 ? getApps()[0] : initializeApp(firebaseConfig);
  }
  if (!cachedAuth) {
    cachedAuth = getAuth(cachedApp);
  }
  if (!cachedDb) {
    cachedDb = getFirestore(cachedApp);
  }
  return { app: cachedApp, auth: cachedAuth, db: cachedDb };
}

export function getFirebaseAuth(): Auth | null {
  return ensureFirebase()?.auth ?? null;
}

export function getFirebaseDb(): Firestore | null {
  return ensureFirebase()?.db ?? null;
}

export interface AuthUserSummary {
  uid: string;
  email: string | null;
  displayName: string | null;
  photoURL: string | null;
}

export function toAuthUserSummary(user: User): AuthUserSummary {
  return {
    uid: user.uid,
    email: user.email ?? null,
    displayName: user.displayName ?? null,
    photoURL: user.photoURL ?? null,
  };
}

export function formatFirebaseAuthError(err: unknown): string {
  const code =
    typeof err === 'object' && err !== null && 'code' in err
      ? String((err as { code?: unknown }).code ?? '')
      : '';

  switch (code) {
    case 'auth/invalid-email':
      return 'El correo electrónico no tiene un formato válido.';
    case 'auth/user-disabled':
      return 'Esta cuenta fue deshabilitada. Contacta a soporte.';
    case 'auth/user-not-found':
    case 'auth/wrong-password':
    case 'auth/invalid-credential':
      return 'Correo o contraseña incorrectos. Verifica tus datos.';
    case 'auth/email-already-in-use':
      return 'Ya existe una cuenta registrada con ese correo. Intenta iniciar sesión.';
    case 'auth/weak-password':
      return 'Usa una contraseña de al menos 6 caracteres.';
    case 'auth/too-many-requests':
      return 'Demasiados intentos seguidos. Espera un momento e intenta de nuevo.';
    case 'auth/popup-closed-by-user':
      return 'Cerraste la ventana de Google antes de terminar.';
    case 'auth/popup-blocked':
      return 'Tu navegador bloqueó la ventana de Google. Permite popups para este sitio.';
    case 'auth/unauthorized-domain':
      return 'Este dominio aún no está autorizado en Firebase Auth (Settings → Authorized domains).';
    case 'auth/account-exists-with-different-credential':
      return 'Ese correo ya existe con otro método de acceso. Inicia sesión con correo y contraseña.';
    case 'auth/network-request-failed':
      return 'Sin conexión de red. Revisa tu internet e intenta de nuevo.';
    default:
      return err instanceof Error && err.message
        ? err.message
        : 'No se pudo completar la autenticación. Intenta de nuevo.';
  }
}

export function subscribeToAuthState(
  cb: (user: AuthUserSummary | null) => void
): Unsubscribe {
  const auth = getFirebaseAuth();
  if (!auth) {
    cb(null);
    return () => undefined;
  }
  return onAuthStateChanged(auth, (user) => {
    cb(user ? toAuthUserSummary(user) : null);
  });
}

export async function signInWithGoogle(): Promise<AuthUserSummary> {
  const auth = getFirebaseAuth();
  if (!auth) {
    throw new Error('Firebase Auth aún no está configurado en las variables VITE_FIREBASE_*.');
  }
  const provider = new GoogleAuthProvider();
  provider.setCustomParameters({ prompt: 'select_account' });
  const cred = await signInWithPopup(auth, provider);
  return toAuthUserSummary(cred.user);
}

export async function signInWithEmail(
  email: string,
  password: string
): Promise<AuthUserSummary> {
  const auth = getFirebaseAuth();
  if (!auth) {
    throw new Error('Firebase Auth aún no está configurado en las variables VITE_FIREBASE_*.');
  }
  const cred = await signInWithEmailAndPassword(auth, email.trim(), password);
  return toAuthUserSummary(cred.user);
}

export async function signUpWithEmail(
  email: string,
  password: string,
  displayName?: string
): Promise<AuthUserSummary> {
  const auth = getFirebaseAuth();
  if (!auth) {
    throw new Error('Firebase Auth aún no está configurado en las variables VITE_FIREBASE_*.');
  }
  const cred = await createUserWithEmailAndPassword(auth, email.trim(), password);
  const cleanName = displayName?.trim();
  if (cleanName) {
    try {
      await updateProfile(cred.user, { displayName: cleanName });
    } catch {
      // Non-critical profile display name update failure
    }
  }
  return {
    ...toAuthUserSummary(cred.user),
    displayName: cleanName || cred.user.displayName || null,
  };
}

export async function requestPasswordReset(email: string): Promise<void> {
  const auth = getFirebaseAuth();
  if (!auth) {
    throw new Error('Firebase Auth aún no está configurado en las variables VITE_FIREBASE_*.');
  }
  await sendPasswordResetEmail(auth, email.trim());
}

export async function signOutUser(): Promise<void> {
  const auth = getFirebaseAuth();
  if (!auth) return;
  await signOut(auth);
}
