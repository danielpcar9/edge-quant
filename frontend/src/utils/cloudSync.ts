import {
  doc,
  getDoc,
  onSnapshot,
  serverTimestamp,
  setDoc,
  type Unsubscribe,
} from 'firebase/firestore';
import {
  normalizeLadderState,
  type LadderState,
} from './ladderChallenge';
import {
  areQuinielaCutoffsEqual,
  MAX_SYNCED_QUINIELA_ITEMS,
  normalizeQuinielaBallotState,
  WEEKLY_BALLOT_VERSION,
  type QuinielaBallotItem,
  type QuinielaBallotState,
} from './quinielaSolver';
import {
  type BankrollConfig,
  type TrackedPick,
} from './trackedPicks';
import { getFirebaseDb, type AuthUserSummary } from './firebase';
import { normalizeViewMode, type ViewMode } from './viewMode';

export const CLOUD_SCHEMA_VERSION = 1;
const MAX_SYNCED_PICKS = 500;
const MAX_SYNCED_LADDER_HISTORY = 100;
const MAX_SYNCED_LADDER_STEPS = 100;

export interface SyncedAccountPayload {
  bankroll: BankrollConfig;
  trackedPicks: TrackedPick[];
  ladderState: LadderState;
  quinielaBallot: QuinielaBallotState;
}

export interface RemoteUserDoc extends SyncedAccountPayload {
  schemaVersion: number;
  email: string | null;
  displayName: string | null;
  migratedFromLocalAt: string | null;
  updatedAtMs: number;
}

export type CloudSyncStatus = 'idle' | 'migrating' | 'syncing' | 'synced' | 'error';

/**
 * Recursively strip `undefined` keys from plain objects & arrays because Cloud Firestore
 * rejects `undefined` values. Preserves non-plain objects such as Firestore `FieldValue`
 * sentinels (`serverTimestamp()`), `Date`, `Timestamp`, etc. untouched!
 */
export function stripUndefinedDeep<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((item) => stripUndefinedDeep(item)) as unknown as T;
  }
  if (value !== null && typeof value === 'object') {
    const proto = Object.getPrototypeOf(value);
    if (proto !== Object.prototype && proto !== null) {
      return value;
    }
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (v !== undefined) {
        out[k] = stripUndefinedDeep(v);
      }
    }
    return out as T;
  }
  return value;
}

function sanitizeLadderChallengeForCloud(
  challenge: NonNullable<LadderState['active']>
): NonNullable<LadderState['active']> {
  const safeMode = challenge.mode === 'vault' ? 'vault' : 'classic';
  const safeStatus =
    challenge.status === 'completed' ||
    challenge.status === 'cashed_out' ||
    challenge.status === 'busted'
      ? challenge.status
      : 'active';
  const initial =
    Number.isFinite(challenge.initial_mxn) && challenge.initial_mxn > 0
      ? Math.min(100_000_000, challenge.initial_mxn)
      : 100;
  const target =
    Number.isFinite(challenge.target_mxn) && challenge.target_mxn > 0
      ? Math.min(1_000_000_000, challenge.target_mxn)
      : 1000;
  const vaultPct =
    Number.isFinite(challenge.vault_pct) && challenge.vault_pct >= 0
      ? Math.min(50, challenge.vault_pct)
      : 0;

  return {
    id: String(challenge.id || `ladder_${Date.now()}`).slice(0, 128),
    created_at: String(challenge.created_at || new Date().toISOString()).slice(0, 64),
    ...(challenge.finished_at !== undefined
      ? {
          finished_at:
            challenge.finished_at === null ? null : String(challenge.finished_at).slice(0, 64),
        }
      : {}),
    initial_mxn: initial,
    target_mxn: target,
    mode: safeMode,
    vault_pct: vaultPct,
    status: safeStatus,
    steps: Array.isArray(challenge.steps) ? challenge.steps.slice(0, MAX_SYNCED_LADDER_STEPS) : [],
  };
}

function normalizeBankroll(raw: unknown, fallback: BankrollConfig): BankrollConfig {
  if (!raw || typeof raw !== 'object') return fallback;
  const obj = raw as Record<string, unknown>;
  const bankrollMxn =
    typeof obj.bankrollMxn === 'number' && Number.isFinite(obj.bankrollMxn) && obj.bankrollMxn >= 0
      ? Math.min(100_000_000, obj.bankrollMxn)
      : fallback.bankrollMxn;
  const unitPct =
    typeof obj.unitPct === 'number' && Number.isFinite(obj.unitPct) && obj.unitPct > 0 && obj.unitPct <= 100
      ? obj.unitPct
      : fallback.unitPct;
  const unitMode: 'pct' | 'mxn' = obj.unitMode === 'mxn' ? 'mxn' : 'pct';
  const fixedUnitMxn =
    typeof obj.fixedUnitMxn === 'number' && Number.isFinite(obj.fixedUnitMxn) && obj.fixedUnitMxn >= 0
      ? Math.min(100_000_000, obj.fixedUnitMxn)
      : fallback.fixedUnitMxn;

  return {
    bankrollMxn,
    unitPct,
    unitMode,
    ...(fixedUnitMxn !== undefined ? { fixedUnitMxn } : {}),
  };
}

function normalizeTrackedPicks(raw: unknown): TrackedPick[] {
  if (!Array.isArray(raw)) return [];
  const valid: TrackedPick[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const p = item as Partial<TrackedPick>;
    if (typeof p.id !== 'string' || typeof p.game_id !== 'string') continue;
    valid.push(item as TrackedPick);
    if (valid.length >= MAX_SYNCED_PICKS) break;
  }
  return valid;
}

export function stableAccountDigest(state: SyncedAccountPayload): string {
  return JSON.stringify(
    stripUndefinedDeep({
      bankroll: state.bankroll,
      trackedPicks: state.trackedPicks.slice(0, MAX_SYNCED_PICKS),
      ladderState: {
        active: state.ladderState.active,
        history: state.ladderState.history.slice(0, MAX_SYNCED_LADDER_HISTORY),
      },
      quinielaBallot: normalizeQuinielaBallotState(state.quinielaBallot),
    })
  );
}

/**
 * Lossless merge between local browser state and existing Firestore cloud state.
 * - Never loses picks from either device (union by `pick.id`, preferring settled results over pending).
 * - Preserves active ladder and unions ladder history by challenge `id`.
 * - Preserves weekly Quiniela ballot & user-selected answers (adopts local when cloud is empty,
 *   unions extra questions by `id`, and fills unanswered cloud slots from matching local answers).
 * - Preserves customized local bankroll if cloud still has empty/default state.
 */
export function mergeLocalAndCloudState(
  local: SyncedAccountPayload,
  remote: SyncedAccountPayload | null
): { merged: SyncedAccountPayload; needsCloudWrite: boolean; migratedCount: number } {
  const localQuiniela = normalizeQuinielaBallotState(local.quinielaBallot);

  if (!remote) {
    const localLadderCount =
      (local.ladderState.active !== null ? 1 : 0) + local.ladderState.history.length;
    const migratedCount =
      local.trackedPicks.length + localLadderCount + localQuiniela.items.length;
    return {
      merged: {
        bankroll: local.bankroll,
        trackedPicks: local.trackedPicks.slice(0, MAX_SYNCED_PICKS),
        ladderState: {
          active: local.ladderState.active,
          history: local.ladderState.history.slice(0, MAX_SYNCED_LADDER_HISTORY),
        },
        quinielaBallot: localQuiniela,
      },
      needsCloudWrite: true,
      migratedCount,
    };
  }

  // Merge trackedPicks by id (never discard local picks that aren't in cloud yet)
  const pickMap = new Map<string, TrackedPick>();
  for (const rp of remote.trackedPicks) {
    pickMap.set(rp.id, rp);
  }
  let addedFromLocal = 0;
  for (const lp of local.trackedPicks) {
    const existing = pickMap.get(lp.id);
    if (!existing) {
      pickMap.set(lp.id, lp);
      addedFromLocal += 1;
    } else if ((existing.result ?? 'pending') === 'pending' && (lp.result ?? 'pending') !== 'pending') {
      // Preserve settled local outcome if cloud still had pending
      pickMap.set(lp.id, lp);
      addedFromLocal += 1;
    }
  }
  const mergedPicks = Array.from(pickMap.values())
    .sort((a, b) => new Date(b.added_at).getTime() - new Date(a.added_at).getTime())
    .slice(0, MAX_SYNCED_PICKS);

  // Merge ladderState (preserve remote active if present, else adopt local active; union history)
  const historyMap = new Map(remote.ladderState.history.map((h) => [h.id, h]));
  for (const lh of local.ladderState.history) {
    if (!historyMap.has(lh.id)) {
      historyMap.set(lh.id, lh);
      addedFromLocal += 1;
    }
  }
  const mergedActive = remote.ladderState.active ?? local.ladderState.active;
  if (!remote.ladderState.active && local.ladderState.active) {
    addedFromLocal += 1;
  }
  const mergedHistory = Array.from(historyMap.values())
    .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime())
    .slice(0, MAX_SYNCED_LADDER_HISTORY);

  // Merge quinielaBallot (lossless migration & union by question id)
  const remoteQuiniela = normalizeQuinielaBallotState(remote.quinielaBallot);
  let mergedQuinielaItems: QuinielaBallotItem[];
  if (remoteQuiniela.items.length === 0 && localQuiniela.items.length > 0) {
    mergedQuinielaItems = localQuiniela.items.slice(0, MAX_SYNCED_QUINIELA_ITEMS);
    addedFromLocal += mergedQuinielaItems.length;
  } else if (localQuiniela.items.length === 0) {
    mergedQuinielaItems = remoteQuiniela.items.slice(0, MAX_SYNCED_QUINIELA_ITEMS);
  } else {
    mergedQuinielaItems = remoteQuiniela.items.map((item) => ({ ...item }));
    const indexById = new Map<string, number>();
    mergedQuinielaItems.forEach((item, idx) => indexById.set(item.id, idx));

    for (const li of localQuiniela.items) {
      const existingIdx = indexById.get(li.id);
      if (existingIdx === undefined) {
        if (mergedQuinielaItems.length < MAX_SYNCED_QUINIELA_ITEMS) {
          indexById.set(li.id, mergedQuinielaItems.length);
          mergedQuinielaItems.push({ ...li });
          addedFromLocal += 1;
        }
      } else {
        const ri = mergedQuinielaItems[existingIdx];
        if (
          !ri.selectedOptionKey &&
          li.selectedOptionKey &&
          ri.gameId === li.gameId &&
          ri.questionType === li.questionType &&
          areQuinielaCutoffsEqual(ri.cutoffs, li.cutoffs)
        ) {
          mergedQuinielaItems[existingIdx] = {
            ...ri,
            selectedOptionKey: li.selectedOptionKey,
          };
          addedFromLocal += 1;
        }
      }
    }
  }
  const mergedQuiniela: QuinielaBallotState = {
    version: WEEKLY_BALLOT_VERSION,
    items: mergedQuinielaItems.slice(0, MAX_SYNCED_QUINIELA_ITEMS),
  };

  // Bankroll: prefer remote unless remote has 0 picks & default $10,000 while local was customized
  const remoteIsUntouchedDefault =
    remote.trackedPicks.length === 0 &&
    remote.bankroll.bankrollMxn === 10000 &&
    remote.bankroll.unitPct === 1;
  const localWasCustomized =
    local.bankroll.bankrollMxn !== 10000 ||
    local.bankroll.unitPct !== 1 ||
    local.bankroll.unitMode === 'mxn';
  const mergedBankroll =
    remoteIsUntouchedDefault && localWasCustomized ? local.bankroll : remote.bankroll;

  const merged: SyncedAccountPayload = {
    bankroll: mergedBankroll,
    trackedPicks: mergedPicks,
    ladderState: {
      active: mergedActive,
      history: mergedHistory,
    },
    quinielaBallot: mergedQuiniela,
  };

  const needsCloudWrite =
    stableAccountDigest(merged) !== stableAccountDigest(remote);

  return { merged, needsCloudWrite, migratedCount: addedFromLocal };
}

export async function writeUserCloudState(
  user: AuthUserSummary,
  state: SyncedAccountPayload,
  migratedFromLocalAt: string | null = null
): Promise<void> {
  const db = getFirebaseDb();
  if (!db) return;

  const safeBankroll = normalizeBankroll(state.bankroll, {
    bankrollMxn: 10000,
    unitPct: 1,
    unitMode: 'pct',
  });
  const safeActive = state.ladderState.active
    ? sanitizeLadderChallengeForCloud(state.ladderState.active)
    : null;
  const safeHistory = state.ladderState.history
    .slice(0, MAX_SYNCED_LADDER_HISTORY)
    .map((h) => sanitizeLadderChallengeForCloud(h));
  const safeQuiniela = normalizeQuinielaBallotState(state.quinielaBallot);

  const cleanData = stripUndefinedDeep({
    schemaVersion: CLOUD_SCHEMA_VERSION,
    email: user.email ?? null,
    displayName: user.displayName ? user.displayName.slice(0, 120) : null,
    bankroll: safeBankroll,
    trackedPicks: state.trackedPicks.slice(0, MAX_SYNCED_PICKS),
    ladderState: {
      active: safeActive,
      history: safeHistory,
    },
    quinielaBallot: safeQuiniela,
    migratedFromLocalAt: migratedFromLocalAt ? migratedFromLocalAt.slice(0, 64) : null,
    updatedAtMs: Date.now(),
  });

  // Reemplaza por completo cada campo de la cuenta (igual que `merge: false`), pero deja intacto
  // `viewMode`, que se escribe aparte con `writeUserViewMode`.
  const payload = { ...cleanData, updatedAt: serverTimestamp() };
  await setDoc(doc(db, 'users', user.uid), payload, { mergeFields: Object.keys(payload) });
}

/** Lee el modo de vista guardado en el perfil (null si falta o no es válido). */
export function readRemoteViewMode(data: Record<string, unknown> | undefined): ViewMode | null {
  return normalizeViewMode(data?.viewMode);
}

/**
 * Guarda solo la preferencia Simple/PRO en `users/{uid}` (merge). No toca picks, banca, escalera
 * ni quiniela, y queda fuera de `stableAccountDigest`, así que no dispara la sincronización de la
 * cuenta. Requiere que el documento ya exista (se llama después del arranque) y las reglas con
 * `viewMode`; si se rechaza, la preferencia sigue en localStorage.
 */
export async function writeUserViewMode(uid: string, mode: ViewMode): Promise<void> {
  const db = getFirebaseDb();
  if (!db) return;
  await setDoc(
    doc(db, 'users', uid),
    { viewMode: mode, updatedAtMs: Date.now(), updatedAt: serverTimestamp() },
    { merge: true }
  );
}

export async function bootstrapUserCloudSync(
  user: AuthUserSummary,
  localState: SyncedAccountPayload
): Promise<{
  merged: SyncedAccountPayload;
  migratedCount: number;
  migratedFromLocalAt: string | null;
  remoteViewMode: ViewMode | null;
}> {
  const db = getFirebaseDb();
  if (!db) {
    return { merged: localState, migratedCount: 0, migratedFromLocalAt: null, remoteViewMode: null };
  }

  const ref = doc(db, 'users', user.uid);
  const snap = await getDoc(ref);

  let remoteState: SyncedAccountPayload | null = null;
  let existingMigratedAt: string | null = null;
  let remoteViewMode: ViewMode | null = null;

  if (snap.exists()) {
    const data = snap.data();
    remoteViewMode = readRemoteViewMode(data);
    existingMigratedAt =
      typeof data.migratedFromLocalAt === 'string' ? data.migratedFromLocalAt : null;
    remoteState = {
      bankroll: normalizeBankroll(data.bankroll, localState.bankroll),
      trackedPicks: normalizeTrackedPicks(data.trackedPicks),
      ladderState: normalizeLadderState(data.ladderState),
      quinielaBallot: normalizeQuinielaBallotState(data.quinielaBallot),
    };
  }

  const { merged, needsCloudWrite, migratedCount } = mergeLocalAndCloudState(
    localState,
    remoteState
  );

  const migratedAt =
    existingMigratedAt ?? (migratedCount > 0 || !snap.exists() ? new Date().toISOString() : null);

  if (needsCloudWrite) {
    await writeUserCloudState(user, merged, migratedAt);
  }

  return { merged, migratedCount, migratedFromLocalAt: migratedAt, remoteViewMode };
}

export function subscribeUserCloudState(
  uid: string,
  fallbackBankroll: BankrollConfig,
  onRemoteState: (state: SyncedAccountPayload, viewMode: ViewMode | null) => void,
  onError?: (err: Error) => void
): Unsubscribe {
  const db = getFirebaseDb();
  if (!db) return () => undefined;

  return onSnapshot(
    doc(db, 'users', uid),
    (snap) => {
      if (!snap.exists() || snap.metadata.hasPendingWrites) return;
      const data = snap.data();
      onRemoteState({
        bankroll: normalizeBankroll(data.bankroll, fallbackBankroll),
        trackedPicks: normalizeTrackedPicks(data.trackedPicks),
        ladderState: normalizeLadderState(data.ladderState),
        quinielaBallot: normalizeQuinielaBallotState(data.quinielaBallot),
      }, readRemoteViewMode(data));
    },
    (err) => {
      onError?.(err);
    }
  );
}
