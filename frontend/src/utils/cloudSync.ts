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
  type BankrollConfig,
  type TrackedPick,
} from './trackedPicks';
import { getFirebaseDb, type AuthUserSummary } from './firebase';

export const CLOUD_SCHEMA_VERSION = 1;
const MAX_SYNCED_PICKS = 500;
const MAX_SYNCED_LADDER_HISTORY = 100;
const MAX_SYNCED_LADDER_STEPS = 100;

export interface SyncedAccountPayload {
  bankroll: BankrollConfig;
  trackedPicks: TrackedPick[];
  ladderState: LadderState;
}

export interface RemoteUserDoc extends SyncedAccountPayload {
  schemaVersion: number;
  email: string | null;
  displayName: string | null;
  migratedFromLocalAt: string | null;
  updatedAtMs: number;
}

export type CloudSyncStatus = 'idle' | 'migrating' | 'syncing' | 'synced' | 'error';

/** Recursively strip `undefined` keys because Cloud Firestore rejects undefined values. */
export function stripUndefinedDeep<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((item) => stripUndefinedDeep(item)) as unknown as T;
  }
  if (value !== null && typeof value === 'object') {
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
    })
  );
}

/**
 * Lossless merge between local browser state and existing Firestore cloud state.
 * - Never loses picks from either device (union by `pick.id`, preferring settled results over pending).
 * - Preserves active ladder and unions ladder history by challenge `id`.
 * - Preserves customized local bankroll if cloud still has empty/default state.
 */
export function mergeLocalAndCloudState(
  local: SyncedAccountPayload,
  remote: SyncedAccountPayload | null
): { merged: SyncedAccountPayload; needsCloudWrite: boolean; migratedCount: number } {
  if (!remote) {
    const hasLocalData =
      local.trackedPicks.length > 0 ||
      local.ladderState.active !== null ||
      local.ladderState.history.length > 0;
    return {
      merged: {
        bankroll: local.bankroll,
        trackedPicks: local.trackedPicks.slice(0, MAX_SYNCED_PICKS),
        ladderState: {
          active: local.ladderState.active,
          history: local.ladderState.history.slice(0, MAX_SYNCED_LADDER_HISTORY),
        },
      },
      needsCloudWrite: true,
      migratedCount: hasLocalData ? local.trackedPicks.length : 0,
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
    ? {
        ...state.ladderState.active,
        steps: state.ladderState.active.steps.slice(0, MAX_SYNCED_LADDER_STEPS),
      }
    : null;
  const safeHistory = state.ladderState.history.slice(0, MAX_SYNCED_LADDER_HISTORY).map((h) => ({
    ...h,
    steps: h.steps.slice(0, MAX_SYNCED_LADDER_STEPS),
  }));

  const payload = stripUndefinedDeep({
    schemaVersion: CLOUD_SCHEMA_VERSION,
    email: user.email ?? null,
    displayName: user.displayName ? user.displayName.slice(0, 120) : null,
    bankroll: safeBankroll,
    trackedPicks: state.trackedPicks.slice(0, MAX_SYNCED_PICKS),
    ladderState: {
      active: safeActive,
      history: safeHistory,
    },
    migratedFromLocalAt,
    updatedAtMs: Date.now(),
    updatedAt: serverTimestamp(),
  });

  await setDoc(doc(db, 'users', user.uid), payload, { merge: false });
}

export async function bootstrapUserCloudSync(
  user: AuthUserSummary,
  localState: SyncedAccountPayload
): Promise<{
  merged: SyncedAccountPayload;
  migratedCount: number;
  migratedFromLocalAt: string | null;
}> {
  const db = getFirebaseDb();
  if (!db) {
    return { merged: localState, migratedCount: 0, migratedFromLocalAt: null };
  }

  const ref = doc(db, 'users', user.uid);
  const snap = await getDoc(ref);

  let remoteState: SyncedAccountPayload | null = null;
  let existingMigratedAt: string | null = null;

  if (snap.exists()) {
    const data = snap.data();
    existingMigratedAt =
      typeof data.migratedFromLocalAt === 'string' ? data.migratedFromLocalAt : null;
    remoteState = {
      bankroll: normalizeBankroll(data.bankroll, localState.bankroll),
      trackedPicks: normalizeTrackedPicks(data.trackedPicks),
      ladderState: normalizeLadderState(data.ladderState),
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

  return { merged, migratedCount, migratedFromLocalAt: migratedAt };
}

export function subscribeUserCloudState(
  uid: string,
  fallbackBankroll: BankrollConfig,
  onRemoteState: (state: SyncedAccountPayload) => void,
  onError?: (err: Error) => void
): Unsubscribe {
  const db = getFirebaseDb();
  if (!db) return () => undefined;

  return onSnapshot(
    doc(db, 'users', uid),
    (snap) => {
      if (!snap.exists()) return;
      const data = snap.data();
      onRemoteState({
        bankroll: normalizeBankroll(data.bankroll, fallbackBankroll),
        trackedPicks: normalizeTrackedPicks(data.trackedPicks),
        ladderState: normalizeLadderState(data.ladderState),
      });
    },
    (err) => {
      onError?.(err);
    }
  );
}
