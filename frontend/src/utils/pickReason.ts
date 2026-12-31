import type { ActiveSignal } from '../types';
import { buildSignalSummaryContext, buildTopFiveProofLines, getShortTeamMascot } from './signalSummary';
import { isMarketOnlySignal } from './viewMode';

/** «Memphis Grizzlies» → «Grizzlies», para que el partido quepa en una línea. */
export function teamName(team: string): string {
  return getShortTeamMascot(team)
    .toLowerCase()
    .replace(/(^|\s)\S/g, (c) => c.toUpperCase());
}

/**
 * Por qué está la jugada, en una línea bajo el título. Si solo la sostiene el dinero del mercado,
 * lo dice: un Pick con valor negativo sin explicación se lee como un error.
 */
export function buildReason(signal: ActiveSignal): string | null {
  if (isMarketOnlySignal(signal)) {
    const { sideMoney, sideBets } = buildSignalSummaryContext(signal);
    return sideMoney !== null && sideBets !== null
      ? `${sideMoney.toFixed(0)}% del dinero con ${sideBets.toFixed(0)}% de las apuestas; el modelo no lo confirma.`
      : 'El dinero fuerte se movió a este lado, pero el modelo no lo confirma.';
  }
  return buildTopFiveProofLines(signal).find((p) => p.kind !== 'model')?.text ?? null;
}
