import { DetailSheet, ReadScoreBar, sampleSignals } from 'oddslock-ui';

/** `variant="side"`: panel lateral desde 1024 px y hoja inferior en móvil. `dialog`: centrado desde 640 px. */
export const Dialogo = () => (
  <DetailSheet open onClose={() => {}} variant="dialog" title="GSW +8.5" subtitle="Golden State Warriors en Phoenix Suns">
    <ReadScoreBar signal={sampleSignals.pick} awayAbbr="GSW" homeAbbr="PHX" limeKey="away" />
  </DetailSheet>
);
