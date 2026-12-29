/**
 * Entrada de librería para /design-sync: reexporta los componentes reutilizables REALES de
 * frontend/src (la app no tiene build de librería). Aquí no se implementa nada.
 * Las pantallas completas, AuthModal (Firebase) e InstallAppButton quedan fuera a propósito.
 */
export { AmbientGrid } from '../../frontend/src/components/AmbientGrid';
export { AnimatedNumber } from '../../frontend/src/components/AnimatedNumber';
export { BankrollEquityChart } from '../../frontend/src/components/BankrollEquityChart';
export { BrandMark, BrandLockup } from '../../frontend/src/components/BrandMark';
export { CleanTooltip } from '../../frontend/src/components/CleanTooltip';
export { CloudNotice } from '../../frontend/src/components/CloudNotice';
export { CumulativeClvChart } from '../../frontend/src/components/CumulativeClvChart';
export { DashedTeaserCard } from '../../frontend/src/components/DashedTeaserCard';
export { DayFilterDropdown } from '../../frontend/src/components/DayFilterDropdown';
export { DetailSheet } from '../../frontend/src/components/DetailSheet';
export { FieldHint } from '../../frontend/src/components/FieldHint';
export { HeroMetrics } from '../../frontend/src/components/HeroMetrics';
export { LadderProgressTrack } from '../../frontend/src/components/LadderProgressTrack';
export { LineAxis } from '../../frontend/src/components/LineAxis';
export { LivePickScore } from '../../frontend/src/components/LivePickScore';
export { MiniL10Bars } from '../../frontend/src/components/MiniL10Bars';
export { MoneySplitBar } from '../../frontend/src/components/MoneySplitBar';
export { MorphIcon } from '../../frontend/src/components/MorphIcon';
export { NeonNavIcon } from '../../frontend/src/components/NeonNavIcon';
export { PillarDots } from '../../frontend/src/components/PillarDots';
export { ProbabilityBridge } from '../../frontend/src/components/ProbabilityBridge';
export { RubberScroll } from '../../frontend/src/components/RubberScroll';
export { TeamLogo, MatchupLogos } from '../../frontend/src/components/TeamLogo';
export { ThemeToggle } from '../../frontend/src/components/ThemeToggle';
export { TopFiveCard } from '../../frontend/src/components/TopFiveCard';
export { TopFiveCarousel } from '../../frontend/src/components/TopFiveCarousel';
export {
  TopFiveLineChart,
  TopFiveProbChart,
  TopFiveValueChart,
} from '../../frontend/src/components/TopFiveCharts';
export { AltLinePricer } from '../../frontend/src/components/signal-detail/AltLinePricer';
export { DetailHeader } from '../../frontend/src/components/signal-detail/DetailHeader';
export { MarginHistogram } from '../../frontend/src/components/signal-detail/MarginHistogram';
export { MatchupPanel } from '../../frontend/src/components/signal-detail/MatchupPanel';
export { ProjectedBoxScore } from '../../frontend/src/components/signal-detail/ProjectedBoxScore';
export { ReadDistribution } from '../../frontend/src/components/signal-detail/ReadDistribution';
export { ReadScoreBar } from '../../frontend/src/components/signal-detail/ReadScoreBar';
export { ChartContainer } from '../../frontend/src/components/ui/chart';
export * from '../../frontend/src/components/ui/dropdown-menu';
export * from '../../frontend/src/components/ui/popover';
export * from '../../frontend/src/components/ui/toggle-group';

// Funciones puras que los componentes necesitan para recibir datos con la forma correcta.
export { modelDistribution } from '../../frontend/src/utils/lineModel';
export {
  computeBankrollSummary,
  formatAmericanOdds,
  formatMxn,
  formatSignedMxn,
  signalToTrackedPick,
} from '../../frontend/src/utils/trackedPicks';
export {
  computeLadderMetrics,
  projectLadderRoadmap,
} from '../../frontend/src/utils/ladderChallenge';

export * as Icons from './icons';
export * as Recharts from './recharts';
export * from './samples';
