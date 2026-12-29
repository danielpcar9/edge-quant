import { type ReactNode } from 'react';
import { ChartContainer, Recharts } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const datos = [
  { dia: 'Lun', clv: 0.4 }, { dia: 'Mar', clv: -0.2 }, { dia: 'Mié', clv: 0.7 },
  { dia: 'Jue', clv: 0.3 }, { dia: 'Vie', clv: -0.5 }, { dia: 'Sáb', clv: 0.9 },
];

/** Usa siempre las piezas de `Recharts` del bundle: comparten contexto con ChartContainer. */
export const BarrasPorDia = () => (
  <Lienzo>
    <p className="mb-3 text-small font-semibold">CLV por día (pts)</p>
    <ChartContainer config={{ clv: { label: 'CLV', color: 'var(--chart-pos)' } }} style={{ height: 180, width: '100%' }}>
      <Recharts.BarChart data={datos} margin={{ left: 0, right: 0 }}>
        <Recharts.CartesianGrid vertical={false} stroke="var(--divider-subtle)" />
        <Recharts.XAxis dataKey="dia" tickLine={false} axisLine={false} tick={{ fill: 'var(--text-muted)' }} />
        <Recharts.ReferenceLine y={0} stroke="var(--divider-mid)" />
        <Recharts.Bar dataKey="clv" radius={4} isAnimationActive={false}>
          {datos.map((d) => <Recharts.Cell key={d.dia} fill={d.clv >= 0 ? 'var(--color-clv)' : 'var(--chart-neg)'} />)}
        </Recharts.Bar>
      </Recharts.BarChart>
    </ChartContainer>
  </Lienzo>
);
