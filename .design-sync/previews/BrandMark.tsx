import { type ReactNode } from 'react';
import { BrandMark } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Tamanos = () => (
  <Lienzo w={320}>
    <div className="flex items-center gap-4">
      <BrandMark className="h-5 w-5" />
      <BrandMark className="h-8 w-8" />
      <BrandMark className="h-14 w-14" />
    </div>
  </Lienzo>
);
