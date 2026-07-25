'use client';

import { useEffect, useState } from 'react';

const PHASES = ['breathe in', 'hold', 'breathe out', 'hold'] as const;

export default function Breathing({ onClose }: { onClose: () => void }) {
  const [phase, setPhase] = useState(0);

  useEffect(() => {
    const t = setInterval(() => setPhase((p) => (p + 1) % 4), 4000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', esc);
    return () => window.removeEventListener('keydown', esc);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-ink/70 backdrop-blur-sm"
      role="dialog"
      aria-label="Box breathing exercise"
      onClick={onClose}
    >
      <div
        className="relative flex h-72 w-72 items-center justify-center"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="breathe-circle absolute inset-0 rounded-full bg-sage/25" />
        <div className="breathe-circle absolute inset-6 rounded-full bg-sage/30" />
        <div className="breathe-circle absolute inset-12 rounded-full bg-sage/40" />
        <p className="relative z-10 font-display text-2xl text-paper">
          {PHASES[phase]}
        </p>
      </div>
      <p className="mt-8 font-mono text-xs text-paper/70">
        box breathing · 4s each phase · click anywhere to close
      </p>
    </div>
  );
}
