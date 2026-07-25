'use client';

import { useEffect, useMemo, useState } from 'react';
import { fetchMood, type MoodPoint } from '@/lib/api';

// Mood trends need real data before they mean anything: the chart unlocks
// after this many sessions and this many minutes of conversation.
const MIN_SESSIONS = 5;
const MIN_MINUTES = 10;

// 4 charted series — validated categorical palette; the rest fold into the
// per-message chips below.
const SERIES: { key: string; color: string }[] = [
  { key: 'joy', color: '#177A53' },
  { key: 'sadness', color: '#3C63C4' },
  { key: 'fear', color: '#A33A8E' },
  { key: 'anger', color: '#D05F1E' },
];

const W = 800;
const H = 300;
const M = { top: 20, right: 20, bottom: 34, left: 44 };
const PW = W - M.left - M.right;
const PH = H - M.top - M.bottom;

export default function MoodDashboard() {
  const [points, setPoints] = useState<MoodPoint[] | null>(null);
  const [err, setErr] = useState(false);
  const [hover, setHover] = useState<number | null>(null);

  useEffect(() => {
    fetchMood().then(setPoints).catch(() => setErr(true));
  }, []);

  const view = useMemo(() => {
    if (!points || points.length === 0) return null;
    const xs = points.map((_, i) => i);
    const x = (i: number) =>
      M.left + (xs.length === 1 ? PW / 2 : (i / (xs.length - 1)) * PW);
    const y = (v: number) => M.top + (1 - v) * PH;
    return { x, y };
  }, [points]);

  if (err)
    return (
      <p className="mx-auto mt-16 max-w-md rounded-lg border border-ember/30 bg-ember/5 p-4 text-center text-sm text-ember">
        Could not reach the local model server on port 8008 — is app/server.py
        running?
      </p>
    );
  if (!points)
    return (
      <p className="mt-16 text-center font-mono text-sm text-ink/50">loading…</p>
    );

  // progress toward unlocking the chart
  const bySession = new Map<number, number[]>();
  for (const p of points) {
    const arr = bySession.get(p.session_id) ?? [];
    arr.push(p.ts);
    bySession.set(p.session_id, arr);
  }
  const nSessions = bySession.size;
  const totalMinutes = Array.from(bySession.values()).reduce(
    (sum, ts) => sum + (Math.max(...ts) - Math.min(...ts)) / 60,
    0
  );
  const unlocked = nSessions >= MIN_SESSIONS && totalMinutes >= MIN_MINUTES;

  if (!unlocked)
    return (
      <div className="mx-auto mt-16 max-w-md px-6">
        <div className="glass rounded-2xl p-6 text-center">
          <p className="font-display text-xl text-ink/80">
            Your mood picture is still forming
          </p>
          <p className="mt-2 text-sm leading-relaxed text-ink/55">
            A trend needs real data before it means anything. The mood chart
            unlocks after {MIN_SESSIONS} sessions and {MIN_MINUTES} minutes of
            conversation — everything you say is already being scored and
            saved, entirely on this machine.
          </p>
          <div className="mt-6 space-y-4 text-left">
            <div>
              <div className="flex justify-between font-mono text-[0.7rem] text-ink/55">
                <span>sessions</span>
                <span>
                  {Math.min(nSessions, MIN_SESSIONS)} / {MIN_SESSIONS}
                </span>
              </div>
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-ink/10">
                <div
                  className="h-full rounded-full bg-sage transition-all"
                  style={{ width: `${Math.min(100, (nSessions / MIN_SESSIONS) * 100)}%` }}
                />
              </div>
            </div>
            <div>
              <div className="flex justify-between font-mono text-[0.7rem] text-ink/55">
                <span>minutes of conversation</span>
                <span>
                  {Math.min(totalMinutes, MIN_MINUTES).toFixed(1)} / {MIN_MINUTES}
                </span>
              </div>
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-ink/10">
                <div
                  className="h-full rounded-full bg-harbor transition-all"
                  style={{ width: `${Math.min(100, (totalMinutes / MIN_MINUTES) * 100)}%` }}
                />
              </div>
            </div>
          </div>
        </div>
      </div>
    );

  const hoverPt = hover != null ? points[hover] : null;

  return (
    <div className="mx-auto max-w-4xl px-6 py-10">
      <h1 className="font-display text-3xl font-semibold">Mood over time</h1>
      <p className="mt-2 max-w-2xl text-sm text-ink/60">
        Each point is one of your messages, scored by the DistilRoBERTa emotion
        classifier (grouped to Ekman categories). Hover to inspect.
      </p>

      <figure className="mt-8 rounded-xl border border-ink/10 bg-white/50 p-5">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full"
          role="img"
          aria-label="Line chart of emotion intensity per message over time"
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const px = ((e.clientX - rect.left) / rect.width) * W;
            const i = Math.round(((px - M.left) / PW) * (points.length - 1));
            setHover(Math.max(0, Math.min(points.length - 1, i)));
          }}
          onMouseLeave={() => setHover(null)}
        >
          {[0, 0.5, 1].map((t) => (
            <g key={t}>
              <line
                x1={M.left}
                x2={W - M.right}
                y1={view!.y(t)}
                y2={view!.y(t)}
                stroke="#23312E"
                strokeOpacity="0.08"
              />
              <text
                x={M.left - 8}
                y={view!.y(t) + 4}
                textAnchor="end"
                fontSize="10.5"
                className="fill-ink/50"
                fontFamily="var(--font-plex-mono)"
              >
                {t}
              </text>
            </g>
          ))}
          <text
            x={W / 2}
            y={H - 6}
            textAnchor="middle"
            fontSize="10.5"
            className="fill-ink/50"
            fontFamily="var(--font-plex-mono)"
          >
            messages, oldest → newest
          </text>

          {SERIES.map((s) => (
            <path
              key={s.key}
              d={points
                .map(
                  (p, i) =>
                    `${i === 0 ? 'M' : 'L'} ${view!.x(i).toFixed(1)} ${view!
                      .y(p.ekman[s.key] ?? 0)
                      .toFixed(1)}`
                )
                .join(' ')}
              fill="none"
              stroke={s.color}
              strokeWidth="2"
            />
          ))}

          {hoverPt && (
            <g>
              <line
                x1={view!.x(hover!)}
                x2={view!.x(hover!)}
                y1={M.top}
                y2={H - M.bottom}
                stroke="#23312E"
                strokeOpacity="0.25"
              />
              {SERIES.map((s) => (
                <circle
                  key={s.key}
                  cx={view!.x(hover!)}
                  cy={view!.y(hoverPt.ekman[s.key] ?? 0)}
                  r="4"
                  fill={s.color}
                  stroke="#F2EFE7"
                  strokeWidth="2"
                />
              ))}
            </g>
          )}
        </svg>
        <div className="mt-2 flex flex-wrap items-center gap-4 font-mono text-[0.7rem] text-ink/60">
          {SERIES.map((s) => (
            <span key={s.key} className="flex items-center gap-1.5">
              <span
                className="inline-block h-0.5 w-5"
                style={{ background: s.color }}
              />
              {s.key}
            </span>
          ))}
        </div>
      </figure>

      {hoverPt && (
        <div className="mt-4 rounded-lg border border-ink/10 bg-white/60 p-4 text-sm">
          <p className="font-mono text-[0.65rem] uppercase tracking-[0.15em] text-ink/50">
            {new Date(hoverPt.ts * 1000).toLocaleString()} · session{' '}
            {hoverPt.session_id}
          </p>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {hoverPt.top.map(([label, p]) => (
              <span
                key={label}
                className="rounded-full bg-ink/5 px-2 py-0.5 font-mono text-[0.65rem] text-ink/70"
              >
                {label} {(p * 100).toFixed(0)}%
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
