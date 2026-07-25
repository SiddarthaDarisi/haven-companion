'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { API, deleteAllSessions, deleteSession } from '@/lib/api';

interface SessionRow {
  id: number;
  started: number;
  ended: number | null;
  summary: string | null;
  n: number;
}

export default function SessionsPage() {
  const [rows, setRows] = useState<SessionRow[] | null>(null);
  const [err, setErr] = useState(false);
  const [confirmWipe, setConfirmWipe] = useState(false);

  function load() {
    fetch(`${API}/api/sessions`)
      .then((r) => r.json())
      .then(setRows)
      .catch(() => setErr(true));
  }
  useEffect(load, []);

  async function removeOne(id: number) {
    try {
      await deleteSession(id);
    } catch {
      setErr(true);
      return;
    }
    load();
  }

  async function wipeAll() {
    if (!confirmWipe) {
      setConfirmWipe(true);
      setTimeout(() => setConfirmWipe(false), 4000);
      return;
    }
    try {
      await deleteAllSessions();
    } catch {
      setErr(true);
      return;
    }
    setConfirmWipe(false);
    load();
  }

  if (err)
    return (
      <p className="mx-auto mt-16 max-w-md rounded-2xl border border-ember/30 bg-ember/5 p-4 text-center text-sm text-ember">
        Could not reach the local model server on port 8008.
      </p>
    );
  if (!rows)
    return (
      <p className="mt-16 text-center font-mono text-sm text-ink/50">loading…</p>
    );

  return (
    <div className="mx-auto max-w-3xl px-6 py-10">
      <div className="flex items-baseline justify-between">
        <h1 className="font-display text-3xl font-semibold">Past sessions</h1>
        {rows.length > 0 && (
          <button
            onClick={wipeAll}
            className={`font-mono text-[0.7rem] underline underline-offset-2 transition ${
              confirmWipe ? 'text-ember' : 'text-ink/45 hover:text-ink'
            }`}
          >
            {confirmWipe ? 'click again to erase everything' : 'clear all data'}
          </button>
        )}
      </div>
      <p className="mt-2 text-sm text-ink/60">
        Haven writes itself a short note after each session — this is the
        memory it carries into the next conversation. All of it lives in one
        SQLite file on this machine, and you can erase any of it, any time.
      </p>
      {rows.length === 0 && (
        <p className="mt-10 text-sm text-ink/50">
          No sessions yet — go have a conversation.
        </p>
      )}
      <div className="mt-8 space-y-4">
        {rows.map((s) => (
          <div key={s.id} className="glass msg-in rounded-2xl p-5">
            <div className="flex items-baseline justify-between">
              <p className="font-mono text-[0.65rem] uppercase tracking-[0.15em] text-ink/50">
                session {s.id} · {new Date(s.started * 1000).toLocaleString()}
              </p>
              <p className="font-mono text-[0.65rem] text-ink/40">
                {s.n} messages
              </p>
            </div>
            <p className="mt-3 text-[0.95rem] leading-relaxed text-ink/80">
              {s.summary ?? (
                <span className="italic text-ink/40">
                  session still open — no summary yet
                </span>
              )}
            </p>
            <div className="mt-4 flex items-center gap-4">
              <Link
                href={`/?session=${s.id}`}
                className="rounded-full bg-sage px-4 py-1.5 text-xs font-medium text-paper transition hover:brightness-110"
              >
                continue this session
              </Link>
              <button
                onClick={() => removeOne(s.id)}
                className="font-mono text-[0.7rem] text-ink/45 underline underline-offset-2 hover:text-ember"
              >
                delete
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
