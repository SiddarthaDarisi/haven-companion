'use client';

import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';

export default function Nav() {
  const path = usePathname();
  const router = useRouter();
  const link = (href: string, label: string) => (
    <Link
      href={href}
      className={`rounded-full px-4 py-1.5 text-sm transition ${
        path === href
          ? 'bg-sage text-paper'
          : 'text-ink/70 hover:bg-ink/5 hover:text-ink'
      }`}
    >
      {label}
    </Link>
  );
  return (
    <nav className="glass sticky top-0 z-20 border-x-0 border-t-0">
      <div className="mx-auto flex max-w-4xl items-center justify-between px-6 py-3">
        <div className="flex items-center gap-3">
          <button
            onClick={() => router.push(`/?new=${Date.now()}`)}
            aria-label="Start a new chat"
            title="Start a new chat"
            className="flex h-8 w-8 items-center justify-center rounded-full border border-ink/15 text-lg leading-none text-ink/60 transition hover:border-sage hover:bg-sage hover:text-paper"
          >
            +
          </button>
          <span className="font-display text-xl font-semibold">
            Haven
            <span className="ml-2 font-mono text-[0.6rem] uppercase tracking-[0.2em] text-sage">
              local · private
            </span>
          </span>
        </div>
        <div className="flex gap-1">
          {link('/', 'Talk')}
          {link('/mood', 'Mood')}
          {link('/sessions', 'Sessions')}
        </div>
      </div>
    </nav>
  );
}
