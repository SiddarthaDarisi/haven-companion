import type { Metadata } from 'next';
import { Fraunces, Source_Sans_3, IBM_Plex_Mono } from 'next/font/google';
import Nav from '@/components/Nav';
import './globals.css';

const fraunces = Fraunces({
  subsets: ['latin'],
  weight: ['400', '500', '600', '700'],
  variable: '--font-fraunces',
  display: 'swap',
});
const sourceSans = Source_Sans_3({
  subsets: ['latin'],
  weight: ['400', '500', '600'],
  variable: '--font-source-sans',
  display: 'swap',
});
const plexMono = IBM_Plex_Mono({
  subsets: ['latin'],
  weight: ['400', '500'],
  variable: '--font-plex-mono',
  display: 'swap',
});

export const metadata: Metadata = {
  title: 'Haven — a local companion',
  description:
    'A private, fully local mental-wellness companion. Fine-tuned Llama 3.1 8B + emotion classifier, running entirely on this machine.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${fraunces.variable} ${sourceSans.variable} ${plexMono.variable}`}
    >
      <body className="flex min-h-screen flex-col font-body">
        <div className="ambient" aria-hidden />
        <Nav />
        <div className="flex-1">{children}</div>
        <footer className="border-t border-ink/10 px-6 py-3 text-center text-xs text-ink/50">
          Haven is an AI companion, not a therapist or a medical device. In
          crisis? Call or text <span className="font-medium text-ink/70">988</span> ·
          text HOME to <span className="font-medium text-ink/70">741741</span> ·
          or call <span className="font-medium text-ink/70">911</span>.
        </footer>
      </body>
    </html>
  );
}
