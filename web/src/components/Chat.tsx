'use client';

import { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import {
  sendChat,
  endSession,
  fetchSession,
  type EmotionInfo,
  type GroundingRef,
} from '@/lib/api';
import { transcribe, synthesize } from '@/lib/voice';
import Breathing from '@/components/Breathing';

interface Msg {
  role: 'user' | 'assistant';
  content: string;
  emotions?: EmotionInfo;
  crisis?: boolean;
  grounding?: GroundingRef[];
}

function EmotionChips({ emotions }: { emotions: EmotionInfo }) {
  return (
    <div className="mt-1.5 flex flex-wrap gap-1.5">
      {emotions.top.slice(0, 3).map(([label, p]) => (
        <span
          key={label}
          title={`${label}: ${(p * 100).toFixed(0)}% confidence`}
          className="rounded-full bg-paper/40 px-2 py-0.5 font-mono text-[0.62rem] text-paper/90"
        >
          {label} {(p * 100).toFixed(0)}%
        </span>
      ))}
    </div>
  );
}

function MicIcon({ recording }: { recording: boolean }) {
  return (
    <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" aria-hidden>
      <rect
        x="9"
        y="3"
        width="6"
        height="11"
        rx="3"
        fill={recording ? '#F2EFE7' : 'currentColor'}
      />
      <path
        d="M5 11a7 7 0 0 0 14 0M12 18v3"
        stroke={recording ? '#F2EFE7' : 'currentColor'}
        strokeWidth="2"
        strokeLinecap="round"
      />
    </svg>
  );
}

export default function Chat() {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState('');
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<string | null>(null);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [breathing, setBreathing] = useState(false);
  const [handsFree, setHandsFree] = useState(false);
  const [level, setLevel] = useState(0); // live mic volume, drives the glow
  const bottom = useRef<HTMLDivElement>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const audioEl = useRef<HTMLAudioElement | null>(null);
  const autoSpeakRef = useRef(false);
  const handsFreeRef = useRef(false);
  const vadCleanup = useRef<(() => void) | null>(null);
  const cancelRecording = useRef(false);

  useEffect(() => {
    autoSpeakRef.current = autoSpeak || handsFree;
    handsFreeRef.current = handsFree;
  }, [autoSpeak, handsFree]);

  const sessionIdRef = useRef<number | null>(null);
  useEffect(() => {
    sessionIdRef.current = sessionId;
    // persist the active session so a page refresh restores the conversation
    if (sessionId != null) {
      localStorage.setItem('haven_session', String(sessionId));
    } else {
      localStorage.removeItem('haven_session');
    }
  }, [sessionId]);

  function loadSession(sid: number) {
    fetchSession(sid)
      .then((rows) => {
        if (rows.length === 0) {
          localStorage.removeItem('haven_session');
          return;
        }
        setMsgs(
          rows.map((r) => ({
            role: r.role,
            content: r.content,
            emotions: r.emotions ?? undefined,
            crisis: Boolean(r.crisis),
          }))
        );
        setSessionId(sid);
      })
      .catch(() => setError('Could not load that session.'));
  }

  // on first mount with no URL directives, restore the last active session
  useEffect(() => {
    const url = new URLSearchParams(window.location.search);
    if (url.get('session') || url.get('new')) return;
    const saved = localStorage.getItem('haven_session');
    if (saved) loadSession(Number(saved));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ?new=... (from the nav's + button) -> save old session quietly, start fresh
  const params = useSearchParams();
  const lastNew = useRef<string | null>(null);
  useEffect(() => {
    const n = params.get('new');
    if (!n || n === lastNew.current) return;
    lastNew.current = n;
    if (sessionIdRef.current != null) {
      endSession(sessionIdRef.current).catch(() => undefined);
    }
    setSessionId(null);
    setMsgs([]);
    setSummary(null);
    setError(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params]);

  // ?session=ID -> load that session's history and continue it
  useEffect(() => {
    const sid = params.get('session');
    if (!sid) return;
    loadSession(Number(sid));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params]);

  const status = transcribing
    ? 'listening back — transcribing your voice…'
    : busy
      ? 'Haven is thinking…'
      : speaking
        ? 'speaking…'
        : null;

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: 'smooth' });
  }, [msgs, busy]);

  async function speak(text: string) {
    try {
      setSpeaking(true);
      const blob = await synthesize(text);
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audioEl.current = audio;
      audio.onended = () => {
        setSpeaking(false);
        URL.revokeObjectURL(url);
        // hands-free: reopen the mic shortly after Haven finishes speaking
        // (the delay keeps speaker-tail audio out of the next recording)
        if (handsFreeRef.current) setTimeout(() => startRecording(), 600);
      };
      await audio.play();
    } catch {
      setSpeaking(false);
      if (handsFreeRef.current) startRecording();
    }
  }

  function stopSpeaking() {
    audioEl.current?.pause();
    setSpeaking(false);
  }

  async function submit(textOverride?: string) {
    const text = (textOverride ?? input).trim();
    if (!text || busy) return;
    // typing while the mic is open cancels the recording cleanly
    if (textOverride === undefined && recorder.current?.state === 'recording') {
      cancelRecording.current = true;
      recorder.current.stop();
    }
    setInput('');
    setError(null);
    setSummary(null);
    setMsgs((m) => [...m, { role: 'user', content: text }]);
    setBusy(true);
    try {
      const res = await sendChat(text, sessionId);
      setSessionId(res.session_id);
      setMsgs((m) => {
        const copy = [...m];
        for (let i = copy.length - 1; i >= 0; i--) {
          if (copy[i].role === 'user' && !copy[i].emotions) {
            copy[i] = { ...copy[i], emotions: res.emotions, crisis: res.crisis };
            break;
          }
        }
        return [
          ...copy,
          { role: 'assistant', content: res.reply, grounding: res.grounding },
        ];
      });
      if (autoSpeakRef.current) speak(res.reply);
    } catch {
      setError(
        'Could not reach the local model server on port 8008 — is app/server.py running?'
      );
    } finally {
      setBusy(false);
    }
  }

  async function startRecording() {
    if (recorder.current?.state === 'recording') return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true, // don't transcribe Haven's own voice
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      const rec = new MediaRecorder(stream);
      recorder.current = rec;
      chunks.current = [];

      // voice-activity detection: auto-stop after ~1.6s of silence
      // (once you've actually said something), or 45s max
      const ctx = new AudioContext();
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      const buf = new Uint8Array(analyser.fftSize);
      let spoke = false;
      let silentSince = performance.now();
      const startedAt = performance.now();
      const timer = setInterval(() => {
        analyser.getByteTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = (buf[i] - 128) / 128;
          sum += v * v;
        }
        const rms = Math.sqrt(sum / buf.length);
        setLevel(rms);
        const now = performance.now();
        if (rms > 0.02) {
          spoke = true;
          silentSince = now;
        }
        if (
          (spoke && now - silentSince > 1600) ||
          now - startedAt > 45_000 ||
          (!spoke && now - startedAt > 8_000)
        ) {
          rec.state === 'recording' && rec.stop();
        }
      }, 100);
      vadCleanup.current = () => {
        clearInterval(timer);
        ctx.close().catch(() => undefined);
      };

      rec.ondataavailable = (e) => chunks.current.push(e.data);
      rec.onstop = async () => {
        vadCleanup.current?.();
        vadCleanup.current = null;
        stream.getTracks().forEach((t) => t.stop());
        setRecording(false);
        setLevel(0);
        if (cancelRecording.current) {
          cancelRecording.current = false;
          return; // user chose to type instead
        }
        if (!spoke) {
          // said nothing — in hands-free, quietly listen again
          if (handsFreeRef.current) startRecording();
          return;
        }
        setTranscribing(true);
        try {
          const blob = new Blob(chunks.current, { type: rec.mimeType });
          const text = await transcribe(blob);
          // ignore fragments (speaker bleed, coughs): need a real utterance
          if (text && text.length >= 8 && text.split(/\s+/).length >= 2) {
            submit(text);
          } else if (handsFreeRef.current) {
            startRecording();
          }
        } catch {
          setError('Transcription failed — check that the server is running.');
        } finally {
          setTranscribing(false);
        }
      };
      rec.start();
      setRecording(true);
    } catch {
      setError('Microphone access was denied.');
    }
  }

  function toggleRecording() {
    if (recording) {
      recorder.current?.stop();
      return;
    }
    startRecording();
  }

  async function finish() {
    if (sessionId == null) return;
    setBusy(true);
    try {
      const res = await endSession(sessionId);
      setSummary(res.summary ?? null);
      setSessionId(null);
      setMsgs([]);
    } finally {
      setBusy(false);
    }
  }

  function newChat() {
    // save the old session's memory in the background, clear the screen now
    if (sessionId != null) {
      endSession(sessionId).catch(() => undefined);
    }
    setSessionId(null);
    setMsgs([]);
    setSummary(null);
    setError(null);
  }

  return (
    <div className="mx-auto flex h-[calc(100vh-9rem)] max-w-3xl flex-col px-4">
      {breathing && <Breathing onClose={() => setBreathing(false)} />}

      {/* siri-style glow: breathes with your voice, pulses when Haven speaks */}
      <div
        aria-hidden
        className={`siri-glow ${recording ? 'listening' : ''} ${speaking ? 'speaking' : ''}`}
        style={
          recording
            ? {
                transform: `translateX(-50%) scaleY(${0.7 + Math.min(level * 9, 1.1)}) scaleX(${0.9 + Math.min(level * 3, 0.35)})`,
                transition: 'transform 0.12s ease-out',
              }
            : undefined
        }
      />

      {/* status bar: what Haven is doing right now */}
      <div className="h-6 shrink-0">
        {status && (
          <div className="flex items-center gap-2">
            <div className="relative h-1 flex-1 overflow-hidden rounded-full bg-ink/10">
              <div className="absolute inset-y-0 w-1/3 animate-[statusbar_1.2s_ease-in-out_infinite] rounded-full bg-sage" />
            </div>
            <span className="shrink-0 font-mono text-[0.65rem] text-ink/50">
              {status}
            </span>
          </div>
        )}
        <style>{`@keyframes statusbar { 0% { left: -33%; } 100% { left: 100%; } }`}</style>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto py-6">
        {msgs.length === 0 && !summary && (
          <div className="mt-16 text-center">
            <p className="font-display text-3xl text-ink/80">
              What&apos;s on your mind today?
            </p>
            <p className="mx-auto mt-3 max-w-md text-sm leading-relaxed text-ink/50">
              Everything you say stays on this computer. Haven was fine-tuned
              on real support conversations, senses how you&apos;re feeling,
              grounds its suggestions in trusted health sources, and remembers
              the gist of past sessions.
            </p>
          </div>
        )}
        {summary && (
          <div className="glass msg-in rounded-2xl p-4 text-sm text-ink/70">
            <p className="font-mono text-[0.65rem] uppercase tracking-[0.2em] text-sage">
              session saved to memory
            </p>
            <p className="mt-2">{summary}</p>
          </div>
        )}
        {msgs.map((m, i) => (
          <div
            key={i}
            className={`msg-in ${m.role === 'user' ? 'flex justify-end' : 'flex'}`}
          >
            <div
              className={`max-w-[85%] rounded-3xl px-4 py-3 text-[0.95rem] leading-relaxed ${
                m.role === 'user'
                  ? 'rounded-br-lg bg-gradient-to-br from-sage to-[#0F5C3E] text-paper shadow-lg shadow-sage/20'
                  : 'glass rounded-bl-lg'
              }`}
            >
              <p className="whitespace-pre-wrap">{m.content}</p>
              {m.role === 'user' && m.emotions && (
                <EmotionChips emotions={m.emotions} />
              )}
              {m.role === 'assistant' && (
                <div className="mt-2 flex items-center justify-between gap-3 border-t border-ink/10 pt-1.5">
                  {m.grounding && m.grounding.length > 0 ? (
                    <p className="font-mono text-[0.6rem] text-ink/45">
                      drawing on: {m.grounding.map((g) => g.source).join(' · ')}
                    </p>
                  ) : (
                    <span />
                  )}
                  <button
                    onClick={() => speak(m.content)}
                    disabled={speaking}
                    aria-label="Read this reply aloud"
                    title="Read this reply aloud"
                    className="shrink-0 font-mono text-[0.7rem] text-ink/40 transition hover:text-sage disabled:opacity-40"
                  >
                    🔊
                  </button>
                </div>
              )}
            </div>
          </div>
        ))}
        {(busy || transcribing) && (
          <div className="msg-in flex">
            <div className="glass rounded-3xl rounded-bl-lg px-4 py-3">
              {transcribing ? (
                <span className="font-mono text-xs text-ink/50">
                  transcribing…
                </span>
              ) : (
                <span className="flex gap-1">
                  <span className="typing-dot h-2 w-2 rounded-full bg-ink/40" />
                  <span className="typing-dot h-2 w-2 rounded-full bg-ink/40" />
                  <span className="typing-dot h-2 w-2 rounded-full bg-ink/40" />
                </span>
              )}
            </div>
          </div>
        )}
        {error && (
          <p className="msg-in rounded-2xl border border-ember/30 bg-ember/5 p-3 text-sm text-ember">
            {error}
          </p>
        )}
        <div ref={bottom} />
      </div>

      <div className="pb-4">
        <div className="glass flex items-end gap-2 rounded-3xl p-2">
          <button
            onClick={toggleRecording}
            disabled={busy || transcribing}
            aria-label={recording ? 'Stop recording' : 'Speak your message'}
            title={recording ? 'Stop recording' : 'Speak your message'}
            className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-full transition ${
              recording
                ? 'rec-pulse bg-ember text-paper'
                : 'text-ink/60 hover:bg-ink/5 hover:text-ink'
            } disabled:opacity-40`}
          >
            <MicIcon recording={recording} />
          </button>
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            rows={1}
            placeholder={
              recording
                ? 'listening — just talk, a pause sends it…'
                : 'Say anything…'
            }
            className="max-h-32 flex-1 resize-none bg-transparent px-2 py-2.5 text-[0.95rem] placeholder:text-ink/35 focus:outline-none"
          />
          <button
            onClick={() => submit()}
            disabled={busy || !input.trim()}
            className="rounded-2xl bg-gradient-to-br from-sage to-[#0F5C3E] px-5 py-2.5 text-sm font-medium text-paper shadow-lg shadow-sage/20 transition hover:brightness-110 disabled:opacity-40 disabled:shadow-none"
          >
            Send
          </button>
        </div>
        <div className="mt-2 flex items-center justify-between px-2">
          <div className="flex items-center gap-4">
            <button
              onClick={() => setAutoSpeak((v) => !v)}
              className={`font-mono text-[0.7rem] transition ${
                autoSpeak ? 'text-sage' : 'text-ink/45 hover:text-ink/70'
              }`}
            >
              {autoSpeak ? '● voice replies on' : '○ voice replies off'}
            </button>
            <button
              onClick={() => {
                const next = !handsFree;
                setHandsFree(next);
                if (next && !recording && !busy && !speaking) startRecording();
              }}
              className={`font-mono text-[0.7rem] transition ${
                handsFree ? 'text-ember' : 'text-ink/45 hover:text-ink/70'
              }`}
            >
              {handsFree ? '● hands-free chat on' : '○ hands-free chat'}
            </button>
            {speaking && (
              <button
                onClick={stopSpeaking}
                className="flex items-center gap-1.5 font-mono text-[0.7rem] text-sage"
                aria-label="Stop speaking"
              >
                <span className="flex h-3 items-end gap-0.5">
                  <span className="speak-bar h-3 w-0.5 bg-sage" />
                  <span className="speak-bar h-3 w-0.5 bg-sage" />
                  <span className="speak-bar h-3 w-0.5 bg-sage" />
                  <span className="speak-bar h-3 w-0.5 bg-sage" />
                </span>
                speaking — tap to stop
              </button>
            )}
            <button
              onClick={() => setBreathing(true)}
              className="font-mono text-[0.7rem] text-ink/45 transition hover:text-ink/70"
            >
              ◌ breathe
            </button>
            {msgs.length > 0 && (
              <button
                onClick={newChat}
                className="font-mono text-[0.7rem] text-ink/45 transition hover:text-sage"
              >
                + new chat
              </button>
            )}
          </div>
          {sessionId != null && (
            <span className="flex items-center gap-3">
              <span className="font-mono text-[0.65rem] text-ink/35">
                session {sessionId}
              </span>
              <button
                onClick={finish}
                disabled={busy}
                className="font-mono text-[0.7rem] text-ink/45 underline underline-offset-2 hover:text-ink"
              >
                end session &amp; save to memory
              </button>
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
