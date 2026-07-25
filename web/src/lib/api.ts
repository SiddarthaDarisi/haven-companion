export const API = 'http://127.0.0.1:8008';

export interface EmotionInfo {
  top: [string, number][];
  ekman: Record<string, number>;
}

export interface GroundingRef {
  source: string;
  score: number;
}

export interface ChatResponse {
  session_id: number;
  reply: string;
  emotions: EmotionInfo;
  crisis: boolean;
  grounding?: GroundingRef[];
}

export interface MoodPoint {
  ts: number;
  session_id: number;
  ekman: Record<string, number>;
  top: [string, number][];
}

export async function sendChat(
  message: string,
  sessionId: number | null
): Promise<ChatResponse> {
  const res = await fetch(`${API}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, session_id: sessionId }),
  });
  if (!res.ok) throw new Error(`server ${res.status}`);
  return res.json();
}

export async function endSession(sessionId: number) {
  const res = await fetch(`${API}/api/session/${sessionId}/end`, {
    method: 'POST',
  });
  return res.json();
}

export async function fetchMood(): Promise<MoodPoint[]> {
  const res = await fetch(`${API}/api/mood`);
  if (!res.ok) throw new Error(`server ${res.status}`);
  return res.json();
}

export interface StoredMessage {
  role: 'user' | 'assistant';
  content: string;
  ts: number;
  emotions: EmotionInfo | null;
  crisis: number;
}

export async function fetchSession(id: number): Promise<StoredMessage[]> {
  const res = await fetch(`${API}/api/session/${id}`);
  if (!res.ok) throw new Error(`server ${res.status}`);
  return res.json();
}

export async function deleteSession(id: number) {
  await fetch(`${API}/api/session/${id}`, { method: 'DELETE' });
}

export async function deleteAllSessions() {
  await fetch(`${API}/api/sessions`, { method: 'DELETE' });
}
