import { API } from '@/lib/api';

export async function transcribe(blob: Blob): Promise<string> {
  const form = new FormData();
  form.append('audio', blob, 'clip.webm');
  const res = await fetch(`${API}/api/stt`, { method: 'POST', body: form });
  if (!res.ok) throw new Error(`stt ${res.status}`);
  const data = await res.json();
  return (data.text ?? '').trim();
}

export async function synthesize(text: string): Promise<Blob> {
  const res = await fetch(`${API}/api/tts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) throw new Error(`tts ${res.status}`);
  return res.blob();
}
