import { useEffect, useRef, useState } from 'react';
import { AudioLines, Upload, Play, Pause, Download, FileAudio, Languages, Sparkles, Clock3, AlertCircle, CheckCircle2, LoaderCircle, X, Music2, MessageSquareText } from 'lucide-react';

type Word = { text: string; start: number; end: number; probability: number };
type Segment = { id: number; start: number; end: number; text: string; words: Word[] };
type Result = { filename: string; language: string; language_probability: number; duration: number; segments: Segment[]; text: string; model: string; task: string; mode: string };
const API = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '');
const stamp = (n: number) => { const v = Math.max(0, Number.isFinite(n) ? n : 0), s = Math.floor(v); return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}.${Math.floor((v % 1) * 10)}`; };
const srtTime = (n: number) => { const ms = Math.round(n * 1000), h = Math.floor(ms / 3600000), m = Math.floor(ms % 3600000 / 60000), s = Math.floor(ms % 60000 / 1000), x = ms % 1000; return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')},${String(x).padStart(3, '0')}`; };

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState('');
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [language, setLanguage] = useState('auto');
  const [task, setTask] = useState<'transcribe' | 'translate'>('transcribe');
  const [mode, setMode] = useState<'speech' | 'music'>('speech');
  const [showWords, setShowWords] = useState(true);
  const [current, setCurrent] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const audio = useRef<HTMLAudioElement>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);

  const choose = (next?: File) => {
    if (!next) return;
    if (!/\.(mp3|wav|m4a|aac|flac|ogg|opus|mp4|webm|mpeg|mpga|3gp|wma)$/i.test(next.name)) { setError('This file type is not supported.'); return; }
    if (next.size > 200 * 1024 * 1024) { setError('The maximum file size is 200 MB.'); return; }
    if (url) URL.revokeObjectURL(url);
    setFile(next); setResult(null); setError(''); setCurrent(0); setDuration(0); setPlaying(false); setUrl(URL.createObjectURL(next));
  };

  const transcribe = async () => {
    if (!file || busy) return;
    setBusy(true); setError(''); setResult(null);
    try {
      const form = new FormData();
      form.append('file', file); form.append('language', language); form.append('task', task); form.append('mode', mode);
      const response = await fetch(`${API}/api/transcribe`, { method: 'POST', body: form });
      const raw = await response.text();
      let data: any;
      try { data = raw ? JSON.parse(raw) : {}; } catch { data = {}; }
      if (!response.ok) throw new Error(data.detail || `The API returned HTTP ${response.status}.`);
      if (!Array.isArray(data.segments)) throw new Error('The API response did not contain a valid transcript.');
      setResult(data as Result);
    } catch (err) { setError(err instanceof Error ? err.message : 'Could not analyze this recording.'); }
    finally { setBusy(false); }
  };

  const seek = (time: number) => {
    if (!audio.current) return;
    audio.current.currentTime = time; setCurrent(time);
    void audio.current.play().catch(() => setPlaying(false));
  };

  const exportFile = (kind: 'txt' | 'srt') => {
    if (!result) return;
    const body = kind === 'txt'
      ? result.segments.map(s => `[${stamp(s.start)}] ${s.text}`).join('\n')
      : result.segments.map((s, i) => `${i + 1}\n${srtTime(s.start)} --> ${srtTime(s.end)}\n${s.text}`).join('\n\n');
    const objectUrl = URL.createObjectURL(new Blob([body], { type: 'text/plain;charset=utf-8' }));
    const anchor = document.createElement('a'); anchor.href = objectUrl;
    anchor.download = `${file?.name.replace(/\.[^.]+$/, '') || 'audiomind'}.${kind}`; anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  };

  return <main className="shell">
    <header><a className="brand" href="#top" aria-label="AudioMind home"><span className="brandmark"><AudioLines size={22} /></span><span>Audio<span>Mind</span><small>LISTEN · UNDERSTAND · TRANSCRIBE</small></span></a><span className="status"><i /> HYBRID ENGINE</span></header>
    <section className="hero" id="top"><div className="eyebrow"><Sparkles size={14} /> INTELLIGENT AUDIO WORKSPACE</div><h1>Turn sound into<br /><em>understanding.</em></h1><p>Upload a recording or a song. AudioMind detects speech and vocals, then maps what it hears to the exact moment in the recording.</p></section>
    <section className="workspace">
      <div className="sectionhead"><div><span className="kicker">01 / SOURCE</span><h2>Your audio</h2></div><span className="muted">MP3 · WAV · M4A · FLAC · OGG · MP4</span></div>
      {!file ? <button className="drop" type="button" onClick={() => input.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); choose(e.dataTransfer.files[0]); }}>
        <span className="uploadicon"><Upload /></span><strong>Drop an audio file here</strong><span>or <u>browse your device</u></span><small>Maximum upload size: 200 MB</small>
      </button> : <div className="filecard"><span className="fileicon"><FileAudio /></span><div className="fileinfo"><strong>{file.name}</strong><small>{(file.size / 1024 / 1024).toFixed(2)} MB · Ready to analyze</small></div><button className="iconbtn" type="button" onClick={() => { if (url) URL.revokeObjectURL(url); setUrl(''); setFile(null); setResult(null); setError(''); }} aria-label="Remove file"><X /></button></div>}
      <input ref={input} hidden type="file" accept="audio/*,video/mp4,video/webm" onChange={e => choose(e.target.files?.[0])} />
      <div className="controls">
        <label><Languages size={16} /> Audio language<select value={language} onChange={e => setLanguage(e.target.value)}><option value="auto">Auto detect</option><option value="az">Azerbaijani</option><option value="tr">Turkish</option><option value="en">English</option><option value="ru">Russian</option><option value="de">German</option><option value="fr">French</option><option value="es">Spanish</option></select></label>
        <label>{mode === 'music' ? <Music2 size={16} /> : <MessageSquareText size={16} />} Audio type<select value={mode} onChange={e => setMode(e.target.value as 'speech' | 'music')}><option value="speech">Speech / interview</option><option value="music">Music / vocals</option></select></label>
        <label>Output<select value={task} onChange={e => setTask(e.target.value as 'transcribe' | 'translate')}><option value="transcribe">Keep spoken language</option><option value="translate">Translate to English</option></select></label>
        <button className="primary" disabled={!file || busy} onClick={transcribe}>{busy ? <><LoaderCircle className="spin" size={17} /> Listening…</> : <><Sparkles size={17} /> Analyze audio</>}</button>
      </div>
      {error && <div className="error"><AlertCircle size={18} /><span>{error}<small>Make sure the AudioMind API is running and its URL is configured.</small></span></div>}
    </section>
    {url && <section className="player"><div className="sectionhead"><div><span className="kicker">02 / PLAYBACK</span><h2>Listen along</h2></div><span className="muted">{stamp(current)} / {stamp(duration)}</span></div>
      <audio ref={audio} src={url} onLoadedMetadata={e => setDuration(Number.isFinite(e.currentTarget.duration) ? e.currentTarget.duration : 0)} onTimeUpdate={e => setCurrent(e.currentTarget.currentTime)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />
      <div className="playrow"><button className="playbtn" type="button" aria-label={playing ? 'Pause audio' : 'Play audio'} onClick={() => audio.current?.paused ? void audio.current?.play().catch(() => setError('This recording could not be played in the browser.')) : audio.current?.pause()}>{playing ? <Pause size={20} /> : <Play size={20} />}</button>
        <div className="timeline"><input aria-label="Audio position" type="range" min="0" max={duration || 1} step="0.05" value={Math.min(current, duration || 1)} onChange={e => { if (audio.current) audio.current.currentTime = Number(e.target.value); }} /><div className="wave">{Array.from({ length: 70 }, (_, i) => <i key={i} style={{ height: `${14 + (i * 29 % 31)}%`, opacity: i / 70 < current / (duration || 1) ? 1 : 0.42 }} />)}</div></div>
      </div></section>}
    {result && <section className="transcript"><div className="sectionhead"><div><span className="kicker">03 / TRANSCRIPTION</span><h2>What we heard</h2></div><div className="export"><button onClick={() => exportFile('txt')}><Download size={15} /> TXT</button><button onClick={() => exportFile('srt')}><Download size={15} /> SRT</button></div></div>
      <div className="summary"><span><CheckCircle2 size={16} /> Analysis complete</span><span><Clock3 size={16} /> {stamp(result.duration)}</span><span><Languages size={16} /> {result.language.toUpperCase()} · {(result.language_probability * 100).toFixed(0)}%</span></div>
      {result.segments.length === 0 ? <div className="empty">No clear speech or vocals were detected in this file.</div> : <>
        <div className="wordtoggle"><button onClick={() => setShowWords(v => !v)}>{showWords ? 'Hide' : 'Show'} individual word timestamps</button></div>
        <div className="segments">{result.segments.map(s => <div className={`segment ${current >= s.start && current <= s.end ? 'active' : ''}`} key={s.id}>
          <button className="segmentmain" type="button" onClick={() => seek(s.start)}><time>{stamp(s.start)}</time><span>{s.text}</span><small>{stamp(s.end)}</small></button>
          {showWords && s.words?.length > 0 && <div className="words">{s.words.map((w, i) => <button type="button" key={`${s.id}-${i}`} onClick={() => seek(w.start)}><time>{stamp(w.start)}</time><span>{w.text}</span></button>)}</div>}
        </div>)}</div>
      </>}
      <p className="footnote">Word-level timing comes from the recognition engine. Music, overlapping voices and heavy background noise can reduce accuracy; instrumental audio will not produce lyrics.</p>
    </section>}
    <footer><span>AudioMind <b>0.2.0</b></span><span>Temporary upload processing · No audio archive</span></footer>
  </main>;
}
