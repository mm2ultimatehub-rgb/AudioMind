import { useEffect, useRef, useState } from 'react';
import { AudioLines, Upload, Play, Pause, Download, FileAudio, Languages, Sparkles, Clock3, AlertCircle, CheckCircle2, LoaderCircle, X, Music2, MessageSquareText, ShieldCheck } from 'lucide-react';

type Word = { text: string; start: number; end: number; probability?: number | null };
type Segment = { id: number; start: number; end: number; text: string; words: Word[]; language?: string | null; language_probability?: number | null; language_source?: 'segment_audio' | 'song_estimate' | 'manual' | 'text_script' | 'qwen_asr' | 'groq_whisper' | null };
type Result = { filename: string; language: string; language_probability: number | null; detected_languages?: { code: string; windows: number; average_probability: number | null; segment_count?: number; segment_windows?: number; segment_probability?: number; source?: string }[]; language_mode?: 'single' | 'mixed' | 'uncertain' | 'manual'; word_timing_coverage?: { timestamped_segments: number; total_segments: number; timestamped_words: number; method: string }; duration: number; segments: Segment[]; text: string; model: string; task: string; mode: string };
const API = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '');
const stamp = (n: number) => { const v = Math.max(0, Number.isFinite(n) ? n : 0), s = Math.floor(v); return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}.${Math.floor((v % 1) * 10)}`; };
const languageName = (code: string) => ({ tr: 'Türkçe', az: 'Azerbaycanca', en: 'İngilizce', ru: 'Rusça', de: 'Almanca', fr: 'Fransızca', es: 'İspanyolca', it: 'İtalyanca', pt: 'Portekizce', ar: 'Arapça', fa: 'Farsça', uk: 'Ukraynaca', zh: 'Çince', ja: 'Japonca', ko: 'Korece', hi: 'Hintçe', nl: 'Felemenkçe', pl: 'Lehçe', sv: 'İsveççe', el: 'Yunanca', id: 'Endonezce', vi: 'Vietnamca', th: 'Tayca', he: 'İbranice', ur: 'Urduca', ro: 'Romence', cs: 'Çekçe', da: 'Danca', no: 'Norveççe', fi: 'Fince', hu: 'Macarca', bg: 'Bulgarca', hr: 'Hırvatça', sr: 'Sırpça', sk: 'Slovakça', sl: 'Slovence', et: 'Estonca', lv: 'Letonca', lt: 'Litvanca', ms: 'Malayca', bn: 'Bengalce', ta: 'Tamilce', te: 'Teluguca', sw: 'Svahili' } as Record<string, string>)[code] || code.toUpperCase();
const srtTime = (n: number) => { const ms = Math.round(n * 1000), h = Math.floor(ms / 3600000), m = Math.floor(ms % 3600000 / 60000), s = Math.floor(ms % 60000 / 1000), x = ms % 1000; return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')},${String(x).padStart(3, '0')}`; };
const FALLBACK_LANGUAGES = [
  'tr','az','en','ru','de','fr','es','it','pt','ar','fa','uk','hi','ur','zh','ja','ko',
  'id','vi','th','he','nl','pl','sv','no','da','fi','ro','cs','el','hu','bg','hr','sr',
  'sk','sl','et','lv','lt','ms','bn','ta','te','sw','af','am','as','hy','ka','km','lo',
  'my','ne','pa','gu','kn','ml','si','bo','mn','ps','sq','uz','yi','yo','yue'
].map(code => ({ code, name: code.toUpperCase() }));

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState('');
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [analysisStage, setAnalysisStage] = useState('');
  const [analysisProgress, setAnalysisProgress] = useState(0);
  const [analysisMessage, setAnalysisMessage] = useState('');
  const [uploadProgress, setUploadProgress] = useState(0);
  const jobIdRef = useRef<string | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const requestRef = useRef<XMLHttpRequest | null>(null);
  const [error, setError] = useState('');
  const [language, setLanguage] = useState('auto');
  const [supportedLanguages, setSupportedLanguages] = useState<{code:string;name:string}[]>([]);
  const [task, setTask] = useState<'transcribe' | 'translate'>('transcribe');
  const [mode, setMode] = useState<'speech' | 'music'>('speech');
  const [showWords, setShowWords] = useState(true);
  const [lyricsView, setLyricsView] = useState<'motion' | 'transcript'>('motion');
  const [current, setCurrent] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [apiState, setApiState] = useState<'checking' | 'online' | 'offline' | 'missing'>('checking');
  const audio = useRef<HTMLAudioElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const media = () => video.current || audio.current;
  const input = useRef<HTMLInputElement>(null);
  const matchedSegmentIndex = result ? result.segments.findIndex(segment => current >= segment.start && current <= segment.end) : -1;
  const upcomingSegmentIndex = result ? result.segments.findIndex(segment => segment.start > current) : -1;
  const activeSegmentIndex = result ? (matchedSegmentIndex >= 0 ? matchedSegmentIndex : upcomingSegmentIndex >= 0 ? upcomingSegmentIndex : Math.max(0, result.segments.length - 1)) : 0;
  const activeSegment = result?.segments[activeSegmentIndex];
  const previousSegment = result?.segments[activeSegmentIndex - 1];
  const nextSegment = result?.segments[activeSegmentIndex + 1];
  const activeWordIndex = activeSegment?.words?.findIndex(word => current >= word.start && current <= word.end) ?? -1;
  const languageOptions = supportedLanguages.length ? supportedLanguages : FALLBACK_LANGUAGES;

  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);

  useEffect(() => {
    if (!busy) return;
    const timer = window.setInterval(() => setElapsed(value => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    const configured = Boolean(import.meta.env.VITE_API_URL) || ['localhost', '127.0.0.1'].includes(window.location.hostname);
    if (!configured) { setApiState('missing'); return; }
    const controller = new AbortController();
    fetch(`${API}/health`, { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error('API unavailable'); return response.json(); })
      .then(data => setApiState(data?.ok ? 'online' : 'offline'))
      .catch(() => { if (!controller.signal.aborted) setApiState('offline'); });
    fetch(`${API}/api/languages`, { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error('Language list unavailable'); return response.json(); })
      .then(data => { if (Array.isArray(data)) setSupportedLanguages(data.filter(item => item?.code && item?.name)); })
      .catch(() => { /* Keep automatic detection available if the language list is offline. */ });
    return () => controller.abort();
  }, []);

  const choose = (next?: File) => {
    if (!next) return;
    if (!/\.(mp3|wav|m4a|aac|flac|ogg|opus|mp4|webm|mpeg|mpga|3gp|wma)$/i.test(next.name)) { setError('This file type is not supported.'); return; }
    if (next.size > 200 * 1024 * 1024) { setError('The maximum file size is 200 MB.'); return; }
    if (url) URL.revokeObjectURL(url);
    setFile(next); setResult(null); setError(''); setCurrent(0); setDuration(0); setPlaying(false); setUrl(URL.createObjectURL(next));
  };

  const transcribe = async () => {
    if (!file || busy) return;
    if (apiState === 'missing') { setError('Yayında API adresi tanımlanmamış. VITE_API_URL ayarını kontrol et.'); return; }
    setBusy(true); setError(''); setResult(null); setElapsed(0); setUploadProgress(0); setAnalysisProgress(0);
    setAnalysisStage('upload'); setAnalysisMessage('Dosya güvenli şekilde API sunucusuna yükleniyor.');
    try {
      const form = new FormData();
      form.append('file', file); form.append('language', language); form.append('task', task); form.append('mode', mode);
      const started = await new Promise<{job_id:string}>((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        requestRef.current = xhr;
        xhr.open('POST', `${API}/api/transcribe/start`);
        xhr.timeout = 15 * 60 * 1000;
        xhr.upload.onprogress = event => {
          if (event.lengthComputable) setUploadProgress(Math.round(event.loaded / event.total * 100));
        };
        xhr.onload = () => {
          requestRef.current = null;
          let body: any = {};
          try { body = xhr.responseText ? JSON.parse(xhr.responseText) : {}; } catch { /* handled below */ }
          if (xhr.status < 200 || xhr.status >= 300) return reject(new Error(body.detail || `Sunucu HTTP ${xhr.status} hatası döndürdü.`));
          if (!body.job_id) return reject(new Error('Sunucu analiz kimliği döndürmedi.'));
          resolve(body as {job_id:string});
        };
        xhr.onerror = () => reject(new Error('Dosya yüklenirken API sunucusuna bağlantı kesildi. API adresini ve CORS ayarlarını kontrol et.'));
        xhr.ontimeout = () => reject(new Error('Dosya yükleme 15 dakikalık sınırı aştı. Bağlantını kontrol edip daha küçük bir dosyayla tekrar dene.'));
        xhr.onabort = () => reject(new Error('Dosya yükleme iptal edildi.'));
        xhr.send(form);
      });
      jobIdRef.current = started.job_id;
      setAnalysisStage('queued');
      setAnalysisMessage('Dosya sunucuya ulaştı; analiz sırasına alındı.');
      const startedAt = Date.now();
      let consecutivePollFailures = 0;
      while (true) {
        if (Date.now() - startedAt > 20 * 60 * 1000) {
          throw new Error('Analiz 20 dakikalık güvenli bekleme sınırına ulaştı. Bu, sunucunun kapandığı anlamına gelmeyebilir; uzun kayıtlar veya yoğunluk süreyi uzatabilir.');
        }

        let response: Response;
        try {
          const pollController = new AbortController();
          const pollTimeout = window.setTimeout(() => pollController.abort(), 15000);
          try {
            response = await fetch(`${API}/api/jobs/${started.job_id}`, {
              cache: 'no-store',
              signal: pollController.signal,
            });
          } finally {
            window.clearTimeout(pollTimeout);
          }
        } catch {
          consecutivePollFailures += 1;
          if (consecutivePollFailures >= 12) {
            throw new Error('Sunucu bağlantısı art arda kesildi. Analiz sunucuda sürüyor olabilir; bağlantını kontrol etmeden aynı dosyayı yeniden yükleme.');
          }
          setAnalysisMessage(`Sunucuyla bağlantı geçici olarak kesildi; yeniden deneniyor (${consecutivePollFailures}/12).`);
          await new Promise(resolve => window.setTimeout(resolve, Math.min(6000, 1200 + consecutivePollFailures * 400)));
          continue;
        }

        if (response.status >= 500) {
          consecutivePollFailures += 1;
          if (consecutivePollFailures >= 12) {
            throw new Error('Analiz sunucusu art arda geçici hata döndürdü. İşlem sunucuda sürüyor olabilir; biraz sonra yeniden bağlanıp kontrol et.');
          }
          setAnalysisMessage(`Sunucu geçici bir hata verdi; yeniden deneniyor (${consecutivePollFailures}/12).`);
          await new Promise(resolve => window.setTimeout(resolve, Math.min(6000, 1200 + consecutivePollFailures * 400)));
          continue;
        }

        let job: any = {};
        try { job = await response.json(); } catch { /* handled below */ }
        if (!response.ok) throw new Error(job.detail || `Analiz durumu alınamadı (HTTP ${response.status}).`);
        consecutivePollFailures = 0;
        setAnalysisStage(job.stage || 'processing');
        setAnalysisProgress(Number(job.progress || 0));
        setAnalysisMessage(job.message || 'Sunucu analiz yapıyor; durum güncelleniyor.');
        if (job.status === 'completed' && job.result) {
          setAnalysisProgress(100);
          setAnalysisMessage('Analiz tamamlandı. Sözler hazır.');
          setResult(job.result as Result);
          break;
        }
        if (job.status === 'failed') throw new Error(job.error || job.message || 'Sunucu analizi tamamlayamadı.');
        if (job.status === 'cancelled') throw new Error('Analiz iptal edildi.');
        await new Promise(resolve => window.setTimeout(resolve, 1600));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analiz sırasında bilinmeyen bir hata oluştu.');
    } finally {
      requestRef.current = null; jobIdRef.current = null; setBusy(false);
    }
  };

  const cancelAnalysis = async () => {
    requestRef.current?.abort();
    const jobId = jobIdRef.current;
    if (jobId) {
      try { await fetch(`${API}/api/jobs/${jobId}/cancel`, { method: 'POST' }); } catch { /* the UI still exits */ }
    }
  };

  const seek = (time: number) => {
    const player = media();
    if (!player) return;
    player.currentTime = time; setCurrent(time);
    void player.play().catch(() => setPlaying(false));
  };

  const exportFile = (kind: 'txt' | 'srt') => {
    if (!result) return;
    const languageTag = (segment: Segment) => segment.language
      ? `[${segment.language_source === 'song_estimate' ? '~' : ''}${languageName(segment.language)}]`
      : '';
    const body = kind === 'txt'
      ? result.segments.map(s => `[${stamp(s.start)}] ${languageTag(s)} ${s.text}`.trim()).join('\n')
      : result.segments.map((s, i) => `${i + 1}\n${srtTime(s.start)} --> ${srtTime(s.end)}\n${languageTag(s)} ${s.text}`.trim()).join('\n\n');
    const objectUrl = URL.createObjectURL(new Blob([body], { type: 'text/plain;charset=utf-8' }));
    const anchor = document.createElement('a'); anchor.href = objectUrl;
    anchor.download = `${file?.name.replace(/\.[^.]+$/, '') || 'audiomind'}.${kind}`; anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  };

  return <main className="shell">
    <header className="topbar"><a className="brand" href="#top" aria-label="AudioMind ana sayfa"><span className="brandmark"><AudioLines size={22} /></span><span className="brandname">audio<span>mind</span><small>SESİNİ ANLAMA DÖNÜŞTÜR</small></span></a><nav className="topnav"><a href="#ozellikler">Özellikler</a><a href="#nasil-calisir">Nasıl çalışır?</a></nav><span className={`status api-${apiState}`} title={apiState === 'online' ? 'API bağlantısı hazır' : apiState === 'checking' ? 'API bağlantısı kontrol ediliyor' : apiState === 'missing' ? 'VITE_API_URL tanımlanmamış' : 'API sunucusuna ulaşılamıyor'}><i /> {apiState === 'online' ? 'API ÇEVRİMİÇİ' : apiState === 'checking' ? 'BAĞLANTI KONTROLÜ' : apiState === 'missing' ? 'API ADRESİ GEREKLİ' : 'API ÇEVRİMDIŞI'}</span></header>
    <section className="hero" id="top"><div className="hero-copy"><div className="eyebrow"><Sparkles size={14} /> YENİ NESİL SES ÇALIŞMA ALANI</div><h1>Sesin içindeki<br /><em>anlamı keşfet.</em></h1><p>Konuşmaları ve şarkı vokallerini metne dönüştür. Her kelimenin zamanını gör, kaydın istediğin anına git ve çıktını kolayca dışa aktar.</p><div className="hero-actions"><a className="hero-cta" href="#calisma-alani">Hemen başla <Sparkles size={16}/></a><a className="hero-secondary" href="#nasil-calisir">Nasıl çalışır? <span>↓</span></a></div><div className="hero-proof"><span>✓ Kelime bazlı zaman damgası</span><span>✓ Geçici dosya işleme</span></div></div><div className="hero-visual" aria-hidden="true"><div className="visual-orbit orbit-one"></div><div className="visual-orbit orbit-two"></div><div className="visual-core"><AudioLines size={48}/></div><div className="visual-caption">● AUDIO INTELLIGENCE</div><div className="visual-wave">{Array.from({length:48},(_,i)=><i key={i} style={{height:(12+((i*17+13)%76))+'%',animationDelay:((i%9)*-.17)+'s'}} />)}</div><span className="floating-note note-top">♫ VOKAL TESPİTİ</span><span className="floating-note note-bottom">◷ 00:12.48 <b>zaman damgası</b></span></div></section><div className="trust-strip"><div><MessageSquareText/><span><b>Konuşma</b><small>Röportaj · Not · Ders</small></span></div><div><Music2/><span><b>Müzik</b><small>Vokal · Şarkı sözleri</small></span></div><div><Languages/><span><b>Çok dilli</b><small>Otomatik dil algılama</small></span></div><div><Clock3/><span><b>Zaman kodları</b><small>Kelime · Cümle</small></span></div></div>
    <section className="workspace" id="calisma-alani">
      <div className="sectionhead"><div><span className="kicker">01 / KAYNAK</span><h2>Kaydını ekle</h2><p className="section-subtitle">Analiz etmek istediğin ses veya video dosyasını seç.</p></div><span className="muted">MP3 · WAV · M4A · FLAC · OGG · MP4</span></div>
      {!file ? <button className="drop" type="button" onClick={() => input.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); choose(e.dataTransfer.files[0]); }}>
        <span className="uploadicon"><Upload /></span><strong>Dosyanı buraya bırak</strong><span>veya <u>cihazından dosya seç</u></span><small>En fazla 200 MB · Dosyan analizden sonra saklanmaz</small>
      </button> : <div className="filecard"><span className="fileicon"><FileAudio /></span><div className="fileinfo"><strong>{file.name}</strong><small>{(file.size / 1024 / 1024).toFixed(2)} MB · Analize hazır</small></div><button className="iconbtn" type="button" onClick={() => { media()?.pause(); setPlaying(false); setUrl(''); setFile(null); setResult(null); setError(''); setCurrent(0); setDuration(0); }} aria-label="Dosyayı kaldır"><X /></button></div>}
      <input ref={input} hidden type="file" accept="audio/*,video/mp4,video/webm" onChange={e => choose(e.target.files?.[0])} />
      <div className="controls">
        <label><span><Languages size={16}/> Ses dili</span><select value={language} onChange={e => setLanguage(e.target.value)}><option value="auto">Otomatik · tüm desteklenen diller</option>{languageOptions.map(item => <option key={item.code} value={item.code}>{languageName(item.code) === item.code ? item.name : languageName(item.code)}</option>)}</select><small className="control-hint">{language === "auto" ? "Şarkı boyunca farklı bölümleri tarar; emin olmadığı satırlara rastgele dil atamaz." : "Seçtiğin dil zorla uygulanır; emin değilsen Otomatik seç."}</small></label>
        <label><span>{mode === 'music' ? <Music2 size={15}/> : <MessageSquareText size={15}/>} İçerik türü</span><select value={mode} onChange={e => setMode(e.target.value as 'speech' | 'music')}><option value="speech">Konuşma / Röportaj</option><option value="music">Müzik / Vokal</option></select></label>
        <label><span><Languages size={15}/> Söz çıktısı</span><select value={task} onChange={e => setTask(e.target.value as 'transcribe' | 'translate')}><option value="transcribe">Orijinal sözler · kaynak dili koru</option><option value="translate">İngilizce çeviri · dili değiştir</option></select><small className="control-hint">{task === "transcribe" ? "Şarkı hangi dildeyse sözler o dilde kalır." : "Bu seçenek sözleri İngilizceye çevirir."}</small></label>
        <button className="primary" disabled={!file || busy} onClick={transcribe}>{busy ? <><LoaderCircle className="spin" size={17} /> Analiz ediliyor…</> : <><Sparkles size={17} /> Sesi analiz et</>}</button>
      </div>
      {busy && <div className="analysis-console" role="status" aria-live="polite">
        <div className="analysis-console-head">
          <div className="analysis-state-icon"><LoaderCircle className="spin" size={20}/></div>
          <div className="analysis-state-copy"><span className="kicker">AUDIOMIND ENGINE / LIVE STATUS</span><strong>{analysisStage === 'upload' ? 'Dosya yükleniyor' : analysisStage === 'queued' ? 'Analiz sıraya alındı' : analysisStage === 'model' ? 'Yapay zekâ hazırlanıyor' : analysisStage === 'decode' ? 'Ses dosyası çözümleniyor' : analysisStage === 'language_scan' ? 'Şarkının dili taranıyor' : analysisStage === 'language_decision' ? 'Dil sonuçları karşılaştırıldı' : analysisStage === 'transcribe' ? 'Vokal ve sözler analiz ediliyor' : analysisStage === 'finalize' ? 'Sonuç düzenleniyor' : 'Analiz devam ediyor'}</strong></div>
          <time>{Math.floor(elapsed/60)}:{String(elapsed%60).padStart(2,'0')}</time>
        </div>
        <div className="analysis-progress-track"><i style={{width:Math.max(analysisProgress,uploadProgress < 100 ? uploadProgress * .12 : 12) + '%'}}/></div>
        <div className="analysis-progress-meta"><b>{analysisProgress}%</b><span>{uploadProgress}% dosya yüklendi</span></div>
        <p className="analysis-live-message">{analysisMessage || 'Sunucudan durum bilgisi bekleniyor…'}</p>
        <div className="analysis-steps">
          <span className={analysisStage === 'upload' ? 'active' : uploadProgress >= 100 ? 'done' : ''}><i/>Yükleme</span>
          <span className={['model','decode'].includes(analysisStage) ? 'active' : ['language_scan','language_decision','transcribe','finalize','completed'].includes(analysisStage) ? 'done' : ''}><i/>Hazırlık</span>
          <span className={analysisStage === 'language_scan' || analysisStage === 'language_decision' ? 'active' : ['transcribe','finalize','completed'].includes(analysisStage) ? 'done' : ''}><i/>Dil taraması</span>
          <span className={analysisStage === 'transcribe' ? 'active' : ['finalize','completed'].includes(analysisStage) ? 'done' : ''}><i/>Söz analizi</span>
          <span className={['finalize','completed'].includes(analysisStage) ? 'active' : ''}><i/>Sonuç</span>
        </div>
        <button className="analysis-cancel" type="button" onClick={cancelAnalysis}>Analizi iptal et</button>
      </div>}
      {error && <div className="error"><AlertCircle size={18} /><span>{error}<small>{apiState === 'missing' ? 'Yayına almadan önce VITE_API_URL ortam değişkenini tanımla.' : apiState === 'offline' ? 'API sunucusunun çalıştığını ve VITE_API_URL adresinin doğru olduğunu kontrol et.' : 'Dosya biçimini ve analiz ayarlarını kontrol et.'}</small></span></div>}
    </section>
    {url && <section className="player"><div className="sectionhead"><div><span className="kicker">02 / DİNLEME</span><h2>Kaydınla birlikte dinle</h2></div><span className="muted">{stamp(current)} / {stamp(duration)}</span></div>
      {/\.(mp4|webm)$/i.test(file?.name || '') ? <div className="video-stage"><video className="video-preview" ref={video} src={url} onLoadedMetadata={e => setDuration(Number.isFinite(e.currentTarget.duration) ? e.currentTarget.duration : 0)} onTimeUpdate={e => setCurrent(e.currentTarget.currentTime)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />{result && activeSegment && <div className="video-lyrics-overlay"><span className="video-lyrics-label">AUDIOMIND · LIVE LYRICS</span><div>{activeSegment.words?.length ? activeSegment.words.map((word, index) => <span key={index} className={index === activeWordIndex ? 'word-live' : current > word.end ? 'word-past' : ''}>{word.text}{' '}</span>) : activeSegment.text}</div><small>{activeSegment.language ? languageName(activeSegment.language) : 'Otomatik dil algılama'}</small></div>}</div> : <audio ref={audio} src={url} onLoadedMetadata={e => setDuration(Number.isFinite(e.currentTarget.duration) ? e.currentTarget.duration : 0)} onTimeUpdate={e => setCurrent(e.currentTarget.currentTime)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />}
      <div className="playrow"><button className="playbtn" type="button" aria-label={playing ? 'Pause audio' : 'Play audio'} onClick={() => media()?.paused ? void media()?.play().catch(() => setError('Bu kayıt tarayıcıda oynatılamadı.')) : media()?.pause()}>{playing ? <Pause size={20} /> : <Play size={20} />}</button>
        <div className="timeline"><input aria-label="Audio position" type="range" min="0" max={duration || 1} step="0.05" value={Math.min(current, duration || 1)} onChange={e => { const player = media(); if (player) player.currentTime = Number(e.target.value); }} /><div className="wave">{Array.from({ length: 70 }, (_, i) => <i key={i} style={{ height: `${14 + (i * 29 % 31)}%`, opacity: i / 70 < current / (duration || 1) ? 1 : 0.42 }} />)}</div></div>
      </div></section>}
    {result && <section className="transcript"><div className="sectionhead"><div><span className="kicker">03 / TRANSKRİPSİYON</span><h2>Sesin metin hâli</h2></div><div className="export"><button onClick={() => exportFile('txt')}><Download size={15} /> TXT indir</button><button onClick={() => exportFile('srt')}><Download size={15} /> SRT indir</button></div></div>
      <div className="summary"><span><CheckCircle2 size={16} /> Analiz tamamlandı</span><span><Clock3 size={16} /> {stamp(result.duration)}</span><span><Languages size={16} /> {result.language_mode === "mixed" ? "Birden fazla dil" : result.language_mode === "uncertain" ? "Dil kesinleşmedi" : "Baskın dil: " + languageName(result.language)}{result.language_mode === "mixed" || result.language_mode === "uncertain" ? "" : result.language_probability == null ? " · AI modeli" : " · " + (result.language_probability * 100).toFixed(0) + "%"}</span><span><Sparkles size={16}/> {result.model} model</span></div>
      {result.detected_languages && result.detected_languages.length > 0 && <div className="detected-language-panel"><div><strong>Şarkıda tespit edilen diller</strong><small>{result.language_mode === "mixed" ? "Birden fazla dil örneği bulundu." : result.language_mode === "uncertain" ? "Örnekler kesin bir dile karar vermedi." : result.language_mode === "manual" ? "Dil kullanıcı tarafından seçildi." : "Farklı şarkı bölümleri karşılaştırıldı."}</small></div><div className="detected-language-chips">{result.detected_languages.map(item => <span key={item.code}>{languageName(item.code)}{item.segment_count ? <small>{item.segment_count} satır</small> : item.windows > 0 ? <small>{item.windows} ses örneği</small> : null}</span>)}</div></div>}
      {(result.language_mode === "uncertain" || (result.language_probability != null && result.language_probability < 0.65)) && result.language_mode !== "manual" && <div className="language-warning"><AlertCircle size={17}/><span>Dil tespiti yeterince emin değil. Bu genellikle enstrümantal giriş, arka plan sesi veya vokal efektlerinden kaynaklanabilir. İstersen Ses dili alanından dili kendin seçip tekrar analiz edebilirsin.</span></div>}
      {result.segments.length === 0 ? <div className="empty"><AudioLines size={23}/><b>Belirgin bir konuşma veya vokal bulunamadı.</b><span>Enstrümantal kayıtlarda çözümlenecek söz bulunmayabilir.</span></div> : <>
        <div className="lyrics-toolbar"><div><span className="lyrics-label">LYRICS EXPERIENCE</span><strong>Şarkını görselleştir</strong></div><div className="lyrics-tabs"><button className={lyricsView === 'motion' ? 'selected' : ''} onClick={() => setLyricsView('motion')}><Sparkles size={14}/> Motion</button><button className={lyricsView === 'transcript' ? 'selected' : ''} onClick={() => setLyricsView('transcript')}>Transkript</button></div></div>
        {lyricsView === 'motion' && <div className="motion-stage" onClick={() => seek(activeSegment?.start ?? 0)}>
          <div className="motion-glow motion-glow-a"/><div className="motion-glow motion-glow-b"/>
          <div className="motion-topline"><span><i/> LIVE LYRIC SYNC</span><span>{stamp(current)} <b>/</b> {stamp(result.duration)}</span></div>
          <div className="motion-center"><div className="motion-previous">{previousSegment?.text || '♪'}</div><div className="motion-current">{activeSegment?.words?.length ? activeSegment.words.map((word, index) => <span key={index} className={index === activeWordIndex ? 'word-live' : current > word.end ? 'word-past' : ''}>{word.text}{' '}</span>) : <span>{activeSegment?.text || 'Müziği başlat ve sözlerle eşlik et'}</span>}</div><div className="motion-next">{nextSegment?.text || '♪'}</div></div>
          <div className="motion-bottom"><div className="motion-bars">{Array.from({length:36},(_,i)=><i key={i}/>)}</div><span>{activeSegment?.language ? languageName(activeSegment.language) : result.language_mode === 'single' ? languageName(result.language) : 'Dil belirsiz'} <b>·</b> {activeSegment?.language_source === 'song_estimate' ? 'GENEL DİL TAHMİNİ' : activeSegment?.language_source === 'manual' ? 'MANUEL DİL' : activeSegment?.language_source === 'text_script' ? 'YAZI SİSTEMİ' : activeSegment?.language_source === 'qwen_asr' ? 'QWEN AI DİL TESPİTİ' : activeSegment?.language_source === 'groq_whisper' ? 'WHISPER AI DİL TESPİTİ' : 'SES PENCERESİ'}</span></div>
          <div className="motion-progress"><i style={{width:Math.min(100,current/(result.duration || 1)*100) + '%'}}/></div>
        </div>}
        {lyricsView === 'transcript' && <><div className="wordtoggle"><button onClick={() => setShowWords(v => !v)}>{showWords ? 'Kelime zamanlarını gizle' : 'Kelime zamanlarını göster'}</button></div>
        <div className="segments">{result.segments.map(s => <div className={`segment ${current >= s.start && current <= s.end ? 'active' : ''}`} key={s.id}>
          <button className="segmentmain" type="button" onClick={() => seek(s.start)}><time>{stamp(s.start)}</time><span className="segment-copy"><span>{s.text}</span>{s.language && <small className={`segment-language ${s.language_source === 'song_estimate' ? 'estimated' : ''}`}>{languageName(s.language)}{s.language_source === 'song_estimate' ? ' · genel tahmin' : s.language_source === 'manual' ? ' · elle seçildi' : s.language_source === 'text_script' ? ' · yazı sistemi' : s.language_source === 'qwen_asr' ? ' · Qwen AI bölüm tespiti' : s.language_source === 'groq_whisper' ? ' · Whisper Large v3 bölüm tespiti' : ' · ses bölgesi'}</small>}</span><small>{stamp(s.end)}</small></button>
          {showWords && s.words?.length > 0 && <div className="words">{s.words.map((w, i) => <button type="button" key={`${s.id}-${i}`} onClick={() => seek(w.start)}><time>{stamp(w.start)}</time><span>{w.text}</span></button>)}</div>}
        </div>)}</div></>}
      </>}
      <p className="footnote">Kelime zamanları modelin döndürdüğü gerçek zaman damgalarından alınır. Model kelime zamanını vermediyse sahte saniyeler üretilmez; yalnızca gerçek analiz bölümü gösterilir. Şarkı söyleme, yankı, arka vokal ve hızlı dil geçişleri doğruluğu etkileyebilir. Video dosyalarında canlı söz katmanı kaynak videonun üzerinde gösterilir.</p>
    </section>}
    <section className="features" id="ozellikler"><div className="section-intro"><span className="kicker">AUDIO MIND İLE</span><h2>Sadece yazıya dökme.<br/><em>Kontrolü de eline al.</em></h2></div><div className="feature-grid"><article><span className="feature-icon"><Clock3/></span><h3>Her kelimenin zamanı</h3><p>Kelime ve cümle zamanlarını ayrı ayrı gör. İlgili satıra dokunup kaydın tam o noktasına git.</p></article><article><span className="feature-icon"><Music2/></span><h3>Konuşma ve vokal</h3><p>Röportaj, ders, sesli not veya müzik vokallerini farklı analiz modlarıyla işle.</p></article><article><span className="feature-icon"><Languages/></span><h3>Çok dilli çözümleme</h3><p>Dili otomatik algıla ya da desteklenen diller arasından kendin seç. İstersen İngilizce çeviri al.</p></article><article><span className="feature-icon"><Download/></span><h3>Kolay dışa aktarım</h3><p>Metni TXT olarak sakla veya altyazı çalışmalarında kullanmak için SRT çıktısı indir.</p></article></div></section><section className="how" id="nasil-calisir"><div><span className="kicker">ÜÇ ADIMDA</span><h2>Kaydı metne dönüştür.</h2><p>Dosya seçiminden zaman kodlu sonuca kadar tüm süreç tek bir çalışma alanında.</p></div><div className="steps"><div><b>01</b><span><strong>Dosyanı ekle</strong><small>Cihazından ses veya video kaydını seç.</small></span></div><div><b>02</b><span><strong>Analizi başlat</strong><small>Dil ve içerik türünü seç, yapay zekâ çözümlesin.</small></span></div><div><b>03</b><span><strong>Dinle ve dışa aktar</strong><small>Zaman damgalarını kontrol et, TXT veya SRT indir.</small></span></div></div></section><section className="privacy-note"><ShieldCheck/><div><b>Dosyaların kalıcı olarak arşivlenmez.</b><p>Mevcut API, yüklenen dosyayı analiz için geçici olarak işler ve istek tamamlandığında geçici dosyayı siler. Bu sürümde çevrimdışı cihaz içi model henüz bulunmaz.</p></div></section><footer className="footer"><a href="#top">Audio<span>Mind</span></a><span>© 2026 AudioMind · Sesini anlama dönüştür.</span><a href="#top">Başa dön ↑</a></footer>
  </main>;
}
