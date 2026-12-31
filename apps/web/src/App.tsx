import { useEffect, useRef, useState } from 'react';
import { AudioLines, Upload, Play, Pause, Download, FileAudio, Languages, Sparkles, Clock3, AlertCircle, CheckCircle2, LoaderCircle, X, Music2, MessageSquareText, ShieldCheck } from 'lucide-react';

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
  const [analysisStage, setAnalysisStage] = useState('');
  const [uploadProgress, setUploadProgress] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const requestRef = useRef<XMLHttpRequest | null>(null);
  const [error, setError] = useState('');
  const [language, setLanguage] = useState('auto');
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
  const activeSegmentIndex = result ? Math.max(0, result.segments.findIndex((segment, index) => current >= segment.start && (current <= segment.end || index === result.segments.length - 1))) : 0;
  const activeSegment = result?.segments[activeSegmentIndex];
  const previousSegment = result?.segments[activeSegmentIndex - 1];
  const nextSegment = result?.segments[activeSegmentIndex + 1];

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
    if (apiState === 'missing') { setError('Yayın ortamında API adresi tanımlanmamış. VITE_API_URL değişkenine çalışan AudioMind API adresini ekle.'); return; }
    setBusy(true); setError(''); setResult(null); setElapsed(0); setUploadProgress(0); setAnalysisStage('Bağlantı kuruluyor…');
    try {
      const form = new FormData();
      form.append('file', file); form.append('language', language); form.append('task', task); form.append('mode', mode);
      const data = await new Promise<Result>((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        requestRef.current = xhr;
        xhr.open('POST', `${API}/api/transcribe`);
        xhr.timeout = 8 * 60 * 1000;
        xhr.upload.onprogress = event => {
          if (event.lengthComputable) {
            const percent = Math.round(event.loaded / event.total * 100);
            setUploadProgress(percent);
            setAnalysisStage(percent >= 100 ? 'Dosya sunucuya ulaştı. Yapay zekâ modeli hazırlanıyor…' : `Dosya yükleniyor: %${percent}`);
          }
        };
        xhr.onload = () => {
          requestRef.current = null;
          let body: any = {};
          try { body = xhr.responseText ? JSON.parse(xhr.responseText) : {}; } catch { /* handled below */ }
          if (xhr.status < 200 || xhr.status >= 300) return reject(new Error(body.detail || `Sunucu HTTP ${xhr.status} hatası döndürdü.`));
          if (!Array.isArray(body.segments)) return reject(new Error('Sunucu yanıtı geldi ancak transkripsiyon verisi eksik.'));
          resolve(body as Result);
        };
        xhr.onerror = () => reject(new Error('Sunucuya bağlanılamadı. İnternet, CORS veya API adresi sorunlu olabilir.'));
        xhr.ontimeout = () => reject(new Error('Analiz 8 dakika içinde tamamlanmadı. Sunucu veya model yanıt vermiyor; yeniden deneyebilirsin.'));
        xhr.onabort = () => reject(new Error('Analiz iptal edildi.'));
        xhr.onreadystatechange = () => {
          if (xhr.readyState === XMLHttpRequest.HEADERS_RECEIVED) setAnalysisStage('Dosya yüklendi. Sunucu sesi çözümlüyor…');
        };
        xhr.send(form);
      });
      setAnalysisStage('Sonuç hazırlanıyor…');
      setResult(data);
    } catch (err) { setError(err instanceof Error ? err.message : 'Analiz sırasında bilinmeyen bir hata oluştu.'); }
    finally { requestRef.current = null; setBusy(false); setAnalysisStage(''); }
  };

  const seek = (time: number) => {
    const player = media();
    if (!player) return;
    player.currentTime = time; setCurrent(time);
    void player.play().catch(() => setPlaying(false));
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
    <header className="topbar"><a className="brand" href="#top" aria-label="AudioMind ana sayfa"><span className="brandmark"><AudioLines size={22} /></span><span className="brandname">audio<span>mind</span><small>SESİNİ ANLAMA DÖNÜŞTÜR</small></span></a><nav className="topnav"><a href="#ozellikler">Özellikler</a><a href="#nasil-calisir">Nasıl çalışır?</a></nav><span className={`status api-${apiState}`} title={apiState === 'online' ? 'API bağlantısı hazır' : apiState === 'checking' ? 'API bağlantısı kontrol ediliyor' : apiState === 'missing' ? 'VITE_API_URL tanımlanmamış' : 'API sunucusuna ulaşılamıyor'}><i /> {apiState === 'online' ? 'API ÇEVRİMİÇİ' : apiState === 'checking' ? 'BAĞLANTI KONTROLÜ' : apiState === 'missing' ? 'API ADRESİ GEREKLİ' : 'API ÇEVRİMDIŞI'}</span></header>
    <section className="hero" id="top"><div className="hero-copy"><div className="eyebrow"><Sparkles size={14} /> YENİ NESİL SES ÇALIŞMA ALANI</div><h1>Sesin içindeki<br /><em>anlamı keşfet.</em></h1><p>Konuşmaları ve şarkı vokallerini metne dönüştür. Her kelimenin zamanını gör, kaydın istediğin anına git ve çıktını kolayca dışa aktar.</p><div className="hero-actions"><a className="hero-cta" href="#calisma-alani">Hemen başla <Sparkles size={16}/></a><a className="hero-secondary" href="#nasil-calisir">Nasıl çalışır? <span>↓</span></a></div><div className="hero-proof"><span>✓ Kelime bazlı zaman damgası</span><span>✓ Geçici dosya işleme</span></div></div><div className="hero-visual" aria-hidden="true"><div className="visual-orbit orbit-one"></div><div className="visual-orbit orbit-two"></div><div className="visual-core"><AudioLines size={48}/></div><div className="visual-caption">● AUDIO INTELLIGENCE</div><div className="visual-wave">{Array.from({length:48},(_,i)=><i key={i} style={{height:(12+((i*17+13)%76))+'%',animationDelay:((i%9)*-.17)+'s'}} />)}</div><span className="floating-note note-top">♫ VOKAL TESPİTİ</span><span className="floating-note note-bottom">◷ 00:12.48 <b>zaman damgası</b></span></div></section><div className="trust-strip"><div><MessageSquareText/><span><b>Konuşma</b><small>Röportaj · Not · Ders</small></span></div><div><Music2/><span><b>Müzik</b><small>Vokal · Şarkı sözleri</small></span></div><div><Languages/><span><b>Çok dilli</b><small>Otomatik dil algılama</small></span></div><div><Clock3/><span><b>Zaman kodları</b><small>Kelime · Cümle</small></span></div></div>
    <section className="workspace" id="calisma-alani">
      <div className="sectionhead"><div><span className="kicker">01 / KAYNAK</span><h2>Kaydını ekle</h2><p className="section-subtitle">Analiz etmek istediğin ses veya video dosyasını seç.</p></div><span className="muted">MP3 · WAV · M4A · FLAC · OGG · MP4</span></div>
      {!file ? <button className="drop" type="button" onClick={() => input.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); choose(e.dataTransfer.files[0]); }}>
        <span className="uploadicon"><Upload /></span><strong>Dosyanı buraya bırak</strong><span>veya <u>cihazından dosya seç</u></span><small>En fazla 200 MB · Dosyan analizden sonra saklanmaz</small>
      </button> : <div className="filecard"><span className="fileicon"><FileAudio /></span><div className="fileinfo"><strong>{file.name}</strong><small>{(file.size / 1024 / 1024).toFixed(2)} MB · Analize hazır</small></div><button className="iconbtn" type="button" onClick={() => { media()?.pause(); setPlaying(false); setUrl(''); setFile(null); setResult(null); setError(''); setCurrent(0); setDuration(0); }} aria-label="Dosyayı kaldır"><X /></button></div>}
      <input ref={input} hidden type="file" accept="audio/*,video/mp4,video/webm" onChange={e => choose(e.target.files?.[0])} />
      <div className="controls">
        <label><span><Languages size={16}/> Ses dili</span><select value={language} onChange={e => setLanguage(e.target.value)}><option value="auto">Otomatik algıla</option><option value="az">Azerbaycanca</option><option value="tr">Türkçe</option><option value="en">İngilizce</option><option value="ru">Rusça</option><option value="de">Almanca</option><option value="fr">Fransızca</option><option value="es">İspanyolca</option></select></label>
        <label><span>{mode === 'music' ? <Music2 size={15}/> : <MessageSquareText size={15}/>} İçerik türü</span><select value={mode} onChange={e => setMode(e.target.value as 'speech' | 'music')}><option value="speech">Konuşma / Röportaj</option><option value="music">Müzik / Vokal</option></select></label>
        <label><span><Languages size={15}/> Çıktı</span><select value={task} onChange={e => setTask(e.target.value as 'transcribe' | 'translate')}><option value="transcribe">Orijinal dil</option><option value="translate">İngilizceye çevir</option></select></label>
        <button className="primary" disabled={!file || busy} onClick={transcribe}>{busy ? <><LoaderCircle className="spin" size={17} /> Analiz ediliyor…</> : <><Sparkles size={17} /> Sesi analiz et</>}</button>
      </div>
      {busy && <div role="status" aria-live="polite" style={{marginTop:18,padding:'16px 18px',border:'1px solid #365354',borderRadius:16,background:'#0a191a'}}>
        <div style={{display:'flex',justifyContent:'space-between',gap:12,alignItems:'center',fontWeight:600}}>
          <span style={{display:'flex',alignItems:'center',gap:9}}><LoaderCircle className="spin" size={18}/>{analysisStage || 'Analiz sürüyor…'}</span>
          <span style={{fontVariantNumeric:'tabular-nums',whiteSpace:'nowrap'}}>{Math.floor(elapsed/60)}:{String(elapsed%60).padStart(2,'0')}</span>
        </div>
        <div style={{height:6,background:'#1b3031',borderRadius:8,overflow:'hidden',marginTop:13}}>
          <div style={{height:'100%',width:`${uploadProgress}%`,background:'#91e5dc',transition:'width .2s'}}/>
        </div>
        <p style={{margin:'10px 0 0',fontSize:13,color:'#9bb2b0',lineHeight:1.5}}>
          {uploadProgress < 100 ? 'Dosya aktarılıyor. Yükleme bitince sunucu yapay zekâ ile sesi işleyecek.' : elapsed < 30 ? 'İlk bağlantı kuruluyor; ücretsiz sunucu uyanıyor olabilir.' : elapsed < 90 ? 'Ses çözümleniyor. Model ilk kez yükleniyorsa biraz sürebilir.' : elapsed < 240 ? 'İşlem devam ediyor. Bu aşamada dosya yeniden gönderilmiyor.' : 'Bu süre uzadı. Sunucuda takılma olabilir; 8 dakikada yanıt gelmezse hata göstereceğiz.'}
        </p>
        <button type="button" onClick={() => requestRef.current?.abort()} style={{marginTop:12,border:'1px solid #456263',borderRadius:10,padding:'8px 13px',background:'transparent',color:'#d9eeee'}}>Analizi iptal et</button>
      </div>}
      {error && <div className="error"><AlertCircle size={18} /><span>{error}<small>{apiState === 'missing' ? 'Yayına almadan önce VITE_API_URL ortam değişkenini tanımla.' : apiState === 'offline' ? 'API sunucusunun çalıştığını ve VITE_API_URL adresinin doğru olduğunu kontrol et.' : 'Dosya biçimini ve analiz ayarlarını kontrol et.'}</small></span></div>}
    </section>
    {url && <section className="player"><div className="sectionhead"><div><span className="kicker">02 / DİNLEME</span><h2>Kaydınla birlikte dinle</h2></div><span className="muted">{stamp(current)} / {stamp(duration)}</span></div>
      {/\.(mp4|webm)$/i.test(file?.name || '') ? <video className="video-preview" ref={video} src={url} onLoadedMetadata={e => setDuration(Number.isFinite(e.currentTarget.duration) ? e.currentTarget.duration : 0)} onTimeUpdate={e => setCurrent(e.currentTarget.currentTime)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} /> : <audio ref={audio} src={url} onLoadedMetadata={e => setDuration(Number.isFinite(e.currentTarget.duration) ? e.currentTarget.duration : 0)} onTimeUpdate={e => setCurrent(e.currentTarget.currentTime)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />}
      <div className="playrow"><button className="playbtn" type="button" aria-label={playing ? 'Pause audio' : 'Play audio'} onClick={() => media()?.paused ? void media()?.play().catch(() => setError('Bu kayıt tarayıcıda oynatılamadı.')) : media()?.pause()}>{playing ? <Pause size={20} /> : <Play size={20} />}</button>
        <div className="timeline"><input aria-label="Audio position" type="range" min="0" max={duration || 1} step="0.05" value={Math.min(current, duration || 1)} onChange={e => { const player = media(); if (player) player.currentTime = Number(e.target.value); }} /><div className="wave">{Array.from({ length: 70 }, (_, i) => <i key={i} style={{ height: `${14 + (i * 29 % 31)}%`, opacity: i / 70 < current / (duration || 1) ? 1 : 0.42 }} />)}</div></div>
      </div></section>}
    {result && <section className="transcript"><div className="sectionhead"><div><span className="kicker">03 / TRANSKRİPSİYON</span><h2>Sesin metin hâli</h2></div><div className="export"><button onClick={() => exportFile('txt')}><Download size={15} /> TXT indir</button><button onClick={() => exportFile('srt')}><Download size={15} /> SRT indir</button></div></div>
      <div className="summary"><span><CheckCircle2 size={16} /> Analiz tamamlandı</span><span><Clock3 size={16} /> {stamp(result.duration)}</span><span><Languages size={16} /> {result.language.toUpperCase()} · {(result.language_probability * 100).toFixed(0)}%</span></div>
      {result.segments.length === 0 ? <div className="empty"><AudioLines size={23}/><b>Belirgin bir konuşma veya vokal bulunamadı.</b><span>Enstrümantal kayıtlarda çözümlenecek söz bulunmayabilir.</span></div> : <>
        <div className="lyrics-toolbar"><div><span className="lyrics-label">LYRICS EXPERIENCE</span><strong>Şarkını görselleştir</strong></div><div className="lyrics-tabs"><button className={lyricsView === 'motion' ? 'selected' : ''} onClick={() => setLyricsView('motion')}><Sparkles size={14}/> Motion</button><button className={lyricsView === 'transcript' ? 'selected' : ''} onClick={() => setLyricsView('transcript')}>Transkript</button></div></div>
        {lyricsView === 'motion' && <div className="motion-stage" onClick={() => seek(activeSegment?.start ?? 0)}>
          <div className="motion-glow motion-glow-a"/><div className="motion-glow motion-glow-b"/>
          <div className="motion-topline"><span><i/> LIVE LYRIC SYNC</span><span>{stamp(current)} <b>/</b> {stamp(result.duration)}</span></div>
          <div className="motion-center"><div className="motion-previous">{previousSegment?.text || '♪'}</div><div className="motion-current">{activeSegment?.words?.length ? activeSegment.words.map((word, index) => <span key={index} className={current >= word.start && current <= word.end ? 'word-live' : current > word.end ? 'word-past' : ''}>{word.text}{' '}</span>) : <span>{activeSegment?.text || 'Müziği başlat ve sözlerle eşlik et'}</span>}</div><div className="motion-next">{nextSegment?.text || '♪'}</div></div>
          <div className="motion-bottom"><div className="motion-bars">{Array.from({length:36},(_,i)=><i key={i}/>)}</div><span>{result.language.toUpperCase()} <b>·</b> WORD-SYNCED LYRICS</span></div>
          <div className="motion-progress"><i style={{width:Math.min(100,current/(result.duration || 1)*100) + '%'}}/></div>
        </div>}
        {lyricsView === 'transcript' && <><div className="wordtoggle"><button onClick={() => setShowWords(v => !v)}>{showWords ? 'Kelime zamanlarını gizle' : 'Kelime zamanlarını göster'}</button></div>
        <div className="segments">{result.segments.map(s => <div className={`segment ${current >= s.start && current <= s.end ? 'active' : ''}`} key={s.id}>
          <button className="segmentmain" type="button" onClick={() => seek(s.start)}><time>{stamp(s.start)}</time><span>{s.text}</span><small>{stamp(s.end)}</small></button>
          {showWords && s.words?.length > 0 && <div className="words">{s.words.map((w, i) => <button type="button" key={`${s.id}-${i}`} onClick={() => seek(w.start)}><time>{stamp(w.start)}</time><span>{w.text}</span></button>)}</div>}
        </div>)}</div></>}
      </>}
      <p className="footnote">Zaman damgaları yapay zekâ tarafından tahmin edilir. Müzik, üst üste binen sesler ve arka plan gürültüsü doğruluğu etkileyebilir. Enstrümantal kayıtlarda şarkı sözü oluşturulmaz.</p>
    </section>}
    <section className="features" id="ozellikler"><div className="section-intro"><span className="kicker">AUDIO MIND İLE</span><h2>Sadece yazıya dökme.<br/><em>Kontrolü de eline al.</em></h2></div><div className="feature-grid"><article><span className="feature-icon"><Clock3/></span><h3>Her kelimenin zamanı</h3><p>Kelime ve cümle zamanlarını ayrı ayrı gör. İlgili satıra dokunup kaydın tam o noktasına git.</p></article><article><span className="feature-icon"><Music2/></span><h3>Konuşma ve vokal</h3><p>Röportaj, ders, sesli not veya müzik vokallerini farklı analiz modlarıyla işle.</p></article><article><span className="feature-icon"><Languages/></span><h3>Çok dilli çözümleme</h3><p>Dili otomatik algıla ya da desteklenen diller arasından kendin seç. İstersen İngilizce çeviri al.</p></article><article><span className="feature-icon"><Download/></span><h3>Kolay dışa aktarım</h3><p>Metni TXT olarak sakla veya altyazı çalışmalarında kullanmak için SRT çıktısı indir.</p></article></div></section><section className="how" id="nasil-calisir"><div><span className="kicker">ÜÇ ADIMDA</span><h2>Kaydı metne dönüştür.</h2><p>Dosya seçiminden zaman kodlu sonuca kadar tüm süreç tek bir çalışma alanında.</p></div><div className="steps"><div><b>01</b><span><strong>Dosyanı ekle</strong><small>Cihazından ses veya video kaydını seç.</small></span></div><div><b>02</b><span><strong>Analizi başlat</strong><small>Dil ve içerik türünü seç, yapay zekâ çözümlesin.</small></span></div><div><b>03</b><span><strong>Dinle ve dışa aktar</strong><small>Zaman damgalarını kontrol et, TXT veya SRT indir.</small></span></div></div></section><section className="privacy-note"><ShieldCheck/><div><b>Dosyaların kalıcı olarak arşivlenmez.</b><p>Mevcut API, yüklenen dosyayı analiz için geçici olarak işler ve istek tamamlandığında geçici dosyayı siler. Bu sürümde çevrimdışı cihaz içi model henüz bulunmaz.</p></div></section><footer className="footer"><a href="#top">Audio<span>Mind</span></a><span>© 2026 AudioMind · Sesini anlama dönüştür.</span><a href="#top">Başa dön ↑</a></footer>
  </main>;
}
