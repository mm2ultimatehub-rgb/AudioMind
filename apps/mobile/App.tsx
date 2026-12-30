import React, { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, SafeAreaView, ScrollView, StatusBar, StyleSheet, Text, TouchableOpacity, View, Pressable } from 'react-native';
import { Audio, AVPlaybackStatus } from 'expo-av';
import * as DocumentPicker from 'expo-document-picker';
import * as FileSystem from 'expo-file-system';

const API = (process.env.EXPO_PUBLIC_API_URL || 'http://10.0.2.2:8000').replace(/\/$/, '');
type Word = { text: string; start: number; end: number; probability: number };
type Segment = { id: number; start: number; end: number; text: string; words: Word[] };
type Result = { language: string; language_probability: number; duration: number; text: string; segments: Segment[]; model: string };
type AudioFile = DocumentPicker.DocumentPickerAsset;
const LANGUAGES = [{code:'auto',label:'Auto'},{code:'az',label:'AZ'},{code:'tr',label:'TR'},{code:'en',label:'EN'},{code:'ru',label:'RU'}];
const time = (n: number) => { const v = Math.max(0, Number.isFinite(n) ? n : 0), s = Math.floor(v); return `${String(Math.floor(s/60)).padStart(2,'0')}:${String(s%60).padStart(2,'0')}.${Math.floor((v%1)*10)}`; };

export default function App() {
  const [file,setFile] = useState<AudioFile|null>(null);
  const [result,setResult] = useState<Result|null>(null);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const [language,setLanguage] = useState('auto');
  const [mode,setMode] = useState<'speech'|'music'>('speech');
  const [task,setTask] = useState<'transcribe'|'translate'>('transcribe');
  const [showWords,setShowWords] = useState(true);
  const [playing,setPlaying] = useState(false);
  const [position,setPosition] = useState(0);
  const [duration,setDuration] = useState(0);
  const sound = useRef<Audio.Sound|null>(null);

  useEffect(() => {
    void Audio.setAudioModeAsync({playsInSilentModeIOS:true,staysActiveInBackground:false});
    return () => { void sound.current?.unloadAsync(); };
  }, []);

  const loadPreview = async (asset: AudioFile) => {
    await sound.current?.unloadAsync(); sound.current=null;
    setPlaying(false); setPosition(0); setDuration(0);
    try {
      const loaded = await Audio.Sound.createAsync({uri:asset.uri},{shouldPlay:false},(status:AVPlaybackStatus) => {
        if (!status.isLoaded) return;
        setPosition(status.positionMillis/1000);
        setDuration(status.durationMillis ? status.durationMillis/1000 : 0);
        setPlaying(status.isPlaying);
        if (status.didJustFinish) setPlaying(false);
      });
      sound.current=loaded.sound;
    } catch { /* A container can be transcribable while unsupported by the native preview decoder. */ }
  };

  const pick = async () => {
    try {
      const picked = await DocumentPicker.getDocumentAsync({type:['audio/*','video/mp4','video/webm'],copyToCacheDirectory:true,multiple:false});
      if (!picked.canceled && picked.assets[0]) {
        const asset=picked.assets[0];
        if (asset.size && asset.size>200*1024*1024) {setError('The maximum upload size is 200 MB.');return;}
        setFile(asset);setResult(null);setError('');await loadPreview(asset);
      }
    } catch {setError('The file picker could not open. Please try again.');}
  };

  const analyze = async () => {
    if (!file || busy) return;
    setBusy(true);setError('');setResult(null);
    try {
      const upload=await FileSystem.uploadAsync(`${API}/api/transcribe`,file.uri,{
        httpMethod:'POST',uploadType:FileSystem.FileSystemUploadType.MULTIPART,fieldName:'file',
        mimeType:file.mimeType||'audio/mpeg',parameters:{language,task,mode}
      });
      let body:any;try{body=JSON.parse(upload.body);}catch{body={};}
      if(upload.status<200||upload.status>=300)throw new Error(body.detail||`AudioMind API returned HTTP ${upload.status}.`);
      if(!Array.isArray(body.segments))throw new Error('The API returned an invalid transcript.');
      setResult(body as Result);
    } catch(err) {setError(err instanceof Error?err.message:'Could not connect to the AudioMind API.');}
    finally {setBusy(false);}
  };

  const seek = async (seconds:number) => {
    try {await sound.current?.setPositionAsync(Math.max(0,seconds)*1000);await sound.current?.playAsync();}
    catch {setError('Audio preview is not available for this file format.');}
  };
  const togglePlayback = async () => {
    try {
      if(!sound.current)return;
      const status=await sound.current.getStatusAsync();
      if(status.isLoaded&&status.isPlaying)await sound.current.pauseAsync();else await sound.current.playAsync();
    } catch {setError('This file could not be played on this device.');}
  };

  return <SafeAreaView style={s.root}>
    <StatusBar barStyle="light-content"/>
    <ScrollView contentContainerStyle={s.body}>
      <View style={s.brand}><Text style={s.logo}>◉</Text><Text style={s.brandText}>Audio<Text style={s.accent}>Mind</Text></Text><View style={s.badge}><Text style={s.badgeText}>HYBRID</Text></View></View>
      <Text style={s.eyebrow}>INTELLIGENT AUDIO WORKSPACE</Text>
      <Text style={s.title}>Turn sound into <Text style={s.accent}>understanding.</Text></Text>
      <Text style={s.sub}>Upload a recording or song. Get a transcript with timestamps for every detected word.</Text>
      <TouchableOpacity style={s.pick} onPress={pick} activeOpacity={0.8}>
        <Text style={s.pickIcon}>＋</Text><Text style={s.pickTitle} numberOfLines={1}>{file?file.name:'Choose an audio file'}</Text>
        <Text style={s.muted}>{file?`${((file.size||0)/1024/1024).toFixed(2)} MB · Ready`:'MP3 · WAV · M4A · FLAC · OGG · MP4'}</Text>
      </TouchableOpacity>
      <Text style={s.fieldTitle}>LANGUAGE</Text>
      <View style={s.chips}>{LANGUAGES.map(item=><Pressable key={item.code} onPress={()=>setLanguage(item.code)} style={[s.chip,language===item.code&&s.chipActive]}><Text style={[s.chipText,language===item.code&&s.chipTextActive]}>{item.label}</Text></Pressable>)}</View>
      <View style={s.optionRow}>
        <Pressable onPress={()=>setMode(v=>v==='speech'?'music':'speech')} style={s.option}><Text style={s.optionLabel}>AUDIO TYPE</Text><Text style={s.optionValue}>{mode==='speech'?'Speech / interview':'Music / vocals'}  ↻</Text></Pressable>
        <Pressable onPress={()=>setTask(v=>v==='transcribe'?'translate':'transcribe')} style={s.option}><Text style={s.optionLabel}>OUTPUT</Text><Text style={s.optionValue}>{task==='transcribe'?'Original language':'English translation'}  ↻</Text></Pressable>
      </View>
      <TouchableOpacity style={[s.button,(!file||busy)&&s.disabled]} disabled={!file||busy} onPress={analyze}>{busy?<ActivityIndicator color="#0b1718"/>:<Text style={s.buttonText}>✦  Analyze audio</Text>}</TouchableOpacity>
      {!!error&&<Text style={s.error}>{error}</Text>}
      {!!file&&<View style={s.player}>
        <View style={s.playerTop}><Text style={s.playerTitle}>Listen along</Text><Text style={s.playerTime}>{time(position)} / {time(duration)}</Text></View>
        <View style={s.playerRow}><TouchableOpacity style={s.playButton} onPress={togglePlayback}><Text style={s.playIcon}>{playing?'Ⅱ':'▶'}</Text></TouchableOpacity><View style={s.track}><View style={[s.trackProgress,{width:`${duration?Math.min(100,position/duration*100):0}%`}]} /></View></View>
      </View>}
      {!!result&&<View style={s.results}>
        <View style={s.resultHeader}><Text style={s.resultTitle}>What we heard</Text><Text style={s.resultMeta}>{result.language.toUpperCase()} · {time(result.duration)}</Text></View>
        <TouchableOpacity onPress={()=>setShowWords(v=>!v)}><Text style={s.toggleWords}>{showWords?'Hide':'Show'} word timestamps</Text></TouchableOpacity>
        {result.segments.length===0?<Text style={s.muted}>No clear speech or vocals were detected.</Text>:result.segments.map(segment=><View key={segment.id} style={s.segment}>
          <TouchableOpacity style={s.segmentMain} onPress={()=>void seek(segment.start)}><Text style={s.time}>{time(segment.start)}</Text><Text style={s.transcript}>{segment.text}</Text><Text style={s.time}>{time(segment.end)}</Text></TouchableOpacity>
          {showWords&&segment.words?.length>0&&<View style={s.words}>{segment.words.map((word,i)=><TouchableOpacity key={`${segment.id}-${i}`} style={s.word} onPress={()=>void seek(word.start)}><Text style={s.wordTime}>{time(word.start)}</Text><Text style={s.wordText}>{word.text}</Text></TouchableOpacity>)}</View>}
        </View>)}
      </View>}
      <Text style={s.note}>AudioMind · Private temporary processing · Accuracy depends on recording quality.</Text>
    </ScrollView>
  </SafeAreaView>;
}

const s=StyleSheet.create({
  root:{flex:1,backgroundColor:'#0b1214'},body:{padding:22,paddingBottom:42},
  brand:{flexDirection:'row',alignItems:'center',gap:10,marginBottom:42},logo:{color:'#a3f0f0',fontSize:27},
  brandText:{fontSize:21,fontWeight:'800',color:'#e6f2f2'},accent:{color:'#a3f0f0'},
  badge:{marginLeft:'auto',borderWidth:1,borderColor:'#315253',borderRadius:20,paddingVertical:5,paddingHorizontal:9},badgeText:{color:'#91aaaa',fontSize:9,letterSpacing:1.1},
  eyebrow:{color:'#a3f0f0',fontSize:10,letterSpacing:2},title:{color:'#e6f2f2',fontSize:37,fontWeight:'800',lineHeight:44,marginTop:15},
  sub:{color:'#91a7a7',fontSize:14,lineHeight:22,marginTop:12,marginBottom:27},
  pick:{borderWidth:1,borderStyle:'dashed',borderColor:'#416365',backgroundColor:'#101b1d',borderRadius:16,minHeight:145,alignItems:'center',justifyContent:'center',padding:18},
  pickIcon:{fontSize:30,color:'#a3f0f0'},pickTitle:{fontSize:15,fontWeight:'700',color:'#e6f2f2',marginTop:8,maxWidth:'100%'},
  muted:{fontSize:10,color:'#789091',marginTop:8},fieldTitle:{color:'#789797',fontSize:9,letterSpacing:1.5,marginTop:22,marginBottom:9},
  chips:{flexDirection:'row',gap:8},chip:{paddingVertical:9,paddingHorizontal:13,borderRadius:9,backgroundColor:'#142224',borderWidth:1,borderColor:'#263d3f'},
  chipActive:{backgroundColor:'#a3f0f0',borderColor:'#a3f0f0'},chipText:{color:'#a4bbbb',fontSize:11,fontWeight:'700'},chipTextActive:{color:'#0b1718'},
  optionRow:{flexDirection:'row',gap:10,marginTop:12},option:{flex:1,backgroundColor:'#101b1d',borderWidth:1,borderColor:'#263d3f',borderRadius:10,padding:11},
  optionLabel:{color:'#789797',fontSize:8,letterSpacing:1.1},optionValue:{color:'#dceaea',fontSize:11,fontWeight:'600',marginTop:7},
  button:{backgroundColor:'#a3f0f0',borderRadius:11,padding:16,alignItems:'center',marginTop:16,minHeight:50,justifyContent:'center'},
  disabled:{opacity:0.45},buttonText:{fontWeight:'800',color:'#0b1718'},error:{color:'#ffb8b8',marginTop:15,fontSize:12,lineHeight:18},
  player:{marginTop:22,padding:15,backgroundColor:'#101b1d',borderColor:'#203638',borderWidth:1,borderRadius:13},
  playerTop:{flexDirection:'row',justifyContent:'space-between',alignItems:'center'},playerTitle:{color:'#e6f2f2',fontWeight:'700',fontSize:13},playerTime:{color:'#80b6b4',fontSize:10},
  playerRow:{flexDirection:'row',alignItems:'center',gap:13,marginTop:14},playButton:{width:38,height:38,borderRadius:19,backgroundColor:'#a3f0f0',alignItems:'center',justifyContent:'center'},
  playIcon:{color:'#0b1718',fontWeight:'800'},track:{flex:1,height:5,borderRadius:8,backgroundColor:'#2c4748',overflow:'hidden'},trackProgress:{height:'100%',backgroundColor:'#a3f0f0'},
  results:{marginTop:28,backgroundColor:'#101b1d',borderWidth:1,borderColor:'#203638',borderRadius:14,padding:15},
  resultHeader:{flexDirection:'row',justifyContent:'space-between',alignItems:'center'},resultTitle:{color:'#e6f2f2',fontWeight:'800',fontSize:18},resultMeta:{color:'#80b6b4',fontSize:10},
  toggleWords:{color:'#a3f0f0',fontSize:10,textAlign:'right',marginTop:14,marginBottom:4},
  segment:{borderBottomWidth:1,borderBottomColor:'#203436',paddingVertical:11},segmentMain:{flexDirection:'row',gap:9,alignItems:'flex-start'},
  time:{color:'#80b6b4',fontSize:9,width:43,paddingTop:2},transcript:{color:'#dceaea',fontSize:12,lineHeight:19,flex:1},
  words:{flexDirection:'row',flexWrap:'wrap',gap:6,marginTop:9,marginLeft:51},word:{backgroundColor:'#1b3032',borderWidth:1,borderColor:'#294446',borderRadius:7,paddingVertical:5,paddingHorizontal:7},
  wordTime:{color:'#80b6b4',fontSize:8},wordText:{color:'#dceaea',fontSize:10,marginTop:2},
  note:{color:'#607777',fontSize:10,lineHeight:16,marginTop:30,textAlign:'center'}
});
