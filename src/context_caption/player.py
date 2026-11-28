"""Isolated HTML player. Untrusted transcript strings only enter DOM via textContent.

For video, captions are drawn over the bottom of the picture, like broadcast subtitles, and a
fullscreen button takes the picture and its captions fullscreen together (the browser's own video
fullscreen would show the bare video). Audio-only media keeps a caption box below the controls.
"""
import base64
import html
import json

from .schema import emotion_label
from .sounds import format_sound

STYLE = """
body{margin:0;font:16px system-ui;color:#0f172a;background:#f8fafc}
audio{width:100%;margin:24px 0}
.stage{position:relative;margin:0 auto;max-width:100%;container-type:inline-size;
background:#0f172a;border-radius:12px;overflow:hidden}
.stage video{display:block;width:100%;max-height:340px;background:#0f172a}
.stage:fullscreen{width:100vw!important;height:100vh;border-radius:0;display:flex;align-items:center}
.stage:fullscreen video{width:100%;height:100%;max-height:none;object-fit:contain}
.overlay{position:absolute;left:50%;bottom:max(13%,62px);transform:translateX(-50%);width:max-content;max-width:88%;
display:flex;flex-direction:column;align-items:center;gap:.25em;pointer-events:none;
font-size:clamp(14px,3.2cqw,46px);line-height:1.45;text-align:center}
.overlay[hidden]{display:none}
.overlay .cue{background:rgba(0,0,0,.78);color:#fff;padding:.18em .55em .22em;border-radius:.35em}
.overlay .speaker{display:inline-block;font-size:.6em;font-weight:700;color:#fff;padding:.12em .55em;
border-radius:999px;margin-right:.45em;vertical-align:.18em;letter-spacing:.01em}
.box{min-height:110px;padding:20px;background:#fff;border:1px solid #e2e8f0;border-radius:12px;
font-size:21px;line-height:1.6;margin-top:14px}
.box .speaker{font-size:14px;font-weight:700;display:block}
.overlay .sound{font-style:italic;color:#e2e8f0;font-size:.8em}
.box .sound{font-size:18px;color:#475569;display:block}
.active{background:#fde047;color:#0f172a;border-radius:3px}
.toolbar{display:flex;gap:6px;justify-content:center;margin-top:8px}
button{border:1px solid #c7d2fe;border-radius:8px;background:#fff;color:#0f172a;
min-height:44px;padding:7px 12px;cursor:pointer;margin:5px 6px 0 0}
button:hover{background:#eef2ff}
.toolbar button{margin:0}
button[aria-pressed="false"]{color:#64748b;text-decoration:line-through}
button:focus-visible{outline:3px solid #4338ca}
"""

SCRIPT = """
const data=PAYLOAD;
// Word size from dB relative to the speaker's median word; within +/-3 dB stays normal size.
function sizeFor(db){
 if(db===null||db===undefined||Math.abs(db)<=3)return 1;
 return db>0?Math.min(1.5,1+(db-3)/18):Math.max(0.85,1+(db+3)/24);
}
const media=document.getElementById('media'), box=document.getElementById('captions');
const stage=document.getElementById('stage'), overlay=!!stage;
const timed=(w,t)=>w.start!==null && t>=w.start && t<w.end;
let shown=null, frame=null, ccOn=true;
function render(){
 const t=media.currentTime;
 const active=ccOn?data.captions.filter(c=>t>=c.start && t<c.end):[];
 const heard=ccOn?data.sounds.filter(s=>t>=s.start && t<s.end):[];
 // Rebuild only when the active cue or word changes; playback calls this on every frame.
 const key=ccOn+'/'+heard.map(s=>data.sounds.indexOf(s)).join(',')+'/'+
  active.map(c=>data.captions.indexOf(c)+':'+c.words.findIndex(w=>timed(w,t))).join('|');
 if(key===shown)return;
 shown=key;
 box.replaceChildren();
 box.hidden=overlay && !active.length && !heard.length;
 if(!active.length && !heard.length){
  if(!overlay)box.textContent=ccOn?'Captions appear here during speech and sounds.':'Captions are off.';return;}
 for(const c of active){
  const line=document.createElement('div'), label=document.createElement('span');
  line.className='cue';label.className='speaker';
  if(overlay)label.style.background=c.color;else label.style.color=c.color;
  label.textContent=c.speaker+(c.emotion?' · '+c.emotion:'');line.append(label);
  if(c.words.length){
   for(const w of c.words){
    const span=document.createElement('span');span.textContent=w.text+' ';
    const size=sizeFor(w.loudness);if(size!==1)span.style.fontSize=size+'em';
    if(timed(w,t))span.className='active';line.append(span);
   }
  }else{const span=document.createElement('span');span.textContent=c.text;line.append(span);}
  box.append(line);
 }
 for(const s of heard){  // below speech, so a sound starting mid-sentence does not move the words
  const line=document.createElement('div');line.className='cue sound';
  line.textContent=s.text;line.title='Sound cue';box.append(line);
 }
}
// timeupdate fires only about every 250 ms, which skips short words; follow frames while playing.
function tick(){render();frame=media.paused||media.ended?null:requestAnimationFrame(tick);}
media.addEventListener('play',()=>{if(frame===null)frame=requestAnimationFrame(tick);});
media.addEventListener('timeupdate',render);media.addEventListener('seeked',render);
const cc=document.getElementById('cc');
function setCaptions(on){ccOn=on;cc.setAttribute('aria-pressed',String(on));
 cc.textContent=on?'CC  Captions on':'CC  Captions off';render();}
cc.onclick=()=>setCaptions(!ccOn);
if(overlay){
 // Size the stage to the picture so captions sit on the video, not on letterbox bars.
 const fit=()=>{
  const ratio=media.videoWidth/media.videoHeight;
  if(document.fullscreenElement){
   // Keep captions on the picture, above the controls, when the screen letterboxes the video.
   stage.style.width='';
   const w=stage.clientWidth, h=stage.clientHeight, pic=ratio?Math.min(h,w/ratio):h;
   box.style.bottom=((h-pic)/2+Math.max(0.13*pic,62))+'px';
   return;
  }
  box.style.bottom='';
  stage.style.width=ratio?Math.min(document.body.clientWidth,340*ratio)+'px':'';
 };
 media.addEventListener('loadedmetadata',fit);window.addEventListener('resize',fit);
 document.addEventListener('fullscreenchange',fit);
 const full=()=>document.fullscreenElement?document.exitFullscreen():stage.requestFullscreen();
 document.getElementById('fs').onclick=full;
 media.addEventListener('dblclick',e=>{e.preventDefault();full();});
 document.addEventListener('keydown',e=>{
  if(e.target.tagName==='BUTTON' && e.key===' ')return;
  if(e.key==='f'||e.key==='F')full();
  if(e.key==='c'||e.key==='C')setCaptions(!ccOn);
 });
}
const seek=document.getElementById('seek');
const cues=[...data.captions,...data.sounds].sort((a,b)=>a.start-b.start);
for(const c of cues){
 const button=document.createElement('button');
 button.textContent=c.start.toFixed(1)+'s · '+(c.speaker||c.text);
 button.onclick=()=>{media.currentTime=c.start;render();};seek.append(button);
}
render();
"""


def player_html(media: bytes, mime: str, project, emotions=False, sounds=True):
    payload = json.dumps({
        "sounds": [{"start": s.start, "end": s.end, "text": format_sound(s)}
                   for s in project.sounds] if sounds else [],
        "captions": [
            {"start": c.start, "end": c.end, "speaker": project.speakers[c.speaker],
             "color": project.colors()[c.speaker], "text": c.text,
             "emotion": emotion_label(c.emotion) if emotions and c.emotion else None,
             "words": [w.__dict__ for w in c.words] if c.alignment_valid and c.text == c.original_text else []}
            for c in project.captions
        ]
    }).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    source = f'src="data:{html.escape(mime, quote=True)};base64,{base64.b64encode(media).decode("ascii")}"'
    region = 'role="region" aria-label="Synchronized captions"'
    if mime.startswith("video/"):
        body = (f'<div id="stage" class="stage"><video id="media" controls controlsList="nofullscreen" '
                f'preload="metadata" aria-label="Recording playback" {source}></video>'
                f'<div id="captions" class="overlay" {region}></div></div>'
                '<div class="toolbar"><button id="cc" aria-pressed="true">CC  Captions on</button>'
                '<button id="fs" title="Shortcut: F">⛶  Fullscreen with captions</button></div>')
    else:
        body = (f'<audio id="media" controls preload="metadata" aria-label="Recording playback" {source}></audio>'
                f'<div id="captions" class="box" {region}></div>'
                '<div class="toolbar"><button id="cc" aria-pressed="true">CC  Captions on</button></div>')
    return ('<!doctype html><html><head><meta charset="utf-8"><style>' + STYLE + '</style></head><body>'
            + body + '<div id="seek" aria-label="Jump to caption"></div><script>'
            + SCRIPT.replace("PAYLOAD", payload) + '</script></body></html>')
