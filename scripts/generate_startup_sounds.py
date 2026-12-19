"""Three original sci-fi MitoDAM startup sounds (~4.6 s, stereo 44.1 kHz).

Colours reflect the future (user, 15 Dec 2026): sci-fi genre.
Synced: R-flow 0-3.2 s -> O=100% -> zoom -> name reveal ~4.35 s.
(a) futuristic synth rise + hologram chime resolve  <- default v0.3.4
(b) hologram glass arpeggio / memory crystals
(c) deep space pad pulse resolving to name reveal
"""
import wave
from pathlib import Path
import numpy as np
SR=44100; DUR=5.0
OUT=Path(__file__).resolve().parent.parent/"assets"/"sounds"/"options"
def tone(f,start,dur,amp,decay=0.6,pan=0.0,har=(1,0.35,0.12),glide=0.0):
    n=int(DUR*SR); out=np.zeros((n,2)); s=int(start*SR); m=min(int(dur*SR),n-s)
    t=np.arange(m)/SR; fr=f*(1+glide*t/max(dur,1e-9))
    ph=2*np.pi*np.cumsum(fr)/SR
    sig=sum(h*np.sin(ph*(i+1)) for i,h in enumerate(har))
    sig*=amp*(1-np.exp(-t/0.01))*np.exp(-t/decay)
    out[s:s+m,0]+=sig*np.sqrt((1-pan)/2)*1.414; out[s:s+m,1]+=sig*np.sqrt((1+pan)/2)*1.414
    return out
def pad(f,start,dur,amp,pan=0.0):
    n=int(DUR*SR); out=np.zeros((n,2)); s=int(start*SR); m=min(int(dur*SR),n-s)
    t=np.arange(m)/SR; e=np.sin(np.pi*np.minimum(t/dur,1))**2
    sig=(np.sin(2*np.pi*f*t)+0.4*np.sin(2*np.pi*f*2*t)+0.15*np.sin(2*np.pi*f*3.01*t))*amp*e
    out[s:s+m,0]+=sig*(1-pan*0.3); out[s:s+m,1]+=sig*(1+pan*0.3); return out
def save(name,x):
    OUT.mkdir(parents=True,exist_ok=True)
    x=x/max(1e-9,np.abs(x).max())*0.55
    fade=int(0.3*SR); x[-fade:]*=np.linspace(1,0,fade)[:,None]
    with wave.open(str(OUT/name),"wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x*32767).astype(np.int16).tobytes())
    print(name)
# (a) synth rise: gliding oscillators cyan->violet pan, hologram chime at O + name
a=pad(55,0,4.2,0.7)+tone(220,0.2,3.2,0.35,2.2,-0.6,glide=1.0)+tone(330,0.6,2.9,0.28,2.0,0.0,glide=1.0)+tone(440,1.2,2.4,0.22,1.8,0.6,glide=0.8)
a+=tone(1568,3.2,1.5,0.35,0.9,0.2,har=(1,0.6,0.3,0.12))+tone(2093,4.0,0.9,0.3,0.7,-0.2,har=(1,0.6,0.3))
for f in (523.25,659.25,987.77): a+=tone(f,4.0,0.95,0.2,0.8)
save("option-a-scifi-synth-rise.wav",a)
# (b) hologram crystals
b=np.zeros((int(DUR*SR),2))
for i,f in enumerate([1046.5,1318.5,1568,2093,2637,3136]):
    b+=tone(f,0.3+i*0.48,1.6,0.36,0.7,pan=-0.7+i*0.28,har=(1,0.55,0.3,0.12))
b+=tone(3520,3.2,1.6,0.32,1.0,0.3,har=(1,0.55,0.3))
for f in (1046.5,1318.5,1568): b+=tone(f,4.0,0.95,0.2,0.8,har=(1,0.5,0.25))
save("option-b-hologram-crystals.wav",b)
# (c) space pad pulse
c=pad(65.4,0,4.6,0.6)+pad(98,0,4.6,0.45)+pad(196,0.5,4.0,0.3)+pad(261.6,1.2,3.4,0.25)
for t0 in (0.4,1.1,1.8,2.5): c+=tone(49,t0,0.6,0.8,0.18,har=(1,0.3))
for f in (261.6,392,523.25,783.99): c+=pad(f,3.8,1.15,0.3)
c+=tone(1568,4.0,0.9,0.25,0.7,har=(1,0.5,0.25))
save("option-c-space-pad-pulse.wav",c)
