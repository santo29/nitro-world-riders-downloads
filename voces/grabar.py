# Graba las frases nuevas de los narradores con sus mismas voces. Lo ejecuta el repositorio de descargas
# (.github/workflows/voces.yml) cada vez que cambia contenido/contenido.json: lee la lista «grabar» que escribe el panel de
# administrador, graba lo que falte en contenido/v-<huella>.mp3 y anota lo que hay en contenido/voces.json.
# Voces: Kokoro-82M (Apache 2.0) y, en alemán, Piper con la voz de Kerstin (CC0).
# Uso: python3 grabar.py <carpeta contenido> <carpeta de modelos>
import sys, json, os, re, subprocess, urllib.request
import numpy as np
from scipy.signal import resample_poly
import pyloudnorm as pyln

CONTENIDO, MODELOS = sys.argv[1], sys.argv[2]
SR, KBPS, OBJETIVO = 24000, 48, -17.5
IDIOMAS = {'es': ('es', 'ef_dora', 1.05), 'en': ('en-us', 'af_heart', 1.04), 'pt': ('pt-br', 'pf_dora', 1.04), 'it': ('it', 'if_sara', 1.04),
           'fr': ('fr-fr', 'ff_siwis', 1.04), 'ja': ('ja', 'jf_alpha', 1.04), 'de': ('de', 'de_DE-kerstin-medium', 0.9)}
K = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
KERSTIN = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/kerstin/medium/de_DE-kerstin-medium.onnx'
ARCHIVOS = {'kokoro.onnx': K + 'kokoro-v1.0.onnx', 'voces.bin': K + 'voices-v1.0.bin'}
# cómo suenan los nombres propios en cada idioma (se ven tal cual; solo cambia lo que oye el motor de voz)
SUENA = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pronunciacion.json'), encoding='utf-8'))

def modelo(nombre, url):
    f = os.path.join(MODELOS, nombre)
    if not os.path.exists(f):
        os.makedirs(MODELOS, exist_ok=True); urllib.request.urlretrieve(url, f + '.parte'); os.replace(f + '.parte', f)
    return f

def huella(L, rol, texto):
    h = 0xcbf29ce484222325
    for b in f'{L}|{rol}|{texto}'.encode(): h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return f'{h:016x}'

_k = _de = _ja = None
def decir(L, texto):
    global _k, _de, _ja
    cod, voz, vel = IDIOMAS[L]
    for escrito, dicho in SUENA.get(L, {}).items(): texto = re.sub(re.escape(escrito), dicho, texto, flags=re.I)
    if L == 'de':
        from piper_tts import PiperVoice, SynthesisConfig
        if _de is None:
            f = modelo('kerstin.onnx', KERSTIN)
            modelo('kerstin.onnx.json', KERSTIN + '.json'); _de = PiperVoice.load(f)
        tr = list(_de.synthesize(texto, syn_config=SynthesisConfig(length_scale=vel)))
        a, sr = np.concatenate([t.audio_float_array for t in tr]), tr[0].sample_rate
    else:
        if _k is None:
            from kokoro_onnx import Kokoro
            _k = Kokoro(modelo('kokoro.onnx', ARCHIVOS['kokoro.onnx']), modelo('voces.bin', ARCHIVOS['voces.bin']))
        if L == 'ja':
            from misaki import ja
            _ja = _ja or ja.JAG2P(); r = _ja(texto)
            a, sr = _k.create(r[0] if isinstance(r, tuple) else r, voice=voz, speed=vel, lang='ja', is_phonemes=True)
        else: a, sr = _k.create(texto, voice=voz, speed=vel, lang=cod)
    a = np.asarray(a, np.float32)
    if sr != SR:
        g = np.gcd(sr, SR); a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a

medidor = pyln.Meter(SR)
def pulir(a):
    h = SR // 100; n = len(a) // h
    if n < 3: return a
    env = np.sqrt(np.mean(a[:n * h].reshape(n, h) ** 2, axis=1)); voz = np.where(env > env.max() * 10 ** (-38 / 20))[0]
    a = a[max(0, voz[0] * h - int(.03 * SR)):min(len(a), (voz[-1] + 1) * h + int(.08 * SR))].copy()
    g = 10 ** ((OBJETIVO - medidor.integrated_loudness(np.pad(a, (0, max(0, int(.45 * SR) - len(a)))))) / 20)
    a *= min(g, 0.9 / (np.abs(a).max() + 1e-9))
    i, f = int(.005 * SR), int(.02 * SR); a[:i] *= np.linspace(0, 1, i); a[-f:] *= np.linspace(1, 0, f)
    return a

def mp3(a, ruta):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-', '-codec:a', 'libmp3lame', '-b:a', f'{KBPS}k', '-f', 'mp3', ruta + '.parte'], input=np.clip(a, -1, 1).astype('<f4').tobytes(), check=True)
    os.replace(ruta + '.parte', ruta)

lista = json.load(open(os.path.join(CONTENIDO, 'contenido.json'), encoding='utf-8')).get('grabar') or []
hechas, fallos = [], 0
for x in lista[:400]:
    L, rol, texto = x.get('L'), 'c', str(x.get('texto') or '').strip()[:200]
    if L not in IDIOMAS or not texto: continue
    h = huella(L, rol, texto); ruta = os.path.join(CONTENIDO, f'v-{h}.mp3')
    if not os.path.exists(ruta):
        try: mp3(pulir(decir(L, texto)), ruta); print('grabada', L, h)
        except Exception as e: fallos += 1; print('no se pudo grabar', L, h, type(e).__name__, e); continue
    hechas.append(h)
hechas = sorted(set(hechas))
for f in os.listdir(CONTENIDO):   # las que ya no se usan sobran
    if re.fullmatch(r'v-[0-9a-f]{16}\.mp3', f) and f[2:18] not in hechas: os.remove(os.path.join(CONTENIDO, f))
json.dump({'voces': hechas}, open(os.path.join(CONTENIDO, 'voces.json'), 'w'), separators=(',', ':'))
print(f'{len(hechas)} frases grabadas, {fallos} fallos'); sys.exit(1 if fallos and not hechas else 0)
