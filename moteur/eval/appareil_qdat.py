"""Métriques qdat_bench du moteur sur l'appareil, à partir des rapports de appareil_lancer.js.

Usage : python eval/appareil_qdat.py rapports.json train.parquet
"""
import sys, json, collections
import os
ICI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ICI, '..')); sys.path.insert(0, ICI)
import pyarrow.parquet as pq
from evaluer_qdat import verite, categorie, predictions, SEUILS
from nour_moteur.reference import reference
ref = reference(5, 109, 7)
t = pq.read_table(sys.argv[2], columns=['phonetic_transcript'])
hum = t.column('phonetic_transcript').to_pylist()
d = json.load(open(sys.argv[1]))
st = {s: collections.defaultdict(lambda: [0, 0, 0, 0]) for s in SEUILS}
ident = 0; tps = []
for x in d:
    r = x['rapport']
    if 'erreur' in r: print('ERREUR', x['id'], r['erreur']); continue
    v = verite(ref, hum[x['id']]); p = predictions(r)
    assert len(p) == len(v), (len(p), len(v))
    ident += r['entendu'] == hum[x['id']].replace(' ', ''); tps.append(r['temps']['total_s'] / max(r['temps']['audio_s'], .1))
    for s in SEUILS:
        for g, vv, pp in zip(ref.groupes, v, p):
            for cat in ('global', categorie(g)):
                c = st[s][cat]; f = pp >= s and pp > 0
                c[0 if vv and f else 1 if f else 2 if vv else 3] += 1
print('identique humain', round(ident / len(d), 3), 'facteur temps', round(sum(tps) / len(tps), 3))
for s in SEUILS:
    print('confiance >=', s)
    for cat, (vp, fp, fn, vn) in sorted(st[s].items()):
        P = vp / max(1, vp + fp); R = vp / max(1, vp + fn)
        print(f'   {cat:15s} P={P:.2f} R={R:.2f} FA={fp / max(1, fp + vn):.3f} VP={vp} FP={fp} FN={fn}')
