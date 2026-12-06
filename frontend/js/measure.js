// Profile / front / basal measurements computed on the current (deformed) mesh. Values in mm / degrees.
const get = (pos, i) => [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];

function angle2d(a, o, b) {
  // angle at o in the sagittal (y,z) plane
  const v1 = [a[1] - o[1], a[2] - o[2]], v2 = [b[1] - o[1], b[2] - o[2]];
  const c = (v1[0] * v2[0] + v1[1] * v2[1]) / (Math.hypot(...v1) * Math.hypot(...v2));
  return (Math.acos(Math.max(-1, Math.min(1, c))) * 180) / Math.PI;
}
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 1000;

export function measure(pos, A) {
  const g = (k) => get(pos, A[k]);
  const G = g('glabella'), N = g('nasion'), T = g('pronasale'), SN = g('subnasale'), C = g('columella'), LS = g('labraleSup');
  const ABL = g('alarBaseL'), ABR = g('alarBaseR'), TL = g('tipL'), TR = g('tipR'), DL = g('dorsumL'), DR = g('dorsumR');
  const AB = [(ABL[0] + ABR[0]) / 2, (ABL[1] + ABR[1]) / 2, (ABL[2] + ABR[2]) / 2];
  const length = dist(N, T);
  // dorsal hump: how far the rhinion stands out of the nasion–tip line, sagittal plane (+ = convex)
  const RH = g('rhinion');
  const ly = T[1] - N[1], lz = T[2] - N[2], ll = Math.hypot(ly, lz) || 1;
  const hump = (((RH[1] - N[1]) * lz - (RH[2] - N[2]) * ly) / ll) * 1000;
  const proj = (T[2] - AB[2]) * 1000;
  return {
    points: { G, N, T, SN, C, LS, ABL, ABR, TL, TR, DL, DR, AB, RH },
    values: [
      { id: 'nasofrontal', name: 'Alın–burun açısı', v: angle2d(G, N, T), unit: '°' },
      { id: 'nasolabial', name: 'Burun–dudak açısı', v: angle2d(C, SN, LS), unit: '°' },
      { id: 'projection', name: 'Burun ucu öne çıkıklığı', v: proj, unit: 'mm' },
      { id: 'length', name: 'Burun uzunluğu', v: length, unit: 'mm' },
      { id: 'hump', name: 'Sırt kemeri yüksekliği', v: hump, unit: 'mm' },
      { id: 'goode', name: 'Goode oranı', v: proj / length, unit: '' },
      { id: 'alarBase', name: 'Kanat tabanı genişliği', v: dist(ABL, ABR), unit: 'mm' },
      { id: 'tipWidth', name: 'Burun ucu genişliği', v: dist(TL, TR), unit: 'mm' },
      { id: 'dorsumWidth', name: 'Burun sırtı genişliği', v: dist(DL, DR), unit: 'mm' },
    ],
  };
}

// line segments to draw (pairs of point keys) per view family
export const LINES = {
  profile: [['G', 'N'], ['N', 'T'], ['N', 'RH'], ['RH', 'T'], ['SN', 'C'], ['SN', 'LS'], ['AB', 'T']],
  front: [['DL', 'DR'], ['TL', 'TR'], ['ABL', 'ABR']],
  bottom: [['ABL', 'ABR'], ['TL', 'TR'], ['SN', 'T']],
};
