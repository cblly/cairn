// Dev check: WCAG contrast of the palette pairs used in src/styles.css.
const lum = (h) => { const c = [1,3,5].map(i => parseInt(h.slice(i,i+2),16)/255).map(v => v<=0.03928? v/12.92 : ((v+0.055)/1.055)**2.4); return 0.2126*c[0]+0.7152*c[1]+0.0722*c[2]; };
const cr = (a,b) => { const [x,y]=[lum(a),lum(b)].sort((p,q)=>q-p); return (x+0.05)/(y+0.05); };
const themes = {
  light: { bg:"#f5f1ea", surface:"#fbf9f5", ink:"#231f1a", muted:"#5b5347", link:"#2f5a2d", accent:"#3b5a39", accentInk:"#ffffff", warnBg:"#f6ebcd", badBg:"#f8e3df", okInk:"#2c5a2a", badInk:"#9b2f22", lineStrong:"#8f8676", focus:"#1b4f9c" },
  dark: { bg:"#1b1916", surface:"#23201c", ink:"#ece6db", muted:"#b0a799", link:"#a6c796", accent:"#a6c796", accentInk:"#14200e", warnBg:"#3a3013", badBg:"#3d1f1b", okInk:"#a6c796", badInk:"#f0a699", lineStrong:"#80786a", focus:"#8fb8ff" },
};
let bad = 0;
for (const [n,t] of Object.entries(themes)) {
  const pairs = [["ink/bg",t.ink,t.bg],["muted/bg",t.muted,t.bg],["muted/surface",t.muted,t.surface],["link/bg",t.link,t.bg],["accentInk/accent",t.accentInk,t.accent],["ink/warnBg",t.ink,t.warnBg],["ink/badBg",t.ink,t.badBg],["okInk/bg",t.okInk,t.bg],["badInk/bg",t.badInk,t.bg],["badInk/badBg",t.badInk,t.badBg],["muted/warnBg",t.muted,t.warnBg],["lineStrong/bg (UI 3:1)",t.lineStrong,t.bg],["focus/bg (UI 3:1)",t.focus,t.bg]];
  for (const [l,a,b] of pairs) { const r = cr(a,b); const min = l.includes("UI") ? 3 : 4.5; if (r<min) bad++; console.log(n.padEnd(6), l.padEnd(24), r.toFixed(2), r<min ? "FAIL":"ok"); }
}
process.exit(bad?1:0);
