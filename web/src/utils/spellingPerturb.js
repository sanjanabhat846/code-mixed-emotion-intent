/**
 * Deterministic Romanized spelling perturbation utility for Robustness Testing.
 * Applies realistic Indian social-media spelling variation (vowel reduction,
 * aspirate simplification, elongation) so the live /analyze pipeline can be
 * probed at varying noise levels.
 */
export function perturbSpelling(text, level) {
  if (!text || level <= 0) return text;
  const ratio = level / 100;
  const parts = text.split(/(\s+)/);
  let idx = 0;

  return parts
    .map((part) => {
      if (/^\s+$/.test(part) || /^[\p{P}\p{S}]+$/u.test(part)) return part;
      if (/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u.test(part)) return part;

      idx += 1;
      const hash = ((idx * 37 + Math.round(ratio * 10)) % 10) / 10;
      if (hash > ratio) return part;

      let out = part;
      if (ratio >= 0.25) {
        out = out.replace(/aa/gi, "a").replace(/ee/gi, "i").replace(/oo/gi, "u");
      }
      if (ratio >= 0.5) {
        out = out.replace(/th/gi, "t").replace(/bh/gi, "b").replace(/dh/gi, "d");
      }
      if (ratio >= 0.75) {
        out = out.replace(/([aeiou])$/i, "$1$1$1");
      }
      if (ratio >= 0.9 && out.length > 4) {
        out = out[0] + out.slice(1, -1).replace(/[aeiou]/i, "") + out.slice(-1);
      }
      return out;
    })
    .join("");
}
