/**
 * Deterministic Romanized spelling perturbation utility for Robustness Testing.
 * Applies realistic Indian social-media spelling variation (vowel lengthening/
 * reduction, consonant gemination, aspirate variation, expressive elongation,
 * and casual vowel drop) so the live /analyze pipeline can be probed reliably
 * at any non-zero noise intensity (10%–100%).
 */
function perturbSingleToken(part, ratio) {
  let out = part;

  // Stage 1 (>=10%): Realistic Indic vowel/geminate interchange
  if (out.includes("aa") || out.includes("ee") || out.includes("oo")) {
    out = out.replace(/aa/gi, "a").replace(/ee/gi, "i").replace(/oo/gi, "u");
  } else if (/([ktnmdpl])\1/i.test(out)) {
    // Collapse geminate consonants (matte -> mate, illa -> ila, hogtini)
    out = out.replace(/([ktnmdpl])\1/i, "$1");
  } else if (/[auio]/i.test(out) && out.length >= 4) {
    // Lengthen an internal vowel (nanu -> naanu, hogtini -> hoogtini, lets -> leets)
    out = out.replace(/([aeiou])([^aeiou])/i, "$1$1$2");
  }

  // Stage 2 (>=40%): Aspirate shifts (th<->t, dh<->d, bh<->b, k->kh)
  if (ratio >= 0.4) {
    if (/(th|bh|dh)/i.test(out)) {
      out = out.replace(/th/gi, "t").replace(/bh/gi, "b").replace(/dh/gi, "d");
    } else if (/([td])/i.test(out) && out.length >= 4) {
      out = out.replace(/([td])([aeiou])/i, "$1h$2");
    }
  }

  // Stage 3 (>=70%): Expressive final vowel elongation (so -> sooo, nanu -> naanuuu)
  if (ratio >= 0.7) {
    out = out.replace(/([aeiou])$/i, "$1$1$1");
  }

  // Stage 4 (>=90%): Casual SMS vowel omission inside longer words
  if (ratio >= 0.9 && out.length > 4) {
    out = out[0] + out.slice(1, -1).replace(/[aeiou]/i, "") + out.slice(-1);
  }

  return out;
}

export function perturbSpelling(text, level) {
  if (!text || level <= 0) return text;
  const ratio = Math.min(1, Math.max(0, level / 100));
  const parts = text.split(/(\s+)/);
  let wordIdx = 0;
  let changedCount = 0;
  let firstAlphaSlot = -1;

  const result = parts.map((part, slotIdx) => {
    if (/^\s+$/.test(part) || /^[\p{P}\p{S}]+$/u.test(part)) return part;
    if (/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u.test(part)) return part;
    if (!/[a-zA-Z]/.test(part)) return part;

    if (firstAlphaSlot === -1 && part.length >= 3) {
      firstAlphaSlot = slotIdx;
    }

    wordIdx += 1;
    // Select roughly `ratio` fraction of words deterministically, with higher sensitivity at low noise
    const bucket = ((wordIdx * 3 + Math.round(ratio * 7)) % 10) / 10;
    if (bucket > ratio + 0.05) return part;

    const perturbed = perturbSingleToken(part, ratio);
    if (perturbed !== part) changedCount += 1;
    return perturbed;
  });

  // Guarantee at least one visible spelling perturbation when level > 0
  if (changedCount === 0 && firstAlphaSlot !== -1) {
    const fallbackWord = result[firstAlphaSlot];
    const forced = perturbSingleToken(fallbackWord, Math.max(ratio, 0.4));
    result[firstAlphaSlot] =
      forced !== fallbackWord
        ? forced
        : fallbackWord.replace(/([aeiou])$/i, "$1$1") || `${fallbackWord}a`;
  }

  return result.join("");
}
