/**
 * The same text encoding as part_b/sentiment/text.py (checked against parity.json by text.test.ts):
 * lower-case, curly apostrophes -> straight, tokens = [a-z0-9]+ with an optional 'xx part,
 * ids 0 = padding / 1 = unknown / 2.. = vocabulary, keep the first maxLen ids, pad with 0 at the front.
 */

export interface Vocab {
  pad_id: number;
  oov_id: number;
  max_len: number;
  words: string[];
}

const TOKEN = /[a-z0-9]+(?:'[a-z]+)?/g;

export function tokenize(text: string): string[] {
  return text.toLowerCase().replace(/[‘’]/g, "'").match(TOKEN) ?? [];
}

export class Encoder {
  readonly maxLen: number;
  readonly padId: number;
  readonly oovId: number;
  private readonly index: Map<string, number>;

  constructor(vocab: Vocab) {
    this.maxLen = vocab.max_len;
    this.padId = vocab.pad_id;
    this.oovId = vocab.oov_id;
    this.index = new Map(vocab.words.map((w, i) => [w, i + 2]));
  }

  /** Token ids before truncation and padding. */
  ids(tokens: string[]): number[] {
    return tokens.map((t) => this.index.get(t) ?? this.oovId);
  }

  /** Model input row: the first maxLen ids, front-padded with padId. */
  pad(ids: number[]): Int32Array {
    const kept = ids.slice(0, this.maxLen);
    const row = new Int32Array(this.maxLen).fill(this.padId);
    row.set(kept, this.maxLen - kept.length);
    return row;
  }

  encode(text: string): Int32Array {
    return this.pad(this.ids(tokenize(text)));
  }
}
