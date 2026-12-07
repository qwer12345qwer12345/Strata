#!/usr/bin/env python3
"""Prototype STFUZ002 guard. Input: Hugging Face tokenizer.json with vocab IDs."""
import argparse
import json
import re
import struct
import unicodedata
from pathlib import Path

# Fail closed: only complete ASCII alphabetic tokens or basic Han characters.
# Substring checks deliberately reject some harmless words, too.
LOGIC_ASCII = ('not','no','never','true','false','null','none','nil','yes','nor',
               'and','or','xor','unless','except','without','cannot','only')
KEYWORDS = set('''if else elif for while do switch case default break continue return
class struct enum union interface namespace using import from as def function lambda
try catch finally throw raise except with yield async await assert pass global nonlocal
public private protected static const constexpr consteval constinit volatile mutable
inline virtual override final auto void int float double char bool long short unsigned signed
new delete this super self typeof sizeof instanceof in is let var fn match where impl trait
use pub mod crate unsafe move ref mut dyn loop select select distinct insert update delete
create drop alter table join on into values set begin end then when exists null coalesce
print printf include define undef endif pragma goto operator template typename typedef
requires concept friend explicit extern register thread local synchronized throws extends
implements package abstract native transient strictfp record sealed permits export debugger
await eval exec input output not no never true false null none nil yes and or xor'''.split())
LOGIC_HAN = frozenset('不非无未没否無沒別别莫勿毋免禁禁止真假是错錯對对零一二三四五六七八九十百千萬万億亿兩两壹貳贰參叁肆伍陸陆柒捌玖拾佰仟')
ASCII = re.compile(r'[A-Za-z]+\Z', re.ASCII)

def classify(token):
    if not isinstance(token, str) or not token or unicodedata.normalize('NFKC', token) != token:
        return 0
    # No whitespace, BPE whitespace marker, punctuation, digits, or byte escapes.
    if ASCII.fullmatch(token):
        s = token.lower()
        return 0 if s in KEYWORDS or any(w in s for w in LOGIC_ASCII) else 1
    if all('\u4e00' <= c <= '\u9fff' and c not in LOGIC_HAN and unicodedata.category(c) == 'Lo' for c in token):
        return 2
    return 0

def build(doc):
    vocab = doc['model']['vocab']
    if isinstance(vocab, list):
        vocab = {entry[0]: i for i, entry in enumerate(vocab)}
    if not isinstance(vocab, dict):
        raise ValueError('unsupported vocabulary')
    ids = {}
    for tok, i in vocab.items():
        if type(i) is not int or not 0 <= i < 10_000_000 or i in ids:
            raise ValueError('invalid or duplicate token ID')
        ids[i] = classify(tok)
    for entry in doc.get('added_tokens', []):
        i = entry['id']
        if type(i) is not int or not 0 <= i < 10_000_000:
            raise ValueError('invalid added token ID')
        ids[i] = 0  # even non-special added tokens are exact-only
    if not ids:
        raise ValueError('empty vocabulary')
    n = max(ids) + 1
    # Dense byte map: one 0/1/2 byte per token; unspecified IDs remain zero.
    payload = bytearray(n)
    for i, v in ids.items():
        payload[i] = v
    return b'STFUZ002' + struct.pack('<I', n) + payload

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tokenizer_json', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    a.output.write_bytes(build(json.loads(a.tokenizer_json.read_text(encoding='utf-8'))))

if __name__ == '__main__':
    main()
