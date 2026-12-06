#!/usr/bin/env python3
"""Build a fail-closed, ID-indexed guard from the exact target tokenizer.json."""
import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

MAGIC = b"STFUZ002"
LOGICAL_HAN = frozenset(("不","非","无","未","没","否"))
KEYWORDS = set(""" if else elif for while do switch case default break continue return yield def class struct enum union typedef using namespace template typename public private protected static const constexpr consteval volatile mutable auto int float double char bool void long short signed unsigned true false null nullptr none import from as try catch except finally throw raise with async await match lambda pass in is not no never and or new delete operator sizeof typeof let var function export extends implements interface package module require include define endif ifdef ifndef elif pragma assert goto super self this select insert update drop where join on create table begin end then declare grant revoke commit rollback print fn mut pub impl trait unsafe move ref loop dyn crate use mod extern type guard defer protocol extension nil var val fun object when out override final sealed open internal global nonlocal del except synchronized transient native strictfp abstract instanceof throws boolean byte record number string of """.split())

def kind(piece):
    if piece.startswith(" "):
        piece = piece[1:]
    if not piece or piece in LOGICAL_HAN:
        return 0
    if piece.isascii() and piece.isalpha():
        return int(piece.lower() not in KEYWORDS)
    if all(0x3400 <= ord(c) <= 0x4dbf or 0x4e00 <= ord(c) <= 0x9fff
           or 0x20000 <= ord(c) <= 0x2ebef or 0x30000 <= ord(c) <= 0x323af for c in piece):
        return 2
    return 0

def byte_decoder():
    bs = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    cs = bs[:]
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + len(cs) - len(set(range(33,127)) | set(range(161,173)) | set(range(174,256))))
    return dict(zip(map(chr, cs), bs))

def contains_type(obj, name):
    if isinstance(obj, dict):
        return obj.get("type") == name or any(contains_type(v,name) for v in obj.values())
    if isinstance(obj, list):
        return any(contains_type(v,name) for v in obj)
    return False

def build(raw, vocab_size=None, allow_cjk=True):
    obj = json.loads(raw)
    model = obj["model"]
    vocab = model["vocab"]
    if isinstance(vocab, list):
        vocab = {pair[0]: i for i,pair in enumerate(vocab)}
    ids = list(vocab.values())
    added = obj.get("added_tokens", [])
    ids += [t["id"] for t in added]
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid vocabulary IDs")
    if len(set(vocab.values())) != len(vocab):
        raise ValueError("duplicate model IDs")
    size = max(ids) + 1
    if vocab_size is not None:
        if vocab_size < size:
            raise ValueError("target vocabulary is smaller than tokenizer IDs")
        size = vocab_size
    if size > 10000000:
        raise ValueError("vocabulary exceeds safety limit")
    table = bytearray(size)
    decoder = obj.get("decoder", {})
    bytelevel = contains_type(decoder,"ByteLevel")
    metaspace = contains_type(decoder,"Metaspace") or model.get("type") == "Unigram"
    known = bytelevel or metaspace or model.get("type") in ("BPE","WordPiece","WordLevel")
    mapping = byte_decoder()
    for piece,i in vocab.items():
        if not known:
            continue
        if bytelevel:
            try:
                piece = bytes(mapping[c] for c in piece).decode("utf-8")
            except (KeyError,UnicodeDecodeError):
                continue
        elif metaspace:
            piece = piece.replace("▁"," ")
        table[i] = kind(piece)
    for t in added:  # added and special IDs are always exact-only
        table[t["id"]] = 0
    unk = model.get("unk_token")
    if unk in vocab:
        table[vocab[unk]] = 0
    def protect_specials(node):
        if isinstance(node, dict):
            special = node.get("special_tokens")
            if isinstance(special, dict):
                for item in special.values():
                    if isinstance(item, dict):
                        for i in item.get("ids", []):
                            if type(i) is int and 0 <= i < size:
                                table[i] = 0
            for v in node.values():
                protect_specials(v)
        elif isinstance(node, list):
            for v in node:
                protect_specials(v)
    protect_specials(obj.get("post_processor"))
    if not allow_cjk:
        table = bytearray(b if b != 2 else 0 for b in table)
    return MAGIC + struct.pack("<I",size) + hashlib.sha256(raw).digest() + table

def self_test():
    tokens = ["hello","return","中文","（","  word","12","世界","<eos>","；","中文1"]
    raw = json.dumps({"model":{"type":"BPE","vocab":dict(zip(tokens,range(len(tokens))))},"added_tokens":[{"id":7,"special":True}]}).encode()
    out = build(raw)
    assert out[:8] == MAGIC and struct.unpack("<I",out[8:12])[0] == len(tokens)
    assert out[12:44] == hashlib.sha256(raw).digest()
    assert list(out[44:]) == [1,0,2,0,0,0,2,0,0,0]
    assert list(build(raw,12,False)[44:]) == [1,0,0,0,0,0,0,0,0,0,0,0]
    for piece in ["（","）","【","】","｛","｝","；","：",'"',"'", "中文1","中文\n","中文＋","１２"]:
        assert kind(piece) == 0
    assert kind("汉语") == 2 and kind("世界") == 2
    inv = {v:k for k,v in byte_decoder().items()}
    encoded = "".join(inv[b] for b in "中文".encode())
    raw = json.dumps({"model":{"type":"BPE","vocab":{encoded:0}},"decoder":{"type":"ByteLevel"}}).encode()
    assert build(raw)[44:] == b"\x02"
    logical = ["不","非","无","未","没","否","not","no","never","true","false","null","none","nil"]
    pieces = logical + [" " + p for p in logical] + [p.upper() for p in logical[6:]]
    assert all(kind(p) == 0 for p in pieces)
    # Exercise actual table generation, including the decoded ByteLevel and Metaspace forms.
    pieces += ["世界", "hello"]
    for decoder_type in (None, "ByteLevel", "Metaspace"):
        if decoder_type == "ByteLevel":
            encoded_pieces = ["".join(inv[b] for b in p.encode()) for p in pieces]
        elif decoder_type == "Metaspace":
            encoded_pieces = [p.replace(" ", "▁") for p in pieces]
        else:
            encoded_pieces = pieces
        obj = {"model":{"type":"BPE","vocab":dict(zip(encoded_pieces,range(len(pieces))))}}
        if decoder_type:
            obj["decoder"] = {"type":decoder_type}
        raw = json.dumps(obj).encode()
        for allow_cjk in (True, False):
            assert build(raw,allow_cjk=allow_cjk)[44:] == bytes(len(pieces)-2) + bytes((2 if allow_cjk else 0,1))
    print("fuzzy vocabulary guard self-test passed")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer",nargs="?",type=Path)
    p.add_argument("output",nargs="?",type=Path)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--vocab-size",type=int,help="target output head size; pad unused IDs as exact-only")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.tokenizer is None or a.output is None:
        p.error("tokenizer.json and output are required")
    result = build(a.tokenizer.read_bytes(),a.vocab_size,os.environ.get("STRATA_FUZZY_ALLOW_CJK","1") != "0")
    a.output.write_bytes(result)
    print("vocab_size=%d tokenizer_sha256=%s ascii=%d cjk=%d" % (len(result)-44,result[12:44].hex(),result[44:].count(1),result[44:].count(2)))

if __name__ == "__main__":
    main()
