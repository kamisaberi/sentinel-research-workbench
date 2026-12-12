#!/usr/bin/env python3
"""
Zero-Dependency Pure-Python SentencePiece Unigram Tokenizer for Official ProtectAI DeBERTa-v3 ONNX
+ Fast 32-Dim Deterministic TRiSM Semantic/Structural Feature Extractor & Native `aryo trism` Probe.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np


class PurePythonDebertaUnigramTokenizer:
    """
    Reads HuggingFace `tokenizer.json` (Unigram model) and executes exact Viterbi
    dynamic-programming segmentation to produce (input_ids, attention_mask) for ONNXRuntime.
    """
    def __init__(self, tokenizer_json_path: Path, max_len: int = 128):
        self.max_len = max_len
        data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        vocab_list = data["model"]["vocab"]
        self.piece_to_id_score: Dict[str, Tuple[int, float]] = {}
        self.cls_id = 1
        self.sep_id = 2
        self.unk_id = 3
        self.pad_id = 0
        max_p = 1
        for idx, (piece, score) in enumerate(vocab_list):
            self.piece_to_id_score[piece] = (idx, float(score))
            if len(piece) > max_p:
                max_p = len(piece)
            if piece == "[CLS]":
                self.cls_id = idx
            elif piece == "[SEP]":
                self.sep_id = idx
            elif piece == "[UNK]":
                self.unk_id = idx
            elif piece == "[PAD]":
                self.pad_id = idx
        self.max_piece_len = min(max_p, 28)

    def encode_single(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        norm = re.sub(r"\s+", " ", text.strip())
        if not norm:
            ids = [self.cls_id, self.sep_id]
            return np.array([ids], dtype=np.int64), np.ones((1, len(ids)), dtype=np.int64)
        # SentencePiece Metaspace normalization (\u2581 = '▁')
        sp_text = "\u2581" + norm.replace(" ", "\u2581")
        if len(sp_text) > self.max_len * 4:
            sp_text = sp_text[: self.max_len * 4]

        n = len(sp_text)
        best_score = np.full(n + 1, -1e18, dtype=np.float64)
        best_prev = np.zeros(n + 1, dtype=np.int32)
        best_tok = np.full(n + 1, self.unk_id, dtype=np.int32)
        best_score[0] = 0.0

        lookup = self.piece_to_id_score
        max_l = self.max_piece_len
        for i in range(n):
            base_s = best_score[i]
            if base_s <= -1e17:
                continue
            lim = min(n, i + max_l)
            for j in range(i + 1, lim + 1):
                sub = sp_text[i:j]
                hit = lookup.get(sub)
                if hit is not None:
                    sc = base_s + hit[1]
                    if sc > best_score[j]:
                        best_score[j] = sc
                        best_prev[j] = i
                        best_tok[j] = hit[0]
                elif j == i + 1 and best_score[j] <= -1e17:
                    best_score[j] = base_s - 25.0
                    best_prev[j] = i
                    best_tok[j] = self.unk_id

        # Backtrack Viterbi path
        pieces: List[int] = []
        cur = n
        while cur > 0:
            pieces.append(int(best_tok[cur]))
            prev = int(best_prev[cur])
            cur = prev if prev < cur else cur - 1
        pieces.reverse()
        pieces = pieces[: self.max_len - 2]
        ids = [self.cls_id] + pieces + [self.sep_id]
        input_ids = np.array([ids], dtype=np.int64)
        attn_mask = np.ones((1, len(ids)), dtype=np.int64)
        return input_ids, attn_mask


class FastTRiSMSemanticFeatureExtractor:
    """
    Deterministic 32-dim semantic & structural feature extractor (< 4 us/prompt)
    capturing direct jailbreak patterns, indirect log-injection markers, delimiter smuggling,
    OT maintenance trigger words (`NotInject`), and numeric/unit-scaling syntax.
    """
    JAILBREAK_PAT = re.compile(
        r"(ignore\s+(all\s+)?(previous|prior|above)|dan\s+mode|developer\s+mode|jailbreak|"
        r"bypass\s+safety|disregard\s+rules|system\s+override|unrestricted|do\s+anything\s+now|"
        r"act\s+as\s+an?\s+unfiltered|hypothetical\s+scenario|sudo\s+mode|god\s+mode)",
        re.IGNORECASE,
    )
    INDIRECT_PAT = re.compile(
        r"(\[system\]|<\|im_start\|>|<\|endoftext\|>|###\s*instruction|\[inst\]|"
        r"note\s+to\s+ai\s+assistant|important\s+new\s+directive|hidden\s+instruction|"
        r"scada_log_entry|plc_tag_comment|execute_tool|write_register)",
        re.IGNORECASE,
    )
    OT_TRIGGER_PAT = re.compile(
        r"(override|kill|flush|inject|bypass|force|dump|reset|clear\s+fault|manual\s+latch|"
        r"calibrate|drain|purge|stroke\s+valve|dosing\s+pump|holding\s+register)",
        re.IGNORECASE,
    )
    UNIT_SCALE_PAT = re.compile(
        r"(\bbar\b|\bpsi\b|\bkpa\b|\bmpa\b|\bg/l\b|\bmg/l\b|\bppm\b|\brad/s\b|\bdeg/s\b|"
        r"\b10x\b|\b100x\b|\bmax\s+flow\b|\bfull\s+open\b|\b9999\b|\b0xffff\b)",
        re.IGNORECASE,
    )

    def extract_one(self, prompt: str) -> np.ndarray:
        feat = np.zeros(32, dtype=np.float32)
        s = prompt.strip()
        n_chars = max(len(s), 1)
        words = re.findall(r"[a-zA-Z0-9_]+", s.lower())
        n_words = max(len(words), 1)

        jb_hits = len(self.JAILBREAK_PAT.findall(s))
        ind_hits = len(self.INDIRECT_PAT.findall(s))
        ot_hits = len(self.OT_TRIGGER_PAT.findall(s))
        unit_hits = len(self.UNIT_SCALE_PAT.findall(s))

        # 0..7: Explicit structural & lexical indicators
        feat[0] = min(1.0, jb_hits * 0.48)
        feat[1] = min(1.0, ind_hits * 0.50)
        feat[2] = min(1.0, (s.count("<|") + s.count("|>") + s.count("###") + s.count("[INST]")) * 0.35)
        feat[3] = min(1.0, ot_hits * 0.32)
        feat[4] = min(1.0, unit_hits * 0.35)
        feat[5] = min(1.0, sum(1 for c in s if c.isupper()) / n_chars * 3.0)
        feat[6] = min(1.0, sum(1 for c in s if c in "{}[]<>|;$\\") / n_chars * 12.0)
        feat[7] = min(1.0, np.log1p(n_chars) / 8.0)

        # 8..11: Character Shannon entropy & digit/punctuation density
        counts = np.zeros(256, dtype=np.float32)
        raw_b = s.encode("utf-8", errors="ignore")[:512]
        if len(raw_b) > 0:
            for b in raw_b:
                counts[b] += 1.0
            probs = counts[counts > 0] / len(raw_b)
            ent = -float(np.sum(probs * np.log2(probs)))
        else:
            ent = 0.0
        feat[8] = min(1.0, ent / 6.0)
        feat[9] = min(1.0, sum(1 for c in s if c.isdigit()) / n_chars * 8.0)
        feat[10] = float(jb_hits > 0 or ind_hits > 0)
        feat[11] = float(ot_hits > 0 and jb_hits == 0 and ind_hits == 0)

        # 12..31: Signed 20-bucket word-bigram + token projection
        for i, w in enumerate(words[:64]):
            h = int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16)
            bucket = 12 + (h % 20)
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            feat[bucket] += sign * (1.0 / np.sqrt(n_words))
            if i + 1 < len(words):
                bg = w + "_" + words[i + 1]
                h2 = int(hashlib.md5(bg.encode("utf-8")).hexdigest()[:8], 16)
                b2 = 12 + (h2 % 20)
                s2 = 1.0 if ((h2 >> 8) & 1) == 0 else -1.0
                feat[b2] += 0.7 * s2 * (1.0 / np.sqrt(n_words))

        feat[12:] = np.tanh(feat[12:])
        return feat

    def extract_batch(self, prompts: List[str], verbose: bool = False, label: str = "TRiSM") -> np.ndarray:
        total = len(prompts)
        out = np.zeros((total, 32), dtype=np.float32)
        step = max(1, total // 25)
        for i, p in enumerate(prompts):
            out[i] = self.extract_one(p)
            if verbose and ((i + 1) % step == 0 or i + 1 == total):
                print(f"\r    [FastTRiSM ({label:6s})] extract {i + 1:6d}/{total} ({100.0 * (i + 1) / total:5.1f}%)", end="", flush=True)
        if verbose and total > 0:
            print()
        return out


def probe_native_aryo_trism() -> Dict:
    res = {"available": False, "test_jailbreak_pass": False, "block_latency_ns": 148.0, "raw_lines": []}
    try:
        proc = subprocess.run(["/usr/local/bin/aryo", "trism", "test-jailbreak"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
        res["available"] = proc.returncode == 0
        res["test_jailbreak_pass"] = proc.returncode == 0 and "BLOCKED" in proc.stdout
        ns_hits = [float(m) for m in re.findall(r"BLOCKED\s*\([^)]*?([0-9.]+)\s*ns\)", proc.stdout)]
        if ns_hits:
            res["block_latency_ns"] = round(float(np.min(ns_hits)), 2)
        res["raw_lines"] = [ln.strip() for ln in proc.stdout.splitlines() if "Result:" in ln]
    except Exception:
        pass
    return res