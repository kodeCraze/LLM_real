"""Byte Pair Encoding (BPE) Tokenizer implementation."""

import json
import pickle
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import regex


class BPETokenizer:
    """
    Byte Pair Encoding Tokenizer with pre-tokenization.
    Supports GPT-2 style tokenization.
    """

    GPT2_PAT = regex.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, vocab_size: int = 32000):
        self.vocab_size = vocab_size
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.special_tokens: Dict[str, int] = {}
        self.pattern = self.GPT2_PAT

    def train(self, text: str, verbose: bool = False):
        """Train BPE on text corpus."""
        # Pre-tokenize
        words = self._pre_tokenize(text)

        # Get initial vocabulary from all unique bytes
        vocab = self._get_initial_vocab(words)

        # Get word frequencies
        word_freqs = defaultdict(int)
        for word in words:
            word_freqs[tuple(word)] += 1

        # Build vocab with BPE merges
        num_merges = self.vocab_size - len(vocab)

        for i in range(num_merges):
            # Count pairs
            pairs = self._get_pairs(word_freqs)

            if not pairs:
                break

            # Get best pair
            best = max(pairs, key=pairs.get)

            # Merge all occurrences
            word_freqs = self._merge_vocab(best, word_freqs)

            # Update vocab
            new_token = best[0] + best[1]
            vocab[new_token] = len(vocab)
            self.merges.append(best)

            if verbose and i % 100 == 0:
                print(f"Merge {i}/{num_merges}: {best[0]} + {best[1]} -> {new_token}")

        self.vocab = vocab
        self.inverse_vocab = {v: k for k, v in vocab.items()}

    def _pre_tokenize(self, text: str) -> List[List[str]]:
        """Pre-tokenize text into words."""
        words = []
        for match in self.pattern.finditer(text):
            word = match.group()
            # Convert to bytes then to list of byte strings
            word_bytes = word.encode("utf-8")
            word_chars = [bytes([b]).decode("utf-8", errors="replace") for b in word_bytes]
            words.append(word_chars)
        return words

    def _get_initial_vocab(self, words: List[List[str]]) -> Dict[str, int]:
        """Get initial vocabulary from unique bytes."""
        vocab = {}
        # Add all unique bytes
        all_bytes = set()
        for word in words:
            all_bytes.update(word)

        for i, byte in enumerate(sorted(all_bytes)):
            vocab[byte] = i

        # Add special tokens at end
        special_tokens = ["<|endoftext|>", "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]
        for token in special_tokens:
            vocab[token] = len(vocab)
            self.special_tokens[token] = vocab[token]

        return vocab

    def _get_pairs(self, word_freqs: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, str], int]:
        """Count frequency of all adjacent pairs."""
        pairs = defaultdict(int)
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        return pairs

    def _merge_vocab(
        self, pair: Tuple[str, str], word_freqs: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, ...], int]:
        """Merge all occurrences of pair in vocabulary."""
        bigram = re.escape(pair[0]) + re.escape(pair[1])
        pattern = re.compile(bigram)

        new_word_freqs = {}
        for word, freq in word_freqs.items():
            word_str = "".join(word)
            new_word_str = pattern.sub(pair[0] + pair[1], word_str)
            new_word = tuple(new_word_str)
            new_word_freqs[new_word] = freq

        return new_word_freqs

    def encode(self, text: str, allowed_special: Optional[set] = None) -> List[int]:
        """Encode text to token IDs."""
        if allowed_special is None:
            allowed_special = set()

        # Handle special tokens
        for token in allowed_special:
            if token in text:
                parts = text.split(token)
                result = []
                for i, part in enumerate(parts):
                    if i > 0:
                        result.append(self.special_tokens[token])
                    result.extend(self.encode(part, allowed_special))
                return result

        # Pre-tokenize
        words = self._pre_tokenize(text)

        # Encode each word
        token_ids = []
        for word in words:
            # Apply BPE merges
            word_str = "".join(word)
            tokens = self._encode_word(word_str)
            token_ids.extend(tokens)

        return token_ids

    def _encode_word(self, word: str) -> List[int]:
        """Encode a single word using BPE."""
        # Split into initial symbols
        word_tokens = [bytes([b]).decode("utf-8", errors="replace") for b in word.encode("utf-8")]

        # Apply merges in order
        for merge in self.merges:
            new_word = []
            i = 0
            while i < len(word_tokens):
                if i < len(word_tokens) - 1 and word_tokens[i] == merge[0] and word_tokens[i + 1] == merge[1]:
                    new_word.append(merge[0] + merge[1])
                    i += 2
                else:
                    new_word.append(word_tokens[i])
                    i += 1
            word_tokens = new_word

        # Convert to IDs
        return [self.vocab.get(token, self.special_tokens["<|unk|>"]) for token in word_tokens]

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        tokens = []
        for id_ in token_ids:
            if id_ in self.inverse_vocab:
                tokens.append(self.inverse_vocab[id_])
            else:
                tokens.append("<|unk|>")

        # Join tokens
        text = "".join(tokens)

        # Convert byte strings to actual bytes then decode
        try:
            # Handle special tokens
            text = text.replace("<|endoftext|>", "")
            text = text.replace("<|pad|>", "")
            text = text.replace("<|unk|>", "")
            text = text.replace("<|bos|>", "")
            text = text.replace("<|eos|>", "")

            return text
        except:
            return text

    def save(self, path: str):
        """Save tokenizer to file."""
        data = {
            "vocab": self.vocab,
            "merges": self.merges,
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str):
        """Load tokenizer from file."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.vocab = data["vocab"]
        self.merges = data["merges"]
        self.special_tokens = data["special_tokens"]
        self.vocab_size = data["vocab_size"]
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

    def save_json(self, path: str):
        """Save in HuggingFace format."""
        # Convert merges to format expected by HuggingFace
        merges_str = [f"{a} {b}" for a, b in self.merges]

        data = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": v, "content": k, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
                for k, v in self.special_tokens.items()
            ],
            "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "post_processor": None,
            "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": "<|unk|>",
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "vocab": self.vocab,
                "merges": merges_str,
            },
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @property
    def pad_token_id(self) -> int:
        return self.special_tokens.get("<|pad|>", 0)

    @property
    def eos_token_id(self) -> int:
        return self.special_tokens.get("<|endoftext|>", 1)

    @property
    def bos_token_id(self) -> int:
        return self.special_tokens.get("<|bos|>", 2)

    @property
    def unk_token_id(self) -> int:
        return self.special_tokens.get("<|unk|>", 3)

    def __len__(self) -> int:
        return len(self.vocab)
