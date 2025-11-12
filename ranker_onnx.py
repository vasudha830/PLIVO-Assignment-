# src/ranker_onnx.py
import re
from typing import List
from rapidfuzz import process, fuzz
import numpy as np

# Optional imports guarded to allow partial environments
try:
    import onnxruntime as ort  # type: ignore
except Exception:
    ort = None

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM
except Exception:
    torch = None
    AutoTokenizer = None
    AutoModelForMaskedLM = None

# --- knobs ---
# --- knobs ---
MAX_MASK_POSITIONS = 3          # ↓ from 6
MAX_CANDIDATES_SCORING = 3      # ↓ from 8
NAME_FUZZ_THRESHOLD = 90


# quick validators for short-circuiting
VALID_EMAIL_RE = re.compile(r'^[\w\.\-+]+@[\w\.-]+\.[a-z]{2,}$', re.I)
VALID_NUM_RE = re.compile(r'^[₹$]?\s*\d[\d,\,\.]*$')

import os, sys, contextlib

@contextlib.contextmanager
def suppress_all_output():
    """Suppress both stdout and stderr temporarily."""
    with open(os.devnull, 'w') as devnull:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = devnull, devnull
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr

class PseudoLikelihoodRanker:
    def __init__(self, model_name: str = "distilbert-base-uncased", onnx_path: str = None, device: str = "cpu", max_length = 32):
        self.max_length = max_length
        self.model_name = model_name
        self.onnx = None
        self.torch_model = None
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        if onnx_path and ort is not None:
            try:
                self._init_onnx(onnx_path)
            except Exception as e:
                # fallback to torch if ONNX session fails to initialize
                print("Warning: ONNX init failed, falling back to torch model:", e)
                if AutoTokenizer is not None and AutoModelForMaskedLM is not None:
                    self._init_torch()
                else:
                    raise
        elif AutoTokenizer is not None and AutoModelForMaskedLM is not None:
            self._init_torch()
        else:
            raise RuntimeError("Neither onnxruntime nor transformers/torch are available. Please install requirements.")

    def _init_onnx(self, onnx_path: str):
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Disable memory arena overhead
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.onnx = ort.InferenceSession(
            onnx_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )


    def _init_torch(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.torch_model = AutoModelForMaskedLM.from_pretrained(self.model_name)
        self.torch_model.eval()
        self.torch_model.to(self.device)

    def _batch_mask_positions(self, input_ids: np.ndarray, attn: np.ndarray):
        """
        Create a batch of masked sequences, one for each position (unused in main path;
        kept for completeness if you want batch scoring).
        """
        mask_id = self.tokenizer.mask_token_id
        seq = input_ids[0]
        L = int(attn[0].sum())
        positions = list(range(1, L-1))
        batch = np.repeat(seq[None, :], len(positions), axis=0)
        for i, pos in enumerate(positions):
            batch[i, pos] = mask_id
        batch_attn = np.repeat(attn, len(positions), axis=0)
        return batch, batch_attn, np.array(positions, dtype=np.int64)

    def _score_with_onnx(self, text: str):
        if isinstance(text, list):
            # Join token list into one sentence
            text = " ".join(text)

        toks = self.tokenizer(
            text,
            return_tensors="np",
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )

        # Ensure batch dimension is [1, L]
        for k in toks:
            if toks[k].ndim == 1:
                toks[k] = toks[k][None, :]  # add batch dim

        ort_inputs = {k: v for k, v in toks.items()}
        with suppress_all_output():
           logits = self.onnx.run(None, ort_inputs)
        logits = logits[0] if isinstance(logits, list) else logits
        return float(np.mean(logits))


    def _score_with_torch(self, text: str) -> float:
        """
        Fallback scoring using the HuggingFace torch model (slower).
        """
        import torch
        toks = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_length).to(self.device)
        input_ids = toks["input_ids"]
        attn = toks["attention_mask"]
        seq = input_ids[0]
        L = int(attn.sum())
        if L <= 2:
            return -1e9
        positions = list(range(1, L-1))
        # limit positions same as ONNX path
        if len(positions) > MAX_MASK_POSITIONS:
            step = max(1, len(positions) // MAX_MASK_POSITIONS)
            positions = positions[::step][:MAX_MASK_POSITIONS]

        batch = seq.unsqueeze(0).repeat(len(positions), 1)
        for i, pos in enumerate(positions):
            batch[i, pos] = self.tokenizer.mask_token_id
        batch_attn = attn.repeat(len(positions), 1)
        with torch.no_grad():
            out = self.torch_model(input_ids=batch, attention_mask=batch_attn).logits  # [B, L, V]
            orig = seq.unsqueeze(0).repeat(len(positions), 1)
            rows = torch.arange(len(positions))
            cols = torch.tensor(positions)
            token_ids = orig[rows, cols]
            logits_pos = out[rows, cols, :]
            log_probs = logits_pos.log_softmax(dim=-1)
            picked = log_probs[torch.arange(len(rows)), token_ids]
        return float(picked.sum().item())

    def score(self, texts: List[str]):
        toks = self.tokenizer(
            texts,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        with suppress_all_output():
            logits = self.onnx.run(None, toks)
        logits = logits[0] if isinstance(logits, list) else logits
        return [float(np.mean(l)) for l in logits]



    def choose_best(self, candidates: List[str]) -> str:
        """
        Choose the best candidate from a short list.
        Short-circuit rules:
        - if any candidate matches a valid email regex, pick the first valid email
        - else if any candidate looks like a number/currency, pick the first such candidate
        - else score them with PLM
        """
        if not candidates:
            return ""

        # Normalize candidate strings (avoid None / list inputs)
        candidates = [str(c).strip() for c in candidates if c]

        if len(candidates) == 1:
            return candidates[0]

        # --- 1) Quick deterministic picks ---
        for c in candidates:
            if VALID_EMAIL_RE.search(c):      # use search() to handle partial email tokens
                return c
        for c in candidates:
            if VALID_NUM_RE.search(c):
                return c

        # --- 2) Heuristic shortcut ---
        # If all candidates are very short (< 2 words), avoid model call
        if all(len(c.split()) <= 2 for c in candidates):
            return min(candidates, key=len)

        # --- 3) Model scoring ---
        # Cap number of candidates (helps latency)
        to_score = candidates[:MAX_CANDIDATES_SCORING]

        # Ensure everything is string
        to_score = [str(x) for x in to_score]

        try:
            scores = self.score(to_score)
        except Exception as e:
            # fallback if ONNX fails
            print(f"[WARN] ONNX scoring failed: {e}")
            return to_score[0]

        # Handle cases where fewer scores returned
        if len(scores) < len(to_score):
            scores += [-1e9] * (len(to_score) - len(scores))

        idx = int(np.argmax(scores))
        return to_score[idx]
