"""Motor local opcional: Qwen2.5-1.5B-Instruct + adaptador LoRA entrenado en Colab.

Permite usar el modelo ajustado (requisito 5) dentro de la aplicación, con el mismo
RAG y los mismos filtros de calidad que el motor Gemini. Se ejecuta en CPU:
- La primera vez descarga el modelo base de Hugging Face (unos 3 GB) a la caché del usuario.
- El adaptador LoRA se fusiona con el modelo base al cargarlo (merge_and_unload), lo que
  evita el coste extra de calcular las matrices LoRA en cada paso de generación.
- Se usa float32, que es la precisión más rápida y estable en CPU (unos 6 GB de RAM).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import ROOT_DIR
from .llm_client import LLMResponse

ADAPTER_DIR = ROOT_DIR / "finetuning" / "resultados" / "lora-planificador-viajes"


def _physical_cores() -> int:
    """Núcleos físicos: en CPU, usar también los hilos lógicos suele ralentizar la generación."""
    try:
        import psutil

        return psutil.cpu_count(logical=False) or max(1, (os.cpu_count() or 2) // 2)
    except ImportError:
        return max(1, (os.cpu_count() or 2) // 2)


def local_status(adapter_dir: Path = ADAPTER_DIR) -> tuple[bool, str]:
    """Indica si el motor local se puede usar y, si no, por qué."""
    needed = ["adapter_config.json", "adapter_model.safetensors"]
    missing = [f for f in needed if not (adapter_dir / f).exists()]
    if missing:
        return False, f"No se encuentra el adaptador LoRA en {adapter_dir} (faltan: {', '.join(missing)})."
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return False, f"Falta una librería para el motor local ({exc.name}). Ejecuta: pip install -r requirements.txt"
    return True, "Adaptador LoRA disponible."


class LocalLoRAModel:
    def __init__(self, adapter_dir: Path = ADAPTER_DIR, max_new_tokens: int = 2048, threads: int | None = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        self.base_name = cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")
        self.name = f"{self.base_name.split('/')[-1]} + LoRA (local, CPU)"
        self.max_new_tokens = max_new_tokens
        torch.set_num_threads(threads or int(os.getenv("LOCAL_THREADS", 0)) or _physical_cores())
        self._torch = torch

        tok_source = adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else self.base_name
        self.tok = AutoTokenizer.from_pretrained(tok_source)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        t0 = time.perf_counter()
        base = AutoModelForCausalLM.from_pretrained(self.base_name, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, str(adapter_dir))
        self.model = model.merge_and_unload()
        self.model.eval()
        self.load_seconds = round(time.perf_counter() - t0, 1)

    def generate(self, messages: list[dict]) -> LLMResponse:
        """Generación determinista (greedy), igual que en la evaluación de Colab."""
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False)
        t0 = time.perf_counter()
        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self.tok.pad_token_id,
            )
        latency = time.perf_counter() - t0
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return LLMResponse(
            text=self.tok.decode(new_tokens, skip_special_tokens=True),
            model=self.name,
            latency_s=round(latency, 1),
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=int(new_tokens.shape[0]),
        )
