from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests


class LLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        cache_path: Optional[str | Path] = None,
        max_workers: int = 4,
        timeout: int = 60,
    ) -> None:
        self.api_key = (api_key or os.getenv("DEEPSEEK_API_KEY", "")).strip()
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")).rstrip("/")
        self.model = (model or os.getenv("DEEPSEEK_MODEL", "deepseek-flash")).strip()
        self.timeout = timeout
        self.max_workers = max_workers
        self.cache_path = Path(cache_path) if cache_path else None
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}
        self.usage = {"requests": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}

        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._cache = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _cache_key(self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int) -> str:
        raw = json.dumps(
            {
                "model": self.model,
                "system": system_prompt,
                "user": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.cache_path)

    def complete(
        self,
        user_prompt: str,
        system_prompt: str = "You are an expert graph machine learning and domain taxonomy specialist.",
        temperature: float = 0.0,
        max_tokens: int = 384,
        retries: int = 3,
    ) -> str:
        key = self._cache_key(system_prompt, user_prompt, temperature, max_tokens)
        with self._lock:
            if key in self._cache:
                self.usage["cache_hits"] += 1
                return self._cache[key]

        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set.")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
        }

        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code == 400 and "thinking" in payload:
                    payload.pop("thinking", None)
                    payload["max_tokens"] = max(max_tokens, 1024)
                    resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                msg = data["choices"][0]["message"]
                text = (msg.get("content") or "").strip()
                if not text and msg.get("reasoning_content"):
                    payload.pop("thinking", None)
                    payload["max_tokens"] = max(max_tokens * 3, 1024)
                    resp2 = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                    resp2.raise_for_status()
                    data = resp2.json()
                    msg = data["choices"][0]["message"]
                    text = (msg.get("content") or "").strip()

                u = data.get("usage", {})
                with self._lock:
                    self.usage["requests"] += 1
                    self.usage["prompt_tokens"] += int(u.get("prompt_tokens", 0))
                    self.usage["completion_tokens"] += int(u.get("completion_tokens", 0))
                    if text:
                        self._cache[key] = text
                        self._save_cache()
                return text
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))

        raise RuntimeError(f"LLM API request failed after {retries} retries: {last_err}")

    def generate_discriminative_prototypes(
        self,
        dataset_name: str,
        class_names: List[str],
        domain_hint: str,
        num_aspects: int = 3,
    ) -> Dict[str, List[str]]:
        sibling_list = ", ".join(class_names)
        system_prompt = (
            "You generate concise, highly discriminative technical profiles for zero-shot text-attributed graph "
            "classification. NEVER use generic filler words such as 'paper', 'research', 'study', 'method', "
            "'network', 'product', 'book', 'article', 'category', 'belongs to', or 'this item'. "
            "Output ONLY dense, domain-specific vocabulary, canonical concepts, named techniques, and distinctive cues."
        )

        def _one(cname: str) -> Tuple[str, List[str]]:
            prompt = (
                f"Dataset domain: {domain_hint} (benchmark: {dataset_name}).\n"
                f"Target class: {cname}\n"
                f"All sibling classes to distinguish from: [{sibling_list}]\n\n"
                f'Produce a JSON object with exactly {num_aspects} short strings under key "aspects":\n'
                f"1. Core domain concepts, specialized terms, and technical nouns unique to '{cname}'.\n"
                f"2. Characteristic phrases, keywords, sub-topics, and typical entities seen in '{cname}' texts.\n"
                f"3. Contrastive cues that specifically separate '{cname}' from the closest sibling classes.\n"
                f"Keep each string 25-45 words, strictly dense with discriminative terms, zero generic boilerplate.\n"
                f'Return valid JSON only: {{"aspects": ["...", "...", "..."]}}'
            )
            raw = self.complete(prompt, system_prompt=system_prompt, temperature=0.0, max_tokens=420)
            aspects: List[str] = []
            try:
                start = raw.find("{")
                end = raw.rfind("}")
                if start != -1 and end != -1:
                    parsed = json.loads(raw[start : end + 1])
                    if isinstance(parsed.get("aspects"), list):
                        aspects = [str(a).strip() for a in parsed["aspects"] if str(a).strip()]
            except ValueError:
                pass
            if not aspects:
                lines = [ln.strip(" -*0123456789.") for ln in raw.splitlines() if len(ln.strip()) > 15]
                aspects = lines[:num_aspects] if lines else [cname]
            return cname, aspects[:num_aspects]

        out: Dict[str, List[str]] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for cname, aspects in pool.map(_one, class_names):
                out[cname] = aspects
        return out

    def generate_ego_graph_summaries(
        self,
        center_texts: List[str],
        neighbor_texts_list: List[List[str]],
        domain_hint: str = "academic citation network",
    ) -> List[str]:
        system_prompt = (
            f"You summarize ego-subgraphs in a {domain_hint}. Write a concise 2-sentence summary capturing "
            "the core topic of the central node and its surrounding neighbors."
        )

        def _one(args: Tuple[str, List[str]]) -> str:
            ctext, ntexts = args
            nb = "\n".join(f"- {t[:180]}" for t in ntexts[:4]) if ntexts else "- (isolated node)"
            prompt = f"Central node:\n{ctext[:320]}\n\nConnected neighbors:\n{nb}\n\nSummary:"
            return self.complete(prompt, system_prompt=system_prompt, temperature=0.2, max_tokens=160)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(_one, zip(center_texts, neighbor_texts_list)))

    def annotate_anchor_neighborhoods(
        self,
        dataset_name: str,
        node_texts: List[str],
        neighbor_texts_list: List[List[str]],
        class_names: List[str],
        class_descriptions: List[str],
        domain_hint: str,
    ) -> Tuple[List[int], List[float]]:
        cat_lines = []
        for i, (cname, cdesc) in enumerate(zip(class_names, class_descriptions)):
            cat_lines.append(f"{i}: {cname} - {cdesc[:140]}")
        cat_block = "\n".join(cat_lines)

        extra_guidance = ""
        if dataset_name == "instagram":
            extra_guidance = (
                "\nImportant domain note for Instagram: Normal Users (0) are INDIVIDUAL people "
                "(personal profiles, hobbyists, mothers, students, travelers, personal vloggers/photographers "
                "or individuals listing a personal email/city/job; they form the majority of users). "
                "Commercial Users (1) are OFFICIAL brands, businesses, media outlets, radio/news stations, "
                "magazines, retail shops, or organizations explicitly running commercial sales/shipping/publications."
            )
        elif dataset_name == "ele-photo":
            extra_guidance = (
                "\nImportant domain note for Amazon Photography reviews: focus on the actual product being "
                "reviewed (note that batteries, cables, filters, memory cards, straps, chargers, adapters, "
                "lens caps, remotes, and general add-ons belong to Accessories)."
            )

        system_prompt = (
            f"You are an expert zero-shot classifier for a {domain_hint}. "
            "Given a central node's text and its connected neighbors' texts, infer the single most likely "
            "category ID and your confidence in [0.5, 1.0]. Respond with valid JSON only: "
            '{"class_id": <int>, "confidence": <float>}.'
        )

        def _one(idx: int) -> Tuple[int, float]:
            txt = node_texts[idx][:420]
            nbs = neighbor_texts_list[idx]
            nb_block = "\n".join(f"- {t[:140]}" for t in nbs[:3]) if nbs else "- (no neighbors)"
            prompt = (
                f"Categories:\n{cat_block}{extra_guidance}\n\n"
                f"Target node text:\n{txt}\n\n"
                f"Connected neighbor texts:\n{nb_block}\n\n"
                f'Return JSON ONLY: {{"class_id": <0..{len(class_names)-1}>, "confidence": <0.5..1.0>}}'
            )
            raw = self.complete(prompt, system_prompt=system_prompt, temperature=0.0, max_tokens=48)
            cid, conf = 0, 0.6
            parsed = False
            try:
                s, e = raw.find("{"), raw.rfind("}")
                if s != -1 and e != -1:
                    obj = json.loads(raw[s : e + 1])
                    c_val = int(obj.get("class_id", 0))
                    if 0 <= c_val < len(class_names):
                        cid = c_val
                        conf = float(max(0.5, min(1.0, float(obj.get("confidence", 0.75)))))
                        parsed = True
            except (ValueError, TypeError):
                pass
            if not parsed:
                for tok in raw.replace(",", " ").replace(":", " ").replace("}", " ").split():
                    if tok.isdigit():
                        v = int(tok)
                        if 0 <= v < len(class_names):
                            cid = v
                            conf = 0.70
                            break
            return cid, conf

        with ThreadPoolExecutor(max_workers=max(self.max_workers, 6)) as pool:
            pairs = list(pool.map(_one, range(len(node_texts))))
        return [p[0] for p in pairs], [p[1] for p in pairs]
