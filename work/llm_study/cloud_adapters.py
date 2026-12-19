#!/usr/bin/env python3
"""Opt-in, bounded cloud smoke checks; this is not a cloud load experiment.

Without --execute this module makes no network calls and creates no reports.
Gemini execution requires --confirmed-free-tier for the selected project/model.
OpenRouter accepts only an explicit catalog model ID ending in :free, with a
zero spend cap. It disables provider/model fallbacks and sends zero maximum
prompt, completion and per-request prices. No free model is selected for you.
Direct DeepSeek execution requires a positive budget and explicit positive USD
prices per million tokens. Supply the highest applicable uncached input/output
prices: the adapter intentionally gives no cache discount in its cost estimate.
The preflight is a conservative estimate, not a provider-enforced spend limit.

Credentials: GEMINI_API_KEY (or GOOGLE_API_KEY), DEEPSEEK_API_KEY,
OPENROUTER_API_KEY. They may be loaded from an existing --env-file; they are
never accepted as CLI arguments.
Only the selected provider's official HTTPS host is supported. Redirects,
automatic retries, streaming, tools, and model discovery are disabled.

Task JSON: {"tasks": [{"id": "...", "forms": {
    "original": {"prompt": "..."}, "compact": {"prompt": "..."}},
    "gold": {"answer": "..."}}]}. Tasks are selected in file order, in pairs.
Integer IDs are also accepted. A form's userPrompt takes precedence over prompt
so local chat-template tokens are not sent to a different provider. JSON exact
scoring ignores object-key order and rejects duplicate keys/non-finite numbers.
Both strict matching and matching after one enclosing JSON fence are reported;
answers are never repaired.

Primary documentation checked 2026-12-07; prices/models are NOT hard-coded:
https://ai.google.dev/api/generate-content
https://ai.google.dev/gemini-api/docs/api-key
https://ai.google.dev/gemini-api/docs/pricing
https://api-docs.deepseek.com/api/create-chat-completion/
https://api-docs.deepseek.com/quick_start/pricing/
https://openrouter.ai/docs/guides/routing/model-variants/free
https://openrouter.ai/docs/guides/routing/provider-selection
https://openrouter.ai/docs/cookbook/administration/usage-accounting
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


SYSTEM_INSTRUCTION = (
    "Return only one JSON object answering the requested task. "
    "Do not use Markdown fences or add explanations outside the JSON object."
)
KEY_NAMES = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
}
OFFICIAL_HOSTS = {
    "gemini": "generativelanguage.googleapis.com",
    "deepseek": "api.deepseek.com",
    "openrouter": "openrouter.ai",
}
MAX_RESPONSE_BYTES = 2_000_000
SMOKE_REQUEST_LIMIT = 6
SMOKE_OUTPUT_LIMIT = 128
ONE_MILLION = Decimal(1_000_000)


class ConfigurationError(ValueError):
    """Messages must be fixed descriptions, never credentials or raw payloads."""


class QuietArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse's ordinary error can echo an unknown argument containing a key.
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid CLI configuration; use --help. No request was sent.\n")


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "Redirects are disabled", headers, fp)


def parse_decimal(value: str) -> Decimal:
    try:
        result = Decimal(value)
    except (InvalidOperation, ValueError):
        raise argparse.ArgumentTypeError("A finite decimal is required") from None
    if not result.is_finite() or result < 0:
        raise argparse.ArgumentTypeError("A nonnegative finite decimal is required")
    return result


def parser() -> argparse.ArgumentParser:
    p = QuietArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", choices=tuple(KEY_NAMES), default="gemini")
    p.add_argument("--model", help="Explicit provider model identifier; no latest-model default")
    p.add_argument("--base-url", help="Official provider host only; no query, userinfo, or redirects")
    p.add_argument("--tasks", type=Path, default=Path(__file__).with_name("tasks.json"))
    p.add_argument("--env-file", type=Path, help="Existing dotenv file; never copied into reports")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Opt in to generation, subject to all gates")
    mode.add_argument("--dry-run", action="store_true", help="Offline plan (also the default)")
    p.add_argument("--confirmed-free-tier", action="store_true",
                   help="Confirm selected Gemini project/model has free quota; no billing lookup is performed")
    p.add_argument("--max-cost-usd", type=parse_decimal, default=Decimal("0"))
    p.add_argument("--input-price-usd-per-million", type=parse_decimal,
                   help="DeepSeek: explicit highest applicable uncached input price")
    p.add_argument("--output-price-usd-per-million", type=parse_decimal,
                   help="DeepSeek: explicit highest applicable output price, including reasoning")
    p.add_argument("--max-requests", type=int, default=6, help="Even smoke cap: 2, 4, or 6")
    p.add_argument("--max-output-tokens", type=int, default=128, help="Smoke cap: 1 through 128")
    p.add_argument("--timeout-seconds", type=float, default=30.0)
    p.add_argument("--output", type=Path, help="New JSONL report; an existing file is never overwritten")
    p.add_argument("--deepseek-thinking", choices=("disabled", "enabled"), default="disabled")
    p.add_argument("--gemini-thinking-budget", type=int,
                   help="Optional explicit model-supported thinking budget; omitted by default")
    return p


def credentials(env_file: Path | None) -> dict[str, str]:
    """Read only recognized variables; dotenv is data, never executable code."""
    allowed = {name for names in KEY_NAMES.values() for name in names}
    values = {name: os.environ.get(name, "") for name in allowed}
    if env_file is not None:
        try:
            content = env_file.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            raise ConfigurationError("The environment file could not be read") from None
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            name, separator, value = line.partition("=")
            name = name.strip()
            if not separator or name not in allowed or values.get(name):
                continue
            value = value.strip()
            if value.startswith(("'", '"')):
                if len(value) < 2 or value[-1] != value[0]:
                    raise ConfigurationError("A recognized environment-file value has invalid quoting")
                value = value[1:-1]
            values[name] = value
    for value in values.values():
        if value and (len(value) > 4096 or any(ch.isspace() or ord(ch) < 32 for ch in value)):
            raise ConfigurationError("A credential has an invalid format")
    return values


def redact(value: Any, secrets: tuple[str, ...]) -> Any:
    """Sanitize every serialized string, including provider-generated content."""
    if isinstance(value, str):
        for secret in sorted(set(secrets), key=len, reverse=True):
            if secret:
                value = value.replace(secret, "[REDACTED]")
        # Defense in depth for common key-like strings not loaded by this process.
        value = re.sub(r"\bAIza[0-9A-Za-z_-]{20,}\b", "[REDACTED]", value)
        value = re.sub(r"\bsk-[0-9A-Za-z_-]{12,}\b", "[REDACTED]", value)
        return value
    if isinstance(value, dict):
        return {redact(str(k), secrets): redact(v, secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v, secrets) for v in value]
    if isinstance(value, Decimal):
        return str(value)
    return value


def emit(value: dict[str, Any], secrets: tuple[str, ...]) -> None:
    print(json.dumps(redact(value, secrets), ensure_ascii=False, allow_nan=False))


def endpoint(provider: str, base_url: str | None, model: str | None) -> str:
    if provider == "openrouter":
        if not model or len(model) > 240 or not re.fullmatch(
                r"[A-Za-z0-9~][A-Za-z0-9_.~-]*/[A-Za-z0-9][A-Za-z0-9_.-]*:free", model):
            raise ConfigurationError("OpenRouter requires an explicit vendor/model:free catalog identifier")
    elif not model or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", model):
        raise ConfigurationError("An explicit simple model identifier is required")
    base_url = base_url or f"https://{OFFICIAL_HOSTS[provider]}"
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
    except ValueError:
        raise ConfigurationError("Invalid provider base URL") from None
    if (parsed.scheme != "https" or parsed.hostname != OFFICIAL_HOSTS[provider]
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or port not in (None, 443)):
        raise ConfigurationError("Only the selected official HTTPS provider host is allowed")
    path = parsed.path.rstrip("/")
    if provider == "gemini":
        if path not in ("", "/v1beta", "/v1"):
            raise ConfigurationError("Unsupported Gemini base path")
        return f"https://{OFFICIAL_HOSTS[provider]}{path or '/v1beta'}/models/{model}:generateContent"
    if provider == "openrouter":
        if path not in ("", "/api/v1"):
            raise ConfigurationError("Unsupported OpenRouter base path")
        return "https://openrouter.ai/api/v1/chat/completions"
    if path not in ("", "/v1"):
        raise ConfigurationError("Unsupported DeepSeek base path")
    return f"https://{OFFICIAL_HOSTS[provider]}{path}/chat/completions"


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def strict_json(text: str) -> Any:
    def reject_constant(_value: str) -> None:
        raise ValueError("Nonfinite JSON number")
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)


def load_tasks(path: Path, max_requests: int) -> list[dict[str, Any]]:
    try:
        document = strict_json(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError):
        raise ConfigurationError("The task file must contain readable strict JSON") from None
    tasks = document.get("tasks") if isinstance(document, dict) else None
    if not isinstance(tasks, list) or not tasks:
        raise ConfigurationError("The task file needs a nonempty top-level tasks list")
    selected = []
    seen = set()
    for task in tasks[:max_requests // 2]:
        if not isinstance(task, dict) or not isinstance(task.get("gold"), dict):
            raise ConfigurationError("Each selected task needs a gold JSON object")
        task_id = task.get("id")
        if type(task_id) not in (str, int) or (isinstance(task_id, str) and not task_id.strip()):
            raise ConfigurationError("Selected task IDs must be nonempty strings or integers")
        identity = (type(task_id).__name__, str(task_id))
        if identity in seen:
            raise ConfigurationError("Selected task IDs must be unique")
        seen.add(identity)
        forms = task.get("forms")
        if not isinstance(forms, dict):
            raise ConfigurationError("Each selected task needs original and compact forms")
        for form in ("original", "compact"):
            item = forms.get(form)
            prompt_source = "userPrompt" if isinstance(item, dict) and "userPrompt" in item else "prompt"
            prompt = item.get(prompt_source) if isinstance(item, dict) else None
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 100_000:
                raise ConfigurationError("Each selected form needs a nonempty bounded prompt")
            selected.append({"task_id": task_id, "form": form, "prompt": prompt,
                             "prompt_source": prompt_source, "gold": task["gold"]})
    return selected


def estimated_input_tokens(prompt: str) -> int:
    # Byte-length protection covers non-ASCII text for which chars*2 is too small.
    text = SYSTEM_INSTRUCTION + "\n" + prompt
    return max(2 * len(text), len(text.encode("utf-8"))) + 128


def estimated_cost(input_tokens: int, output_tokens: int, args: argparse.Namespace) -> Decimal:
    if args.provider in ("gemini", "openrouter"):
        # Gemini: user-confirmed free tier. OpenRouter: :free + zero price filters.
        return Decimal(0)
    return (Decimal(input_tokens) * args.input_price_usd_per_million
            + Decimal(output_tokens) * args.output_price_usd_per_million) / ONE_MILLION


def configuration(args: argparse.Namespace) -> list[str]:
    issues = []
    if args.max_requests not in (2, 4, SMOKE_REQUEST_LIMIT):
        issues.append("--max-requests must be 2, 4, or 6 for paired smoke calls")
    if not 1 <= args.max_output_tokens <= SMOKE_OUTPUT_LIMIT:
        issues.append("--max-output-tokens must be between 1 and 128")
    if not math.isfinite(args.timeout_seconds) or not 0 < args.timeout_seconds <= 120:
        issues.append("--timeout-seconds must be finite, positive, and at most 120")
    if args.gemini_thinking_budget is not None and not 0 <= args.gemini_thinking_budget <= 128:
        issues.append("--gemini-thinking-budget must be between 0 and 128")
    if args.provider == "deepseek":
        if args.max_cost_usd <= 0:
            issues.append("DeepSeek requires --max-cost-usd greater than zero")
        for name in ("input_price_usd_per_million", "output_price_usd_per_million"):
            value = getattr(args, name)
            if value is None or value <= 0:
                issues.append("DeepSeek requires explicit positive input and output prices per million tokens")
                break
    elif args.provider == "gemini" and not args.confirmed_free_tier:
        issues.append("Gemini requires --confirmed-free-tier for the selected project and model")
    elif args.provider == "openrouter" and args.max_cost_usd != 0:
        issues.append("OpenRouter is free-only here; --max-cost-usd must remain zero")
    return issues


def payload(provider: str, model: str, prompt: str, args: argparse.Namespace) -> dict[str, Any]:
    if provider == "gemini":
        generation = {"temperature": 0, "maxOutputTokens": args.max_output_tokens,
                      "candidateCount": 1, "responseMimeType": "application/json"}
        if args.gemini_thinking_budget is not None:
            generation["thinkingConfig"] = {"thinkingBudget": args.gemini_thinking_budget}
        return {"systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": generation}
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEM_INSTRUCTION},
                                         {"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": args.max_output_tokens, "stream": False,
            "response_format": {"type": "json_object"}}
    if provider == "openrouter":
        # No `models`, `route`, plugins, tools or fallback array. With no order,
        # allow_fallbacks=false keeps only the top-ranked eligible endpoint.
        body["provider"] = {"allow_fallbacks": False, "require_parameters": True,
                            "max_price": {"prompt": 0, "completion": 0, "request": 0}}
    else:
        body["thinking"] = {"type": args.deepseek_thinking}
    return body


def numeric_fields(value: Any, names: tuple[str, ...]) -> dict[str, int | None]:
    source = value if isinstance(value, dict) else {}
    return {name: source.get(name) if type(source.get(name)) is int and source[name] >= 0 else None
            for name in names}


def reported_cost(value: Any) -> Decimal | None:
    """A missing/nonfinite account charge is unknown, never assumed to be zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def extract_response(provider: str, response: dict[str, Any]) -> dict[str, Any]:
    """Retain usage and output, never complete raw responses or HTTP headers."""
    if provider == "gemini":
        usage = numeric_fields(response.get("usageMetadata"), (
            "promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount",
            "cachedContentTokenCount", "toolUsePromptTokenCount"))
        candidates = response.get("candidates") or []
        candidate = candidates[0] if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict) else {}
        content = candidate.get("content") or {}
        parts = (content.get("parts") or []) if isinstance(content, dict) else []
        output = "".join(part.get("text", "") for part in parts
                         if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str))
        return {"response_id": response.get("responseId"), "returned_model": response.get("modelVersion"),
                "finish_reason": candidate.get("finishReason"), "output_text": output,
                "usage_native": usage, "usage": {"input_tokens": usage["promptTokenCount"],
                    "visible_output_tokens": usage["candidatesTokenCount"],
                    "reasoning_tokens": usage["thoughtsTokenCount"],
                    "total_tokens": usage["totalTokenCount"],
                    "cached_input_tokens": usage["cachedContentTokenCount"]}}
    usage_source = response.get("usage") or {}
    usage = numeric_fields(usage_source, ("prompt_tokens", "completion_tokens", "total_tokens",
                                         "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"))
    if not isinstance(usage_source, dict):
        usage_source = {}
    prompt_details = numeric_fields(usage_source.get("prompt_tokens_details"), ("cached_tokens", "cache_write_tokens"))
    completion_details = numeric_fields(usage_source.get("completion_tokens_details"), ("reasoning_tokens", "safety_tokens"))
    usage["prompt_tokens_details"] = prompt_details
    usage["completion_tokens_details"] = completion_details
    choices = response.get("choices") or []
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    output = message.get("content") if isinstance(message, dict) else ""
    result = {"response_id": response.get("id"), "returned_model": response.get("model"),
            "finish_reason": choice.get("finish_reason"), "output_text": output if isinstance(output, str) else "",
            "usage_native": usage, "usage": {"input_tokens": usage["prompt_tokens"],
                "output_tokens_including_reasoning": usage["completion_tokens"],
                "reasoning_tokens": completion_details["reasoning_tokens"],
                "total_tokens": usage["total_tokens"],
                "cached_input_tokens": usage["prompt_cache_hit_tokens"]
                if usage["prompt_cache_hit_tokens"] is not None else prompt_details["cached_tokens"]}}
    if provider == "openrouter":
        charge = reported_cost(usage_source.get("cost"))
        # `cost` is the account charge, not upstream_inference_cost/BYOK cost.
        result["reported_account_cost"] = str(charge) if charge is not None else None
        result["account_cost_units"] = "OpenRouter credits"
        result["usage_native"]["cost"] = result["reported_account_cost"]
    return result


def quality(output: str, gold: dict[str, Any]) -> dict[str, bool]:
    def score(text: str) -> tuple[bool, bool]:
        try:
            parsed = strict_json(text)
            if not isinstance(parsed, dict):
                return False, False
            canonical = lambda x: json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            return True, canonical(parsed) == canonical(gold)
        except (ValueError, TypeError, RecursionError):
            return False, False
    valid, exact = score(output)
    fence = re.fullmatch(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", output.strip(), re.IGNORECASE)
    _, fence_exact = score(fence.group(1)) if fence else (valid, exact)
    return {"valid_json_object": valid, "json_exact_match": exact,
            "json_exact_match_allow_fence": fence_exact, "had_enclosing_code_fence": fence is not None}


def one_request(url: str, provider: str, key: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Exactly one HTTP attempt; errors intentionally omit provider body text."""
    headers = {"Content-Type": "application/json", "Accept": "application/json",
               "User-Agent": "llm-study-cloud-smoke/1"}
    headers["x-goog-api-key" if provider == "gemini" else "Authorization"] = key if provider == "gemini" else "Bearer " + key
    request = Request(url, data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                      headers=headers, method="POST")
    # Do not inherit ambient proxies; credentials go only to the allowlisted TLS host.
    opener = build_opener(ProxyHandler({}), NoRedirects())
    started = time.perf_counter()
    result: dict[str, Any] = {"http_status": None, "error": None,
                              "response_id": None, "returned_model": None,
                              "finish_reason": None, "output_text": "",
                              "usage_native": None, "usage": None}
    try:
        with opener.open(request, timeout=timeout) as reply:
            result["http_status"] = reply.status
            raw = reply.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            result["error"] = {"category": "response_too_large", "message": "Response omitted; smoke size cap exceeded"}
        else:
            response = strict_json(raw.decode("utf-8"))
            if not isinstance(response, dict) or response.get("error"):
                result["error"] = {"category": "provider_response_error", "message": "Provider error body omitted"}
            else:
                result.update(extract_response(provider, response))
    except HTTPError as exc:
        result["http_status"] = exc.code
        result["error"] = {"category": "rate_limit" if exc.code == 429 else "http_error",
                           "message": "Provider rejected request; response body and headers omitted"}
        try:
            error_body = json.loads(exc.read(16000))
            detail = error_body.get('error', {})
            if isinstance(detail, dict):
                result['error']['provider_status'] = redact(str(detail.get('status', ''))[:100], (key,))
                result['error']['provider_message'] = redact(str(detail.get('message', ''))[:1200], (key,))
        except (ValueError, OSError):
            pass
        exc.close()
    except (TimeoutError, socket.timeout):
        result["error"] = {"category": "timeout", "message": "Transport timed out; remote outcome and usage may be unknown"}
    except URLError:
        result["error"] = {"category": "transport_error", "message": "Transport failed; remote outcome and usage may be unknown"}
    except (ValueError, UnicodeError, TypeError, KeyError, RecursionError):
        result["error"] = {"category": "invalid_response", "message": "Response could not be interpreted; raw body omitted"}
    except Exception:
        # Suppress exception repr/traceback: libraries may include request objects.
        result["error"] = {"category": "request_error", "message": "Request failed; diagnostic details omitted"}
    result["latency_ms"] = (time.perf_counter() - started) * 1000
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    secret_values = tuple(os.environ[name] for names in KEY_NAMES.values() for name in names
                          if os.environ.get(name))
    credential_values: dict[str, str] = {}
    issues = configuration(args)
    try:
        credential_values = credentials(args.env_file)
        secret_values = tuple(value for value in credential_values.values() if value)
    except ConfigurationError as exc:
        issues.append(str(exc))
    key = next((credential_values.get(name) for name in KEY_NAMES[args.provider] if credential_values.get(name)), None)
    missing_keys = [] if key else list(KEY_NAMES[args.provider])
    try:
        url = endpoint(args.provider, args.base_url, args.model)
    except ConfigurationError as exc:
        issues.append(str(exc))
        url = None
    requests: list[dict[str, Any]] = []
    if args.max_requests in (2, 4, 6):
        try:
            requests = load_tasks(args.tasks, args.max_requests)
        except ConfigurationError as exc:
            issues.append(str(exc))
    estimates: list[Decimal] = []
    if requests and (args.provider in ("gemini", "openrouter") or (
            args.input_price_usd_per_million is not None and args.input_price_usd_per_million > 0
            and args.output_price_usd_per_million is not None and args.output_price_usd_per_million > 0)):
        estimates = [estimated_cost(estimated_input_tokens(item["prompt"]), args.max_output_tokens, args)
                     for item in requests]
    preflight = sum(estimates, Decimal(0))
    if args.provider == "deepseek" and estimates and preflight > args.max_cost_usd:
        issues.append("The conservative estimate for all selected requests exceeds --max-cost-usd")
    config: dict[str, Any] = {
        "mode": "execute" if args.execute else "dry_run", "endpoint": url,
        "tasks_file": str(args.tasks), "selected_request_count": len(requests),
        "max_requests": args.max_requests, "max_output_tokens": args.max_output_tokens,
        "timeout_seconds": args.timeout_seconds if math.isfinite(args.timeout_seconds) else None,
        "stream": False, "automatic_retries": 0, "confirmed_free_tier": args.confirmed_free_tier,
        "free_only": args.provider == "openrouter",
        "provider_price_caps": {"prompt": 0, "completion": 0, "request": 0}
        if args.provider == "openrouter" else None,
        "provider_fallbacks": False if args.provider == "openrouter" else None,
        "model_fallbacks": False,
        "max_cost_usd": args.max_cost_usd, "estimated_preflight_cost_usd": preflight if estimates else None,
        "input_price_usd_per_million": args.input_price_usd_per_million,
        "output_price_usd_per_million": args.output_price_usd_per_million,
        "deepseek_thinking": args.deepseek_thinking if args.provider == "deepseek" else None,
        "gemini_thinking_budget": args.gemini_thinking_budget if args.provider == "gemini" else None,
        "execution_requirements_not_met": issues,
        "credentials_available": bool(key), "generation_calls_made": 0,
    }
    plan = {"provider": args.provider, "model": args.model, "config": config, "missing_key_names": missing_keys}
    if not args.execute:
        emit(plan, secret_values)
        return 0
    if issues or not key or not requests or url is None:
        config["execution_refused"] = True
        emit(plan, secret_values)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or Path(__file__).parent / "cloud_reports" / f"smoke_{args.provider}_{stamp}.jsonl"
    if any(secret in str(output) for secret in secret_values):
        config["execution_requirements_not_met"].append("Report path contains a credential and is refused")
        config["execution_refused"] = True
        emit(plan, secret_values)
        return 2
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        report = output.open("x", encoding="utf-8", newline="\n")
    except OSError:
        config["execution_requirements_not_met"].append("A new report file could not be created")
        config["execution_refused"] = True
        emit(plan, secret_values)
        return 2
    charged_estimate = Decimal(0)
    stopped = None
    with report:
        for index, (item, upper_cost) in enumerate(zip(requests, estimates), start=1):
            # Keep uncertain/failed-attempt reservations charged; never retry errors.
            if args.provider == "deepseek" and charged_estimate + upper_cost > args.max_cost_usd:
                stopped = "cost_guard"
                break
            charged_estimate += upper_cost
            started_utc = datetime.now(timezone.utc).isoformat()
            result = one_request(url, args.provider, key,
                                 payload(args.provider, args.model, item["prompt"], args), args.timeout_seconds)
            config["generation_calls_made"] += 1
            record = {"record_type": "cloud_smoke_attempt", "provider": args.provider,
                      "requested_model": args.model, "task_id": item["task_id"], "form": item["form"],
                      "prompt_source": item["prompt_source"],
                      "request_number": index, "attempt_number": 1,
                      "started_utc": started_utc,
                      "prompt_sha256": hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest(),
                      "system_instruction_sha256": hashlib.sha256(SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest(),
                      "max_output_tokens": args.max_output_tokens,
                      "estimated_input_tokens": estimated_input_tokens(item["prompt"]),
                      "estimated_reserved_cost_usd": str(upper_cost),
                      "cost_is_provider_verified": False,
                      "free_only": args.provider == "openrouter",
                      "confirmed_free_tier": args.provider == "gemini" and args.confirmed_free_tier,
                      **result}
            record["quality"] = quality(result.get("output_text", ""), item["gold"])
            if args.provider == "deepseek" and result.get("usage"):
                usage = result["usage"]
                actual_input = usage.get("input_tokens")
                actual_output = usage.get("output_tokens_including_reasoning")
                if type(actual_input) is int and type(actual_output) is int:
                    observed_estimate = estimated_cost(actual_input, actual_output, args)
                    record["reported_usage_cost_estimate_usd"] = str(observed_estimate)
                    if observed_estimate > upper_cost:
                        charged_estimate += observed_estimate - upper_cost
                        stopped = "usage_exceeded_preflight_estimate"
            if args.provider == "openrouter" and not result["error"]:
                account_charge = reported_cost(result.get("reported_account_cost"))
                if account_charge is None:
                    stopped = "openrouter_free_charge_not_reported"
                elif account_charge != 0:
                    stopped = "openrouter_unexpected_nonzero_charge"
            report.write(json.dumps(redact(record, secret_values), ensure_ascii=False, allow_nan=False) + "\n")
            report.flush()
            if result["error"]:
                stopped = result["error"]["category"]
            if stopped:
                break
    config["report_file"] = str(output)
    config["estimated_cost_held_usd"] = charged_estimate
    config["stopped_reason"] = stopped
    config["scope"] = "paired cloud smoke only; not a full cloud experiment"
    emit(plan, secret_values)
    return 1 if stopped else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped by user; no automatic retry will occur.", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception:
        print("Cloud adapter stopped; diagnostic details omitted to protect credentials.", file=sys.stderr)
        raise SystemExit(1) from None
