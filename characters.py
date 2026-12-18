"""Local character recommendations. Only read the selected adapter's header."""
import json
import re
import tempfile
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request


EXTRA_LIMIT = 10


def strength(value):
    if isinstance(value, list):
        if len(value) not in (1, 2):
            return ""
        value = "-".join(map(str, value))
    number = r"([+-]?\d*\.?\d+)"
    match = re.fullmatch(number + r"(?:\s*[-–]\s*" + number + r")?",
                         str(value).strip().replace(",", "."))
    if not match:
        return ""
    low, high = match.groups()
    if not -EXTRA_LIMIT <= float(low) <= float(high or low) <= EXTRA_LIMIT:
        return ""
    return "-".join(part for part in (low, high) if part)


def read_profile(path):
    from safetensors import safe_open
    result = {}
    def merge(data, source):
        if not isinstance(data, dict):
            return
        for field, keys in (("trigger", ("trigger_word", "trigger", "trigger_words", "activation_text", "ss_trigger_word", "modelspec.trigger_phrase", "trainedWords")),
                            ("strength", ("recommended_strength", "strength", "preferredWeight", "lora_strength", "modelspec.weight"))):
            for key in keys:
                value = data.get(key)
                if field == "strength":
                    value = strength(value)
                elif isinstance(value, list):
                    value = ", ".join(x for x in value if isinstance(x, str))
                if isinstance(value, str) and 0 < len(value.strip()) <= 256:
                    result[field] = value.strip()
                    result[field+"_source"] = source
                    break
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            merge(meta, "Safetensors")
            try:
                low, high = float(meta["slider_public_min"]), float(meta["slider_public_max"])
                if -1000 <= low < high <= 1000:
                    result["slider_range"] = [low, high]
            except (KeyError,TypeError,ValueError):
                pass
    except Exception:
        result["warning"] = "Could not read adapter header."
    for suffix, source in ((".json", "JSON"), (".safetensors.json", "JSON"), (".regions.json", "Saved")):
        file = path.with_suffix(suffix)
        if file.is_symlink() or not file.is_file():
            continue
        try:
            if file.stat().st_size > 4194304:
                raise ValueError
            merge(json.loads(file.read_text(encoding="utf-8-sig")), source)
        except (OSError, ValueError):
            result["warning"] = "Unable to read "+suffix
    return result


def character_app(folder):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def resolve(name):
        root = folder()
        if not name or ":" in name or "\\" in name or ".." in Path(name).parts or Path(name).anchor:
            raise HTTPException(400, "Invalid LoRA name.")
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".safetensors" or not path.is_file():
            raise HTTPException(404, "Missing LoRA. Refresh the list.")
        return path

    @app.get("/list")
    def files():
        root = folder()
        return sorted((p.relative_to(root).as_posix() for p in root.rglob("*.safetensors")
                       if p.is_file() and p.resolve().is_relative_to(root)), key=str.casefold)

    @app.get("/profile")
    def profile(name: str):
        return read_profile(resolve(name))

    @app.post("/profile")
    def save(name: str, data: dict, request: Request):
        if request.headers.get("x-krea-regions") != "save" or request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
            raise HTTPException(403, "Save from the regional editor.")
        path = resolve(name)
        word = data.get("trigger", "")
        raw = data.get("strength", "")
        if not isinstance(word, str) or len(word) > 256 or (raw != "" and not strength(raw)):
            raise HTTPException(400, "Use a trigger up to 256 characters and a strength or range within -10 to 10.")
        target = path.with_suffix(".regions.json")
        if target.is_symlink():
            raise HTTPException(400, "Cannot save to a link.")
        try:
            if target.exists() and json.loads(target.read_text(encoding="utf8")).get("format") != "krea-regions-1":
                raise ValueError
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as tmp:
                temp = Path(tmp.name)
                json.dump(dict(format="krea-regions-1", trigger_word=word.strip(), recommended_strength=strength(raw)), tmp, indent=2)
            temp.replace(target)
        except (OSError, ValueError, AttributeError):
            raise HTTPException(409, "Cannot write profile. Check permissions or existing .regions.json.")
        finally:
            if "temp" in locals():
                temp.unlink(missing_ok=True)
        return read_profile(path)
    return app
