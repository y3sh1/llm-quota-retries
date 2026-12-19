"""Download pinned official runtime/model artifacts into this study's workspace."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from zipfile import ZipFile

root = Path(__file__).resolve().parent / 'llm_study'
downloads, runtime, models = (root / name for name in ('downloads', 'runtime', 'models'))
for directory in (downloads, runtime, models):
    directory.mkdir(parents=True, exist_ok=True)
assets = [
    dict(name='llama-b13035-bin-win-cuda-12.4-x64.zip', size=376335858,
         sha256='d6c33981d53d999709e959c1233315972f2834905d9b8052cd5e7f91df42dc19',
         url='https://github.com/ggml-org/llama.cpp/releases/download/b13035/llama-b13035-bin-win-cuda-12.4-x64.zip'),
    dict(name='cudart-llama-bin-win-cuda-12.4-x64.zip', size=391443627,
         sha256='8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6',
         url='https://github.com/ggml-org/llama.cpp/releases/download/b13035/cudart-llama-bin-win-cuda-12.4-x64.zip'),
    dict(name='qwen2.5-3b-instruct-q4_k_m.gguf', size=2104932768,
         sha256='626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d',
         url='https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf'),
]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def download(asset):
    destination = (models if asset['name'].endswith('.gguf') else downloads) / asset['name']
    if destination.exists() and destination.stat().st_size == asset['size'] and digest(destination) == asset['sha256']:
        print('Verified cached ' + asset['name'], flush=True)
        return dict(asset, localPath=str(destination.resolve()))
    request = Request(asset['url'], headers={'User-Agent': 'LLM-retry-research/1.0'})
    partial = destination.with_suffix(destination.suffix + '.partial')
    received, next_report = 0, .2
    with urlopen(request, timeout=90) as response, partial.open('wb') as stream:
        while True:
            chunk = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            stream.write(chunk)
            received += len(chunk)
            if received / asset['size'] >= next_report:
                print(f"{asset['name']}: {100 * received / asset['size']:.0f}%", flush=True)
                next_report += .2
    if received != asset['size'] or digest(partial) != asset['sha256']:
        raise ValueError('Artifact size/hash differs: ' + asset['name'])
    partial.replace(destination)
    print('Verified ' + asset['name'], flush=True)
    return dict(asset, localPath=str(destination.resolve()))


with ThreadPoolExecutor(max_workers=3) as executor:
    verified = list(executor.map(download, assets))
runtime_was_installed = (runtime / 'llama-server.exe').exists()
for asset in verified:
    if not asset['name'].endswith('.zip'):
        continue
    if runtime_was_installed:
        # The pinned b13035 runtime was already installed and is in use by the pilot.
        # A model-only update must not overwrite loaded executable/DLL files.
        continue
    with ZipFile(asset['localPath']) as archive:
        for member in archive.namelist():
            if not (runtime / member).resolve().is_relative_to(runtime.resolve()):
                raise ValueError('Unsafe archive member')
        archive.extractall(runtime)
manifest = dict(runtimeRelease='b13035', modelRevision='7dabda4d13d513e3e842b20f0d435c732f172cbe',
                model='Qwen/Qwen2.5-3B-Instruct-GGUF', quantization='Q4_K_M', artifacts=verified)
(root / 'setup_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print('Runtime/model setup complete', flush=True)
