"""Write follow-up questions on Modal with the two Qwen3.5-9B askers: the base model and the Halo-trained one.

Both askers get exactly the same prompts (built by experiments.scheme.followup) and the same settings: greedy,
thinking off, Halo's qwen3.5-native chat template (the one the trained asker learned with). One H100 job per round
runs both askers in turn, each in its own process.

The trained asker is the step-142 checkpoint of the HackTrace question asker
(hannahb/qwen3.5-9b-hacktrace-question-asker), merged into a full model on the `halo-data` volume.

    uv run modal deploy experiments/scheme/asker_modal.py        # from the halo_question_asker env (has modal)
"""

import json
import subprocess
import sys
import time

import modal

BASE = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
ASKERS = {"base": BASE[0], "trained": "/data/step10/asker-142"}
TEMPLATE_URL = ("https://raw.githubusercontent.com/whitecircle/halo/6de58dbc80498e725bf88f9b565c6c0cd1b8cf8e/"
                "jinja-templates/qwen3/qwen3.5-native.jinja")
MAX_LEN = 16384
TIMEOUT = 20 * 60

app = modal.App("scheme-followup-asker")
hf_cache = modal.Volume.from_name("halo-hf-cache")
data = modal.Volume.from_name("halo-data")
image = (modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.33.0")
         .env({"VLLM_USE_FLASHINFER_SAMPLER": "0", "HF_HUB_OFFLINE": "1"}))

GENERATE = r'''
import json, sys, urllib.request
from vllm import LLM, SamplingParams
model, revision, req_path, out_path, template_url, max_len = sys.argv[1:7]
template = urllib.request.urlopen(template_url, timeout=60).read().decode()
reqs = [json.loads(l) for l in open(req_path)]
kw = {"revision": revision} if revision != "-" else {}
llm = LLM(model, max_model_len=int(max_len), gpu_memory_utilization=0.90, seed=0, enforce_eager=True,
          limit_mm_per_prompt={"image": 0, "video": 0}, gdn_prefill_backend="triton", **kw)
tok = llm.get_tokenizer()
fits, skipped = [], []
for r in reqs:
    n = len(tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True, chat_template=template,
                                    enable_thinking=False))
    (fits if n + 200 < int(max_len) else skipped).append((r, n))
outs = llm.chat([r["messages"] for r, _ in fits], SamplingParams(max_tokens=160, temperature=0.0), use_tqdm=False,
                chat_template=template, chat_template_kwargs={"enable_thinking": False})
with open(out_path, "w") as f:
    for (r, n), o in zip(fits, outs):
        f.write(json.dumps({"key": r["key"], "raw": o.outputs[0].text, "prompt_tokens": n}) + "\n")
    for r, n in skipped:
        f.write(json.dumps({"key": r["key"], "raw": None, "error": f"prompt too long ({n} tokens)"}) + "\n")
'''


@app.function(image=image, gpu="H100", timeout=TIMEOUT, volumes={"/root/.cache/huggingface": hf_cache, "/data": data})
def ask(requests: dict) -> dict:
    """requests: asker name -> list of {key, messages}. Returns asker name -> list of {key, raw, ...} and timing."""
    start = time.time()
    data.reload()
    out, timing = {}, {}
    for asker, reqs in requests.items():
        if not reqs:
            out[asker] = []
            continue
        t0 = time.time()
        with open("/tmp/req.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in reqs)
        model = ASKERS[asker]
        revision = BASE[1] if model == BASE[0] else "-"
        subprocess.run([sys.executable, "-c", GENERATE, model, revision, "/tmp/req.jsonl", "/tmp/out.jsonl",
                        TEMPLATE_URL, str(MAX_LEN)], check=True)
        out[asker] = [json.loads(l) for l in open("/tmp/out.jsonl")]
        timing[asker] = round(time.time() - t0)
    return {"results": out, "timing": timing, "seconds": round(time.time() - start)}
