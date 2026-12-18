"""OpenAI client wrapper: embeddings + chat. Key comes from the environment only."""
from openai import OpenAI

import config
import httpx

_client = None

def reset_client():
    global _client
    _client = None

def client():
    global _client
    if _client is None:
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file.")
        # set the verify=False to avoid SSL verification issues for Development purpose
        _client = OpenAI(api_key=config.OPENAI_API_KEY, http_client=httpx.Client(verify=False))
    return _client


def embed(texts, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        r = client().embeddings.create(model=config.EMBED_MODEL, input=texts[i:i + batch])
        out += [d.embedding for d in r.data]
    return out



def chat(messages, temperature=0):
    r = client().chat.completions.create(
        model=config.LLM_MODEL, messages=messages, temperature=temperature
    )
    return r.choices[0].message.content.strip()
