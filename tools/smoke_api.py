import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
key = os.getenv("DEEPSEEK_API_KEY")
print("key loaded:", bool(key), (key[:7] + "...") if key else "EMPTY")

client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
resp = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "用一句话解释什么是 RAG"}],
    temperature=0.3,
)
print(resp.choices[0].message.content)
print("usage:", resp.usage)