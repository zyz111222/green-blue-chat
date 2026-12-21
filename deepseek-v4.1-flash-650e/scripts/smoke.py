#!/usr/bin/env python3
"""Non-streaming API and usage check. Not a throughput measurement."""
import json
import urllib.request

payload = dict(model="dsv4_1", messages=[dict(role="user", content="计算 6 乘以 7。只输出阿拉伯数字。")],
               chat_template_kwargs={'thinking':False}, max_tokens=512, temperature=0, stream=False)
request = urllib.request.Request("http://127.0.0.1:1999/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
with urllib.request.urlopen(request, timeout=180) as response:
    result = json.load(response)
    assert response.status == 200 and result["choices"] and result["usage"]["completion_tokens"] > 0
    text = result["choices"][0]["message"].get("content") or ""
    assert "42" in text and result["choices"][0]["finish_reason"]=="stop", (text[:100], result["usage"])
    print(text.strip()[:100])
    print("HTTP", response.status, result["model"], result["usage"], result["choices"][0]["finish_reason"])
