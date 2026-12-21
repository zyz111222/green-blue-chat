from run_case import BASE, P_PODS, D_PODS, warmup_pods
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import sys,json,urllib.request
long=sys.argv[1]=='warm128'
n=768 if long else 960
prefix=''
if long:
    prefix=json.loads((BASE/'b6_datasets/p128k_warm.json').read_text())['question']
    warmup_pods(P_PODS,prefix,rounds=2)
    warmup_pods(D_PODS,prefix,rounds=2)
with (BASE/'all.jsonl').open() as f:
    rows=[json.loads(l)['question'] for l in islice(f,5300,5300+n)]
def send(i):
    q=(prefix+'\n[EPLB-preheat-%d] '%i+rows[i][:52000]) if long else rows[i]
    body=json.dumps(dict(model="dsv4_1",messages=[dict(role="user",content=q)],max_tokens=1,temperature=0,stream=False),ensure_ascii=False).encode()
    req=urllib.request.Request('http://'+P_PODS[i%8]+'/v1/chat/completions',data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=240) as r:
        u=json.load(r)['usage']
        assert u['completion_tokens']==1
        return u['prompt_tokens']
with ThreadPoolExecutor(48) as ex:
    ls=list(ex.map(send,range(n)))
print("EPLB preheat complete",len(ls),min(ls),sum(ls)/len(ls),max(ls))
