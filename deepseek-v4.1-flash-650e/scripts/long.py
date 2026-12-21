import os
import json,time,urllib.request,urllib.error,sys,random,subprocess
from pathlib import Path
name=sys.argv[1]
target=int(sys.argv[2])
out=int(sys.argv[3])
assert target+out<=1048576
tok="http://"+os.environ["P_IP"]+":7100/tokenize"
api='http://127.0.0.1:1999/v1/chat/completions'
def send(url,data):
    body=json.dumps(data,ensure_ascii=False).encode()
    req=urllib.request.Request(url,data=body,headers={'Content-Type':'application/json','X-Request-Id':name+'-'+str(time.time_ns())})
    try:
        with urllib.request.urlopen(req,timeout=2400) as r:
            return r.status,json.load(r)
    except urllib.error.HTTPError as e:
        print('HTTP error',e.code,e.read(800).decode(errors='replace')[:500],flush=True)
        raise
def snap(tag):
    subprocess.run(['python3',str(Path(__file__).with_name('snap.py')),name+'.'+tag+'.json'],check=True)
rng=random.Random(218903+target)
words="beech oak maple cedar ash pine elm olive spruce willow birch poplar fir walnut acacia larch coral peach cherry plum fig pear apple grape lemon lime apricot".split()
data=['Record %06d: %s.\n'%(i,' '.join(rng.choices(words,k=14))) for i in range(target//14+128)]
key="MANGO-725193"
def payload(n,pad):
    text=('The following is a synthetic log. Exactly one entry contains a special label called ORBIT. Remember the value of ORBIT.\n'
          +''.join(data[:n//2])+'\nSPECIAL LABEL ORBIT = '+key+'\n\n'+''.join(data[n//2:n])
          +'End of records. Padding:'+' ok'*pad+'\n\n'
          +'请在第一行只输出上文中间 SPECIAL LABEL ORBIT 的完整值，保留大小写、数字和连字符。接着另起一行，用中文写一篇至少三千字的森林树种多样性科普文章。')
    return dict(model='dsv4_1',messages=[dict(role='user',content=text)],chat_template_kwargs=dict(thinking=False))
def count(n,pad):
    _,r=send(tok,dict(payload(n,pad),add_generation_prompt=True))
    size=r['count']
    print('tokenize',n,pad,size,'model_limit',r.get('max_model_len'),flush=True)
    return size
sample=min(6000,target//40)
seen=count(sample,0)
n=min(int(sample*target/seen),len(data)-1)
pad=0
for i in range(7):
    seen=count(n,pad)
    if seen==target:break
    if seen-target>pad or target-seen>300:
        n=max(1,min(len(data)-1,int(n*(target-100)/seen)))
        pad=0
    else:pad+=target-seen
assert seen==target,(seen,target)
body=payload(n,pad)
body.update(max_tokens=out,temperature=0,stream=False)
snap('pre')
start=time.time()
print('Submitting',name,'input',target,'max_tokens',out,'at',time.strftime('%T'),flush=True)
try:
    status,r=send(api,body)
    elapsed=time.time()-start
    text=r['choices'][0]['message'].get('content') or ''
    u=r['usage']
    result=dict(status=status,elapsed=round(elapsed,3),usage=u,finish=r['choices'][0]['finish_reason'],first_line=text.strip().split('\n')[0][:100],expected=key,found=key in text[:120],requested_input=target,requested_output=out)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    Path(name+'.result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    assert status==200 and u['prompt_tokens']==target and u['completion_tokens']==out and result['first_line']==key
finally:
    time.sleep(2)
    snap('post')
