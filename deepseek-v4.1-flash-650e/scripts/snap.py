import os
import urllib.request,concurrent.futures,json,sys,time
def read(i):
    host=os.environ["P_IP" if i<8 else "D_IP"]+":"+str(7100+i%8)
    with urllib.request.urlopen('http://'+host+'/metrics',timeout=10) as r:
        data={}
        for l in r.read().decode().splitlines():
            if not l.startswith('vllm:') or '{' not in l:continue
            k=l.split('{')[0][5:]
            if k.endswith(('_bucket','_created')):continue
            data[k]=data.get(k,0)+float(l.rsplit(' ',1)[-1])
        assert 'num_requests_running' in data
        return data
with concurrent.futures.ThreadPoolExecutor(16) as ex:
    samples=list(ex.map(read,range(16)))
json.dump(dict(ts=time.time(),p=samples[:8],d=samples[8:]),open(sys.argv[1],'w'))
