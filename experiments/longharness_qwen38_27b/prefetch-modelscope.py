from concurrent.futures import ThreadPoolExecutor
import errno, fcntl, hashlib, json, os, pathlib, re, time
import urllib.parse as q
import urllib.request as u
root=pathlib.Path("/workspace/models/Qwen3.8-27B-37561816")
base='https://modelscope.cn/api/v1/models/Qwen/Qwen3.8-27B'
ms_rev='6e218df9c23850fe143662112737b1fcb62ee880'
hf_rev='37561816e66b5b9153b1b64c10968c18c1e6f4a0'
lock=(root/'.modelscope.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def open_direct(url, headers=None):
    return u.build_opener(u.ProxyHandler({})).open(u.Request(url,headers=headers or {}),timeout=60)
with open_direct(base+'/repo/files?'+q.urlencode(dict(Revision=ms_rev,Recursive='true'))) as src:
    files=json.load(src)['Data']['Files']
files=[f for f in files if f['Type']=='blob' and re.fullmatch(r'[a-zA-Z0-9_.-]+',f['Path']) and f['Path'].endswith(('.json','.safetensors','.jinja','.txt'))]
assert sum(f['Path'].endswith('.safetensors') for f in files)==18
assert sum(f['Size'] for f in files if f['Path'].endswith('.safetensors'))==55_563_006_776
def good(path,size,dig):
    if not path.exists() or path.stat().st_size!=size:return False
    with path.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()==dig
def pull(f):
    name,size,dig=f['Path'],f['Size'],f['Sha256']
    assert re.fullmatch(r'[0-9a-f]{64}',dig)
    final=root/name; tmp=root/(name+'.part')
    if good(final,size,dig):return
    url=base+'/repo?'+q.urlencode(dict(Revision=ms_rev,FilePath=name))
    for attempt in range(16):
        try:
            if tmp.exists() and tmp.stat().st_size>size:tmp.unlink()
            offset=tmp.stat().st_size if tmp.exists() else 0
            while offset<size:
                end=min(size-1,offset+128*2**20-1)
                with open_direct(url,{'Range':f'bytes={offset}-{end}'}) as src:
                    if src.status==206:
                        if src.headers.get('Content-Range')!=f'bytes {offset}-{end}/{size}':
                            raise RuntimeError('range response does not match')
                        limit=end+1
                    elif src.status==200 and offset==0 and size<=128*2**20:
                        limit=size
                    else: raise RuntimeError(f'Expected ranged response; got {src.status}')
                    with tmp.open('ab') as dst:
                        while offset<limit:
                            chunk=src.read(min(2**22,limit-offset))
                            if not chunk:raise OSError('short read')
                            dst.write(chunk);offset+=len(chunk)
            if not good(tmp,size,dig):tmp.unlink();raise RuntimeError('SHA-256 mismatch')
            os.replace(tmp,final)
            print('verified',name,size,flush=True)
            return
        except Exception as e:
            print('retry',name,attempt+1,type(e).__name__,str(e)[:120],flush=True)
            if attempt==15:raise
            time.sleep(min(90,3*(attempt+1)))
with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(pull,files))
(root/'SOURCE.json').write_text(json.dumps(dict(model='Qwen/Qwen3.8-27B',source='ModelScope',revision=ms_rev,matched_weight_revision_hf=hf_rev,weights=[dict(path=f['Path'],sha256=f['Sha256']) for f in files if f['Path'].endswith('.safetensors')]))+'\n')
(root/'.ready.tmp').write_text(hf_rev+'\n')
os.replace(root/'.ready.tmp',root/'READY')
print('READY 18/18',flush=True)
