"""Read WDDM engine counters. A benchmark with another active GPU job is invalid."""
import os, ctypes as ct, re, threading, time
from devices import query
from ctypes import wintypes as w

class Value(ct.Structure):
    _fields_=[('status',w.DWORD),('value',ct.c_double)]
class Item(ct.Structure):
    _fields_=[('name',w.LPWSTR),('value',Value)]
class Monitor:
    def __init__(self,luid=None):
        self.luid=luid
        self.p=ct.WinDLL('pdh')
        self.q=w.HANDLE()
        self.c=w.HANDLE()
        self.busy=set()
        self.excluded=set()
        self.stop=threading.Event()
        if self.p.PdhOpenQueryW(None,0,ct.byref(self.q)):
            raise RuntimeError('GPU counters unavailable')
        if self.p.PdhAddEnglishCounterW(self.q,r'\GPU Engine(*)\Utilization Percentage',0,ct.byref(self.c)):
            self.p.PdhCloseQuery(self.q)
            raise RuntimeError('GPU counters unavailable')
        self.p.PdhCollectQueryData(self.q)
    def sample(self):
        self.p.PdhCollectQueryData(self.q)
        size=w.DWORD()
        count=w.DWORD()
        get=self.p.PdhGetFormattedCounterArrayW
        get(self.c,0x200,ct.byref(size),ct.byref(count),None)
        if not size.value:raise RuntimeError('GPU counters empty')
        buf=ct.create_string_buffer(size.value+65536)
        size.value=len(buf)
        if get(self.c,0x200,ct.byref(size),ct.byref(count),buf):raise RuntimeError('GPU counters failed')
        items=ct.cast(buf,ct.POINTER(Item))
        seen={}
        for j in range(count.value):
            it=items[j]
            if it.value.status>1 or it.value.value<=0:continue
            if self.luid and 'luid_' in it.name.lower() and self.luid not in it.name.lower():continue
            m=re.match(r'pid_(\d+).*engtype_(.*)',it.name)
            if m and int(m[1])!=os.getpid() and int(m[1]) not in self.excluded:
                key=(int(m[1]),m[2])
                seen[key]=max(seen.get(key,0),it.value.value)
        return seen
    def collect(self):
        for (pid,kind),v in self.sample().items():
            if (('compute' in kind.lower() or 'cuda' in kind.lower()) and v>0.1) or (kind=='3D' and v>15):
                self.busy.add(pid)
    def start(self):
        def loop():
            while not self.stop.wait(1):
                try:
                    self.collect()
                except Exception:self.busy.add(-1)
        self.thread=threading.Thread(target=loop,daemon=True)
        self.thread.start()
    def close(self):
        self.stop.set()
        if hasattr(self,'thread'):
            self.thread.join()
            try:self.collect()
            except Exception:self.busy.add(-1)
        self.p.PdhCloseQuery(self.q)
def selected_luid():
    # Called in the isolated worker with CUDA_VISIBLE_DEVICES set to one UUID.
    # If LUID is unavailable monitor all GPUs conservatively.
    try:
        dll=ct.WinDLL('nvcuda.dll')
        luid=ct.c_uint64()
        mask=ct.c_uint()
        if dll.cuInit(0) or dll.cuDeviceGetLuid(ct.byref(luid),ct.byref(mask),0) or not luid.value:return None
        return f'luid_0x{luid.value>>32:08x}_0x{luid.value&0xffffffff:08x}'
    except (AttributeError,OSError):return None

def idle(min_free=0,device=None):
    cards=query(device or os.environ.get('MOSS_GPU_UUID') or '0')
    if len(cards)!=1:raise RuntimeError('GPU status unavailable / GPU の状態を確認できません')
    return cards[0]['percent']<=10 and cards[0]['free']>=min_free
if __name__=='__main__':
    m=Monitor()
    for _ in range(4):
        time.sleep(1)
        print(idle(),sorted(m.sample().items(),key=lambda a:-a[1])[:6])
    m.close()
