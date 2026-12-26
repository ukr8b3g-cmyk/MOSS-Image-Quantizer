"""Progress for real work only. Waiting is not a timed inference step."""
import time,threading,math,os
from devices import discover,select
from collections import deque

def write_count(pid):
    """Windows preallocates the safetensors file. Measure the writer's I/O instead."""
    if os.name!='nt' or not pid:return None
    import ctypes as ct
    kernel=ct.windll.kernel32
    open_process=kernel.OpenProcess
    open_process.restype=ct.c_void_p
    handle=ct.c_void_p(open_process(0x1000,False,pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:return None
    try:
        counters=(ct.c_uint64*6)()  # IO_COUNTERS.WriteTransferCount
        if kernel.GetProcessIoCounters(handle,ct.byref(counters)):return counters[4]
    finally:
        kernel.CloseHandle(handle)

def comparison_models(c):
    return ['bf16']+(['ctq'] if c['include_ctq'] else [])+c['modes']

def phases(c,details):
    calibrate=not c['reuse'] and bool(set(c['modes'])-{'fp8','int8'})
    yield 'check','',1
    if c['compare'] and c['include_ctq'] and not details['control']:yield 'ctq','',25 if c.get('ctq_device')=='cuda' else 45
    yield 'init','',10
    if calibrate or c['compare']:yield 'text','',26
    if calibrate:
        yield 'load','BF16',9
        yield 'cal','',max(1,len(c['cal'])*c['calsteps']*.6*(c['calsize']/512)**2)
        if 'balanced' in c['modes'] and c['balanced_profile']=='auto':yield 'rank','',40*(c['calsize']/512)**2
    if not c['reuse']:
        yield 'quant','',27 if calibrate else 7
        yield 'save','',3*len(c['modes'])
    yield 'analyze','',1
    if c['compare']:
        yield 'hash','',3
        for _ in range(c['repeats']):
            for label in comparison_models(c):
                yield 'load',label,8
                yield 'warm',label,3
                yield 'sample',label,max(1,(2.4 if label=='bf16' else 1)*len(c['tests'])*c['steps']*(c['size']/1024)**2)
        yield 'decode','',2+len(c['tests'])*len(comparison_models(c))*c['repeats']
    if details['temporary']:yield 'cleanup','',1

class Progress:
    def __init__(self,c,details):
        self.tasks=list(phases(c,details))
        self.total=sum(task[2] for task in self.tasks)
        self.start=time.monotonic()
        self.conversion_seconds=None
        self.last=self.start
        self.percent=0
        self.key=None
        self.rate=None
        self.log=deque(maxlen=14)
        self.repeats=c['repeats']
        self.external=bool(details['control'])
        self.steps=c['steps']
        self.calsteps=c['calsteps']
        self.models=comparison_models(c)
        self.event=['start',0,1,'']
        self.index=0
        self.end=None
        self.writer_pid=None
        self.saving=None

    def update(self,event):
        stage,i,n,detail=event
        if stage=='profile' and detail!='sensitivity':
            self.tasks=[task for task in self.tasks if task[0]!='rank']
            self.total=sum(task[2] for task in self.tasks)
        now=time.monotonic()
        self.saving=None
        # All formats are quantized together, before the first write.
        if stage=='save' and i==0 and self.conversion_seconds is None:
            self.conversion_seconds=round(now-self.start,3)
        if stage=='save' and isinstance(detail,dict):
            if detail['start'] is not None and detail['size']>0:
                self.saving=(detail['start'],detail['size'],deque([(now,0)]))
            event=[stage,i,n,detail['name']]
        key=(stage,detail if stage in ('load','warm','sample') else '')
        if key!=self.key:
            self.last=now
            self.origin=i
            self.rate=None
            self.key=key
            self.log.append([round(now-self.start),stage,key[1]])
        self.event=event
        if stage=='done':self.percent=100
        if stage in ('done','error','cancelled'):self.end=now
        for pos,(s,label,weight) in enumerate(self.tasks):
            if pos<self.index or (s,label)!=key:continue
            self.index=pos
            work=sum(x[2] for x in self.tasks[:pos])+weight*(i/max(n,1))
            self.percent=max(self.percent,min(99,math.floor(100*work/self.total)))
            if i-self.origin>=2 and now-self.last>.2:self.rate=(i-self.origin)/(now-self.last)
            break

    def save_stats(self,now):
        start,size,samples=self.saving
        count=write_count(self.writer_pid)
        if count is None:return None
        written=min(size,max(samples[-1][1],count-start))
        # Use recent throughput so cache bursts don't dominate a long USB save.
        if now-samples[-1][0]>=.25:samples.append((now,written))
        while len(samples)>2 and samples[1][0]<=now-8:samples.popleft()
        elapsed=now-samples[0][0]
        speed=(written-samples[0][1])/elapsed if elapsed>=1 else None
        eta=math.ceil((size-written)/speed) if speed and written<size else None
        return dict(written=written,total=size,speed=speed,eta=eta)

    def snapshot(self):
        stage,i,n,detail=self.event
        now=self.end or time.monotonic()
        data=dict(conversion_seconds=self.conversion_seconds,event=self.event,percent=self.percent,elapsed=int(now-self.start),rate=self.rate,external=self.external,
                  log=list(self.log),phase=self.index+1,phases=len(self.tasks),eta=None,remaining=None)
        if self.rate and i<n and not self.end:
            data['eta']=round((n-i)/self.rate)
            data['remaining']=round(data['eta']+sum(task[2] for task in self.tasks[self.index+1:]))
        if self.saving:
            save=self.save_stats(now)
            if save:
                data['save']=save
                fraction=(i+save['written']/save['total'])/n
                work=sum(x[2] for x in self.tasks[:self.index])+self.tasks[self.index][2]*fraction
                self.percent=max(self.percent,min(99,math.floor(100*work/self.total)))
                data['percent']=self.percent
        if stage in ('load','warm','sample') and detail in self.models:
            data.update(repeat=sum(1 for s,label,_ in self.tasks[:self.index+1] if (s,label)==(stage,detail)),repeats=self.repeats)
        if stage in ('sample','cal'):
            steps=self.steps if stage=='sample' else self.calsteps
            data.update(scene=max(0,i-1)//steps+1,scenes=n//steps,step=(i-1)%steps+1 if i else 0,steps=steps)
            if stage=='sample':data.update(model=self.models.index(detail)+1,models=len(self.models))
        return data

class Gpu:
    def __init__(self):
        self.value=None
        self.last=-100
        self.lock=threading.Lock()

        self.selection=None

    def get(self,active,selection='auto'):
        if selection=='cpu':return None
        if (self.selection!=selection or time.monotonic()-self.last>(2 if active else 8)) and self.lock.acquire(False):
            threading.Thread(target=self.refresh,args=(selection,),daemon=True).start()
        return self.value if self.selection==selection else None

    def refresh(self,selection):
        try:
            self.value=select(discover(),selection)
        except ValueError:self.value=None
        finally:
            self.selection=selection
            self.last=time.monotonic()
            self.lock.release()
