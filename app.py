"""Local-only desktop and browser app with native Windows pickers and one serial worker."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).absolute().parent))
from settings import ROOT, MODELS, FORMATS, SUFFIXES, defaults, normalize, paths, conversion, export_options, validate_options
import environment,devices
import portable_paths as portable
from analysis import analyze
from report import document
from jobs import plan,read_json,write_json
from proof import stamp
from tracking import Progress,Gpu
import tempfile,secrets,threading,subprocess,webbrowser,time,datetime,os,re,json,hashlib
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler

TOKEN=secrets.token_urlsafe(24)
LOCK=threading.RLock()
DATA=portable.DATA/('settings.json' if portable.EDITION else 'preferences.json')
RUNS=portable.DATA/('history' if portable.EDITION else 'runs')
if portable.EDITION:
    portable.DATA.mkdir(exist_ok=True)
    portable.OUTPUT.mkdir(exist_ok=True)
    if portable.EDITION=='CPU':os.environ['CUDA_VISIBLE_DEVICES']='-1'
TEST='--test' in sys.argv

gpu=Gpu()
try:
    prefs={} if TEST or not DATA.is_file() else portable.map_paths(read_json(DATA),portable.unpack)
    if not isinstance(prefs,dict):prefs={}
except (OSError,ValueError,TypeError,AttributeError):
    prefs={}
try:
    config=portable.restore(conversion(prefs.get('config',prefs),history=True))
    validate_options(config)
except (OSError,ValueError,TypeError,AttributeError):
    config=defaults()
config.update({k:prefs[k] for k in ('lang','theme') if k in prefs})
if config['lang'] not in ('ja','en'):config['lang']='ja'
config['allow_unverified']=False
for key in ('recent','destinations'):
    values=prefs.get(key)
    prefs[key]=[v for v in values if isinstance(v,str) and v] if isinstance(values,list) else []
if not isinstance(prefs.get('presets'),dict):prefs['presets']={}
saved=prefs.get('environment')
if not isinstance(saved,dict):saved=None
envcfg,choices=environment.initial(saved)
first_setup=not portable.EDITION and (not saved or saved!=envcfg)
diagnosis=None
model_root=str(prefs.get('model_root',''))
if portable.EDITION:
    saved=envcfg
    for key,exists in [('recent',Path.is_file),('destinations',Path.is_dir)]:
        prefs[key]=[v for v in prefs.get(key,[]) if exists(Path(v))]
    if model_root and not Path(model_root).is_dir():model_root=''
models=environment.model_candidates(envcfg['comfy'],model_root)
# A detected file is a suggestion, never an implicit replacement for a saved input.
if not portable.EDITION and not Path(config['te']).is_file() and (not isinstance(prefs.get('config'),dict) or not prefs['config'].get('te') or config['te']==defaults()['te']):
    config['te']=next(iter(models['te']),'')
if '--file' in sys.argv and sys.argv.index('--file')+1<len(sys.argv):
    path=sys.argv[sys.argv.index('--file')+1]
    if path:config.update(source=path,name='',output_names={})
prefs=dict(config=export_options(config),recent=prefs.get('recent',[]),destinations=prefs.get('destinations',[]),
           presets=prefs.get('presets',{}),notify=prefs.get('notify',False),environment=saved,model_root=model_root)
PROBE_LOCK=threading.Lock()
current=None
pending=[]
paused=False
shutting_down=False
last=time.monotonic()

def persist():
    if not TEST:write_json(DATA,portable.map_paths(prefs,portable.pack))

def remember(key,v):
    if v:prefs[key]=[v]+[x for x in prefs[key] if x!=v][:7]


def usable_presets():
    # Keep malformed entries on disk so unrelated preference changes cannot erase them.
    result={}
    for name,options in prefs['presets'].items():
        try:validate_options(conversion(options))
        except (TypeError,ValueError,AttributeError):continue
        result[name]=options
    return result

def init():
    with LOCK:
        result=dict(**prefs,models=models['source'],suggestions=models,sizes=FORMATS,suffixes=SUFFIXES,root=str(ROOT),
                    available=bool(diagnosis and diagnosis['python']),portable=portable.EDITION,launchPython=str(portable.PYTHON) if portable.EDITION else sys.executable,defaultDest=defaults()['dest'],
                    choices=choices,diagnosis=diagnosis,firstSetup=first_setup,standardPrompts=defaults()['cal'])
        result['environment']=envcfg
        result['presets']=usable_presets()
        return result

def detect(data):
    cfg,options=environment.initial(scan=True) if portable.EDITION else environment.initial()
    return dict(environment=cfg,choices=options,devices=devices.discover(),
                suggestions=environment.model_candidates(cfg['comfy'],data.get('model_root','')))

def configure(data):
    global envcfg,diagnosis,models,first_setup
    with PROBE_LOCK:
        if data.get('saved'):
            if first_setup:raise ValueError('Confirm your settings / 実行環境を確認してください')
            if diagnosis:return init()
            cfg=envcfg
            folder=prefs['model_root']
        else:
            cfg=environment.validated(data)
            folder=environment.clean(data.get('model_root'))
        if folder and not (Path(folder).is_absolute() and Path(folder).is_dir()):
            raise ValueError('Models folder unavailable / モデルフォルダーを確認してください')
        automatic=bool(portable.EDITION and data.get('saved'))
        checked=environment.diagnose(cfg,reuse=True) if automatic else environment.diagnose(cfg)
        found=models if automatic else environment.model_candidates(cfg['comfy'],folder)
        with LOCK:
            if not data.get('saved') and checked['python']:
                prefs.update(environment=cfg,model_root=folder)
                persist()
                first_setup=False
            envcfg=checked['config']
            diagnosis=checked
            models=found
            return init()

def save_destination(value):
    folder=Path(value)
    if not folder.is_absolute() or not folder.is_dir():return None
    with LOCK:
        if str(folder)!=prefs['config'].get('dest'):
            prefs['config']['dest']=str(folder)
            remember('destinations',str(folder))
            persist()
        return prefs['destinations']

def preferences(data):
    with LOCK:
        for k,valid in [('theme',('dark','light')),('lang',('en','ja'))]:
            if data.get(k) in valid:prefs['config'][k]=data[k]
        if 'notify' in data:prefs['notify']=bool(data['notify'])
        if 'preset' in data:
            name=data['preset'].strip()
            if not name or name in ('__proto__','constructor','prototype'):raise ValueError('Invalid name / 設定名を確認してください')
            if data.get('remove'):prefs['presets'].pop(name,None)
            else:
                c=conversion(data['config'])
                validate_options(c)
                prefs['presets'][name]={k:c[k] for k in ('modes','balanced_profile','cal','calsteps','calsize','rows','cfg','seed')}
        persist()
        return usable_presets()

def folder_of(key):
    if not re.fullmatch('[a-zA-Z0-9_-]+',key):raise ValueError('Invalid run')
    path=(RUNS/key).resolve()
    if path.parent!=RUNS.resolve() or not (path/'config.json').is_file():raise ValueError('No run')
    return path

def history():
    items=[]
    entries=[]
    for path in RUNS.glob('*/config.json'):
        try:entries.append((path.stat().st_mtime,path))
        except OSError:continue
    for modified,path in sorted(entries,reverse=True):
        try:
            folder=folder_of(path.parent.name)
            c=normalize(portable.map_paths(read_json(path),portable.unpack))
            has=(folder/'results.json').is_file()
            state=read_json(folder/'state.json') if (folder/'state.json').is_file() else {}
            if not isinstance(state,dict) or not isinstance(state.get('state',''),str):continue
            layers=folder/'layers.json'
            items.append(dict(id=folder.name,source=Path(c['source']).name,modes=c['modes'],action=c['action'],
                time=time.strftime('%Y/%m/%d %H:%M',time.localtime(modified)),report=has,images=c['images'],
                conversion_seconds=state.get('conversion_seconds'),
                state=state.get('state','done' if has else 'unknown'),folder=str(folder),quality=state.get('quality',''),
                layers=list(read_json(layers)) if layers.is_file() else [],cleanup=(folder/'cleanup.json').is_file(),
                external=bool(c['compare'] and c['baseline'])))
        except (OSError,KeyError,ValueError,TypeError):continue
    return items

def saved_layers(uid,mode):
    from layouts import reference_type
    directory=folder_of(uid)
    layer=read_json(directory/'layers.json')[mode]
    if (directory/'verification.json').is_file():
        proof=read_json(directory/'verification.json')
        if mode=='bf16' and proof.get('source'):
            layer['identity']={'sha256':proof['source'],'kind':reference_type(proof['source'])}
        elif proof.get('origins',{}).get(mode) in ('created','verified'):
            layer['source_sha256']=proof['source']
        layer['origin']=proof.get('origins',{}).get(mode,'')
    return layer


PICKER_LOCK=threading.Lock()

def choose(key,initial,filename=''):
    if not PICKER_LOCK.acquire(blocking=False):return ''
    try:return show_picker(key,initial,filename)
    finally:PICKER_LOCK.release()

def show_picker(key,initial,filename=''):
    p=Path(initial or ROOT)
    folder=str(p if p.is_dir() else p.parent)
    directory=key in ('dest','comfy','model_root')
    exe=key in ('python','ctq')
    kind,pattern=('Program','*.exe') if exe else ('Safetensors','*.safetensors')
    try:
        import tkinter as tk
        from tkinter import filedialog as fd
        root=tk.Tk()
    except Exception:
        # The embeddable Python distribution often has no Tcl/Tk.
        script=r'''
Add-Type -AssemblyName System.Windows.Forms
if ($env:MOSS_PICKER -eq 'dir') {
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.SelectedPath = $env:MOSS_FOLDER
} else {
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.InitialDirectory = $env:MOSS_FOLDER
    $dialog.Filter = $env:MOSS_FILTER
    $dialog.FileName = $env:MOSS_NAME
}
# The portable launcher has no visible console to own the dialog.
$owner = New-Object System.Windows.Forms.Form
try {
    $owner.ShowInTaskbar = $false
    $owner.FormBorderStyle = 'None'
    $owner.StartPosition = 'Manual'
    $owner.Location = [System.Windows.Forms.Cursor]::Position
    $owner.Size = [System.Drawing.Size]::new(1, 1)
    $owner.Opacity = 0
    $owner.TopMost = $true
    $owner.Show()
    $owner.Activate()
    if ($dialog.ShowDialog($owner) -eq 'OK') {
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        if ($env:MOSS_PICKER -eq 'dir') { [Console]::Write($dialog.SelectedPath) }
        else { [Console]::Write($dialog.FileName) }
    }
} finally { $dialog.Dispose(); $owner.Dispose() }
'''
        return subprocess.check_output(['powershell.exe','-NoProfile','-STA','-Command',script],
            env={**os.environ,'MOSS_PICKER':'dir' if directory else 'file','MOSS_FOLDER':folder,
                 'MOSS_FILTER':kind+'|'+pattern,'MOSS_NAME':Path(filename).name},encoding='utf8',
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    root.withdraw()
    root.attributes('-topmost',True)
    try:
        opts={'parent':root,'initialdir':folder}
        if directory:return fd.askdirectory(**opts)
        if filename:opts['initialfile']=Path(filename).name
        return fd.askopenfilename(**opts,filetypes=[(kind,pattern)])
    finally:root.destroy()

def explorer_selection(name):
    # Only ask Explorer for selected local files with the dropped basename.
    if os.name!='nt':return []
    script=r'''
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$shell = New-Object -ComObject Shell.Application
foreach ($window in $shell.Windows()) {
    try {
        if ([IO.Path]::GetFileName($window.FullName) -ne 'explorer.exe') { continue }
        foreach ($item in $window.Document.SelectedItems()) {
            $path = $item.Path
            if ($path -match '^[A-Za-z]:\\' -and [IO.Path]::GetFileName($path) -eq $env:MOSS_DROP_NAME) {
                [Console]::WriteLine($path)
            }
        }
    } catch { continue }
}
'''
    try:
        return subprocess.check_output(['powershell.exe','-NoProfile','-NonInteractive','-STA','-Command',script],
            env={**os.environ,'MOSS_DROP_NAME':name},encoding='utf8',timeout=3,
            creationflags=subprocess.CREATE_NO_WINDOW,stderr=subprocess.DEVNULL).splitlines()
    except (OSError,subprocess.SubprocessError,UnicodeError):return []

def locate(data):
    # Browsers give us a basename, size and header, not an absolute path.
    name=data['name']
    if not name.lower().endswith('.safetensors') or any(c in name for c in '/\\:\0'):return ''
    dirs=[MODELS,portable.OUTPUT,*map(Path,prefs['destinations'])]
    if prefs.get('model_root'):dirs.append(Path(prefs['model_root']))
    for value in [data.get('source'),data.get('analysisPath'),*prefs['recent'],*models['source'],*MODELS.glob('*.safetensors')]:
        if value:
            p=Path(value)
            dirs.append(p.parent)
            try:
                if p.is_symlink():dirs.append(p.resolve().parent)
            except (OSError,RuntimeError):pass
    if data.get('dest'):dirs.append(Path(data['dest']))
    def matching(paths):
        matches={}
        for p in paths:
            try:
                if not p.is_absolute() or p.name.lower()!=name.lower() or not p.is_file():continue
                stat=p.stat()
                if stat.st_size!=data['size']:continue
                if data.get('modified') and abs(stat.st_mtime_ns//1000000-data['modified'])>2:continue
                with p.open('rb') as f:
                    if hashlib.sha256(f.read(65536)).hexdigest()==data['digest']:
                        matches.setdefault(p.resolve(),str(p))
            except (OSError,RuntimeError):continue
        return matches
    matches=matching(parent/name for parent in dict.fromkeys(dirs))
    if len(matches)!=1:
        selected=matching(map(Path,explorer_selection(name)))
        if len(selected)==1:return next(iter(selected.values()))
        return ''
    return next(iter(matches.values()))

def reserved(outputs):
    return any(job['outputs'] & outputs for job in pending+([current] if active() else []))

def saved_file(mode,path,source):
    try:
        return (source,stamp(source),stamp(path))==saved_outputs.get((mode,path))
    except OSError:
        return False

# Only remember writes observed in this session. Never grant overwrite permission.
saved_outputs={}

def check(c):
    try:
        selected=diagnosis
        info=plan(c,native=bool(selected and not selected['config']['comfy']))
        outputs={p.resolve() for p in paths(c).values()}
        with LOCK:
            if reserved(outputs):
                return dict(info,reserved=True)
        runtime=environment.require(c,info,selected)
        info.update(memory=runtime['memory'],device=runtime['device'],card=runtime['card'])
        return info
    except (ValueError,KeyError,TypeError,OSError) as e:
        # Still show the size preview for recoverable problems such as an occupied name.
        summary=plan(c,check=False)
        if isinstance(e,FileExistsError):
            conflicts=[]
            with LOCK:
                for mode,path in paths(c).items():
                    entry=summary['files'][mode]
                    if not entry['exists']:continue
                    if saved_file(mode,path,Path(c['source'])):entry['saved']=True
                    else:conflicts.append(str(path))
            if conflicts:summary['problem']='Already exists / 同名ファイルがあります '+', '.join(conflicts)
            elif any(f.get('saved') for f in summary['files'].values()):summary['saved']=True
            else:summary['problem']=str(e)
            return summary
        summary['problem']=str(e)
        return summary

def active():
    return current and current['active']

def snapshot():
    with LOCK:
        busy=bool(active())
        data=dict(active=busy,paused=paused,queue=[dict(id=p['id'],name=Path(p['c']['source']).name,modes=p['c']['modes']) for p in pending],
            gpu=gpu.get(busy,(current['runtime']['gpu'] or 'cpu') if busy else envcfg['gpu']))
        if current:
            data.update(id=current['id'],folder=str(current['folder']),name=Path(current['c']['source']).name,
                        cancelling=current.get('cancelling',False),**current['progress'].snapshot())
        return data

def launch_next():
    global current
    if shutting_down or active() or not pending or paused:return
    current=pending.pop(0)
    current.update(active=True,finished=threading.Event(),progress=Progress(current['c'],current['details']))
    threading.Thread(target=execute,args=(current,),daemon=True).start()

def force_worker(job):
    # A Popen handle belongs to this job even if another job starts later.
    with LOCK:
        if not job.get('active') or not job.get('cancelling'):return
        proc=job.get('proc')
        if proc is not None and proc.poll() is None:proc.kill()

def request_stop(job,force=False):
    if not job.get('cancelling'):
        job['cancelling']=True
        timer=threading.Timer(2,force_worker,args=(job,))
        timer.daemon=True
        timer.start()
    if force or job['progress'].event[0]=='save':
        force_worker(job)
    elif job.get('stop_path'):
        job['stop_path'].touch()


def execute(job):
    run=job['folder']
    prog=job['progress']
    try:
        source=Path(job['c']['source'])
        original=stamp(source)
        outputs=paths(job['c'])
        written={}
        run.mkdir(parents=True,exist_ok=True)
        rt=job['runtime']
        write_json(run/'config.json',portable.map_paths({**export_options(job['c']),'runtime':rt},portable.pack))
        env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1','MOSS_COMFY':rt['comfy'],
             'MOSS_PYTHON':rt['python'],'MOSS_GPU_UUID':rt['gpu'],'CUDA_VISIBLE_DEVICES':rt['gpu']}
        if job.get('cancelling'):
            prog.update(['cancelled',0,1,'Cancelled / 中止しました'])
            write_json(run/'state.json',dict(state='cancelled',elapsed=prog.snapshot()['elapsed']))
            return
        write_json(run/'state.json',dict(state='running'))
        dest=Path(job['c']['dest'])
        dest.mkdir(parents=True,exist_ok=True)
        # safetensors creates its own randomly named temporary file. Keep it
        # inside this job's private folder, managed by the surviving parent.
        with (tempfile.TemporaryDirectory(dir=dest,prefix='.moss-save-') as stage,
              tempfile.TemporaryDirectory(prefix='moss-worker-') as scratch,
              (run/'job.log').open('w',encoding='utf8') as log):
            env['MOSS_SAVE_DIR']=stage
            env['TEMP']=env['TMP']=scratch
            env['MOSS_CANCEL_FILE']=str(Path(scratch)/'cancel')
            with subprocess.Popen([rt['python'],'-B','-s','-u',str(ROOT/'worker.py'),str(run)],cwd=ROOT,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env=env) as proc:
                with LOCK:
                    job['proc']=proc
                    job['stop_path']=Path(env['MOSS_CANCEL_FILE'])
                    prog.writer_pid=proc.pid
                    if job.get('cancelling'):force_worker(job)
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if line.startswith('@['):
                        try:
                            event=json.loads(line[1:])
                            with LOCK:prog.update(event)
                            if event[0]=='save' and isinstance(event[3],str):
                                for mode,path in outputs.items():
                                    if path.name==event[3]:
                                        try:written[mode,path]=(source,original,stamp(path))
                                        except OSError:pass
                        except (TypeError,ValueError):pass
                code=proc.wait()
                with LOCK:
                    job.pop('proc',None)
                    job.pop('stop_path',None)
                if job.get('cancelling') and prog.event[0]!='done':
                    prog.update(['cancelled',0,1,'Cancelled / 中止しました'])
                elif code and prog.event[0] not in ('error','cancelled'):
                    prog.update(['error',0,1,str(run/'job.log')])
        if prog.event[0]=='cancelled':
            (run/'sensitivity.json').unlink(missing_ok=True)
        if prog.event[0] not in ('done','error','cancelled'):prog.update(['error',0,1,str(run/'job.log')])
        write_json(run/'state.json',dict(state=prog.event[0],elapsed=prog.snapshot()['elapsed'],
                                         conversion_seconds=prog.conversion_seconds))
        if prog.event[0]=='done':
            with LOCK:saved_outputs.update(written)
    except Exception as e:
        prog.update(['error',0,1,str(e)])
        if run.is_dir():
            try:write_json(run/'state.json',dict(state='error',elapsed=prog.snapshot()['elapsed'],message=str(e)))
            except OSError:pass
    finally:
        with LOCK:
            job['active']=False
            if 'finished' in job:job['finished'].set()
            launch_next()

def start(values):
    if TEST:raise ValueError('Test session')
    c=conversion(values)
    selected=diagnosis
    details=plan(c,native=bool(selected and not selected['config']['comfy']))
    runtime=environment.require(c,details,selected,devices.discover())
    RUNS.mkdir(parents=True,exist_ok=True)
    with LOCK:
        if shutting_down:raise ValueError('Closing / 終了処理中です')
        outputs={p.resolve() for p in paths(c).values()}
        if reserved(outputs):raise ValueError('Already queued / 同じ保存先がすでに予約されています')
        uid=datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        prefs['config']=export_options(c)
        remember('recent',c['source'])
        remember('destinations',c['dest'])
        persist()
        pending.append(dict(id=uid,folder=RUNS/uid,c=c,details=details,outputs=outputs,runtime=runtime))
        launch_next()
        return uid

def control(data):
    global paused
    with LOCK:
        if data['op']=='hold':
            paused=bool(data['paused'])
            launch_next()
        elif data['op']=='remove':
            pending[:]=[job for job in pending if job['id']!=data['id']]
        elif data['op'] in ('cancel','force') and active() and current['id']==data['id']:
            request_stop(current,data['op']=='force')
        return True

def prepare_shutdown(data):
    global shutting_down
    with LOCK:
        job=current if active() else None
        if (job or pending) and (not data.get('stop') or
                (job and job['id']!=data.get('id')) or
                [x['id'] for x in pending]!=data.get('queue')):
            raise ValueError('Queue changed. Check again. / 実行状況が変わりました。もう一度確認してください。')
        shutting_down=True
        pending.clear()
        if job:request_stop(job,True)
    if job and not job['finished'].wait(15):
        with LOCK:shutting_down=False
        raise TimeoutError('Waiting for cleanup / 一時ファイルの後処理中です。もう一度終了してください。')

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,data,kind='application/json',code=200):
        if kind=='application/json':data=json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Frame-Options','DENY')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.headers.get('Host')!=host:return self.send_error(403)
        if self.path=='/':
            page=(ROOT/'index.html').read_bytes().replace(b'__TOKEN__',TOKEN.encode())
            if '--desktop' in sys.argv:page=page.replace(b'<html ',b'<html data-desktop ',1)
            return self.send(page,'text/html; charset=utf-8')
        if self.path in ('/moss.ico','/favicon.ico'):
            return self.send((ROOT/'assets'/'moss.ico').read_bytes(),'image/x-icon')
        if self.path in ('/ui.js','/setup.js','/style.css'):
            mime='text/javascript' if self.path.endswith('js') else 'text/css'
            return self.send((ROOT/self.path[1:]).read_bytes(),mime+'; charset=utf-8')
        match=re.fullmatch(r'/runs/([a-zA-Z0-9_-]+)/(report\.html|[a-z0-9]+-\d+\.png)',self.path.split('?')[0])
        if match:
            folder=(RUNS/match[1]).resolve()
            file=folder/match[2]
            if folder.parent!=RUNS.resolve() or not (folder/'results.json').is_file():return self.send_error(404)
            if match[2]=='report.html':return self.send(document(folder).encode(),'text/html; charset=utf-8')
            if file.resolve().parent==folder and file.is_file():return self.send(file.read_bytes(),'image/png')
        self.send_error(404)
    def keep_open(self):
        # Browser timers can be suspended for minutes in a background tab.
        # Keep the existing idle timeout, but only count time without a live tab.
        global last
        self.send_response(200)
        self.send_header('Content-Type','application/octet-stream')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        try:
            while True:
                self.wfile.write(b'.')
                last=time.monotonic()
                time.sleep(20)
        except OSError:
            pass

    def do_POST(self):
        global last
        if self.headers.get('Host')!=host or self.headers.get('X-Moss')!=TOKEN or self.headers.get('Origin')!='http://'+host:return self.send_error(403)
        last=time.monotonic()
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=2000000:raise ValueError('Invalid request size')
            args=json.loads(self.rfile.read(n))
            if self.path=='/presence':return self.keep_open()
            if self.path=='/init':v=init()
            elif self.path=='/history':v=history()
            elif self.path=='/detect':v=detect(args)
            elif self.path=='/environment':v=configure(args)
            elif self.path=='/devices':v=devices.discover()
            elif self.path=='/models':v=environment.model_candidates(args.get('comfy',''),args.get('model_root',''))
            elif self.path=='/status':v=snapshot()
            elif self.path=='/destination':v=save_destination(args['dest'])
            elif self.path=='/prefs':v=preferences(args)
            elif self.path=='/inspect':v=check(conversion(args))
            elif self.path=='/pick':v=choose(args['key'],args['path'],args.get('name',''))
            elif self.path=='/locate':v=locate(args)
            elif self.path=='/identify':
                from proof import sha256
                from layouts import reference_type
                p=Path(args['path'])
                data=analyze(p)
                digest=sha256(p)
                v=dict(sha256=digest,kind=reference_type(digest),source=data['source_sha256'])
            elif self.path=='/analyze':
                if args.get('id'):
                    v=saved_layers(args['id'],args['mode'])
                else:v=analyze(args['path'])
            elif self.path=='/config':
                c=portable.map_paths(read_json(folder_of(args['id'])/'config.json'),portable.unpack)
                v=export_options(portable.restore(conversion(c,history=True)))
            elif self.path=='/start':v=start(args)
            elif self.path=='/control':v=control(args)
            elif self.path=='/open':
                p=Path(args['path']).resolve(strict=True)
                if not p.is_dir():raise ValueError('Folder / フォルダーを確認してください')
                os.startfile(p)
                v=True
            elif self.path=='/quit':
                prepare_shutdown(args)
                threading.Thread(target=self.server.shutdown,daemon=True).start()
                v=True
            else:return self.send_error(404)
            self.send(v)
        except Exception as e:self.send(dict(error=str(e)),code=400)

def connect_desktop(server):
    # Pass the random port directly to our launcher, without a shared port file.
    import ctypes,msvcrt
    arg=sys.argv.index('--desktop')
    writer,event=map(int,sys.argv[arg+1:arg+3])
    with os.fdopen(msvcrt.open_osfhandle(writer,os.O_WRONLY|os.O_BINARY),'wb') as pipe:
        pipe.write(server.server_port.to_bytes(2,'little'))
    def emergency_stop():
        # Used only after a second close request and native confirmation.
        while ctypes.windll.kernel32.WaitForSingleObject(ctypes.c_void_p(event),0xffffffff)==0:
            with LOCK:
                args=dict(stop=True,id=current and current['id'],queue=[j['id'] for j in pending])
            try:prepare_shutdown(args)
            except (ValueError,TimeoutError):continue
            server.shutdown()
            break
    threading.Thread(target=emergency_stop,daemon=True).start()


def serve():
    global host
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    host='127.0.0.1:'+str(server.server_port)
    def expire():
        while True:
            time.sleep(10)
            if not active() and not pending and time.monotonic()-last>300:
                server.shutdown()
                return
    threading.Thread(target=expire,daemon=True).start()
    print('http://'+host,flush=True)
    if '--desktop' in sys.argv:connect_desktop(server)
    elif not TEST:webbrowser.open('http://'+host)
    server.serve_forever()
    server.server_close()

if __name__=='__main__':serve()
