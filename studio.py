import json,time,threading,webbrowser,sys,os,subprocess,platform,traceback,uuid,shutil,base64,io,csv
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,os.getcwd())
import numpy as np, psutil,torch
from torch import nn
torch.set_num_threads(2)
runs=Path('runs')
runs.mkdir(exist_ok=True)
stop=threading.Event()
lock=threading.Lock()
live={'status':'Ready','history':[]}
def hardware():
    m=psutil.virtual_memory()
    import winreg
    cpu=winreg.QueryValueEx(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'),'ProcessorNameString')[0]
    try: gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,memory.total,utilization.gpu','--format=csv,noheader'],timeout=3,creationflags=0x08000000).decode().strip()
    except Exception: gpu='Unavailable'
    return dict(cpu=cpu,gpu_free_total_load=gpu,RAM_GB=[round(x/2**30,2) for x in (m.available,m.total)],disk_free_GB=round(shutil.disk_usage('.').free/2**30,1),CUDA=torch.cuda.is_available(),torch=str(torch.__version__),python=platform.python_version())
def save(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(p)
def check():
    if stop.is_set() or time.monotonic()>deadline: raise InterruptedError('Stopped or time limit reached')
def run(c):
    global live,deadline
    live=dict(status='Running',history=[])
    try:
        deadline=time.monotonic()+min(3600,max(1,float(c.get('seconds',300))))
        hw=hardware()
        for config in trials(c):
            check()
            d=runs/uuid.uuid4().hex[:12]
            d.mkdir()
            live=dict(id=d.name,status='Running',timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),hardware=hw,history=[],config=config)
            save(d/'config.json',config)
            start=time.monotonic()
            experiment(config,d,live)
            live.update(seconds=round(time.monotonic()-start,4),status='Complete')
            save(d/'result.json',live)
    except Exception as e:
        traceback.print_exc()
        live['status']=str(e) or type(e).__name__
        if 'out of memory' in str(e).lower(): live['status']+=' • Reduce batch size or select CPU.'
    finally: lock.release()
def trials(c): return [c]
def integer(c,k,l,h):
    v=int(c[k])
    if not l<=v<=h: raise ValueError(f'{k} must be between {l} and {h}')
    return v
def folder(k):
    if len(k)!=12 or any(x not in '0123456789abcdef' for x in k): raise ValueError('Invalid run ID')
    return runs/k
def read(p): return json.loads(p.read_text(encoding='utf8'))
def action(k,c): raise ValueError('Unknown operation')
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,data,t='application/json'):
        self.send_response(200)
        self.send_header('Content-Type',t+'; charset=utf-8')
        self.send_header('Content-Security-Policy',"default-src 'self' 'unsafe-inline' data:; frame-ancestors 'none'")
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.headers.get('Host')!=host or self.path!='/': return self.send_error(404)
        self.reply(Path('index.html').read_bytes(),'text/html')
    def do_POST(self):
        if self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host or self.headers.get('X-Studio')!='1': return self.send_error(403)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=32000000: raise ValueError('Request too large')
            c=json.loads(self.rfile.read(n))
            k=self.path[1:]
            if k=='start':
                if not lock.acquire(False): raise ValueError('Already running')
                stop.clear()
                threading.Thread(target=run,args=(c,),daemon=True).start()
                v=True
            elif k=='stop': stop.set(); v=True
            elif k=='quit':
                stop.set()
                threading.Thread(target=self.server.shutdown).start()
                v=True
            elif k=='hardware': v=hardware()
            elif k=='state': v=dict(live,busy=lock.locked())
            elif k=='list': v=[p.parent.name for p in sorted(runs.glob('*/result.json'),key=lambda p:p.stat().st_mtime,reverse=True)]
            elif k=='load': v=read(folder(c)/'result.json')
            else: v=action(k,c)
            data=json.dumps(v,allow_nan=False).encode()
        except Exception as e: data=json.dumps(dict(error=str(e))).encode()
        self.reply(data)
def main():
    global host
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as s:
        host='127.0.0.1:'+str(s.server_port)
        Path('session.txt').write_text(host)
        if '--headless' not in sys.argv: webbrowser.open('http://'+host)
        s.serve_forever()
        stop.set()
        lock.acquire(timeout=10)
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN,PPO,A2C
from stable_baselines3.common.callbacks import BaseCallback
import stable_baselines3 as sb
from safetensors.torch import save_file,load_file
from collections import deque
class Grid(gym.Env):
    def __init__(self,c):
        self.w=integer(c,'width',3,15); self.h=integer(c,'height',3,15)
        self.cells=c['cells']; self.c=c
        if len(self.cells)!=self.w*self.h or any(v not in ['.','S','G','#','+','-'] for v in self.cells) or self.cells.count('S')!=1 or self.cells.count('G')!=1: raise ValueError('Use one start and one goal')
        self.start=self.cells.index('S'); self.goal=self.cells.index('G')
        self.cap=integer(c,'horizon',1,500)
        self.observation_space=spaces.Discrete(len(self.cells)); self.action_space=spaces.Discrete(4)
        for k in ['goal','step','wall','positive','negative']:
            if not -100<=float(c[k])<=100: raise ValueError('Rewards must be finite and within ±100')
        todo=deque([self.start]); seen={self.start}
        while todo:
            p=todo.popleft()
            for a in range(4):
                q=self.move(p,a)
                if q not in seen: seen.add(q); todo.append(q)
        if self.goal not in seen: raise ValueError('Goal unreachable. Remove obstacles.')
    def move(self,p,a):
        y,x=divmod(p,self.w); dx,dy=[(1,0),(0,1),(-1,0),(0,-1)][a]; x+=dx; y+=dy
        q=y*self.w+x
        return q if 0<=x<self.w and 0<=y<self.h and self.cells[q]!='#' else p
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed); self.p=self.start; self.n=0
        return self.p,{}
    def step(self,a):
        if not self.action_space.contains(a): raise ValueError('Invalid action')
        prev=self.p; self.p=self.move(prev,int(a)); self.n+=1
        k='wall' if prev==self.p else {'G':'goal','+':'positive','-':'negative'}.get(self.cells[self.p],'step')
        return self.p,float(self.c[k]),self.p==self.goal,self.n>=self.cap,{}
def env(c):
    if c['environment']=='GridWorld': return Grid(c)
    return gym.make({'CartPole':'CartPole-v1','FrozenLake':'FrozenLake-v1','CliffWalking':'CliffWalking-v1','MountainCar':'MountainCar-v0','Acrobot':'Acrobot-v1'}[c['environment']],max_episode_steps=integer(c,'horizon',1,500))
def update(q,s,a,reward,ns,na,terminal,lr,gamma,sarsa):
    target=reward if terminal else reward+gamma*(q[ns,na] if sarsa else q[ns].max())
    q[s,a]+=lr*(target-q[s,a])
def serial(o): return np.asarray(o).tolist()
def evaluate(c,policy,n,seed,record=False):
    e=env(c); rows=[]; paths=[]; timings=[]
    for j in range(n):
        check(); o,_=e.reset(seed=seed+j); e.action_space.seed(seed+j)
        path=[]; total=0; length=0
        while True:
            if length%50==0: check()
            t=time.perf_counter_ns(); a=int(policy(o)) if policy else int(e.action_space.sample()); timings.append((time.perf_counter_ns()-t)/1e6)
            before=serial(o)
            o,v,end,trunc,_=e.step(a); total+=float(v); length+=1
            if record: path.append([before,a,float(v),total,serial(o)])
            if end or trunc: break
        success=(length==int(c['horizon'])) if c['environment']=='CartPole' else (v>0 if c['environment']=='FrozenLake' else bool(end))
        rows.append(dict(seed=seed+j,reward=total,length=length,success=bool(success)))
        if record: paths.append(path)
    e.close()
    rewards=[x['reward'] for x in rows]
    return dict(mean=float(np.mean(rewards)),median=float(np.median(rewards)),std=float(np.std(rewards)),success=float(np.mean([x['success'] for x in rows])),length=float(np.mean([x['length'] for x in rows])),latency_ms=float(np.median(timings)),episodes=rows,paths=paths)
def trials(c):
    if not c.get('sweep'): return [c]
    grid=json.loads(c['sweep'])
    if not isinstance(grid,list) or not 1<=len(grid)<=6 or any(set(x)-{'lr','gamma','epsilon','network','seed'} for x in grid): raise ValueError('Use 1–6 trial objects')
    return [{**c,**x} for x in grid]
def experiment(c,d,r):
    alg=c['algorithm']; e=env(c)
    tab=alg in ('Q-Learning','SARSA')
    if tab and not isinstance(e.observation_space,spaces.Discrete): raise ValueError('Tabular methods require discrete states')
    seed=integer(c,'seed',0,999999); ev=integer(c,'eval_seed',0,999999)
    budget=integer(c,'steps',64,100000); freq=integer(c,'frequency',64,100000)
    n=integer(c,'episodes',1,20); lr=float(c['lr']); gamma=float(c['gamma']); eps=float(c['epsilon']); decay=float(c['decay'])
    if not (0<lr<=1 and 0<=gamma<=1 and 0<=eps<=1 and 0<decay<=1 and budget/freq<=100): raise ValueError('Check parameters or increase evaluation interval')
    rng=np.random.default_rng(seed)
    r.update(runtime=sb.__version__,gym=gym.__version__,evaluations=[],progress=0,observation=str(e.observation_space),actions=str(e.action_space))
    save(d/'environment.json',{k:c[k] for k in ['environment','horizon','width','height','cells','goal','step','wall','positive','negative']})
    previous=None
    if c.get('resume'):
        previous=folder(c['resume']); old=read(previous/'config.json')
        if any(old[k]!=c[k] for k in ['environment','width','height','cells','algorithm','network']): raise ValueError('Match saved policy architecture and environment')
    rewards=[]; start=time.monotonic(); best=-np.inf; last=0
    def log(steps,reward,length,explore=None,extra=None):
        rewards.append(reward)
        row=dict(steps=int(steps),reward=float(reward),moving_mean=float(np.mean(rewards[-20:])),length=int(length),seconds=time.monotonic()-start,RAM_MiB=psutil.Process().memory_info().rss/2**20)
        if explore is not None: row['exploration']=float(explore)
        if extra: row.update(extra)
        r['history'].append(row)
        if len(r['history'])>2500: del r['history'][:500]
    def periodic(steps,force=False):
        nonlocal best,last
        r['progress']=int(steps)
        if steps==last or not force and steps-last<freq: return
        last=steps
        a=evaluate(c,policy,3,2000000,True)
        r['trajectory']=a['paths'][0]
        r['evaluations'].append(dict(steps=int(steps),validation=a['mean'],success=a['success']))
        checkpoint('last')
        if a['mean']>best:
            best=a['mean']; checkpoint('best'); r['best_step']=int(steps)
    if tab:
        q=np.zeros((e.observation_space.n,e.action_space.n))
        if previous: q[:]=read(previous/'best.json')
        r['initial']=q.tolist(); visits=np.zeros(len(q),dtype=int)
        def checkpoint(name): save(d/(name+'.json'),q.tolist())
        def policy(o): return q[o].argmax()
        def choose(o): return int(rng.integers(q.shape[1])) if rng.random()<eps else int(policy(o))
        s,_=e.reset(seed=seed); a=choose(s); total=length=0
        for step in range(1,budget+1):
            check()
            ns,v,end,trunc,_=e.step(a); na=choose(ns)
            visits[s]+=1
            update(q,s,a,v,ns,na,end,lr,gamma,alg=='SARSA')
            total+=v; length+=1; s,a=ns,na
            if end or trunc:
                log(step,total,length,eps)
                eps=max(.01,eps*decay); total=length=0; s,_=e.reset(); a=choose(s)
            periodic(step)
        periodic(budget,True); q[:]=read(d/'best.json')
        r.update(q=q.tolist(),visits=visits.tolist())
    else:
        w=integer(c,'network',8,256); batch=integer(c,'batch',8,128)
        options=dict(device='cpu',learning_rate=lr,gamma=gamma,seed=seed,policy_kwargs=dict(net_arch=[w,w]))
        if alg=='DQN':
            options.update(buffer_size=integer(c,'buffer',256,50000),batch_size=batch,learning_starts=128,exploration_initial_eps=eps,exploration_final_eps=min(.02,eps),exploration_fraction=decay,target_update_interval=250)
        if alg=='PPO':
            if 128%batch: raise ValueError('PPO batch must divide 128')
            options.update(n_steps=128,batch_size=batch,n_epochs=4)
        net={'DQN':DQN,'PPO':PPO,'A2C':A2C}[alg]('MlpPolicy',e,**options)
        def restore(path): net.policy.load_state_dict(load_file(str(path/'best.safetensors')))
        if previous: restore(previous)
        def checkpoint(name): save_file({k:v.detach().contiguous().clone() for k,v in net.policy.state_dict().items()},str(d/(name+'.safetensors')))
        def policy(o): return net.predict(o,deterministic=True)[0].item()
        class Callback(BaseCallback):
            def _on_step(self):
                check()
                for info in self.locals['infos']:
                    if 'episode' in info:
                        ep=info['episode']
                        extra={k.split('/')[-1]:float(v) for k,v in self.logger.name_to_value.items() if k in ('train/loss','train/value_loss','train/policy_gradient_loss','train/policy_loss')}
                        log(self.num_timesteps,ep['r'],ep['l'],getattr(net,'exploration_rate',None),extra)
                periodic(self.num_timesteps)
                return self.num_timesteps<budget
        net.learn(total_timesteps=budget,callback=Callback())
        periodic(net.num_timesteps,True); restore(d)
        if c.get('stochastic'): policy=lambda o:net.predict(o,deterministic=False)[0].item()
    r['training_seconds']=time.monotonic()-start
    r['agent']=evaluate(c,policy,n,ev,True)
    r['random']=evaluate(c,None,n,ev)
    if c['environment']=='CartPole': r['heuristic']=evaluate(c,lambda o:o[2]+.2*o[3]>0,n,ev)
    r['trajectory']=r['agent']['paths'][0]
    save(d/'evaluation.json',r['agent'])
    with (d/'training.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(row.keys() for row in r['history']))))
        w.writeheader(); w.writerows(r['history'])
    e.close()
if __name__=='__main__': main()
