import sys,os
sys.path.insert(0,os.getcwd())
import studio as s
base=dict(environment='GridWorld',width=6,height=5,cells=list('S......##.....#.....#..#.....G'),goal=10,wall=-.3,step=-.05,negative=-2,positive=.2,horizon=80,steps=4000,frequency=500,episodes=8,eval_seed=100,lr=.2,gamma=.97,epsilon=1,decay=.98,network=64,batch=32,buffer=10000)
e=s.Grid(base)
assert e.reset()[0]==0 and e.step(0)[1]==-.05 and e.observation_space.contains(1)
try:s.Grid(dict(base,cells=['S','#']+['#']*27+['G']))
except ValueError:pass
else:raise AssertionError
q=s.np.zeros((2,2));q[1,1]=2
for flag in [True,False]:
 s.update(q,0,0,1,1,0,False,1,.5,flag)
 assert q[0,0]==(1 if flag else 2)
results=[]
for alg in ['Q-Learning','SARSA','DQN','PPO','A2C']:
 for seed in [7,19,42]:
    c=dict(base,algorithm=alg,seed=seed)
    if alg in ['DQN','PPO','A2C']: c.update(environment='CartPole',horizon=500,steps=4096,frequency=1024,lr=.001,decay=.4,gamma=.99)
    s.lock.acquire(); s.run(c); r=s.live
    assert r['status']=='Complete',r['status']
    assert r['trajectory'] and r['history'] and s.read(s.folder(r['id'])/'result.json')['id']==r['id']
    a=r['agent']
    print(alg,seed,a['mean'],a['length'],r['random']['mean'],r['training_seconds'],flush=True)
    results.append(dict(id=r['id'],config=c,agent={k:v for k,v in a.items() if k!='paths'},random=r['random'],evaluations=r['evaluations'],seconds=r['training_seconds'],history=r['history']))
    s.save(s.Path('measurements.json'),results)

