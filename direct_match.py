"""Train the entire historical V3 stack for direct comparison on three interleaved splits."""
from rank_calibration import *
from advanced_solution import domain_weights,normalize_rows,prevalence_logit,train_model
from advanced_v3_semantic import train_hybrid
from data import load_data
from neural_experiment import make_features
import torch,contextlib
from v5_stability import block_interval
def ref(t,q,folder):
    folder.mkdir(exist_ok=True)
    f,l,_,h,s=load_data(ROOT/'data')
    sv=np.load(ROOT/'features/symptom_bge.npz')['vectors'].astype('f')
    hv=np.load(ROOT/'features/herb_bge.npz')['vectors'].astype('f')
    hv/=np.linalg.norm(hv,axis=1,keepdims=True)
    x=make_features(f,t,sv,len(s))
    z=make_features(f,q,sv,len(s))
    dom=domain_weights(x,z,len(s),2027)
    metric=2/(5+Y[t].sum(1))
    metric/=metric.mean()
    xt,zt,yt=torch.from_numpy(x),torch.from_numpy(z),torch.from_numpy(Y[t])
    prev=yt.mean(0).numpy()
    def fit(key,seed,epochs,loss='asl',**kw):
        path=folder/(key+'.npy')
        if not path.exists():
            if key=='hybrid':
                raw,_=train_hybrid(xt,yt,zt,hv,prev,dom,seed=seed,epochs=epochs,batch_size=512,threads=3,output_dir=folder)
            else:
                raw=train_model(key,xt,yt,zt,prev,folder,seed=seed,epochs=epochs,batch_size=512,threads=3,loss_name=loss,**kw)
            np.save(path,raw)
        return normalize_rows(np.load(path))
    d=fit('domain_asl',2027,8,train_weight=dom)
    m=fit('metric_asl',2027,14,positive_weight=metric)
    b=fit('bce',2026,2,'bce')
    hybrid=fit('hybrid',2027,8)
    trend=prevalence_logit(l,t[-2000:],H)-prevalence_logit(l,t,H)
    trend=(trend-trend.mean())/trend.std()
    return .725*(.8*d+.1*m+.1*b)+.275*hybrid-.06*trend[None,:]
if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(2):
        folds['early']=(ids[:round(.4*n)],ids[round(.4*n):round(.55*n)])
        samples=[data('early'),data('0')]
        recipe=np.unique(np.packbits(Y.astype('uint8'),axis=1),axis=0,return_inverse=True)[1]
        report={};deltas=[]
        for index in range(3):
            key='check'+str(index)
            q=ids[(ids>=round(.7*n))&((ids//160)%3==index)]
            t=ids[~np.isin(recipe,recipe[q])]
            folds[key]=(t,q)
            old=build(key)
            assert np.array_equal(q,old['ids'])
            with (out/(key+'.log')).open('a') as log,contextlib.redirect_stdout(log):
                base=ref(t,q,out/key)
            with threadpool_limits(2):
                pred=next(p for name,p in learn(samples,key) if name=='cal_logit_0.55')
            truth=Y[q]*2/(5+Y[q].sum(1,keepdims=True))
            def score(p):
                return np.take_along_axis(truth,np.argsort(-p,axis=1)[:,:5],axis=1).sum(1)
            original=score(base)
            trial=score(pred[old['jj']])
            d=trial-original
            check=json.loads((out/'shift_check.json').read_text())[str(index)]['cal_logit_0.55']
            print('repeat',check,trial.mean(),flush=True)
            assert abs(check-trial.mean())<1e-6
            deltas.append(d)
            report[index]=dict(rows=len(q),v3=float(original.mean()),trial=float(trial.mean()),gain=float(d.mean()),interval=block_interval(d))
            print(index,report[index],flush=True)
            (out/'direct.json').write_text(json.dumps(report,indent=2))
        d=np.concatenate(deltas)
        report['combined']=dict(rows=len(d),gain=float(d.mean()),interval=block_interval(d))
        (out/'direct.json').write_text(json.dumps(report,indent=2))
        print(report['combined'],flush=True)
