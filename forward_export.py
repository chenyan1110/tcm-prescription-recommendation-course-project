"""Regenerate the frozen candidate using training-only rank calibration and saved V3."""
from forward_safety import *
from data import write_submission
from solution import validate_submission,sha256
if __name__=='__main__':
    with threadpool_limits(2):
        t,q=folds['test']
        u,ix,jj,c=np.unique(G[q],return_index=True,return_inverse=True,return_counts=True)
        v3=ref('test')[ix]
        calibration=next(p for k,p in learn([data(s) for s in samples('test')],'test') if k=='cal_logit_0.55')
        result=next(pred for name,pred in safety(t,q,u,jj,c,v3,calibration,None) if name=='safe_support_0.75_mild_force')
        predictions=result[jj]
        assert np.array_equal(q,tst.user_id.values)
        folder=work/'offline_only'
        folder.mkdir(exist_ok=True)
        file=folder/'forward_guarded.csv'
        if file.exists():
            saved=pd.read_csv(file)
            assert np.array_equal(saved.user_id,q)
            assert np.array_equal(np.array(saved.item_ids.map(json.loads).tolist()),predictions)
        else:write_submission(file,dict(zip(q.tolist(),predictions.tolist())))
        validate_submission(file,q,H)
        print('validated',len(q),len(u),sha256(file))
