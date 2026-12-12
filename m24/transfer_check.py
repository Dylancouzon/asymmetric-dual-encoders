"""T1 synthetic checks. No evaluation files, training sets or models required."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import transfer as t
import transfer_data as d
import transfer_docs as w


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("accepted bad input")


def main():
    docs = {str(i):str(i) for i in range(13)}
    q = {"b":"second","a":"first","c":"no positive"}
    links = [("a","0",2),("a","0","2"),("a","11",1),("b","7",1),("c","5",0)]
    def align(extra):
        return d.align(docs,q,dict.fromkeys(q,0),links+extra,Counter())
    text,ids,_,gold,_,info = align([])
    assert text==sorted(docs) and ids==["a","b"] and info["stats"]["duplicate_labels"]==1
    assert gold==[{0:2,3:1},{10:1}]
    for bad in (("a","0",1),("d","0",1),("a","xxx",0),("a","2",3)):
        reject(lambda:align([bad]))
    reject(lambda:d.unique([("d","r"),("d","s")]))
    assert len(d.BOOKS)==len(set(d.ALIAS.values()))==66
    for a,b in zip(d.BOOKS,d.OSIS,strict=True):
        assert d.verse(a+".1.1")==d.verse(b+".1.1")
    assert d.verse("NAM.2.3")==("NAH",2,3)
    assert t.group_ids("cloud",["a_b_1","a_b_2","c_d_1"])[0].tolist()==[0,0,1]
    assert t.group_ids("govt",["x","y"])[1]=="unclustered"
    mat = np.eye(13,1024,dtype="f")
    queries = mat[[3,10]]
    v = t.ranks(queries,mat)
    assert v[0].tolist()==[3,0,1,2,4,5,6,7,8,9]
    labels,ideal = t.values(v,gold)
    result = t.ndcg(labels,ideal)
    np.testing.assert_allclose(result,t.independent(v,gold),atol=1.e-13)
    np.testing.assert_allclose(result,[(1+2/np.log2(3))/(2+1/np.log2(3)),1])
    reject(lambda:t.ndcg(ideal,labels))
    assert np.all(t.sample(np.ones(3),np.array([0,1,1]),np.random.default_rng(17))==1)
    with TemporaryDirectory() as tmp:
        other = Path(tmp)/"other.npy"
        w.checkpoint(other,w.specification("govt","job","studio"),lambda:mat,len(mat))
        reject(lambda:w.checkpoint(other,w.specification("govt","job","local"),None,len(mat)))
        reject(lambda:w.specification("cloud","job","studio"))
        p = Path(tmp)/"vec.npy"
        w.checkpoint(p,1,lambda:mat,len(mat))
        np.testing.assert_array_equal(w.checkpoint(p,1,None,len(mat)),mat)
        reject(lambda:w.checkpoint(p,2,None,len(mat)))
        w.write(p,mat[::-1])
        reject(lambda:w.checkpoint(p,1,None,len(mat)))
        arrays,meta = {},dict(tasks={})
        for task in t.TASKS:
            meta["tasks"][task] = info
            fields = dict(group=[0,1],overlap=np.zeros((2,2),bool),level=[1,2],v1=labels,terms2=ideal,
                          v1_top=v,terms2_top=v,ideal=ideal)
            arrays.update({task+"_"+k:z for k,z in fields.items()})
        np.savez(p.with_suffix(".npz"),**arrays)
        r = t.report(p.with_suffix(".npz"),meta)
        np.testing.assert_allclose(r["delta"],1-result.mean())
    print("T1 fixtures passed")


if __name__=="__main__":
    main()
