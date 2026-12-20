"""Local-only lexical split and numeric supervision staging. No historical gold pairs exported."""
from __future__ import annotations
from collections import defaultdict
import gzip,hashlib,json,re,sys,unicodedata
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,ising_ensemble as E
DIR=ROOT/'experiments/w2e/lexical_v1';BASE=ROOT/'experiments/w2e/e1_rank_v1/exact_selected.npz'
SWORDS=ROOT/'data/swords/swords-v1.1_dev.json.gz';COINCO=ROOT/'data/swords/coinco_dev.json.gz'
SHA_C='02180be2bf9e3b528682c659c5b410f3baa130dbc19a29be8755a0aae0d9cc5f';SHA_S='bc3570786455a05f11fcb4fc7f54e117642d5fb5e98f19355028c5c7ee00c954'
INIT_SHA='b2cda48a19e00d39c10a9c11c8b7129b65b840fa092f08893fad6f893fc7f5e2'


def norm(x):return unicodedata.normalize('NFKC',str(x)).casefold().strip()
def single(x):return bool(re.fullmatch('[a-z]+',x))
def hashkey(x):return hashlib.sha256(('w2e-lex-v1|'+x).encode()).hexdigest()


class Families:
    def __init__(self):self.parents={}
    def root(self,w):
        if w not in self.parents:self.parents[w]=w
        while self.parents[w]!=w:
            self.parents[w]=self.parents[self.parents[w]];w=self.parents[w]
        return w
    def join(self,a,b):
        x,y=self.root(a),self.root(b)
        if x!=y:self.parents[max(x,y)]=min(x,y)


def lemmas(t,source):
    if source=='SWORDS':return {norm(t['extra'].get('coinco_lemma') or t['target'])}
    return {norm(e.get('coinco',{}).get('xml_attrs',{}).get('lemma') or t['target']) for e in t['extra']}


def docs(c,source):
    if source=='SWORDS':return {x.split(':',1)[0] for x in c['extra'].get('coinco_ids',[])}
    return {e.get('masc',{}).get('document_fn') for e in c['extra'] if e.get('masc',{}).get('document_fn')}


def variants(w):
    # Conservative additional family grouping from deterministic English inflection candidates.
    if len(w)<3:return set()
    result={w+'s',w+'ed',w+'ing'}
    if w.endswith(('s','x','z','ch','sh')):result.add(w+'es')
    if w.endswith('y') and len(w)>3:result.update((w[:-1]+'ies',w[:-1]+'ied'))
    if w.endswith('e'):result.update((w+'d',w[:-1]+'ing'))
    if len(w)>=3 and w[-1] not in 'aeiou' and w[-2] in 'aeiou':result.update((w+w[-1]+'ed',w+w[-1]+'ing'))
    return result


def pair_array(pairs):return np.asarray(sorted(pairs),np.int32).reshape(-1,2)


def main():
    DIR.mkdir(parents=True,exist_ok=True)
    if E.sha(BASE)!=INIT_SHA or E.sha(COINCO)!=SHA_C or E.sha(SWORDS)!=SHA_S:raise RuntimeError('Input identity mismatch')
    with np.load(BASE,allow_pickle=False) as f:ids=f['ids']
    vocab,_,panel=big.load_panel();idx={vocab[i]:j for j,i in enumerate(ids)}
    # Panel identities are used only for exclusion, not for pair labels or scoring.
    forbidden={norm(x) for p in panel for x in [p['anchor'],*p['gold_orig']]}
    data={'CoInCo':json.load(gzip.open(COINCO,'rt',encoding='utf-8')),'SWORDS':json.load(gzip.open(SWORDS,'rt',encoding='utf-8'))}
    families=Families();words=set(idx)|forbidden
    source_docs=set();context_meta={};context_folds={}
    for name,d in data.items():
        for cid,c in d['contexts'].items():
            ds=docs(c,name)
            text=' '.join(norm(c['context']).split());ch=hashlib.sha256(text.encode()).hexdigest()
            if len(ds)==1:doc=next(iter(ds));source_docs.add(doc);context_meta[(name,cid)]=(doc,ch)
        for t in d['targets'].values():
            for a in lemmas(t,name):
                s=norm(t['target']);words.update((a,s));families.join(a,s)
        words.update(norm(s['substitute']) for s in d['substitutes'].values())
    for w in sorted(words):
        if single(w):
            for v in variants(w)&words:families.join(w,v)
    forbidden_groups={families.root(w) for w in forbidden};exclude=np.array([families.root(vocab[i]) in forbidden_groups for i in ids],bool)
    hold_docs=set(sorted(source_docs,key=lambda x:hashkey('source|'+x))[:4]);ch_fold=defaultdict(set)
    for key,(doc,ch) in context_meta.items():
        fold='val' if doc in hold_docs else 'fit';context_folds[key]=fold;ch_fold[ch].add(fold)
    duplicate={ch for ch,fs in ch_fold.items() if len(fs)>1}
    for key,(_,ch) in context_meta.items():
        if ch in duplicate:context_folds.pop(key,None)
    # Collect directed evidence per fold using max/min rather than summing duplicate source votes.
    # Positives: CoInCo >=2 observed TRUE_IMPLICIT; SWORDS >=.5 TRUE. Negatives only explicit SWORDS.
    pos={'fit':set(),'val':set()};weak={'fit':set(),'val':set()};negative=defaultdict(list);skipped=0
    for name,d in data.items():
        for sid,s in d['substitutes'].items():
            t=d['targets'][s['target_id']];fold=context_folds.get((name,t['context_id']));ls=d['substitute_labels'].get(sid,[])
            a_set=lemmas(t,name);b=norm(s['substitute'])
            if not fold or len(a_set)!=1 or not ls:continue
            a=next(iter(a_set))
            if a not in idx or b not in idx or a==b or exclude[idx[a]] or exclude[idx[b]]:skipped+=1;continue
            pair=(idx[a],idx[b]);ntrue=sum(x=='TRUE' for x in ls);nimplicit=sum(x=='TRUE_IMPLICIT' for x in ls)
            if ntrue>=.5*len(ls) and name=='SWORDS' or nimplicit>=2 and name=='CoInCo':pos[fold].add(pair)
            if ntrue>0 or nimplicit>0:weak[fold].add(pair)
            if fold=='fit' and name=='SWORDS':negative[pair].append(sum(x=='FALSE' for x in ls)/len(ls))
    # Validation query families are selected by hash only, then reserve every validation positive endpoint family.
    val_by=defaultdict(set)
    for a,b in pos['val']:val_by[a].add(b)
    family_ids=defaultdict(list)
    for j,i in enumerate(ids):family_ids[families.root(vocab[i])].append(j)
    val_candidates=sorted(val_by,key=lambda j:hashkey('validation|'+families.root(vocab[ids[j]])))
    val_anchors=[];chosen=set()
    for a in val_candidates:
        g=families.root(vocab[ids[a]])
        if g not in chosen:val_anchors.append(a);chosen.add(g)
        if len(val_anchors)==150:break
    val_anchor_set=set(val_anchors);val_pos={(a,b) for a,b in pos['val'] if a in val_anchor_set}
    reserved={families.root(vocab[ids[i]]) for a,b in val_pos for i in (a,b)}
    fit_allowed=np.array([not exclude[j] and families.root(vocab[i]) not in reserved for j,i in enumerate(ids)],bool)
    fit_pos={(a,b) for a,b in pos['fit'] if fit_allowed[a] and fit_allowed[b]}
    fit_weak={(a,b) for a,b in weak['fit'] if fit_allowed[a] and fit_allowed[b]};fit_weak|={(b,a) for a,b in fit_weak}
    fit_neg={(a,b) for (a,b),f in negative.items() if min(f)>=.8 and fit_allowed[a] and fit_allowed[b] and (a,b) not in fit_weak}
    if any(exclude[i] or fit_allowed[i] for a,b in val_pos for i in (a,b)):raise RuntimeError('Validation leakage')
    if any(not fit_allowed[i] for a,b in fit_pos|fit_weak|fit_neg for i in (a,b)):raise RuntimeError('FIT lexical overlap')
    fit_id={i for a,b in fit_pos|fit_neg|fit_weak for i in (a,b)};val_id={i for a,b in val_pos for i in (a,b)}
    assert not fit_id&val_id and not np.any(exclude[np.array(sorted(fit_id|val_id),np.int32)])
    if len(val_anchors)<50 or len(fit_pos)<500:raise RuntimeError('Insufficient lexical supervision after split')
    stage=DIR/'lexical_pairs.npz';np.savez(stage,fit_pos=pair_array(fit_pos),fit_weak=pair_array(fit_weak),fit_neg=pair_array(fit_neg),val_pos=pair_array(val_pos),
          val_anchors=np.asarray(val_anchors,np.int32),fit_allowed=fit_allowed,eval_allowed=~exclude)
    report={'source_hashes':{'CoInCo':SHA_C,'SWORDS':SHA_S},'initial_sha256':INIT_SHA,'stage_sha256':E.sha(stage),'vocab_rows':len(ids),
            'original_panel_exclusion_identities':len(forbidden),'excluded_vocab_rows':int(exclude.sum()),'reserved_validation_families':len(reserved),
            'source_documents':len(source_docs),'validation_source_docs':sorted(hold_docs),'cross_fold_duplicate_context_hashes':len(duplicate),
            'fit_anchors':len({a for a,b in fit_pos}),'fit_positives':len(fit_pos),'fit_weak_pairs_both_directions':len(fit_weak),'fit_explicit_negatives':len(fit_neg),
            'val_anchors':len(val_anchors),'val_positives':len(val_pos),'fit_allowed':int(fit_allowed.sum()),'endpoint_overlap':0,'excluded_endpoint_overlap':0,
            'license':'CC-BY-3.0-US, CoInCo / SWORDS development annotations; see attribution.txt','scope':'lexical and source-separated label splits; historical WordNet labels used only to exclude identities; no gold pairs exported'}
    (DIR/'manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
    # Save permissible dataset attribution adjacent to the numeric staged data.
    (DIR/'attribution.txt').write_text('CoInCo: Gerhard Kremer, Katrin Erk, Sebastian Pado, Stefan Thater (2014), What Substitutes Tell Us. University Stuttgart resource https://www.ims.uni-stuttgart.de/forschung/ressourcen/korpora/coinco/ ; EACL paper https://aclanthology.org/E14-1057/ . SWORDS: Mina Lee et al. (2021), A Benchmark for Lexical Substitution with Improved Data Coverage and Quality https://aclanthology.org/2021.naacl-main.345/ ; parsed development data https://github.com/p-lambda/swords . CC-BY-3.0-US https://creativecommons.org/licenses/by/3.0/us/ . Modified: lexical/source split, filtered judgments, numeric pairs only. No test split used.\n',encoding='utf-8')
if __name__=='__main__':main()
