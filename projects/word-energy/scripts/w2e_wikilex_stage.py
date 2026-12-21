"""Local Wiktionary lexical relation split. Historical identities only used for exclusion."""
from collections import defaultdict,Counter
from pathlib import Path
import hashlib,json,re,sys
import numpy as np
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from word_energy.w2e import big,ising_ensemble as E
from w2e_lexical_stage import Families,norm,single,variants
D=ROOT/'data/wiktionary_lexical';OUT=ROOT/'experiments/w2e/wikilex_v1';INIT=ROOT/'experiments/w2e/e1_rank_v1/exact_selected.npz'
PRIOR=ROOT/'experiments/w2e/lexical_v1/lexical_pairs.npz';INIT_SHA='b2cda48a19e00d39c10a9c11c8b7129b65b840fa092f08893fad6f893fc7f5e2';PRIOR_SHA='9fd70d960e56e425d642af018b552531cd63e5c694b80ec27fe5175f33565217'
HASHES={'linkages_en.parquet':'3127849d15372864244968e244074a3cb9a03de13441c369e6cfc1e8f0e66eb9','senses_en.parquet':'d5239bdccd012b933f0cdf0272cfb7a3415f007a9d61ee63dbeecac11ee806db','entries_en.parquet':'cd06482660d994af2da0ec04b59ec6a18e66e68a1e93c531d7fd255e1e90166a'}
CONTENT={'noun','verb','adj','adv'};BAD={'obsolete','archaic','nonstandard','misspelling','erroneous','dated','historical','eye-dialect','nonstandard-spelling'}
REL={'synonym','antonym','hypernym','hyponym','coordinate_term'}


def hashkey(x):return hashlib.sha256(('wikilex-v1|'+x).encode()).hexdigest()
def key(a,b):return (min(a,b),max(a,b))
def array(pairs):return np.asarray(sorted(pairs),np.int32).reshape(-1,2)
def bad(tags):return bool(BAD.intersection(tags or []))


def main():
    if E.sha(INIT)!=INIT_SHA or E.sha(PRIOR)!=PRIOR_SHA or any(E.sha(D/k)!=v for k,v in HASHES.items()):raise RuntimeError('Source hash mismatch')
    with np.load(INIT,allow_pickle=False) as f:ids=f['ids']
    with np.load(PRIOR,allow_pickle=False) as f:prior_allowed=f['fit_allowed'];prior_eval=f['eval_allowed'];prior_fit=f['fit_pos']
    vocab,_,panel=big.load_panel();idx={vocab[i]:j for j,i in enumerate(ids)};forbidden={norm(w) for p in panel for w in [p['anchor'],*p['gold_orig']]}
    family=Families();words=set(idx)|forbidden
    # Entry-level content POS only for compiled vocabulary. Explicit alias metadata spans OOV bridges.
    entries={}
    for batch in pq.ParquetFile(D/'entries_en.parquet').iter_batches(columns=['entry_id','word','pos','lang_code']):
        for r in batch.to_pylist():
            w=norm(r['word'])
            if r['lang_code']=='en' and w in idx and r['pos'] in CONTENT:entries[r['entry_id']]=(w,r['pos'])
    good_sense=set();good_entry=set();word_pos=defaultdict(set);alias_count=0
    for batch in pq.ParquetFile(D/'senses_en.parquet').iter_batches(columns=['entry_id','word','sense_idx','lang_code','form_of','alt_of','tags']):
        for r in batch.to_pylist():
            if r['lang_code']!='en':continue
            w=norm(r['word']);forms=[norm(x) for x in (r['form_of'],r['alt_of']) if x]
            for v in forms:
                if w and v:family.join(w,v);words.update((w,v));alias_count+=1
            eid=r['entry_id']
            if eid in entries and not forms and not bad(r['tags']):
                good_entry.add(eid);good_sense.add((eid,r['sense_idx']));word_pos[entries[eid][0]].add(entries[eid][1])
    for w in sorted(words):
        if single(w):
            for v in variants(w)&words:family.join(w,v)
    old_block={vocab[ids[i]] for i in np.flatnonzero(~prior_allowed)}
    old_historical={vocab[ids[i]] for i in np.flatnonzero(~prior_eval)}
    historical_families={family.root(w) for w in forbidden|old_historical};blocked_families=historical_families|{family.root(w) for w in old_block}
    roots=[family.root(vocab[i]) for i in ids];root_ids={g:j for j,g in enumerate(sorted(set(roots)))};fid=np.asarray([root_ids[g] for g in roots],np.int32)
    excluded=np.asarray([g in historical_families for g in roots],bool);blocked=np.asarray([g in blocked_families for g in roots],bool)
    prior_fit_families={int(fid[i]) for i in np.unique(prior_fit)}
    # Raw family-level synonyms and conflicting relation veto BEFORE quality filtering.
    raw_syn=set();raw_conflict=set();direct_syn=set();direct_ant=set();direct_other=set();stats=Counter()
    cols=['entry_id','lang_code','source_word','target_word','sense_idx','relation','tags']
    for batch in pq.ParquetFile(D/'linkages_en.parquet').iter_batches(columns=cols):
        for r in batch.to_pylist():
            rel=r['relation'];stats['raw_'+str(rel)]+=1
            if r['lang_code']!='en' or rel not in REL:continue
            a,b=norm(r['source_word']),norm(r['target_word']);ga,gb=family.root(a),family.root(b)
            if ga not in root_ids or gb not in root_ids or ga==gb:continue
            gp=key(root_ids[ga],root_ids[gb])
            (raw_syn if rel=='synonym' else raw_conflict).add(gp)
            if a not in idx or b not in idx or not single(a) or not single(b) or bad(r['tags']):continue
            x,y=idx[a],idx[b];eid=r['entry_id']
            if blocked[x] or blocked[y] or eid not in good_entry or entries[eid][1] not in word_pos[b]:continue
            if r['sense_idx'] is not None and (eid,r['sense_idx']) not in good_sense:continue
            pair=(x,y)
            (direct_syn if rel=='synonym' else direct_ant if rel=='antonym' else direct_other).add(pair)
    clean_syn={p for p in direct_syn if key(fid[p[0]],fid[p[1]]) not in raw_conflict}
    clean_ant={key(*p) for p in direct_ant if key(fid[p[0]],fid[p[1]]) not in raw_syn}
    clean_other={key(*p) for p in direct_other if key(fid[p[0]],fid[p[1]]) not in raw_syn};clean_other-=clean_ant
    synpair={key(*p) for p in clean_syn};positives=defaultdict(dict)
    for a,b in synpair:
        w=1. if (a,b) in clean_syn and (b,a) in clean_syn else .5
        positives[a][b]=w;positives[b][a]=w
    # Fresh lexical validation: reserve one anchor per family and all clean endpoint families.
    # Avoid all old FIT lexical endpoint families on anchor and positive endpoints.
    candidates=[a for a,bs in positives.items() if fid[a] not in prior_fit_families and not any(fid[b] in prior_fit_families for b in bs)]
    candidates.sort(key=lambda a:(hashkey('validation|'+roots[a]),vocab[ids[a]]));val_anchors=[];seen=set()
    for a in candidates:
        if fid[a] in seen:continue
        val_anchors.append(a);seen.add(fid[a])
        if len(val_anchors)==512:break
    val_pos={(a,b) for a in val_anchors for b in positives[a]};reserved={fid[i] for a,b in val_pos for i in (a,b)}
    fit_allowed=np.asarray([not blocked[i] and fid[i] not in reserved for i in range(len(ids))],bool)
    fit_pos={(a,b):w for a,bs in positives.items() if fit_allowed[a] for b,w in bs.items() if fit_allowed[b]}
    fit_ant={p for p in clean_ant if fit_allowed[p[0]] and fit_allowed[p[1]]};fit_other={p for p in clean_other if fit_allowed[p[0]] and fit_allowed[p[1]]}
    valid_families=set(fid[fit_allowed]);weak={p for p in raw_syn if p[0] in valid_families and p[1] in valid_families}
    val_ids={i for a,b in val_pos for i in (a,b)};fit_ids={i for a,b in set(fit_pos)|fit_ant|fit_other for i in (a,b)}
    assert not fit_ids&val_ids and not any(blocked[i] for i in fit_ids|val_ids)
    assert not {fid[i] for i in fit_ids}&{fid[i] for i in val_ids}
    assert not {fid[i] for i in val_ids}&prior_fit_families
    assert all(key(fid[a],fid[b]) not in raw_syn for a,b in fit_ant|fit_other)
    if len(val_anchors)<200 or len(fit_pos)<20000:raise RuntimeError('Insufficient clean split')
    p=array(fit_pos);weights=np.asarray([fit_pos[tuple(x)] for x in p],np.float32)
    OUT.mkdir(parents=True,exist_ok=True);stage=OUT/'wikilex_pairs.npz'
    np.savez(stage,fit_pos=p,fit_weight=weights,fit_ant=array(fit_ant),fit_other=array(fit_other),weak_family=array(weak),family_ids=fid,
             fit_allowed=fit_allowed,eval_allowed=~blocked,val_anchors=np.asarray(val_anchors,np.int32),val_pos=array(val_pos))
    counts=np.bincount(fid);result={'source':'jake-anto/wiktionary','revision':'4952b37aa5e8259eccd4b06a60c45a4d316efcaa','license':'CC-BY-SA-4.0','source_hashes':HASHES,
        'initial_sha256':INIT_SHA,'stage_sha256':E.sha(stage),'raw_counts':dict(stats),'alias_links':alias_count,'largest_vocab_family':int(counts.max()),
        'historical_excluded_rows':int(excluded.sum()),'historical_and_prior_val_excluded':int(blocked.sum()),'clean_undirected_synonyms':len(synpair),
        'clean_reciprocal':sum((a,b) in clean_syn and (b,a) in clean_syn for a,b in synpair),'reserved_val_families':len(reserved),'fit_allowed':int(fit_allowed.sum()),
        'fit_anchors':len({a for a,b in fit_pos}),'fit_directed_positives':len(fit_pos),'fit_antonym_pairs':len(fit_ant),'fit_relative_pairs':len(fit_other),'weak_family_vetoes':len(weak),
        'val_anchors':len(val_anchors),'val_directed_positives':len(val_pos),'fit_val_endpoint_overlap':0,'fit_val_family_overlap':0,'historical_label_overlap':0,
        'prior_fit_family_overlap_val':0,'scope':'dictionary lexical labels; family-separated within same source; historical identities only used as exclusions; no historical gold pairs exported'}
    (OUT/'manifest.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    (OUT/'attribution.txt').write_text('English Wiktionary contributors, English Wiktionary dump 2026-07-06, CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ ; data extracted by Wiktextract (Tatu Ylonen, LREC 2022 https://github.com/tatuylonen/wiktextract), structured release jake-anto/wiktionary pinned revision 4952b37aa5e8259eccd4b06a60c45a4d316efcaa https://huggingface.co/datasets/jake-anto/wiktionary . Modified via sense/POS filtering, relation conflict vetoes, lexical-family exclusion and numeric pair conversion. Attribution retained. Derived relation artifact CC BY-SA 4.0. No historical gold pairs included.\n',encoding='utf-8')
if __name__=='__main__':main()


