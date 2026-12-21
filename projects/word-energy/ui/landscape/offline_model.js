/* Offline Word2Energy v1 calculations. No HTTP service or external libraries. */
const W2EOffline = (() => {
  const BLOCKS = 21;
  const gray = Array.from({length: 8}, (_, n) => n ^ (n >> 1));
  const bits = gray.map(n => [2, 1, 0].map(j => (n >> j) & 1 ? 1 : -1));
  const states = bits.flatMap(y => bits.map(x => [...x, ...y]));
  const axis = bits.map(row => row.map(s => s === 1 ? '+' : '−').join(''));
  const logaddexp = (a, b) => Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
  const sum = values => values.reduce((a, b) => a + b, 0);
  const dot = (a, b) => sum(a.map((x, i) => x * b[i]));
  const reshape = a => Array.from({length: 8}, (_, i) => a.slice(8*i, 8*i+8));
  const logsumexp = a => {const m = Math.max(...a); return m + Math.log(sum(a.map(v => Math.exp(v-m))))};

  function wordStatistics(word, params) {
    const {visible_bias: h, selector_coupling: c, selector_bias: b} = params;
    const energy=[], negative_log_probability=[], probability=[], entropy=[], mode=[];
    const visible_mean=[], selector_mean=[], flat=[];
    for (let k=0;k<BLOCKS;k++) {
      const fields=Array.from(h.slice(6*k,6*k+6));
      const coupling=Array.from(c.slice(6*k,6*k+6));
      const cond=states.map(s=>b[k]+dot(coupling,s));
      const nfe=states.map((s,i)=>dot(fields,s)+logaddexp(cond[i],-cond[i]));
      const logZ=logsumexp(nfe), lp=nfe.map(v=>v-logZ), p=lp.map(Math.exp);
      const best=Math.max(...lp);
      energy.push(reshape(lp.map(v=>best-v)));
      negative_log_probability.push(reshape(lp.map(v=>-v)));
      probability.push(reshape(p)); flat.push(p);
      entropy.push(-sum(p.map((v,i)=>v*lp[i]))/Math.log(2));
      mode.push(lp.indexOf(best));
      for(let j=0;j<6;j++)visible_mean.push(sum(p.map((v,i)=>v*states[i][j])));
      selector_mean.push(sum(p.map((v,i)=>v*Math.tanh(cond[i]))));
    }
    const free=Array.from(h.slice(126,128));
    visible_mean.push(...free.map(Math.tanh));
    const free_prob=free.map(x=>[-1,1].map(s=>Math.exp(s*x-logaddexp(x,-x))));
    return {word,energy,negative_log_probability,probability,entropy,mode,
            visible_mean,selector_mean,flat,free_prob};
  }

  function blockDistance(p,q) {
    return -Math.log(Math.max(1e-300,Math.min(1,sum(p.map((v,i)=>Math.sqrt(v*q[i]))))));
  }

  function rankCandidates(model, query, candidateWords, k=10) {
    const anchor=wordStatistics(query,model.parameters(query));
    return candidateWords.filter(word=>word!==query).map(word=>{
      const other=wordStatistics(word,model.parameters(word));
      const distance=sum(anchor.flat.map((p,i)=>blockDistance(p,other.flat[i])))+
        sum(anchor.free_prob.map((p,i)=>blockDistance(p,other.free_prob[i])));
      return {word,distance};
    }).sort((a,b)=>a.distance-b.distance||a.word.localeCompare(b.word)).slice(0,k);
  }

  function compare(model, words) {
    const known=words.filter(w=>model.has(w));
    const missing=words.filter(w=>!model.has(w));
    if(!known.length)throw Error("None of those words are loaded. Load the full model folder to use all 150,000 words.");
    const stats=known.map(w=>wordStatistics(w,model.parameters(w)));
    const distance=stats.map(()=>stats.map(()=>0));
    const variation=Array(BLOCKS).fill(0);
    for(let i=0;i<stats.length;i++)for(let j=i+1;j<stats.length;j++){
      let d=0;
      for(let k=0;k<BLOCKS;k++){const v=blockDistance(stats[i].flat[k],stats[j].flat[k]);d+=v;variation[k]+=2*v;}
      for(let k=0;k<2;k++)d+=blockDistance(stats[i].free_prob[k],stats[j].free_prob[k]);
      distance[i][j]=distance[j][i]=d;
    }
    const denom=Math.max(1,stats.length*(stats.length-1));
    const block_variation=variation.map(v=>v/denom);
    return {words:stats.map(({flat,free_prob,...rest})=>rest),distance,
      hellinger:distance.map(row=>row.map(v=>Math.sqrt(-Math.expm1(-v)))),
      block_variation,recommended_block:block_variation.indexOf(Math.max(...block_variation)),
      states:reshape(states),axis_labels:axis,missing};
  }

  function demoModel(entries) {
    const vocab=Object.keys(entries);
    return {vocab,has:w=>Object.hasOwn(entries,w),parameters:w=>entries[w]};
  }

  function fullModel(buffer, vocab) {
    if(!Array.isArray(vocab)||vocab.length!==150000)throw Error("Expected v1 vocab.json with 150,000 entries.");
    const view=new DataView(buffer);
    const headerLength=Number(view.getBigUint64(0,true));
    if(!Number.isSafeInteger(headerLength)||headerLength<1||headerLength>buffer.byteLength-8)throw Error("Invalid Safetensors header.");
    const header=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,headerLength)));
    const offset=8+headerLength;
    const arrays={};
    for(const [name,cols] of Object.entries({visible_bias:128,selector_bias:21,selector_coupling:126})){
      const item=header[name];
      if(!item||item.dtype!=='F32'||item.shape[0]!==vocab.length||item.shape.slice(1).reduce((a,b)=>a*b,1)!==cols)
        throw Error("Unexpected v1 tensor: "+name);
      const [start,end]=item.data_offsets;
      if(end-start!==vocab.length*cols*4||offset+end>buffer.byteLength)throw Error("Invalid tensor length: "+name);
      arrays[name]={cols,data:new Float32Array(buffer,offset+start,vocab.length*cols)};
    }
    const idx=new Map(vocab.map((word,i)=>[word,i]));
    return {vocab,has:w=>idx.has(w), parameters:w=>{
      const i=idx.get(w);
      return Object.fromEntries(Object.entries(arrays).map(([name,{cols,data}])=>[name,data.subarray(i*cols,(i+1)*cols)]));
    }};
  }

  return {compare,rankCandidates,wordStatistics,demoModel,fullModel};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=W2EOffline;
