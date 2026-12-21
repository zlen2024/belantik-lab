/* Exhaustive scan of cached square-root marginal distributions. */
const W2ERetrieval = (() => {
  const ROW = 1348, BLOCKS = 21, WIDTH = 64;
  function rankAll(cache, n, query, k=10) {
    if(cache.length!==n*ROW || query<0 || query>=n)throw Error("Invalid retrieval cache or word ID");
    const qbase=query*ROW, values=new Float64Array(n);
    const best=[];
    for(let i=0;i<n;i++){
      if(i===query){values[i]=Infinity;continue}
      const base=i*ROW;
      let d=0;
      for(let b=0;b<BLOCKS;b++){
        let p=0, x=base+b*WIDTH, q=qbase+b*WIDTH;
        for(let j=0;j<WIDTH;j+=8){
          p+=cache[x+j]*cache[q+j]+cache[x+j+1]*cache[q+j+1]+
             cache[x+j+2]*cache[q+j+2]+cache[x+j+3]*cache[q+j+3]+
             cache[x+j+4]*cache[q+j+4]+cache[x+j+5]*cache[q+j+5]+
             cache[x+j+6]*cache[q+j+6]+cache[x+j+7]*cache[q+j+7];
        }
        d-=Math.log(Math.max(1e-300,Math.min(1,p)));
      }
      for(let j=1344;j<1348;j+=2){
        const p=cache[base+j]*cache[qbase+j]+cache[base+j+1]*cache[qbase+j+1];
        d-=Math.log(Math.max(1e-300,Math.min(1,p)));
      }
      values[i]=d;
      if(best.length<k||d<best[best.length-1].distance){
        let pos=best.length;
        while(pos>0&&d<best[pos-1].distance)pos--;
        best.splice(pos,0,{id:i,distance:d});
        if(best.length>k)best.pop();
      }
    }
    const threshold=best[Math.min(k-1,best.length-1)].distance + .0001;
    const candidates=[];
    for(let i=0;i<n;i++)if(values[i]<=threshold)candidates.push(i);
    return {candidates,top:best,scanned:n-1};
  }
  return {rankAll};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=W2ERetrieval;
