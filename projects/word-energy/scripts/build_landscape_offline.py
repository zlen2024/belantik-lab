"""Build an offline explorer that loads exact v1 weights from a local folder."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "ui/landscape"
html = (UI / "index.html").read_text(encoding="utf-8")
model_script = (UI / "offline_model.js").read_text(encoding="utf-8")
worker_script = (UI / "retrieval.js").read_text(encoding="utf-8") + r'''
let cache = null, rows = 0;
self.onmessage = async event => {
    const {type,id,file,manifest,query}=event.data;
    try {
        if(type==='load') {
            if(file.size!==manifest.bytes || manifest.columns!==1348 || manifest.rows!==150000)
                throw Error('Retrieval cache shape mismatch');
            cache=new Float32Array(await file.arrayBuffer());
            rows=manifest.rows;
            self.postMessage({id,ready:true});
        } else if(type==='query') {
            if(!cache)throw Error('Retrieval cache has not loaded');
            const start=performance.now();
            const result=W2ERetrieval.rankAll(cache,rows,query,10);
            self.postMessage({id,...result,scan_ms:performance.now()-start});
        }
    } catch(e) { self.postMessage({id,error:e.message}); }
};
'''
html = html.replace(
    '<div class="message" id="message"',
    '<div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:14px">'
    '<button id="load-model" class="primary">Load v1 model folder</button>'
    '<input type="file" id="model-folder" webkitdirectory multiple hidden>'
    '<span class="small" id="load-message">Select models/word2energy-v1 once. Landscapes update automatically as you type.</span></div>'
    '<div class="message" id="message"',
)
html = html.replace("Up to 8 words<br>150,000-word vocabulary", "Live top-10 search<br>150,000-word vocabulary")
html = html.replace('value="king, queen, cat, dog, crown"', 'value="king"')
html = html.replace('placeholder="bank, river, money"', 'placeholder="Type one word for live top 10"')
html = html.replace('Words to compare', 'Search a word')
html = html.replace('Select models/word2energy-v1 once. Landscapes update automatically as you type.', 'Select models/word2energy-v1 once. Type one word for live top-10 retrieval.')
html = html.replace("Loading model weights…", "Load the v1 model folder to start live inference.")
html = html.replace("Local checkpoint · loading", "Offline · model not loaded")
html = html.replace("Local · v1 · ", "Offline · v1 · ")
html = html.replace("Local connection unavailable", "Offline · model not loaded")
html = html.replace("Outside the model vocabulary: ", "Outside the loaded vocabulary: ")
html = html.replace("fetch('/api/", "offlineFetch('/api/")
loader = r'''
let offlineModel = null;
let searchWorker = null, workerCounter=0, workerReady=false;
const pending = new Map();
function workerRequest(type,payload){
    return new Promise((resolve,reject)=>{
        const id=++workerCounter;
        pending.set(id,{resolve,reject});
        searchWorker.postMessage({type,id,...payload});
    });
}
function makeSearchWorker(){
    const blob=new Blob([RETRIEVAL_WORKER_SOURCE],{type:'text/javascript'});
    const url=URL.createObjectURL(blob);
    const worker=new Worker(url);
    URL.revokeObjectURL(url);
    worker.onmessage=({data})=>{const request=pending.get(data.id);if(request){pending.delete(data.id);data.error?request.reject(Error(data.error)):request.resolve(data)}};
    worker.onerror=event=>{for(const request of pending.values())request.reject(Error(event.message||'Search worker stopped'));pending.clear();workerReady=false};
    return worker;
}
const payloadResponse = (payload, ok=true) => Promise.resolve({ok,json:()=>Promise.resolve(payload)});
async function offlineFetch(path, options={}) {
    if (path==='/api/info') {
        return payloadResponse(offlineModel ? {vocab_size:offlineModel.vocab.length} : {}, !!offlineModel);
    }
    if (!offlineModel) return payloadResponse(path.startsWith('/api/suggest') ? [] : {error:'Load the v1 model folder first.'},false);
    if (path.startsWith('/api/suggest')) {
        const term = new URL(path,'https://offline.local').searchParams.get('q').toLowerCase();
        return payloadResponse(offlineModel.vocab.filter(w=>w.startsWith(term)).slice(0,8));
    }
    if (path==='/api/compare') {
        try {
            const words=JSON.parse(options.body).words;
            if(words.length===1&&offlineModel.has(words[0])){
                if(!workerReady)throw Error('Full-vocabulary cache is loading. Wait until search is ready.');
                const start=performance.now(), query=words[0];
                const scan=await workerRequest('query',{query:offlineModel.vocab.indexOf(query)});
                const ranked=W2EOffline.rankCandidates(offlineModel,query,scan.candidates.map(id=>offlineModel.vocab[id]),10);
                const data=W2EOffline.compare(offlineModel,[query,...ranked.map(row=>row.word)]);
                data.search={query,scanned:scan.scanned,scan_ms:scan.scan_ms,total_ms:performance.now()-start};
                return payloadResponse(data);
            }
            return payloadResponse(W2EOffline.compare(offlineModel,words));
        }
        catch (e) {return payloadResponse({error:e.message},false)}
    }
    return payloadResponse({error:'Unknown local operation'},false);
}
document.getElementById('load-model').onclick=()=>document.getElementById('model-folder').click();
document.getElementById('model-folder').onchange=async event=>{
    const message=document.getElementById('load-message');
    const files=Array.from(event.target.files);
    const weights=files.find(f=>f.name==='model.safetensors');
    const vocab=files.find(f=>f.name==='vocab.json');
    const cache=files.find(f=>f.name==='retrieval_cache.f32');
    const manifestFile=files.find(f=>f.name==='retrieval_cache.json');
    const configFile=files.find(f=>f.name==='config.json');
    if(!weights||!vocab||!cache||!manifestFile||!configFile){message.textContent='Choose the exact word2energy-v1 folder containing checkpoint and retrieval cache.';return}
    try{
        workerReady=false;
        if(searchWorker){searchWorker.terminate();for(const request of pending.values())request.reject(Error('Model reloaded'));pending.clear()}
        message.textContent='Loading 165 MB checkpoint into your browser…';
        const [buffer,words,manifest,config]=await Promise.all([weights.arrayBuffer(),vocab.text().then(JSON.parse),manifestFile.text().then(JSON.parse),configFile.text().then(JSON.parse)]);
        if(manifest.source_model_sha256!==config.model_sha256||manifest.source_vocab_sha256!==config.vocab_sha256)throw Error('Retrieval cache belongs to a different checkpoint.');
        offlineModel=W2EOffline.fullModel(buffer,words);
        message.textContent='Loading the 809 MB full-vocabulary retrieval cache…';
        searchWorker=makeSearchWorker();
        await workerRequest('load',{file:cache,manifest});
        workerReady=true;
        document.getElementById('status').textContent='Offline · v1 · '+words.length.toLocaleString()+' words';
        message.textContent='Full-vocabulary search ready. Type one word to find its top 10.';
        document.getElementById('load-model').textContent='Reload model folder';
        compare();
    }catch(e){message.textContent='Could not load model: '+e.message}
};
'''
# Keep the UI code and replace only its startup. The file-picker loads the real checkpoint.
html = html.replace("fetch('/api/", "offlineFetch('/api/")
html = html.replace("offlineFetch('/api/info').then(r=>r.json()).then(d=>{$('status').textContent='Offline · v1 · '+d.vocab_size.toLocaleString()+' words'}).catch(()=>{$('status').textContent='Offline · model not loaded'});compare();", "")
html = html.replace("<script>\n", "<script>\n"+model_script+"\n", 1)
html = html.replace("</script>", "const RETRIEVAL_WORKER_SOURCE="+json.dumps(worker_script)+";\n"+loader+"\n</script>", 1)
target = UI / "landscape_offline.html"
target.write_text(html, encoding="utf-8")
print(target)
