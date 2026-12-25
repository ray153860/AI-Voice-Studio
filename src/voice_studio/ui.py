PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>AI Voice Studio</title><style>
:root{color-scheme:dark;font:15px system-ui;background:#0d1017;color:#edf1f7}body{max-width:1050px;margin:32px auto;padding:0 20px}header{display:flex;align-items:end;justify-content:space-between}h1{margin:0;font-size:30px}small,.muted{color:#9da9ba}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px;margin-top:22px}section{background:#171d29;border:1px solid #293247;border-radius:12px;padding:20px}input,select,button{box-sizing:border-box;margin:5px 0;padding:9px;border-radius:7px;border:1px solid #3b465d;background:#10151f;color:#edf1f7}input{width:100%}button{background:#6dd5ae;color:#07120e;border:0;font-weight:700;cursor:pointer}pre{white-space:pre-wrap;word-break:break-word;background:#0e131c;padding:12px;border-radius:8px;min-height:42px}.badge{display:inline-block;padding:3px 7px;border-radius:20px;background:#293247;margin:3px}audio{width:100%;margin-top:10px}</style></head>
<body><header><div><h1>AI Voice Studio <small>V0.1</small></h1><div class="muted">本地音声工作流 · 能力状态如实标记</div></div><button onclick="refresh()">刷新状态</button></header>
<main class="grid">
<section><h2>项目</h2><input id="projectName" placeholder="项目名称"><button onclick="createProject()">创建项目</button><pre id="projects">加载中…</pre></section>
<section><h2>项目输出</h2><select id="outputProject"><option value="">请选择项目</option></select><button onclick="loadProjectOutputs()">查看项目输出</button><div id="projectOutputs" class="muted">选择项目后集中查看成品和分轨</div><audio id="projectOutputPlayer" controls hidden></audio></section>
<section><h2>项目音频素材</h2><select id="assetProject"><option value="">请选择项目</option></select><input id="assetFile" type="file" accept="audio/*"><input id="assetRights" placeholder="权利说明（如：本人录制）"><button onclick="importAudioAsset()">导入项目音频</button><button onclick="loadAudioAssets()">查看项目素材</button><div id="audioAssets" class="muted">素材会校验、登记摘要和权利说明，不会提交到源码仓库</div><audio id="assetPlayer" controls hidden></audio></section>
<section><h2>音频处理</h2><select id="audioProject" onchange="loadAudioAssetOptions()"><option value="">不关联项目</option></select><select id="audioAsset"><option value="">或选择项目素材</option></select><input id="audioFile" type="file" accept="audio/*"><button onclick="runAudio()">校验并标准化 WAV</button><pre id="audioResult">上传新文件，或选择同一项目中已登记的音频素材</pre><audio id="player" controls hidden></audio></section>
<section><h2>AI 念话</h2><select id="ttsProject" onchange="loadTtsAssetOptions()"><option value="">不关联项目</option></select><label>生成语言<select id="ttsLanguage"><option value="zh">中文</option><option value="en">英语</option></select></label>
<label>语速倍率<input id="ttsSpeed" type="number" min="0.5" max="2" step="0.05" value="1"></label>
<label>随机种子<input type="number" id="ttsSeed" min="0" max="2147483647" step="1" placeholder="留空自动生成，重试沿用"></label>
<textarea id="ttsText" placeholder="输入生成文本" style="width:100%;min-height:80px"></textarea><label>参考录音语言<select id="ttsPromptLanguage"><option value="zh">中文</option><option value="en">英语</option></select></label><select id="ttsAsset"><option value="">或选择项目参考音频</option></select><input id="ttsReference" type="file" accept="audio/*"><input id="ttsPrompt" placeholder="参考音频对应文本（可选）"><button id="ttsSubmit" onclick="runTts()">提交 GPT-SoVITS 任务</button><pre id="ttsResult">请选择 3 至 10 秒的授权录音，参考语言需与录音一致。需配置 GPT-SoVITS v2。</pre><audio id="ttsPlayer" controls hidden></audio><a id="ttsDownload" download hidden>下载 WAV</a></section>
<section><h2>RVC 音色转换</h2><select id="rvcProject" onchange="loadRvcAssetOptions()"><option value="">不关联项目</option></select><select id="rvcAsset"><option value="">或选择项目素材</option></select><input id="rvcInput" type="file" accept="audio/*"><select id="rvcModel"><option value="">请选择 RVC 模型</option></select><select id="rvcIndex"><option value="">不使用索引</option></select><input id="rvcPitch" type="number" value="0" placeholder="移调半音"><button onclick="runRvc()">提交 Applio RVC 任务</button><pre id="rvcResult">上传新文件或复用同项目素材；真实推理仍需要外部 Applio 环境</pre><audio id="rvcPlayer" controls hidden></audio></section>
<section><h2>AI 翻唱预设</h2><select id="coverProject" onchange="loadCoverAssetOptions()"><option value="">不关联项目</option></select><select id="coverAsset"><option value="">或选择项目素材</option></select><input id="coverSong" type="file" accept="audio/*"><select id="coverModel"><option value="">请选择 RVC 模型</option></select><select id="coverIndex"><option value="">不使用索引</option></select><input id="coverPitch" type="number" value="0" placeholder="移调半音"><input id="coverChunk" type="number" value="0" min="0" step="1" placeholder="分块秒数；0 表示关闭"><input id="coverOverlap" type="number" value="1" min="0.01" step="0.1" placeholder="重叠秒数"><button onclick="runCover()">运行翻唱预设工作流</button><pre id="coverResult">上传新歌曲或复用同项目素材 → 分离 → RVC → 客观质量比较 → 混合</pre><audio id="coverPlayer" controls hidden></audio></section>
<section><h2>人声/伴奏分离</h2><select id="separationProject" onchange="loadSeparationAssetOptions()"><option value="">不关联项目</option></select><select id="separationAsset"><option value="">或选择项目素材</option></select><input id="separationInput" type="file" accept="audio/*"><select id="separationModel"><option value="htdemucs">htdemucs</option><option value="htdemucs_ft">htdemucs_ft</option></select><button onclick="runSeparation()">提交 Demucs 任务</button><pre id="separationResult">上传新歌曲或复用同项目素材；真实分离仍需要外部 Demucs 环境</pre></section>
<section><h2>人声与伴奏混合</h2><select id="mixProject" onchange="loadMixAssets();loadStemJobs()"><option value="">不关联项目</option></select><label>输入来源<select id="stemJob" onchange="selectStems()"><option value="">分别选择两轨</option></select></label>
<div id="stemPreview" hidden>
  <label>人声试听<audio id="stemVoice" preload="none" controls></audio></label>
  <label>伴奏试听<audio id="stemBacking" preload="none" controls></audio></label>
</div>
<div id="individualTracks"><label>人声<select id="mixVoiceAsset"><option value="">上传人声或选择项目素材</option></select><input id="mixVocals" type="file" accept="audio/*"></label><label>伴奏<select id="mixBackingAsset"><option value="">上传伴奏或选择项目素材</option></select><input id="mixAccompaniment" type="file" accept="audio/*"></label></div><input id="mixVocalGain" type="number" value="0" step="0.5" placeholder="人声增益 dB"><input id="mixAccompanimentGain" type="number" value="0" step="0.5" placeholder="伴奏增益 dB"><button onclick="runMix()">对齐并混合</button><pre id="mixResult">等待任务</pre><audio id="mixPlayer" controls hidden></audio></section>
<section><h2>原创演唱</h2><select id="singingProject"><option value="">不关联项目</option></select><input id="midiFile" type="file" accept=".mid,.midi"><button onclick="inspectMidi()">解析 MIDI</button><textarea id="singingLyrics" placeholder="歌词；中文按单字、拉音用 -，英文按空格分词" style="width:100%;min-height:70px"></textarea><button onclick="alignSinging()">对齐歌词与 MIDI</button><button onclick="createDsDraft()">生成 DS 草稿</button><pre id="midiResult">可验证 BPM、音符、时长、休止和歌词音节对齐；DS 草稿仍需按目标模型字典完成音素化</pre><input id="singingDs" type="file" accept=".ds"><button onclick="validateSingingDs()">校验 DS 文件</button><input id="singingExperiment" placeholder="DiffSinger 实验/模型名称"><input id="singingSpeaker" placeholder="说话人名称（可选）"><input id="singingKey" type="number" value="0" placeholder="移调半音"><button onclick="runSinging()">提交 DiffSinger 任务</button><pre id="singingResult">DS 校验不等于目标模型兼容或真实推理成功；提交任务仍需要外部 DiffSinger 环境和合法唱声模型</pre><audio id="singingPlayer" controls hidden></audio></section>
<section><h2>音频质量筛查</h2><input id="qualityFile" type="file" accept="audio/*"><button onclick="analyzeQuality()">分析客观指标</button><pre id="qualityResult">检查峰值、削波、静音占比、内部静音段和采样突变；不能替代试听</pre></section>
<section><h2>处理前后比较</h2><input id="compareBefore" type="file" accept="audio/*"><input id="compareAfter" type="file" accept="audio/*"><button onclick="compareQuality()">比较客观指标</button><div id="gapReview"></div><audio id="gapPlayer" controls hidden></audio><pre id="compareResult">差值只描述信号变化，不自动判断听感优劣</pre></section>
<section><h2>RVC 训练</h2><select id="trainingProject"><option value="">不关联项目</option></select><input id="datasetName" placeholder="数据集名称"><input id="datasetLicense" placeholder="数据授权/许可证（必填）"><input id="datasetFiles" type="file" accept="audio/*" multiple><button onclick="importDataset()">登记训练音频</button><pre id="datasets">尚未登记数据集</pre><select id="trainingDataset"><option value="">请选择训练数据集</option></select><input id="trainingModel" placeholder="模型名称（英文/数字/下划线/连字符）"><input id="trainingEpochs" type="number" value="200" min="1"><input id="trainingBatch" type="number" value="4" min="1"><button onclick="runTraining()">提交 RVC 训练任务</button><pre id="trainingResult">需要配置外部 Applio 环境；当前真实训练未验证</pre></section>
<section><h2>模型登记</h2><select id="modelType"><option value="rvc">RVC</option><option value="gpt-sovits">GPT-SoVITS</option><option value="singing">唱声模型</option></select><input id="modelLicense" placeholder="模型许可证/授权说明（必填）"><input id="modelSource" placeholder="来源 URL"><input id="modelFile" type="file"><button onclick="registerModel()">登记模型文件</button><pre id="models">加载中…</pre></section>
<section><h2>任务控制</h2><input id="jobControlId" placeholder="任务 ID"><button onclick="retryJob()">重新执行任务</button><button onclick="cancelJob()">取消任务</button><pre id="jobControlResult">当前全部工作流任务均支持按原始参数重新执行；缺失输入、模型或引擎时会明确提示</pre></section>
<section><h2>能力状态</h2><div id="capabilities">加载中…</div><h2>最近任务</h2><select id="jobsProject" onchange="refresh()"><option value="">全部项目</option></select><pre id="jobs">加载中…</pre></section>
</main><script>
const show=(id,value)=>document.getElementById(id).textContent=typeof value==='string'?value:JSON.stringify(value,null,2);
async function json(url,options){const r=await fetch(url,options);const data=await r.json();if(!r.ok)throw new Error(data.detail||r.statusText);return data}
function fillProjects(select,projects){const selected=select.value;select.replaceChildren(new Option('不关联项目',''),...projects.map(project=>new Option(project.name,project.id)));select.value=projects.some(project=>project.id===selected)?selected:''}
function fillResources(select,items,emptyLabel){const selected=select.value;select.replaceChildren(new Option(emptyLabel,''),...items.map(item=>new Option(item.name,item.id)));select.value=items.some(item=>item.id===selected)?selected:''}
async function refresh(){try{const jobProject=jobsProject.value;const jobsUrl=jobProject?`/api/jobs?project_id=${encodeURIComponent(jobProject)}`:'/api/jobs';const [p,m,d,j,c]=await Promise.all([json('/api/projects'),json('/api/models'),json('/api/datasets'),json(jobsUrl),json('/api/capabilities')]);show('projects',p);show('models',m);show('datasets',d);show('jobs',j);fillProjects(outputProject,p);outputProject.firstElementChild.textContent='请选择项目';fillProjects(assetProject,p);assetProject.firstElementChild.textContent='请选择项目';fillProjects(audioProject,p);fillProjects(ttsProject,p);fillProjects(rvcProject,p);fillProjects(coverProject,p);fillProjects(separationProject,p);fillProjects(singingProject,p);fillProjects(trainingProject,p);fillProjects(mixProject,p);loadStemJobs();fillProjects(jobsProject,p);jobsProject.firstElementChild.textContent='全部项目';const rvcModels=m.filter(model=>model.type==='rvc'&&model.name.toLowerCase().endsWith('.pth'));const rvcIndexes=m.filter(model=>model.type==='rvc'&&model.name.toLowerCase().endsWith('.index'));fillResources(rvcModel,rvcModels,'请选择 RVC 模型');fillResources(coverModel,rvcModels,'请选择 RVC 模型');fillResources(rvcIndex,rvcIndexes,'不使用索引');fillResources(coverIndex,rvcIndexes,'不使用索引');fillResources(trainingDataset,d,'请选择训练数据集');const box=document.getElementById('capabilities');box.replaceChildren(...Object.entries(c).map(([k,v])=>{const e=document.createElement('div');e.className='badge';e.textContent=`${k}: ${v}`;return e}))}catch(e){show('jobs',e.message)}}
async function createProject(){try{await json('/api/projects',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:projectName.value})});projectName.value='';refresh()}catch(e){show('projects',e.message)}}
async function loadProjectOutputs(){if(!outputProject.value)return show('projectOutputs','请选择项目');try{const outputs=await json('/api/projects/'+encodeURIComponent(outputProject.value)+'/outputs');const box=document.getElementById('projectOutputs');if(!outputs.length)return show('projectOutputs','该项目暂时没有可下载输出');box.replaceChildren(...outputs.map(item=>{const row=document.createElement('div');const link=document.createElement('a');link.href=item.url;link.download='';link.textContent=`${item.job_type} · ${item.label}`;const play=document.createElement('button');play.textContent='试听';play.onclick=()=>{projectOutputPlayer.src=item.url;projectOutputPlayer.hidden=false;projectOutputPlayer.play()};row.append(link,' ',play);return row}))}catch(e){show('projectOutputs',e.message)}}
async function importAudioAsset(){if(!assetProject.value)return show('audioAssets','请选择项目');if(!assetFile.files[0])return show('audioAssets','请选择音频文件');const d=new FormData();d.append('project_id',assetProject.value);d.append('rights_note',assetRights.value);d.append('file',assetFile.files[0]);try{await json('/api/audio-assets',{method:'POST',body:d});assetFile.value='';loadAudioAssets()}catch(e){show('audioAssets',e.message)}}
async function loadAudioAssets(){if(!assetProject.value)return show('audioAssets','请选择项目');try{const assets=await json('/api/audio-assets?project_id='+encodeURIComponent(assetProject.value));const box=document.getElementById('audioAssets');if(!assets.length)return show('audioAssets','该项目暂时没有音频素材');box.replaceChildren(...assets.map(item=>{const row=document.createElement('div');const link=document.createElement('a');link.href=item.url;link.download=item.name;link.textContent=`${item.name} · ${item.metadata.sample_rate} Hz · ${item.rights_note}`;const play=document.createElement('button');play.textContent='试听';play.onclick=()=>{assetPlayer.src=item.url;assetPlayer.hidden=false;assetPlayer.play()};row.append(link,' ',play);return row}))}catch(e){show('audioAssets',e.message)}}
async function loadAudioAssetOptions(){if(!audioProject.value)return fillResources(audioAsset,[],'或选择项目素材');try{fillResources(audioAsset,await json('/api/audio-assets?project_id='+encodeURIComponent(audioProject.value)),'或选择项目素材')}catch(e){show('audioResult',e.message)}}
async function runAudio(){const uploaded=audioFile.files[0];if(Boolean(uploaded)===Boolean(audioAsset.value))return show('audioResult','请上传一个新文件，或选择一个项目素材（二选一）');const d=new FormData();if(uploaded)d.append('file',uploaded);if(audioAsset.value)d.append('asset_id',audioAsset.value);d.append('project_id',audioProject.value);try{const job=await json('/api/workflow/audio',{method:'POST',body:d});show('audioResult',job);poll(job.id)}catch(e){show('audioResult',e.message)}}
async function poll(id){const timer=setInterval(async()=>{try{const job=await json('/api/jobs/'+id);show('audioResult',job);if(['completed','failed','cancelled'].includes(job.status)){clearInterval(timer);if(job.output){player.src=job.output;player.hidden=false}refresh()}}catch(e){clearInterval(timer);show('audioResult',e.message)}},400)}
async function loadTtsAssetOptions(){if(!ttsProject.value)return fillResources(ttsAsset,[],'或选择项目参考音频');try{fillResources(ttsAsset,await json('/api/audio-assets?project_id='+encodeURIComponent(ttsProject.value)),'或选择项目参考音频')}catch(e){show('ttsResult',e.message)}}
async function runTts(){
  const uploaded=ttsReference.files[0];
  if(!ttsText.value.trim())return show('ttsResult','请输入生成文本');
  if(Boolean(uploaded)===Boolean(ttsAsset.value))return show('ttsResult','请上传一个参考音频，或选择一个项目素材（二选一）');
  if(!ttsSpeed.value||!ttsSpeed.reportValidity())return show('ttsResult','语速范围为 0.5 至 2 倍');
  const d=new FormData();
  d.append('text',ttsText.value);
  d.append('text_lang',ttsLanguage.value);
  d.append('prompt_lang',ttsPromptLanguage.value);
  d.append('speed_factor',ttsSpeed.value);
  if(!ttsSeed.reportValidity())return;
  if(ttsSeed.value)d.append('seed',ttsSeed.value);
  d.append('prompt_text',ttsPrompt.value);
  d.append('project_id',ttsProject.value);
  if(uploaded)d.append('reference_audio',uploaded);
  else d.append('asset_id',ttsAsset.value);
  ttsPlayer.pause();
  ttsPlayer.removeAttribute('src');
  ttsPlayer.load();
  ttsPlayer.hidden=true;
  ttsDownload.hidden=true;
  ttsDownload.removeAttribute('href');
  ttsSubmit.disabled=true;
  show('ttsResult','正在提交…');
  try{
    const job=await json('/api/workflow/tts',{method:'POST',body:d});
    await pollTts(job.id);
  }catch(e){show('ttsResult',e.message)}
  finally{ttsSubmit.disabled=false}
}
async function pollTts(id){
  while(true){
    const job=await json('/api/jobs/'+encodeURIComponent(id));
    if(['completed','failed','cancelled'].includes(job.status)){
      if(job.status==='completed'&&job.output){
        ttsPlayer.src=job.output;
        ttsPlayer.hidden=false;
        ttsDownload.href=job.output;
        ttsDownload.hidden=false;
        show('ttsResult','合成完成 · '+job.result.sample_rate+' Hz · '+Number(job.result.duration).toFixed(2)+' 秒 · 种子 '+job.result.seed+' · '+id);
      }else show('ttsResult',(job.error||'任务已取消')+' · '+id);
      refresh();
      return;
    }
    show('ttsResult',(job.status==='queued'?'排队中':'正在合成')+' · '+id);
    await new Promise(resolve=>setTimeout(resolve,600));
  }
}
async function loadRvcAssetOptions(){if(!rvcProject.value)return fillResources(rvcAsset,[],'或选择项目素材');try{fillResources(rvcAsset,await json('/api/audio-assets?project_id='+encodeURIComponent(rvcProject.value)),'或选择项目素材')}catch(e){show('rvcResult',e.message)}}
async function runRvc(){const uploaded=rvcInput.files[0];if(Boolean(uploaded)===Boolean(rvcAsset.value))return show('rvcResult','请上传一个新文件，或选择一个项目素材（二选一）');const d=new FormData();if(uploaded)d.append('input_audio',uploaded);if(rvcAsset.value)d.append('asset_id',rvcAsset.value);d.append('model_id',rvcModel.value);d.append('index_model_id',rvcIndex.value);d.append('pitch',rvcPitch.value);d.append('project_id',rvcProject.value);try{const job=await json('/api/workflow/voice-conversion',{method:'POST',body:d});show('rvcResult',job);pollRvc(job.id)}catch(e){show('rvcResult',e.message)}}
async function pollRvc(id){const timer=setInterval(async()=>{try{const job=await json('/api/jobs/'+id);show('rvcResult',job);if(['completed','failed','cancelled'].includes(job.status)){clearInterval(timer);if(job.output){rvcPlayer.src=job.output;rvcPlayer.hidden=false}refresh()}}catch(e){clearInterval(timer);show('rvcResult',e.message)}},400)}
async function loadCoverAssetOptions(){if(!coverProject.value)return fillResources(coverAsset,[],'或选择项目素材');try{fillResources(coverAsset,await json('/api/audio-assets?project_id='+encodeURIComponent(coverProject.value)),'或选择项目素材')}catch(e){show('coverResult',e.message)}}
async function runCover(){const uploaded=coverSong.files[0];if(Boolean(uploaded)===Boolean(coverAsset.value))return show('coverResult','请上传一个新文件，或选择一个项目素材（二选一）');const d=new FormData();if(uploaded)d.append('song',uploaded);if(coverAsset.value)d.append('asset_id',coverAsset.value);d.append('model_id',coverModel.value);d.append('index_model_id',coverIndex.value);d.append('pitch',coverPitch.value);d.append('chunk_seconds',coverChunk.value);d.append('overlap_seconds',coverOverlap.value);d.append('project_id',coverProject.value);try{const job=await json('/api/workflow/cover',{method:'POST',body:d});show('coverResult',job);pollSimple(job.id,'coverResult',coverPlayer)}catch(e){show('coverResult',e.message)}}
async function loadSeparationAssetOptions(){if(!separationProject.value)return fillResources(separationAsset,[],'或选择项目素材');try{fillResources(separationAsset,await json('/api/audio-assets?project_id='+encodeURIComponent(separationProject.value)),'或选择项目素材')}catch(e){show('separationResult',e.message)}}
async function runSeparation(){const uploaded=separationInput.files[0];if(Boolean(uploaded)===Boolean(separationAsset.value))return show('separationResult','请上传一个新文件，或选择一个项目素材（二选一）');const d=new FormData();if(uploaded)d.append('input_audio',uploaded);if(separationAsset.value)d.append('asset_id',separationAsset.value);d.append('model',separationModel.value);d.append('project_id',separationProject.value);try{const job=await json('/api/workflow/separate',{method:'POST',body:d});show('separationResult',job);pollSimple(job.id,'separationResult')}catch(e){show('separationResult',e.message)}}
async function loadMixAssets(){
  const project=mixProject.value;
  const populate=items=>{
    fillResources(mixVoiceAsset,items,'上传人声或选择项目素材');
    fillResources(mixBackingAsset,items,'上传伴奏或选择项目素材');
  };
  populate([]);
  if(!project)return;
  try{
    const items=await json('/api/audio-assets?project_id='+encodeURIComponent(project));
    if(project===mixProject.value)populate(items);
  }catch(e){if(project===mixProject.value)show('mixResult',e.message)}
}
let stemVersion=0;
function selectStems(){
  const option=stemJob.selectedOptions[0];
  const linked=Boolean(stemJob.value);
  individualTracks.hidden=linked;
  stemPreview.hidden=!linked;
  for(const [player,key] of [[stemVoice,'vocals'],[stemBacking,'accompaniment']]){
    player.pause();
    player.removeAttribute('src');
    if(linked)player.src=option.dataset[key];
    player.load();
  }
}
async function loadStemJobs(){
  const project=mixProject.value;
  const version=++stemVersion;
  if(stemJob.dataset.project!==project){
    stemJob.replaceChildren(new Option('分别选择两轨',''));
    stemJob.dataset.project=project;
    selectStems();
  }
  try{
    const recent=await json('/api/jobs?project_id='+encodeURIComponent(project));
    if(version!==stemVersion||project!==mixProject.value)return;
    const choices=[new Option('分别选择两轨','')];
    for(const job of recent){
      if(job.type!=='vocal_separation'||job.status!=='completed'||(job.project_id||'')!==project)continue;
      const a=job.artifacts;
      if(!a?.vocals?.startsWith('/api/outputs/')||!a.accompaniment?.startsWith('/api/outputs/'))continue;
      const option=new Option('复用分轨 · '+job.input+' · '+job.id.slice(0,8),job.id);
      option.dataset.vocals=a.vocals;
      option.dataset.accompaniment=a.accompaniment;
      choices.push(option);
    }
    const selected=stemJob.value;
    stemJob.replaceChildren(...choices);
    if(choices.some(o=>o.value===selected))stemJob.value=selected;
    if(selected&&!stemJob.value)selectStems();
  }catch(e){if(version===stemVersion)show('mixResult',e.message)}
}
async function runMix(){
  const d=new FormData();
  if(stemJob.value)d.append('separation_job_id',stemJob.value);
  else for(const [role,file,asset,label] of [
    ['vocals',mixVocals.files[0],mixVoiceAsset.value,'人声'],
    ['accompaniment',mixAccompaniment.files[0],mixBackingAsset.value,'伴奏']
  ]){
    if(Boolean(file)===Boolean(asset))return show('mixResult',label+'请在上传文件和项目素材中选择一项');
    if(file)d.append(role,file);
    else d.append(role+'_asset_id',asset);
  }
  d.append('vocal_gain_db',mixVocalGain.value);d.append('accompaniment_gain_db',mixAccompanimentGain.value);d.append('project_id',mixProject.value);try{const job=await json('/api/workflow/mix',{method:'POST',body:d});show('mixResult',job);pollSimple(job.id,'mixResult',mixPlayer)}catch(e){show('mixResult',e.message)}}
async function pollSimple(id,resultId,audioElement){const timer=setInterval(async()=>{try{const job=await json('/api/jobs/'+id);show(resultId,job);if(['completed','failed','cancelled'].includes(job.status)){clearInterval(timer);if(audioElement&&job.output){audioElement.src=job.output;audioElement.hidden=false}refresh()}}catch(e){clearInterval(timer);show(resultId,e.message)}},400)}
async function inspectMidi(){if(!midiFile.files[0])return show('midiResult','请选择 MIDI 文件');const d=new FormData();d.append('file',midiFile.files[0]);try{show('midiResult',await json('/api/midi/inspect',{method:'POST',body:d}))}catch(e){show('midiResult',e.message)}}
async function alignSinging(){if(!midiFile.files[0])return show('midiResult','请选择 MIDI 文件');const d=new FormData();d.append('midi_file',midiFile.files[0]);d.append('lyrics',singingLyrics.value);try{show('midiResult',await json('/api/singing/align',{method:'POST',body:d}))}catch(e){show('midiResult',e.message)}}
async function createDsDraft(){if(!midiFile.files[0])return show('midiResult','请选择 MIDI 文件');const d=new FormData();d.append('midi_file',midiFile.files[0]);d.append('lyrics',singingLyrics.value);try{const result=await json('/api/singing/ds-draft',{method:'POST',body:d});show('midiResult',result);const blob=new Blob([JSON.stringify(result.segments,null,2)],{type:'application/json'});const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download=midiFile.files[0].name.replace(/\\.(mid|midi)$/i,'')+'.draft.ds';link.click();URL.revokeObjectURL(link.href)}catch(e){show('midiResult',e.message)}}
async function validateSingingDs(){if(!singingDs.files[0])return show('singingResult','请选择 DiffSinger DS 文件');const d=new FormData();d.append('ds_file',singingDs.files[0]);try{show('singingResult',await json('/api/singing/ds-validate',{method:'POST',body:d}))}catch(e){show('singingResult',e.message)}}
async function runSinging(){if(!singingDs.files[0])return show('singingResult','请选择 DiffSinger DS 文件');const d=new FormData();d.append('ds_file',singingDs.files[0]);d.append('experiment',singingExperiment.value);d.append('speaker',singingSpeaker.value);d.append('key',singingKey.value);d.append('project_id',singingProject.value);try{const job=await json('/api/workflow/singing',{method:'POST',body:d});show('singingResult',job);pollSimple(job.id,'singingResult',singingPlayer)}catch(e){show('singingResult',e.message)}}
async function analyzeQuality(){if(!qualityFile.files[0])return show('qualityResult','请选择音频文件');const d=new FormData();d.append('file',qualityFile.files[0]);try{show('qualityResult',await json('/api/audio/analyze',{method:'POST',body:d}))}catch(e){show('qualityResult',e.message)}}
let comparisonVersion=0;
function clearReview(){
  comparisonVersion++;
  show('compareResult','请选择处理前后两个音频');
  gapReview.replaceChildren();
  gapPlayer.pause();
  if(gapPlayer.src)URL.revokeObjectURL(gapPlayer.src);
  gapPlayer.removeAttribute('src');
  gapPlayer.hidden=true;
}
compareBefore.addEventListener('change',clearReview);
compareAfter.addEventListener('change',clearReview);
async function compareQuality(){
  clearReview();
  const version=comparisonVersion;
  const before=compareBefore.files[0],after=compareAfter.files[0];
  if(!before||!after)return show('compareResult','请选择处理前后两个音频');
  const d=new FormData();
  d.append('before',before);
  d.append('after',after);
  show('compareResult','正在对比…');
  try{
    const report=await json('/api/audio/compare',{method:'POST',body:d});
    if(version!==comparisonVersion)return;
    show('compareResult',report);
    const gaps=report.new_silence;
    gapReview.textContent='疑似新增静音 '+gaps.count+' 处，时长变化 '+report.duration_delta_ms+' ms。请确认两轨起点一致。最多显示前 100 处。';
    for(const gap of gaps.segments){
      const row=document.createElement('div');
      row.textContent=gap.start_ms+' – '+gap.end_ms+' ms ';
      for(const [label,file] of [['听原声',before],['听处理后',after]]){
        const button=document.createElement('button');
        button.textContent=label;
        button.onclick=()=>{
          gapPlayer.pause();
          if(gapPlayer.src)URL.revokeObjectURL(gapPlayer.src);
          gapPlayer.src=URL.createObjectURL(file);
          gapPlayer.hidden=false;
          gapPlayer.currentTime=Math.max(0,gap.start_ms/1000-0.5);
          gapPlayer.play().catch(e=>{if(e.name!=='AbortError')button.textContent='请用支持此格式的播放器试听'});
        };
        row.append(button);
      }
      gapReview.append(row);
    }
  }catch(e){if(version===comparisonVersion)show('compareResult',e.message)}
}
async function importDataset(){if(!datasetFiles.files.length)return show('datasets','请选择授权训练音频');const d=new FormData();d.append('name',datasetName.value);d.append('license_name',datasetLicense.value);for(const file of datasetFiles.files)d.append('files',file);try{const result=await json('/api/datasets',{method:'POST',body:d});trainingDataset.value=result.id;show('datasets',result);refresh()}catch(e){show('datasets',e.message)}}
async function runTraining(){const d=new FormData();d.append('dataset_id',trainingDataset.value);d.append('model_name',trainingModel.value);d.append('total_epoch',trainingEpochs.value);d.append('batch_size',trainingBatch.value);d.append('project_id',trainingProject.value);try{const job=await json('/api/workflow/train-rvc',{method:'POST',body:d});show('trainingResult',job);pollSimple(job.id,'trainingResult')}catch(e){show('trainingResult',e.message)}}
async function registerModel(){const d=new FormData();d.append('model_type',modelType.value);d.append('license_name',modelLicense.value);d.append('source_url',modelSource.value);if(!modelFile.files[0])return show('models','请选择模型文件');d.append('file',modelFile.files[0]);try{const m=await json('/api/models',{method:'POST',body:d});show('models',m);refresh()}catch(e){show('models',e.message)}}
async function retryJob(){if(!jobControlId.value.trim())return show('jobControlResult','请输入任务 ID');try{const job=await json('/api/jobs/'+encodeURIComponent(jobControlId.value.trim())+'/retry',{method:'POST'});show('jobControlResult',job);jobControlId.value=job.id;refresh()}catch(e){show('jobControlResult',e.message)}}
async function cancelJob(){if(!jobControlId.value.trim())return show('jobControlResult','请输入任务 ID');try{show('jobControlResult',await json('/api/jobs/'+encodeURIComponent(jobControlId.value.trim())+'/cancel',{method:'POST'}));refresh()}catch(e){show('jobControlResult',e.message)}}
refresh();
</script></body></html>"""
