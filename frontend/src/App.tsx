import { useEffect, useState } from 'react'

import { NavLink, Route, Routes, useLocation, useNavigate } from 'react-router-dom'

import { Activity, ArrowDownToLine, ArrowRight, BedDouble, CircleHelp, Clock3, Database, FileImage, FileVideo2, FlaskConical, Gauge, Info, Layers3, Menu, Moon, MoonStar, PanelLeftClose, PanelLeftOpen, Play, ScanLine, ShieldCheck, Sparkles, Sun, UploadCloud, Video, Waves } from 'lucide-react'

import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

import { createPairJob, createSummary, createThermalJob, createVideoJob, csvUrl, getJob, getResult, health, imageAnalysis, JobStatus, models, VideoResult } from './services/api'



type ImageResult = { facts: Record<string, any>; posture: string; confidence: number; probabilities: Record<string,number>; image: {width:number;height:number}; original_image:string; pose_image:string; pose_landmarks: Array<{index:number;name:string;x:number;y:number;z:number;visibility:number|null;presence:number|null;usable_for_drawing:boolean}>; diagnostics:Record<string,any>; night_enhancement_enabled_for_pose_only:boolean }

type PairResult = { paired:boolean; rgb:VideoResult; thermal:Record<string,any>; pairing:Record<string,any>[]; offset_seconds:number; tolerance_seconds:number; matched_count:number; unmatched_count:number; max_abs_residual_seconds:number|null }



const nav = [

  { label:'Overview', path:'/', icon:BedDouble },

  { label:'Image analysis', path:'/image', icon:FileImage, group:'ANALYZE' },

  { label:'Video analysis', path:'/video', icon:FileVideo2 },

  { label:'RGB + thermal', path:'/paired', icon:Layers3 },

  { label:'Results', path:'/results', icon:Activity },

  { label:'Models & data', path:'/models', icon:Database, group:'RESEARCH' },

  { label:'About', path:'/about', icon:CircleHelp },

]



function Shell({children}:{children:React.ReactNode}) {

  const [collapsed,setCollapsed]=useState(false), [mobile,setMobile]=useState(false), [light,setLight]=useState(false)

  const location=useLocation()

  useEffect(()=>setMobile(false),[location.pathname])

  useEffect(()=>{document.documentElement.dataset.theme=light?'light':'dark'},[light])

  return <div className={`app-shell ${light?'light':''}`}>

    {mobile&&<button className="mobile-scrim" aria-label="Close menu" onClick={()=>setMobile(false)} />}

    <aside className={`sidebar ${collapsed?'collapsed':''} ${mobile?'mobile-open':''}`}>

      <div className="brand"><div className="brand-icon"><MoonStar size={21}/></div>{!collapsed&&<div className="brand-copy"><b>SleepGuardian<span>·AI</span></b><small>RESEARCH WORKSPACE</small></div>}<button className="collapse-btn" onClick={()=>setCollapsed(v=>!v)} aria-label="Collapse sidebar">{collapsed?<PanelLeftOpen size={17}/>:<PanelLeftClose size={17}/>}</button></div>

      <div className="nav-scroll"><p className="nav-caption">WORKSPACE</p>{nav.map(item=><div key={item.path}>{item.group&&<p className="nav-caption group-caption">{item.group}</p>}<NavLink to={item.path} end={item.path==='/'} className={({isActive})=>`nav-item ${isActive?'active':''}`} title={collapsed?item.label:undefined}><item.icon size={17}/>{!collapsed&&<span>{item.label}</span>}{item.path==='/video'&&!collapsed&&<span className="nav-indicator"/>}</NavLink></div>)}</div>

      {!collapsed&&<div className="sidebar-bottom"><div className="privacy-box"><div className="privacy-icon"><ShieldCheck size={18}/></div><div><b>Research use only</b><p>Model estimates and movement candidates need human review.</p></div></div><div className="sidebar-foot"><span className="online-dot"/> Local processing · No diagnosis</div></div>}

    </aside>

    <main className="main-area">

      <header className="topbar"><button className="mobile-menu" onClick={()=>setMobile(true)} aria-label="Open navigation"><Menu size={20}/></button><div className="breadcrumbs"><span>SleepGuardian·AI</span><span className="crumb-slash">/</span><b>{nav.find(x=>x.path===location.pathname)?.label||'Overview'}</b></div><div className="top-actions"><span className="local-badge"><span className="online-dot"/>Local analysis</span><button className="theme-toggle" onClick={()=>setLight(x=>!x)} aria-label="Switch color theme">{light?<Moon size={16}/>:<Sun size={16}/>}<span>{light?'Dark':'Light'} mode</span></button><div className="avatar">SG</div></div></header>

      <div className="page-wrap">{children}</div>

      <footer className="app-footer"><span>SleepGuardian·AI <i>Research prototype</i></span><span>Not a medical device · No apnea diagnosis or clinical sleep-quality score</span></footer>

    </main>

  </div>

}



function PageHeading({eyebrow,title,desc,icon:Icon}:{eyebrow:string;title:string;desc:string;icon:any}) {return <div className="page-heading"><div className="heading-icon"><Icon size={19}/></div><div><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p className="muted">{desc}</p></div></div>}

function Notice({children,tone='info'}:{children:React.ReactNode;tone?:'info'|'warn'}) {return <div className={`notice ${tone}`}><Info size={17}/><span>{children}</span></div>}

function Dropzone({label,accept,onChange,file}:{label:string;accept:string;onChange:(f:File|undefined)=>void;file?:File}) {return <label className="dropzone"><input type="file" accept={accept} onChange={e=>onChange(e.target.files?.[0])}/><div className="drop-icon"><UploadCloud size={22}/></div><b>{file?file.name:label}</b><span>{file?`${(file.size/1048576).toFixed(1)} MB selected`:'Drop a file here or browse · processed locally'}</span><small>{accept.toUpperCase().replaceAll(',',' · ')} · Upload limits apply</small></label>}

function Metric({label,value,detail,icon:Icon}:{label:string;value:string|number;detail?:string;icon:any}) {return <div className="metric-card"><div className="metric-top"><span>{label}</span><div className="metric-icon"><Icon size={16}/></div></div><strong>{value}</strong>{detail&&<small>{detail}</small>}</div>}



function Overview() {

  const [system,setSystem]=useState<any>(null),[error,setError]=useState('')

  useEffect(()=>{health().then(setSystem).catch(e=>setError(e.message))},[])

  const go=useNavigate()

  return <><section className="hero"><div className="hero-copy"><p className="eyebrow"><span className="online-dot"/> NIGHT VIDEO · POSTURE RESEARCH</p><h1>Spend less time<br/><em>searching the night.</em></h1><p>Review sampled sleep-posture footage with timelines, transitions, and movement candidates that help focus human review.</p><div className="hero-actions"><button className="btn-primary" onClick={()=>go('/video')}><Play size={16} fill="currentColor"/> Analyze a video</button><button className="btn-secondary" onClick={()=>go('/image')}>Analyze an image <ArrowRight size={15}/></button></div></div><div className="hero-visual"><div className="orbit orbit-one"/><div className="orbit orbit-two"/><div className="moon-art"><MoonStar size={56}/></div><div className="hero-caption"><span className="pulse"/> {system?.status==='ok'?'Analysis service ready':'Connecting to local API'}</div></div><div className="hero-index">01 <span>/ 07</span></div></section>

  {error&&<Notice tone="warn">API connection unavailable: {error}. Start the FastAPI service to analyze files.</Notice>}

  <div className="section-row"><div><p className="eyebrow">RESEARCH WORKSPACE</p><h2>Choose an analysis workflow</h2></div><span className="muted">Results appear after an actual analysis</span></div>

  <div className="workflow-grid">

    {[{title:'Image posture',text:'Estimate one of three supported positions and inspect pose landmarks.',tag:'JPEG · PNG',icon:FileImage,path:'/image',n:'01'},{title:'Night video',text:'Scan sampled frames, review posture periods, transitions and movement candidates.',tag:'MP4 · AVI · MOV',icon:Video,path:'/video',n:'02'},{title:'RGB + thermal',text:'Review RGB inference separately from thermal frame matching.',tag:'PAIRED REVIEW',icon:Layers3,path:'/paired',n:'03'}].map(item=><button key={item.path} className="workflow-card" onClick={()=>go(item.path)}><div className="workflow-top"><div className="workflow-icon"><item.icon size={19}/></div><span>{item.n}</span></div><h3>{item.title}</h3><p>{item.text}</p><div className="workflow-bottom"><span>{item.tag}</span><ArrowRight size={16}/></div></button>)}

  </div>

  <div className="overview-lower"><section className="card lower-card"><div className="card-heading"><div><p className="eyebrow">ACTIVE MODEL</p><h3>Posture classifier</h3></div><span className="status-pill"><span className="online-dot"/> Connected</span></div><div className="model-inline"><div className="model-symbol"><ScanLine size={22}/></div><div><b>ResNet18 · 3 posture classes</b><p>Supine · Left Side · Right Side</p></div><button className="icon-link" onClick={()=>go('/models')}><ArrowRight size={17}/></button></div><div className="thin-rule"/><div className="mini-note"><FlaskConical size={15}/> Research prototype · relative, uncalibrated scores</div></section><section className="card lower-card"><div className="card-heading"><div><p className="eyebrow">DATA HANDLING</p><h3>Local by design</h3></div><div className="metric-icon"><ShieldCheck size={17}/></div></div><p className="lower-copy">Image and video processing stays on this machine. Optional summaries send only aggregate, non-identifying metrics to the configured AI provider.</p><div className="mini-note"><ShieldCheck size={15}/> Source media and file paths stay local</div></section></div>

  <Notice>Posture estimates are not clinically validated. Movement and torso-motion outputs are review candidates; this application does not diagnose apnea or rate sleep quality.</Notice></>

}



function PoseLandmarkDetails({landmarks}:{landmarks:ImageResult['pose_landmarks']}) {const [open,setOpen]=useState(false);const usable=landmarks.filter(point=>point.usable_for_drawing);return <div className="pose-details"><button className="btn-secondary" onClick={()=>setOpen(value=>!value)} aria-expanded={open}>{open?'Hide':'View'} detected landmark details ({usable.length}/{landmarks.length})</button>{open&&(landmarks.length?<div className="table-scroll"><table className="data-table"><thead><tr><th>Landmark</th><th>Normalized x</th><th>Normalized y</th><th>Visibility</th><th>Used in overlay</th></tr></thead><tbody>{landmarks.map(point=><tr key={point.index}><td>{point.name.replaceAll('_',' ')}</td><td>{point.x.toFixed(3)}</td><td>{point.y.toFixed(3)}</td><td>{point.visibility==null?'Unavailable':`${(point.visibility*100).toFixed(0)}%`}</td><td>{point.usable_for_drawing?'Yes':'Below threshold'}</td></tr>)}</tbody></table></div>:<p className="muted">No pose landmarks were returned for this image.</p>)}</div>}

function imageResultCsv(result:ImageResult) {
  const fields = {...result.facts, pose_diagnostics: JSON.stringify(result.diagnostics), pose_landmarks: JSON.stringify(result.pose_landmarks)}
  return ['field,value', ...Object.entries(fields).map(([key,value]) => [key, String(value ?? '')].map(item => '"' + item.replaceAll('"','""') + '"').join(','))].join('\n')
}

function ImagePage({onResult}:{onResult:(r:ImageResult|null)=>void}) {

  const [file,setFile]=useState<File>(),[preview,setPreview]=useState(''),[enhance,setEnhance]=useState(true),[loading,setLoading]=useState(false),[result,setResult]=useState<ImageResult|null>(null),[error,setError]=useState(''),[summaryError,setSummaryError]=useState(''),[summary,setSummary]=useState(''),[summaryLoading,setSummaryLoading]=useState(false)

  useEffect(()=>{if(!file){setPreview('');return} const url=URL.createObjectURL(file);setPreview(url);return()=>URL.revokeObjectURL(url)},[file])

  function changeFile(next?:File){setFile(next);setResult(null);setSummary('');setSummaryError('');setError('');onResult(null)}

  async function run(){if(!file)return;setLoading(true);setError('');setSummary('');setSummaryError('');setResult(null);onResult(null);try{const data=await imageAnalysis(file,enhance);setResult(data);onResult(data)}catch(e){setError((e as Error).message)}finally{setLoading(false)}}

  async function summarize(){if(!result)return;setSummaryLoading(true);setSummary('');setSummaryError('');try{setSummary((await createSummary(result.facts)).summary)}catch(e){setSummaryError((e as Error).message)}finally{setSummaryLoading(false)}}

  return <><PageHeading eyebrow="ANALYZE · STILL FRAME" title="Image analysis" desc="Estimate posture in one frame and compare the classifier output with pose evidence." icon={FileImage}/><div className="analysis-layout"><section className="card upload-card"><div className="card-heading"><div><h3>Image input</h3><p className="muted">JPG or PNG · up to 15 MB</p></div><span className="step-chip">STEP 01</span></div><Dropzone label="Choose an image to review" accept="image/jpeg,image/png" file={file} onChange={changeFile}/>{preview&&<div className="preview-frame"><img src={preview} alt="Selected image preview"/></div>}<label className="check-row"><input type="checkbox" checked={enhance} onChange={e=>{setEnhance(e.target.checked);setResult(null);setSummary('');setSummaryError('');onResult(null)}}/><span><b>Enhance dark image for pose overlay</b><small>Enhancement applies only to MediaPipe skeleton visualization.</small></span></label><button className="btn-primary full" disabled={!file||loading} onClick={run}>{loading?<><span className="spinner"/> Analyzing imageâ€¦</>:<><ScanLine size={16}/> Run posture analysis</>}</button>{error&&<p className="error-text">{error}</p>}</section>

  <section className="result-column">{result?<><div className="card result-card"><div className="result-top"><div><p className="eyebrow">POSTURE ESTIMATE</p><h2>{result.posture}</h2><p className="muted">Relative model score · not calibrated</p></div><div className="confidence-ring" style={{'--score':`${result.confidence*100}%`} as React.CSSProperties}><b>{(result.confidence*100).toFixed(1)}<small>%</small></b></div></div><div className="class-scores">{Object.entries(result.probabilities).map(([key,value])=><div key={key} className="score-row"><span>{key}</span><div><i style={{width:`${Math.max(0,Math.min(100,value*100))}%`}}/></div><b>{(value*100).toFixed(1)}%</b></div>)}</div><div className="image-compare"><figure><img src={result.original_image} alt="Original input"/><figcaption>Original</figcaption></figure><figure><img src={result.pose_image} alt="Image with detected pose skeleton"/><figcaption>Pose evidence · {result.diagnostics.skeleton_status}</figcaption></figure></div><div className="diagnostic-strip"><span><b>{result.image.width} × {result.image.height}</b><small>image dimensions</small></span><span><b>{result.diagnostics.people_detected}</b><small>pose candidates detected</small></span><span><b>{result.diagnostics.usable_landmarks}/{result.diagnostics.returned_landmarks}</b><small>usable landmarks</small></span><span><b>{result.diagnostics.rendered_connections}</b><small>visible connections</small></span>{result.diagnostics.mean_visibility!=null&&<span><b>{(result.diagnostics.mean_visibility*100).toFixed(0)}%</b><small>mean landmark visibility</small></span>}</div>{result.diagnostics.pose_error&&<p className="error-text">{result.diagnostics.pose_error}</p>}<p className="chart-caption">Landmark visibility is the pose model’s estimate that a point is visible; it is not a medical measurement. Coordinates are normalized to this image. Multiple candidates are resolved by landmark quality and should be reviewed.</p><PoseLandmarkDetails landmarks={result.pose_landmarks||[]}/></div>

  <div className="split-panels"><div className="card compact-card"><h3>Movement candidates</h3><p className="muted">Not available from a single image.</p></div><div className="card compact-card"><h3>Respiratory motion</h3><p className="muted">Not available from a single image.</p></div></div><div className="card summary-card"><div className="card-heading"><div><p className="eyebrow">OPTIONAL EXPLANATION</p><h3>AI-generated summary</h3></div><Sparkles size={17} className="text-cyan"/></div><p className="muted">Uses the latest structured analysis only; no source image or filename is sent.</p>{summary&&<div className="summary-text">{summary}</div>}{summaryError&&<p className="error-text">{summaryError}</p>}<button className="btn-secondary" disabled={summaryLoading} onClick={summarize}>{summaryLoading?<span className="spinner"/>:<Sparkles size={15}/>} {summaryLoading?'Generatingâ€¦':'Generate summary'}</button>{result&&<a className="csv-link" href={`data:text/csv;charset=utf-8,${encodeURIComponent(imageResultCsv(result))}`} download="sleepguardian_image_result.csv"><ArrowDownToLine size={15}/> Download image result CSV</a>}</div></>:<div className="card empty-result"><div className="empty-orbit"><ScanLine size={26}/></div><h3>Your result will appear here</h3><p>Upload a JPEG or PNG, then run the existing posture classifier to see its estimate and pose evidence.</p><span className="muted">No sample or placeholder results are shown</span></div>}</section></div></>

}



function useAnalysisJob() {

  const [job,setJob]=useState<JobStatus|null>(null),[result,setResult]=useState<any>(null),[error,setError]=useState(''),[starting,setStarting]=useState(false)

  async function run(start:()=>Promise<{job_id:string}>) {setStarting(true);setError('');setResult(null);setJob(null);try{const created=await start();let active=true;while(active){const state=await getJob(created.job_id);setJob(state);if(state.status==='completed'){setResult(await getResult(created.job_id));active=false}else if(state.status==='failed'){setError(state.error||'Analysis failed');active=false}else await new Promise(r=>setTimeout(r,1100))}}catch(e){setError((e as Error).message)}finally{setStarting(false)}}

  return {job,result,error,starting,run,setError}

}



function VideoPage({onResult}:{onResult:(id:string,r:VideoResult)=>void}) {

 const [file,setFile]=useState<File>(),[seconds,setSeconds]=useState(2),[url,setUrl]=useState('');const task=useAnalysisJob()

 useEffect(()=>{if(!file){setUrl('');return}const u=URL.createObjectURL(file);setUrl(u);return()=>URL.revokeObjectURL(u)},[file])

 const start=()=>task.run(()=>createVideoJob(file!,seconds))

 useEffect(()=>{if(task.job?.status==='completed'&&task.result)onResult(task.job.id,task.result)},[task.job?.status,task.result])

 return <><PageHeading eyebrow="ANALYZE · SAMPLED RECORDING" title="Video analysis" desc="Review posture periods, confirmed transitions, and movement candidates from sampled night video." icon={Video}/><Notice>Only sampled RGB frames are classified. Movement and torso-motion values are image-derived review candidates, not physiological measurements.</Notice><div className="analysis-layout"><section className="card upload-card"><div className="card-heading"><div><h3>Recording input</h3><p className="muted">MP4 · AVI · MOV · up to 200 MB</p></div><span className="step-chip">STEP 01</span></div><Dropzone label="Choose a nighttime video" accept="video/mp4,video/avi,video/quicktime,.avi" file={file} onChange={setFile}/>{url&&<video className="video-preview" controls src={url}/>}<div className="form-field"><div className="field-label"><b>Sampling interval</b><span>{seconds.toFixed(1)} sec</span></div><input type="range" min="0.1" max="4" step="0.1" value={seconds} onChange={e=>setSeconds(Number(e.target.value))}/><small>Frames are sampled from source timestamps; processing limits follow the existing configuration.</small></div><button className="btn-primary full" disabled={!file||task.starting} onClick={start}>{task.starting?<><span className="spinner"/> Processing videoâ€¦</>:<><Play size={16} fill="currentColor"/> Analyze sampled video</>}</button>{task.job&&<JobProgress job={task.job}/ >}{task.error&&<p className="error-text">{task.error}</p>}</section><section className="result-column">{task.result?<><VideoResults result={task.result} jobId={task.job?.id||''}/><SummaryPanel facts={task.result.summary_facts}/></>:<div className="card empty-result"><div className="empty-orbit"><Activity size={26}/></div><h3>Analysis workspace</h3><p>After processing, review real frame records, distributions, transitions, candidate events, representative images and exports.</p></div>}</section></div></>

}



function JobProgress({job}:{job:JobStatus}) {return <div className="job-progress"><div><span>{job.message}</span><b>{Math.round(job.progress*100)}%</b></div><div className="progress-track"><i style={{width:`${job.progress*100}%`}}/></div></div>}



function VideoResults({result,jobId}:{result:VideoResult;jobId:string}) {

 const distribution=Object.entries(result.posture_distribution||{}).map(([name,count])=>({name,count}))

 const postureOrder=['Supine','Left Side','Right Side']

 const timeline=result.frame_results.map(row=>{const posture=row.confirmed_posture||row.posture;return {time:Number(row.elapsed_seconds??row.timestamp_seconds??row.timestamp??0),posture,postureCode:postureOrder.indexOf(posture)}})

 const durationData=result.posture_periods.reduce((acc:any,row:any)=>{if(typeof row.posture==='string'&&Number.isFinite(Number(row.duration_seconds))){const item=acc.find((x:any)=>x.name===row.posture);if(item)item.seconds+=Number(row.duration_seconds);else acc.push({name:row.posture,seconds:Number(row.duration_seconds)})}return acc},[])

 const score=result.score||{}

 return <><div className="result-metrics"><Metric label="Sampled frames" value={result.metadata.sampled_frames||0} icon={ScanLine}/><Metric label="Posture transitions" value={result.confirmed_transitions.length} icon={Activity}/><Metric label="Movement candidates" value={result.movement_events.length} icon={Waves}/></div><div className="card chart-card"><div className="card-heading"><div><p className="eyebrow">OBSERVED POSTURE</p><h3>Sampled posture timeline</h3></div><span className="muted">Observed samples only</span></div><div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><LineChart data={timeline}><CartesianGrid stroke="rgba(148,163,184,.12)" vertical={false}/><XAxis dataKey="time" tickFormatter={v=>Number(v).toFixed(0)+'s'} stroke="#7c8aa1" fontSize={11}/><YAxis type="number" domain={[-0.4,2.4]} ticks={[0,1,2]} tickFormatter={v=>postureOrder[v]||''} width={78} stroke="#7c8aa1" fontSize={9}/><Tooltip contentStyle={{background:'#111c2e',border:'1px solid #29364a',borderRadius:12,color:'#f8fafc'}} labelFormatter={v=>'Elapsed '+Number(v).toFixed(2)+' s'} formatter={(_value:any,_name:any,p:any)=>[p.payload.posture,'Posture']}/><Line type="stepAfter" dataKey="postureCode" stroke="#38bdf8" strokeWidth={2.5} dot={false} connectNulls={false}/></LineChart></ResponsiveContainer></div><p className="chart-caption">Confidence is a relative model score; posture labels reflect existing temporal confirmation.</p></div><div className="split-panels"><div className="card compact-card"><div className="card-heading"><h3>Posture distribution</h3><span className="muted">sample counts</span></div>{distribution.length?distribution.map(item=><div className="distribution-row" key={item.name}><span>{item.name}</span><b>{item.count}</b></div>):<p className="muted">No classified posture samples.</p>}{durationData.length>0&&<div className="duration-chart"><p className="table-note">Observed duration · sampled periods only</p><ResponsiveContainer width="100%" height={125}><BarChart data={durationData}><CartesianGrid stroke="rgba(148,163,184,.12)" vertical={false}/><XAxis dataKey="name" stroke="#7c8aa1" fontSize={8}/><YAxis stroke="#7c8aa1" fontSize={8} unit="s"/><Tooltip contentStyle={{background:"#111c2e",border:"1px solid #29364a",borderRadius:12,color:"#f8fafc"}} formatter={(value:any)=>[Number(value).toFixed(1)+" s","Observed"]}/><Bar dataKey="seconds" fill="#38bdf8" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer></div>}</div><div className="card compact-card"><div className="card-heading"><h3>Research score components</h3><Gauge size={17} className="text-cyan"/></div><div className="score-number">{score.score??'â€”'}<small>/100</small></div><div className="score-components">{['movement_penalty','posture_penalty','respiratory_penalty'].map(k=><span key={k}>{k.replace('_penalty','').replace('_',' ')} <b>âˆ’{score[k]??0}</b></span>)}</div><p className="chart-caption">{score.disclaimer||'A transparent research heuristic, not a clinical sleep-quality measure.'}</p></div></div><div className="split-panels"><DataTable title="Confirmed transitions" rows={result.confirmed_transitions} empty="No confirmed transitions were recorded."/><DataTable title="Movement candidates" rows={result.movement_events} empty="No movement candidates were returned."/><DataTable title="Respiratory-motion candidates" rows={result.respiratory_events} empty="No respiratory-motion candidates were returned." note="Image-derived torso-motion proxy; not measured respiration or apnea confirmation."/><DataTable title="Frame-level records" rows={result.frame_results.slice(0,12)} empty="No frame records available." note={`${result.frame_results.length} total rows. Export the complete CSV below.`}/></div><div className="card evidence-card"><div className="card-heading"><div><p className="eyebrow">VISUAL EVIDENCE</p><h3>Representative frames</h3></div></div>{result.representative_frames.length?<div className="evidence-grid">{result.representative_frames.map((frame:any,i)=><figure key={i}><img src={frame.annotated_image} alt={`Pose evidence at ${Number(frame.timestamp).toFixed(1)} seconds`}/><figcaption>{Number(frame.timestamp).toFixed(1)} s · {frame.posture} · {frame.skeleton_status}</figcaption></figure>)}</div>:<p className="muted">No representative frames are available.</p>}</div><div className="export-row">{['frames','periods','movements','respiratory'].map(t=><a key={t} className="btn-secondary" href={csvUrl(jobId,t)} download><ArrowDownToLine size={15}/> {t} CSV</a>)}</div><p className="muted">Duration is limited to the observed sample periods. Gaps between samples are not extrapolated.</p></>

}



function SummaryPanel({facts}:{facts:Record<string,any>}) {const [summary,setSummary]=useState(''),[error,setError]=useState(''),[busy,setBusy]=useState(false);return <div className="card summary-card"><div className="card-heading"><div><p className="eyebrow">OPTIONAL EXPLANATION</p><h3>AI-generated research summary</h3></div><Sparkles size={17} className="text-cyan"/></div><p className="muted">Only allow-listed aggregate metrics are sent. Media and local file paths stay on this machine.</p>{summary&&<p className="summary-text">{summary}</p>}{error&&<p className="error-text">{error}</p>}<button className="btn-secondary" disabled={busy} onClick={async()=>{setBusy(true);setError('');try{setSummary((await createSummary(facts)).summary)}catch(e){setError((e as Error).message)}finally{setBusy(false)}}}>{busy?<span className="spinner"/>:<Sparkles size={15}/>} {busy?'Generatingâ€¦':'Generate summary'}</button></div>}



function DataTable({title,rows,empty,note}:{title:string;rows:Record<string,any>[];empty:string;note?:string}) {const columns=rows[0]?Object.keys(rows[0]).slice(0,6):[];return <div className="card table-card"><div className="card-heading"><h3>{title}</h3><span className="table-count">{rows.length}</span></div>{note&&<p className="table-note">{note}</p>}{rows.length?<div className="table-scroll"><table><thead><tr>{columns.map(c=><th key={c}>{c.replaceAll('_',' ')}</th>)}</tr></thead><tbody>{rows.slice(0,8).map((row,i)=><tr key={i}>{columns.map(c=><td key={c}>{typeof row[c]==='object'?JSON.stringify(row[c]):String(row[c]??'â€”')}</td>)}</tr>)}</tbody></table></div>:<p className="muted empty-table">{empty}</p>}</div>}



function PairPage({onResult}:{onResult:(id:string,r:PairResult)=>void}) {

 const [rgb,setRgb]=useState<File>(),[thermal,setThermal]=useState<File>(),[seconds,setSeconds]=useState(2),[offset,setOffset]=useState(0),[tolerance,setTolerance]=useState(.1),[thermalOnly,setThermalOnly]=useState(false)

 const job=useAnalysisJob();useEffect(()=>{if(job.job?.status==='completed'&&job.result)onResult(String(job.job?.id),job.result)},[job.job?.status,job.result])

 function run(){if(thermalOnly&&thermal)job.run(()=>createThermalJob(thermal,2));else if(rgb&&thermal)job.run(()=>createPairJob(rgb,thermal,seconds,offset,tolerance))}

 return <><PageHeading eyebrow="ANALYZE · MODALITY AWARE" title="RGB + thermal review" desc="Keep RGB posture results separate from thermal display and timestamp matching." icon={Layers3}/><Notice>Thermal pixels are decoded for visualization and timestamp matching only. The application does not infer posture, movement, breathing, or temperature from thermal imagery.</Notice><div className="mode-switch"><button className={!thermalOnly?'selected':''} onClick={()=>setThermalOnly(false)}><Layers3 size={16}/> Paired RGB + thermal</button><button className={thermalOnly?'selected':''} onClick={()=>setThermalOnly(true)}><Video size={16}/> Thermal-only review</button></div><div className="paired-inputs"><section className="card upload-card"><div className="card-heading"><div><h3>{thermalOnly?'Thermal recording':'RGB recording'}</h3><p className="muted">RGB posture results use the existing model.</p></div><span className="modality-tag rgb">RGB</span></div>{thermalOnly?<div className="muted">Thermal-only review does not run posture inference.</div>:<Dropzone label="Choose RGB video" accept="video/mp4,video/avi,video/quicktime,.avi" file={rgb} onChange={setRgb}/>}</section><section className="card upload-card"><div className="card-heading"><div><h3>Thermal recording</h3><p className="muted">Decoded frames and timing records only.</p></div><span className="modality-tag thermal">THERMAL</span></div><Dropzone label="Choose thermal video" accept="video/mp4,video/avi,video/quicktime,.avi" file={thermal} onChange={setThermal}/></section></div>{!thermalOnly&&<section className="card sync-controls"><div className="card-heading"><div><p className="eyebrow">PAIRING CONFIGURATION</p><h3>Timestamp alignment</h3></div><Clock3 size={17} className="text-cyan"/></div><p className="muted">Thermal elapsed time = RGB elapsed time + configured offset.</p><div className="sync-grid"><label>RGB sample interval (s)<input className="input" type="number" min=".1" max="4" step=".1" value={seconds} onChange={e=>setSeconds(Number(e.target.value))}/></label><label>Thermal elapsed-time offset (s)<input className="input" type="number" step=".05" value={offset} onChange={e=>setOffset(Number(e.target.value))}/></label><label>Matching tolerance (s)<input className="input" type="number" min=".001" max="5" step=".01" value={tolerance} onChange={e=>setTolerance(Number(e.target.value))}/></label></div></section>}<button className="btn-primary" disabled={job.starting||(!thermalOnly&&(!rgb||!thermal))||(thermalOnly&&!thermal)} onClick={run}>{job.starting?<><span className="spinner"/> Processingâ€¦</>:<><Layers3 size={16}/> {thermalOnly?'Decode thermal frames':'Analyze and pair recordings'}</>}</button>{job.job&&<JobProgress job={job.job}/ >}{job.error&&<p className="error-text">{job.error}</p>}{job.result&&<div className="card result-card"><div className="card-heading"><div><p className="eyebrow">{job.result.paired?'PAIRING RESULTS':'THERMAL DISPLAY'}</p><h3>{job.result.paired?`${job.result.matched_count} matched · ${job.result.unmatched_count} unmatched`:`${job.result.records?.length||0} thermal samples`}</h3></div></div>{job.result.paired?<><p className="muted">Entered offset {job.result.offset_seconds}s · tolerance {job.result.tolerance_seconds}s · maximum residual {job.result.max_abs_residual_seconds==null?'Unavailable':`${job.result.max_abs_residual_seconds.toFixed(3)}s`}</p><DataTable title="Frame pairing records" rows={job.result.pairing} empty="No pairing records."/><a className="btn-secondary" href={csvUrl(String(job.job?.id),'pairing')} download><ArrowDownToLine size={15}/> Export pairing CSV</a><VideoResults result={job.result.rgb} jobId={String(job.job?.id)}/><SummaryPanel facts={{input_type:'paired_rgb_thermal_video',entered_thermal_offset_seconds:job.result.offset_seconds,maximum_match_tolerance_seconds:job.result.tolerance_seconds,matched_frame_count:job.result.matched_count,unmatched_frame_count:job.result.unmatched_count,maximum_matched_timing_residual_seconds:job.result.max_abs_residual_seconds,thermal_physiology_inference:'not performed'}}/></>:<><Notice>Thermal-only video was decoded for display. No thermal inference was performed.</Notice><div className="evidence-grid">{(job.result.representative_frames||[]).map((f:any,i:number)=><figure key={i}><img src={f.image} alt={`Thermal display frame ${i+1}`}/><figcaption>{f.timestamp.toFixed(2)} s · decoded frame {f.frame_index}</figcaption></figure>)}</div><DataTable title="Thermal frame records" rows={job.result.records} empty="No thermal frames were sampled."/><a className="btn-secondary" href={csvUrl(String(job.job?.id),'thermal')} download><ArrowDownToLine size={15}/> Export thermal CSV</a></>}</div>}</>

}



function ResultsPage({imageResult,videoResult,pairResult}:{imageResult:ImageResult|null;videoResult:{id:string;data:VideoResult}|null;pairResult:{id:string;data:PairResult}|null}) {const [view,setView]=useState('Video');const hasVideo=!!videoResult,hasImage=!!imageResult,hasPair=!!pairResult;return <><PageHeading eyebrow="RESEARCH OUTPUTS" title="Results" desc="Inspect available analyses from this browser session and export their records." icon={Activity}/>{!hasImage&&!hasVideo&&!hasPair?<div className="card empty-result"><div className="empty-orbit"><Database size={26}/></div><h3>No analysis results yet</h3><p>Run image or video analysis to populate this workspace. Results are held in this browser session.</p></div>:<><div className="result-tabs">{hasVideo&&<button className={view==='Video'?'selected':''} onClick={()=>setView('Video')}>Video results</button>}{hasPair&&<button className={view==='Paired'?'selected':''} onClick={()=>setView('Paired')}>RGB + thermal</button>}{hasImage&&<button className={view==='Image'?'selected':''} onClick={()=>setView('Image')}>Image result</button>}</div>{view==='Video'&&videoResult&&<VideoResults result={videoResult.data} jobId={videoResult.id}/ >}{view==='Paired'&&pairResult&&<><p className="muted">Pairing values: {pairResult.data.matched_count} matched, {pairResult.data.unmatched_count} unmatched; offset {pairResult.data.offset_seconds}s.</p><VideoResults result={pairResult.data.rgb} jobId={pairResult.id}/></>}{view==='Image'&&imageResult&&<div className="card result-card"><h3>{imageResult.posture} · {(imageResult.confidence*100).toFixed(1)}% relative score</h3><p className="muted">Single image · no time-based results available</p><div className="image-compare"><img src={imageResult.original_image} alt="Original analyzed frame"/><img src={imageResult.pose_image} alt="Pose evidence"/></div></div>}</>}</>}



function ModelsPage(){const [data,setData]=useState<any>(null),[error,setError]=useState('');useEffect(()=>{models().then(setData).catch(e=>setError(e.message))},[]);return <><PageHeading eyebrow="TRANSPARENCY" title="Models & data" desc="Inspect configured assets, class labels, preprocessing and recorded evaluation outputs." icon={Database}/>{error&&<Notice tone="warn">Could not load model information: {error}</Notice>}{data&&<><div className="result-metrics"><Metric label="Posture model" value={data.model.checkpoint.available?'Available':'Missing'} icon={ScanLine}/><Metric label="Pose landmark asset" value={data.pose_asset.available?'Available':'Missing'} icon={Activity}/><Metric label="Evaluation records" value={data.evaluation_records.length} icon={FlaskConical}/></div><div className="split-panels"><div className="card compact-card"><p className="eyebrow">ACTIVE CLASSIFIER</p><h3>{data.model.architecture}</h3><p className="muted">Classes: {data.model.classes.join(' · ')}</p><p className="table-note">{data.model.score_description}</p>{data.model.preprocessing&&<pre className="code-block">{JSON.stringify(data.model.preprocessing,null,2)}</pre>}</div><div className="card compact-card"><p className="eyebrow">DATASETS</p>{data.datasets.map((d:any)=><div className="dataset-row" key={d.name}><div className="metric-icon"><Database size={16}/></div><div><b>{d.name}</b><p>{d.purpose}</p></div><span className="status-pill">{d.configured?'configured':'not configured'}</span></div>)}<Notice>SLP and IEEE VIP support in-bed pose research. They do not validate apnea diagnosis or clinical sleep-quality claims.</Notice></div></div><div className="section-row"><div><p className="eyebrow">RECORDED METRICS</p><h2>Evaluation outputs</h2></div></div>{data.evaluation_records.length?<div className="split-panels">{data.evaluation_records.map((e:any,i:number)=><div className="card compact-card" key={i}><h3>{e.split||`Evaluation ${i+1}`}</h3><p className="muted">{e.samples??'Unknown'} samples</p><div className="eval-metrics">{['accuracy','balanced_accuracy','precision_macro','recall_macro','f1_macro'].filter(k=>typeof e[k]==='number').map(k=><span key={k}>{k.replaceAll('_',' ')} <b>{Number(e[k]).toFixed(3)}</b></span>)}</div>{e.warning&&<Notice tone="warn">{e.warning}</Notice>}</div>)}</div>:<div className="card compact-card muted">No evaluation metrics found in the configured model folder.</div>}<Notice tone="warn">Check participant overlap and split provenance before interpreting evaluation results as independent. No clinical apnea validation is available.</Notice></>}</>}



function AboutPage(){return <><PageHeading eyebrow="PROJECT INFORMATION" title="About SleepGuardian·AI" desc="A local research prototype for focused review of in-bed posture and movement in recorded nighttime video." icon={CircleHelp}/><div className="split-panels"><div className="card compact-card"><p className="eyebrow">PROCESSING WORKFLOW</p><h3>Analysis stays in Python</h3><p className="lower-copy">React provides the research workspace. FastAPI adapts HTTP requests to the existing Python analysis modules, which continue to run PyTorch, MediaPipe, and OpenCV locally.</p><div className="workflow-steps"><span>Upload</span><ArrowRight size={14}/><span>Existing analysis</span><ArrowRight size={14}/><span>Review + export</span></div></div><div className="card compact-card"><p className="eyebrow">TECHNOLOGY</p><h3>Application stack</h3><div className="stack-tags">{['React','TypeScript','Tailwind CSS','Vite','FastAPI','Python','PyTorch','OpenCV','MediaPipe','Recharts'].map(t=><span key={t}>{t}</span>)}</div></div></div><div className="card compact-card"><p className="eyebrow">LIMITATIONS & PRIVACY</p><h3>Research use only</h3><ul className="limitations"><li>No apnea diagnosis or AHI calculation.</li><li>No clinical sleep-quality rating, disorder risk, or treatment recommendation.</li><li>Posture scores are relative and uncalibrated; movement and respiratory-motion results are candidates.</li><li>Thermal imagery is for display and timestamp matching only, with no thermal inference.</li><li>Source media is processed locally; optional AI summaries receive only allow-listed aggregate metrics.</li></ul></div><Notice>This application is not a medical device. Human review is required for all research outputs.</Notice></>}

function LoginPage(){
  const [email,setEmail]=useState(''),[notice,setNotice]=useState('')
  return <main className="login-page">
    <div className="login-glow login-glow-one"/><div className="login-glow login-glow-two"/>
    <a className="login-brand" href="/" aria-label="SleepGuardian AI home"><span className="login-brand-icon"><MoonStar size={20}/></span><span>SleepGuardian<span>·AI</span></span></a>
    <div className="login-layout">
      <section className="login-story"><div className="login-kicker"><span className="online-dot"/> PRIVATE RESEARCH WORKSPACE</div><h1>Make every night<br/><em>easier to review.</em></h1><p>Bring posture estimates, movement candidates, and visual evidence into one calm research workspace.</p><div className="login-proof"><div className="proof-icon"><ShieldCheck size={17}/></div><span><b>Your recordings stay local</b><small>Media is processed on your machine and is not sent to Google.</small></span></div><div className="login-orbit"><div className="login-orbit-ring ring-a"/><div className="login-orbit-ring ring-b"/><div className="login-moon"><MoonStar size={42}/></div><span className="orbit-point point-a"/><span className="orbit-point point-b"/><span className="orbit-point point-c"/></div></section>
      <section className="login-card"><div className="login-card-top"><div className="login-card-mark"><MoonStar size={19}/></div><span className="login-secure"><ShieldCheck size={13}/> SECURE ACCESS</span></div><p className="eyebrow">WELCOME BACK</p><h2>Sign in to your workspace</h2><p className="login-subtitle">Continue to your SleepGuardian research dashboard.</p>
        <button className="google-button" onClick={()=>setNotice('Google sign-in is not connected yet. Configure OAuth to enable account access.')}><GoogleMark/><span>Continue with Google</span></button>
        <div className="login-divider"><span>OR CONTINUE WITH EMAIL</span></div>
        <form onSubmit={e=>{e.preventDefault();setNotice('Email sign-in is not connected yet.')}}><label htmlFor="login-email">Email address</label><input id="login-email" type="email" placeholder="you@organization.edu" autoComplete="email" value={email} onChange={e=>setEmail(e.target.value)} required/><button className="login-submit" type="submit">Continue with email <ArrowRight size={16}/></button></form>
        {notice&&<p className="login-notice" role="status">{notice}</p>}
        <p className="login-terms">By continuing, you agree to use this research prototype responsibly. <a href="/about">Learn about limitations</a>.</p>
      </section>
    </div><footer className="login-footer"><span>© 2026 SleepGuardian·AI</span><span><span className="online-dot"/> Research use only · Not a medical device</span></footer>
  </main>
}

function GoogleMark(){return <svg width="18" height="18" viewBox="0 0 48 48" aria-hidden="true"><path fill="#4285F4" d="M43.6 24.5c0-1.4-.1-2.8-.4-4.1H24v7.8h11a9.4 9.4 0 0 1-4.1 6.2v5.1h6.6c3.9-3.6 6.1-8.8 6.1-15Z"/><path fill="#34A853" d="M24 44c5.5 0 10.1-1.8 13.5-4.9l-6.6-5.1c-1.8 1.2-4 2-6.9 2-5.3 0-9.8-3.6-11.4-8.4H5.8v5.3A20.4 20.4 0 0 0 24 44Z"/><path fill="#FBBC05" d="M12.6 27.6a12.2 12.2 0 0 1 0-7.2v-5.3H5.8a20.3 20.3 0 0 0 0 17.8l6.8-5.3Z"/><path fill="#EA4335" d="M24 12c3 0 5.7 1 7.8 3l5.8-5.8A19.5 19.5 0 0 0 24 4 20.4 20.4 0 0 0 5.8 15.1l6.8 5.3C14.2 15.6 18.7 12 24 12Z"/></svg>}



function App(){const [image,setImage]=useState<ImageResult|null>(null),[video,setVideo]=useState<{id:string;data:VideoResult}|null>(null),[pair,setPair]=useState<{id:string;data:PairResult}|null>(null);return <Routes><Route path="/login" element={<LoginPage/>}/><Route path="*" element={<Shell><Routes><Route path="/" element={<Overview/>}/><Route path="/image" element={<ImagePage onResult={setImage}/>}/><Route path="/video" element={<VideoPage onResult={(id,data)=>setVideo({id,data})}/>}/><Route path="/paired" element={<PairPage onResult={(id,data)=>setPair({id,data})}/>}/><Route path="/results" element={<ResultsPage imageResult={image} videoResult={video} pairResult={pair}/>}/><Route path="/models" element={<ModelsPage/>}/><Route path="/about" element={<AboutPage/>}/></Routes></Shell>}/></Routes>}



export default App

