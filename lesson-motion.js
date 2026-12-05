// Cancellable, seekable step timeline. Owns no tensors and never calls a Worker.
export function createLessonMotion({requestFrame=globalThis.requestAnimationFrame?.bind(globalThis),cancelFrame=globalThis.cancelAnimationFrame?.bind(globalThis),now=()=>globalThis.performance?.now?.()??Date.now(),onState=()=>{}}={}){
  const state={status:'idle',progress:0,stage:0,step:0,context:'',selection:null};
  let version=0,frameId,started=0,job=null,resolveDone;
  const emit=status=>{state.status=status;onState({...state});};
  const unschedule=()=>{if(frameId!==undefined)cancelFrame?.(frameId);frameId=undefined;};
  const complete=reason=>{const finish=resolveDone;resolveDone=null;finish?.(reason);};
  const tick=token=>{
    if(token!==version||state.status!=='playing'||!job)return;
    state.progress=Math.min(1,Math.max(0,(now()-started)/job.duration));
    try{job.onFrame(state.progress);}catch(error){unschedule();emit('error');job.onError?.(error);complete('error');return;}
    if(state.progress>=1){frameId=undefined;emit('settled');job.onFinish?.();complete('settled');}
    else frameId=requestFrame(()=>tick(token));
  };
  const api={state,
    start(options){
      api.cancel();job={duration:900,...options};version++;const token=version;
      Object.assign(state,{stage:job.stage,step:job.step,context:job.context,selection:job.selection,progress:0});
      const done=new Promise(resolve=>resolveDone=resolve);emit('playing');started=now();
      if(job.reduced||!requestFrame){state.progress=1;try{job.onFrame(1);emit('settled');job.onFinish?.();complete('settled');}catch(error){emit('error');job.onError?.(error);complete('error');}}
      else {try{job.onFrame(0);frameId=requestFrame(()=>tick(token));}catch(error){emit('error');job.onError?.(error);complete('error');}}
      return done;
    },
    pause(){if(state.status!=='playing')return;unschedule();state.progress=Math.min(1,(now()-started)/(job?.duration||1));emit('paused');},
    resume(){if(state.status!=='paused'||!job)return;started=now()-state.progress*job.duration;emit('playing');const token=version;frameId=requestFrame(()=>tick(token));},
    cancel(){version++;unschedule();complete('cancelled');job=null;state.progress=0;emit('idle');},
    settle(){if(!job)return;unschedule();state.progress=1;job.onFrame(1);emit('settled');job.onFinish?.();complete('settled');},
    get finished(){return state.status==='settled'||state.status==='idle';},
  };return api;
}
