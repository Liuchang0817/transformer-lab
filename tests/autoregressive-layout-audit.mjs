// Check rendered descendants and clipping ancestors, not just the document size.
export async function auditAutoregressiveLayout(page){return page.evaluate(()=>{
 const root=document.querySelector('.autoregressive-lesson'),scroll=document.querySelector('.visualization-scroll'),footer=document.querySelector('.transport');
 const rect=e=>{const b=e.getBoundingClientRect();return {top:b.top,bottom:b.bottom,left:b.left,right:b.right,width:b.width,height:b.height};};
 const name=e=>e.id?'#'+e.id:e.tagName.toLowerCase()+(e.classList.length?'.'+[...e.classList].join('.'):''),visible=e=>getComputedStyle(e).display!=='none'&&e.getClientRects().length>0;
 const containers=[scroll,document.querySelector('#stage-content'),root,...root.querySelectorAll('*'),footer,...footer.querySelectorAll('*')].filter(e=>visible(e)&&e.namespaceURI==='http://www.w3.org/1999/xhtml'&&getComputedStyle(e).display!=='inline').map(e=>{const c=getComputedStyle(e);return {name:name(e),clientHeight:e.clientHeight,scrollHeight:e.scrollHeight,clientWidth:e.clientWidth,scrollWidth:e.scrollWidth,overflowY:c.overflowY,overflowX:c.overflowX,rect:rect(e)};});
 const clips=[],text=[],textBounds=[],svgIssues=[],mathIssues=[],scrollbars=containers.filter(e=>e.scrollHeight>e.clientHeight+1&&['auto','scroll'].includes(e.overflowY));
 function clipping(e,b,source,includeSelf=false){
  for(let a=includeSelf?e:e.parentElement;a;a=a.parentElement){const c=getComputedStyle(a),r=rect(a),top=r.top+a.clientTop,bottom=top+a.clientHeight,left=r.left+a.clientLeft,right=left+a.clientWidth;
   if(['auto','scroll','hidden','clip'].includes(c.overflowY)&&(b.top<top-1.5||b.bottom>bottom+1.5)){
    // The single outer scroll surface may reveal content by scrolling. Nested or
    // hidden clipping is never excused, including content above scroll origin.
    const reachableOuter=a===scroll&&['auto','scroll'].includes(c.overflowY)&&b.top+scroll.scrollTop>=top-1.5;
    if(!reachableOuter)clips.push({source,ancestor:name(a),axis:'y',overflow:c.overflowY,rect:b,clip:{top,bottom}});
   }
   if(['auto','scroll','hidden','clip'].includes(c.overflowX)&&(b.left<left-1.5||b.right>right+1.5))clips.push({source,ancestor:name(a),axis:'x',overflow:c.overflowX,rect:b,clip:{left,right}});
   // Workbench ancestors bound the scroll viewport, not the offscreen contents
   // of that reachable outer scroll surface.
   if(a===scroll)break;
  }
 }
 const walker=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);
 for(let n;n=walker.nextNode();){const e=n.parentElement;if(!n.textContent.trim()||!visible(e)||e.closest('style,script,title,select,svg,math'))continue;const range=document.createRange();range.selectNodeContents(n);for(const r of range.getClientRects()){if(!r.width||!r.height)continue;const b={top:r.top,bottom:r.bottom,left:r.left,right:r.right},source=n.textContent.trim();text.push({source,rect:b});clipping(e,b,source,true);const owner=e.closest('button,p,h2,h3,td,th,.ar-notes');if(owner){const box=rect(owner);if(b.left<box.left-1.5||b.right>box.right+1.5||b.top<box.top-1.5||b.bottom>box.bottom+1.5)textBounds.push({source,owner:name(owner),rect:b,box});}}}
 for(const e of root.querySelectorAll('math,svg,input,select,button'))if(visible(e))clipping(e,rect(e),name(e));
 for(const svg of root.querySelectorAll('svg')){const box=rect(svg);for(const e of svg.querySelectorAll('rect,line,text,circle,path')){const b=rect(e);if(b.left<box.left-1||b.right>box.right+1||b.top<box.top-1||b.bottom>box.bottom+1)svgIssues.push({source:name(e),rect:b,svg:box});}}
 for(const e of root.querySelectorAll('.ar-rule math mi,.ar-rule math mo,.ar-rule math mn,.ar-rule math mtext')){if(!visible(e))continue;const b=rect(e),box=rect(e.closest('.ar-rule'));if(b.left<box.left-1.5||b.right>box.right+1.5||b.top<box.top-1.5||b.bottom>box.bottom+1.5)mathIssues.push({source:e.textContent,rect:b,formula:box});}
 const footerIssues=[],footerParts=[...footer.querySelectorAll('#previous,#next,#execution-controls')].filter(visible).map(e=>({name:name(e),rect:rect(e)}));
 for(let i=0;i<footerParts.length;i++)for(let j=i+1;j<footerParts.length;j++){const a=footerParts[i],b=footerParts[j];if(Math.min(a.rect.right,b.rect.right)-Math.max(a.rect.left,b.rect.left)>1&&Math.min(a.rect.bottom,b.rect.bottom)-Math.max(a.rect.top,b.rect.top)>1)footerIssues.push({overlap:[a,b]});}
 const footerWalker=document.createTreeWalker(footer,NodeFilter.SHOW_TEXT);for(let n;n=footerWalker.nextNode();){const e=n.parentElement;if(!n.textContent.trim()||!visible(e)||e.closest('[hidden]'))continue;const range=document.createRange();range.selectNodeContents(n);const owner=e.closest('button,.execution-progress'),box=rect(owner??footer),outer=rect(footer);for(const b of range.getClientRects())if(b.width&&(b.left<Math.max(box.left,outer.left)-1.5||b.right>Math.min(box.right,outer.right)+1.5||b.top<Math.max(box.top,outer.top)-1.5||b.bottom>Math.min(box.bottom,outer.bottom)+1.5))footerIssues.push({source:n.textContent,box,rect:{left:b.left,right:b.right,top:b.top,bottom:b.bottom}});}
 const regions=[...root.querySelectorAll('.ei-heading,.ar-rule,.ar-two-columns>section,.ar-actions,.ar-cache-controls,.ar-updated-context,.ar-notes,.ei-next')].map(e=>({name:name(e),rect:rect(e),text:e.textContent.trim().slice(0,180)}));
 return {width:innerWidth,height:innerHeight,page:+root.dataset.arPage,position:+root.dataset.arLength,cursor:+root.dataset.arCursor,layer:+root.dataset.arLayer,kvHead:+root.dataset.arKvHead,cachePosition:+root.dataset.arPosition,documentOverflowX:document.documentElement.scrollWidth>innerWidth,documentOverflowY:document.documentElement.scrollHeight>innerHeight+1,documentScrollRange:document.scrollingElement.scrollHeight-innerHeight,scrollTop:scroll.scrollTop,scrollRange:scroll.scrollHeight-scroll.clientHeight,containers,scrollbars,clips,textBounds,svgIssues,mathIssues,footerIssues,footerParts,text,regions,root:rect(root),scrollRect:rect(scroll),footer:rect(footer),formulaFont:getComputedStyle(root.querySelector('.ar-rule>div:first-child')).fontSize};
 });}
