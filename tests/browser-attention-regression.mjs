// Run the accepted browser suite for the eleven unchanged teaching stages.
import {readFile,writeFile,unlink} from 'node:fs/promises';
import {spawn} from 'node:child_process';
const original=await readFile(new URL('./browser-teaching.mjs',import.meta.url),'utf8');
const needle='for(let s=0;s<12;s++){';
if(!original.includes(needle))throw new Error('Recheck the original browser suite before adapting its Attention range');
const path=new URL(`./.attention-regression-${process.pid}.mjs`,import.meta.url);
await writeFile(path,original.replace(needle,needle+'\n  if(s===4)continue; // new local Attention has its own browser acceptance\n'));
try{
 const status=await new Promise((resolve,reject)=>{const child=spawn(process.execPath,[path.pathname.replace(/^\/(\w:)/,'$1')],{stdio:'inherit',windowsHide:true,env:process.env});child.on('error',reject);child.on('exit',resolve);});
 if(status!==0)process.exitCode=status??1;
}finally{await unlink(path);}
