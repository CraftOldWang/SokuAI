import {readFile} from 'node:fs/promises';
import {loadMatchData} from '../pressure/pressure-engine.mjs';
const {assetsGameRoot}=await import('../../battle/engine.mjs');
const {d:decrypt}=await import('../../battle/move-data.mjs');
export async function spellProperties(){
  const bytes=await readFile(new URL('csv/youmu/spellcard.cv1',assetsGameRoot));decrypt(bytes,139,113,149);
  const entries=new Map(new TextDecoder('shift_jis').decode(bytes).split(/\r?\n/).filter(x=>/^2\d\d,/.test(x))
    .map(x=>{const [id,name,,cost]=x.split(',');return [+id,{card:+id,name,cost:+cost}];}));
  const data=await loadMatchData([5]);
  const body=id=>data.actionSequences(5,id).sequences.flatMap((seq,s)=>{
    const seen=new Set();return seq.poses.filter(p=>p.hitBoxes.length).flatMap(p=>{
      const row={sequence:s,damage:p.damage,chip:p.chipDamage,spirit:p.spiritDamage,flags:p.attackFlags.value};
      const key=JSON.stringify(row);if(seen.has(key))return [];seen.add(key);return [row];
    });
  });
  return {actions:[...Array.from({length:12},(_,i)=>600+i),612].map(id=>({id,...(entries.get(id-400)??{card:null,name:null}),
    bodyAttackFrames:body(id),...(id===602||id===605?{cloneTimer:id===602?240:600}:{})})),
    objects:{853:body(853),854:body(854),821:body(821)},guardRule:{ground:{603:0,604:0},air:{603:0,604:100},
    explanation:'Both grounded guard heights are accepted. Correct ground guard drains the table amount only for flag 0x400000. Air guard halves the unflagged amount per contact. Chip is a separate HP operation.',
    source:'battle/game-rules.mjs nj, lF, OZ, hBi, oJn, rJn; csv/youmu/spellcard.cv1; character/youmu/youmu.pat'}};
}
