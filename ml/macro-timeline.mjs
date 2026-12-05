import {createLazyPlanSession} from './generic-macros.mjs';

// The generic planner runs these shared engine commands against a guard-held
// forecast. Keep its world-space input words and wall-clock waits together.
const cache=new WeakMap();
export function youmuReplayPlan(state, side, data, macro) {
  let entry=cache.get(state);
  if(!entry || entry.frame!==state.frame || entry.data!==data) {
    entry={frame:state.frame,data,sides:[]};
    cache.set(state,entry);
  }
  const local=entry.sides[side]??={session:createLazyPlanSession(state,side,{data,charId:5}),plans:new Map()};
  if(!local.plans.has(macro)){
    const {session}=local;
    local.plans.set(macro,session.planSingleMacro(macro)?session.completeMacro(macro):null);
  }
  return local.plans.get(macro);
}
