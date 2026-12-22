#pragma once
#include "wire.hpp"
#include <cstring>
#include <windows.h>

// th123 1.10a, Win32. Read snapshots only, never construct a game deque.
namespace live {
static_assert(sizeof(void*)==4);
inline void finishPacket(Ext2Packet& packet,const ExtHead& ext,u32 seq,u32 practiceCounter){
 packet.head={{ext.sent[0],ext.sent[1]},practiceCounter};
 const unsigned count=ext.sent[0]+ext.sent[1];
 const u32 length=offsetof(Ext2Packet,objects)-sizeof(Header)+count*sizeof(Ext2Obj);
 packet.h={magic,liveVersion,ext2Kind,length,seq};
}

template<class T> T rd(const BYTE* base,size_t offset){
 T v; std::memcpy(&v,base+offset,sizeof v); return v;
}

// SokuLib::Deque<unsigned short> is a circular map of eight-word blocks.
// Use the last 90 entries, preserving logical front-to-back order.
inline void history(Ext2Player& e,const BYTE* p){
 auto table=rd<const u16* const*>(p,0x7B4);
 const u32 blocks=rd<u32>(p,0x7B8),first=rd<u32>(p,0x7BC),size=rd<u32>(p,0x7C0);
 if(!size){e.historyStatus=1;return;}
 if(!table || !blocks || blocks>UINT32_MAX/16 || first>=blocks*8 || size>blocks*8)return;
 u16 words[historyCap]{};
 const u32 count=size>historyCap?historyCap:size;
 // A bad pointer must invalidate only this sample. Never publish a partial history.
 __try {
  for(u32 i=0;i<count;++i){
   const u32 pos=first+(size-count)+i;
   const auto* block=table[(pos/8)%blocks];
   if(!block)return;
   words[i]=block[pos%8];
  }
 } __except(GetExceptionCode()==EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH){
  return;
 }
 std::memcpy(e.keyHistory,words,sizeof words);
 e.historySize=size;
 e.historyStatus=size>historyCap?2:1;
}

inline void player(Ext2Player& e,const BYTE* p){
 e={};
 e.collisionType=rd<int32_t>(p,0x190);
 e.gravityY=rd<float>(p,0x100);
 e.counterHitDmgMultiplier=rd<float>(p,0x198);
 e.playerWeather=rd<int32_t>(p,0x52C);
 e.skillCancelCount=rd<int32_t>(p,0x4C8);
 e.forcedCounterHits=rd<i16>(p,0x1A2);
 e.techChoice=rd<i16>(p,0x7D0);
 e.attackLock=rd<i16>(p,0x84C);
 e.skillLock=rd<i16>(p,0x524);
 e.collisionLimit=rd<i8>(p,0x194);
 e.weatherCounterHit=p[0x56F];
 e.chargeLatch=p[0x7F4];
 e.damageLimited=p[0x7F7];
 std::memcpy(e.usedSkill,p+0x800,sizeof e.usedSkill);
 e.borderEscapeLock=p[0x80E];
 e.cardLock=p[0x836];
 e.pennyLatch=p[0x83C];
 e.vaporShuffled=p[0x4CC];
 e.bufferTimer=p[0x7AC];
 e.movementCombination=p[0x7C4];
 e.commandCombination=rd<u32>(p,0x7C8);
 std::memcpy(e.effectiveSkillLevel,p+0x6A4,sizeof e.effectiveSkillLevel);
 std::memcpy(e.learnedSkills,p+0x6C4,sizeof e.learnedSkills);
 std::memcpy(e.keyInput,p+0x754,sizeof e.keyInput);
 std::memcpy(e.bufferedKeyInput,p+0x774,sizeof e.bufferedKeyInput);
 std::memcpy(e.keyUp,p+0x794,sizeof e.keyUp);
 history(e,p);
}

// +35C is a pointer with no length. Restrict reads to documented Youmu
// spawns. Both the 899 trails and the 801 subtype 2 have only three floats.
inline void youmuData(Ext2Obj& e,const float* data,u16 action){
 if(!data || (action!=899 && action!=801))return;
 __try {
  std::memcpy(e.customData,data,3*sizeof(float));
  if(action==801 && (e.customData[2]==0 || e.customData[2]==1)){
   std::memcpy(e.customData+3,data+3,sizeof(float));
   e.customDataCount=4;
  }else e.customDataCount=3;
 } __except(GetExceptionCode()==EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH){
  std::memset(e.customData,0,sizeof e.customData);
 }
}

inline void object(Ext2Obj& e,const BYTE* o,const ExtObj& base,bool youmu){
 e={};
 if(!o)return;
 e.id=base.id;
 e.collisionType=rd<int32_t>(o,0x190);
 e.counterHitDmgMultiplier=rd<float>(o,0x198);
 e.sequence=rd<u16>(o,0x13E);
 e.pose=rd<u16>(o,0x140);
 e.sub=rd<u16>(o,0x142);
 e.forcedCounterHits=rd<i16>(o,0x1A2);
 e.grazeCounter=rd<i16>(o,0x394);
 e.collisionLimit=rd<i8>(o,0x194);
 if(youmu && base.active)youmuData(e,rd<const float*>(o,0x35C),base.action);
}
}
