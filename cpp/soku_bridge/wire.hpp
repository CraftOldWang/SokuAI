#pragma once
#include <cstdint>
#include <cstddef>
#include <limits>
#include <bit>
using u8=uint8_t; using i8=int8_t; using u16=uint16_t; using i16=int16_t; using u32=uint32_t;
constexpr u32 magic=0x554b4f53; constexpr u16 version=3;
constexpr u16 liveVersion=4, ext2Kind=7;
#pragma pack(push,1)
struct Header {u32 tag; u16 ver,kind; u32 length,seq;};
struct Hello {u8 control,side;u16 cap;};
struct Input {i8 x,y;u8 buttons;};
struct DualInput {Input p[2];};
struct Control {u8 opcode;};
struct Player {float x,y,vx,vy; i8 face; u8 character; u16 action,sequence,pose,sub; i16 hp; u16 spirit,untech,limit,air; i16 flight; u16 cards[5],hits,damage; Input keys; i16 grazeTimer; u8 grazeFrame; u16 maxSpirit,spiritRegenDelay,timeWithBrokenOrb; u8 groundDashCount;};
struct Obj {float x,y,vx,vy,w,h;u8 owner,alive,graze,collision; i16 grazeCount;};
struct Frame {u16 weather,count,displayedWeather,weatherCounter,sceneId,subMode; int32_t matchState; u8 round,p1Wins,p2Wins; Player p[2];};
// Extension packet (kind 6), sent after every frame with EXT or EXT2 enabled: what the th123_ai tool
// reads from game memory and the v3 frame does not carry. Raw memory, no interpretation (floats travel as their
// 4 bytes). Payload: ExtHead, ExtPlayer[2], then sent[0]+sent[1] object records (P1's first), each an ExtObj
// followed by min(nHurt,5) hurt boxes, min(nAttack,5) attack boxes and one more box per set bit of attackRot.
struct ExtBox {int32_t left,top,right,bottom;};
struct ExtHead {u32 time; u8 stage,stage2,bgm,flags; u16 total[2],sent[2];};
struct ExtPlayer {
 u32 frame,image,fflags,aflags; i16 hitstop; u8 nAttack,nHurt,hurtRot,attackRot;
 ExtBox hurt[5],attack[5],attackRotBox[5];
 i16 timeStop; u8 correction,cardCount; u32 comboRate; u16 comboLimit,cardGauge;
 u32 speedPower,attackPower,defensePower; u16 cardCost[5]; u8 skills[16];
 i16 sorTimer,healTimer; u16 grimoires,fans; u32 dolls,rod; u16 dragonStar,drops,dropTimer;
 u8 keyValid,tailLen; int32_t keys[8]; u8 tail[160];
};
struct ExtObj {u32 id,x,y,vx,vy,frame,image,fflags,aflags; u16 action; i16 hp,hitstop; i8 dir; u8 nAttack,nHurt,hurtRot,attackRot,active;};
constexpr unsigned extObjCap=256; // per player (the frame packet above stops at 128 for both players together)
// Opt-in v4: same Frame and Ext, then Ext2Head, two players and one fixed
// record per ExtObj, in the very same traversal order. See WIRE_V4.md.
constexpr unsigned historyCap=90;
struct Ext2Head {u16 sent[2]; u32 practiceCounter;};
struct Ext2Player {
 int32_t collisionType; float gravityY,counterHitDmgMultiplier;
 int32_t playerWeather,skillCancelCount;
 i16 forcedCounterHits,techChoice,attackLock,skillLock;
 i8 collisionLimit; u8 weatherCounterHit,chargeLatch,damageLimited;
 u8 usedSkill[5],borderEscapeLock,cardLock,pennyLatch,vaporShuffled;
 u8 bufferTimer,movementCombination,historyStatus;
 u32 commandCombination,historySize;
 u8 effectiveSkillLevel[16],learnedSkills[16];
 int32_t keyInput[8],bufferedKeyInput[8],keyUp[6];
 u16 keyHistory[historyCap];
};
struct Ext2Obj {
 u32 id; int32_t collisionType; float counterHitDmgMultiplier;
 u16 sequence,pose,sub; i16 forcedCounterHits,grazeCounter;
 i8 collisionLimit; u8 customDataCount; float customData[4];
};
struct Ext2Packet {
 Header h; Ext2Head head; Ext2Player players[2]; Ext2Obj objects[2*extObjCap];
};
#pragma pack(pop)
static_assert(sizeof(ExtBox)==16 && sizeof(ExtHead)==16 && sizeof(ExtPlayer)==528 && sizeof(ExtObj)==48);
static_assert(std::endian::native==std::endian::little);
static_assert(sizeof(Header)==16 && sizeof(Hello)==4 && sizeof(Input)==3 && sizeof(Control)==1);
static_assert(sizeof(DualInput)==6 && sizeof(Player)==65 && sizeof(Obj)==30 && sizeof(Frame)==149);
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(Ext2Head)==8 && sizeof(Ext2Player)==352 && sizeof(Ext2Obj)==40);
static_assert(sizeof(Ext2Packet)==21208 && alignof(Ext2Packet)==1);
#define WIRE_AT(T, member, pos) static_assert(offsetof(T, member)==pos, #T "." #member)
WIRE_AT(Header,tag,0); WIRE_AT(Header,ver,4); WIRE_AT(Header,kind,6);
WIRE_AT(Header,length,8); WIRE_AT(Header,seq,12);
WIRE_AT(Hello,control,0); WIRE_AT(Hello,side,1); WIRE_AT(Hello,cap,2);
WIRE_AT(Input,x,0); WIRE_AT(Input,y,1); WIRE_AT(Input,buttons,2);
WIRE_AT(DualInput,p,0);
WIRE_AT(Control,opcode,0);
WIRE_AT(Frame,weather,0); WIRE_AT(Frame,count,2); WIRE_AT(Frame,displayedWeather,4);
WIRE_AT(Frame,weatherCounter,6); WIRE_AT(Frame,sceneId,8); WIRE_AT(Frame,subMode,10);
WIRE_AT(Frame,matchState,12); WIRE_AT(Frame,round,16); WIRE_AT(Frame,p1Wins,17);
WIRE_AT(Frame,p2Wins,18); WIRE_AT(Frame,p,19);
WIRE_AT(Player,x,0); WIRE_AT(Player,y,4); WIRE_AT(Player,vx,8); WIRE_AT(Player,vy,12);
WIRE_AT(Player,face,16); WIRE_AT(Player,character,17); WIRE_AT(Player,action,18);
WIRE_AT(Player,sequence,20); WIRE_AT(Player,pose,22); WIRE_AT(Player,sub,24); WIRE_AT(Player,hp,26);
WIRE_AT(Player,spirit,28); WIRE_AT(Player,untech,30); WIRE_AT(Player,limit,32); WIRE_AT(Player,air,34);
WIRE_AT(Player,flight,36); WIRE_AT(Player,cards,38); WIRE_AT(Player,hits,48); WIRE_AT(Player,damage,50);
WIRE_AT(Player,keys,52); WIRE_AT(Player,grazeTimer,55); WIRE_AT(Player,grazeFrame,57);
WIRE_AT(Player,maxSpirit,58); WIRE_AT(Player,spiritRegenDelay,60); WIRE_AT(Player,timeWithBrokenOrb,62);
WIRE_AT(Player,groundDashCount,64);
WIRE_AT(Obj,x,0); WIRE_AT(Obj,y,4); WIRE_AT(Obj,vx,8); WIRE_AT(Obj,vy,12); WIRE_AT(Obj,w,16);
WIRE_AT(Obj,h,20); WIRE_AT(Obj,owner,24); WIRE_AT(Obj,alive,25); WIRE_AT(Obj,graze,26);
WIRE_AT(Obj,collision,27); WIRE_AT(Obj,grazeCount,28);
WIRE_AT(ExtHead,time,0); WIRE_AT(ExtHead,stage,4); WIRE_AT(ExtHead,stage2,5); WIRE_AT(ExtHead,bgm,6);
WIRE_AT(ExtHead,flags,7); WIRE_AT(ExtHead,total,8); WIRE_AT(ExtHead,sent,12);
WIRE_AT(ExtBox,left,0); WIRE_AT(ExtBox,top,4); WIRE_AT(ExtBox,right,8); WIRE_AT(ExtBox,bottom,12);
WIRE_AT(ExtPlayer,frame,0); WIRE_AT(ExtPlayer,image,4); WIRE_AT(ExtPlayer,fflags,8);
WIRE_AT(ExtPlayer,aflags,12); WIRE_AT(ExtPlayer,hitstop,16); WIRE_AT(ExtPlayer,nAttack,18);
WIRE_AT(ExtPlayer,nHurt,19); WIRE_AT(ExtPlayer,hurtRot,20); WIRE_AT(ExtPlayer,attackRot,21);
WIRE_AT(ExtPlayer,hurt,22); WIRE_AT(ExtPlayer,attack,102); WIRE_AT(ExtPlayer,attackRotBox,182);
WIRE_AT(ExtPlayer,timeStop,262); WIRE_AT(ExtPlayer,correction,264); WIRE_AT(ExtPlayer,cardCount,265);
WIRE_AT(ExtPlayer,comboRate,266); WIRE_AT(ExtPlayer,comboLimit,270); WIRE_AT(ExtPlayer,cardGauge,272);
WIRE_AT(ExtPlayer,speedPower,274); WIRE_AT(ExtPlayer,attackPower,278);
WIRE_AT(ExtPlayer,defensePower,282); WIRE_AT(ExtPlayer,cardCost,286); WIRE_AT(ExtPlayer,skills,296);
WIRE_AT(ExtPlayer,sorTimer,312); WIRE_AT(ExtPlayer,healTimer,314); WIRE_AT(ExtPlayer,grimoires,316);
WIRE_AT(ExtPlayer,fans,318); WIRE_AT(ExtPlayer,dolls,320); WIRE_AT(ExtPlayer,rod,324);
WIRE_AT(ExtPlayer,dragonStar,328); WIRE_AT(ExtPlayer,drops,330); WIRE_AT(ExtPlayer,dropTimer,332);
WIRE_AT(ExtPlayer,keyValid,334); WIRE_AT(ExtPlayer,tailLen,335); WIRE_AT(ExtPlayer,keys,336);
WIRE_AT(ExtPlayer,tail,368);
WIRE_AT(ExtObj,id,0); WIRE_AT(ExtObj,x,4); WIRE_AT(ExtObj,y,8); WIRE_AT(ExtObj,vx,12);
WIRE_AT(ExtObj,vy,16); WIRE_AT(ExtObj,frame,20); WIRE_AT(ExtObj,image,24); WIRE_AT(ExtObj,fflags,28);
WIRE_AT(ExtObj,aflags,32); WIRE_AT(ExtObj,action,36); WIRE_AT(ExtObj,hp,38); WIRE_AT(ExtObj,hitstop,40);
WIRE_AT(ExtObj,dir,42); WIRE_AT(ExtObj,nAttack,43); WIRE_AT(ExtObj,nHurt,44);
WIRE_AT(ExtObj,hurtRot,45); WIRE_AT(ExtObj,attackRot,46); WIRE_AT(ExtObj,active,47);
WIRE_AT(Ext2Packet,h,0); WIRE_AT(Ext2Packet,head,16);
WIRE_AT(Ext2Packet,players,24); WIRE_AT(Ext2Packet,objects,728);
WIRE_AT(Ext2Head,sent,0); WIRE_AT(Ext2Head,practiceCounter,4);
WIRE_AT(Ext2Player,collisionType,0); WIRE_AT(Ext2Player,gravityY,4);
WIRE_AT(Ext2Player,counterHitDmgMultiplier,8); WIRE_AT(Ext2Player,playerWeather,12);
WIRE_AT(Ext2Player,skillCancelCount,16); WIRE_AT(Ext2Player,forcedCounterHits,20);
WIRE_AT(Ext2Player,techChoice,22); WIRE_AT(Ext2Player,attackLock,24);
WIRE_AT(Ext2Player,skillLock,26); WIRE_AT(Ext2Player,collisionLimit,28);
WIRE_AT(Ext2Player,weatherCounterHit,29); WIRE_AT(Ext2Player,chargeLatch,30);
WIRE_AT(Ext2Player,damageLimited,31); WIRE_AT(Ext2Player,usedSkill,32);
WIRE_AT(Ext2Player,borderEscapeLock,37); WIRE_AT(Ext2Player,cardLock,38);
WIRE_AT(Ext2Player,pennyLatch,39); WIRE_AT(Ext2Player,vaporShuffled,40);
WIRE_AT(Ext2Player,bufferTimer,41); WIRE_AT(Ext2Player,movementCombination,42);
WIRE_AT(Ext2Player,historyStatus,43); WIRE_AT(Ext2Player,commandCombination,44);
WIRE_AT(Ext2Player,historySize,48); WIRE_AT(Ext2Player,effectiveSkillLevel,52);
WIRE_AT(Ext2Player,learnedSkills,68); WIRE_AT(Ext2Player,keyInput,84);
WIRE_AT(Ext2Player,bufferedKeyInput,116); WIRE_AT(Ext2Player,keyUp,148);
WIRE_AT(Ext2Player,keyHistory,172);
WIRE_AT(Ext2Obj,id,0); WIRE_AT(Ext2Obj,collisionType,4); WIRE_AT(Ext2Obj,counterHitDmgMultiplier,8);
WIRE_AT(Ext2Obj,sequence,12); WIRE_AT(Ext2Obj,pose,14); WIRE_AT(Ext2Obj,sub,16);
WIRE_AT(Ext2Obj,forcedCounterHits,18); WIRE_AT(Ext2Obj,grazeCounter,20);
WIRE_AT(Ext2Obj,collisionLimit,22); WIRE_AT(Ext2Obj,customDataCount,23); WIRE_AT(Ext2Obj,customData,24);
#undef WIRE_AT
