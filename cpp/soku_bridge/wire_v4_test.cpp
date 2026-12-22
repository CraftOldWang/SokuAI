// Including wire.hpp via live_v4.hpp asserts every packed size and field offset.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "live_v4.hpp"
#include <cstdio>

// Keep checks enabled in Release.
#define CHECK(expr) do { if(!(expr)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#expr);return 1;} } while(0)
template<class T> void put(BYTE* base,size_t offset,T value){
 std::memcpy(base+offset,&value,sizeof value);
}

int main(){
 Ext2Packet packet{};
 ExtHead ext{};
 live::finishPacket(packet,ext,0xFEDCBA98,UINT32_MAX);
 CHECK(packet.h.length==712 && packet.head.practiceCounter==UINT32_MAX);
 ext.sent[0]=ext.sent[1]=256;
 live::finishPacket(packet,ext,0,1);
 CHECK(packet.h.length+16==sizeof packet);
 ext.sent[0]=2;ext.sent[1]=1;
 live::finishPacket(packet,ext,0xFEDCBA98,0);
 const BYTE prefix[]={0x53,0x4F,0x4B,0x55,4,0,7,0,0x40,3,0,0,0x98,0xBA,0xDC,0xFE,
                      2,0,1,0,0,0,0,0};
 CHECK(!std::memcmp(&packet,prefix,sizeof prefix));

 BYTE p[0x890]{};
 for(unsigned i=0;i<sizeof p;++i)p[i]=u8(i*37+i/256);
 std::memset(p+0x7B0,0,20);
 auto& a=packet.players[1];
 live::player(a,p);
 CHECK(a.historyStatus==1 && !a.historySize);
 // Independent byte spans (source offset, record offset, byte count).
 struct Span {unsigned src,dst,n;};
 const Span fields[]={
  {0x190,0,4},{0x100,4,4},{0x198,8,4},{0x52C,12,4},{0x4C8,16,4},{0x1A2,20,2},
  {0x7D0,22,2},{0x84C,24,2},{0x524,26,2},{0x194,28,1},{0x56F,29,1},{0x7F4,30,1},
  {0x7F7,31,1},{0x800,32,5},{0x80E,37,1},{0x836,38,1},{0x83C,39,1},{0x4CC,40,1},
  {0x7AC,41,1},{0x7C4,42,1},{0x7C8,44,4},{0x6A4,52,16},{0x6C4,68,16},
  {0x754,84,32},{0x774,116,32},{0x794,148,24}
 };
 for(auto f:fields)CHECK(!std::memcmp(p+f.src,reinterpret_cast<BYTE*>(&packet)+376+f.dst,f.n));

 // Wrap across both a block and the end of a non-power-of-two map.
 u16 storage[12][8]{},*map[12]{};
 for(unsigned i=0;i<96;++i){
  map[i/8]=storage[i/8];storage[i/8][i%8]=u16(0xA000+i);
 }
 put(p,0x7B4,map);put(p,0x7B8,12u);put(p,0x7BC,94u);put(p,0x7C0,95u);
 live::player(a,p);
 CHECK(a.historySize==95 && a.historyStatus==2);
 for(unsigned i=0;i<90;++i)CHECK(a.keyHistory[i]==0xA003+i);
 put(p,0x7C0,3u);live::player(a,p);
 CHECK(a.historyStatus==1 && a.keyHistory[0]==0xA05E && a.keyHistory[2]==0xA000 && !a.keyHistory[3]);
 map[0]=nullptr;live::player(a,p);
 CHECK(!a.historyStatus && !a.historySize && !a.keyHistory[0]);
 put(p,0x7C0,97u);live::player(a,p);
 CHECK(!a.historyStatus);

 ExtObj base{};base.id=0xDEADBEEF;base.active=1;base.action=899;
 auto& b=packet.objects[2];
 float myon[]={-1.5f,2,0},shot[]={1,2,0,8},trail[]={1,2,2};
 put(p,0x35C,myon);put(p,0x194,i8(-2));
 live::object(b,p,base,true);
 CHECK(b.id==base.id && b.collisionLimit==-2 && b.customDataCount==3 && b.customData[0]==-1.5f);
 const Span obj[]={{0x190,4,4},{0x198,8,4},{0x13E,12,6},{0x1A2,18,2},{0x394,20,2},{0x194,22,1}};
 for(auto f:obj)CHECK(!std::memcmp(p+f.src,reinterpret_cast<BYTE*>(&packet)+808+f.dst,f.n));
 base.action=801;put(p,0x35C,shot);live::object(b,p,base,true);
 CHECK(b.customDataCount==4 && b.customData[3]==8);
 put(p,0x35C,trail);live::object(b,p,base,true);
 CHECK(b.customDataCount==3 && b.customData[3]==0);
 live::object(b,p,base,false);CHECK(!b.customDataCount);
 put(p,0x35C,0u);live::object(b,p,base,true);CHECK(!b.customDataCount);
 live::object(b,nullptr,base,true);
 Ext2Obj zero{};CHECK(!std::memcmp(&b,&zero,sizeof b));
 return 0;
}
