# soku_bridge wire v4 · th123 1.10a Win32

Set `SOKU_BRIDGE_EXT2=1` before launch, or `ext2=1` under `[bridge]` in the DLL's INI. The environment takes precedence. This selects version 4 **in both directions** and implies Ext. Use v3 clients with EXT2 off (default). In v3 only `SOKU_BRIDGE_EXT=1` or `ext=1` adds kind 6. The existing Python client expects v3. Both versions use the corrected flight timer source.

## TCP framing

Read exactly 16 header bytes and then exactly `length` bytes. All records use packing 1. **All multibyte fields are little endian**, including array elements and IEEE 754 binary32 floats. Offsets and sizes below are decimal bytes relative to the start of the named record. Each array is contiguous. Use a DataView with the buffer's actual byteOffset and `true` for every multibyte read. Read fields marked “float bits” with getFloat32 or preserve their raw uint32 bits. Memory locations are hex. `+offset` is relative to the relevant player or object, brackets dereference a Win32 pointer.

### Header (16 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `tag` | `uint32_t` | 0 | 4 | 0x554B4F53 (bytes 53 4F 4B 55) |
| `ver` | `uint16_t` | 4 | 2 | 4 throughout an Ext2 connection |
| `kind` | `uint16_t` | 6 | 2 | Packet kind 1..7 |
| `length` | `uint32_t` | 8 | 4 | Payload bytes, excludes Header |
| `seq` | `uint32_t` | 12 | 4 | Bridge tick modulo 2^32 |

| Kind | Direction | Payload | Length |
|---:|---|---|---|
| 1 | Bridge → client | Hello once on connection | 4 |
| 2 | Bridge → client | Frame then Obj[count] | 149 + 30 × count |
| 3 | Client → bridge | Input | 3 |
| 4 | Client → bridge | Control in lockstep | 1 |
| 5 | Client → bridge | DualInput in selfplay lockstep | 6 |
| 6 | Bridge → client | ExtHead, ExtPlayer[2], variable object records | 1072 to 148528 |
| 7 | Bridge → client | Ext2Head, Ext2Player[2], Ext2Obj[N] | 712 + 40 × N |

In v4 each published tick is **2 → 6 → 7** with one shared seq. Consume the complete triple before replying in lockstep (same seq). Existing child startup markers `RL3!` and `REP2` remain raw four-byte markers before Hello where applicable. Validate tag, version, kind, sizes, matching seq, counts and IDs. Discard incomplete ticks on disconnect. Reset temporal state on reconnect, round change or sequence gaps.

## Kind 7 · Ext2

`N = sent[0] + sent[1]`, each at most 256. From the payload start, head is at 0, P1 at 8, P2 at 360 and object i at `712 + 40*i`. With the header included these are 16, 24, 376 and `728 + 40*i`. Only the used prefix of Ext2Packet is sent (728 to 21208 bytes including Header). The first sent[0] records belong to P1. Match by side and list index to **kind 6**, including inactive and null slots. A null object yields a zero record. Addresses can be reused.

★ marks an interpretation, history convention or parameter length needing live confirmation. The offsets were checked against source and x86 layout, with the input correction below. No live match was used.

### Ext2Head (8 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `sent` | `uint16_t[2]` | 0 | 4 | Same counts as ExtHead.sent |
| `practiceCounter` | `uint32_t` | 4 | 4 | [0x8971C8]+0x40 PracticeSettings.counter (0 on, 1 off), 0xFFFFFFFF if unavailable or outside Practice |

### Ext2Player (352 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `collisionType` | `int32_t` | 0 | 4 | +0x190 GameObjectBase::CollisionType enum |
| `gravityY` | `float` | 4 | 4 | +0x100 AnimationObject.gravity.y (+0xFC + 4) |
| `counterHitDmgMultiplier` | `float` | 8 | 4 | +0x198 GameObjectBase |
| `playerWeather` | `int32_t` | 12 | 4 | +0x52C weatherId / effectiveWeather, planner reads low signed 16 bits |
| `skillCancelCount` | `int32_t` | 16 | 4 | +0x4C8 Player.skillCancelCount |
| `forcedCounterHits` | `int16_t` | 20 | 2 | +0x1A2 GameObjectBase, remaining charges |
| `techChoice` | `int16_t` | 22 | 2 | +0x7D0 dashTimer, context-dependent wakeup alias ★ |
| `attackLock` | `int16_t` | 24 | 2 | +0x84C stopwatchTimeLeft, planner alias ★ |
| `skillLock` | `int16_t` | 26 | 2 | +0x524 confusionDebuffTimer, planner alias ★ |
| `collisionLimit` | `int8_t` | 28 | 1 | +0x194 GameObjectBase, legacy hitCount |
| `weatherCounterHit` | `uint8_t` | 29 | 1 | +0x56F unknown56F, weather first-hit condition ★ |
| `chargeLatch` | `uint8_t` | 30 | 1 | +0x7F4 chargedAttack bool |
| `damageLimited` | `uint8_t` | 31 | 1 | +0x7F7 damageLimited bool |
| `usedSkill` | `uint8_t[5]` | 32 | 5 | +0x800 skillCancelsUsed bool[5], indexed by slot |
| `borderEscapeLock` | `uint8_t` | 37 | 1 | +0x80E unknown80C[2] ★ |
| `cardLock` | `uint8_t` | 38 | 1 | +0x836 unknown836 ★ |
| `pennyLatch` | `uint8_t` | 39 | 1 | +0x83C unknown83C ★ |
| `vaporShuffled` | `uint8_t` | 40 | 1 | +0x4CC unknown4CC ★ |
| `bufferTimer` | `uint8_t` | 41 | 1 | +0x7AC inputData.bufferTimer raw char |
| `movementCombination` | `uint8_t` | 42 | 1 | +0x7C4 first byte of MovementCombination ★ |
| `historyStatus` | `uint8_t` | 43 | 1 | Derived 0 unavailable, 1 complete, 2 truncated |
| `commandCombination` | `uint32_t` | 44 | 4 | +0x7C8 CommandCombination bit mask |
| `historySize` | `uint32_t` | 48 | 4 | +0x7C0 original deque size, zero if unavailable |
| `effectiveSkillLevel` | `uint8_t[16]` | 52 | 16 | +0x6A4 first 16 of effectiveSkillLevel[32] |
| `learnedSkills` | `uint8_t[16]` | 68 | 16 | +0x6C4 first 16 of skilledSkillLevel[32], identical to ExtPlayer.skills |
| `keyInput` | `int32_t[8]` | 84 | 32 | +0x754 player counters |
| `bufferedKeyInput` | `int32_t[8]` | 116 | 32 | +0x774 buffered counters |
| `keyUp` | `int32_t[6]` | 148 | 24 | +0x794 release counters A..F |
| `keyHistory` | `uint16_t[90]` | 172 | 180 | +0x7B0 commandInputBuffer deque, packed from index 0 ★ |

### Ext2Obj (40 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `id` | `uint32_t` | 0 | 4 | Same as ExtObj.id |
| `collisionType` | `int32_t` | 4 | 4 | +0x190 GameObjectBase::CollisionType |
| `counterHitDmgMultiplier` | `float` | 8 | 4 | +0x198 GameObjectBase |
| `sequence` | `uint16_t` | 12 | 2 | +0x13E frameState.sequenceId |
| `pose` | `uint16_t` | 14 | 2 | +0x140 frameState.poseId |
| `sub` | `uint16_t` | 16 | 2 | +0x142 frameState.poseFrame |
| `forcedCounterHits` | `int16_t` | 18 | 2 | +0x1A2 GameObjectBase |
| `grazeCounter` | `int16_t` | 20 | 2 | +0x394 GameObject.grazeCounter |
| `collisionLimit` | `int8_t` | 22 | 1 | +0x194 GameObjectBase signed char |
| `customDataCount` | `uint8_t` | 23 | 1 | Derived valid float count 0, 3 or 4 ★ |
| `customData` | `float[4]` | 24 | 16 | [+0x35C] GameObject.customData float pointer, zero padded ★ |

## Offset audit and decoder rules

The native reference is `vendor/SokuLib` at `0794becf1f578b32329604483be2112fe0afd4ee`. Header names below are relative to its `src/`. The bridge pins native offsets with Win32 assertions in `bridge.cpp`. `live_v4.hpp` reads the samples. The simulator reference is `battle/core/game-rules.mjs` (GR) and the planner files below. Its serialized field widths and JavaScript arrays are separate from the game ABI.

### Player and combat

* `CharacterManager.hpp`, `AnimationObject.hpp`, `GameObject.hpp`, `Player.hpp` and SokuLib `test/main.cpp` agree with GR 499–516, 584–595, 744, 771–782 and 954–1046 on the base fields and skill table locations. Use the full 32-bit collision enum. The byte at +0x194 is a signed collision budget, called hitCount in the legacy header. The planner checks collisionType outside {0,3} for contact.
* `macro/mechanics/youmu.ts` 10–45 uses effective skill slots at +0x6A4 + slot, +4 and +8 for variants. Preserve all 8 bits, including 0xFF in learned skills. `macro/planner/youmu.ts` 183–189, 481–527 and 555–661 uses the lock aliases above. GR 8816–8821 reuses dashTimer during wakeup. Read techChoice only in the corresponding action. `battle/queries/combat-fields.ts` 1–5 and `combat-state.ts` 23 use a single byte for border escape. GR 6955–6971, 7198, 7400 and 8314–8328 support the card, penny, vapor and lock interpretations. SokuLib labels several of these bytes unknown.
* Kind 2 Player.hits/damage and kind 6 ExtPlayer.comboRate/comboLimit/correction carry the combo state. `correction & 0x20` persists across later hits until reset (GR 10921–10934, 11306–11400). The native rate is float, correction is one byte. The simulator's per-hit `counterHit` is an event. No independent per-hit counter flag or monotonic hit sequence was identified in the native structures. Hits can reset or jump between observations. Treat ambiguous per-hit labels as unknown.
* The defender's fflags 0x40, attacker's aflags 0x400, forcedCounterHits, defender weatherCounterHit and Practice counter setting describe conditions. Snapshots are post-tick and charges may already have been consumed. `PracticeSettings.hpp` defines COUNTER_ON as **zero**. See GR 5703–5708 and `FrameData.hpp`.

### Input

* `InputManager.hpp` and `CharacterManager.hpp` place a KeyManager pointer at player +0x750. Its +0x00 points to KeymapManager. Manager +0x38 holds 10 signed 32-bit counters. Kind 6 keys exports the first eight or the injected counters according to keyValid. In order these are horizontalAxis, verticalAxis, A, B, C, D, changeCard, spellcard. Pause and select follow at manager +0x58 and +0x5C. In the player, keyInput and bufferedKeyInput each contain only eight counters in that order. Release counters use A, B, C, D, changeCard, spellcard.
* **SDK discrepancy.** MSVC x86 measured sizeof(KeyInput) = 0x28. `Player.hpp` comments specify 0x20 for each player copy. Compiling its v2 overlay gives +0x77C for bufferedKeyInput, +0x7C0 for the deque, +0x7E0 for dashTimer, +0x7E6 for flightTimer and +0x804 for chargedAttack. Use the table's offsets instead. Independent anchors in CharacterManager are keyMap +0x754, keyCombination +0x7C8, chargedAttack +0x7F4 and damageLimited +0x7F7. GR 615–744 and 1039–1046 agree. `macro/planner/youmu.ts` 451 reads flight at decimal 2006 (+0x7D6).
* `Deque.hpp` supplies the native ring layout. The 20-byte descriptor has a debug proxy at +0x7B0, pointer to the block table at +0x7B4, uint32 block count at +0x7B8, uint32 first index at +0x7BC and uint32 size at +0x7C0. For logical index i, let j = first + i. Read `table[floor(j / 8) % blocks][j % 8]` as uint16. Blocks need not be contiguous. Zero historyStatus means discard the history. Otherwise take the first min(historySize,90) words. The bridge keeps the last 90 in deque front-to-back order and zeroes the tail. Status 1 with size 0 is valid.
* GR 5895–5948, 6090–6199 and `macro/planner/youmu.ts` 664–815 assume oldest first, direction bits L/R/U/D = 1/2/4/8 and A/B/C/D press edges = 16/32/64/128. These differ from the replay word. The 90-word cap comes from GR. Verify live ordering, observed length and edge encoding. `InputCombination.hpp` and GR agree on movement bits 1/2/8/32 for 66/44/27/DD but label bits 4/16 as 29/28 and 28/29 respectively. Preserve raw bits. Command nibbles from least to most significant are 236, 214, 623, 421, 412, 4136, 6314, 22. Within each nibble A/B/C/D = 1/2/4/8.

### Myon and projectiles

`GameObject.hpp` and GR 771–782 give a float pointer at +0x35C. No allocation length is stored there. The bridge exports parameters only for active Youmu (character 5) objects with known spawns. GR 233453–458, 233698–733, 234959–980 and 235219–248 show three floats for 899, three for 801 subtype 2 and four for 801 when parameter 2 is 0 or 1. Verify these lengths on the target game build. Missing, inactive, unsupported or unreadable data has count 0. Only consume indices below customDataCount.

`macro/mechanics/myon.ts` 22–38, 75–115 and 155–174 identify persistent Myon with action 899 and valid parameter 2 equal to 0. Cover shots require action 801, sequence 0, valid parameter 3 equal to 8, collisionLimit > 0 and collisionType == 0. Use ExtObj.frame and hitstop from that same index. The clone timer is in ExtPlayer.tail when tailLen ≥ 72.

## Shared v3/v4 payloads

Sources are `bridge.cpp` capture, fillPacket, extPlayer, extBoxes and extObjects, with `SokuAddresses.hpp`, `BattleManager.hpp`, `CharacterManager.hpp`, `Cards.hpp`, `LinkedList.hpp` and `FrameData.hpp`. For hand slot i, use the player hand at +0x5E8. Its +4 points to Card pointers, +8 is capacity, +12 selected index and +16 size. Card index is (selected + i) modulo capacity.

The list manager pointer is at player +0x6F8. Its +0x5C and +0x60 are the sentinel pointer and uint32 count. Node +0 points to next, +8 to the object. Kind 2 includes active objects only. Kind 6 uses list order, keeping up to 256 nodes per side. After the 16-byte ExtHead and two 528-byte players, each 48-byte ExtObj is followed by min(nHurt,5) boxes from +0x1D0, min(nAttack,5) from +0x220 and a box for each set attackRot bit within the emitted attacks, low bit first, from [+0x320+4i]. Each box is 16 bytes. Rotated boxes preserve raw words. Null frame data produces zero image and flags.

### Hello (4 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `control` | `uint8_t` | 0 | 1 | Mode 0 observe, 1 control, 3 lockstep, 4 dual, OR 0x80 for Ext |
| `side` | `uint8_t` | 1 | 1 | Controlled side 0/1 |
| `cap` | `uint16_t` | 2 | 2 | 128 Frame objects |

### Input (3 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `x` | `int8_t` | 0 | 1 | Horizontal sign, −1 left, +1 right |
| `y` | `int8_t` | 1 | 1 | Vertical sign, −1 up, +1 down |
| `buttons` | `uint8_t` | 2 | 1 | Bits 0..5 A, B, C, D, changeCard, spellcard |

### DualInput (6 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `p` | `Input[2]` | 0 | 6 | P1 then P2 |

### Control (1 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `opcode` | `uint8_t` | 0 | 1 | 2 closes a lockstep child |

### Frame (149 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `weather` | `uint16_t` | 0 | 2 | SokuAddresses 0x8971C0 activeWeather narrowed |
| `count` | `uint16_t` | 2 | 2 | Number of following Obj records, at most 128 |
| `displayedWeather` | `uint16_t` | 4 | 2 | 0x8971C4 narrowed |
| `weatherCounter` | `uint16_t` | 6 | 2 | 0x8971CC |
| `sceneId` | `uint16_t` | 8 | 2 | 0x8A0044 narrowed |
| `subMode` | `uint16_t` | 10 | 2 | 0x898688 narrowed |
| `matchState` | `int32_t` | 12 | 4 | BattleManager +0x88 |
| `round` | `uint8_t` | 16 | 1 | BattleManager +0x904 |
| `p1Wins` | `uint8_t` | 17 | 1 | P1 +0x573 score |
| `p2Wins` | `uint8_t` | 18 | 1 | P2 +0x573 score |
| `p` | `Player[2]` | 19 | 130 | BattleManager +0x0C/+0x10 player pointers |

### Player (65 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `x` | `float` | 0 | 4 | +0xEC |
| `y` | `float` | 4 | 4 | +0xF0 |
| `vx` | `float` | 8 | 4 | +0xF4 |
| `vy` | `float` | 12 | 4 | +0xF8 |
| `face` | `int8_t` | 16 | 1 | +0x104 |
| `character` | `uint8_t` | 17 | 1 | +0x34C low byte |
| `action` | `uint16_t` | 18 | 2 | +0x13C |
| `sequence` | `uint16_t` | 20 | 2 | +0x13E |
| `pose` | `uint16_t` | 22 | 2 | +0x140 |
| `sub` | `uint16_t` | 24 | 2 | +0x142 |
| `hp` | `int16_t` | 26 | 2 | +0x184 |
| `spirit` | `uint16_t` | 28 | 2 | +0x49E |
| `untech` | `uint16_t` | 30 | 2 | +0x4BA |
| `limit` | `uint16_t` | 32 | 2 | +0x4BE realLimit |
| `air` | `uint16_t` | 34 | 2 | +0x49B u8 widened |
| `flight` | `int16_t` | 36 | 2 | +0x7D6 corrected flightTimer |
| `cards` | `uint16_t[5]` | 38 | 10 | Hand card +0x00 id, absent 65535 |
| `hits` | `uint16_t` | 48 | 2 | +0x4B4 combo.nbHits |
| `damage` | `uint16_t` | 50 | 2 | +0x4B6 combo.damages |
| `keys` | `Input` | 52 | 3 | +0x754 signs and positive counters |
| `grazeTimer` | `int16_t` | 55 | 2 | +0x522 |
| `grazeFrame` | `uint8_t` | 57 | 1 | [+0x158]+0x4C bit 10 |
| `maxSpirit` | `uint16_t` | 58 | 2 | +0x4A0 |
| `spiritRegenDelay` | `uint16_t` | 60 | 2 | +0x4A2 |
| `timeWithBrokenOrb` | `uint16_t` | 62 | 2 | +0x4A4 |
| `groundDashCount` | `uint8_t` | 64 | 1 | +0x49A |

### Obj (30 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `x` | `float` | 0 | 4 | +0xEC |
| `y` | `float` | 4 | 4 | +0xF0 |
| `vx` | `float` | 8 | 4 | +0xF4 |
| `vy` | `float` | 12 | 4 | +0xF8 |
| `w` | `float` | 16 | 4 | +0x220 first hit box absolute width, zero if none |
| `h` | `float` | 20 | 4 | +0x220 first hit box absolute height, zero if none |
| `owner` | `uint8_t` | 24 | 1 | Player list index 0/1 |
| `alive` | `uint8_t` | 25 | 1 | 1 for included entries |
| `graze` | `uint8_t` | 26 | 1 | [+0x158]+0x50 bit 22 |
| `collision` | `uint8_t` | 27 | 1 | +0x190 low byte |
| `grazeCount` | `int16_t` | 28 | 2 | +0x394 |

### ExtHead (16 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `time` | `uint32_t` | 0 | 4 | 0x8985D8 |
| `stage` | `uint8_t` | 4 | 1 | 0x8971CE |
| `stage2` | `uint8_t` | 5 | 1 | 0x899D0C |
| `bgm` | `uint8_t` | 6 | 1 | 0x899D0D |
| `flags` | `uint8_t` | 7 | 1 | Zero |
| `total` | `uint16_t[2]` | 8 | 4 | List counts saturated at 65535 |
| `sent` | `uint16_t[2]` | 12 | 4 | Emitted per side, max 256 |

### ExtBox (16 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `left` | `int32_t` | 0 | 4 | Box +0 |
| `top` | `int32_t` | 4 | 4 | Box +4 |
| `right` | `int32_t` | 8 | 4 | Box +8 |
| `bottom` | `int32_t` | 12 | 4 | Box +12 |

### ExtPlayer (528 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `frame` | `uint32_t` | 0 | 4 | +0x144 |
| `image` | `uint32_t` | 4 | 4 | [+0x150]+0x0A raw, low 16 bits image ID |
| `fflags` | `uint32_t` | 8 | 4 | [+0x150]+0x4C |
| `aflags` | `uint32_t` | 12 | 4 | [+0x150]+0x50 |
| `hitstop` | `int16_t` | 16 | 2 | +0x196 |
| `nAttack` | `uint8_t` | 18 | 1 | +0x1CB |
| `nHurt` | `uint8_t` | 19 | 1 | +0x1CC |
| `hurtRot` | `uint8_t` | 20 | 1 | Non-null pointer mask at +0x334 |
| `attackRot` | `uint8_t` | 21 | 1 | Non-null pointer mask at +0x320 |
| `hurt` | `ExtBox[5]` | 22 | 80 | +0x1D0 |
| `attack` | `ExtBox[5]` | 102 | 80 | +0x220 |
| `attackRotBox` | `ExtBox[5]` | 182 | 80 | [+0x320+4i] raw 16 bytes |
| `timeStop` | `int16_t` | 262 | 2 | +0x4A8 |
| `correction` | `uint8_t` | 264 | 1 | +0x4AD bonusProration, bit 5 combo counter |
| `cardCount` | `uint8_t` | 265 | 1 | +0x5E6 |
| `comboRate` | `uint32_t` | 266 | 4 | +0x4B0 float bits |
| `comboLimit` | `uint16_t` | 270 | 2 | +0x4B8 |
| `cardGauge` | `uint16_t` | 272 | 2 | +0x5E4 |
| `speedPower` | `uint32_t` | 274 | 4 | +0x4D0 float bits |
| `attackPower` | `uint32_t` | 278 | 4 | +0x530 float bits |
| `defensePower` | `uint32_t` | 282 | 4 | +0x534 float bits |
| `cardCost` | `uint16_t[5]` | 286 | 10 | Hand card +0x02, absent 65535 |
| `skills` | `uint8_t[16]` | 296 | 16 | +0x6C4 learned |
| `sorTimer` | `int16_t` | 312 | 2 | +0x526 |
| `healTimer` | `int16_t` | 314 | 2 | +0x528 |
| `grimoires` | `uint16_t` | 316 | 2 | +0x560 |
| `fans` | `uint16_t` | 318 | 2 | +0x834 |
| `dolls` | `uint32_t` | 320 | 4 | +0x840 float bits |
| `rod` | `uint32_t` | 324 | 4 | +0x844 float bits |
| `dragonStar` | `uint16_t` | 328 | 2 | +0x84E |
| `drops` | `uint16_t` | 330 | 2 | +0x850 |
| `dropTimer` | `uint16_t` | 332 | 2 | +0x852 |
| `keyValid` | `uint8_t` | 334 | 1 | 0 unavailable, 1 manager, 2 injected |
| `tailLen` | `uint8_t` | 335 | 1 | Valid bytes from character size table in extPlayer |
| `keys` | `int32_t[8]` | 336 | 32 | Manager +0x38 or injected counters |
| `tail` | `uint8_t[160]` | 368 | 160 | +0x890 zero padded, Youmu cloneTimer i16 +0x8D6 at index 70 |

### ExtObj (48 bytes)

| Field | C++ type | Offset | Bytes | 1.10a source or encoding |
|---|---|---:|---:|---|
| `id` | `uint32_t` | 0 | 4 | Object address, zero for null |
| `x` | `uint32_t` | 4 | 4 | +0xEC float bits |
| `y` | `uint32_t` | 8 | 4 | +0xF0 float bits |
| `vx` | `uint32_t` | 12 | 4 | +0xF4 float bits |
| `vy` | `uint32_t` | 16 | 4 | +0xF8 float bits |
| `frame` | `uint32_t` | 20 | 4 | +0x144 |
| `image` | `uint32_t` | 24 | 4 | [+0x150]+0x0A raw, low 16 bits image ID |
| `fflags` | `uint32_t` | 28 | 4 | [+0x150]+0x4C |
| `aflags` | `uint32_t` | 32 | 4 | [+0x150]+0x50 |
| `action` | `uint16_t` | 36 | 2 | +0x13C |
| `hp` | `int16_t` | 38 | 2 | +0x184 |
| `hitstop` | `int16_t` | 40 | 2 | +0x196 |
| `dir` | `int8_t` | 42 | 1 | +0x104 |
| `nAttack` | `uint8_t` | 43 | 1 | +0x1CB |
| `nHurt` | `uint8_t` | 44 | 1 | +0x1CC |
| `hurtRot` | `uint8_t` | 45 | 1 | Non-null pointer mask at +0x334 |
| `attackRot` | `uint8_t` | 46 | 1 | Non-null pointer mask at +0x320 |
| `active` | `uint8_t` | 47 | 1 | +0x34C lifetime i32 != 0 |

## Build and check

Run from the repo root in an MSVC 2022 x86 Developer PowerShell with CMake, Ninja, Windows SDK and Python on PATH.

```powershell
$env:OMP_NUM_THREADS = '2'
git clone --recursive https://github.com/SokuDev/SokuLib vendor/SokuLib
cmake -S cpp/soku_bridge -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --target soku_bridge wire_fixture wire_v4_test --parallel 1
ctest --test-dir build/native --output-on-failure
dumpbin /headers build/native/soku_bridge.dll
```

`wire_v4_test` checks synthetic memory, wrapping and truncated deques, missing data, Myon variants, header lengths and byte positions. To validate the starred semantics, capture both sides in Practice. Compare neutral, individual press/release, 28/29, 236B and DD against the history and masks. Observe wakeup, stopwatch, confusion, border escape, card use and Mountain Vapor transitions. Check 899 trails, 801 subtypes and normal hits following a counter opener.
