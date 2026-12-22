# soku_bridge · 实机桥接

适用于 th123 1.10a（Win32）。DLL 通过本机 TCP 发送 Wire v4 对局数据。默认只读，切换到 `agent_control` 后可由客户端逐帧控制一方。

**仅限本地离线使用。保持 `allow_netplay=0`，并确认环境变量没有覆盖该值。**

## 编译

安装 Visual Studio 2022 的「使用 C++ 的桌面开发」、Windows SDK、CMake 3.20+、Git 和 Python 3。在 **x86 Native Tools Command Prompt for VS 2022** 中进入仓库根目录，确保 `INCLUDE` 能找到 SDK 的 `d3d9.h`。

```bat
git clone --recursive https://github.com/SokuDev/SokuLib vendor/SokuLib
cmake -S cpp/soku_bridge -B cpp/soku_bridge/build -G "Visual Studio 17 2022" -A Win32 -DSOKULIB_DIR=vendor/SokuLib
cmake --build cpp/soku_bridge/build --config Release --target soku_bridge wire_v4_test
ctest --test-dir cpp/soku_bridge/build -C Release --output-on-failure
```

已有 SokuLib 时跳过克隆，将 `-DSOKULIB_DIR` 指向其源码根目录。默认位置为仓库下的 `vendor/SokuLib`。协议核对使用的版本见 [WIRE_V4.md](WIRE_V4.md)。

## 安装

1. 在游戏目录创建 `modules/soku_bridge/`。将 `cpp/soku_bridge/build/Release/soku_bridge.dll` 和源码目录的 `soku_bridge.ini` 放入其中。
2. 在 `SWRSToys.ini` 的 `[Modules]` 下添加 `soku_bridge=modules/soku_bridge/soku_bridge.dll`，或在 ModLoader 中启用该 DLL。
3. 关闭游戏后修改 INI 的 `[bridge]` 节，再启动游戏。按[实机推理指南](../../docs/live-soku.md)连接客户端。

## 配置

`enabled=1` 启用桥接。下表中的环境变量优先于 INI，启动游戏前设置。

| INI 默认值 | 环境变量 | 用途 |
| --- | --- | --- |
| `ext2=1` | `SOKU_BRIDGE_EXT2` | 启用 Wire v4，包含 Ext 和 Ext2 |
| `mode=telemetry_only` | `SOKU_BRIDGE_MODE` | 只读。需要接管输入时改为 `agent_control` |
| `side=0` | `SOKU_BRIDGE_SIDE` | `0` 控制 P1，`1` 控制 P2 |
| `port=17023` | `SOKU_BRIDGE_PORT` | 监听 127.0.0.1，客户端须使用相同端口 |
| `allow_netplay=0` | `SOKU_BRIDGE_ALLOW_NETPLAY` | 禁用联机控制 |

### 可选无渲染模式

批量回放或专用 VS COM 测试可用 `cmake --build cpp/soku_bridge/build --config Release --target soku_null` 编译空渲染器。将 `Release` 下的 `soku_null.dll` 放到游戏根目录，在同级创建空文件 `.soku-headless`。仅在这些测试进程中设置 `SOKU_BRIDGE_HEADLESS=1`，普通实机推理保持 `headless=0`。
