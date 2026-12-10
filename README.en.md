# ai-peripheral-mcp

[简体中文](./README.md) | [English](./README.en.md)

Let an AI **see a target machine's screen through a USB video capture card** and **control its keyboard and mouse through native USB HID on an ESP32-S3**, exposed as an [MCP](https://modelcontextprotocol.io/) (Model Context Protocol) server.

[![CI](https://github.com/Gao-MilchstraBe/ai-peripheral-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Gao-MilchstraBe/ai-peripheral-mcp/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](./mcp_server/pyproject.toml)

> **Status: v0.1 baseline + Phase 2 control maps (merged to main).** The nine v0.1 tools were validated on a **Linux control machine + Windows target machine**; the 17-tool Phase 2 build and control maps were validated on a **Linux control machine + Arch Linux / KDE Wayland target machine**. Unverified items are listed in [Known limitations](#known-limitations); placeholder values are not presented as verified behavior.

---

## Why this project

- **No software on the target.** The ESP32-S3 enumerates as an ordinary USB keyboard and absolute pointer, so no driver or agent is required. Video goes HDMI/DP → UVC capture card, independent of the target's network or remote-desktop stack.
- **Absolute coordinates.** The firmware uses a USB HID absolute pointer (`0..32767`); the MCP API exposes normalized `0..1000` coordinates. This avoids target DPI, display scaling, and mouse acceleration curves.
- **Mock first.** The server defaults to `mock` mode: a synthetic desktop and simulated replies let you exercise the full tool chain without hardware.
- **AI-native interface.** A FastMCP stdio server exposes 17 tools for screenshots, movement, clicks, drags, scrolling, typing, key combinations, status, and emergency release, plus controlled templates, condition waits, linear micro-macros, and control maps.

### How it differs from common remote-control setups

| Approach | Agent on target | BIOS / login screen | Network | AI-native API | Extra hardware | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| VNC / RDP | Yes | Usually no | Yes | Wrap it yourself | None | Depends on an in-OS service |
| PiKVM | No | Yes | Yes | Web / API | Capture card + control board, often ATX | Full-featured, heavier cost and setup |
| **This project** | **No** | **Theoretically yes, untested** | **No** (local USB on the control machine) | **MCP stdio** | UVC capture card + ESP32-S3 | Lightweight, mockable, screen + keyboard/mouse only |

This project does **not** provide a web UI, ATX power control, audio, file transfer, or clipboard sync. It does one thing: let an AI see the screen and operate keyboard/mouse.

---

## Architecture

```mermaid
flowchart LR
    AI["MCP client / AI agent"] <-->|"MCP (stdio)"| Bridge["Python bridge<br/>FastMCP"]
    Bridge -->|"JSONL over UART"| ESP["ESP32-S3 firmware"]
    ESP -->|"USB HID<br/>absolute mouse + keyboard"| Target["Target machine"]
    Target -->|"HDMI / DP"| Capture["UVC capture card"]
    Capture -->|"USB video"| Bridge
```

- **AI / MCP client** decides what to do from screenshots and calls MCP tools.
- **Python bridge** captures frames, encodes JPEG/PNG, converts coordinates, speaks JSONL over serial, stores and executes control maps, performs best-effort release, and writes logs.
- **ESP32-S3 firmware** parses JSONL, executes absolute mouse / keyboard HID actions, and keeps only the minimal state needed for held buttons and watchdogs.

Protocol, error codes, coordinate semantics, and watchdog behavior are defined in [docs/design-v0.1.md](./docs/design-v0.1.md) (Chinese).

---

## Hardware and wiring

| Role | Device | Notes |
| :--- | :--- | :--- |
| Control machine | Linux host | Hosts the capture card and serial port, runs the MCP server. Windows control paths are untested. |
| Video capture | UVC capture card (HDMI / DP → USB) | Target video output feeds the capture input. |
| Control board | ESP32-S3 N16R8 | Firmware in `firmware/`, PlatformIO project. |
| Target | The machine being controlled (e.g. a Windows desktop) | Its USB port sees a HID keyboard + absolute pointer. |

**The board has two USB-C ports; do not swap them** (follow the silkscreen):

- **`com` port** (CH343 / CP2102 serial) → **control machine**. Used for flashing and JSONL control; enumerates as `/dev/ttyACM*` or `COM*`.
- **`usb` port** (native USB / OTG, GPIO 19/20) → **target machine**. Enumerates as a HID keyboard + absolute pointer (VID:PID `303a:1001`).

**Power warnings:**

- Do not power the board from USB and an external 5V pin at the same time; avoid backfeed.
- Do not connect the OTG port to the control machine as a serial port.
- Close all serial monitors (`pio device monitor`, etc.) before starting the MCP server. One serial port can only be owned by one process.

---

## Quick start

### 0. Prerequisites

- Control machine: Linux (the v0.1 validation environment), Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), PlatformIO Core (`uv tool install platformio`).
- Target: Windows (the v0.1 baseline environment) or Arch Linux / KDE Wayland (the Phase 2 control-map environment). Prefer **US-QWERTY layout, no active IME, CapsLock off**; use a single display or same-resolution mirroring (no extended desktop).
- Target selection: a machine that can tolerate stray input, stuck keys, and watchdog resets. **Never use a work or production machine.**

### 1. Run Mock first (no hardware)

```bash
cd mcp_server
uv sync --frozen
uv run pytest -q          # 228 passed
uv run ai-peripheral-mcp  # PERIPHERAL_MODE=mock by default; does not control a real machine
```

`ai-peripheral-mcp` is a stdio MCP server: it starts and waits for a client. Register it with your MCP client as shown below.

### 2. Build and flash the firmware

```bash
cd firmware
pio run                 # espressif32@6.12.0 + Arduino-ESP32 2.0.17, pinned
pio run -t upload       # flash with the com port connected to the control machine
```

Close all serial monitors after flashing. The server uses a POSIX A1 open sequence (DTR/RTS high before open, clear HUPCL, `TIOCEXCL`). Do not open the port raw or write `dtr=False; rts=False` in an external script — this has been observed to reset the board.

A raw JSONL reply to `{"id":1,"cmd":"ping"}` looks like:

```json
{"id":1,"ok":true,"usb_mounted":true,"uptime_ms":125430,"fw":"0.1.0"}
```

The firmware field is **`fw`**; over MCP it is mapped to `transport.fw_version`. **If `usb_mounted=false`, fix the OTG connection before sending any HID command.**

### 3. Start in real mode

```bash
cd mcp_server
PERIPHERAL_MODE=real \
PERIPHERAL_SERIAL_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_XXXX-if00 \
PERIPHERAL_CAPTURE_INDEX=4 \
uv run ai-peripheral-mcp
```

- Use the stable `/dev/serial/by-id/...` name, not a drifting `/dev/ttyACM0`.
- Find the capture index with `v4l2-ctl --list-devices`.
- Serial permissions: add your user to the distro-specific group (e.g. `uucp` on Arch) or configure a udev ACL.
- The control-map library defaults to `maps/` under the server directory; set `PERIPHERAL_MAPS_DIR` to a stable absolute path.

### 4. Configure an MCP client

Generic stdio configuration (replace the path and serial device):

```json
{
  "mcpServers": {
    "ai-peripheral": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/absolute/path/to/ai-peripheral-mcp/mcp_server",
        "ai-peripheral-mcp"
      ],
      "env": {
        "PERIPHERAL_MODE": "real",
        "PERIPHERAL_SERIAL_PORT": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_XXXX-if00",
        "PERIPHERAL_CAPTURE_INDEX": "4"
      }
    }
  }
}
```

**Without `env`, the server runs in Mock mode**: every call appears to succeed, but the target does nothing.

### 5. First-run checklist

1. `device_status` → check `ready: true`, `capture.frame_width/height`, and `transport.usb_mounted: true`.
2. Full-screen `screenshot` → you should see the target desktop. The `source=` metadata should match the capture readback; `output` width is `min(source width, configured limit)`, default limit 1920.
3. `mouse_move(500, 500)` → the pointer should land in the center of the screen.
4. `type_text` with a short ASCII string (e.g. `abc123`) → **verify character by character** in a target-side text editor. If characters are wrong, check keyboard layout, IME, and CapsLock.

Only after all four pass should you read [Safety boundaries](#safety-boundaries) and start real use.

---

## Tools (17)

All coordinates are normalized **`0..1000`**: `(0,0)` top-left, `(1000,1000)` bottom-right. The server converts to HID absolute coordinates `0..32767`; out-of-range values are clamped.

### Base control and vision (13)

| Tool | Parameters | Behavior |
| :--- | :--- | :--- |
| `screenshot` | `region: [x1,y1,x2,y2]` (optional, `0..1000`, requires `x1<x2, y1<y2`) | Without `region`, returns a full-screen JPEG (max width 1920, **downscale only**, quality 80). With `region`, returns a lossless PNG cropped from the **current raw capture frame**, independent of the full-screen width limit. Returns an image plus metadata text (`mode / timestamp / source / output / coord_space`). |
| `mouse_move` | `x, y` | Move the pointer (useful for hover menus). |
| `mouse_click` | `x, y, button="left"\|"right"\|"middle", clicks=1\|2` | Move and single/double click. |
| `mouse_drag` | `x1, y1, x2, y2, button="left"\|"right"` | Press → linear steps → release. On mid-drag failure it releases, and **never automatically resends the drag**. |
| `mouse_scroll` | `delta` (`-127..127`, positive up), `x, y` (optional, must be paired) | Optionally move first, then scroll. |
| `type_text` | `text` (**printable ASCII only**, 0x20–0x7E) | Automatically splits text over 128 characters. Chinese, `\n`, `\t`, etc. are rejected without sending any key. |
| `key_press` | `keys: [..]` (≤6 standard key names, lowercase) | Key combination, e.g. `["ctrl","c"]`, `["meta","r"]`, `["enter"]`. |
| `device_status` | none | Capture / serial / `usb_mounted` / firmware version / `uptime_ms`. |
| `release_all` | none | Emergency release of all keys. **Success only means the firmware cleaned up according to the current mount state; it does not prove the target has released.** |
| `capture_template` | `template_id, region, overwrite=False` | Crop the current raw frame into a reusable controlled template; solid or low-variance regions are rejected. |
| `locate_template` | `template_id, search_region=None, threshold, ambiguity_margin` | Read-only template match returning `found` / `not_found` / `ambiguous` and normalized coordinates. |
| `wait_for_condition` | `mode, region, search_region, template_id, timeout_ms, poll_ms, ...` | Local wait for `screen_stable` / `region_changed` / `template_present` / `template_absent` with no model round-trip. |
| `run_sequence` | `steps, max_duration_s, expected_resolution, max_frame_age_s, include_screenshot_on_failure` | Bounded linear micro-macro; fails fast and never resends automatically. |

Available key names: `alt` `backspace` `capslock` `ctrl` `delete` `down` `end` `enter` `esc` `f1`–`f12` `home` `insert` `left` `meta` `pagedown` `pageup` `printscreen` `right` `shift` `space` `tab` `up`, plus character keys `a`–`z`, `0`–`9`, `-` `=` `[` `]` `\` `;` `'` `,` `.` `/` `` ` ``.

### Control maps (4)

| Tool | Parameters | Behavior |
| :--- | :--- | :--- |
| `map_list` | `include_invalid=True` | List the map library; `valid` only means a lightweight structure/anchor-presence check; use `map_get` for full validation. |
| `map_get` | `map_id, check_integrity=True, detect_current_node=False` | Read a map and its integrity state; `detect_current_node` performs read-only single-frame node detection without taking the HID lock (0 HID). |
| `map_save` | `map_id, title, anchors, nodes, edges, source_width/height, description, app_name, base_map_id, dry_run=False` | Atomically publish an immutable map; supports `base_map_id` anchor inheritance and single-frame `capture_region` crops; `dry_run=True` writes nothing. |
| `map_run` | `map_id, edges, params, allow_irreversible, confirm_irreversible_edges, confirm_map_revision, max_duration_s, max_frame_age_s, include_screenshot_on_failure` | Execute an explicit edge sequence with a shared deadline, frame guard, emergency-stop generation, and failure diagnostics; paths containing irreversible edges are rejected statically with 0 HID. |

## Control maps (Phase 2)

Control maps store "screen states + allowed transitions" as reusable assets, so an AI can execute a fixed flow with fewer screenshots and round trips.

- **Assets**: `<PERIPHERAL_MAPS_DIR>/<map_id>/map.json` + `anchors/*.png`; new IDs are immutable, and revisions use `base_map_id` to inherit anchors.
- **States**: nodes are matched with `all_of` / `none_of` anchors; `none_of` can exclude dialogs and other interference.
- **Routes**: edges declare `from_node` / `to_node` / `steps` / `post_check`; `map_run` only accepts an explicit edge sequence and does not plan paths.
- **Safety**: if any edge in the path is irreversible (`edge.irreversible` or an irreversible destination node), the whole path returns `IRREVERSIBLE_GATE_BLOCKED` before dispatch, with 0 HID. Irreversible edges must be a single `locate_and_click` step and cannot carry text params; PR2/PR3 do not execute irreversible edges, and reject the path even with `allow_irreversible=true` plus exact confirmation.
- **Cost**: a successful run returns structured results without screenshots; failures attach a diagnostic image according to policy.
- **Performance**: give anchors a `search_region` where possible. Full-frame matching on a complex 1080p map can exceed the default `max_frame_age_s=1.0`, causing timeout diagnosis to return `STALE_MATCH_FRAME` (a safe failure); prefer tighter search regions, or raise that parameter explicitly.

Minimal calls:

```text
map_get(map_id="demo", check_integrity=True, detect_current_node=True)
map_run(map_id="demo", edges=["fill_order_code", "open_confirm_dialog"], params={"order_code": "ORD-3001"})
```

Authoring and acceptance details: [docs/design-control-map-phase2.md](./docs/design-control-map-phase2.md) and [docs/hardware-test-log.md](./docs/hardware-test-log.md).

---

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PERIPHERAL_MODE` | `mock` | `mock` / `real`. **Unset means mock; it will not control a real machine.** |
| `PERIPHERAL_SERIAL_PORT` | none | Required in `real` mode; prefer `/dev/serial/by-id/...`. |
| `PERIPHERAL_BAUD_RATE` | `115200` | Serial baud rate. 921600 is an appendix experiment, not a requirement. |
| `PERIPHERAL_COMMAND_TIMEOUT_S` | `3.0` | Per-command timeout (seconds). |
| `PERIPHERAL_RELEASE_ALL_RETRIES` | `2` | Retries for best-effort `release_all` (0..5). |
| `PERIPHERAL_CAPTURE_INDEX` | `0` | Capture device index. |
| `PERIPHERAL_CAPTURE_WIDTH` | `1920` | Requested capture width (a request, not a guarantee). |
| `PERIPHERAL_CAPTURE_HEIGHT` | `1080` | Requested capture height. |
| `PERIPHERAL_CAPTURE_FOURCC` | `MJPG` | Requested pixel format. The measured starting point for the current capture card, not a universal optimum. The 2026-12-08 comparison found no reproducible `YUYV` clarity benefit; see [tools/hwtest/yuyv-results.md](./tools/hwtest/yuyv-results.md). |
| `PERIPHERAL_FULL_SCREENSHOT_WIDTH` | `1920` | Maximum width of a full-screen screenshot (**downscale only**). |
| `PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY` | `80` | Full-screen JPEG quality (1..100). |
| `PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING` | `420` | Full-screen JPEG chroma subsampling (`420` = 4:2:0, `444` = 4:4:4 experiment). No reproducible benefit was measured; default stays `420`. |
| `PERIPHERAL_MOCK_IMAGE` | none | Optional background image path in Mock mode. |
| `PERIPHERAL_TEMPLATES_DIR` | `templates` | Controlled template directory (`capture_template` / `locate_template`). |
| `PERIPHERAL_MAX_SEQUENCE_STEPS` | `20` | Maximum steps per `run_sequence`. |
| `PERIPHERAL_MAX_SEQUENCE_DURATION_S` | `20.0` | Maximum duration per `run_sequence` (seconds). |
| `PERIPHERAL_MAPS_DIR` | `maps` | Control-map library root (relative to the server working directory; an absolute path is recommended). |
| `PERIPHERAL_MAX_MAP_EDGES` | `5` | Maximum edges in one `map_run` path (1..10); does not limit total map edges. |
| `PERIPHERAL_LOG_FILE` | see below | Log file path. |

Invalid values (e.g. `PERIPHERAL_CAPTURE_FOURCC=abcd`, `PERIPHERAL_FULL_SCREENSHOT_WIDTH=0`, float/boolean strings) fail fast with `ConfigError`.

**Logs** go to the user state directory, not the repository, and never to `stdout` (to avoid corrupting the MCP protocol stream):

- Linux: `~/.local/state/ai-peripheral-mcp/logs/ai_peripheral_mcp.log` (or `$XDG_STATE_HOME/ai-peripheral-mcp/logs/...` when `XDG_STATE_HOME` is absolute).
- macOS: `~/Library/Application Support/ai-peripheral-mcp/logs/...`
- Windows: `%LOCALAPPDATA%\ai-peripheral-mcp\logs\...`

---

## Safety boundaries

1. **Use only a disposable target machine.** This project really moves the pointer, presses keys, drags, and may reset the board after a watchdog timeout. Never connect a work or production machine.
2. **Fix the target resolution and display scaling.** The normalized `0..1000` → HID `0..32767` → physical pixel chain does not depend on DPI; the failure mode is treating **logical pixels as physical pixels** when estimating window geometry. Recalibrate from the captured frame after changing resolution, scaling, or layout (criterion ≤4 px).
3. **Disable target sleep and USB selective suspend.** On the tested Windows target, waking from sleep does not automatically re-enumerate the OTG HID device; a **physical OTG replug** is required (v0.1 does not auto-recover). If `device_status` reports `usb_mounted=false`, stop HID operations immediately.
4. **`release_all` success ≠ the target is clear.** It only confirms that the firmware cleaned up according to the current mount state and/or sent release reports. After unplugging OTG while the left button is held, Windows keeps the drag capture; a real wireless mouse behaves the same way, so this is **won't fix**. Follow the controlled recovery procedure in [docs/operations.md](./docs/operations.md).
5. **No Chinese input; use a tight `region` for small text.** `type_text` accepts only printable ASCII (0x20–0x7E). Chinese, full-width symbols, `\n`, and `\t` are rejected without sending any key. Use `key_press(["enter"])` for a newline. Full-screen 10 px text does not meet the acceptance threshold; use `screenshot(region=...)` for lossless crops and double-check.
6. **Control maps execute reversible edges only.** If any edge in a path is irreversible (the edge or its destination node is marked `irreversible`), the whole path is rejected before the first key press; this version does not execute irreversible actions.
7. **New map IDs are immutable.** `map_save` never overwrites an existing map; create a new ID with `base_map_id` for revisions and keep the old map.

The full 12 operating notes, controlled recovery flow, and small-text workflow are in [docs/operations.md](./docs/operations.md) (Chinese).

---

## Validation

### v0.1 baseline (Linux control machine + Windows target machine)

> All nine base tools in one session. Methods and reproduction commands: [docs/testing.md](./docs/testing.md).

| Item | Result |
| :--- | :--- |
| Nine MCP tools, end to end | All worked in one session; replies matched the screen |
| Landing accuracy | 13 calibration points (9 grid + inset corners), pointer tip vs commanded coordinate max **2.2 px** (criterion ≤4 px) |
| Startup / shutdown release | Logs present; no stuck keys after exit |
| Capture path | 1920×1080 / MJPG negotiated; no stale frames or hangs |
| Automated tests | Current main: `uv run pytest` **228 passed** (v0.1 baseline was 148) |
| Clarity | 2026-12-08 retest with DeepSeek V4.1 Flash: full-screen q80 420 holdout 12 px 18/20, 10 px 12/20 (strict); region 10 px 17/20. Full-screen 10 px still fails; 4:4:4 / YUYV showed no reproducible benefit. |

### Phase 2 control maps (Linux control machine + Arch Linux / KDE Wayland target)

> Hardware acceptance on 2026-12-10, 17 tools, 1920×1080 / MJPG. Raw record: [docs/hardware-test-log.md](./docs/hardware-test-log.md).

| Item | Result |
| :--- | :--- |
| Asset save / load (V1) | Five maps saved in sequence (4 → 11 anchors), integrity `full/ok`, all five states identified; `map_save` 0.19–0.20 s |
| Reversible two-edge path (V2) | Full five-state map **10/10**, median **1847 ms**, 0 B image; lean map 10/10, median 1487 ms |
| Irreversible gate (V3) | Negative **5/5** `IRREVERSIBLE_GATE_BLOCKED`, 0 HID; **positive irreversible execution not implemented or verified** |
| Drift / wrong node (V4) | Resolution mismatch 3/3, start-node drift 3/3, wrong node 3/3; with `search_region`, 3/3 `WRONG_NODE_REACHED` at default parameters |
| Emergency stop / redaction / stuck keys (V5) | Concurrent `release_all` 3/3 `CANCELLED`, no later edges dispatched, 0 sensitive-string occurrences in logs, no stuck keys |

**Reporting rule:** this README does not present placeholders or untested items as verified. Read [Known limitations](#known-limitations) and [docs/operations.md](./docs/operations.md) before integration.

---

## Known limitations

| Item | Status | Plan |
| :--- | :--- | :--- |
| TWDT body 5 s reset | Placeholder; only a bare-RST reference (280–430 ms recovery after reset) | Add a fault-injection hook in v0.2 and measure |
| "Release stuck" 5 s escalation | Not measured (cannot safely construct the fault) | Same as above |
| Dual-supply backfeed / residual voltage | No meter; only a visual "no sign of backfeed" observation | Measure current/voltage with a multimeter |
| Linux target | Phase 2 validated control maps on Arch Linux / KDE Wayland; other distributions/desktops untested | Test additional Linux targets as needed |
| Windows control machine | Serial and DirectShow/MSMF capture paths untested | Test if needed |
| Irreversible control-map execution | Paths containing an irreversible edge are rejected statically with 0 HID; positive execution is not implemented | Follow-up PR for irreversible execution + strong confirmation |
| Control-map path planning / overwrite / delete | Explicit edge sequences only; new map IDs are immutable; no `map_delete` / `overwrite` / `target_node` | Evaluate as needed |
| Cross-resolution control maps | Maps are bound to `source_width × source_height`; template migration is not implemented | Add when needed |
| Real business applications | Validated only on a five-state static test page, not on a real business system | Test in a disposable environment first |
| Clarity acceptance | Absolute scores vary with the reading model and page; full-screen 10 px still fails, region can pass; 4:4:4 / YUYV showed no reproducible benefit | Retest with the product's target model on the same seed set |
| Chinese input | Non-ASCII is rejected | v0.2 input enhancement |
| Sleep/wake re-enumeration | Requires a physical OTG replug | Evaluate automatic recovery |
| BIOS / login screen | HID and capture should work in theory, but untested | Test when needed |

**Won't fix:** after unplugging OTG while the left button is held, the target keeps the drag capture. A real wireless mouse behaves the same way, so this is treated as normal HID behavior and is **not in the v0.2 fix plan**. The controlled recovery procedure still applies.

More v0.2 items and non-goals: [docs/roadmap.md](./docs/roadmap.md).

---

## Platform matrix

| Control machine \ Target | Windows | Linux | macOS |
| :--- | :--- | :--- | :--- |
| **Linux** | ✅ v0.1 tested | ✅ Phase 2 tested (Arch / KDE Wayland) | ❌ untested |
| **Windows** | ❌ untested | ❌ untested | ❌ untested |
| **macOS** | ❌ untested | ❌ untested | ❌ untested |

"Untested" is not "unsupported"; it means there is not enough evidence yet. The Phase 2 Linux-target result covers Arch Linux / KDE Wayland only. Contributions of additional validation results are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md).

---

## Repository layout

```text
.
├── README.md / README.en.md
├── LICENSE / NOTICE
├── CONTRIBUTING.md / SECURITY.md
├── docs/
│   ├── design-v0.1.md          # protocol, error codes, coordinates, watchdogs, acceptance baseline
│   ├── design-control-map-phase2.md # Phase 2 control-map design and acceptance spec
│   ├── hardware-test-log.md    # stage 0–8 and Phase 2 hardware acceptance records
│   ├── testing.md              # test layers, reproduction commands, validation summary
│   ├── operations.md           # 12 operating notes, controlled recovery, small-text workflow
│   └── roadmap.md              # v0.2 items and non-goals
├── firmware/                   # ESP32-S3 N16R8 firmware (PlatformIO)
│   ├── platformio.ini
│   ├── src/                    # main / protocol_handler / hid_abs_mouse / hid_keyboard / hold_watchdog / keymap
│   └── test/                   # host unit tests and Python↔C++ wire compatibility
├── mcp_server/                 # Python MCP server (uv + FastMCP)
│   ├── src/ai_peripheral_mcp/
│   │   ├── control_map.py      # control-map schema, asset store, node evaluation, executor
│   │   ├── sequence.py         # linear micro-macros and step/duration/character budgets
│   │   ├── vision.py           # template matching, image diff, template codec
│   │   └── server.py           # FastMCP stdio entry, 17 tools, operation-log middleware
│   └── tests/
└── tools/hwtest/               # hardware test scripts (test-only)
```

---

## Development and testing

```bash
cd mcp_server
uv sync --frozen
uv run pytest -q                  # 228 passed
uv run pytest -q tests/test_mock_e2e.py   # single file
```

Firmware host tests, Python↔C++ wire compatibility, CI commands, and hardware reproduction steps are in [docs/testing.md](./docs/testing.md).

- Protocol, error codes, and coordinate semantics live in [docs/design-v0.1.md](./docs/design-v0.1.md) (Chinese). Read the relevant section before changing code.
- The Python and firmware sides cross-check the wire format in `firmware/test/verify_py_cpp_wire.py`.
- When adding a tool or renaming a parameter, update design section 5 and the tool table in this README.

---

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](./CONTRIBUTING.md) first. For hardware-behavior changes, include the control machine, target machine, capture card, and reproduction steps in the PR.

For security issues, do not open a public issue; follow [SECURITY.md](./SECURITY.md).

## License

[Apache-2.0](./LICENSE). Third-party notices are in [NOTICE](./NOTICE).
