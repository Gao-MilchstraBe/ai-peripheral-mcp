#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ai_peripheral {

// USB HID Keyboard 修饰键位掩码（USB HID Usage Tables, Boot Keyboard Report Byte 0）
constexpr uint8_t kModLeftCtrl = 0x01;
constexpr uint8_t kModLeftShift = 0x02;
constexpr uint8_t kModLeftAlt = 0x04;
constexpr uint8_t kModLeftMeta = 0x08;

// 协议限制常量（详见docs/design-v0.1.md 第 4.2 节）
constexpr size_t kMaxHotkeyKeys = 6;
constexpr size_t kMaxTypeChunkLen = 128;

/**
 * 标准键名到 USB HID 键码的映射结果。
 * 详见docs/design-v0.1.md 4.2 节“支持的标准键名（hotkey.keys，全小写）”。
 */
struct KeySpec {
    bool valid = false;
    bool is_modifier = false;  // true: ctrl/shift/alt/meta 修饰位; false: HID Usage ID (Page 0x07)
    uint8_t code = 0;

    constexpr KeySpec() = default;
    constexpr KeySpec(bool v, bool mod, uint8_t c)
        : valid(v), is_modifier(mod), code(c) {}
};

/**
 * 可打印 ASCII 字符到 US-QWERTY USB HID 按键动作的映射结果（用于 type 指令）。
 */
struct AsciiKeyStroke {
    bool valid = false;
    bool needs_shift = false;
    uint8_t keycode = 0;

    constexpr AsciiKeyStroke() = default;
    constexpr AsciiKeyStroke(bool v, bool shift, uint8_t c)
        : valid(v), needs_shift(shift), keycode(c) {}
};

namespace detail {

struct NamedKeyEntry {
    const char* name;
    bool is_modifier;
    uint8_t code;
};

// 第 4.2 节所有多字符标准键名（严格全小写）
constexpr NamedKeyEntry kNamedKeys[] = {
    // 修饰键
    {"ctrl", true, kModLeftCtrl},
    {"shift", true, kModLeftShift},
    {"alt", true, kModLeftAlt},
    {"meta", true, kModLeftMeta},

    // 功能控制键
    {"enter", false, 0x28},
    {"esc", false, 0x29},
    {"backspace", false, 0x2A},
    {"tab", false, 0x2B},
    {"space", false, 0x2C},
    {"capslock", false, 0x39},
    {"printscreen", false, 0x46},
    {"insert", false, 0x49},
    {"home", false, 0x4A},
    {"pageup", false, 0x4B},
    {"delete", false, 0x4C},
    {"end", false, 0x4D},
    {"pagedown", false, 0x4E},
    {"right", false, 0x4F},
    {"left", false, 0x50},
    {"down", false, 0x51},
    {"up", false, 0x52},

    // 功能键 f1..f12
    {"f1", false, 0x3A},
    {"f2", false, 0x3B},
    {"f3", false, 0x3C},
    {"f4", false, 0x3D},
    {"f5", false, 0x3E},
    {"f6", false, 0x3F},
    {"f7", false, 0x40},
    {"f8", false, 0x41},
    {"f9", false, 0x42},
    {"f10", false, 0x43},
    {"f11", false, 0x44},
    {"f12", false, 0x45},
};

}  // namespace detail

/**
 * 将协议标准键名（全小写）映射为 HID 修饰位或键码（覆盖第 4.2 节全部 80 个标准键名）。
 */
inline KeySpec lookup_key(const char* name) {
    if (name == nullptr || name[0] == '\0') {
        return KeySpec{};
    }

    // 单字符键：a..z, 0..9, -, =, [, ], \, ;, ', ,, ., /, `
    if (name[1] == '\0') {
        const char ch = name[0];
        if (ch >= 'a' && ch <= 'z') {
            return KeySpec{true, false, static_cast<uint8_t>(0x04 + (ch - 'a'))};
        }
        if (ch >= '1' && ch <= '9') {
            return KeySpec{true, false, static_cast<uint8_t>(0x1E + (ch - '1'))};
        }
        switch (ch) {
            case '0':  return KeySpec{true, false, 0x27};
            case '-':  return KeySpec{true, false, 0x2D};
            case '=':  return KeySpec{true, false, 0x2E};
            case '[':  return KeySpec{true, false, 0x2F};
            case ']':  return KeySpec{true, false, 0x30};
            case '\\': return KeySpec{true, false, 0x31};
            case ';':  return KeySpec{true, false, 0x33};
            case '\'': return KeySpec{true, false, 0x34};
            case '`':  return KeySpec{true, false, 0x35};
            case ',':  return KeySpec{true, false, 0x36};
            case '.':  return KeySpec{true, false, 0x37};
            case '/':  return KeySpec{true, false, 0x38};
            default:   return KeySpec{};
        }
    }

    for (const auto& entry : detail::kNamedKeys) {
        if (std::strcmp(name, entry.name) == 0) {
            return KeySpec{true, entry.is_modifier, entry.code};
        }
    }
    return KeySpec{};
}

/**
 * 将单个可打印 ASCII 字符（0x20..0x7E）映射为 US-QWERTY HID Usage ID 与 Shift 标志。
 * 非可打印 ASCII（含控制字符 \n/\r/\t、DEL 0x7F 及 >= 0x80 的 UTF-8 字节）返回 valid=false。
 */
inline AsciiKeyStroke lookup_printable_ascii(char ch) {
    const uint8_t u = static_cast<uint8_t>(ch);
    if (u < 0x20 || u > 0x7E) {
        return AsciiKeyStroke{};
    }

    if (ch >= 'a' && ch <= 'z') {
        return AsciiKeyStroke{true, false, static_cast<uint8_t>(0x04 + (ch - 'a'))};
    }
    if (ch >= 'A' && ch <= 'Z') {
        return AsciiKeyStroke{true, true, static_cast<uint8_t>(0x04 + (ch - 'A'))};
    }
    if (ch >= '1' && ch <= '9') {
        return AsciiKeyStroke{true, false, static_cast<uint8_t>(0x1E + (ch - '1'))};
    }

    switch (ch) {
        case '0':  return AsciiKeyStroke{true, false, 0x27};
        case ' ':  return AsciiKeyStroke{true, false, 0x2C};
        case '-':  return AsciiKeyStroke{true, false, 0x2D};
        case '=':  return AsciiKeyStroke{true, false, 0x2E};
        case '[':  return AsciiKeyStroke{true, false, 0x2F};
        case ']':  return AsciiKeyStroke{true, false, 0x30};
        case '\\': return AsciiKeyStroke{true, false, 0x31};
        case ';':  return AsciiKeyStroke{true, false, 0x33};
        case '\'': return AsciiKeyStroke{true, false, 0x34};
        case '`':  return AsciiKeyStroke{true, false, 0x35};
        case ',':  return AsciiKeyStroke{true, false, 0x36};
        case '.':  return AsciiKeyStroke{true, false, 0x37};
        case '/':  return AsciiKeyStroke{true, false, 0x38};

        // Shift 组合符号
        case '!':  return AsciiKeyStroke{true, true, 0x1E};
        case '@':  return AsciiKeyStroke{true, true, 0x1F};
        case '#':  return AsciiKeyStroke{true, true, 0x20};
        case '$':  return AsciiKeyStroke{true, true, 0x21};
        case '%':  return AsciiKeyStroke{true, true, 0x22};
        case '^':  return AsciiKeyStroke{true, true, 0x23};
        case '&':  return AsciiKeyStroke{true, true, 0x24};
        case '*':  return AsciiKeyStroke{true, true, 0x25};
        case '(':  return AsciiKeyStroke{true, true, 0x26};
        case ')':  return AsciiKeyStroke{true, true, 0x27};
        case '_':  return AsciiKeyStroke{true, true, 0x2D};
        case '+':  return AsciiKeyStroke{true, true, 0x2E};
        case '{':  return AsciiKeyStroke{true, true, 0x2F};
        case '}':  return AsciiKeyStroke{true, true, 0x30};
        case '|':  return AsciiKeyStroke{true, true, 0x31};
        case ':':  return AsciiKeyStroke{true, true, 0x33};
        case '"':  return AsciiKeyStroke{true, true, 0x34};
        case '~':  return AsciiKeyStroke{true, true, 0x35};
        case '<':  return AsciiKeyStroke{true, true, 0x36};
        case '>':  return AsciiKeyStroke{true, true, 0x37};
        case '?':  return AsciiKeyStroke{true, true, 0x38};
        default:   return AsciiKeyStroke{};
    }
}

/**
 * 校验 type 指令文本：必须非空、长度 <= 128 且全部为可打印 ASCII（0x20..0x7E）。
 */
inline bool is_valid_type_text(const char* text, size_t len) {
    if (text == nullptr || len == 0 || len > kMaxTypeChunkLen) {
        return false;
    }
    for (size_t i = 0; i < len; ++i) {
        if (!lookup_printable_ascii(text[i]).valid) {
            return false;
        }
    }
    return true;
}

}  // namespace ai_peripheral
