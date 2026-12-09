import os
import re
from pathlib import Path

INPUT_FILE = "raw_output.txt"
EXT_PATTERN = r"(?:py|bat|txt|md|json|toml|yaml|yml|csv|spec|ini|sh|ps1)"

def find_filename(recent_lines):
    # بررسی ۳ خط غیرخالیِ قبل از بلوک کد (از نزدیک‌ترین به دورترین)
    for line in reversed(recent_lines[-3:]):
        if len(line) > 130:
            continue
        # اولویت اول: نام فایل داخل بک‌تیک مثل `scripts/setup_windows.bat`
        m_tick = re.search(rf"`([a-zA-Z0-9_\-./\\]+\.{EXT_PATTERN})`", line)
        if m_tick:
            return m_tick.group(1)
        # اولویت دوم: نام فایل بدون بک‌تیک در تیترها
        m_plain = re.search(rf"(?<![a-zA-Z0-9_\-./\\])([a-zA-Z0-9_\-./\\]+\.{EXT_PATTERN})(?![a-zA-Z0-9_\-./\\])", line)
        if m_plain:
            return m_plain.group(1)
    return None

def extract_project():
    if not os.path.exists(INPUT_FILE):
        print(f"فایل {INPUT_FILE} پیدا نشد!")
        return

    lines = Path(INPUT_FILE).read_text(encoding="utf-8").splitlines()
    in_block = False
    fence_len = 0
    current_file = None
    code_lines = []
    recent_lines = []
    created_count = 0

    for line in lines:
        if not in_block:
            m_open = re.match(r"^\s*(`{3,})([a-zA-Z0-9_\-]*)\s*$", line)
            if m_open:
                in_block = True
                fence_len = len(m_open.group(1))
                current_file = find_filename(recent_lines)
                code_lines = []
            else:
                stripped = line.strip()
                if stripped:
                    recent_lines.append(stripped)
        else:
            m_close = re.match(r"^\s*(`{" + str(fence_len) + r",})\s*$", line)
            if m_close:
                if current_file:
                    clean_path = current_file.strip().lstrip("/\\")
                    if ".." not in clean_path and clean_path not in (INPUT_FILE, "extract_files.py"):
                        target = Path(clean_path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text("\n".join(code_lines).strip() + "\n", encoding="utf-8")
                        print(f"[ساخته شد] {clean_path}")
                        created_count += 1
                in_block = False
                current_file = None
                code_lines = []
                recent_lines = []
            else:
                code_lines.append(line)

    print(f"\nمجموعاً {created_count} فایل با موفقیت استخراج شد.")

if __name__ == "__main__":
    extract_project()